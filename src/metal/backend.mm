#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <utility>
#include <vector>

static std::atomic_uint resources[4]; // buffers, pipelines, command buffers, encoders
#ifdef TENSIL_METAL_COUNTERS
extern "C" unsigned tensil_metal_count(unsigned i) { return resources[i].load(); }
#endif
static void count(unsigned i) { ++resources[i]; }

@interface TensilDispatchCount : NSObject {
@public
    std::atomic_uint64_t runs;
}
@end
@implementation TensilDispatchCount
@end

static std::mutex implementationLock;
static NSMutableDictionary<NSString *, NSArray<TensilDispatchCount *> *> *implementations;
static std::atomic_uint missingImplementation;

static TensilDispatchCount *dispatchCounter(NSString *key, bool generated) {
    std::lock_guard lock(implementationLock);
    if (!implementations) implementations = [NSMutableDictionary dictionary];
    if (!implementations[key]) implementations[key] = @[[TensilDispatchCount new], [TensilDispatchCount new]];
    return implementations[key][generated];
}

// Twin kernels have the same function name. Attach the builder's counter to the
// actual pipeline so shared caches and later slot replacements carry it with them.
static id<MTLComputePipelineState> makePipeline(id<MTLDevice> device, id<MTLFunction> fn,
                                               NSError **error, bool generated, NSString *variant = nil) {
    auto pipeline = fn ? [device newComputePipelineStateWithFunction:fn error:error] : nil;
    if (!pipeline) return nil;
    NSString *key = variant ? [NSString stringWithFormat:@"%@:%@", fn.name, variant] : fn.name;
    objc_setAssociatedObject(pipeline, &implementations, dispatchCounter(key, generated), OBJC_ASSOCIATION_ASSIGN);
    return pipeline;
}

static void identifyTile(id<MTLComputePipelineState> tile, unsigned variant) {
    @autoreleasepool {
        auto key = [NSString stringWithFormat:@"project_tile:%x", variant];
        auto expected = dispatchCounter(key, true);
        id current = objc_getAssociatedObject(tile, &implementations);
        if (current == dispatchCounter(@"project_tile", true))
            objc_setAssociatedObject(tile, &implementations, expected, OBJC_ASSOCIATION_ASSIGN);
        else if (current != expected) ++missingImplementation;
    }
}

static void countDispatch(id<MTLComputePipelineState> pipeline) {
    TensilDispatchCount *counter = objc_getAssociatedObject(pipeline, &implementations);
    if (counter) counter->runs.fetch_add(1, std::memory_order_relaxed);
    else ++missingImplementation;
}

static void bindPipeline(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline) {
    [enc setComputePipelineState:pipeline];
    countDispatch(pipeline);
}

static NSString *const shader = @R"(
#include <metal_stdlib>
using namespace metal;
#if TENSIL_BF16
using Dense = ushort;
using Dense4 = ushort4;
inline float widen(ushort u) { return as_type<float>(uint(u) << 16); }
inline float4 widen(ushort4 u) { return as_type<float4>(uint4(u) << 16); }
#else
using Dense = float;
using Dense4 = float4;
inline float widen(float f) { return f; }
inline float4 widen(float4 f) { return f; }
#endif
kernel void project_f32(device const float *x [[buffer(0)]], device const float *r [[buffer(1)]], device const Dense *w [[buffer(2)]], device float *y [[buffer(3)]], constant uint4 &dims [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= dims.z || p.y >= dims.x) return;
    float sum = 0.f;
    for (uint k=0; k<dims.y; ++k) sum += widen(w[p.x*dims.y+k]) * x[p.y*dims.y+k];
    uint i = p.y*dims.z+p.x;
    y[i] = dims.w ? max(0.f, sum+r[i]) : sum;
}
constant float e2m1[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
inline float4 unpack4(ushort u) {
    return float4(e2m1[u&15], e2m1[(u>>4)&15], e2m1[(u>>8)&15], e2m1[u>>12]);
}
kernel void project_fp4(device const float *x [[buffer(0)]], device const float *r [[buffer(1)]], device const uchar *w [[buffer(2)]], device float *y [[buffer(3)]], constant uint4 &dims [[buffer(4)]], device const uchar *scales [[buffer(5)]],
#if TENSIL_NV
                        constant float *table [[buffer(6)]],
#endif
                        uint2 p [[thread_position_in_grid]]) {
#if TENSIL_NV
#pragma METAL fp contract(off)
#endif
    uint groups = dims.y, width = dims.z;
    if (p.x >= width || p.y >= dims.x) return;
    float sum = 0.f;
    for (uint g = 0; g < groups; ++g) {
        uint block = p.x * groups + g;
#if TENSIL_NV
        constexpr uint bytes = 8;
        float scale = table[scales[block]];
#else
        constexpr uint bytes = 16;
        float scale = as_type<float>(uint(scales[block]) << 23);
#endif
        uint k = (p.y * groups + g) * (2 * bytes);
        for (uint j = 0; j < bytes; ++j) {
            uchar pair = w[block * bytes + j];
            sum += (e2m1[pair & 15] * scale) * x[k + 2*j];
            sum += (e2m1[pair >> 4] * scale) * x[k + 2*j + 1];
        }
    }
    uint i = p.y * width + p.x;
    y[i] = dims.w ? max(0.f, sum + r[i]) : sum;
}
#if TENSIL_MX_VEC
kernel void project_mx_vec(device const float4 *x [[buffer(0)]], device const ushort *codes [[buffer(2)]], device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]], device const uchar *scales [[buffer(5)]], uint2 p [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint k4 = d.y*8;
#if TENSIL_MX_VEC == 4
    uint col = p.x*4;
    float sums[4] = {};
    for (uint k=2*lane; k<k4; k+=64) {
        float4 a = x[p.y*k4+k], b = x[p.y*k4+k+1];
        for (uint j=0; j<4; ++j) {
            uint pos = (col+j)*k4+k;
            ushort2 pair = reinterpret_cast<device const ushort2 *>(codes)[pos/2];
            float s = as_type<float>(uint(scales[pos/8]) << 23);
            sums[j] += dot(unpack4(pair.x)*s, a) + dot(unpack4(pair.y)*s, b);
        }
    }
    for (uint j=0; j<4; ++j) {
        float sum = simd_sum(sums[j]);
        if (lane == 0) y[p.y*d.z+col+j] = sum;
    }
#else
    float sum = 0.f;
    for (uint k=lane; k<k4; k+=32) {
        uint pos = p.x*k4+k;
        ushort u = codes[pos];
        float s = as_type<float>(uint(scales[pos/8]) << 23);
        float4 w = unpack4(u) * s;
        sum += dot(w, x[p.y*k4+k]);
    }
    sum = simd_sum(sum);
    if (lane == 0) y[p.y*d.z+p.x] = sum;
#endif
}
#endif
#if TENSIL_BITS
kernel void project_int(device const float *x [[buffer(0)]], device const float *r [[buffer(1)]], device const uchar *w [[buffer(2)]], device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]], device const float *scales [[buffer(5)]], uint2 p [[thread_position_in_grid]]) {
#pragma METAL fp contract(off)
    if (p.x >= d.z || p.y >= d.x) return;
    constexpr uint bits = TENSIL_BITS, sign = 1u << (bits - 1);
    uint stride = (d.y / 8) * bits + ((d.y % 8) * bits + 7) / 8;
    x += p.y * d.y;
    float scale = scales[p.x], sum = 0.f;
    uint k = 0;
#if TENSIL_BITS == 4
    uint first = p.x & ~31u, lanes = min(32u, d.z - first);
    w += first * stride + (p.x - first);
    for (; k + 1 < d.y; k += 2) {
        uint pair = w[(k/2)*lanes];
        sum += (float(int((pair & 15) ^ 8) - 8) * scale) * x[k];
        sum += (float(int((pair >> 4) ^ 8) - 8) * scale) * x[k + 1];
    }
    if (k < d.y) w += (k/2)*lanes;
#else
    w += p.x * stride;
#endif
    uint shift = 0;
    for (; k < d.y; ++k) {
        uint pair = w[0];
        if (shift + bits > 8) pair |= uint(w[1]) << 8;
        uint code = (pair >> shift) & (2 * sign - 1);
        sum += (float(int(code ^ sign) - int(sign)) * scale) * x[k];
        shift += bits;
        w += shift / 8;
        shift %= 8;
    }
    uint i = p.y * d.z + p.x;
    y[i] = d.w ? max(0.f, sum + r[i]) : sum;
}
#endif
)";

#ifdef TENSIL_METAL_BENCH
NSString *activeRowsShader() { return shader; }
#endif

static NSString *const tileShader = @R"(
#include <metal_simdgroup_matrix>
#if TENSIL_BF16
kernel void project_dense_vec(device const float4 *x [[buffer(0)]], device const Dense4 *w [[buffer(2)]], device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]], uint col [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint k4 = d.y/4;
    float4 acc = 0;
    for (uint i=lane; i<k4; i+=32) acc += x[i] * widen(w[col*k4+i]);
    float sum = simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if (!lane) y[col] = sum;
}
#endif
kernel void project_tile(device const float4 *x [[buffer(0)]],
#if TENSIL_TILE_COLS == 32
                             device float *partial [[buffer(1)]],
#else
                             device const float *skip [[buffer(1)]],
#endif
#if TENSIL_MX
                             device const ushort *codes [[buffer(2)]], device const uchar *scales [[buffer(5)]],
#else
                             device const Dense4 *w [[buffer(2)]],
#endif
                             device float *y [[buffer(3)]],
                             constant uint4 &d [[buffer(4)]], uint3 group [[threadgroup_position_in_grid]], uint3 grid [[threadgroups_per_grid]],
                             uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint cols = TENSIL_TILE_COLS;
#ifdef TENSIL_TILE_BANDS
    uint tiles = (d.x+31)/32, band = group.x/(TENSIL_TILE_BANDS*tiles), at = group.x%(TENSIL_TILE_BANDS*tiles);
    uint across = min(uint(TENSIL_TILE_BANDS), d.z/cols-band*TENSIL_TILE_BANDS);
    uint row = at/across*32, col = (band*TENSIL_TILE_BANDS+at%across)*cols;
#else
    uint row = group.y*32, col = group.x*cols;
#endif
#if TENSIL_MX
    uint k4 = d.y*8;
#else
    uint k4 = d.y/4;
#endif
    threadgroup float4 xs[32][9], ws[cols][9];
    simdgroup_float8x8 sums[2][cols/16];
    for (uint i=0; i<2; ++i) for (uint j=0; j<cols/16; ++j) sums[i][j] = simdgroup_float8x8(0.f);
    uint r = (sg/2)*16, c = (sg%2)*(cols/2);
    uint begin = 0, end = k4;
#if TENSIL_TILE_COLS == 32
    if (grid.z == 3) {
        uint groups = d.y/3, tail = d.y%3;
        begin = 8*(group.z*groups+min(group.z,tail));
        end = begin+8*(groups+uint(group.z<tail));
        if (group.z) y = partial+(group.z-1)*d.x*d.z;
    }
#endif
    for (uint k=begin; k<end; k+=8) {
#if TENSIL_TILE_COLS < 64
        uint xr = tid/4, xv = 2*(tid%4);
        uint p = min(row+xr,d.x-1)*k4+k+xv;
        xs[xr][xv] = x[p];
        xs[xr][xv+1] = x[p+1];
#else
        for (uint t=tid; t<32*8; t+=128) {
            uint rr = row+t/8;
            xs[t/8][t%8] = rr < d.x ? x[rr*k4+k+t%8] : float4(0.f);
        }
#endif
#if TENSIL_GROUP_LOAD
        uint t = tid*4;
        uint p = (col+t/8)*k4+k+t%8;
        ushort4 pack = reinterpret_cast<device const ushort4 *>(codes)[p/4];
        float s = as_type<float>(uint(scales[p/8]) << 23);
        for (uint j=0; j<4; ++j) ws[t/8][t%8+j] = unpack4(pack[j]) * s;
#else
        for (uint t=tid; t<cols*8; t+=128) {
            uint p = (col+t/8)*k4+k+t%8;
#if TENSIL_MX
            ushort u = codes[p];
            float s = as_type<float>(uint(scales[p/8]) << 23);
            ws[t/8][t%8] = unpack4(u) * s;
#else
            ws[t/8][t%8] = widen(w[p]);
#endif
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint z=0; z<8; z+=2) {
            simdgroup_float8x8 a[2], b[cols/16];
            for (uint i=0; i<2; ++i) simdgroup_load(a[i], reinterpret_cast<threadgroup float *>(&xs[r+8*i][z]), 36);
            for (uint j=0; j<cols/16; ++j) simdgroup_load(b[j], reinterpret_cast<threadgroup float *>(&ws[c+8*j][z]), 36, ulong2(0), true);
            for (uint i=0; i<2; ++i) for (uint j=0; j<cols/16; ++j) simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *scratch = reinterpret_cast<threadgroup float *>(xs) + sg*64;
    for (uint i=0; i<2; ++i) {
        uint first = row+r+8*i;
        if (first >= d.x) continue;
        for (uint j=0; j<cols/16; ++j) {
            uint base = first*d.z+col+c+8*j;
            device float *dst = y+base;
#if TENSIL_FUSED
            simdgroup_store(sums[i][j], scratch, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p=lane; p<8*min(8u,d.x-first); p+=32) {
                uint idx = (p/8)*d.z+p%8;
                dst[idx] = max(0.f,scratch[p]+skip[base+idx]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
#else
            if (first+8 <= d.x) simdgroup_store(sums[i][j], dst, d.z);
            else {
                simdgroup_store(sums[i][j], scratch, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint p=lane; p<8*(d.x-first); p+=32) dst[(p/8)*d.z+p%8] = scratch[p];
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
#endif
        }
    }
}
)";

#include "mlp_geometry.inc"
#include "gemv.inc"

struct Bf16Gemm;

enum class Route { Device, M5Max, M1Max, M1, Generic };

struct RouteMode { Route route; bool capability; };

// Debug override: TENSIL_METAL_ROUTE=m5max|m1max|m1|generic forces a gated route regardless of the
// device's name and GPU families. m1 is the base Apple M1 (Apple7); generic is an unnamed Apple9 GPU.
// capability, alone or joined with +, gates decode kernels on GPU family instead of device name.
static RouteMode routeMode() {
    static const RouteMode mode = [] {
        RouteMode m{Route::Device, false};
        const char *env = std::getenv("TENSIL_METAL_ROUTE");
        if (!env) return m;
        NSArray<NSString *> *parts = [@(env) componentsSeparatedByString:@"+"];
        for (NSString *part in parts) {
            if ([part isEqualToString:@"m5max"]) m.route = Route::M5Max;
            else if ([part isEqualToString:@"m1max"]) m.route = Route::M1Max;
            else if ([part isEqualToString:@"m1"]) m.route = Route::M1;
            else if ([part isEqualToString:@"generic"]) m.route = Route::Generic;
            else if ([part isEqualToString:@"capability"]) m.capability = true;
            else NSLog(@"ignoring TENSIL_METAL_ROUTE part %@", part);
        }
        return m;
    }();
    return mode;
}

static Route forcedRoute() { return routeMode().route; }

extern "C" bool tensil_metal_capability() { return routeMode().capability; }

static bool isGpu(id<MTLDevice> device, NSString *name, NSString *architecture) {
    switch (forcedRoute()) {
    case Route::M5Max: return [name isEqualToString:@"Apple M5 Max"];
    case Route::M1Max: return [name isEqualToString:@"Apple M1 Max"];
    case Route::M1: return [name isEqualToString:@"Apple M1"];
    case Route::Generic: return false;
    case Route::Device: break;
    }
    if (@available(macOS 14.0, *))
        return [device.name isEqualToString:name] && [device.architecture.name isEqualToString:architecture];
    return false;
}

static id<MTLDevice> sharedDevice();

// TENSIL_M1_PREFILL=mlp|scan4|m1max lends base M1 the M1 Max prefill kernels; they were tuned on M1 Max.
// mlp alone also lends Apple M2 the direct MLP tile, which gave M2 byte-identical rows. Any other value, or
// any value on a GPU that is neither a base M1 (or M2 for mlp) nor forced to TENSIL_METAL_ROUTE=m1, makes
// every run fail.
static bool m1PrefillInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_M1_PREFILL");
        if (!mode) return false;
        if (strcmp(mode, "mlp") && strcmp(mode, "scan4") && strcmp(mode, "m1max")) {
            NSLog(@"invalid TENSIL_M1_PREFILL=%s: expected mlp, scan4 or m1max", mode);
            return true;
        }
        if (!isGpu(sharedDevice(), @"Apple M1", @"applegpu_g13g") &&
            !(!strcmp(mode, "mlp") && isGpu(sharedDevice(), @"Apple M2", @"applegpu_g14g"))) {
            NSLog(@"TENSIL_M1_PREFILL=%s needs a base Apple M1, Apple M2 for mlp, or TENSIL_METAL_ROUTE=m1", mode);
            return true;
        }
        return false;
    }();
    return invalid;
}

// metal.rs: the base M2's prefill default after its one check, false under TENSIL_M2_PREFILL or after a failed
// check. It defaults to TENSIL_POST_QKV=prefill and, with TENSIL_M1_PREFILL unset, to mlp's expand16 and fused gate_up
// at 512 rows with the stock down (TENSIL_M1_PREFILL=mlp with TENSIL_M2_MLP_DOWN=tile), including mlp_k64 at 32 rows.
#ifdef TENSIL_METAL_BENCH
// The standalone benchmark links no Rust, so the default reads as off and every part keeps the stock route.
extern "C" bool tensil_metal_m2_prefill(void) { return false; }
extern "C" unsigned tensil_metal_m2_prefill_state(void) { return 0; }
#else
extern "C" bool tensil_metal_m2_prefill(void);
extern "C" unsigned tensil_metal_m2_prefill_state(void);
#endif

static bool m2KhMlp() {
    static const bool unset = !std::getenv("TENSIL_M1_PREFILL");
    return unset && tensil_metal_m2_prefill();
}

// TENSIL_M2_PREFILL=stock keeps today's route on the base M2; any other value makes every run fail.
static bool m2PrefillInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_M2_PREFILL");
        if (!mode || !strcmp(mode, "stock")) return false;
        NSLog(@"invalid TENSIL_M2_PREFILL=%s: expected stock", mode);
        return true;
    }();
    return invalid;
}

static bool m1Prefill(id<MTLDevice> device, const char *part) {
    static const char *mode = std::getenv("TENSIL_M1_PREFILL");
    if (!mode) return !strcmp(part, "mlp") && m2KhMlp();
    return !m1PrefillInvalid() && (!strcmp(mode, part) || !strcmp(mode, "m1max")) &&
        (isGpu(device, @"Apple M1", @"applegpu_g13g") ||
         (!strcmp(part, "mlp") && !strcmp(mode, "mlp") && isGpu(device, @"Apple M2", @"applegpu_g14g")));
}

// TENSIL_M2_MLP_DOWN=tile, with TENSIL_M1_PREFILL=mlp on an Apple M2 (or TENSIL_METAL_ROUTE=m1), keeps mlp's
// expand16 gate and up and fused gate_up_prefill at 512 rows but runs the 512-row down projection on the stock route
// instead of mlp_k64. Any other value, or the switch without mlp on such a GPU, makes every run fail.
static bool m2MlpDownInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_M2_MLP_DOWN");
        if (!mode) return false;
        if (strcmp(mode, "tile")) {
            NSLog(@"invalid TENSIL_M2_MLP_DOWN=%s: expected tile", mode);
            return true;
        }
        const char *prefill = std::getenv("TENSIL_M1_PREFILL");
        if (!prefill || strcmp(prefill, "mlp") || m1PrefillInvalid() ||
            !(forcedRoute() == Route::M1 || isGpu(sharedDevice(), @"Apple M2", @"applegpu_g14g"))) {
            NSLog(@"TENSIL_M2_MLP_DOWN=tile needs TENSIL_M1_PREFILL=mlp on an Apple M2 or TENSIL_METAL_ROUTE=m1");
            return true;
        }
        return false;
    }();
    return invalid;
}

static bool m2MlpDownTile() {
    static const bool set = std::getenv("TENSIL_M2_MLP_DOWN"), on = set && !m2MlpDownInvalid();
    return set ? on : m2KhMlp();
}

// TENSIL_POST_QKV=prefill runs the fused Q/K/V bias, RoPE, view and append kernel on 32- and 512-row prefill on
// any Apple7 GPU, as M5 Max does, and on one-row decode on capability routes and on M5 Max under
// TENSIL_M5_P512_SWIGLU=1; every output keeps its summation order. Any other value makes every run fail.
static bool postQkvInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_POST_QKV");
        if (!mode || !strcmp(mode, "prefill")) return false;
        NSLog(@"invalid TENSIL_POST_QKV=%s: expected prefill", mode);
        return true;
    }();
    return invalid;
}

extern "C" bool tensil_metal_post_qkv_prefill() {
    static const bool set = std::getenv("TENSIL_POST_QKV"), on = set && !postQkvInvalid();
    return set ? on : tensil_metal_m2_prefill();
}

static bool hasFamily(id<MTLDevice> device, MTLGPUFamily family) {
    const auto route = forcedRoute();
    const auto top = route == Route::M5Max ? 10 : route == Route::M1Max || route == Route::M1 ? 7 : route == Route::Generic ? 9 : 0;
    const auto apple = long(family) - long(MTLGPUFamilyApple1) + 1;
    if (top && apple >= 1 && apple <= 10) return apple <= top;
    return [device supportsFamily:family];
}

struct ResidualPlan {
    id<MTLComputePipelineState> project;
    id<MTLComputePipelineState> vec;
    id<MTLComputePipelineState> tile;
    id<MTLBuffer> weights;
    id<MTLBuffer> scales;
    id<MTLBuffer> nvTable;
    unsigned groups, width, minTileRows, tileCols, vecCols;
    id<MTLComputePipelineState> expansion;
    id<MTLComputePipelineState> singleDown;
    size_t weightOffset;
    id<MTLComputePipelineState> mlpP512;
    id<MTLComputePipelineState> expand16;
    id<MTLComputePipelineState> gateUpPrefill;
    id<MTLComputePipelineState> gemv;
    id<MTLComputePipelineState> gate32;
    const Bf16Gemm *bf16Gemm;
    // A dense BF16-weight projection prepared for WorkingPrecision::Bf16Inputs.
    bool bf16Wanted;
    // Opt-in decode GEMVs, built at prepare: the residual-adding kernel under
    // TENSIL_METAL_FUSE_RESIDUAL=1 and the 16-byte-load kernel under TENSIL_DECODE_GEMV=wide4.
    id<MTLComputePipelineState> gemvResidual;
    id<MTLComputePipelineState> gemvWide;
    unsigned narrowCols;
    id<MTLComputePipelineState> one;
    // project_tile's switches for `tile`, or 0 without one: TILE_COLS, then MX, GROUP_LOAD, FUSED and BF16
    // from bit 8.
    unsigned tileVariant;
    id<MTLComputePipelineState> gemvQkv;
    // `project`'s kernel for tensil_metal_plan_kernels, or 0 without one: 1 project_f32, 2 over BF16, 3
    // project_fp4 over MXFP4, 4 over NVFP4, 8 + bits project_int.
    unsigned projectVariant;
    // TENSIL_FP32_SPLITK's partial and sum kernels for this projection, set while it prepares; nil when off.
    id<MTLComputePipelineState> splitkPartial, splitkSum;
    // The projection's shape and rows would take TENSIL_M5_PREFILL_GEMM=fp16x2, whether or not the expansion
    // and fp16x2 pipelines it needs built.
    bool fp16x2Site;
    // `tile` built in TENSIL_TILE_BANDS order, nil when off.
    id<MTLComputePipelineState> banded;
    // TENSIL_P32_SPLITK's split project_tile and its reduce, and the parts it cuts K into; nil and 0 when off.
    id<MTLComputePipelineState> p32Split, p32Sum;
    unsigned p32Parts;
    id<MTLComputePipelineState> m2Tile;
    // m2MlpDownTile() as the plan prepared, so its runs keep the MLP route it was built for.
    bool mlpDownTile;
#ifdef TENSIL_METAL_TEST_HOOKS
    id<MTLComputePipelineState> generatedDown = nil;
#endif
    // The base M2's generated prefill or joined gate/up tile.
    id<MTLComputePipelineState> khTile = nil;
    // The 10-core base M2's generated tile for one-row Q, K, V, O and the head; joined gate and up keep khTile.
    id<MTLComputePipelineState> oneTile = nil;
};

// Prefill MLP kernels (1536 <-> 8960 at 32 rows or more) by dispatch, for the route record.
enum MlpKernel { MlpExpansion, MlpExpand16, MlpK64, MlpGate32, MlpTile, MlpProject, MlpGateUpPrefill, MlpVec, MlpBf16Gemm,
                 MlpBf16SwiGlu, MlpStrictSwiGlu, MlpP512Limbs, MlpFp16x2SwiGlu, MlpFp16x2Down, MlpKernels };
static const char *const mlpKernelNames[MlpKernels] = {"expansion", "expand16", "mlp_k64", "gate_p32_tile32", "project_tile",
                                                       "project", "gate_up_prefill", "project_vec", "bf16_gemm", "bf16_swiglu",
                                                       "strict_swiglu", "p512_swiglu_limbs", "fp16x2_swiglu", "fp16x2_down"};
static std::atomic_uint mlpKernelRuns[MlpKernels], generatedLimbRuns;
static std::atomic_uint qkvTileRuns;
static std::atomic_uint p32SplitRuns, p32SplitAdds;

static id<MTLComputePipelineState> rowPipeline(unsigned kind);
static MTLCompileOptions *rowMathOptions();

// TENSIL_QKV32=tile16|tile32 runs 32-row projections from 1536 inputs to 256 or 1536 outputs, such as Q, K
// and V at P32, with 16- or 32-column tiles instead of 64, for more threadgroups; each output keeps its
// summation order. Any other value makes every run fail. Expansion is chosen before narrow, so on M5 Max, where
// expansion claims Q, K, V and O, it changes nothing.
static unsigned qkv32Cols() {
    static const unsigned cols = [] {
        const char *mode = std::getenv("TENSIL_QKV32");
        if (!mode) return 0u;
        if (!strcmp(mode, "tile16")) return 16u;
        if (!strcmp(mode, "tile32")) return 32u;
        NSLog(@"invalid TENSIL_QKV32=%s: expected tile16 or tile32", mode);
        return ~0u;
    }();
    return cols;
}

// TENSIL_TILE_BANDS=1..16 runs project_tile over more than 32 rows of BF16 weights band by band: each band of
// that many 64-column tiles covers every row tile before the next band starts, so its weights stay in cache
// instead of every row tile streaming the whole matrix from memory. Each output keeps its summation order. Any
// other value, or a banded pipeline that does not build, fails preparation.
static unsigned tileBands() {
    static const unsigned bands = [] {
        const char *mode = std::getenv("TENSIL_TILE_BANDS");
        if (!mode) return 0u;
        char *end = nullptr;
        const long n = strtol(mode, &end, 10);
        if (*mode && !*end && n >= 1 && n <= 16) return unsigned(n);
        NSLog(@"invalid TENSIL_TILE_BANDS=%s: expected 1 to 16", mode);
        return ~0u;
    }();
    return bands;
}
static std::atomic_uint bandedTileRuns;

static bool projectionRows(unsigned inputs, unsigned width, unsigned first, unsigned last) {
    if (inputs != 1536) return false;
    const auto fits = [=](unsigned lo, unsigned hi) {
        return (uint64_t(std::max(first, lo))+31)/32*32 <= std::min(last, hi);
    };
    if (width == 256) return fits(32,160) || fits(448,512);
    return width == 1536 && fits(32,192);
}

// Only in builds with TENSIL_METAL_TEST_HOOKS=1, for tests: bit 0 treats the M5 Max MPP pipelines (strict SwiGLU,
// fp16x2 and the limbs) and the expansion pipeline as not built, bit 1 treats the shared gate_up_prefill point
// pipeline as limited to 255 threads.
#ifdef TENSIL_METAL_TEST_HOOKS
static std::atomic_uint m5Fail;
extern "C" void tensil_metal_test_m5_fail(unsigned bits) { m5Fail = bits; }
#else
constexpr unsigned m5Fail = 0;
#endif

static id<MTLComputePipelineState> expansionPipeline(id<MTLDevice> device) {
    if (m5Fail & 1) return nil;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (!hasFamily(device, MTLGPUFamilyApple10)) return nil;
        auto opts = [MTLCompileOptions new];
        opts.languageVersion = MTLLanguageVersion4_0;
        opts.mathMode = MTLMathModeSafe;
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:@R"(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void expand(device float *x [[buffer(0)]], device bfloat *w [[buffer(2)]],
                   device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]],
                   uint2 g [[threadgroup_position_in_grid]]) {
    int m = d.x, k = d.y, n = d.z;
    auto a = tensor(x, dextents<int,2>{k,m}, array<int,2>{1,k});
    auto b = tensor(w, dextents<int,2>{k,n}, array<int,2>{1,k});
    auto c = tensor(y, dextents<int,2>{n,m}, array<int,2>{1,n});
    auto at = a.slice(0,32*g.y);
    auto bt = b.slice(0,32*g.x);
    auto ct = c.slice(32*g.x,32*g.y);
    constexpr auto shape = matmul2d_descriptor(32,32,int(dynamic_extent),false,true,false);
    matmul2d<shape,execution_simdgroups<4>> op;
    op.run(at,bt,ct);
}
)" options:opts error:&err];
        auto fn = [lib newFunctionWithName:@"expand"];
        auto p = makePipeline(device, fn, &err, false);
        if (!p) NSLog(@"Expansion MPP: %@",err);
        else count(1);
        return p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 128 ? p : nil;
    }
#endif
    return nil;
}

#include "bf16_gemm.inc"

static id<MTLDevice> sharedDevice() {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device.hasUnifiedMemory ? device : nil;
}

extern "C" bool tensil_metal_m5_max() {
    static const bool supported = [] {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) {
            auto device = sharedDevice();
            return isGpu(device, @"Apple M5 Max", @"applegpu_g17s");
        }
#endif
        return false;
    }();
    return supported;
}

static bool prefill32OnlyInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_PREFILL_32_ONLY");
        if (!mode || !strcmp(mode, "1")) return false;
        NSLog(@"invalid TENSIL_PREFILL_32_ONLY=%s: expected 1", mode);
        return true;
    }();
    return invalid;
}

extern "C" bool tensil_metal_prefill_32_only() {
    static const bool enabled = [] {
        const char *mode = std::getenv("TENSIL_PREFILL_32_ONLY");
        return mode && !strcmp(mode,"1") && tensil_metal_m5_max();
    }();
    return enabled;
}

static bool checkExpand16Layout(id<MTLComputePipelineState> pipeline) {
    // The fragment's two elements per lane have no portable row/column mapping.
    struct Tile { float x[64][16]; uint16_t w[64][16]; float y[64][64]; };
    auto buffer = [pipeline.device newBufferWithLength:sizeof(Tile) options:MTLResourceStorageModeShared];
    if (!buffer) return false;
    count(0);
    auto tile = static_cast<Tile *>(buffer.contents);
    std::memset(tile, 0, sizeof(Tile));
    for (unsigned i = 0; i < 64; ++i) {
        tile->x[i][i%16] = 1.f;
        for (unsigned k = 0; k < 16; ++k) tile->w[i][k] = 0x3f80 + 16*i + k;
    }
    auto queue = [pipeline.device newCommandQueue];
    auto cb = [queue commandBuffer];
    if (!cb) return false;
    count(2);
    auto enc = [cb computeCommandEncoder];
    if (!enc) return false;
    count(3);
    bindPipeline(enc, pipeline);
    [enc setBuffer:buffer offset:0 atIndex:0];
    [enc setBuffer:buffer offset:offsetof(Tile, w) atIndex:2];
    [enc setBuffer:buffer offset:offsetof(Tile, y) atIndex:3];
    const unsigned dims[] = {64,16,64,0};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    for (unsigned r = 0; r < 64; ++r) for (unsigned c = 0; c < 64; ++c) {
        const uint32_t bits = (0x3f80u + 16*c + r%16) << 16;
        if (std::memcmp(&tile->y[r][c], &bits, sizeof(bits))) return false;
    }
    return true;
}

extern "C" void *tensil_metal_buffer(size_t bytes, void **contents) {
    @autoreleasepool {
        auto device = sharedDevice();
        id<MTLBuffer> buffer = bytes <= device.maxBufferLength
            ? [device newBufferWithLength:bytes options:MTLResourceStorageModeShared] : nil;
        if (buffer) {
            std::memset(buffer.contents, 0, bytes);
            count(0);
        }
        *contents = buffer.contents;
        return (__bridge_retained void *)buffer;
    }
}

extern "C" void tensil_metal_drop_buffer(void *buffer) {
    @autoreleasepool {
        CFRelease(buffer);
    }
}

static NSString *const copyShader = @R"msl(
#include <metal_stdlib>
using namespace metal;
inline uint cast_bits(uint value, uint from, uint to) {
    if (from == to) return value;
    if (from == 0) {
        float f = as_type<float>(value);
        if (isnan(f)) return 0;
        if (to == 2) {
            if (f <= -0x1p31f) return 0x80000000u;
            if (f >= 0x1p31f) return 0x7fffffffu;
            return as_type<uint>(int(f));
        }
        if (f <= 0.f) return 0;
        if (to == 1 && f >= 0x1p32f) return 0xffffffffu;
        if (to == 3 && f >= 65536.f) return 65535;
        if (to == 4 && f >= 256.f) return 255;
        return uint(f);
    }
    if (to == 0) return as_type<uint>(from == 2 ? float(as_type<int>(value)) : float(value));
    return value;
}

kernel void strided_copy(device const uchar *input [[buffer(0)]], device uchar *output [[buffer(1)]],
                         device const ulong *layout [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    ulong src = layout[0];
    uint row = i;
    for (uint axis = uint(layout[1]); axis > 0; --axis) {
        ulong base = 5 + 2*ulong(axis-1);
        uint extent = uint(layout[base]);
        // Unsigned arithmetic preserves signed strides modulo 2^64; Rust bounds the final index.
        src += ulong(row%extent)*layout[base+1];
        row /= extent;
    }
    uint from = uint(layout[2]), to = uint(layout[3]);
    uint value = from == 4 ? input[src] : from == 3 ? reinterpret_cast<device const ushort *>(input)[src]
                                                   : reinterpret_cast<device const uint *>(input)[src];
    if (layout[4]) value = cast_bits(value, from, to);
    if (to == 4) output[i] = uchar(value);
    else if (to == 3) reinterpret_cast<device ushort *>(output)[i] = ushort(value);
    else reinterpret_cast<device uint *>(output)[i] = value;
}
)msl";

struct CopyPlan {
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> layout;
};

struct MlpPipelines {
    id<MTLComputePipelineState> reset, decompose, multiply, fallback, point;
};

struct Workspace {
    id<MTLCommandQueue> queue;
    id<MTLBuffer> limbs, limbGuard;
    id<MTLBuffer> vTags;
    id<MTLComputePipelineState> tagWriter, tagAttention;
    id<MTLBuffer> split;
    id<MTLCommandBuffer> open;
    id<MTLBuffer> halves;
    // The split-decode pipelines a plan reserved this workspace with: generated ones, or null for stock.
    const void *splitPipes;
    id<MTLBuffer> splitk;
};

// TENSIL_DECODE_ONE_CB=1: a submitted stage run on a workspace with nothing pending is committed at
// once so the GPU starts; later runs encode into one open command buffer, committed when the pending
// list is drained or before another command buffer on the queue. A token's runs then take two
// command buffers. A run that can fail mid-encode keeps a command buffer of its own, so none of its
// dispatches run. A shared command buffer that fails fails every run encoded into it, and
// Error::Submission names the first. Any value other than 1 makes every stage run fail.
static bool oneCommandBufferInvalid() {
    static const bool invalid = [] {
        const char *v = std::getenv("TENSIL_DECODE_ONE_CB");
        if (!v || !strcmp(v,"1")) return false;
        NSLog(@"invalid TENSIL_DECODE_ONE_CB=%s: expected 1", v);
        return true;
    }();
    return invalid;
}

static bool oneCommandBuffer() {
    static const bool on = std::getenv("TENSIL_DECODE_ONE_CB") && !oneCommandBufferInvalid();
    return on;
}

static void flushOpen(Workspace &ws) {
    if (ws.open && ws.open.status == MTLCommandBufferStatusNotEnqueued) [ws.open commit];
    ws.open = nil;
}

// Runs outside the pending lock may start only after their caller drained the workspace, which
// commits the open command buffer.
static bool drained(const Workspace &ws) {
    if (!ws.open || ws.open.status != MTLCommandBufferStatusNotEnqueued) return true;
    NSLog(@"Metal run started while a batched command buffer is open");
    return false;
}

static MlpPipelines makeMlpPipelines(id<MTLDevice> device) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        if (!hasFamily(device, MTLGPUFamilyApple10) || !isGpu(device, @"Apple M5 Max", @"applegpu_g17s")) return {};
        auto options = [MTLCompileOptions new];
        options.languageVersion = MTLLanguageVersion4_0;
        options.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        auto library = [device newLibraryWithSource:@R"msl(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void mlp_decompose(device const uint *input [[buffer(0)]], device bfloat *planes [[buffer(1)]],
                          constant uint4 &dims [[buffer(2)]],
                          device atomic_uint *bad [[buffer(3)]],
                          uint index [[thread_position_in_grid]]) {
    const uint plane = dims.x*dims.y;
    const uint bits = input[index];
    uint magnitude = bits & 0x7fffffffu;
    uint exponent = magnitude >> 23;
    // Keep all nonzero residuals normal and the rounded high limb finite.
    if (magnitude && (exponent < 32 || exponent > 245)) {
        atomic_store_explicit(bad,1u,memory_order_relaxed);
        return;
    }
    float remaining = as_type<float>(bits);
    for (uint i = 0; i < dims.w; ++i) {
        const bfloat rounded = bfloat(remaining);
        planes[index+i*plane] = rounded;
        remaining -= float(rounded);
    }
    if (as_type<uint>(remaining)&0x7fffffffu) atomic_store_explicit(bad,1u,memory_order_relaxed);
}

kernel void mlp_local_three(device bfloat *planes [[buffer(0)]], device bfloat *weights [[buffer(1)]],
                               device float *output [[buffer(2)]], constant uint4 &dims [[buffer(3)]],
                               device atomic_uint *bad [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]]) {
    if (atomic_load_explicit(bad,memory_order_relaxed)) return;
    const int rows = dims.x, inputs = dims.y, outputs = dims.z, plane = rows*inputs;
    const int row = group.y*64, col = group.x*128;
    auto activation = tensor(planes, dextents<int,2>{inputs,rows}, array<int,2>{1,inputs});
    auto filter = tensor(weights, dextents<int,2>{inputs,outputs}, array<int,2>{1,inputs});
    auto product = tensor(output, dextents<int,2>{outputs,rows}, array<int,2>{1,outputs});
    constexpr auto block = matmul2d_descriptor(64,128,256,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<block,execution_simdgroups<8>> multiply;
    using A = remove_addrspace_t<decltype(activation.slice(0,row))>;
    using W = remove_addrspace_t<decltype(filter.slice(0,col))>;
    auto hi = multiply.template get_destination_cooperative_tensor<A,W,float>();
    auto mid = multiply.template get_destination_cooperative_tensor<A,W,float>();
    auto lo = multiply.template get_destination_cooperative_tensor<A,W,float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < hi.get_capacity(); ++i) hi[i] = mid[i] = lo[i] = 0.f;
    for (int k = 0; k < inputs; k += 256) {
        auto w = filter.slice(k,col);
        auto midPlane = tensor(planes+plane, dextents<int,2>{inputs,rows}, array<int,2>{1,inputs});
        auto loPlane = tensor(planes+2*plane, dextents<int,2>{inputs,rows}, array<int,2>{1,inputs});
        auto highTile = activation.slice(k,row);
        auto midTile = midPlane.slice(k,row);
        auto lowTile = loPlane.slice(k,row);
        multiply.run(highTile,w,hi);
        multiply.run(midTile,w,mid);
        multiply.run(lowTile,w,lo);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < hi.get_capacity(); ++i) lo[i] = ((0.f+lo[i])+mid[i])+hi[i];
    auto dst = product.slice(col,row);
    lo.store(dst);
}
kernel void mlp_guard_reset(device atomic_uint *bad [[buffer(0)]]) {
    atomic_store_explicit(bad,0u,memory_order_relaxed);
}

kernel void mlp_native_fallback(device float *x [[buffer(0)]], device bfloat *w [[buffer(1)]],
                               device float *y [[buffer(2)]], device atomic_uint *bad [[buffer(3)]],
                               uint2 g [[threadgroup_position_in_grid]]) {
    if (!atomic_load_explicit(bad,memory_order_relaxed)) return;
    auto a = tensor(x,dextents<int,2>{1536,512},array<int,2>{1,1536});
    auto b = tensor(w,dextents<int,2>{1536,8960},array<int,2>{1,1536});
    auto c = tensor(y,dextents<int,2>{8960,512},array<int,2>{1,8960});
    auto lhs = a.slice(0,32*g.y);
    auto rhs = b.slice(0,32*g.x);
    auto dst = c.slice(32*g.x,32*g.y);
    constexpr auto shape = matmul2d_descriptor(32,32,int(dynamic_extent),false,true,false);
    matmul2d<shape,execution_simdgroups<4>> op;
    op.run(lhs,rhs,dst);
}
)msl" options:options error:&error];
        if (!library) NSLog(@"M5 P512 SwiGLU limbs unavailable: library: %@", error.localizedDescription);
        auto pipeline = [&](NSString *name) -> id<MTLComputePipelineState> {
            auto fn = [library newFunctionWithName:name];
            NSError *pipelineError = nil;
            auto p = makePipeline(device, fn, &pipelineError, false);
            if (p) count(1);
            if (p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 256) return p;
            if (library) NSLog(@"M5 P512 SwiGLU limbs unavailable: %@: %@", name,
                               pipelineError.localizedDescription ?: @"missing or incompatible pipeline");
            return nil;
        };
        return {pipeline(@"mlp_guard_reset"), pipeline(@"mlp_decompose"),
                pipeline(@"mlp_local_three"), pipeline(@"mlp_native_fallback"), rowPipeline(13)};
    }
#endif
    return {};
}

static const MlpPipelines &mlpPipelines() {
    static const auto p = makeMlpPipelines(sharedDevice());
    return p;
}

static bool mlpComplete(const MlpPipelines &p) {
    const auto point = m5Fail & 2 ? 255 : p.point.maxTotalThreadsPerThreadgroup;
    return !(m5Fail & 1) && p.reset && p.decompose && p.multiply && p.fallback && point >= 256;
}

// The stock P512 limb set, built once per process; null where it does not build.
static const MlpPipelines *stockMlp() {
    const auto &p = mlpPipelines();
    return mlpComplete(p) ? &p : nullptr;
}

extern "C" bool tensil_metal_mlp_stock() {
    @autoreleasepool { return stockMlp() != nullptr; }
}

// True when TENSIL_M5_P512_SWIGLU=1's limbs would run here, on an M5 Max, but a stock pipeline they need, the
// shared gate_up_prefill point kernel included, did not build, or this build's SDK cannot build them. The
// generated set needs the stock one too.
extern "C" bool tensil_metal_mlp_missing() {
    @autoreleasepool { return tensil_metal_m5_max() && !stockMlp(); }
}

// The limb set a plan runs: the stock set, or with `generated` (mlp_guard_reset, mlp_decompose, mlp_local_three,
// mlp_native_fallback and gate_up_prefill, in that order) the generated one. Null without a stock set, or
// when the generated set is rejected.
extern "C" const void *tensil_metal_mlp_set(void *const *generated) {
    @autoreleasepool {
        if (!stockMlp() || !generated) return stockMlp();
        static const MlpPipelines *built = [&]() -> const MlpPipelines * {
            auto device = sharedDevice();
            id<MTLComputePipelineState> k[5];
            for (unsigned i = 0; i < 5; ++i) {
                k[i] = (__bridge id<MTLComputePipelineState>)generated[i];
                if (k[i].threadExecutionWidth != 32 || k[i].maxTotalThreadsPerThreadgroup < (i == 3 ? 128 : 256) ||
                    k[i].staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) return nullptr;
            }
            return new MlpPipelines{k[0], k[1], k[2], k[3], k[4]};
        }();
        return built;
    }
}

// The limb buffers every set shares. False when they could not be made for a generated set; the stock set
// then keeps the unfused route.
extern "C" bool tensil_metal_reserve_mlp(Workspace *ws, const void *set) {
    @autoreleasepool {
        if (ws->limbs) return true;
        auto device = ws->queue.device;
        const auto storage = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked;
        auto guard = [device newBufferWithLength:sizeof(uint32_t) options:storage];
        auto planes = [device newBufferWithLength:512*1536*3*sizeof(uint16_t) options:storage];
        if (!guard || !planes) return set == stockMlp();
        count(0);
        count(0);
        ws->limbGuard = guard;
        ws->limbs = planes;
        return true;
    }
}

extern "C" void *tensil_metal_workspace_new() {
    @autoreleasepool {
        auto queue = [sharedDevice() newCommandQueue];
        if (!queue) return nullptr;
        return new Workspace{queue};
    }
}

// Grows the workspace's split-K planes to `bytes`, the most one batch's split projections need.
extern "C" void tensil_metal_reserve_splitk(Workspace *ws, size_t bytes) {
    @autoreleasepool {
        if (ws->splitk.length >= bytes) return;
        auto grown = [ws->queue.device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
        if (!grown) return;
        ws->splitk = grown;
        count(0);
    }
}

extern "C" void tensil_metal_workspace_drop(void *workspace) {
    @autoreleasepool { delete static_cast<Workspace *>(workspace); }
}

extern "C" void *tensil_metal_copy_prepare(uint32_t rank, const uint32_t *shape, const int64_t *strides,
                                           uint64_t offset, uint32_t input_dtype, uint32_t output_dtype,
                                           uint32_t numeric_cast, const char *source) {
    @autoreleasepool {
        auto device = sharedDevice();
        size_t bytes = (5+2*size_t(rank))*sizeof(uint64_t);
        constexpr unsigned widths[] = {4,4,4,2,1};
        if (!device || bytes > device.maxBufferLength || input_dtype > 4 || output_dtype > 4 ||
            numeric_cast > 1 || (!numeric_cast && widths[input_dtype] != widths[output_dtype])) return nullptr;
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        NSError *err = nil;
        auto lib = source ? [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:rowMathOptions() error:&err]
                          : [device newLibraryWithSource:copyShader options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return nullptr; }
        auto pipeline = makePipeline(device, [lib newFunctionWithName:@"strided_copy"], &err, source != nullptr);
        if (!pipeline) { NSLog(@"%@", err); return nullptr; }
        count(1);
        auto layout = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!layout) return nullptr;
        count(0);
        auto data = static_cast<uint64_t *>(layout.contents);
        *data++ = offset;
        *data++ = rank;
        *data++ = input_dtype;
        *data++ = output_dtype;
        *data++ = numeric_cast;
        for (uint32_t axis = 0; axis < rank; ++axis) {
            *data++ = shape[axis];
            *data++ = static_cast<uint64_t>(strides[axis]);
        }
        return new CopyPlan{pipeline, layout};
    }
}

static void encodeCopy(id<MTLComputeCommandEncoder> enc, const CopyPlan *plan, id<MTLBuffer> input, id<MTLBuffer> output, uint32_t n) {
    bindPipeline(enc, plan->pipeline);
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:output offset:0 atIndex:1];
    [enc setBuffer:plan->layout offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(n,plan->pipeline.threadExecutionWidth),1,1)];
}

extern "C" bool tensil_metal_copy_run(void *plan, void *workspace, void *input, void *output, uint32_t n) {
    @autoreleasepool {
        if (!drained(*static_cast<Workspace *>(workspace))) return false;
        auto cb = [static_cast<Workspace *>(workspace)->queue commandBuffer];
        if (!cb) return false;
        count(2);
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        count(3);
        encodeCopy(enc, static_cast<const CopyPlan *>(plan), (__bridge id<MTLBuffer>)input, (__bridge id<MTLBuffer>)output, n);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return false; }
        return true;
    }
}

extern "C" void tensil_metal_copy_drop(void *plan) {
    @autoreleasepool { delete static_cast<CopyPlan *>(plan); }
}

struct MetalWeights { id<MTLBuffer> codes, scales, table; };

extern "C" MetalWeights *tensil_metal_upload_weights(const uint8_t *codes, size_t bytes, const uint8_t *scales,
        size_t scaleBytes, const float *nvTable, unsigned interleavedRows) {
    @autoreleasepool {
        auto device = sharedDevice();
        id<MTLBuffer> w;
        if (interleavedRows) {
            w = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!w) return nullptr;
            auto *dst = static_cast<uint8_t *>(w.contents);
            size_t stride = bytes / interleavedRows;
            for (size_t first = 0; first < interleavedRows; first += 32) {
                size_t lanes = MIN(size_t(32), interleavedRows-first);
                for (size_t k = 0; k < stride; ++k)
                    for (size_t j = 0; j < lanes; ++j)
                        dst[first*stride+k*lanes+j] = codes[(first+j)*stride+k];
            }
        } else {
            w = [device newBufferWithBytes:codes length:bytes options:MTLResourceStorageModeShared];
        }
        auto s = scaleBytes ? [device newBufferWithBytes:scales length:scaleBytes options:MTLResourceStorageModeShared] : nil;
        auto table = nvTable ? [device newBufferWithBytes:nvTable length:128*sizeof(float) options:MTLResourceStorageModeShared] : nil;
        if (w) count(0);
        if (s) count(0);
        if (table) count(0);
        if (!w || (scaleBytes && !s) || (nvTable && !table)) return nullptr;
        return new MetalWeights{w,s,table};
    }
}

extern "C" void tensil_metal_drop_weights(MetalWeights *weights) {
    @autoreleasepool { delete weights; }
}

static id<MTLComputePipelineState> gemvKernel(id<MTLDevice> device, MTLCompileOptions *options, NSString *name) {
    NSError *error = nil;
    auto source = [name isEqualToString:@"decode_gemv"] ? gemvShader : gemvExtraShader;
    auto lib = [device newLibraryWithSource:source options:options error:&error];
    auto fn = [lib newFunctionWithName:name];
    auto p = makePipeline(device, fn, &error, false);
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 256) {
        NSLog(@"%@ unavailable: %@", name, error.localizedDescription ?: @"incompatible pipeline");
        return nil;
    }
    count(1);
    return p;
}

enum class DecodeGemv { Default, Wide, Small, Mixed, Tile, Invalid };
static DecodeGemv decodeGemv() {
    static const auto choice = [] {
        const char *mode = std::getenv("TENSIL_DECODE_GEMV");
        if (!mode) return DecodeGemv::Default;
        if (!strcmp(mode,"wide4")) return DecodeGemv::Wide;
        if (!strcmp(mode,"wide4-small")) return DecodeGemv::Small;
        if (!strcmp(mode,"wide4-mixed")) return DecodeGemv::Mixed;
        if (!strcmp(mode,"tile")) return DecodeGemv::Tile;
        NSLog(@"invalid TENSIL_DECODE_GEMV=%s: expected wide4, wide4-small, wide4-mixed or tile", mode);
        return DecodeGemv::Invalid;
    }();
    return choice;
}

static bool wideDecodeGemv() {
    return decodeGemv() == DecodeGemv::Wide || decodeGemv() == DecodeGemv::Small || decodeGemv() == DecodeGemv::Mixed;
}

// TENSIL_METAL_FUSE_RESIDUAL=1 fuses a one-row projection's residual add into its GEMV. Any other
// value makes every run fail.
static bool fuseResidualInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_METAL_FUSE_RESIDUAL");
        if (!mode || (!strcmp(mode,"1") && decodeGemv() != DecodeGemv::Tile)) return false;
        NSLog(@"invalid TENSIL_METAL_FUSE_RESIDUAL=%s: expected 1 without TENSIL_DECODE_GEMV=tile", mode);
        return true;
    }();
    return invalid;
}

extern "C" bool tensil_metal_fuse_residual() {
    static const bool on = std::getenv("TENSIL_METAL_FUSE_RESIDUAL") && !fuseResidualInvalid();
    return on;
}

// TENSIL_DECODE_FUSE_QKV=1 ends a one-token K or V wide4 GEMV in its post_qkv when the graph proved
// the projection has no other reader.
static bool fuseQkvInvalid() {
    static const bool invalid = [] {
        const char *v = std::getenv("TENSIL_DECODE_FUSE_QKV");
        if (!v || (!strcmp(v,"1") && wideDecodeGemv())) return false;
        NSLog(@"invalid TENSIL_DECODE_FUSE_QKV=%s: expected 1, which needs TENSIL_DECODE_GEMV=wide4, wide4-small or wide4-mixed", v);
        return true;
    }();
    return invalid;
}

static bool fuseQkv() {
    static const bool on = std::getenv("TENSIL_DECODE_FUSE_QKV") && !fuseQkvInvalid();
    return on;
}

// TENSIL_M5_PREFILL_GEMM=fp16x2 runs the 32- and 512-row MLP projections of stage runs on M5 Max as two
// FP16 activation planes, each with a power-of-two scale per row, times the BF16 weights. Gate/up takes it
// only at strict_swiglu's site, which the planner marks in plans whose row range includes 512, so a
// 32-row gate/up uses it only in such plans; tensil_metal_run never does. Any other value makes every
// stage run fail.
static bool prefillGemmInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_M5_PREFILL_GEMM");
        if (!mode || !strcmp(mode, "fp16x2")) return false;
        NSLog(@"invalid TENSIL_M5_PREFILL_GEMM=%s: expected fp16x2", mode);
        return true;
    }();
    return invalid;
}

struct Fp16x2;
static const Fp16x2 *fp16x2();

extern "C" void tensil_metal_gemv_failed() { ++decodeGemvFailures; }

extern "C" ResidualPlan *tensil_metal_prepare(const MetalWeights *storage, unsigned format, unsigned inputs, unsigned width, unsigned minRows, unsigned maxRows, bool fused, void *shared, size_t weightOffset, bool bf16Inputs, unsigned *oneCols, unsigned gemvMiss, bool *gemvFailed) {
    @autoreleasepool {
        if (tileBands() == ~0u) return nullptr;
        auto device = sharedDevice();
        auto w = shared ? (__bridge id<MTLBuffer>)shared : storage->codes;
        auto scales = storage ? storage->scales : nil;
        auto nvTable = storage ? storage->table : nil;
        const bool bf16 = format == 1;
        const unsigned bits = format >= 2 && format <= 8 ? format : 0;
        NSError *err = nil;
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        const bool mx = scales && !nvTable && !bits;
        const unsigned groups = mx ? inputs/32 : nvTable ? inputs/16 : inputs;
        const unsigned minTileRows = fused ? 32 : (mx ? 4 : 1);
        const bool apple7 = hasFamily(device, MTLGPUFamilyApple7);
        const bool tiled = (mx || (!scales && inputs%32==0)) && width%64==0 && maxRows>=minTileRows && apple7;
        const bool vector = mx && !fused && apple7 && inputs>=128 && minRows<minTileRows;
        const bool wideVec = vector && inputs>=2048 && width>=2048 && width%4==0;
        unsigned vecCols = vector ? 1 : 0;
        const bool wideMx = tiled && mx && !fused && inputs>=768 && width>64;
        bool groupLoad = false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 120000
        if (@available(macOS 12.0, *)) {
            if (!hasFamily(device, MTLGPUFamilyApple8)) {
                groupLoad = wideMx;
                if (wideVec) vecCols = 4;
            }
        }
#endif
        unsigned tileCols = 64;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (hasFamily(device, MTLGPUFamilyApple10)) {
                if (wideMx) tileCols = width > inputs && maxRows <= 128 ? 16 : 32;
                if (wideVec) vecCols = 4;
            }
        }
#endif
        options.preprocessorMacros = @{@"TENSIL_FUSED": @(int(fused)), @"TENSIL_MX": @(int(mx)), @"TENSIL_NV": @(int(nvTable != nullptr)), @"TENSIL_BITS": @(bits), @"TENSIL_MX_VEC": @(vecCols), @"TENSIL_TILE_COLS": @(tileCols), @"TENSIL_GROUP_LOAD": @(int(groupLoad)), @"TENSIL_BF16": @(int(bf16))};
        auto lib = [device newLibraryWithSource:(tiled ? [shader stringByAppendingString:tileShader] : shader) options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return nullptr; }
        id<MTLComputePipelineState> tile = nil;
        const unsigned tileVariant = tileCols | mx << 8 | groupLoad << 9 | fused << 10 | bf16 << 11;
        if (tiled) {
            auto fn = [lib newFunctionWithName:@"project_tile"];
            tile = makePipeline(device, fn, &err, false, [NSString stringWithFormat:@"%x", tileVariant]);
            if (!tile) { NSLog(@"%@", err); return nullptr; }
            count(1);
            if (tile.threadExecutionWidth != 32 || tile.maxTotalThreadsPerThreadgroup < 128) tile = nil;
        }
        id<MTLComputePipelineState> vec = nil;
        if (vector) {
            auto fn = [lib newFunctionWithName:@"project_mx_vec"];
            if (fn) vec = makePipeline(device, fn, &err, false);
            if (vec) count(1);
            if (vec.threadExecutionWidth != 32 || vec.maxTotalThreadsPerThreadgroup < 32) vec = nil;
        }
        id<MTLComputePipelineState> project = nil;
        if (!vec || (!tile && maxRows>=minTileRows)) {
            auto name = bits ? @"project_int" : scales ? @"project_fp4" : @"project_f32";
            project = makePipeline(device, [lib newFunctionWithName:name], &err, false);
            if (!project) { NSLog(@"%@", err); return nullptr; }
            count(1);
        }
        id<MTLComputePipelineState> expansion = nil;
        const bool multirowDown = inputs == 8960 && width == 1536 &&
            (uint64_t(std::max(minRows, 32u))+31)/32*32 <= std::min(maxRows, 512u);
        const bool expands = bf16 && !fused && tiled && maxRows>=32 &&
            (width/4 >= inputs || multirowDown || projectionRows(inputs,width,minRows,maxRows)) &&
            uint64_t(width)*inputs <= INT32_MAX;
        const bool fp16x2Site = expands && !bf16Inputs && ((inputs == 1536 && width == 8960) || multirowDown);
        if (expands) {
            expansion = expansionPipeline(device);
            if (expansion) count(1);
            if (expansion && fp16x2Site) fp16x2();
        }
        id<MTLComputePipelineState> singleDown = nil;
        if (bf16 && !fused && tile && minRows <= 1 && inputs >= 4096 && inputs/4 >= width && uint64_t(inputs)*width <= INT32_MAX) {
            singleDown = makePipeline(device, [lib newFunctionWithName:@"project_dense_vec"], &err, false);
            if (singleDown.threadExecutionWidth != 32 || singleDown.maxTotalThreadsPerThreadgroup < 32) singleDown = nil;
            if (singleDown) count(1);
        }
        id<MTLComputePipelineState> mlpP512 = nil;
        id<MTLComputePipelineState> expand16 = nil;
        bool khSite = false;
        id<MTLComputePipelineState> gemv = nil, gemvResidual = nil, gemvWide = nil, gemvQkv = nil;
        id<MTLComputePipelineState> gate32 = nil, banded = nil;
        unsigned narrowCols = 32;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) {
            const bool rawBf16 = bf16 && !fused && !scales && !nvTable && !bits;
            const bool tiledBf16 = rawBf16 && tile && apple7;
            if (tiledBf16 && inputs == 1536 && width == 8960 && minRows <= 32 && maxRows >= 32 &&
                isGpu(device, @"Apple M1", @"applegpu_g13g")) {
                static auto pipeline = [&]() -> id<MTLComputePipelineState> {
                    MTLCompileOptions *opts = [options copy];
                    NSMutableDictionary *macros = [opts.preprocessorMacros mutableCopy];
                    macros[@"TENSIL_TILE_COLS"] = @32;
                    macros[@"project_tile"] = @"gate_p32_tile32";
                    opts.preprocessorMacros = macros;
                    NSError *error = nil;
                    auto library = [device newLibraryWithSource:[shader stringByAppendingString:tileShader] options:opts error:&error];
                    auto fn = [library newFunctionWithName:@"gate_p32_tile32"];
                    auto p = makePipeline(device, fn, &error, false);
                    if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128) {
                        NSLog(@"gate_p32_tile32 unavailable: %@", error.localizedDescription ?: @"missing or incompatible pipeline");
                        return nil;
                    }
                    count(1);
                    return p;
                }();
                gate32 = pipeline;
            }
            const unsigned qkvCols = qkv32Cols();
            if (qkvCols != 0 && qkvCols != ~0u && tiledBf16 && inputs == 1536 && (width == 256 || width == 1536) &&
                minRows <= 32 && maxRows >= 32) {
                static auto pipeline = [&]() -> id<MTLComputePipelineState> {
                    MTLCompileOptions *opts = [options copy];
                    NSMutableDictionary *macros = [opts.preprocessorMacros mutableCopy];
                    macros[@"TENSIL_TILE_COLS"] = @(qkvCols);
                    macros[@"project_tile"] = @"qkv_p32_tile";
                    opts.preprocessorMacros = macros;
                    NSError *error = nil;
                    auto library = [device newLibraryWithSource:[shader stringByAppendingString:tileShader] options:opts error:&error];
                    auto fn = [library newFunctionWithName:@"qkv_p32_tile"];
                    auto p = makePipeline(device, fn, &error, false);
                    if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128) {
                        NSLog(@"qkv_p32_tile unavailable: %@", error.localizedDescription ?: @"missing or incompatible pipeline");
                        return nil;
                    }
                    count(1);
                    return p;
                }();
                if (pipeline) {
                    gate32 = pipeline;
                    narrowCols = qkvCols;
                }
            }
            const unsigned bands = tileBands();
            if (bands != 0 && bands != ~0u && tiledBf16 && maxRows > 32) {
                static auto pipeline = [&]() -> id<MTLComputePipelineState> {
                    MTLCompileOptions *opts = [options copy];
                    NSMutableDictionary *macros = [opts.preprocessorMacros mutableCopy];
                    macros[@"TENSIL_TILE_BANDS"] = @(bands);
                    macros[@"project_tile"] = @"project_tile_banded";
                    opts.preprocessorMacros = macros;
                    NSError *error = nil;
                    auto library = [device newLibraryWithSource:[shader stringByAppendingString:tileShader] options:opts error:&error];
                    auto fn = [library newFunctionWithName:@"project_tile_banded"];
                    auto p = makePipeline(device, fn, &error, false);
                    if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128) {
                        NSLog(@"project_tile_banded unavailable: %@", error.localizedDescription ?: @"missing or incompatible pipeline");
                        return nil;
                    }
                    count(1);
                    return p;
                }();
                if (!pipeline) return nullptr;
                banded = pipeline;
            }
            const bool m1Max = isGpu(device, @"Apple M1 Max", @"applegpu_g13s");
            const bool wide = wideDecodeGemv() && (width < 4096 || decodeGemv() != DecodeGemv::Small);
            const bool anyBf16 = rawBf16 && (tensil_metal_capability() || (apple7 &&
                (m1Max || isGpu(device, @"Apple M5 Max", @"applegpu_g17s") || wideDecodeGemv())));
            if (anyBf16 && minRows <= 1 && ((inputs == 1536 && (width == 256 || width == 1536 || width == 8960 || width == 151936)) || (inputs == 8960 && width == 1536))) {
                // Tile has a different reduction order. Only an explicit request can select it here.
                if (decodeGemv() == DecodeGemv::Tile) {
                    if (!tile) return nullptr;
                    singleDown = nil;
                } else {
                    const bool qkv = wide && fuseQkv() && inputs == 1536 && (width == 256 || width == 1536);
                    const bool residual = !wide && tensil_metal_fuse_residual();
                    if (wide) {
                        static auto p = gemvMiss == 7 ? nil : gemvKernel(device, options, @"decode_gemv_wide4");
                        if (weightOffset % 16 == 0) gemvWide = p;
                    } else {
                        static auto p = gemvMiss == 5 ? nil : gemvKernel(device, options, @"decode_gemv");
                        gemv = p;
                    }
                    if (residual) {
                        static auto p = gemvMiss == 6 ? nil : gemvKernel(device, options, @"decode_gemv_residual");
                        gemvResidual = p;
                    }
                    if (qkv) {
                        static auto p = gemvMiss == 8 ? nil : gemvKernel(device, options, @"decode_gemv_qkv");
                        gemvQkv = p;
                    }
                    if ((!gemv && !gemvWide) || (residual && !gemvResidual) || (qkv && !gemvQkv)) {
                        *gemvFailed = true;
                        return nullptr;
                    }
                }
            }
            if (tiledBf16 && (m1Max || m1Prefill(device, "mlp")) &&
                ((minRows <= 32 && maxRows >= 32) || (minRows <= 512 && maxRows >= 512)) &&
                ((inputs == 1536 && width == 8960) || (inputs == 8960 && width == 1536))) {
                static id<MTLComputePipelineState> pipeline = [&]() -> id<MTLComputePipelineState> {
                    NSError *error = nil;
                    auto library = [device newLibraryWithSource:[shader stringByAppendingString:tileShaderGeometry] options:options error:&error];
                    auto fn = [library newFunctionWithName:@"mlp_k64"];
                    auto candidate = makePipeline(device, fn, &error, false);
                    if (!candidate) {
                        NSLog(@"mlp_k64 unavailable: %@", error.localizedDescription ?: @"missing function or pipeline");
                        return nil;
                    }
                    if (candidate.threadExecutionWidth != 32 || candidate.maxTotalThreadsPerThreadgroup < 128) {
                        NSLog(@"mlp_k64 unavailable: execution width %lu, maximum threads %lu",
                              (unsigned long)candidate.threadExecutionWidth, (unsigned long)candidate.maxTotalThreadsPerThreadgroup);
                        return nil;
                    }
                    count(1);
                    return candidate;
                }();
                mlpP512 = pipeline;
                khSite = m2KhMlp();
            }
            if (mlpP512 && inputs == 1536 && width == 8960 && minRows <= 512 && maxRows >= 512) {
                static id<MTLComputePipelineState> wide = [&]() -> id<MTLComputePipelineState> {
                    NSError *error = nil;
                    auto lib = [device newLibraryWithSource:[shader stringByAppendingString:expand16Shader] options:options error:&error];
                    auto fn = [lib newFunctionWithName:@"expand16"];
                    auto pso = makePipeline(device, fn, &error, false);
                    if (pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128 ||
                        pso.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
                        NSLog(@"expand16 unavailable: %@", error.localizedDescription ?: @"missing or incompatible pipeline");
                        return nil;
                    }
                    count(1);
                    if (!checkExpand16Layout(pso)) {
                        NSLog(@"expand16 unavailable: lane-layout probe failed");
                        return nil;
                    }
                    return pso;
                }();
                expand16 = wide;
            }
        }
#endif
        id<MTLComputePipelineState> gateUpPrefill = nil;
        if (mlpP512 && width == 8960 && minRows <= 512 && maxRows >= 512) {
            static auto pipeline = rowPipeline(13);
            if (pipeline.maxTotalThreadsPerThreadgroup >= 256) gateUpPrefill = pipeline;
        }
        // The base M2's default MLP has no bit twin for mlp_k64, expand16 or gate_up_prefill, so a plan that needs
        // one it lacks fails rather than run other bits.
        if (khSite && (!mlpP512 || (inputs == 1536 && width == 8960 && minRows <= 512 && maxRows >= 512 &&
                                    (!expand16 || !gateUpPrefill)))) {
            NSLog(@"base M2 prefill MLP unavailable: %u -> %u", inputs, width);
            return nullptr;
        }
        *oneCols = vec && minRows == 1 && inputs == 2880 && (width == 5760 || width == 2880) ? vecCols : 0;
        const Bf16Gemm *gemm = bf16Inputs && bf16 && !fused && !scales && maxRows >= 32 && inputs%16 == 0 &&
            uint64_t(maxRows)*std::max(inputs,width) <= UINT32_MAX && uint64_t(inputs)*width <= UINT32_MAX ? bf16Gemm(device) : nullptr;
        if (gemm && width%gemm->cols) gemm = nullptr;
        return new ResidualPlan{project, vec, tile, w, scales, nvTable, groups, width, minTileRows, tileCols, vecCols, expansion, singleDown, weightOffset, mlpP512, expand16, gateUpPrefill, gemv, gate32, gemm,
                                bf16Inputs && bf16 && !fused && !scales, gemvResidual, gemvWide, narrowCols, nil,
                                tile ? tileVariant : 0, gemvQkv,
                                project ? (bits ? 8 + bits : nvTable ? 4u : scales ? 3u : bf16 ? 2u : 1u) : 0, nil, nil, fp16x2Site, banded,
                                nil, nil, 0, nil, m2MlpDownTile()};
    }
}

// TENSIL_P32_SPLITK=N cuts K into N parts at exactly 32 rows for the plain BF16 project_tile of a Qwen2.5-1.5B
// Q, K, V, O or down projection (1536 to 1536 or 256, 8960 to 1536), so a 32-row call fills more cores. `tile`,
// generated, sums each part's slice of K into its own plane, and `sum` adds the planes in order. Other plans are
// left unsplit. False when the pipelines do not fit.
extern "C" bool tensil_metal_use_p32_split(ResidualPlan *plan, unsigned parts, void *tile, void *sum) {
    const unsigned k = plan->groups, n = plan->width;
    if (plan->tileVariant != (64u | 1u << 11) || !((k == 1536 && (n == 1536 || n == 256)) || (k == 8960 && n == 1536)))
        return true;
    auto t = (__bridge id<MTLComputePipelineState>)tile, s = (__bridge id<MTLComputePipelineState>)sum;
    if (t.threadExecutionWidth != 32 || t.maxTotalThreadsPerThreadgroup < 128 || s.maxTotalThreadsPerThreadgroup < 256)
        return false;
    identifyTile(t, plan->tileVariant | 0x1000);
    plan->p32Split = t;
    plan->p32Sum = s;
    plan->p32Parts = parts;
    return true;
}

// The split-K planes a TENSIL_P32_SPLITK plan's 32-row calls write; 0 unsplit.
extern "C" size_t tensil_metal_p32_bytes(const ResidualPlan *plan) {
    return plan->p32Split ? size_t(plan->p32Parts)*32*plan->width*sizeof(float) : 0;
}

extern "C" void tensil_metal_drop_plan(ResidualPlan *plan) {
    @autoreleasepool {
        delete plan;
    }
}

static void encodeMlpLimbs(id<MTLComputeCommandEncoder> enc, const Workspace &ws, const MlpPipelines &mlp,
                           const ResidualPlan *plan, id<MTLBuffer> src, id<MTLBuffer> dst, bool reuse) {
    const unsigned rows = 512, k = plan->groups, n = plan->width;
    const unsigned dims[] = {rows, k, n, 3};

    if (!reuse) {
        bindPipeline(enc, mlp.reset);
        [enc setBuffer:ws.limbGuard offset:0 atIndex:0];
        [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        bindPipeline(enc, mlp.decompose);
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:ws.limbs offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc setBuffer:ws.limbGuard offset:0 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(rows*k,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    bindPipeline(enc, mlp.multiply);
    [enc setBuffer:ws.limbs offset:0 atIndex:0];
    [enc setBuffer:plan->weights offset:plan->weightOffset atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc setBuffer:ws.limbGuard offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(n/128,rows/64,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bindPipeline(enc, mlp.fallback);
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:plan->weights offset:plan->weightOffset atIndex:1];
    [enc setBuffer:dst offset:0 atIndex:2];
    [enc setBuffer:ws.limbGuard offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n/32,rows/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

extern "C" unsigned tensil_metal_m2_tile(const ResidualPlan *plan, unsigned minRows, unsigned maxRows) {
    const bool p512 = minRows <= 512 && maxRows >= 512;
    if (plan->tileVariant == 64 && plan->width == 1536 && (p512 || (minRows <= 32 && maxRows >= 32)))
        return plan->tileVariant;
    if (plan->tileVariant == (64u | 1u << 11) && plan->width == 8960 && p512)
        return plan->tileVariant;
    return 0;
}

#ifdef TENSIL_METAL_TEST_HOOKS
static thread_local bool failM2Install;
static thread_local bool failOptionalKernels;
extern "C" void tensil_metal_test_optional_fail(bool fail) { failOptionalKernels = fail; }
static thread_local unsigned tileDispatch, downDispatches, generatedDownDispatches;
extern "C" bool tensil_metal_test_m2_fail(bool fail) { return std::exchange(failM2Install, fail); }
extern "C" bool tensil_metal_test_m2_failing() { return failM2Install; }
static thread_local bool failViewInstall;
extern "C" bool tensil_metal_test_view_fail(bool fail) { return std::exchange(failViewInstall, fail); }
extern "C" bool tensil_metal_test_down(unsigned expected, unsigned generated) {
    return downDispatches == expected && generatedDownDispatches == generated;
}
extern "C" unsigned tensil_metal_test_tile_dispatch() { return std::exchange(tileDispatch, 0u); }
#endif

static void encodeProjection(id<MTLComputeCommandEncoder> enc, const ResidualPlan *plan, id<MTLBuffer> x, id<MTLBuffer> r, id<MTLBuffer> out, unsigned n, id<MTLBuffer> partial=nil, unsigned joinedWidth=0, bool fusedResidual=false) {
    const bool mlp = n >= 32 && ((plan->groups == 1536 && plan->width == 8960) || (plan->groups == 8960 && plan->width == 1536));
    if (plan->bf16Gemm && n >= 32 && !r && !partial && !joinedWidth &&
        (plan->bf16Wanted || n == 32 || !tensil_metal_prefill_32_only())) {
        if (mlp) ++mlpKernelRuns[MlpBf16Gemm];
        noteGemm(*plan->bf16Gemm, false, n, plan->groups, plan->width);
        encodeBf16Gemm(enc, *plan->bf16Gemm, false, x, plan->weights, plan->weightOffset, 0, out, n, plan->groups, plan->width);
        return;
    }
    if (plan->bf16Wanted && n >= 32) ++fp32Projections;
    bool tiled = plan->tile && n>=plan->minTileRows;
    bool vector = plan->vec && n<plan->minTileRows;
    if (vector && plan->one && n == 1 && !r && !partial && !joinedWidth) {
        bindPipeline(enc, plan->one);
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:plan->weights offset:plan->weightOffset atIndex:2];
        [enc setBuffer:out offset:0 atIndex:3];
        [enc setBuffer:plan->scales offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(plan->width/plan->vecCols,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        return;
    }
    bool expansion = plan->expansion && n>=32 && n%32==0 && !partial && !r &&
        (plan->width/4 >= plan->groups || (plan->groups == 8960 && n <= 512) ||
         projectionRows(plan->groups,plan->width,n,n)) &&
        uint64_t(n)*std::max(plan->width,plan->groups) <= INT32_MAX;
    bool down = plan->singleDown && n == 1 && !partial && !r;
    bool mlpP512 = (n == 32 || n == 512) && !joinedWidth && !partial && !r && plan->mlpP512 &&
        !(n == 512 && plan->groups == 8960 && plan->width == 1536 && plan->mlpDownTile && !plan->expand16);
    bool wide = mlpP512 && n == 512 && plan->expand16;
    expansion = expansion && !mlpP512;
    bool decode = (plan->gemv || plan->gemvWide) && n == 1;
    bool gemv = decode && !partial && (!r || fusedResidual);
    // mlpP512 is chosen before narrow, so at 32 rows mlp_k64 displaces gate_p32_tile32 when both are prepared.
    bool narrow = tiled && n == 32 && !partial && !joinedWidth && !r && plan->gate32;
    bool banded = tiled && n > 32 && !partial && !joinedWidth && plan->banded;
    if (mlp)
        ++mlpKernelRuns[expansion ? MlpExpansion : wide ? MlpExpand16 : mlpP512 ? MlpK64 : narrow ? MlpGate32 :
                        tiled ? MlpTile : vector ? MlpVec : MlpProject];
    else if (narrow && !expansion && !mlpP512)
        ++qkvTileRuns;
    const bool widened = gemv && plan->gemvWide;
    if (widened) ++decodeWideRuns;
    else if (gemv && !r) ++decodeGemvRuns;
    else if (decode && !gemv) ++decodeBypassRuns;
    const bool m2 = plan->m2Tile && !partial && !joinedWidth && !r && tensil_metal_m2_tile(plan, n, n);
    // The M5 Max installs khTile for 512 rows only; the base M2 also takes it at 32.
    const bool kh = plan->khTile && (plan->width == 8960 ? joinedWidth == 17920 : (n == 512 || (n == 32 && !tensil_metal_m5_max())));
    auto pipeline = widened ? plan->gemvWide : gemv ? (r ? plan->gemvResidual : plan->gemv) : down ? plan->singleDown : expansion ? plan->expansion : wide ? plan->expand16 : mlpP512 ? plan->mlpP512 : narrow ? plan->gate32 : banded ? plan->banded : m2 ? plan->m2Tile : tiled ? (n == 1 && !joinedWidth && plan->oneTile ? plan->oneTile : kh ? plan->khTile : plan->tile) : vector ? plan->vec : plan->project;
    bindPipeline(enc, pipeline);
#ifdef TENSIL_METAL_TEST_HOOKS
    tileDispatch = pipeline == plan->tile || pipeline == plan->khTile || pipeline == plan->oneTile ? 1 : pipeline == plan->m2Tile ? 2 : 0;
    if (pipeline == plan->singleDown) {
        ++downDispatches;
        generatedDownDispatches += pipeline == plan->generatedDown;
    }
#endif
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:partial ? partial : (r ? r : x) offset:0 atIndex:1];
    [enc setBuffer:plan->weights offset:plan->weightOffset atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    const unsigned width = joinedWidth ? joinedWidth : plan->width;
    unsigned dims[] = {n, plan->groups, width, r != nullptr};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    if (plan->scales) [enc setBuffer:plan->scales offset:0 atIndex:5];
    if (plan->nvTable) [enc setBuffer:plan->nvTable offset:0 atIndex:6];
    if (gemv) {
        unsigned groups = width >= 4096 ? 8 : 4;
        [enc dispatchThreadgroups:MTLSizeMake(width/(4*groups),1,1) threadsPerThreadgroup:MTLSizeMake(32*groups,1,1)];
        if (wideDecodeGemv()) {
            for (auto &shape : gemvShapes) {
                if (shape.inputs == plan->groups && shape.width == width) {
                    if ((__bridge void *)pipeline == quartetPipeline.load()) ++shape.quartet;
                    else ++(pipeline == plan->gemvWide ? shape.wide : shape.plain);
                    break;
                }
            }
        }
    } else if (down) {
        [enc dispatchThreadgroups:MTLSizeMake(plan->width,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    } else if (expansion) {
        [enc dispatchThreadgroups:MTLSizeMake(plan->width/32,n/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    } else if (mlpP512) {
        [enc dispatchThreadgroups:MTLSizeMake(plan->width/(wide ? 64 : 32),n == 32 ? 1 : 8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    } else if (banded) {
        ++bandedTileRuns;
        [enc dispatchThreadgroups:MTLSizeMake(width/plan->tileCols*((size_t(n)+31)/32),1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    } else if (tiled) {
        [enc dispatchThreadgroups:MTLSizeMake(width/(narrow ? plan->narrowCols : plan->tileCols),(size_t(n)+31)/32,partial ? 3 : 1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    } else if (vector) {
        [enc dispatchThreadgroups:MTLSizeMake(plan->width/plan->vecCols,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((size_t(width)+31)/32,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
}

extern "C" void *tensil_metal_scratch(size_t elements) {
    @autoreleasepool {
        auto buffer = [sharedDevice() newBufferWithLength:elements*sizeof(float) options:MTLResourceStorageModePrivate];
        if (buffer) count(0);
        return (__bridge_retained void *)buffer;
    }
}

struct PointSpec {
    uint32_t op, width, queries, b, c, br, bc, cr, cc;
    float p, q, r, t;
};

struct RunSize { uint32_t rows, width, rank, shape[16], strides[16], rhs_strides[16], rhsOffset; };

// For copy_view, `width` is the first source element, not the row length.
static bool m2ViewLayout(const RunSize &s, bool ropeOnly) {
    auto is = [&](std::initializer_list<uint32_t> shape, std::initializer_list<uint32_t> strides) {
        return s.rank == shape.size() && std::equal(shape.begin(), shape.end(), s.shape) &&
            std::equal(strides.begin(), strides.end(), s.strides);
    };
    if (!ropeOnly) {
        if (is({1, 1536}, {1536, 1})) return s.width == 0 || s.width == 31 * 1536 || s.width == 511 * 1536;
        if (is({1, 2, 6, 128}, {128, 768, 128, 1})) return s.width == 0;
    }
    return s.width == 0 && (is({1, 12, 2, 64, 1}, {1536, 128, 1, 2, 1}) || is({1, 2, 2, 64, 1}, {256, 128, 1, 2, 1}));
}

static bool m2DenseLayout(const RunSize &s) {
    if (s.rhsOffset) return false;
    auto is = [&](uint32_t k, std::initializer_list<uint32_t> shape, std::initializer_list<uint32_t> lhs,
                  std::initializer_list<uint32_t> rhs) {
        return s.width == k && s.rank == shape.size() && std::equal(shape.begin(), shape.end(), s.shape) &&
            std::equal(lhs.begin(), lhs.end(), s.strides) && std::equal(rhs.begin(), rhs.end(), s.rhs_strides);
    };
    return is(2, {1,12,64,2,1}, {256,0,4,2,1}, {1536,128,1,64,1}) ||
           is(2, {1,2,64,2,1}, {256,0,4,2,1}, {256,128,1,64,1}) ||
           is(128, {2,6,1,33}, {768,128,1536,1}, {128,0,1,256}) ||
           is(33, {2,6,1,128}, {198,33,33,1}, {128,0,256,1});
}

#ifdef TENSIL_METAL_TEST_HOOKS
static thread_local unsigned matmulCount, viewCount, viewsBeforeMatmul;
static thread_local void *matmulPipeline, *viewPipeline;
static thread_local unsigned embeddingCount;
static thread_local void *embeddingPipeline;
static thread_local unsigned convCount, concatCount;
static thread_local void *convPipeline, *concatPipeline;
static thread_local unsigned pointCount, scanCount;
static thread_local void *pointPipelines[10], *scanPipelines[2];
extern "C" bool tensil_metal_test_matmuls(void *pipeline, unsigned count, unsigned views) {
    if (matmulPipeline != pipeline || matmulCount != count || viewCount != views) return false;
    if (!views) return true;
    if (viewsBeforeMatmul + 1 != views) return false;
    @autoreleasepool {
        bool stock = pipeline == (__bridge void *)rowPipeline(9);
        return viewPipeline && (viewPipeline == (__bridge void *)rowPipeline(8)) == stock;
    }
}
#endif

static NSString *const pointShader = @R"msl(
#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;
struct PointSpec { uint op, width, queries, b, c, br, bc, cr, cc; float p, q, r, t; };

struct RunSize { uint rows, width, rank, shape[16], strides[16], rhs_strides[16]; };

kernel void append_f32(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                       constant RunSize &s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    dst[ulong(s.width)+i] = src[i];
}

kernel void concat_part(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                        constant uint4 &s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint j = i / s.x * s.y + s.z + i % s.x;
    if (s.w == 4) reinterpret_cast<device uint *>(dst)[j] = reinterpret_cast<device const uint *>(src)[i];
    else if (s.w == 2) reinterpret_cast<device ushort *>(dst)[j] = reinterpret_cast<device const ushort *>(src)[i];
    else dst[j] = src[i];
}

kernel void post_qkv(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                     device const float *bias [[buffer(2)]], device const float *rot [[buffer(3)]],
                     constant uint2 &shape [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint w=shape.x, offset=shape.y;
    if (!w) { dst[offset+i]=src[i]+bias[i%256]; return; }
    uint row=i/(w/2), pair=i%64, col=(i/64%(w/128))*128+pair;
    uint j=row*w+col;
    float a=src[j]+bias[col], b=src[j+64]+bias[col+64];
    device const float *m=rot+row*256+pair*4;
    dst[offset+j]=(0.f+m[0]*a)+(0.f+m[1]*b);
    dst[offset+j+64]=(0.f+m[2]*a)+(0.f+m[3]*b);
}

kernel void copy_view(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                      constant RunSize &s [[buffer(2)]], constant uint &bytes [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    ulong offset = s.width;
    uint rest = i;
    for (uint axis = s.rank; axis > 0; --axis) {
        uint extent = s.shape[axis-1];
        offset += ulong(rest % extent)*s.strides[axis-1];
        rest /= extent;
    }
    if (bytes == 4) reinterpret_cast<device uint *>(dst)[i] = reinterpret_cast<device const uint *>(src)[offset];
    else if (bytes == 2) reinterpret_cast<device ushort *>(dst)[i] = reinterpret_cast<device const ushort *>(src)[offset];
    else dst[i] = src[offset];
}

// With M5 shader validation, sums[k & 1] lost the last product of some width-128 dots.
kernel void matmul_dense(device const float *lhs [[buffer(0)]], device float *dst [[buffer(1)]],
                         constant RunSize &s [[buffer(2)]], device const float *rhs [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    uint mAxis = s.rank-2, nAxis = s.rank-1, rest = i;
    ulong left = 0, right = 0;
    for (uint axis = s.rank; axis > 0; --axis) {
        uint d = axis-1, coord = rest % s.shape[d];
        rest /= s.shape[d];
        if (d != nAxis) left += ulong(coord)*s.strides[d];
        if (d != mAxis) right += ulong(coord)*s.rhs_strides[d];
    }
    float even = 0.f, odd = 0.f;
    for (uint pair = 0; pair < s.width/2; ++pair) {
        even += lhs[left] * rhs[right];
        left += s.strides[nAxis];
        right += s.rhs_strides[mAxis];
        odd += lhs[left] * rhs[right];
        left += s.strides[nAxis];
        right += s.rhs_strides[mAxis];
    }
    if (s.width & 1) even += lhs[left] * rhs[right];
    dst[i] = even + odd;
}

kernel void embedding(device const uint *ids [[buffer(0)]], device const uchar *w [[buffer(1)]],
                      device float *dst [[buffer(2)]], device atomic_uint *status [[buffer(3)]],
                      constant uint *dims [[buffer(4)]], device const uchar *scales [[buffer(5)]],
                      device const float *table [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint width = dims[0], vocab = dims[1], format = dims[2];
    uint id = ids[i / width], col = i % width;
    if (id >= vocab) {
        if (!col) atomic_store_explicit(status, 1u, memory_order_relaxed);
        dst[i] = 0.f;
        return;
    }
    ulong k = ulong(id) * width + col;
    if (format == 0) dst[i] = reinterpret_cast<device const float *>(w)[k];
    else if (format == 1) dst[i] = as_type<float>(uint(reinterpret_cast<device const ushort *>(w)[k]) << 16);
    else if (format <= 8) {
        ulong stride = (ulong(width)*format+7)/8, bit = ulong(col)*format;
        uint sign = 1u << (format-1), pair;
        if (format == 4) {
            uint first = id & ~31u, lanes = min(32u, vocab-first);
            pair = w[first*stride+(col/2)*ulong(lanes)+id-first];
        } else {
            auto p = w + id*stride + bit/8;
            pair = p[0];
            if (bit%8 + format > 8) pair |= uint(p[1]) << 8;
        }
        uint code = (pair >> (bit%8)) & (2*sign-1);
        dst[i] = float(int(code ^ sign) - int(sign)) * reinterpret_cast<device const float *>(scales)[id];
    } else {
        bool nv = format == 10;
        uint e = scales[k / (nv ? 16 : 32)];
        float scale = nv ? table[e] : as_type<float>(e << 23);
        uint n = (w[k/2] >> (4*(k%2))) & 15;
        float v = float((0xc8643210u >> (4*(n&7))) & 15) * .5f;
        dst[i] = ((n&8) ? -v : v) * scale;
    }
}

struct ConvSpec {
    uint channels, height, width, outputs, groupChannels, kh, kw, oh, ow, groups;
    ulong stride[2], padding[2], dilation[2];
};

kernel void conv2d(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                   device float *y [[buffer(2)]], constant ConvSpec &s [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint plane = i / s.ow / s.oh, o = plane % s.outputs;
    uint c0 = o / (s.outputs / s.groups) * s.groupChannels;
    ulong top = (i / s.ow % s.oh) * s.stride[0], left = (i % s.ow) * s.stride[1];
    float sum = 0.f;
    for (uint c = 0; c < s.groupChannels; ++c) {
        for (uint ky = 0; ky < s.kh; ++ky) {
            ulong h = top + ky * s.dilation[0] - s.padding[0];
            if (h >= s.height) continue;
            for (uint kx = 0; kx < s.kw; ++kx) {
                ulong col = left + kx * s.dilation[1] - s.padding[1];
                if (col < s.width) {
                    uint a = ((plane / s.outputs * s.channels + c0 + c) * s.height + uint(h)) * s.width + uint(col);
                    uint b = ((o * s.groupChannels + c) * s.kh + ky) * s.kw + kx;
                    sum += x[a] * w[b];
                }
            }
        }
    }
    y[i] = sum;
}

float exp_tail(float x, float scale) {
    // Metal exp flushes subnormal results. Scale by 2^128, then pack the tail.
    float scaled = exp(x+88.722839111673f)*abs(scale);
    if (scaled >= 4.f) return copysign((scaled*0x1p-64f)*0x1p-64f,scale);
    return as_type<float>((as_type<uint>(scale)&0x80000000u) | uint(rint(scaled*0x1p21f)));
}

float sigmoid(float x) {
    if (x < -80.f) return exp_tail(x,1.f);
    float e = exp(-abs(x));
    return (x < 0.f ? e : 1.f)/(1.f+e);
}

float gated(float x, float t) {
    if (t < -80.f && isfinite(x)) return exp_tail(t,x);
    return x*sigmoid(t);
}

float log_one_plus(float x) {
    float u = 1.f+x;
    if (u == 1.f) return x;
    if (u <= 0.f || !isfinite(u)) return log(u);
    return log(u)*(x/(u-1.f));
}

float exp_minus_one(float x) {
    if (abs(x) >= .125f || isnan(x)) return exp(x)-1.f;
    return x*(1.f+x*(.5f+x*(1.f/6.f+x*(1.f/24.f+x*(1.f/120.f+x/720.f)))));
}

// Evaluate the small-argument series directly, and the complementary tail
// separately so GELU does not cancel to zero for large negative inputs.
float erf_small(float x) {
    float z = x*x;
    return 1.1283791671f*x*(1.f+z*(-1.f/3.f+z*(.1f+z*(-1.f/42.f+z*(1.f/216.f-z/1320.f)))));
}

float erfc_positive(float x) {
    if (x <= .5f) return 1.f-erf_small(x);
    float t = 1.f/(1.f+.5f*x);
    return t*exp(-x*x-1.26551223f+t*(1.00002368f+t*(.37409196f+t*(.09678418f+t*(-.18628806f+t*(.27886807f+t*(-1.13520398f+t*(1.48851587f+t*(-.82215223f+t*.17087277f)))))))));
}

float erf_value(float x) {
    return abs(x) <= .5f ? erf_small(x) : copysign(1.f-erfc_positive(abs(x)),x);
}

float erf_inverse(float x) {
    float a = abs(x);
    if (a == 1.f) return copysign(INFINITY,x);
    if (!(a < 1.f)) return NAN;
    // Giles' two-region polynomial, with log1p near zero.
    float w = -log_one_plus(-a*a), y;
    if (w < 5.f) {
        w -= 2.5f;
        y = 2.81022636e-08f;
        y = 3.43273939e-07f+y*w;
        y = -3.5233877e-06f+y*w;
        y = -4.39150654e-06f+y*w;
        y = .00021858087f+y*w;
        y = -.00125372503f+y*w;
        y = -.00417768164f+y*w;
        y = .246640727f+y*w;
        y = 1.50140941f+y*w;
    } else {
        w = sqrt(-log((1.f-a)*(1.f+a)))-3.f;
        y = -.000200214257f;
        y = .000100950558f+y*w;
        y = .00134934322f+y*w;
        y = -.00367342844f+y*w;
        y = .00573950773f+y*w;
        y = -.0076224613f+y*w;
        y = .00943887047f+y*w;
        y = 1.00167406f+y*w;
        y = 2.83297682f+y*w;
    }
    return x*y;
}

int order_key(float x) {
    // FP32 compares on Metal can treat a subnormal as zero.
    uint bits = as_type<uint>(x);
    int magnitude = int(bits&0x7fffffffu);
    return bits>>31 ? -magnitude : magnitude;
}

float maximum(float a, float b) { return isnan(a) || (!isnan(b) && order_key(a)>order_key(b)) ? a : b; }
float minimum(float a, float b) { return isnan(a) || (!isnan(b) && order_key(a)<order_key(b)) ? a : b; }

float multiply(float a, float b) {
    uint aa = as_type<uint>(a)&0x7fffffffu, bb = as_type<uint>(b)&0x7fffffffu;
    if (!aa || !bb || (aa >= 0x00800000u && bb >= 0x00800000u && (aa>>23)+(bb>>23) >= 128)) return a*b;
    uint sign = (as_type<uint>(a)^as_type<uint>(b))&0x80000000u;
    if (isnan(a) || isnan(b)) return NAN;
    if (isinf(a) || isinf(b)) return as_type<float>(sign|0x7f800000u);
    int ea, eb;
    float ma = frexp(aa < 0x00800000u ? float(aa) : abs(a),ea);
    float mb = frexp(bb < 0x00800000u ? float(bb) : abs(b),eb);
    int exponent = ea+eb-(aa < 0x00800000u ? 149 : 0)-(bb < 0x00800000u ? 149 : 0);
    float product = ma*mb;
    if (exponent > -125) return as_type<float>(sign|as_type<uint>(ldexp(product,exponent)));
    float units = ldexp(product,exponent+149);
    float rounded = rint(units);
    if (abs(units-rounded) == .5f) {
        // Resolve a halfway case using the bits lost by the mantissa multiply.
        float error = fma(ma,mb,-product);
        if (error != 0.f) rounded = floor(units)+float(error > 0.f);
    }
    uint magnitude = uint(rounded);
    return as_type<float>(sign|magnitude);
}

kernel void gate_up_direct(device const float *joined [[buffer(0)]], device float *dst [[buffer(1)]],
                           constant uint &width [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float g = joined[i];
    dst[i] = multiply(gated(g,g), joined[width+i]);
}

kernel void gate_up_prefill(device const float *gate [[buffer(0)]], device const float *up [[buffer(1)]],
                            device float *dst [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float g = gate[i];
    dst[i] = multiply(gated(g,g), up[i]);
}

float power(float a, float b) {
    if (b == 0.f || a == 1.f || (a == -1.f && isinf(b))) return 1.f;
    if (isnan(a) || isnan(b)) return NAN;
    if (!signbit(a)) return pow(a,b);
    bool integral = trunc(b) == b;
    if (isfinite(a) && a != 0.f && isfinite(b) && !integral) return NAN;
    float value = pow(abs(a),b);
    return integral && fmod(abs(b),2.f) == 1.f ? -value : value;
}

float scale_small(float x) {
    uint magnitude = as_type<uint>(x)&0x7fffffffu;
    return magnitude < 0x00800000u ? copysign(float(magnitude)*0x1p-125f,x) : x*0x1p24f;
}

float add(float a, float b) {
    // Subnormal operands and cancellation can affect the rounded FP32 sum here.
    if (max(abs(order_key(a)),abs(order_key(b))) >= order_key(0x1p-100f)) return a+b;
    float sum = scale_small(a)+scale_small(b);
    if (abs(sum) >= 0x1p-102f) return sum*0x1p-24f;
    uint sign = as_type<uint>(sum)&0x80000000u;
    return as_type<float>(sign|uint(abs(sum)*0x1p125f));
}

bool close(float a, float b, int ak, int bk, bool ordered, constant PointSpec &s) {
    if (!ordered) return s.r != 0.f && isnan(a) && isnan(b);
    if (ak == bk) return true;
    if (!isfinite(a) || !isfinite(b)) return false;
    if (order_key(s.p) == 0 && order_key(s.q) == 0) return false;
    return abs(order_key(add(a,-b))) <= order_key(add(s.q,multiply(s.p,abs(b))));
}

float log_add_exp(float a, float b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    float m = maximum(a,b);
    if (!isfinite(m)) return m;
    float d = -abs(a-b);
    return d < -80.f ? add(m,exp_tail(d,1.f)) : m+log_one_plus(exp(d));
}

float unary(uint op, float x, constant PointSpec &s) {
    switch (op) {
        case 0: return x < -80.f ? exp_tail(x,1.f) : exp(x);
        case 1: return sin(x);
        case 2: return cos(x);
        case 3: return gated(x,x);
        case 4: {
            float tail = erfc_positive(abs(x)*.7071067811865475f);
            return .5f*x*(x < 0.f ? tail : 2.f-tail);
        }
        case 5: return abs(x);
        case 6: {
            int key = order_key(x);
            return key > 0 && key < 0x00800000 ? 1.f : ceil(x);
        }
        case 7: {
            int key = order_key(x);
            return key < 0 && key > -0x00800000 ? -1.f : floor(x);
        }
        case 8: return rint(x);
        case 9: return trunc(x);
        case 10: {
            int key = order_key(x);
            return isnan(x) ? 0.f : float(int(key>0)-int(key<0));
        }
        case 11: return -x;
        case 12: return 1.f/x;
        case 13: return sqrt(x);
        case 14: return 1.f/sqrt(x);
        case 15: return x*x;
        case 16: return exp_minus_one(x);
        case 17: return log(x);
        case 18: return log_one_plus(x);
        case 19: return tan(x);
        case 20: return sinh(x);
        case 21: return cosh(x);
        case 22: return tanh(x);
        case 23: return asin(x);
        case 24: return acos(x);
        case 25: return x == 0.f ? x : atan(x);
        case 26: return x == 0.f ? x : asinh(x);
        case 27: return acosh(x);
        case 28: return x == 0.f ? x : atanh(x);
        case 29: return erf_value(x);
        case 30: return erf_inverse(x);
        case 31: return sigmoid(x);
        case 32: return isnan(x) ? s.p : isinf(x) ? (x > 0.f ? s.q : s.r) : x;
        case 33: return !isnan(x) && order_key(x) < 0 ? 0.f : x;
        case 34: return .5f*x*(1.f+tanh(.7978845608028654f*(x+.044715f*x*x*x)));
        case 35: return gated(x,1.702f*x);
        case 36: return float(!isnan(x) && order_key(x) > 0);
        case 37: return !isnan(x) && order_key(x) > 0 ? x : exp_minus_one(x);
        case 38: return minimum(maximum((x+3.f)/6.f,0.f),1.f);
        case 39: return x*minimum(maximum((x+3.f)/6.f,0.f),1.f);
        case 40: return maximum(x,0.f)+log_one_plus(exp(-abs(x)));
        case 41: return !isnan(x) && order_key(x) < 0 ? multiply(s.p,x) : x;
        case 42: return !isnan(x) && order_key(x) > 0 ? s.q*x*x+s.r*x : (exp_minus_one(minimum(x,s.t))-x)*s.p+s.r*x;
        case 43: return multiply(x, s.p);
        default: return NAN;
    }
}

kernel void pointwise(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                      device const uchar *b [[buffer(2)]], device const uchar *c [[buffer(3)]],
                      constant PointSpec &s [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
    ulong i = ulong(pos.y)*s.width+pos.x;
    ulong bi = ulong(pos.y)*s.br+ulong(pos.x)*s.bc;
    ulong ci = ulong(pos.y)*s.cr+ulong(pos.x)*s.cc;
    uint op = s.op;
    if (op >= 112) {
        bool yes = src[i] != 0;
        device const uchar *chosen = yes ? b : c;
        ulong j = yes ? bi : ci;
        if (op == 116) dst[i] = chosen[j];
        else if (op == 115) reinterpret_cast<device ushort *>(dst)[i] = reinterpret_cast<device const ushort *>(chosen)[j];
        else reinterpret_cast<device uint *>(dst)[i] = reinterpret_cast<device const uint *>(chosen)[j];
        return;
    }
    if (op >= 100) {
        uint a = reinterpret_cast<device const uint *>(src)[i];
        uint rhs = s.b == ~0u ? 0u : reinterpret_cast<device const uint *>(b)[bi];
        uint value = op == 100 ? a&rhs : op == 101 ? a|rhs : op == 102 ? a^rhs : op == 103 ? ~a :
                     rhs >= 32 ? 0u : op == 104 ? a<<rhs : a>>rhs;
        reinterpret_cast<device uint *>(dst)[i] = value;
        return;
    }
    if (op >= 96) {
        bool a = src[i] != 0;
        bool rhs = s.b != ~0u && b[bi] != 0;
        dst[i] = uchar(op == 96 ? a&&rhs : op == 97 ? a||rhs : op == 98 ? a!=rhs : !a);
        return;
    }
    float a = reinterpret_cast<device const float *>(src)[i];
    float rhs = s.b == ~0u ? 0.f : reinterpret_cast<device const float *>(b)[bi];
    if (op >= 80) {
        int ak = order_key(a), bk = order_key(rhs);
        bool ordered = !isnan(a) && !isnan(rhs);
        bool value;
        switch (op) {
            case 80: value = ordered && ak == bk; break;
            case 81: value = !ordered || ak != bk; break;
            case 82: value = ordered && ak < bk; break;
            case 83: value = ordered && ak <= bk; break;
            case 84: value = ordered && ak > bk; break;
            case 85: value = ordered && ak >= bk; break;
            case 86: value = close(a,rhs,ak,bk,ordered,s); break;
            case 87: value = isnan(a); break;
            case 88: value = isinf(a); break;
            case 89: value = isfinite(a); break;
            case 90: value = a == -INFINITY; break;
            default: value = a == INFINITY; break;
        }
        dst[i] = uchar(value);
        return;
    }
    float value;
    switch (op) {
        case 44: value = pos.x <= s.width - s.queries + pos.y % s.queries ? a : -INFINITY; break;
        case 45: {
            uint last = s.width - s.queries + pos.y % s.queries;
            value = pos.x <= last && last - pos.x < uint(s.p) ? a : -INFINITY;
            break;
        }
        case 64: value = a+rhs; break;
        case 65: value = a-rhs; break;
        case 66: value = multiply(a,rhs); break;
        case 67: value = a/rhs; break;
        case 68: value = floor(a/rhs); break;
        case 69: {
            value = fmod(a,rhs);
            if (value != 0.f && signbit(value) != signbit(rhs)) value += rhs;
            break;
        }
        case 70: value = power(a,rhs); break;
        case 71: value = maximum(a,rhs); break;
        case 72: value = minimum(a,rhs); break;
        case 73: value = atan2(a,rhs); break;
        case 74: value = log_add_exp(a,rhs); break;
        case 75: value = minimum(maximum(a,rhs),reinterpret_cast<device const float *>(c)[ci]); break;
        case 76: {
            float gate = minimum(a,s.p), up = minimum(maximum(rhs,-s.p),s.p);
            value = multiply(gated(gate,s.q*gate),up+s.r);
            break;
        }
        default: value = unary(op,a,s); break;
    }
    reinterpret_cast<device float *>(dst)[i] = value;
}

float scan_combine(uint op, float acc, float x) {
    switch (op) {
        case 0: return add(acc,x);
        case 1: return multiply(acc,x);
        case 2: return minimum(x,acc);
        case 3: return maximum(acc,x);
        default: return log_add_exp(acc,x);
    }
}

kernel void scan_rows(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                      constant uint4 &d [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    uint width = d.x, op = d.y;
    if (width == 0) return;
    bool reverse = d.z, inclusive = d.w;
    ulong base = ulong(row)*width;
    uint start = 0;
    float acc = op == 0 ? 0.f : op == 1 ? 1.f : op == 2 ? INFINITY : -INFINITY;
    if (inclusive) {
        ulong first = base+(reverse ? width-1 : 0);
        dst[first] = acc = src[first];
        start = 1;
    }
    for (uint step=start; step<width; ++step) {
        ulong i = base+(reverse ? width-1-step : step);
        float x = src[i];
        if (!inclusive) dst[i] = acc;
        acc = scan_combine(op,acc,x);
        if (inclusive) dst[i] = acc;
    }
}

float row_dispersion(device const float *src, uint width, bool stddev);

float sorted_median(device const float *src, uint width) {
    if (isnan(src[width-1])) return src[width-1];
    float b = src[width/2];
    if (width&1) return b;
    float a = src[width/2-1];
    float sum = add(a,b);
    return isinf(sum) && isfinite(a) && isfinite(b) ? a*.5f+b*.5f : multiply(sum,.5f);
}

kernel void reduce_rows(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                        constant uint4 &d [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    uint width = d.x, op = d.y;
    ulong base = ulong(row)*width;
    if (op == 8 || op == 9) {
        bool all = op == 8;
        bool result = all;
        for (uint i=0; i<width; ++i) {
            if ((src[base+i] != 0) != all) { result = !all; break; }
        }
        dst[row] = uchar(result);
        return;
    }
    device const float *values = reinterpret_cast<device const float *>(src)+base;
    if (op == 12) {
        uint count = 0;
        for (uint i=0; i<width; ++i) count += uint(order_key(values[i]) != 0);
        reinterpret_cast<device uint *>(dst)[row] = count;
        return;
    }
    if (op >= 10) {
        reinterpret_cast<device float *>(dst)[row] = op == 13 ? sorted_median(values,width) : row_dispersion(values,width,op == 11);
        return;
    }
    if (op >= 6) {
        uint best = 0;
        float acc = values[0];
        for (uint i=1; i<width && !isnan(acc); ++i) {
            float x = values[i];
            if (isnan(x) || (op == 6 ? order_key(x)<order_key(acc) : order_key(x)>order_key(acc))) {
                best = i;
                acc = x;
            }
        }
        reinterpret_cast<device uint *>(dst)[row] = best;
        return;
    }
    bool copyFirst = op >= 2 && op <= 4;
    float acc = copyFirst ? values[0] : op == 1 ? 1.f : 0.f;
    for (uint i=uint(copyFirst); i<width; ++i) acc = scan_combine(op == 5 ? 0 : op,acc,values[i]);
    reinterpret_cast<device float *>(dst)[row] = op == 5 ? acc/float(width) : acc;
}

bool column_before(device const float *values, uint a, uint b, bool descending) {
    float x = values[a], y = values[b];
    bool xn = isnan(x), yn = isnan(y);
    if (xn != yn) return !xn;
    int xk = order_key(x), yk = order_key(y);
    if (xn || xk == yk) return a < b;
    return descending ? xk > yk : xk < yk;
}

void sift_columns(device const float *values, device uint *heap, uint root, uint size, bool descending) {
    uint column = heap[root];
    while (root < size/2) {
        uint child = 2*root+1;
        if (child+1 < size && column_before(values,heap[child],heap[child+1],descending)) ++child;
        if (!column_before(values,column,heap[child],descending)) break;
        heap[root] = heap[child];
        root = child;
    }
    heap[root] = column;
}

kernel void argsort_rows(device const float *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                         constant uint4 &d [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    uint width = d.x;
    bool descending = d.y;
    ulong base = ulong(row)*width;
    device const float *values = src+base;
    device uint *heap = dst+base;
    for (uint i=0; i<width; ++i) heap[i] = i;
    for (uint i=width/2; i>0; --i) sift_columns(values,heap,i-1,width,descending);
    for (uint size=width; size>1; --size) {
        uint last = heap[size-1];
        heap[size-1] = heap[0];
        heap[0] = last;
        sift_columns(values,heap,0,size-1,descending);
    }
}

struct IndexSpec { uint op, width, count, b, c, br, cr, size, start, step; };

kernel void index_rows(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                       device const uint *indices [[buffer(2)]], device const float *updates [[buffer(3)]],
                       device atomic_uint *error [[buffer(4)]], constant IndexSpec &s [[buffer(5)]],
                       uint row [[thread_position_in_grid]]) {
    ulong base = ulong(row)*s.width, indicesBase = ulong(row)*s.br;
    if (s.op == 0 || s.op == 14) {
        ulong out = ulong(row)*s.count;
        for (uint i=0; i<s.count; ++i) {
            uint column = indices[indicesBase+i];
            bool valid = s.op == 14 || column < s.width;
            if (!valid) atomic_store_explicit(error,1u,memory_order_relaxed);
            ulong from = base+column, to = out+i;
            if (s.size == 1) dst[to] = valid ? src[from] : uchar(0);
            else if (s.size == 2) reinterpret_cast<device ushort *>(dst)[to] = valid ? reinterpret_cast<device const ushort *>(src)[from] : ushort(0);
            else reinterpret_cast<device uint *>(dst)[to] = valid ? reinterpret_cast<device const uint *>(src)[from] : 0u;
        }
        return;
    }
    device const float *initial = reinterpret_cast<device const float *>(src)+base;
    if (s.op == 15) {
        auto mask = reinterpret_cast<device const uchar *>(indices)+base;
        uint best = ~0u;
        for (uint i=0; i<s.width; ++i) {
            if (!mask[i]) continue;
            if (isnan(initial[i])) { best = i; break; }
            if (best == ~0u || order_key(initial[i]) > order_key(initial[best])) best = i;
        }
        reinterpret_cast<device uint *>(dst)[row] = best;
        return;
    }
    if (s.op == 6 || s.op == 7) {
        auto queries = reinterpret_cast<device const float *>(indices)+indicesBase;
        auto out = reinterpret_cast<device uint *>(dst)+ulong(row)*s.count;
        for (uint i=0; i<s.count; ++i) {
            float query = queries[i];
            int key = isnan(query) ? 0x7fffffff : order_key(query);
            uint lo = 0, hi = s.width;
            while (lo < hi) {
                uint mid = lo+(hi-lo)/2;
                float x = initial[mid];
                int other = isnan(x) ? 0x7fffffff : order_key(x);
                if (other < key || (s.op == 7 && other == key)) lo = mid+1;
                else hi = mid;
            }
            out[i] = lo;
        }
        return;
    }
    device float *values = reinterpret_cast<device float *>(dst)+base;
    ulong updatesBase = ulong(row)*s.cr;
    if (s.op == 8) {
        auto mask = reinterpret_cast<device const uchar *>(indices)+indicesBase;
        uint next = 0;
        for (uint i=0; i<s.width; ++i) {
            values[i] = next < s.count && mask[i] != 0 ? updates[updatesBase+next++] : initial[i];
        }
        return;
    }
    for (uint i=0; i<s.width; ++i) values[i] = initial[i];
    uint op = s.op >= 9 ? s.op-8 : s.op;
    for (uint i=0; i<s.count; ++i) {
        uint column = s.op >= 9 ? s.start+i*s.step : indices[indicesBase+i];
        if (s.op <= 5 && column >= s.width) { atomic_store_explicit(error,1u,memory_order_relaxed); continue; }
        float x = updates[updatesBase+i];
        switch (op) {
            case 1: values[column] = x; break;
            case 2: values[column] += x; break;
            case 3: values[column] = multiply(values[column],x); break;
            case 4: values[column] = minimum(values[column],x); break;
            default: values[column] = maximum(values[column],x); break;
        }
    }
}

kernel void unique_rows(device const float *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                        constant uint4 &d [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    uint width = d.x, capacity = d.y, found = 0;
    bool count = d.w;
    src += ulong(row)*width;
    dst += count ? row : ulong(row)*capacity;
    float prev = 0.f;
    for (uint i=0; i<width && (count || found<capacity); ++i) {
        float x = src[i];
        if (i == 0 || isnan(x) || order_key(x) != order_key(prev)) {
            if (!count) dst[found] = as_type<uint>(x);
            ++found;
        }
        prev = x;
    }
    if (count) dst[0] = found;
    else for (uint i=found; i<capacity; ++i) dst[i] = d.z;
}

float norm_scale(float x, int shift) {
    uint bits = as_type<uint>(x)&0x7fffffffu;
    return bits < 0x00800000u ? ldexp(scale_small(x),shift-24) : ldexp(x,shift);
}

float norm_delta(float x, float anchor, int shift) {
    float delta = add(x,-anchor);
    if (isfinite(delta)) return norm_scale(delta,shift);
    return norm_scale(x,shift)-norm_scale(anchor,shift);
}

void accumulate(float x, thread float &sum, thread float &correction) {
    float y = x-correction;
    float next = sum+y;
    correction = (next-sum)-y;
    sum = next;
}

uint norm_largest(device const float *src, uint n) {
    uint largest = 0;
    for (uint i=0; i<n; ++i) largest = max(largest,as_type<uint>(src[i])&0x7fffffffu);
    return largest;
}

int norm_shift(uint bits) {
    return bits < 0x00800000u ? int(clz(bits))+118 : 127-int(bits>>23);
}

float3 norm_center(device const float *src, uint n, int shift) {
    float anchor = src[0], scaledAnchor = norm_scale(anchor,shift);
    for (uint i=1; i<n; ++i) {
        float x = norm_scale(src[i],shift);
        if (signbit(x) != signbit(scaledAnchor) || abs(x)*2.f < abs(scaledAnchor) || abs(x) > abs(scaledAnchor)*2.f) {
            anchor = 0.f;
            break;
        }
    }
    float sum = 0.f, correction = 0.f;
    for (uint i=0; i<n; ++i) {
        float x = norm_delta(src[i],anchor,shift);
        float next = sum+x;
        correction += abs(sum) >= abs(x) ? (sum-next)+x : (x-next)+sum;
        sum = next;
    }
    float count = float(n), hi = sum/count;
    return float3(anchor,hi,(fma(-hi,count,sum)+correction)/count);
}

float norm_centered(float x, int shift, float3 center) {
    return (norm_delta(x,center.x,shift)-center.y)-center.z;
}

float norm_squares(device const float *src, uint n, int shift, float3 center, bool centered) {
    float squares = 0.f, correction = 0.f;
    for (uint i=0; i<n; ++i) {
        float x = centered ? norm_centered(src[i],shift,center) : norm_scale(src[i],shift);
        accumulate(x*x,squares,correction);
    }
    return squares;
}

float row_dispersion(device const float *src, uint width, bool stddev) {
    uint largest = norm_largest(src,width);
    if (largest >= 0x7f800000u) return NAN;
    if (largest == 0) return 0.f;
    int shift = norm_shift(largest);
    float scaled = norm_squares(src,width,shift,norm_center(src,width,shift),true)/float(width);
    float result = stddev ? sqrt(scaled) : scaled;
    int restore = stddev ? -shift : -2*shift;
    if (result != 0.f && ilogb(result)+restore < -126) {
        return as_type<float>(uint(rint(ldexp(result,restore+149))));
    }
    return ldexp(result,restore);
}

kernel void normalize_rows(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                           constant uint4 &d [[buffer(2)]], uint2 pos [[thread_position_in_grid]]) {
    uint n = d.y, kind = d.z;
    float eps = as_type<float>(d.w);
    ulong base = ulong(pos.x)*d.x+ulong(pos.y)*n;
    src += base;
    dst += base;
    uint largest = norm_largest(src,n);
    if (largest == 0 || largest >= 0x7f800000u) {
        for (uint i=0; i<n; ++i) dst[i] = largest == 0 ? src[i] :
            kind == 1 || largest > 0x7f800000u ? NAN : src[i]/INFINITY;
        return;
    }
    float floorValue = kind == 2 ? eps : (d.w < 0x00800000u ? sqrt(scale_small(eps))*0x1p-12f : sqrt(eps));
    uint scaleBits = max(largest,as_type<uint>(floorValue));
    int shift = norm_shift(scaleBits);
    float3 center = kind == 1 ? norm_center(src,n,shift) : float3(0.f);
    float squares = norm_squares(src,n,shift,center,kind == 1);
    float limit = norm_scale(floorValue,shift);
    float den = kind == 2 ? max(sqrt(squares),limit) : sqrt(squares/float(n)+limit*limit);
    for (uint i=0; i<n; ++i) {
        float x = kind == 1 ? norm_centered(src[i],shift,center) : norm_scale(src[i],shift);
        dst[i] = den == 0.f ? x : x/den;
    }
}

#if TENSIL_ORDERED_RMS
#if TENSIL_RMS_GAIN
#define ORDERED_RMS_ENTRY rms_ordered_gain
#define ORDERED_RMS_STORE(value) multiply((value),gain[i])
#else
#define ORDERED_RMS_ENTRY rms_ordered
#define ORDERED_RMS_STORE(value) (value)
#endif
kernel void ORDERED_RMS_ENTRY(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
#if TENSIL_RMS_GAIN
                        device const float *gain [[buffer(3)]],
#endif
                        constant uint4 &d [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    src += ulong(row)*1536; dst += ulong(row)*1536;
    uint largest = 0;
    for (uint i=lane; i<1536; i+=32) largest = max(largest,as_type<uint>(src[i])&0x7fffffffu);
    largest = simd_max(largest);
    if (largest == 0 || largest >= 0x7f800000u) {
        for (uint i=lane; i<1536; i+=32) dst[i] = ORDERED_RMS_STORE(largest == 0 ? src[i] :
            largest > 0x7f800000u ? NAN : src[i]/INFINITY);
        return;
    }
    float eps = as_type<float>(d.w);
    float floorValue = d.w < 0x00800000u ? sqrt(scale_small(eps))*0x1p-12f : sqrt(eps);
    int shift = norm_shift(max(largest,as_type<uint>(floorValue)));
    threadgroup float squares[1536];
    for (uint i=lane; i<1536; i+=32) {
        float x = norm_scale(src[i],shift);
        squares[i] = x*x;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float den = 0.f;
    if (!lane) {
        float sum = 0.f, correction = 0.f;
        for (uint i=0; i<1536; ++i) accumulate(squares[i],sum,correction);
        float limit = norm_scale(floorValue,shift);
        den = sqrt(sum/1536.f+limit*limit);
    }
    den = simd_broadcast_first(den);
    for (uint i=lane; i<1536; i+=32) {
        float x = norm_scale(src[i],shift);
        dst[i] = ORDERED_RMS_STORE(den == 0.f ? x : x/den);
    }
}
#undef ORDERED_RMS_STORE
#undef ORDERED_RMS_ENTRY
#endif

#if TENSIL_SIMD_RMS
kernel void rms_single(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                       constant uint4 &d [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
                       uint lanes [[threads_per_simdgroup]]) {
    uint largest = 0;
    for (uint i=lane; i<d.y; i+=lanes) largest = max(largest,as_type<uint>(src[i])&0x7fffffffu);
    largest = simd_max(largest);
    if (largest == 0 || largest >= 0x7f800000u) {
        for (uint i=lane; i<d.y; i+=lanes) dst[i] = largest == 0 ? src[i] :
            largest > 0x7f800000u ? NAN : src[i]/INFINITY;
        return;
    }
    float eps = as_type<float>(d.w);
    float floorValue = d.w < 0x00800000u ? sqrt(scale_small(eps))*0x1p-12f : sqrt(eps);
    int shift = norm_shift(max(largest,as_type<uint>(floorValue)));
    float sum = 0.f, correction = 0.f;
    for (uint i=lane; i<d.y; i+=lanes) {
        float x = norm_scale(src[i],shift);
        accumulate(x*x,sum,correction);
    }
    float limit = norm_scale(floorValue,shift);
    float den = sqrt(simd_sum(sum)/float(d.y)+limit*limit);
    for (uint i=lane; i<d.y; i+=lanes) dst[i] = norm_scale(src[i],shift)/den;
}

// rms_single's arithmetic in the same order for the 1536-wide row the host routes here: the whole
// threadgroup stages the row in threadgroup memory, takes the exact maximum and writes the output, so
// one simdgroup runs only the ordered compensated sum.
kernel void rms_single_staged(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                              constant uint4 &d [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                              uint n [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                              uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float row[1536];
    threadgroup uint peaks[32];
    threadgroup float denShared;
    uint peak = 0;
    for (uint i=t; i<1536; i+=n) {
        row[i] = src[i];
        peak = max(peak,as_type<uint>(row[i])&0x7fffffffu);
    }
    peak = simd_max(peak);
    if (!lane) peaks[group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint largest = 0;
    for (uint g=0; g<n/32; ++g) largest = max(largest,peaks[g]);
    if (largest == 0 || largest >= 0x7f800000u) {
        for (uint i=t; i<1536; i+=n) dst[i] = largest == 0 ? row[i] : largest > 0x7f800000u ? NAN : row[i]/INFINITY;
        return;
    }
    float eps = as_type<float>(d.w);
    float floorValue = d.w < 0x00800000u ? sqrt(scale_small(eps))*0x1p-12f : sqrt(eps);
    int shift = norm_shift(max(largest,as_type<uint>(floorValue)));
    if (group == 0) {
        float sum = 0.f, correction = 0.f;
        for (uint j=0; j<48; ++j) {
            float x = norm_scale(row[lane+32*j],shift);
            accumulate(x*x,sum,correction);
        }
        float limit = norm_scale(floorValue,shift);
        const float total = simd_sum(sum);
        if (!lane) denShared = sqrt(total/float(d.y)+limit*limit);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float den = denShared;
    for (uint i=t; i<1536; i+=n) dst[i] = norm_scale(row[i],shift)/den;
}
#endif

struct BankSpec { uint inputs, outputs, experts, routes, route_stride, ids, id_stride, checked; };

kernel void project_indexed(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                            device const uint *ids [[buffer(2)]], device const uchar *weights [[buffer(3)]],
                            device const uchar *scales [[buffer(4)]], device atomic_uint *error [[buffer(5)]],
                            constant BankSpec &s [[buffer(6)]], constant uint &mx [[buffer(7)]],
                            uint3 p [[thread_position_in_grid]]) {
    ulong route = ulong(p.z)*s.routes+p.y;
    ulong out = route*s.outputs+p.x;
    uint expert = ids[ulong(p.z)*s.id_stride+p.y];
    if (s.checked && expert >= s.experts) {
        atomic_store_explicit(error,1u,memory_order_relaxed);
        dst[out] = 0.f;
        return;
    }
    auto x = src+(s.route_stride ? route : ulong(p.z))*s.inputs;
    ulong weight = (ulong(expert)*s.outputs+p.x)*s.inputs;
    float sum = 0.f;
    if (mx) {
        constexpr float e2m1[] = {0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f};
        for (uint k=0; k<s.inputs; k+=32) {
            ulong block = (weight+k)/32;
            float scale = as_type<float>(uint(scales[block]) << 23);
            for (uint j=0; j<16; ++j) {
                uchar pair = weights[block*16+j];
                sum += (e2m1[pair & 15]*scale)*x[k+2*j];
                sum += (e2m1[pair >> 4]*scale)*x[k+2*j+1];
            }
        }
    } else {
        auto w = reinterpret_cast<device const float *>(weights)+weight;
        for (uint k=0; k<s.inputs; ++k) sum += w[k]*x[k];
    }
    dst[out] = sum;
}
)msl";

struct PointPlan {
    id<MTLComputePipelineState> pipeline;
    PointSpec spec;
    bool generatedAdd;
    id<MTLComputePipelineState> binary;
    uint32_t counts[3];
    id<MTLComputePipelineState> m2;
};

static MTLCompileOptions *rowMathOptions() {
    auto options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else options.fastMathEnabled = NO;
    return options;
}

extern "C" bool tensil_metal_install_mx_one(ResidualPlan *plan, const char *source) {
    @autoreleasepool {
        auto device = sharedDevice();
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:rowMathOptions() error:&err];
        auto fn = [lib newFunctionWithName:@"project_mx_vec"];
        id<MTLComputePipelineState> p = makePipeline(device, fn, &err, true);
        if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32) return false;
        plan->one = p;
        count(1);
        return true;
    }
}

// Whether an unfused one-row run dispatches singleDown; gemv comes first.
extern "C" bool tensil_metal_runs_single_down(const ResidualPlan *plan) {
    return plan->singleDown && !plan->gemv && !plan->gemvWide;
}

extern "C" bool tensil_metal_install_dense_one(ResidualPlan *plan, const char *source) {
    @autoreleasepool {
        auto device = sharedDevice();
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:rowMathOptions() error:&err];
        auto fn = [lib newFunctionWithName:@"project_dense_vec"];
        id<MTLComputePipelineState> p = makePipeline(device, fn, &err, true);
        if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32) return false;
#ifdef TENSIL_METAL_TEST_HOOKS
        if (std::exchange(failM2Install, false)) return false;
        plan->generatedDown = p;
#endif
        plan->singleDown = p;
        count(1);
        return true;
    }
}

extern "C" __attribute__((visibility("hidden"))) bool tensil_metal_apple7(void) {
    return hasFamily(sharedDevice(), MTLGPUFamilyApple7);
}

extern "C" __attribute__((visibility("hidden"))) bool tensil_metal_m1_max(void) {
    return isGpu(sharedDevice(), @"Apple M1 Max", @"applegpu_g13s");
}

// The plan's generated-kernel slots, 0 for each it lacks: the project_tile variants of its tile and narrow
// pipelines, 1 for mlp_k64, expand16, gate_up_prefill and the decode GEMVs (2 for quartet), then project's variant, vec's
// (16 + its columns), for expansion its inputs, and the tile variant with the band width
// starting at bit 13. tensil_metal_install_dense_one installs singleDown's generated kernel.
extern "C" void tensil_metal_plan_kernels(const ResidualPlan *plan, unsigned *kernels) {
    kernels[0] = plan->tileVariant;
    kernels[1] = plan->gate32 ? plan->narrowCols | 1u << 11 : 0;
    kernels[2] = plan->mlpP512 != nil;
    kernels[3] = plan->expand16 != nil;
    kernels[4] = plan->gateUpPrefill != nil;
    kernels[5] = plan->gemv != nil;
    kernels[6] = plan->gemvResidual != nil;
    const bool quartet = plan->width < 4096 && decodeGemv() != DecodeGemv::Wide;
    const unsigned wide = !plan->gemvWide ? 0 : quartet ? 2 : 1;
    kernels[7] = wide;
    kernels[8] = plan->gemvQkv ? wide : 0;
    kernels[9] = plan->projectVariant;
    kernels[10] = plan->vec ? 16 + plan->vecCols : 0;
    kernels[11] = plan->expansion ? plan->groups : 0;
    kernels[12] = plan->banded ? plan->tileVariant | (tileBands() << 13) : 0;
}

// Slot 13 keeps the stock tile for rows outside the M2 measurements.
extern "C" bool tensil_metal_use_kernel(ResidualPlan *plan, void *pipeline, unsigned slot) {
#ifdef TENSIL_METAL_TEST_HOOKS
    if (slot == 13 && failM2Install) return false;
#endif
    auto p = (__bridge id<MTLComputePipelineState>)pipeline;
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < (slot == 4 || (slot >= 5 && slot <= 7) ? 256 : slot >= 9 && slot <= 10 ? 32 : 128))
        return false;
    if (slot == 3 && (p.staticThreadgroupMemoryLength > p.device.maxThreadgroupMemoryLength || !checkExpand16Layout(p)))
        return false;
    if (slot == 0 || slot >= 13) identifyTile(p, plan->tileVariant);
    if (slot == 1) identifyTile(p, plan->narrowCols | 1u << 11);
    if (slot == 12) identifyTile(p, plan->tileVariant | (tileBands() << 13));
    id<MTLComputePipelineState> __strong *slots[] = {&plan->tile, &plan->gate32, &plan->mlpP512, &plan->expand16,
                                                     &plan->gateUpPrefill, &plan->gemv, &plan->gemvResidual, &plan->gemvWide,
                                                     &plan->gemvQkv, &plan->project, &plan->vec, &plan->expansion,
                                                     &plan->banded, &plan->m2Tile, &plan->khTile, &plan->oneTile};
    *slots[slot] = p;
    return true;
}

extern "C" bool tensil_metal_plan_simdgroup_gemm(const ResidualPlan *plan) {
    return plan->bf16Gemm && !strcmp(plan->bf16Gemm->path, "simdgroup-matrix");
}

// The simdgroup-matrix GEMM variants compiled from `sources` with `copy` for copy4, once per process, after
// the stock self-check passes on them; null if they do not.
extern "C" const void *tensil_metal_bf16_gemm_generated(const char *const *sources, void *copy) {
    @autoreleasepool {
        static const Bf16Gemm *gemm = [&]() -> const Bf16Gemm * {
            auto device = sharedDevice();
            const Bf16Gemm *stock = bf16Gemm(device);
            if (!stock) return nullptr;
            Bf16Gemm made = makeBf16Gemm(device, false, sources, (__bridge id<MTLComputePipelineState>)copy);
            return made.plain ? new Bf16Gemm(made) : nullptr;
        }();
        return gemm;
    }
}

// The FP32-x simdgroup-matrix GEMM variants compiled from `sources` with `copy` for copy4, once per process,
// after their self-check passes; null if it does not.
extern "C" const void *tensil_metal_f32_gemm_generated(const char *const *sources, void *copy) {
    @autoreleasepool {
        static const Bf16Gemm *gemm = [&]() -> const Bf16Gemm * {
            auto device = sharedDevice();
            Bf16Gemm made = makeBf16Gemm(device, false, sources, (__bridge id<MTLComputePipelineState>)copy, true);
            return made.plain ? new Bf16Gemm(made) : nullptr;
        }();
        return gemm;
    }
}

extern "C" void tensil_metal_use_gemm(ResidualPlan *plan, const void *gemm) {
    plan->bf16Gemm = static_cast<const Bf16Gemm *>(gemm);
}

extern "C" __attribute__((visibility("hidden"))) bool tensil_metal_mx_route(const ResidualPlan *plan, unsigned *cols) {
    *cols = plan->vec ? plan->vecCols : 0;
    return plan->one != nil;
}

// The base Apple M2. The generated RMSNorm, sum and exp qualified on its 10-core GPU; the 8-core one
// shares the name and is covered without a measurement.
extern "C" bool tensil_metal_m2(void) {
    return isGpu(sharedDevice(), @"Apple M2", @"applegpu_g14g");
}

extern "C" unsigned tensil_metal_gpu_cores(void) {
#ifdef TENSIL_METAL_TEST_HOOKS
    if (std::getenv("TENSIL_TEST_RMS_40")) return 40;
#endif
    static const unsigned cores = []() -> unsigned {
        auto match = IORegistryEntryIDMatching(sharedDevice().registryID);
        if (!match) return 0;
        auto service = IOServiceGetMatchingService(MACH_PORT_NULL, match);
        if (!service) return 0;
        auto value = IORegistryEntryCreateCFProperty(service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        IOObjectRelease(service);
        if (!value) return 0;
        // CFNumber can report a successful integer conversion after truncation or overflow.
        double count = 0;
        bool valid = CFGetTypeID(value) == CFNumberGetTypeID() &&
            CFNumberGetValue((CFNumberRef)value, kCFNumberDoubleType, &count);
        CFRelease(value);
        return valid && count > 0 && count <= UINT32_MAX && std::trunc(count) == count ? unsigned(count) : 0;
    }();
    return cores;
}

extern "C" bool tensil_metal_apple8_only(void) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
    if (@available(macOS 14.0, *)) {
        auto device = sharedDevice();
        return hasFamily(device, MTLGPUFamilyApple8) && !hasFamily(device, MTLGPUFamilyApple9);
    }
#endif
    return false;
}

static NSString *const strictSwiGluShader = @R"msl(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

kernel void strict_swiglu(device float *x [[buffer(0)]], device bfloat *gate [[buffer(1)]],
                         device bfloat *up [[buffer(2)]], device float *out [[buffer(3)]],
                         uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    auto a = tensor(x,dextents<int,2>{1536,512},array<int,2>{1,1536});
    auto b = tensor(gate,dextents<int,2>{1536,8960},array<int,2>{1,1536});
    auto c = tensor(up,dextents<int,2>{1536,8960},array<int,2>{1,1536});
    auto lhs = a.slice(0,32*g.y);
    auto wg = b.slice(0,32*g.x);
    auto wu = c.slice(0,32*g.x);
    constexpr auto shape = matmul2d_descriptor(32,32,int(dynamic_extent),false,true,false);
    matmul2d<shape,execution_simdgroups<4>> op;
    using A = remove_addrspace_t<decltype(lhs)>;
    using B = remove_addrspace_t<decltype(wg)>;
    threadgroup float gt[32*32], ut[32*32];
    {
        auto acc = op.get_destination_cooperative_tensor<A,B,float>();
        op.run(lhs,wg,acc);
        auto tile = tensor(gt,dextents<int,2>{32,32},array<int,2>{1,32});
        acc.store(tile);
    }
    {
        auto acc = op.get_destination_cooperative_tensor<A,B,float>();
        op.run(lhs,wu,acc);
        auto tile = tensor(ut,dextents<int,2>{32,32},array<int,2>{1,32});
        acc.store(tile);
    }
    // Pair by tile coordinates rather than assuming the fragments enumerate elements in the same order.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32*32; i += 128) {
        uint j = (32*g.y+i/32)*8960+32*g.x+i%32;
        out[j] = ::multiply(gated(gt[i],gt[i]),ut[i]);
    }
}

kernel void strict_swiglu_copy(device const uint *src [[buffer(0)]], device uint *dst [[buffer(1)]],
                              uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
}
)msl";

struct StrictSwiGlu {
    id<MTLComputePipelineState> product, copy;
};

// The M5 Max strict SwiGLU's pipelines, for the route record: 0 not tried, 1 available, 2 unavailable.
static std::atomic_int strictSwiGluState;

extern "C" const StrictSwiGlu *tensil_metal_strict_swiglu() {
    if (m5Fail & 1) return nullptr;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        static const StrictSwiGlu pipelines = []() -> StrictSwiGlu {
            auto device = sharedDevice();
            if (!tensil_metal_m5_max() || !hasFamily(device, MTLGPUFamilyApple10)) return {};
            auto options = rowMathOptions();
            options.languageVersion = MTLLanguageVersion4_0;
            options.preprocessorMacros = @{@"TENSIL_SIMD_RMS": @1};
            NSError *libError = nil, *productError = nil, *copyError = nil;
            auto lib = [device newLibraryWithSource:[pointShader stringByAppendingString:strictSwiGluShader]
                                            options:options error:&libError];
            auto productFn = [lib newFunctionWithName:@"strict_swiglu"];
            auto copyFn = [lib newFunctionWithName:@"strict_swiglu_copy"];
            auto product = makePipeline(device, productFn, &productError, false);
            auto copy = makePipeline(device, copyFn, &copyError, false);
            const bool productOk = product.threadExecutionWidth == 32 && product.maxTotalThreadsPerThreadgroup >= 128 &&
                product.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength;
            if (!productOk || copy.maxTotalThreadsPerThreadgroup < 128) {
                NSString *name = !lib ? @"library" : !productOk ? @"strict_swiglu" : @"strict_swiglu_copy";
                NSError *error = !lib ? libError : !productOk ? productError : copyError;
                NSLog(@"M5 P512 strict gate/up epilogue unavailable: %@: %@", name,
                      error.localizedDescription ?: @"missing or incompatible pipeline");
                strictSwiGluState = 2;
                return {};
            }
            strictSwiGluState = 1;
            count(1);
            count(1);
            return {product, copy};
        }();
        return pipelines.product ? &pipelines : nullptr;
    }
#endif
    return nullptr;
}

// The strict_swiglu set compiled from `product` and `copy` once per process, as the stock set builds; null
// without the stock set or if a generated kernel fails its options.
extern "C" const void *tensil_metal_strict_swiglu_generated(const char *product, const char *copy) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            static const StrictSwiGlu *made = [&]() -> const StrictSwiGlu * {
                if (!tensil_metal_strict_swiglu()) return nullptr;
                auto device = sharedDevice();
                auto options = rowMathOptions();
                options.languageVersion = MTLLanguageVersion4_0;
                auto build = [&](const char *text, NSString *name) -> id<MTLComputePipelineState> {
                    NSError *error = nil;
                    auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:text] options:options error:&error];
                    auto fn = [lib newFunctionWithName:name];
                    auto p = makePipeline(device, fn, &error, true);
                    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128 ||
                        p.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
                        NSLog(@"generated %@ unavailable: %@", name, error.localizedDescription ?: @"incompatible pipeline");
                        return nil;
                    }
                    count(1);
                    return p;
                };
                auto p = build(product, @"strict_swiglu"), c = build(copy, @"strict_swiglu_copy");
                return p && c ? new StrictSwiGlu{p, c} : nullptr;
            }();
            return made;
        }
    }
#endif
    return nullptr;
}

// Each row of x splits into hi = fp16(x*2^-e)*2^e, with e = floor(log2 max|x|) - 14, and lo, the same
// rounding of x - hi with its own row exponent. A half times a BF16 weight is exact in FP32, so hi and lo
// run against the BF16 weights directly; each product is unscaled and the two added in FP32. A row with a
// non-finite element, or one so large that hi rounds to 2^15 and unscales to Inf (|x| >= 0x1.ffep127), has
// no row scale: then the whole call runs the default kernel's code instead, expansion or strict_swiglu,
// for its bits. A finite row's bits therefore depend on whether another
// row in the same call is non-finite.
static NSString *const fp16x2Shader = @R"msl(
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

static int fp16x2_exponent(float m, threadgroup float *part, uint lane, uint group) {
    m = simd_max(m);
    if (lane == 0) part[group] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = part[0];
    for (uint i = 1; i < 8; ++i) m = max(m, part[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m > 0.f ? ilogb(m) - 14 : 0;
}

// Whether any of the call's rows is non-finite, for a threadgroup of 128 threads.
static bool fp16x2_any(device const uint *bad, uint rows, uint t, uint lane, uint group, threadgroup uint *part) {
    uint b = 0;
    for (uint i = t; i < rows; i += 128) b |= bad[i];
    b = simd_or(b);
    if (lane == 0) part[group] = b;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return part[0] | part[1] | part[2] | part[3];
}

kernel void fp16x2_split(device const float *x [[buffer(0)]], device half *planes [[buffer(1)]],
                         device int *exps [[buffer(2)]], constant uint2 &d [[buffer(3)]], device uint *bad [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    const uint k = d.x, rows = d.y;
    device const float *src = x + row*k;
    device half *hi = planes + row*k, *lo = planes + (rows+row)*k;
    threadgroup float part[8];
    threadgroup uint flags[8];
    float m = 0.f;
    uint nonfinite = 0;
    for (uint i = t; i < k; i += 256) {
        m = max(m, abs(src[i]));
        nonfinite |= !(abs(src[i]) < 0x1.ffep127f);
    }
    nonfinite = simd_or(nonfinite);
    if (lane == 0) flags[group] = nonfinite;
    const int e = fp16x2_exponent(m, part, lane, group);
    m = 0.f;
    for (uint i = t; i < k; i += 256) {
        hi[i] = half(ldexp(src[i], -e));
        m = max(m, abs(src[i] - ldexp(float(hi[i]), e)));
    }
    const int f = fp16x2_exponent(m, part, lane, group);
    for (uint i = t; i < k; i += 256) lo[i] = half(ldexp(src[i] - ldexp(float(hi[i]), e), -f));
    if (t == 0) {
        exps[row] = e;
        exps[rows+row] = f;
        uint any = 0;
        for (uint i = 0; i < 8; ++i) any |= flags[i];
        bad[row] = any;
    }
}

template <typename W>
static void fp16x2_tile(device half *planes, device W *w, int rows, int k, int n, uint2 g, threadgroup float *hiTile,
                        threadgroup float *loTile) {
    auto hi = tensor(planes, dextents<int,2>{k,rows}, array<int,2>{1,k});
    auto lo = tensor(planes+rows*k, dextents<int,2>{k,rows}, array<int,2>{1,k});
    auto b = tensor(w, dextents<int,2>{k,n}, array<int,2>{1,k});
    auto rhs = b.slice(0,32*g.x);
    auto hiRows = hi.slice(0,32*g.y);
    auto loRows = lo.slice(0,32*g.y);
    constexpr auto shape = matmul2d_descriptor(32,32,int(dynamic_extent),false,true,false);
    matmul2d<shape,execution_simdgroups<4>> op;
    using A = remove_addrspace_t<decltype(hiRows)>;
    using B = remove_addrspace_t<decltype(rhs)>;
    {
        auto acc = op.get_destination_cooperative_tensor<A,B,float>();
        op.run(hiRows,rhs,acc);
        auto tile = tensor(hiTile,dextents<int,2>{32,32},array<int,2>{1,32});
        acc.store(tile);
    }
    {
        auto acc = op.get_destination_cooperative_tensor<A,B,float>();
        op.run(loRows,rhs,acc);
        auto tile = tensor(loTile,dextents<int,2>{32,32},array<int,2>{1,32});
        acc.store(tile);
    }
}

kernel void fp16x2_swiglu(device half *planes [[buffer(0)]], device const int *exps [[buffer(1)]],
                          device bfloat *gate [[buffer(2)]], device bfloat *up [[buffer(3)]], device float *out [[buffer(4)]],
                          constant uint4 &d [[buffer(5)]], device const uint *bad [[buffer(6)]],
                          uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    const int rows = d.x, k = d.y, n = d.z;
    threadgroup uint part[4];
    if (fp16x2_any(bad, rows, t, lane, group, part)) return;
    threadgroup float tiles[4][32*32];
    fp16x2_tile(planes,gate,rows,k,n,g,tiles[0],tiles[1]);
    fp16x2_tile(planes,up,rows,k,n,g,tiles[2],tiles[3]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32*32; i += 128) {
        const uint r = 32*g.y+i/32;
        const float gv = ldexp(tiles[0][i],exps[r])+ldexp(tiles[1][i],exps[rows+r]);
        const float uv = ldexp(tiles[2][i],exps[r])+ldexp(tiles[3][i],exps[rows+r]);
        out[r*n+32*g.x+i%32] = ::multiply(gated(gv,gv),uv);
    }
}

kernel void fp16x2_project(device half *planes [[buffer(0)]], device const int *exps [[buffer(1)]],
                           device bfloat *w [[buffer(2)]], device float *out [[buffer(3)]],
                           constant uint4 &d [[buffer(4)]], device const uint *bad [[buffer(5)]],
                           uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    const int rows = d.x, k = d.y, n = d.z;
    threadgroup uint part[4];
    if (fp16x2_any(bad, rows, t, lane, group, part)) return;
    threadgroup float tiles[2][32*32];
    fp16x2_tile(planes,w,rows,k,n,g,tiles[0],tiles[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32*32; i += 128) {
        const uint r = 32*g.y+i/32;
        out[r*n+32*g.x+i%32] = ldexp(tiles[0][i],exps[r])+ldexp(tiles[1][i],exps[rows+r]);
    }
}

// strict_swiglu's code at any multiple of 32 rows, run only when the call has a non-finite row.
kernel void fp16x2_swiglu_default(device float *x [[buffer(0)]], device const uint *bad [[buffer(1)]],
                                  device bfloat *gate [[buffer(2)]], device bfloat *up [[buffer(3)]],
                                  device float *out [[buffer(4)]], constant uint4 &d [[buffer(5)]],
                                  device atomic_uint *fallbacks [[buffer(6)]], uint2 g [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    const int rows = d.x, k = d.y, n = d.z;
    threadgroup uint part[4];
    if (!fp16x2_any(bad, rows, t, lane, group, part)) return;
    if (t == 0 && g.x == 0 && g.y == 0) atomic_fetch_add_explicit(fallbacks,1u,memory_order_relaxed);
    auto a = tensor(x,dextents<int,2>{k,rows},array<int,2>{1,k});
    auto b = tensor(gate,dextents<int,2>{k,n},array<int,2>{1,k});
    auto c = tensor(up,dextents<int,2>{k,n},array<int,2>{1,k});
    auto lhs = a.slice(0,32*g.y);
    auto wg = b.slice(0,32*g.x);
    auto wu = c.slice(0,32*g.x);
    constexpr auto shape = matmul2d_descriptor(32,32,int(dynamic_extent),false,true,false);
    matmul2d<shape,execution_simdgroups<4>> op;
    using A = remove_addrspace_t<decltype(lhs)>;
    using B = remove_addrspace_t<decltype(wg)>;
    threadgroup float gt[32*32], ut[32*32];
    {
        auto acc = op.get_destination_cooperative_tensor<A,B,float>();
        op.run(lhs,wg,acc);
        auto tile = tensor(gt,dextents<int,2>{32,32},array<int,2>{1,32});
        acc.store(tile);
    }
    {
        auto acc = op.get_destination_cooperative_tensor<A,B,float>();
        op.run(lhs,wu,acc);
        auto tile = tensor(ut,dextents<int,2>{32,32},array<int,2>{1,32});
        acc.store(tile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = t; i < 32*32; i += 128) out[(32*g.y+i/32)*n+32*g.x+i%32] = ::multiply(gated(gt[i],gt[i]),ut[i]);
}

// The expansion kernel's code, run only when the call has a non-finite row.
kernel void fp16x2_project_default(device float *x [[buffer(0)]], device const uint *bad [[buffer(1)]],
                                   device bfloat *w [[buffer(2)]], device float *y [[buffer(3)]],
                                   constant uint4 &d [[buffer(4)]], device atomic_uint *fallbacks [[buffer(5)]],
                                   uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    const int m = d.x, k = d.y, n = d.z;
    threadgroup uint part[4];
    if (!fp16x2_any(bad, m, t, lane, group, part)) return;
    if (t == 0 && g.x == 0 && g.y == 0) atomic_fetch_add_explicit(fallbacks,1u,memory_order_relaxed);
    auto a = tensor(x, dextents<int,2>{k,m}, array<int,2>{1,k});
    auto b = tensor(w, dextents<int,2>{k,n}, array<int,2>{1,k});
    auto c = tensor(y, dextents<int,2>{n,m}, array<int,2>{1,n});
    auto at = a.slice(0,32*g.y);
    auto bt = b.slice(0,32*g.x);
    auto ct = c.slice(32*g.x,32*g.y);
    constexpr auto shape = matmul2d_descriptor(32,32,int(dynamic_extent),false,true,false);
    matmul2d<shape,execution_simdgroups<4>> op;
    op.run(at,bt,ct);
}
)msl";

struct Fp16x2 {
    id<MTLComputePipelineState> split, swiglu, project, swigluDefault, projectDefault;
};
static std::atomic_int fp16x2Check;
// Whether the self-check's matrix unit kept a subnormal half (1) or read it as zero (2); 0 before it runs.
static std::atomic_int fp16x2Subnormal;
// Calls whose input had a non-finite row and so ran the default kernel's code, counted on the GPU: a
// run's count is complete once its results are read.
static id<MTLBuffer> fp16x2Fallbacks;

static unsigned fp16x2FallbackRuns(bool reset) {
    if (!fp16x2Fallbacks) return 0;
    auto n = static_cast<uint32_t *>(fp16x2Fallbacks.contents);
    return reset ? __atomic_exchange_n(n, 0u, __ATOMIC_RELAXED) : __atomic_load_n(n, __ATOMIC_RELAXED);
}

// The planes skip an FP16 weight copy only if half x BF16 products are exact: one nonzero product per
// output, with weight exponents from 2^-4 down to 2^-43, must come back bit for bit. Row 31 instead
// holds a subnormal half in its low plane, which a device may keep or flush; either is recorded.
static bool checkFp16x2(const Fp16x2 &p) {
    constexpr unsigned K = 32;
    struct Tile { uint16_t x[2][32][K]; int exps[64]; uint16_t w[32][K]; float y[32][32]; uint32_t bad[32]; };
    auto device = p.project.device;
    auto buffer = [device newBufferWithLength:sizeof(Tile) options:MTLResourceStorageModeShared];
    if (!buffer) return false;
    count(0);
    auto tile = static_cast<Tile *>(buffer.contents);
    std::memset(tile, 0, sizeof(Tile));
    for (unsigned i = 0; i < 32; ++i) {
        const _Float16 a = _Float16(std::ldexp(1.f + float(i*37 % 1024)/1024.f, 14));
        std::memcpy(&tile->x[0][i][i], &a, sizeof(a));
        for (unsigned j = 0; j < 32; ++j) {
            const float v = std::ldexp(1.f + float((i*7+j*13) % 128)/128.f, -4 - int((i+3*j) % 40));
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof(bits));
            tile->w[j][i] = bits >> 16;
        }
    }
    tile->x[0][31][31] = 0;
    tile->x[1][31][0] = 0x0010;
    auto queue = [device newCommandQueue];
    auto cb = [queue commandBuffer];
    if (!cb) return false;
    count(2);
    auto enc = [cb computeCommandEncoder];
    if (!enc) return false;
    count(3);
    bindPipeline(enc, p.project);
    [enc setBuffer:buffer offset:offsetof(Tile, x) atIndex:0];
    [enc setBuffer:buffer offset:offsetof(Tile, exps) atIndex:1];
    [enc setBuffer:buffer offset:offsetof(Tile, w) atIndex:2];
    [enc setBuffer:buffer offset:offsetof(Tile, y) atIndex:3];
    const unsigned dims[] = {32, K, 32, 0};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    [enc setBuffer:buffer offset:offsetof(Tile, bad) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    unsigned kept = 0, flushed = 0;
    for (unsigned i = 0; i < 32; ++i) for (unsigned j = 0; j < 32; ++j) {
        const uint32_t bits = uint32_t(tile->w[j][i == 31 ? 0 : i]) << 16;
        float w;
        std::memcpy(&w, &bits, sizeof(w));
        if (i == 31) {
            kept += tile->y[i][j] == std::ldexp(w, -20);
            flushed += tile->y[i][j] == 0.f;
            continue;
        }
        _Float16 a;
        std::memcpy(&a, &tile->x[0][i][i], sizeof(a));
        if (tile->y[i][j] != float(a)*w) return false;
    }
    if (kept != 32 && flushed != 32) return false;
    fp16x2Subnormal = kept == 32 ? 1 : 2;
    return true;
}

static const Fp16x2 *fp16x2() {
    if (m5Fail & 1) return nullptr;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        static const Fp16x2 pipelines = []() -> Fp16x2 {
            auto device = sharedDevice();
            if (!std::getenv("TENSIL_M5_PREFILL_GEMM") || prefillGemmInvalid() || !tensil_metal_m5_max() ||
                !hasFamily(device, MTLGPUFamilyApple10)) return {};
            fp16x2Check = Unavailable;
            auto options = rowMathOptions();
            options.languageVersion = MTLLanguageVersion4_0;
            options.preprocessorMacros = @{@"TENSIL_SIMD_RMS": @1};
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:[pointShader stringByAppendingString:fp16x2Shader] options:options error:&error];
            NSString *failed = lib ? nil : @"library";
            auto pipeline = [&](NSString *name, NSUInteger threads) -> id<MTLComputePipelineState> {
                auto fn = [lib newFunctionWithName:name];
                NSError *pipelineError = nil;
                auto p = makePipeline(device, fn, &pipelineError, false);
                if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < threads ||
                    p.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
                    if (!failed) failed = name, error = pipelineError;
                    return nil;
                }
                count(1);
                return p;
            };
            const Fp16x2 p{pipeline(@"fp16x2_split", 256), pipeline(@"fp16x2_swiglu", 128), pipeline(@"fp16x2_project", 128),
                           pipeline(@"fp16x2_swiglu_default", 128), pipeline(@"fp16x2_project_default", 128)};
            fp16x2Fallbacks = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            if (fp16x2Fallbacks) count(0);
            if (!p.split || !p.swiglu || !p.project || !p.swigluDefault || !p.projectDefault || !fp16x2Fallbacks) {
                if (failed) NSLog(@"M5 fp16x2 prefill GEMM unavailable: %@: %@", failed,
                                  error.localizedDescription ?: @"missing or incompatible pipeline");
                else NSLog(@"M5 fp16x2 prefill GEMM unavailable: could not allocate its fallback counter");
                return {};
            }
            if (!checkFp16x2(p)) {
                NSLog(@"M5 fp16x2 prefill GEMM failed its half x BF16 exactness check");
                fp16x2Check = Failed;
                return {};
            }
            fp16x2Check = Passed;
            return p;
        }();
        return pipelines.split ? &pipelines : nullptr;
    }
#endif
    return nullptr;
}

// The fp16x2 kernels compiled from `sources` once per process, in Fp16x2's order; null without the stock
// set or if a generated kernel fails the stock options.
extern "C" const void *tensil_metal_fp16x2_generated(const char *const *sources) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            static const Fp16x2 *made = [&]() -> const Fp16x2 * {
                const Fp16x2 *stock = fp16x2();
                if (!stock) return nullptr;
                auto device = sharedDevice();
                auto options = rowMathOptions();
                options.languageVersion = MTLLanguageVersion4_0;
                NSString *const names[] = {@"fp16x2_split", @"fp16x2_swiglu", @"fp16x2_project", @"fp16x2_swiglu_default",
                                           @"fp16x2_project_default"};
                id<MTLComputePipelineState> kernels[5];
                for (unsigned i = 0; i < 5; ++i) {
                    NSError *error = nil;
                    auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:sources[i]] options:options error:&error];
                    auto fn = [lib newFunctionWithName:names[i]];
                    auto p = makePipeline(device, fn, &error, true);
                    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < (i ? 128 : 256) ||
                        p.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) {
                        NSLog(@"generated %@ unavailable: %@", names[i], error.localizedDescription ?: @"incompatible pipeline");
                        return nullptr;
                    }
                    count(1);
                    kernels[i] = p;
                }
                return new Fp16x2{kernels[0], kernels[1], kernels[2], kernels[3], kernels[4]};
            }();
            return made;
        }
    }
#endif
    return nullptr;
}

static id<MTLComputePipelineState> rowPipeline(unsigned kind) {
    static std::mutex mutex;
    static id<MTLLibrary> lib;
    static id<MTLComputePipelineState> pipelines[19];
    std::lock_guard lock(mutex);
    auto &pipeline = pipelines[kind];
    if (!pipeline) {
        auto device = sharedDevice();
        NSError *error = nil;
        if (!lib) {
            auto options = rowMathOptions();
            options.preprocessorMacros = @{@"TENSIL_SIMD_RMS": @(hasFamily(device, MTLGPUFamilyApple7))};
            lib = [device newLibraryWithSource:pointShader options:options error:&error];
            if (!lib) { NSLog(@"%@", error); return nil; }
        }
        NSString *const names[] = {@"pointwise", @"scan_rows", @"reduce_rows", @"argsort_rows", @"index_rows", @"normalize_rows", @"unique_rows", @"project_indexed", @"copy_view", @"matmul_dense", @"append_f32", @"rms_single", @"gate_up_direct", @"gate_up_prefill", @"post_qkv", @"concat_part", @"conv2d", @"embedding", @"rms_single_staged"};
        auto fn = [lib newFunctionWithName:names[kind]];
        pipeline = makePipeline(device, fn, &error, false);
        if (!pipeline) { NSLog(@"%@ unavailable: %@", names[kind], error.localizedDescription ?: @"missing function"); return nil; }
        count(1);
    }
    return pipeline;
}

#ifdef TENSIL_METAL_TEST_HOOKS
static bool testPoints(bool stock, unsigned points = 3) {
    if (pointCount != points || points > std::size(pointPipelines)) return false;
    @autoreleasepool {
        auto point = (__bridge void *)rowPipeline(0);
        for (unsigned i = 0; i < points; ++i) if ((pointPipelines[i] == point) != stock) return false;
        return true;
    }
}
static bool testRows(bool stock, unsigned scans, unsigned kind, unsigned points = 3) {
    if (scanCount != scans || !testPoints(stock, points)) return false;
    @autoreleasepool {
        auto scan = (__bridge void *)rowPipeline(kind);
        for (unsigned i = 0; i < scans; ++i) if ((scanPipelines[i] == scan) != stock) return false;
        return true;
    }
}
extern "C" bool tensil_metal_test_argsort(bool stock) { return testRows(stock, 1, 3, 0); }
extern "C" bool tensil_metal_test_softmax(bool stock, unsigned points) { return testRows(stock, 2, 2, points); }
extern "C" bool tensil_metal_test_group_norm(bool stock) { return testRows(stock, 1, 5); }
extern "C" bool tensil_metal_test_layer_norm(bool stock) { return testRows(stock, 1, 5, 2); }
extern "C" bool tensil_metal_test_quick_gelu(bool stock) { return testPoints(stock); }
extern "C" bool tensil_metal_test_point(bool stock) { return !scanCount && testPoints(stock, 1); }
extern "C" bool tensil_metal_test_clip_embedding(bool stock, unsigned views) {
    if (embeddingCount != 1 || viewCount != views || !testPoints(stock, 1)) return false;
    @autoreleasepool {
        return (embeddingPipeline == (__bridge void *)rowPipeline(17)) == stock &&
            (!views || (viewPipeline && (viewPipeline == (__bridge void *)rowPipeline(8)) == stock));
    }
}
extern "C" bool tensil_metal_test_views_points(bool stock, void *view, unsigned views, unsigned points) {
    return viewCount == views && viewPipeline == view && testPoints(stock, points) &&
        !scanCount && !matmulCount && !convCount && !embeddingCount && !concatCount;
}
extern "C" bool tensil_metal_test_timestep(bool stock) {
    if (concatCount != 1 || !testPoints(stock, 5)) return false;
    @autoreleasepool { return (concatPipeline == (__bridge void *)rowPipeline(15)) == stock; }
}
extern "C" bool tensil_metal_test_conv(bool stock, unsigned views, unsigned points, bool join) {
    if (viewCount != views || convCount != 1 || concatCount != unsigned(join) || !testPoints(stock, points) ||
        scanCount || matmulCount || embeddingCount) return false;
    @autoreleasepool {
        return (convPipeline == (__bridge void *)rowPipeline(16)) == stock &&
            (!views || (viewPipeline && (viewPipeline == (__bridge void *)rowPipeline(8)) == stock)) &&
            (!join || (concatPipeline == (__bridge void *)rowPipeline(15)) == stock);
    }
}
#endif

extern "C" void *tensil_metal_view_pipeline() {
    @autoreleasepool { return (__bridge void *)rowPipeline(8); }
}

extern "C" void *tensil_metal_concat_pipeline() {
    @autoreleasepool { return (__bridge void *)rowPipeline(15); }
}

extern "C" void *tensil_metal_gate_up_pipeline() {
    @autoreleasepool { return (__bridge void *)rowPipeline(12); }
}

extern "C" void *tensil_metal_post_qkv_pipeline() {
    @autoreleasepool {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0,*)) {
            auto device=sharedDevice();
            if (tensil_metal_capability() || tensil_metal_post_qkv_prefill() ? hasFamily(device, MTLGPUFamilyApple7) :
                tensil_metal_m5_max() || isGpu(device, @"Apple M1 Max", @"applegpu_g13s")) {
                static auto pipeline = rowPipeline(14);
                return (__bridge void *)pipeline;
            }
        }
#endif
        return nullptr;
    }
}

extern "C" void *tensil_metal_matmul_pipeline() {
    @autoreleasepool { return (__bridge void *)rowPipeline(9); }
}

extern "C" void *tensil_metal_conv2d_pipeline() {
    @autoreleasepool { return (__bridge void *)rowPipeline(16); }
}

extern "C" void *tensil_metal_embedding_pipeline() {
    @autoreleasepool { return (__bridge void *)rowPipeline(17); }
}

// Compiles a generated kernel's text once and keeps its pipeline for the process, like rowPipeline's, because
// plans borrow it.
extern "C" void *tensil_metal_generated_pipeline(const char *source, const char *name) {
#ifdef TENSIL_METAL_TEST_HOOKS
    if (failOptionalKernels && (!strcmp(name, "gate_up_direct") || !strcmp(name, "post_qkv"))) return nullptr;
    if ((!strcmp(name, "argsort_rows") || !strcmp(name, "conv2d") || !strcmp(name, "matmul_tiled")) &&
        std::exchange(failM2Install, false)) return nullptr;
    if (!strcmp(name, "copy_view") && std::exchange(failViewInstall, false)) return nullptr;
#endif
    @autoreleasepool {
        static std::mutex mutex;
        static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines = [NSMutableDictionary new];
        std::lock_guard lock(mutex);
        auto text = [NSString stringWithUTF8String:source];
        id<MTLComputePipelineState> pipeline = pipelines[text];
        if (!pipeline) {
            auto device = sharedDevice();
            NSError *err = nil;
            auto lib = [device newLibraryWithSource:text options:rowMathOptions() error:&err];
            auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            pipeline = makePipeline(device, fn, &err, true);
            if (!pipeline) { NSLog(@"generated %s unavailable: %@", name, err); return nullptr; }
            pipelines[text] = pipeline;
            if (!strcmp(name, "decode_gemv_quartet")) quartetPipeline = (__bridge void *)pipeline;
            if (!strcmp(name, "decode_gemv_quartet_qkv")) quartetQkvPipeline = (__bridge void *)pipeline;
            count(1);
        }
        return (__bridge void *)pipeline;
    }
}

// tensil_metal_generated_pipeline for a kernel that runs MPP `matmul2d`: the Metal 4 language and safe
// math, as the stock MPP kernels build; null before macOS 26.
// The generated MPP text fails to compile on macOS 26.3 with the Xcode 26.1.1 SDK; 27.2 is the oldest
// release it has built on.
extern "C" bool tensil_metal_generated_mpp_allowed() {
    @autoreleasepool { return [NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:{27, 2, 0}]; }
}

extern "C" void *tensil_metal_mpp_pipeline(const char *source, const char *name) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            static std::mutex mutex;
            static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *pipelines = [NSMutableDictionary new];
            std::lock_guard lock(mutex);
            auto text = [NSString stringWithUTF8String:source];
            id<MTLComputePipelineState> pipeline = pipelines[text];
            if (!pipeline) {
                auto device = sharedDevice();
                auto options = [MTLCompileOptions new];
                options.languageVersion = MTLLanguageVersion4_0;
                options.mathMode = MTLMathModeSafe;
                NSError *err = nil;
                auto lib = [device newLibraryWithSource:text options:options error:&err];
                auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                pipeline = makePipeline(device, fn, &err, true);
                if (!pipeline) { NSLog(@"generated %s unavailable: %@", name, err); return nullptr; }
                pipelines[text] = pipeline;
                count(1);
            }
            return (__bridge void *)pipeline;
        }
    }
#endif
    return nullptr;
}

extern "C" void *tensil_metal_append_pipeline() {
    @autoreleasepool { return (__bridge void *)rowPipeline(10); }
}

extern "C" uint32_t tensil_metal_post_qkv_p512_lanes() {
    if (!tensil_metal_m5_max()) return 0;
    auto pipeline = (__bridge id<MTLComputePipelineState>)tensil_metal_post_qkv_pipeline();
    return pipeline.maxTotalThreadsPerThreadgroup >= 256 ? 256 : 0;
}

extern "C" PointPlan *tensil_metal_point_prepare(const PointSpec *spec, const char *source, void *generated,
                                                 void *binary, const uint32_t *counts, void *m2) {
    @autoreleasepool {
        id<MTLComputePipelineState> pipeline;
        if (source) {
            auto device = sharedDevice();
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:rowMathOptions() error:&error];
            auto fn = [lib newFunctionWithName:@"broadcast_add"];
            pipeline = makePipeline(device, fn, &error, true);
            if (!pipeline) { NSLog(@"broadcast_add unavailable: %@", error); return nullptr; }
            count(1);
        } else pipeline = generated ? (__bridge id<MTLComputePipelineState>)generated : rowPipeline(0);
        return pipeline ? new PointPlan{pipeline, *spec, source != nullptr,
                                        (__bridge id<MTLComputePipelineState>)binary,
                                        {counts[0], counts[1], counts[2]}, (__bridge id<MTLComputePipelineState>)m2} : nullptr;
    }
}

extern "C" __attribute__((visibility("hidden"))) bool tensil_metal_point_generated(const PointPlan *plan) {
    return plan->generatedAdd;
}

extern "C" __attribute__((visibility("hidden"))) void *tensil_metal_point_pipeline(const PointPlan *plan) {
    return (__bridge void *)plan->pipeline;
}

extern "C" void tensil_metal_point_drop(PointPlan *plan) {
    @autoreleasepool { delete plan; }
}

struct Slots {
    void *const *args, *const *constants, *const *outputs, *const *scratch;
    size_t argsLen, constantsLen, outputsLen;

    id<MTLBuffer> operator[](size_t index) const {
        if (index < argsLen) return (__bridge id<MTLBuffer>)args[index];
        index -= argsLen;
        if (index < constantsLen) return (__bridge id<MTLBuffer>)constants[index];
        index -= constantsLen;
        if (index < outputsLen) return (__bridge id<MTLBuffer>)outputs[index];
        return (__bridge id<MTLBuffer>)scratch[index-outputsLen];
    }
};

static bool m2GenericPoint(const PointSpec &s, uint32_t rows) {
    switch (s.op) {
        case 3: return s.width == 1 && rows == 32 * 8960;
        case 43: if (s.p != 0x1.6a09e6p-4f) return false; [[fallthrough]];
        case 0: return s.width == 1 && rows == 12 * 33;
        case 44: return s.width == 33 && rows == 12 && s.queries == 1;
        case 65: case 67: return s.width == 33 && rows == 12 && s.br == 1 && s.bc == 0;
        default: return false;
    }
}

static void encodePoint(id<MTLComputeCommandEncoder> enc, const PointPlan *plan, id<MTLBuffer> src,
                        id<MTLBuffer> dst, const RunSize &size, const Slots &slots) {
    auto s = plan->spec;
    if (size.width) s.width = size.width;
    s.queries = size.shape[0];
    const size_t count = size_t(s.width)*size.rows;
    // The flat grid folds every leading dimension into the row count.
    const bool binary = plan->binary && count &&
        (count == plan->counts[0] || count == plan->counts[1] || count == plan->counts[2]);
    const auto pipeline = binary ? plan->binary : plan->m2 && m2GenericPoint(s, size.rows) ? plan->m2 : plan->pipeline;
#ifdef TENSIL_METAL_TEST_HOOKS
    if (pointCount < std::size(pointPipelines)) pointPipelines[pointCount] = (__bridge void *)pipeline;
    ++pointCount;
#endif
    bindPipeline(enc, pipeline);
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBuffer:s.b == UINT32_MAX ? src : slots[s.b] offset:0 atIndex:2];
    if (plan->generatedAdd || binary) {
        [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
        return;
    }
    [enc setBuffer:s.c == UINT32_MAX ? src : slots[s.c] offset:0 atIndex:3];
    [enc setBytes:&s length:sizeof(s) atIndex:4];
    [enc dispatchThreads:MTLSizeMake(s.width,size.rows,1) threadsPerThreadgroup:MTLSizeMake(MIN(s.width,plan->pipeline.threadExecutionWidth),1,1)];
}

struct ScanPlan {
    id<MTLComputePipelineState> pipeline;
    uint32_t dims[4];
    bool norm = false;
    id<MTLComputePipelineState> single;
    id<MTLComputePipelineState> ordered;
    bool staged = false;
    // A norm plan prepared under an invalid TENSIL_DECODE_RMS or TENSIL_PREFILL_RMS; runs that encode it
    // fail.
    bool invalid = false;
    bool generatedPipeline = false, generatedSingle = false, generatedOrdered = false;
    bool countGroups = false;
    bool rankColumns = false;
    uint32_t sortThreads = 0;
    id<MTLComputePipelineState> lanes32;
    id<MTLComputePipelineState> decode;
};

// 1536-wide RMSNorm dispatches by kernel, for the route record.
static std::atomic_uint rmsSingleRuns, rmsStagedRuns, rmsOrderedRuns, rmsGeneratedRuns, rmsLanes32Runs;


static ScanPlan *scanPlan(unsigned kind, void *generated, uint32_t width, uint32_t op, uint32_t a, uint32_t b) {
    @autoreleasepool {
        auto pipeline = generated ? (__bridge id<MTLComputePipelineState>)generated : rowPipeline(kind);
        return pipeline ? new ScanPlan{pipeline, {width,op,a,b}} : nullptr;
    }
}

extern "C" ScanPlan *tensil_metal_scan_prepare(uint32_t width, uint32_t op, uint32_t reverse, uint32_t inclusive, void *generated) {
    return scanPlan(1, generated, width, op, reverse, inclusive);
}

extern "C" ScanPlan *tensil_metal_reduce_prepare(uint32_t width, uint32_t op, void *generated, void *decode) {
    auto plan = scanPlan(2, generated, width, op, 0, 0);
    if (plan) plan->decode = (__bridge id<MTLComputePipelineState>)decode;
    return plan;
}

extern "C" size_t tensil_metal_max_threads(void *pipeline) {
#ifdef TENSIL_METAL_TEST_HOOKS
    if (failOptionalKernels) return 0;
#endif
    return ((__bridge id<MTLComputePipelineState>)pipeline).maxTotalThreadsPerThreadgroup;
}

extern "C" ScanPlan *tensil_metal_argsort_prepare(uint32_t width, uint32_t descending, void *generated, uint32_t padded) {
    auto plan = scanPlan(3, generated, width, descending, padded, 0);
    if (plan && generated) {
        plan->rankColumns = width <= 32;
        plan->sortThreads = padded / 2;
    }
    return plan;
}

extern "C" __attribute__((visibility("hidden"))) void *tensil_metal_scan_pipeline(const ScanPlan *plan) {
    return (__bridge void *)plan->pipeline;
}

extern "C" ScanPlan *tensil_metal_norm_prepare(uint32_t width, uint32_t groupWidth, uint32_t kind, float eps, void *generated) {
    @autoreleasepool {
        uint32_t bits;
        std::memcpy(&bits,&eps,sizeof(bits));
        auto pipeline = generated ? (__bridge id<MTLComputePipelineState>)generated : rowPipeline(5);
        auto single = kind == 0 && width == 1536 && groupWidth == width &&
            hasFamily(pipeline.device, MTLGPUFamilyApple7) ? rowPipeline(11) : nil;
        // TENSIL_DECODE_RMS=staged, read once per norm plan, selects rms_single_staged for one-row
        // 1536-wide RMSNorm. Any other value makes every run of the plan fail.
        const char *mode = std::getenv("TENSIL_DECODE_RMS");
        const bool invalid = mode && strcmp(mode,"staged");
        if (invalid) NSLog(@"invalid TENSIL_DECODE_RMS=%s: expected staged", mode);
        auto staged = single && mode && !invalid ? rowPipeline(18) : nil;
        if (staged.threadExecutionWidth == 32 && staged.maxTotalThreadsPerThreadgroup >= 512) single = staged;
        // TENSIL_PREFILL_RMS=ordered gives any Apple7 GPU rms_ordered for multi-row 1536-wide RMSNorm,
        // as M1 Max, M5 Max and the capability route have by default; =lanes does too, and the generated
        // rms_lanes replaces it. Any other value makes every run of the plan fail.
        const char *rms = std::getenv("TENSIL_PREFILL_RMS");
        const bool rmsInvalid = rms && strcmp(rms,"ordered") && strcmp(rms,"lanes");
        if (rmsInvalid) NSLog(@"invalid TENSIL_PREFILL_RMS=%s: expected ordered or lanes", rms);
        id<MTLComputePipelineState> ordered = nil;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 140000
        if (@available(macOS 14.0, *)) {
            auto device = pipeline.device;
            if (kind == 0 && width == 1536 && groupWidth == width && hasFamily(device, MTLGPUFamilyApple7) &&
                ((rms && !rmsInvalid) || tensil_metal_capability() || tensil_metal_m5_max() ||
                 isGpu(device, @"Apple M1 Max", @"applegpu_g13s"))) {
                static id<MTLComputePipelineState> p = [&]() -> id<MTLComputePipelineState> {
                    NSError *error = nil;
                    auto options = rowMathOptions();
                    options.preprocessorMacros = @{@"TENSIL_ORDERED_RMS": @1};
                    auto lib = [device newLibraryWithSource:pointShader options:options error:&error];
                    auto fn = [lib newFunctionWithName:@"rms_ordered"];
                    auto candidate = makePipeline(device, fn, &error, false);
                    if (candidate.threadExecutionWidth != 32 || candidate.maxTotalThreadsPerThreadgroup < 32) {
                        NSLog(@"rms_ordered unavailable: %@", error.localizedDescription ?: @"missing or incompatible pipeline");
                        return nil;
                    }
                    count(1);
                    return candidate;
                }();
                ordered = p;
            }
        }
#endif
        return pipeline ? new ScanPlan{pipeline, {width,groupWidth,kind,bits}, true, single, ordered, single && single == staged,
                                       invalid || rmsInvalid, generated != nullptr} : nullptr;
    }
}

struct RmsKernels { bool single, staged, ordered; };

extern "C" RmsKernels tensil_metal_rms_kernels(const ScanPlan *plan) {
    return {plan->single != nil, plan->staged, plan->ordered != nil};
}

// Installs the generated rms_lanes in place of a plan's multi-row RMSNorm.
extern "C" bool tensil_metal_use_rms_ordered(ScanPlan *plan, void *pipeline) {
    auto p = (__bridge id<MTLComputePipelineState>)pipeline;
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32) return false;
#ifdef TENSIL_METAL_TEST_HOOKS
    if (std::exchange(failM2Install, false)) return false;
#endif
    plan->ordered = p;
    plan->generatedOrdered = true;
    return true;
}

extern "C" bool tensil_metal_install_rms_ordered(ScanPlan *plan, const char *source, const char *name) {
    @autoreleasepool {
        static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *built = [NSMutableDictionary new];
        id<MTLComputePipelineState> pipeline;
        @synchronized (built) {
            pipeline = built[@(name)];
            if (!pipeline) {
                auto device = sharedDevice();
                NSError *err = nil;
                auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:rowMathOptions() error:&err];
                auto fn = [lib newFunctionWithName:@(name)];
                id<MTLComputePipelineState> p = makePipeline(device, fn, &err, true);
                if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32) {
                    NSLog(@"generated %s unavailable: %@", name, err);
                    return false;
                }
                count(1);
                built[@(name)] = pipeline = p;
            }
        }
        if (tensil_metal_prefill_32_only() && !strcmp(name,"rms_lanes")) plan->lanes32 = pipeline;
        else plan->ordered = pipeline;
        plan->generatedOrdered = true;
        return true;
    }
}

extern "C" bool tensil_metal_use_rms_single(ScanPlan *plan, void *pipeline) {
#ifdef TENSIL_METAL_TEST_HOOKS
    if (std::getenv("TENSIL_TEST_RMS_FAIL")) return false;
#endif
    auto p = (__bridge id<MTLComputePipelineState>)pipeline;
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < (plan->staged ? 512 : 32)) return false;
    plan->single = p;
    plan->generatedSingle = true;
    return true;
}

extern "C" void tensil_metal_scan_drop(ScanPlan *plan) {
    @autoreleasepool { delete plan; }
}

extern "C" ScanPlan *tensil_metal_unique_prepare(uint32_t width, uint32_t capacity, float fill, uint32_t count, void *generated) {
    uint32_t bits;
    std::memcpy(&bits,&fill,sizeof(bits));
    auto plan = scanPlan(6, generated, width, capacity, bits, count);
    if (plan) plan->countGroups = generated && count;
    return plan;
}

static void encodeScan(id<MTLComputeCommandEncoder> enc, const ScanPlan *plan, id<MTLBuffer> src,
                       id<MTLBuffer> dst, const RunSize &size) {
    uint32_t dims[4];
    std::memcpy(dims,plan->dims,sizeof(dims));
    if (size.width) {
        dims[0] = size.width;
        if (plan->norm) dims[1] = size.width;
    }
    uint32_t groups = plan->norm ? dims[0]/dims[1] : 1;
    const bool parallel = plan->single && size.rows == 1 && groups == 1 && dims[1] == 1536;
    const bool ordered = plan->ordered && size.rows > 1 && groups == 1 && dims[1] == 1536;
    auto pipeline = ordered ? plan->ordered : parallel ? plan->single : plan->pipeline;
    if (plan->decode && size.rows == 12 && dims[0] == 33) pipeline = plan->decode;
    if (ordered && size.rows == 32 && plan->lanes32) {
        pipeline = plan->lanes32;
        ++rmsLanes32Runs;
    }
#ifdef TENSIL_METAL_TEST_HOOKS
    if (scanCount < 2) scanPipelines[scanCount] = (__bridge void *)pipeline;
    ++scanCount;
#endif
    if (parallel) ++(plan->staged ? rmsStagedRuns : rmsSingleRuns);
    if (ordered) ++rmsOrderedRuns;
    if (plan->norm && dims[2] == 0 && groups == 1 && dims[1] == 1536 &&
        (ordered ? plan->generatedOrdered : parallel ? plan->generatedSingle : plan->generatedPipeline))
        ++rmsGeneratedRuns;
    bindPipeline(enc, pipeline);
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:dims length:sizeof(dims) atIndex:2];
    auto lanes = MTLSizeMake(parallel && plan->staged ? 512 : pipeline.threadExecutionWidth,1,1);
    if (plan->sortThreads) [enc dispatchThreadgroups:MTLSizeMake(size.rows,1,1) threadsPerThreadgroup:MTLSizeMake(plan->sortThreads,1,1)];
    else if (ordered || parallel || plan->countGroups) [enc dispatchThreadgroups:MTLSizeMake(size.rows,1,1) threadsPerThreadgroup:lanes];
    else if (plan->rankColumns) [enc dispatchThreads:MTLSizeMake(dims[0],size.rows,1) threadsPerThreadgroup:lanes];
    else [enc dispatchThreads:MTLSizeMake(size.rows,groups,1) threadsPerThreadgroup:lanes];
}

extern "C" void *tensil_metal_rms_gain_pipeline() {
    static id<MTLComputePipelineState> pipeline = []() -> id<MTLComputePipelineState> {
        @autoreleasepool {
            auto device = sharedDevice();
            auto options = rowMathOptions();
            options.preprocessorMacros = @{@"TENSIL_ORDERED_RMS": @1, @"TENSIL_RMS_GAIN": @1};
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:pointShader options:options error:&error];
            auto fn = [lib newFunctionWithName:@"rms_ordered_gain"];
            auto p = makePipeline(device, fn, &error, false);
            if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32) {
                NSLog(@"rms_ordered_gain unavailable: %@",error);
                return nil;
            }
            count(1);
            return p;
        }
    }();
    return (__bridge void *)pipeline;
}

static bool encodeRmsGain(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline, const ScanPlan *plan,
                          id<MTLBuffer> src, id<MTLBuffer> gain, id<MTLBuffer> dst) {
    constexpr size_t row = 1536*sizeof(float), bytes = 512*row;
    if (!pipeline || !plan->ordered || src == dst || gain == dst || src == gain ||
        src.length < bytes || gain.length < row || dst.length < bytes) return false;
    bindPipeline(enc, pipeline);
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:plan->dims length:sizeof(plan->dims) atIndex:2];
    [enc setBuffer:gain offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(512,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    ++rmsOrderedRuns;
    return true;
}

struct IndexSpec { uint32_t op, width, count, b, c, br, cr, size, start, step; };

struct IndexPlan {
    id<MTLComputePipelineState> pipeline;
    IndexSpec spec;
};

extern "C" IndexPlan *tensil_metal_index_prepare(const IndexSpec *spec, void *generated) {
    @autoreleasepool {
        auto pipeline = generated ? (__bridge id<MTLComputePipelineState>)generated : rowPipeline(4);
        return pipeline ? new IndexPlan{pipeline, *spec} : nullptr;
    }
}

extern "C" __attribute__((visibility("hidden"))) void *tensil_metal_index_pipeline(const IndexPlan *plan) {
    return (__bridge void *)plan->pipeline;
}

extern "C" void tensil_metal_index_drop(IndexPlan *plan) {
    @autoreleasepool { delete plan; }
}

struct BankSpec { uint32_t inputs, outputs, experts, routes, routeStride, ids, idStride, checked; };

struct BankPlan {
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> weights, scales;
    BankSpec spec;
};

extern "C" BankPlan *tensil_metal_bank_prepare(const BankSpec *spec, void *weights, void *scales, void *generated) {
    @autoreleasepool {
        auto pipeline = generated ? (__bridge id<MTLComputePipelineState>)generated : rowPipeline(7);
        return pipeline ? new BankPlan{pipeline, (__bridge id<MTLBuffer>)weights, (__bridge id<MTLBuffer>)scales, *spec} : nullptr;
    }
}

extern "C" __attribute__((visibility("hidden"))) void *tensil_metal_bank_pipeline(const BankPlan *plan) {
    return (__bridge void *)plan->pipeline;
}

extern "C" void tensil_metal_bank_drop(BankPlan *plan) {
    @autoreleasepool { delete plan; }
}

static void encodeBank(id<MTLComputeCommandEncoder> enc, const BankPlan *plan, id<MTLBuffer> src,
                       id<MTLBuffer> dst, uint32_t rows, const Slots &slots, id<MTLBuffer> error) {
    const auto &s = plan->spec;
    const uint32_t mx = plan->scales != nil;
    bindPipeline(enc, plan->pipeline);
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBuffer:slots[s.ids] offset:0 atIndex:2];
    [enc setBuffer:plan->weights offset:0 atIndex:3];
    [enc setBuffer:mx ? plan->scales : plan->weights offset:0 atIndex:4];
    [enc setBuffer:s.checked ? error : dst offset:0 atIndex:5];
    [enc setBytes:&s length:sizeof(s) atIndex:6];
    [enc setBytes:&mx length:sizeof(mx) atIndex:7];
    [enc dispatchThreads:MTLSizeMake(s.outputs,s.routes,rows) threadsPerThreadgroup:MTLSizeMake(plan->pipeline.threadExecutionWidth,1,1)];
}

struct Stage {
    const void *plan;
    uint32_t kind, param, src, dst;
};

struct Prefill {
    uint32_t first, end, q, k, v, heads, groups;
    float scale;
};

struct GateUp {
    void *pipeline;
    size_t first, scratch;
};

struct P512SwiGlu {
    size_t first;
    bool forwardDown;
};

struct Joined {
    size_t first, second, third, scratch;
};

static void encodeGateUp(id<MTLComputeCommandEncoder> enc, const GateUp &plan, const Stage *s,
                         const Slots &slots, id<MTLBuffer> joined) {
    const auto *gate = static_cast<const ResidualPlan *>(s[0].plan);
    const uint32_t width = gate->width;
    auto pipeline = (__bridge id<MTLComputePipelineState>)plan.pipeline;
    encodeProjection(enc, gate, slots[s[0].src], nil, joined, 1, nil, 2*width);
    // The product slot can reuse the projection input; fence its last read first.
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bindPipeline(enc, pipeline);
    [enc setBuffer:joined offset:0 atIndex:0];
    [enc setBuffer:slots[s[3].dst] offset:0 atIndex:1];
    [enc setBytes:&width length:sizeof(width) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(width,1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
}

static unsigned encodeStrictSwiGlu(id<MTLComputeCommandEncoder> enc, const StrictSwiGlu &p,
                                   const Stage *s, const Slots &slots, const Stage *down = nullptr) {
    constexpr size_t elements = 512*8960, outputBytes = elements*sizeof(float), weightBytes = 1536*8960*sizeof(uint16_t);
    const auto *gate = static_cast<const ResidualPlan *>(s[0].plan);
    const auto *up = static_cast<const ResidualPlan *>(s[2].plan);
    for (const auto *plan : {gate, up}) {
        if (!plan->expansion || plan->mlpP512 || plan->groups != 1536 || plan->width != 8960 ||
            plan->weightOffset > plan->weights.length || weightBytes > plan->weights.length-plan->weightOffset) return 0;
    }
    auto x = slots[s[0].src], out = slots[s[3].dst];
    if (x.length < 512*1536*sizeof(float) || out.length < outputBytes || out == gate->weights || out == up->weights) return 0;
    auto dst = out;
    const ResidualPlan *forward = nullptr;
    if (out == x) {
        const auto *downPlan = down ? static_cast<const ResidualPlan *>(down->plan) : nullptr;
        id<MTLBuffer> downOut = down ? slots[down->dst] : nil;
        if (downOut == x || downOut.length < 512*1536*sizeof(float)) downPlan = nullptr;
        // The selected slot must survive until down finishes reading it, including down's writes.
        for (auto candidate : {slots[s[1].dst], slots[s[2].dst]}) {
            if (candidate == x || candidate == gate->weights || candidate == up->weights || candidate.length < outputBytes) continue;
            if (dst == out) dst = candidate;
            if (!downPlan) break;
            if (candidate != downOut && candidate != downPlan->weights) {
                dst = candidate;
                forward = downPlan;
                break;
            }
        }
        if (dst == x) return 0;
    }
    bindPipeline(enc, p.product);
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:gate->weights offset:gate->weightOffset atIndex:1];
    [enc setBuffer:up->weights offset:up->weightOffset atIndex:2];
    [enc setBuffer:dst offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(8960/32,512/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if (dst != out) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (forward) {
            encodeProjection(enc, forward, dst, nil, slots[down->dst], 512);
            return 5;
        }
        bindPipeline(enc, p.copy);
        [enc setBuffer:dst offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(elements,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    return 4;
}

constexpr size_t fp16x2Planes = 2*512*8960*sizeof(uint16_t), fp16x2Bad = fp16x2Planes+2*512*sizeof(int32_t);

// The default path of these plans runs expansion, whose code the fallback kernels repeat.
static bool fp16x2Weights(const ResidualPlan *plan, unsigned inputs, unsigned width) {
    return plan->expansion && !plan->mlpP512 && !plan->bf16Wanted && plan->groups == inputs && plan->width == width &&
        plan->weightOffset <= plan->weights.length && size_t(inputs)*width*sizeof(uint16_t) <= plan->weights.length-plan->weightOffset;
}

static bool encodeFp16x2Split(id<MTLComputeCommandEncoder> enc, const Fp16x2 &p, Workspace &ws, id<MTLBuffer> x,
                              unsigned rows, unsigned k) {
    if (!ws.halves || x.length < size_t(rows)*k*sizeof(float)) return false;
    const uint32_t dims[] = {k, rows};
    bindPipeline(enc, p.split);
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:ws.halves offset:0 atIndex:1];
    [enc setBuffer:ws.halves offset:fp16x2Planes atIndex:2];
    [enc setBytes:dims length:sizeof(dims) atIndex:3];
    [enc setBuffer:ws.halves offset:fp16x2Bad atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return true;
}

// Gate, SiLU, up and their product at 32 or 512 rows. The fallback reads x while the products write,
// so an output in x's slot is written to gate's or up's slot first and copied, as strict_swiglu does.
static bool encodeFp16x2SwiGlu(id<MTLComputeCommandEncoder> enc, const Fp16x2 &p, const StrictSwiGlu &strict, Workspace &ws,
                               const Stage *s, const Slots &slots, unsigned rows) {
    const auto *gate = static_cast<const ResidualPlan *>(s[0].plan);
    const auto *up = static_cast<const ResidualPlan *>(s[2].plan);
    const size_t bytes = size_t(rows)*8960*sizeof(float);
    auto x = slots[s[0].src], out = slots[s[3].dst], dst = out;
    if (out == x)
        for (auto candidate : {slots[s[1].dst], slots[s[2].dst]})
            if (dst == out && candidate != x && candidate != gate->weights && candidate != up->weights &&
                candidate.length >= bytes) dst = candidate;
    if (!fp16x2Weights(gate, 1536, 8960) || !fp16x2Weights(up, 1536, 8960) || dst == x || out.length < bytes ||
        out == gate->weights || out == up->weights ||
        !encodeFp16x2Split(enc, p, ws, x, rows, 1536)) return false;
    const unsigned dims[] = {rows, 1536, 8960, 0};
    bindPipeline(enc, p.swiglu);
    [enc setBuffer:ws.halves offset:0 atIndex:0];
    [enc setBuffer:ws.halves offset:fp16x2Planes atIndex:1];
    [enc setBuffer:gate->weights offset:gate->weightOffset atIndex:2];
    [enc setBuffer:up->weights offset:up->weightOffset atIndex:3];
    [enc setBuffer:dst offset:0 atIndex:4];
    [enc setBytes:dims length:sizeof(dims) atIndex:5];
    [enc setBuffer:ws.halves offset:fp16x2Bad atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(8960/32,rows/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    bindPipeline(enc, p.swigluDefault);
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:ws.halves offset:fp16x2Bad atIndex:1];
    [enc setBuffer:fp16x2Fallbacks offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(8960/32,rows/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if (dst != out) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        bindPipeline(enc, strict.copy);
        [enc setBuffer:dst offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(rows*8960,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    return true;
}

static bool encodeFp16x2Down(id<MTLComputeCommandEncoder> enc, const Fp16x2 &p, Workspace &ws, const ResidualPlan *plan,
                             id<MTLBuffer> x, id<MTLBuffer> out, unsigned rows) {
    if (!fp16x2Weights(plan, 8960, 1536) || out == x || out.length < size_t(rows)*1536*sizeof(float) ||
        !encodeFp16x2Split(enc, p, ws, x, rows, 8960)) return false;
    const unsigned dims[] = {rows, 8960, 1536, 0};
    bindPipeline(enc, p.project);
    [enc setBuffer:ws.halves offset:0 atIndex:0];
    [enc setBuffer:ws.halves offset:fp16x2Planes atIndex:1];
    [enc setBuffer:plan->weights offset:plan->weightOffset atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    [enc setBuffer:ws.halves offset:fp16x2Bad atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1536/32,rows/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    bindPipeline(enc, p.projectDefault);
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:ws.halves offset:fp16x2Bad atIndex:1];
    [enc setBuffer:fp16x2Fallbacks offset:0 atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1536/32,rows/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    return true;
}

static bool fp16x2Requested() {
    return std::getenv("TENSIL_M5_PREFILL_GEMM") && !prefillGemmInvalid() && tensil_metal_m5_max();
}

// True when TENSIL_M5_PREFILL_GEMM=fp16x2 is requested on an M5 Max but its pipelines did not build, failed their
// exactness check, or this build's SDK cannot build them.
extern "C" bool tensil_metal_fp16x2_failed() {
    return fp16x2Requested() && !fp16x2();
}

// True when the fp16x2 kernels of this shape would take the projection, before asking whether their pipelines,
// or the expansion pipeline its default path needs, built.
extern "C" bool tensil_metal_fp16x2_site(const ResidualPlan *plan, unsigned inputs, unsigned width) {
    return plan->fp16x2Site && !plan->mlpP512 && !plan->bf16Wanted && plan->groups == inputs && plan->width == width &&
        plan->weightOffset <= plan->weights.length && size_t(inputs)*width*sizeof(uint16_t) <= plan->weights.length-plan->weightOffset;
}

extern "C" bool tensil_metal_fp16x2_weights(const ResidualPlan *plan, unsigned inputs, unsigned width) {
    return fp16x2Weights(plan, inputs, width);
}

// Bytes of the planes, or 0 when fp16x2 is not requested here; a plan counts them against its scratch limit.
extern "C" size_t tensil_metal_fp16x2_bytes() {
    return fp16x2Requested() ? fp16x2Bad+512*sizeof(uint32_t) : 0;
}

// The planes for a workspace that may run a plan with an fp16x2 site, made before its first run: a
// down projection, or with strict a matched gate and up.
extern "C" void tensil_metal_reserve_fp16x2(Workspace *ws, const Stage *stages, size_t len, const P512SwiGlu *swiglu,
                                           size_t swigluLen, bool strict) {
    @autoreleasepool {
        if (ws->halves || !fp16x2()) return;
        auto weights = [&](size_t i, unsigned k, unsigned n) {
            return stages[i].kind == 1 && fp16x2Weights(static_cast<const ResidualPlan *>(stages[i].plan), k, n);
        };
        bool site = false;
        for (size_t i = 0; i < len; ++i) site |= weights(i, 8960, 1536);
        for (size_t j = 0; j < swigluLen; ++j)
            site |= strict && weights(swiglu[j].first, 1536, 8960) && weights(swiglu[j].first+2, 1536, 8960);
        if (!site) return;
        ws->halves = [ws->queue.device newBufferWithLength:tensil_metal_fp16x2_bytes()
                                                   options:MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeTracked];
        if (ws->halves) count(0);
    }
}

static bool encodeP512SwiGlu(id<MTLComputeCommandEncoder> enc, const Workspace &ws, const MlpPipelines *mlp,
                             const Stage *s, const Slots &slots) {
    const auto *gate = static_cast<const ResidualPlan *>(s[0].plan);
    const auto *up = static_cast<const ResidualPlan *>(s[2].plan);
    if (!mlp || !ws.limbs || !gate->expansion || !up->expansion) return false;
    auto g = slots[s[1].dst], u = slots[s[2].dst], out = slots[s[3].dst];
    auto x = slots[s[0].src];
    if (g == x || u == x || g == u) return false;
    if (mlp != stockMlp()) ++generatedLimbRuns;
    encodeMlpLimbs(enc, ws, *mlp, gate, x, g, false);
    encodeMlpLimbs(enc, ws, *mlp, up, x, u, true);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    bindPipeline(enc, mlp->point);
    [enc setBuffer:g offset:0 atIndex:0];
    [enc setBuffer:u offset:0 atIndex:1];
    [enc setBuffer:out offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(512*8960,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    return true;
}

#include "prefill.inc"
#include "bf16_attention.inc"

#ifdef TENSIL_METAL_TEST_HOOKS
static thread_local unsigned tagOrder;
extern "C" unsigned tensil_metal_test_tag_order() {
    return std::exchange(tagOrder, 0u);
}
#endif

struct VTagPipelines { id<MTLComputePipelineState> writer, attention; };

static VTagPipelines makeVTagPipelines(id<MTLDevice> device) {
    auto w = [device newLibraryWithSource:@R"msl(
#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;
kernel void post_vtags(device const float *src [[buffer(0)]], device float *dst [[buffer(1)]],
                       device const float *bias [[buffer(2)]], device uchar *tags [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    uint d=i%256, base=(i/256)*16*256+d;
    float b=bias[d];
    uchar last=0;
    for (uint j=0; j<16; ++j) {
        float value=src[base+j*256]+b;
        dst[base+j*256]=value;
        if (!isfinite(value)) last=uchar(j+1);
    }
    tags[i]=last;
}
)msl" options:rowMathOptions() error:nil];
    auto opt=[MTLCompileOptions new]; opt.mathMode=MTLMathModeSafe;
    opt.preprocessorMacros=prefillMacros(@{@"TENSIL_VTAGS":@1,@"TENSIL_SCAN_FOUR":@1});
    auto a=[device newLibraryWithSource:prefillSource options:opt error:nil];
    auto wf=[w newFunctionWithName:@"post_vtags"], af=[a newFunctionWithName:@"prefill8_vtags"];
    auto wp=makePipeline(device, wf, nil, false);
    auto ap=makePipeline(device, af, nil, false);
    if (wp.threadExecutionWidth!=32 || wp.maxTotalThreadsPerThreadgroup<256 || ap.threadExecutionWidth!=32 ||
        ap.maxTotalThreadsPerThreadgroup<128 || ap.staticThreadgroupMemoryLength+16384>device.maxThreadgroupMemoryLength) return {};
    count(1); count(1);
    return {wp, ap};
}

// The V-tag buffer, and the stock pair unless the plan brings its generated pair. False only when the buffer
// for a generated pair could not be allocated; without the stock pair, stock plans run untagged.
extern "C" bool tensil_metal_reserve_vtags(Workspace *ws, bool generated) {
    @autoreleasepool {
        if (!tensil_metal_m5_max()) return true;
        if (!generated && !ws->tagWriter) {
            static const auto p = makeVTagPipelines(sharedDevice());
            if (!p.writer) return true;
            ws->tagWriter = p.writer; ws->tagAttention = p.attention;
        }
        if (!ws->vTags) {
            ws->vTags = [ws->queue.device newBufferWithLength:8192 options:MTLResourceStorageModePrivate];
            if (!ws->vTags) return !generated;
            count(0);
        }
        return true;
    }
}

#ifdef TENSIL_METAL_TEST_HOOKS
static thread_local void *failedCommand;
extern "C" void tensil_metal_test_fail_command(void *command) { failedCommand = command; }
#endif

extern "C" size_t tensil_metal_finish_rows(void **commands, const uint64_t *origins, size_t count) {
    @autoreleasepool {
        for (size_t i = 0; i < count; ++i) {
            id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)commands[i];
            if (cb.status == MTLCommandBufferStatusNotEnqueued) [cb commit];
        }
        [(__bridge id<MTLCommandBuffer>)commands[count-1] waitUntilCompleted];
        size_t first = count;
        for (size_t i = 0; i < count; ++i) {
            id<MTLCommandBuffer> cb = (__bridge_transfer id<MTLCommandBuffer>)commands[i];
            if (cb.status < MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
            bool failed = cb.status != MTLCommandBufferStatusCompleted;
#ifdef TENSIL_METAL_TEST_HOOKS
            if (commands[i] == failedCommand) {
                failedCommand = nullptr;
                failed = true;
            }
#endif
            if (failed && first == count) {
                first = i;
                NSLog(@"Metal submission %llu failed: %@", origins[i], cb.error);
            }
        }
        return first;
    }
}

// TENSIL_METAL_BARRIERS=tracked orders dispatches in a concurrent encoder: a barrier precedes a
// dispatch only when it reads a buffer written, or writes a buffer used, since the last barrier, and
// stages without declared buffers are fenced on both sides. Unset or serial keeps a serial encoder
// with a barrier between stages.
enum class Barriers { Serial, Tracked, Invalid };

static Barriers barrierMode() {
    static const Barriers mode = [] {
        const char *env = std::getenv("TENSIL_METAL_BARRIERS");
        if (!env || !strcmp(env,"serial")) return Barriers::Serial;
        if (!strcmp(env,"tracked")) return Barriers::Tracked;
        NSLog(@"invalid TENSIL_METAL_BARRIERS=%s: expected serial or tracked", env);
        return Barriers::Invalid;
    }();
    return mode;
}

struct Hazards {
    // Fixed capacity so a run allocates nothing; a full set forces a barrier, which is always safe.
    static constexpr size_t capacity = 64;
    struct Set {
        void *items[capacity];
        size_t size = 0;
        bool has(void *b) const { return std::find(items, items+size, b) != items+size; }
        void add(void *b) { if (!has(b)) items[size++] = b; }
    };
    id<MTLComputeCommandEncoder> enc;
    bool tracked;
    Set reads{}, writes{};
    bool all = false, declared = false;

    void barrier() {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        reads.size = writes.size = 0; all = false;
    }
    void use(std::initializer_list<id<MTLBuffer>> r, std::initializer_list<id<MTLBuffer>> w) {
        if (!tracked) return;
        bool conflict = all || reads.size+r.size() > capacity || writes.size+w.size() > capacity;
        for (auto b : r) conflict |= writes.has((__bridge void *)b);
        for (auto b : w) conflict |= writes.has((__bridge void *)b) || reads.has((__bridge void *)b);
        if (conflict) barrier();
        for (auto b : r) reads.add((__bridge void *)b);
        for (auto b : w) writes.add((__bridge void *)b);
        declared = true;
    }
    void opaque() {
        if (tracked && (all || writes.size || reads.size)) barrier();
        declared = false;
    }
    void after(bool more) {
        if (!tracked) { if (more) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; return; }
        if (!declared) all = true;
        declared = false;
    }
};

extern "C" bool tensil_metal_run_stages(void *workspace, const Stage *stages, size_t len,
                                       void *const *outputs, size_t outputsLen, void *const *scratch, const RunSize *sizes,
                                       void *const *args, size_t argsLen, void *const *constants, size_t constantsLen,
                                       void *indexError, const Prefill *prefill, size_t prefillLen,
                                       void *prefillPipeline, const void *vTags, void *decodeAttention, void *flashF32, void *attnF32, void *postQkv, uint32_t postQkvP512Lanes,
                                       void *rmsGain, const GateUp *gateUp, const Joined *joined, size_t joinedLen,
                                       const size_t *residual, size_t residualLen,
                                       const size_t *bf16Out, size_t bf16OutLen, const size_t *bf16In, size_t bf16InLen,
                                       const P512SwiGlu *p512SwiGlu, size_t p512SwiGluLen, const StrictSwiGlu *strict, const MlpPipelines *limbs,
                                       bool fp16x2Plan, const void *fp16x2Generated, const Bf16Stages *bf16, void **submitted,
                                       bool idle) {
    @autoreleasepool {
        auto &ws = *static_cast<Workspace *>(workspace);
        const Fp16x2 *f16 = fp16x2Generated ? static_cast<const Fp16x2 *>(fp16x2Generated) : fp16x2();
        const Slots slots{args, constants, outputs, scratch, argsLen, constantsLen, outputsLen};
#ifdef TENSIL_METAL_TEST_HOOKS
        matmulCount = viewCount = 0;
        embeddingCount = 0;
        pointCount = scanCount = 0;
        downDispatches = generatedDownDispatches = 0;
        convCount = concatCount = 0;
#endif
        // Values in bf16Out are stored as BF16 at 32 rows or more, where their readers in
        // bf16In all run BF16 GEMMs; neither side may fall back to an FP32 kernel. A value's rows
        // are its attention's queries, its gate projection's rows, or its RMSNorm's rows.
        auto narrow = [&](size_t v) {
            if (!std::binary_search(bf16Out, bf16Out+bf16OutLen, v)) return false;
            uint32_t rows = v ? sizes[v-1].rows : 0;
            for (size_t k=0; k<prefillLen; ++k)
                if (prefill[k].end == v) rows = sizes[prefill[k].first+2].shape[0];
            if (gateUp && v == gateUp->first+3) rows = sizes[gateUp->first].rows;
            return rows >= 32;
        };
        auto wide = [&](size_t i) { return sizes[i].rows >= 32 && std::binary_search(bf16In, bf16In+bf16InLen, i); };
        // A run that may reach a fallback below is not batched.
        const bool mayFail = [&] {
            for (size_t j=0; j<bf16OutLen; ++j) if (bf16Out[j] < len && narrow(bf16Out[j])) return true;
            for (size_t j=0; j<bf16InLen; ++j) if (bf16In[j] < len && wide(bf16In[j])) return true;
            return false;
        }();
        const bool batch = submitted && oneCommandBuffer() && !mayFail;
        if (!batch) flushOpen(ws);
        id<MTLCommandBuffer> cb = batch && ws.open && ws.open.status == MTLCommandBufferStatusNotEnqueued ? ws.open : nil;
        if (!cb) {
            cb = [ws.queue commandBuffer];
            if (!cb) return false;
            count(2);
        }
        if (barrierMode() == Barriers::Invalid || decodeGemv() == DecodeGemv::Invalid || splitInvalid() || fuseResidualInvalid() ||
            oneCommandBufferInvalid() || fuseQkvInvalid() || m2MlpDownInvalid() || m2PrefillInvalid() || m1PrefillInvalid() || prefill8Invalid() || prefillAttnInvalid() || qkv32Cols() == ~0u || tileBands() == ~0u || postQkvInvalid() ||
            prefillGemmInvalid() || prefill32OnlyInvalid()) return false;
        for (size_t i=0; i<len; ++i) {
            if (stages[i].kind == 3 && static_cast<const ScanPlan *>(stages[i].plan)->invalid) return false;
            if (stages[i].kind == 8 && sizes[i].rows && (sizes[i].rows > slots[stages[i].src].length/sizeof(float) ||
                size_t(sizes[i].width)+sizes[i].rows > slots[stages[i].dst].length/sizeof(float))) return false;
        }
        const bool tracked = barrierMode() == Barriers::Tracked;
        auto enc = tracked ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
        if (!enc) return false;
        count(3);
        Hazards h{enc, tracked};
        const bool only32 = !bf16 && tensil_metal_prefill_32_only();
        auto gemmRows = [=](unsigned n) { return only32 ? n == 32 : n >= 32; };
        size_t nextPrefill = 0, nextSwiGlu = 0, nextJoined = 0, nextResidual = 0;
        auto fallback = [&](size_t i) {
            NSLog(@"BF16 scratch stage %zu could not run its BF16 kernel", i);
            [enc endEncoding];
            return false; // The command buffer has not been committed.
        };
        bool joinedRan = false;
        size_t taggedSite = len;
        // The plan's generated V-tag pair, @[post_vtags, @[prefill8_vtags]], or else the workspace's stock pair.
        NSArray *generatedTags = (__bridge NSArray *)vTags;
        id<MTLComputePipelineState> tagWriter = generatedTags ? generatedTags[0] : ws.tagWriter;
        NSArray<id<MTLComputePipelineState>> *generatedTagAttention = generatedTags ? generatedTags[1] : nil;
        id<MTLComputePipelineState> tagAttention = generatedTags ? generatedTagAttention[0] : ws.tagAttention;
        // Stages i to end that post_qkv runs as one kernel: bias, then RoPE and the K/V append.
        struct PostQkv { id<MTLBuffer> src, dst, b, rot; uint32_t shape[2], width, n; size_t end; bool rotate, append; };
        auto postQkvAt = [&](size_t i, PostQkv &q) {
            if (!(postQkv && i < len && stages[i].kind==2 && stages[i].param &&
                ((stages[i].param & 4) ? sizes[i].rows==1 : (bf16 || sizes[i].rows==32 || sizes[i].rows==512 || (sizes[i].rows==1 && (tensil_metal_m5_max() || (tensil_metal_capability() && tensil_metal_post_qkv_prefill())))))))
                return false;
            const auto &bias=static_cast<const PointPlan *>(stages[i].plan)->spec;
            const auto skip=stages[i].param & 3, width=sizes[i].width, n=sizes[i].rows;
            const bool rotate=skip!=1, append=skip!=2;
            const auto end=i+skip;
            auto src=slots[stages[i].src], dst=slots[stages[end].dst], b=slots[bias.b];
            auto rot=rotate ? slots[stages[i+1].src] : src;
            q = {src, dst, b, rot, {rotate ? width : 0u, append ? sizes[end].width : 0u}, width, n, end, rotate, append};
            bool matches=(width==256 || (rotate && width==1536)) && dst!=src && dst!=b && dst!=rot &&
                (!append || sizes[end].rows==n*width) && uint64_t(q.shape[1])+n*width<=dst.length/4;
            if (matches && rotate) {
                const auto &m=sizes[i+1], &v=sizes[i+2];
                uint32_t dims[]={n,width/128,64,2,1}, left[]={256,0,4,2,1}, right[]={width,128,1,64,1};
                uint32_t out[]={n,width/128,2,64,1}, strides[]={width,128,1,2,1};
                matches=m.rank==5 && !m.rhsOffset && m.width==2 && m.rows==n*width && v.rank==5 && !v.width && v.rows==m.rows &&
                    !memcmp(m.shape,dims,sizeof(dims)) && !memcmp(m.strides,left,sizeof(left)) &&
                    !memcmp(m.rhs_strides,right,sizeof(right)) && !memcmp(v.shape,out,sizeof(out)) && !memcmp(v.strides,strides,sizeof(strides));
            }
            return matches;
        };
        for (size_t i = 0; i < len; ++i) {
            PostQkv q;
            if (postQkvAt(i, q)) {
                const auto src=q.src, dst=q.dst, b=q.b, rot=q.rot;
                const auto end=q.end;
                const auto width=q.width, n=q.n;
                const bool rotate=q.rotate, append=q.append;
                const auto &shape=q.shape;
                auto pipeline=(__bridge id<MTLComputePipelineState>)postQkv;
                bool tagged = false;
                // attn_f32 reads untagged V, so with TENSIL_FP32_ATTN=simd the V-tag site stays untagged.
                if ((!attnF32 || only32) && ws.vTags && tagWriter && tagAttention && prefillPipeline && !rotate && append && n==512 && width==256 && !shape[1] && nextPrefill<prefillLen) {
                    const auto &p=prefill[nextPrefill];
                    tagged = p.first>end && p.heads==2 && p.groups==6 &&
                        sizes[p.first+2].shape[0]==512 && sizes[p.first+2].width==512 && slots[p.v]==dst;
                    for (size_t j=end+1; tagged && j<p.first; ++j) tagged = slots[stages[j].dst]!=dst;
                    if (tagged) {
                        pipeline=tagWriter; taggedSite=p.first; [enc setBuffer:ws.vTags offset:0 atIndex:5];
                        ++vTagRuns[0][generatedTags != nil];
                    }
                }
                if (!tagged) h.use({src, b, rot}, {dst});
                else h.opaque();
                bindPipeline(enc, pipeline); [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1]; [enc setBuffer:b offset:0 atIndex:2];
                if (!tagged) {
                    [enc setBuffer:rot offset:0 atIndex:3];
                    [enc setBytes:shape length:sizeof(shape) atIndex:4];
                }
                NSUInteger lanes = n == 512 && postQkvP512Lanes ? postQkvP512Lanes : pipeline.threadExecutionWidth;
                [enc dispatchThreads:MTLSizeMake(tagged ? 8192 : n*width/(rotate?2:1),1,1) threadsPerThreadgroup:MTLSizeMake(tagged ? 256 : lanes,1,1)];
#ifdef TENSIL_METAL_TEST_HOOKS
                if (tagged) tagOrder = tagOrder * 10 + 1;
#endif
                ++postQkvRuns;
                i=end;
                h.after(i != len-1);
                continue;
            }
            if (nextPrefill < prefillLen && i == prefill[nextPrefill].first) {
                const auto &p = prefill[nextPrefill++];
                const auto &mask = sizes[i+2];
                if (bf16 && mask.shape[0] >= 2) h.opaque();
                const bool out16 = narrow(p.end);
                if (bf16 && encodeBf16Attention(enc, *bf16, p, mask.shape[0], mask.width, slots, stages[p.end].dst, out16)) {
                    scratchWrites += out16;
                    i = p.end;
                    h.after(i != len-1);
                    continue;
                }
                if (out16) return fallback(i);
                const bool tagged = i == taggedSite;
                // One-row calls take this route under either precision, past 513 keys too when the
                // BF16-input schedule fused attention there.
                const auto split = mask.shape[0] == 1 && !tagged ? decodeSplit(ws, p, mask.width) : SplitShape{};
                if (split.splits) {
                    h.use({slots[p.q], slots[p.k], slots[p.v]}, {slots[stages[p.end].dst], ws.split});
                    if (encodeDecodeSplit(enc, split, p, slots, stages[p.end].dst, ws.split, ws.splitPipes)) {
                        i = p.end;
                        h.after(i != len-1);
                        continue;
                    }
                }
                if (mask.shape[0] == 1 && !tagged) h.use({slots[p.q], slots[p.k], slots[p.v]}, {slots[stages[p.end].dst]});
                else h.opaque();
                if (!bf16 && !tagged && (!only32 || mask.shape[0] == 32) && encodeAttnF32(enc, (__bridge id<MTLComputePipelineState>)attnF32, p, mask.shape[0], mask.width, slots, stages[p.end].dst)) {
                    i = p.end;
                    h.after(i != len-1);
                    continue;
                }
                if (!bf16 && encodeFlashF32(enc, (__bridge id<MTLComputePipelineState>)flashF32, p, mask.shape[0], mask.width, slots, stages[p.end].dst)) {
                    i = p.end;
                    h.after(i != len-1);
                    continue;
                }
                // Under BF16 inputs the schedule admits more than 513 keys for flash_bf16;
                // shorter chunks past that, unless split above, run the unfused FP32 stages.
                id prefillObject = (__bridge id)prefillPipeline;
                NSArray *generated = tagged ? generatedTagAttention : [prefillObject isKindOfClass:NSArray.class] ? prefillObject : nil;
                const bool fused = !(bf16 && mask.width > 513) && encodePrefill(enc, tagged ? tagAttention : generated ? nil : prefillObject,
                                                 (__bridge id<MTLComputePipelineState>)decodeAttention, p,
                                                 mask.shape[0], mask.width, slots, stages[p.end].dst, tagged ? ws.vTags : nil, generated);
                if (fused) {
                    if (mask.shape[0] == 1 && !tagged) ++unsplitRuns;
                    if (tagged) ++vTagRuns[1][generatedTags != nil];
#ifdef TENSIL_METAL_TEST_HOOKS
                    if (tagged) tagOrder = tagOrder * 10 + 2;
#endif
                    i = p.end;
                    h.after(i != len-1);
                    continue;
                }
            }
            while (nextJoined < joinedLen && joined[nextJoined].third < i) ++nextJoined;
            if (nextJoined < joinedLen && stages[i].kind == 1 && gemmRows(sizes[i].rows)) {
                const auto &J = joined[nextJoined];
                const size_t at[] = {J.first, J.second, J.third};
                const auto n = sizes[i].rows;
                auto buffer = (__bridge id<MTLBuffer>)scratch[J.scratch];
                const ResidualPlan *p[3];
                for (unsigned k = 0; k < 3; ++k) p[k] = static_cast<const ResidualPlan *>(stages[at[k]].plan);
                if (i == J.first) {
                    // Q, K and V in any order, each followed by its post_qkv stages, so one RoPE GEMM writes all
                    // three results where post_qkv would and nothing between them runs. The tiles rotate their
                    // first two parts, so V, the one unrotated, goes last. Split tiles, at 32 rows, ran slower than
                    // the joined GEMM and post_qkv on the M5 Pro VM (job 25), so they keep those.
                    const Bf16Gemm *g = p[0]->bf16Gemm;
                    PostQkv post[3];
                    bool rope = g && g->rope[0] && !bf16 && !ws.vTags && !ropeQkvOff && !wide(i) && !splitBf16Gemm(*g, n, p[0]->groups);
                    // Each projection must be its bias add's only reader and not an output (bit 8), since
                    // the GEMM never writes it.
                    for (size_t k = 0, next = i; k < 3 && rope; ++k) {
                        rope = at[k] == next && stages[at[k]].kind == 1 && p[k]->bf16Gemm == g && p[k]->groups == p[0]->groups &&
                            stages[at[k]].src == stages[i].src && sizes[at[k]].rows == n && postQkvAt(at[k]+1, post[k]) &&
                            (stages[at[k]+1].param & 8) && post[k].src == slots[stages[at[k]].dst] && post[k].width == p[k]->width &&
                            post[k].width % 128 == 0 && post[k].dst != slots[stages[i].src];
                        if (rope) next = post[k].end + 1;
                    }
                    // The GEMM reads every bias and rotation before it writes any result, so none may be made
                    // or overwritten by a stage it replaces, and no result may land on another's buffer.
                    for (size_t j = i; rope && j <= post[2].end; ++j)
                        for (unsigned k = 0; k < 3 && rope; ++k)
                            rope = slots[stages[j].dst] != post[k].b && (!post[k].rotate || slots[stages[j].dst] != post[k].rot);
                    for (unsigned k = 0; k < 3 && rope; ++k)
                        for (unsigned l = 0; l < 3 && rope; ++l)
                            rope = post[k].dst != post[l].b && (!post[l].rotate || post[k].dst != post[l].rot) && (k == l || post[k].dst != post[l].dst);
                    unsigned order[3], rotated = 0;
                    for (unsigned k = 0; k < 3 && rope; ++k) {
                        if (!post[k].rotate) order[2] = k;
                        else if (rotated++ < 2) order[rotated-1] = k;
                    }
                    if (rope && rotated == 2 && post[order[0]].rot == post[order[1]].rot) {
                        h.opaque();
                        Bf16Part parts[3];
                        id<MTLBuffer> bias[3];
                        for (unsigned j = 0; j < 3; ++j) {
                            const unsigned k = order[j];
                            parts[j] = {p[k]->weights, p[k]->weightOffset, post[k].dst, size_t(post[k].shape[1])*sizeof(float), p[k]->width};
                            bias[j] = post[k].b;
                            noteGemm(*g, false, n, p[0]->groups, p[k]->width);
                        }
                        encodeBf16Rope(enc, *g, slots[stages[i].src], parts, bias, post[order[0]].rot, n, p[0]->groups);
                        ++ropeQkvRuns;
                        i = post[2].end;
                        h.after(i != len-1);
                        continue;
                    }
                    joinedRan = p[0]->bf16Gemm && p[0]->bf16Gemm->multi &&
                        size_t(n)*(p[1]->width + p[2]->width)*sizeof(float) <= buffer.length;
                    for (unsigned k = 0; k < 3 && joinedRan; ++k)
                        joinedRan = stages[at[k]].kind == 1 && p[k]->bf16Gemm == p[0]->bf16Gemm && p[k]->groups == p[0]->groups &&
                            stages[at[k]].src == stages[i].src && sizes[at[k]].rows == n;
                    if (joinedRan) {
                        h.opaque();
                        const Bf16Part parts[3] = {
                            {p[0]->weights, p[0]->weightOffset, slots[stages[i].dst], 0, p[0]->width},
                            {p[1]->weights, p[1]->weightOffset, buffer, 0, p[1]->width},
                            {p[2]->weights, p[2]->weightOffset, buffer, size_t(n)*p[1]->width*sizeof(float), p[2]->width}};
                        for (unsigned k = 0; k < 3; ++k) noteGemm(*p[0]->bf16Gemm, false, n, p[0]->groups, p[k]->width);
                        ++joinedRuns;
                        scratchReads += wide(i);
                        encodeBf16Multi(enc, *p[0]->bf16Gemm, slots[stages[i].src], parts, n, p[0]->groups, wide(i));
                        h.after(i != len-1);
                        continue;
                    }
                    if (wide(i)) return fallback(i);
                } else if (joinedRan && (i == J.second || i == J.third)) {
                    const bool second = i == J.second;
                    h.opaque();
                    bindPipeline(enc, p[0]->bf16Gemm->copy);
                    [enc setBuffer:buffer offset:second ? 0 : size_t(n)*p[1]->width*sizeof(float) atIndex:0];
                    [enc setBuffer:slots[stages[i].dst] offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(size_t(n)*p[second ? 1 : 2]->width/4,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    h.after(i != len-1);
                    continue;
                }
            }
            while (nextResidual < residualLen && residual[nextResidual] < i) ++nextResidual;
            if (nextResidual < residualLen && residual[nextResidual] == i && gemmRows(sizes[i].rows)) {
                const auto *plan = static_cast<const ResidualPlan *>(stages[i].plan);
                const auto &add = stages[i+1];
                const auto &spec = static_cast<const PointPlan *>(add.plan)->spec;
                const auto n = sizes[i].rows;
                auto x = slots[stages[i].src], out = slots[add.dst];
                auto other = add.src == stages[i].dst ? slots[spec.b] : slots[add.src];
                const size_t bytes = size_t(n)*plan->width*sizeof(float);
                if (stages[i].kind == 1 && add.kind == 2 && plan->bf16Gemm && out != x && out.length >= bytes && other.length >= bytes) {
                    if (n >= 32 && plan->groups == 8960 && plan->width == 1536) ++mlpKernelRuns[MlpBf16Gemm];
                    noteGemm(*plan->bf16Gemm, false, n, plan->groups, plan->width);
                    h.opaque();
                    ++residualRuns;
                    scratchReads += wide(i);
                    if (wide(i) || !encodeBf16SplitK(enc, *plan, x, out, other, ws.splitk, n))
                        encodeBf16Gemm(enc, *plan->bf16Gemm, false, x, plan->weights, plan->weightOffset, 0, out, n, plan->groups,
                                       plan->width, other, wide(i));
                    ++i;
                    h.after(i != len-1);
                    continue;
                }
            }
            if (wide(i) && stages[i].kind == 1 && !(gateUp && i == gateUp->first)) return fallback(i);
            if (gateUp && i == gateUp->first && gemmRows(sizes[i].rows)) {
                const Stage *s = stages+i;
                auto gate = static_cast<const ResidualPlan *>(s[0].plan);
                auto up = static_cast<const ResidualPlan *>(s[2].plan);
                const bool xb = wide(i);
                if (xb != narrow(i+3)) return fallback(i);
                if (gate->bf16Gemm && up->bf16Gemm && gate->weights == up->weights) h.opaque();
                if (gate->bf16Gemm && up->bf16Gemm && gate->weights == up->weights &&
                    encodeBf16SwiGlu(enc, *gate->bf16Gemm, slots[s[0].src], gate->weights, gate->weightOffset, up->weightOffset,
                                     slots[s[3].dst], slots[s[0].dst], sizes[i].rows, gate->groups, gate->width, xb)) {
                    if (gate->groups == 1536 && gate->width == 8960) ++mlpKernelRuns[MlpBf16SwiGlu];
                    scratchReads += xb;
                    scratchWrites += xb;
                    i += 3;
                    h.after(i != len-1);
                    continue;
                }
                if (xb) return fallback(i);
            }
            while (nextSwiGlu < p512SwiGluLen && p512SwiGlu[nextSwiGlu].first < i) ++nextSwiGlu;
            if (nextSwiGlu < p512SwiGluLen && i == p512SwiGlu[nextSwiGlu].first) {
                const auto &match = p512SwiGlu[nextSwiGlu++];
                const unsigned rows = sizes[i].rows;
                if (fp16x2Plan && strict && (rows == 32 || rows == 512) && sizes[i+2].rows == rows &&
                    fp16x2Weights(static_cast<const ResidualPlan *>(stages[i].plan), 1536, 8960) &&
                    fp16x2Weights(static_cast<const ResidualPlan *>(stages[i+2].plan), 1536, 8960) && f16) {
                    h.opaque();
                    if (encodeFp16x2SwiGlu(enc,*f16,*strict,ws,stages+i,slots,rows)) {
                        ++mlpKernelRuns[MlpFp16x2SwiGlu];
                        i += 3;
                        h.after(i != len-1);
                        continue;
                    }
                }
                if (sizes[i].rows == 512 && sizes[i+2].rows == 512) {
                    h.opaque();
                    const Stage *down = match.forwardDown && sizes[i+4].rows == 512 && (stages[i+4].kind == 1 || stages[i+4].param == 0)
                        ? stages+i+4 : nullptr;
                    unsigned consumed = strict ? encodeStrictSwiGlu(enc,*strict,stages+i,slots,down)
                                               : encodeP512SwiGlu(enc,ws,limbs,stages+i,slots) ? 4 : 0;
                    if (consumed) {
                        ++mlpKernelRuns[strict ? MlpStrictSwiGlu : MlpP512Limbs];
                        for (unsigned j : {0u, 2u})
                            if (static_cast<const ResidualPlan *>(stages[i+j].plan)->bf16Wanted) ++fp32Projections;
                        i += consumed-1;
                        h.after(i != len-1);
                        continue;
                    }
                }
            }
            if (fp16x2Plan && stages[i].kind == 1 && (sizes[i].rows == 32 || sizes[i].rows == 512) &&
                fp16x2Weights(static_cast<const ResidualPlan *>(stages[i].plan), 8960, 1536) && f16) {
                h.opaque();
                if (encodeFp16x2Down(enc,*f16,ws,static_cast<const ResidualPlan *>(stages[i].plan),slots[stages[i].src],
                                     slots[stages[i].dst],sizes[i].rows)) {
                    ++mlpKernelRuns[MlpFp16x2Down];
                    h.after(i != len-1);
                    continue;
                }
            }
            if (gateUp && i == gateUp->first && sizes[i].rows == 512) {
                const Stage *s = stages+i;
                auto gate = static_cast<const ResidualPlan *>(s[0].plan);
                auto up = static_cast<const ResidualPlan *>(s[2].plan);
                auto x = slots[s[0].src], g = slots[s[1].dst], u = slots[s[2].dst];
                if (gate->gateUpPrefill && up->gateUpPrefill && g != x && g != u && u != x) {
                    h.opaque();
                    encodeProjection(enc, gate, x, nil, g, 512);
                    encodeProjection(enc, up, x, nil, u, 512);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    bindPipeline(enc, gate->gateUpPrefill);
                    [enc setBuffer:g offset:0 atIndex:0]; [enc setBuffer:u offset:0 atIndex:1];
                    [enc setBuffer:slots[s[3].dst] offset:0 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(512*gate->width,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    ++mlpKernelRuns[MlpGateUpPrefill];
                    i += 3;
                    h.after(i != len-1);
                    continue;
                }
            }
            // Only K and V, which append to their caches: Q's rotation may be written over the input it reads.
            if (fuseQkv() && stages[i].kind == 1 && sizes[i].rows == 1 && postQkvAt(i+1, q) && (stages[i+1].param & 8) &&
                q.n == 1 && q.src == slots[stages[i].dst] && q.dst != slots[stages[i].src] && q.append) {
                const auto *plan = static_cast<const ResidualPlan *>(stages[i].plan);
                auto x = slots[stages[i].src];
                auto pipeline = plan->gemvQkv;
                if (pipeline && plan->width == q.width) {
                    h.use({x, q.b, q.rot}, {q.dst});
                    bindPipeline(enc, pipeline);
                    [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:q.b offset:0 atIndex:1];
                    [enc setBuffer:plan->weights offset:plan->weightOffset atIndex:2]; [enc setBuffer:q.dst offset:0 atIndex:3];
                    unsigned dims[] = {1, plan->groups, plan->width, 0};
                    [enc setBytes:dims length:sizeof(dims) atIndex:4];
                    [enc setBuffer:q.rot offset:0 atIndex:5]; [enc setBytes:q.shape length:sizeof(q.shape) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(plan->width/16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    ++fusedQkvRuns;
                    if ((__bridge void *)pipeline == quartetQkvPipeline.load())
                        ++(q.rotate ? quartetKeyRuns : quartetValueRuns);
                    else ++(q.rotate ? fusedKeyRuns : fusedValueRuns);
                    i = q.end;
                    h.after(i != len-1);
                    continue;
                }
            }
            if (stages[i].kind == 1 && stages[i].param && sizes[i].rows == 1 &&
                tensil_metal_fuse_residual() && (static_cast<const ResidualPlan *>(stages[i].plan)->gemvResidual ||
                                                static_cast<const ResidualPlan *>(stages[i].plan)->gemvWide)) {
                const auto &add = stages[i+1];
                auto x = slots[stages[i].src], out = slots[add.dst];
                auto residual = stages[i].param == 1 ? slots[add.src] : slots[static_cast<const PointPlan *>(add.plan)->spec.b];
                if (out != x) {
                    h.use({x, residual}, {out});
                    encodeProjection(enc, static_cast<const ResidualPlan *>(stages[i].plan), x, residual, out, 1, nil, 0, true);
                    ++residualGemvRuns;
                    ++i;
                    h.after(i != len-1);
                    continue;
                }
            }
            if (gateUp && i == gateUp->first && sizes[i].rows == 1) {
                h.use({slots[stages[i].src]}, {(__bridge id<MTLBuffer>)scratch[gateUp->scratch], slots[stages[i+3].dst]});
                encodeGateUp(enc, *gateUp, stages+i, slots,
                             (__bridge id<MTLBuffer>)scratch[gateUp->scratch]);
                i += 3;
                h.after(i != len-1);
                continue;
            }
            // TENSIL_P32_SPLITK, only where the stock route would run project_tile at 32 rows. A following add of
            // this projection and a row or bias of its width runs in the reduce, which still writes the projection.
            if (stages[i].kind == 1 && sizes[i].rows == 32) {
                const auto *plan = static_cast<const ResidualPlan *>(stages[i].plan);
                const unsigned n = 32, width = plan->width, parts = plan->p32Parts;
                if (plan->p32Split && !plan->bf16Gemm && !plan->expansion && !plan->mlpP512 && !plan->gate32 &&
                    ws.splitk.length >= size_t(parts)*n*width*sizeof(float)) {
                    auto x = slots[stages[i].src], y = slots[stages[i].dst];
                    id<MTLBuffer> other = nil, out = nil;
                    unsigned stride = 0;
                    PostQkv post;
                    if (i+1 < len && stages[i+1].kind == 2 && !postQkvAt(i+1, post)) {
                        const auto &add = stages[i+1];
                        const auto &s = static_cast<const PointPlan *>(add.plan)->spec;
                        const unsigned w = sizes[i+1].width ? sizes[i+1].width : s.width;
                        const uint32_t self = stages[i].dst;
                        // Rows of the projection's width, or the same-shape add flattened to one column.
                        const bool rows = sizes[i+1].rows == n && w == width && s.bc == 1;
                        const bool flat = sizes[i+1].rows == n*width && w == 1 && s.br == 1 && s.bc == 0;
                        if (s.op == 64 && s.b != UINT32_MAX && (rows || flat)) {
                            if (add.src == self && s.b != self && (flat || s.br == width || s.br == 0)) {
                                other = slots[s.b];
                                stride = flat ? width : s.br;
                            } else if (s.b == self && add.src != self && (flat || s.br == width)) {
                                other = slots[add.src];
                                stride = width;
                            }
                            if (other) out = slots[add.dst];
                        }
                    }
                    h.use({x}, {ws.splitk});
                    bindPipeline(enc, plan->p32Split);
                    [enc setBuffer:x offset:0 atIndex:0];
                    [enc setBuffer:x offset:0 atIndex:1];
                    [enc setBuffer:plan->weights offset:plan->weightOffset atIndex:2];
                    [enc setBuffer:ws.splitk offset:0 atIndex:3];
                    const unsigned dims[] = {n, plan->groups, width, 0};
                    [enc setBytes:dims length:sizeof(dims) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(width/64,1,parts) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    if (!tracked) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (out) h.use({ws.splitk, other}, {y, out});
                    else h.use({ws.splitk}, {y});
                    const unsigned sum[] = {n*width, parts, width, stride}, add = out != nil;
                    bindPipeline(enc, plan->p32Sum);
                    [enc setBuffer:ws.splitk offset:0 atIndex:0];
                    [enc setBuffer:other ?: ws.splitk offset:0 atIndex:1];
                    [enc setBuffer:y offset:0 atIndex:3];
                    [enc setBytes:sum length:sizeof(sum) atIndex:4];
                    [enc setBytes:&add length:sizeof(add) atIndex:5];
                    [enc setBuffer:out ?: y offset:0 atIndex:6];
                    [enc dispatchThreads:MTLSizeMake(n*width,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                    ++p32SplitRuns;
                    if (out) {
                        ++p32SplitAdds;
                        ++i;
                    }
                    h.after(i != len-1);
                    continue;
                }
            }
            const auto &stage = stages[i];
            const auto &size = sizes[i];
            auto rows = size.rows;
            if (rows == 0) continue;
            auto src = slots[stage.src];
            auto dst = slots[stage.dst];
            const bool gainPair = stage.kind == 3 && stage.param && sizes[i+1].rows == rows;
            const bool fusedGain = gainPair && rmsGain && rows == 512 && sizes[i+1].width == 1536;
            id<MTLBuffer> gain = gainPair ? slots[static_cast<const PointPlan *>(stages[i+1].plan)->spec.b] : nil;
            id<MTLBuffer> gainOut = gainPair ? slots[stages[i+1].dst] : nil;
            if (stage.kind == 0 || stage.kind == 1 || stage.kind == 6 || stage.kind == 8 || stage.kind == 12) h.use({src}, {dst});
            else if (stage.kind == 7 || stage.kind == 13) h.use({src, slots[stage.param]}, {dst});
            else if (stage.kind == 2) {
                const auto &spec = static_cast<const PointPlan *>(stage.plan)->spec;
                h.use({src, spec.b == UINT32_MAX ? src : slots[spec.b], spec.c == UINT32_MAX ? src : slots[spec.c]}, {dst});
            } else if (gainPair) h.use({src, gain}, {gainOut, dst});
            else if (stage.kind == 3) h.use({src}, {dst});
            else h.opaque();
            if (stage.kind == 0) {
                encodeCopy(enc, static_cast<const CopyPlan *>(stage.plan), src, dst, rows*stage.param);
            } else if (stage.kind == 1) {
                encodeProjection(enc, static_cast<const ResidualPlan *>(stage.plan), src, nil, dst, rows);
            } else if (stage.kind == 2) {
                encodePoint(enc, static_cast<const PointPlan *>(stage.plan), src, dst, size, slots);
            } else if (stage.kind == 3) {
                const auto *scan = static_cast<const ScanPlan *>(stage.plan);
                const bool out16 = gainPair && narrow(i+1);
                if (gainPair && bf16 && encodeBf16Rms(enc, *bf16, scan, rows, src, gain, gainOut, out16)) {
                    scratchWrites += out16;
                    ++i;
                } else if (out16) {
                    return fallback(i);
                } else if (fusedGain &&
                    encodeRmsGain(enc,(__bridge id<MTLComputePipelineState>)rmsGain,scan,src,gain,gainOut)) {
                    ++i;
                } else {
                    encodeScan(enc,scan,src,dst,size);
                }
            } else if (stage.kind == 5) {
                encodeBank(enc, static_cast<const BankPlan *>(stage.plan), src, dst, rows, slots,
                           (__bridge id<MTLBuffer>)indexError);
            } else if (stage.kind == 11) {
                struct EmbeddingPlan { void *pipeline; const MetalWeights *weights; uint32_t dims[3]; void *m2; void *m5; bool prefill; };
                auto p = static_cast<const EmbeddingPlan *>(stage.plan);
                auto pipeline = (__bridge id<MTLComputePipelineState>)((rows == 1 || rows == 32) && p->m5 ? p->m5 :
                                                                     p->m2 && (rows == 1 || (p->prefill && (rows == 32 || rows == 512))) ? p->m2 : p->pipeline);
#ifdef TENSIL_METAL_TEST_HOOKS
                embeddingPipeline = (__bridge void *)pipeline;
                ++embeddingCount;
#endif
                bindPipeline(enc, pipeline);
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:p->weights->codes offset:0 atIndex:1];
                [enc setBuffer:dst offset:0 atIndex:2];
                [enc setBuffer:indexError ? (__bridge id<MTLBuffer>)indexError : dst offset:0 atIndex:3];
                [enc setBytes:p->dims length:sizeof(p->dims) atIndex:4];
                [enc setBuffer:p->weights->scales ?: p->weights->codes offset:0 atIndex:5];
                [enc setBuffer:p->weights->table ?: p->weights->codes offset:0 atIndex:6];
                [enc dispatchThreads:MTLSizeMake(size_t(rows)*p->dims[0],1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
            } else if (stage.kind == 10) {
                struct ConvPlan { void *pipeline; struct { uint32_t shape[10]; uint64_t params[6]; } spec; };
                auto plan = static_cast<const ConvPlan *>(stage.plan);
                auto pipeline = (__bridge id<MTLComputePipelineState>)plan->pipeline;
#ifdef TENSIL_METAL_TEST_HOOKS
                convPipeline = (__bridge void *)pipeline;
                ++convCount;
#endif
                bindPipeline(enc, pipeline);
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:slots[stage.param] offset:0 atIndex:1];
                [enc setBuffer:dst offset:0 atIndex:2];
                [enc setBytes:&plan->spec length:sizeof(plan->spec) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
            } else if (stage.kind == 9) {
                struct ConcatPlan { void *pipeline; uint32_t sides[2]; };
                auto plan = static_cast<const ConcatPlan *>(stage.plan);
                auto pipeline = (__bridge id<MTLComputePipelineState>)plan->pipeline;
#ifdef TENSIL_METAL_TEST_HOOKS
                concatPipeline = (__bridge void *)pipeline;
                ++concatCount;
#endif
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:dst offset:0 atIndex:1];
                uint32_t offset = 0;
                for (unsigned j = 0; j < 3 && size.strides[j]; ++j) {
                    countDispatch(pipeline);
                    uint32_t width = size.strides[j], args[] = {width, size.width, offset, stage.param};
                    [enc setBuffer:slots[j ? plan->sides[j-1] : stage.src] offset:0 atIndex:0];
                    [enc setBytes:args length:sizeof(args) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(rows / size.width * width,1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
                    offset += width;
                }
            } else if (stage.kind == 6 || stage.kind == 7 || stage.kind == 8 || stage.kind == 12 || stage.kind == 13) {
                struct ViewPlan { void *pipeline, *m2; uint32_t bytes; bool ropeOnly; };
                struct MatmulPlan { void *pipeline, *decode; bool tiled; };
                auto view = static_cast<const ViewPlan *>(stage.kind == 6 ? stage.plan : nullptr);
                auto selected = stage.plan;
                if (view) selected = view->m2 && m2ViewLayout(size, view->ropeOnly) ? view->m2 : view->pipeline;
                if (stage.kind == 8) {
                    struct AppendPlan { void *pipeline, *decode; };
                    auto append = static_cast<const AppendPlan *>(stage.plan);
                    bool decode = rows == 256 && (size.width == 32 * 256 || size.width == 512 * 256);
                    selected = append->decode && decode ? append->decode : append->pipeline;
                }
                if (stage.kind == 7 || stage.kind == 13) {
                    auto dot = static_cast<const MatmulPlan *>(stage.plan);
                    selected = dot->decode && m2DenseLayout(size) ? dot->decode : dot->pipeline;
                }
                auto pipeline = (__bridge id<MTLComputePipelineState>)selected;
                bindPipeline(enc, pipeline);
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                [enc setBytes:&size length:sizeof(size) atIndex:2];
                if (stage.kind == 6) [enc setBytes:&stage.param length:sizeof(stage.param) atIndex:3];
                else if (stage.kind == 7 || stage.kind == 13) [enc setBuffer:slots[stage.param] offset:size_t(size.rhsOffset)*sizeof(float) atIndex:3];
                size_t threads = rows;
                if (stage.kind == 13) {
                    // matmul_tiled: one thread per 4×4 block of the last two axes (view.rs TILE).
                    size_t m = size.shape[size.rank-2], n = size.shape[size.rank-1];
                    threads = m && n ? rows / (m*n) * ((m+3)/4) * ((n+3)/4) : 0;
                }
                [enc dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
#ifdef TENSIL_METAL_TEST_HOOKS
                if (stage.kind == 6) {
                    void *bound = (__bridge void *)pipeline;
                    if (!viewCount) viewPipeline = bound;
                    if (viewPipeline != bound) viewPipeline = nullptr;
                    ++viewCount;
                }
                if (stage.kind == 7 || stage.kind == 13) {
                    void *bound = (__bridge void *)pipeline;
                    if (!matmulCount) {
                        matmulPipeline = bound;
                        viewsBeforeMatmul = viewCount;
                    }
                    if (viewCount != viewsBeforeMatmul || matmulPipeline != bound) matmulPipeline = nullptr;
                    ++matmulCount;
                }
#endif
            } else {
                auto plan = static_cast<const IndexPlan *>(stage.plan);
                auto s = plan->spec;
                if (s.op == 15) s.width = size.width;
                bindPipeline(enc, plan->pipeline);
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                [enc setBuffer:s.b == UINT32_MAX ? src : slots[s.b] offset:0 atIndex:2];
                [enc setBuffer:s.c == UINT32_MAX ? src : slots[s.c] offset:0 atIndex:3];
                [enc setBuffer:s.op <= 5 ? (__bridge id<MTLBuffer>)indexError : dst offset:0 atIndex:4];
                [enc setBytes:&s length:sizeof(s) atIndex:5];
                [enc dispatchThreads:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(plan->pipeline.threadExecutionWidth,1,1)];
            }
            h.after(i != len-1);
        }
        [enc endEncoding];
        if (batch && !idle) {
            ws.open = cb;
        } else {
            [cb commit];
            ws.open = nil;
        }
        if (submitted) { *submitted = (__bridge_retained void *)cb; return true; }
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return false; }
        return true;
    }
}

struct ExpertSteps {
    id<MTLComputePipelineState> activate, bias;
    id<MTLBuffer> b1, b2;
    id<MTLSharedEvent> ready;
    uint64_t generation;
};

extern "C" ExpertSteps *tensil_metal_expert_steps(const float *b1, const float *b2, ResidualPlan *up, ResidualPlan *down, unsigned rows,
                                                  void *const *generated) {
    @autoreleasepool {
        unsigned pairs = up->width/2;
        unsigned width = down->width;
        if (up->vec && down->vec && up->vecCols == 4 && down->vecCols == 4 &&
            up->tile && down->tile && up->tileCols == 32 && down->tileCols == 32) {
            up->minTileRows = down->minTileRows = 8;
        }
        auto device = sharedDevice();
        id<MTLComputePipelineState> activate, bias;
        if (generated) {
            activate = (__bridge id<MTLComputePipelineState>)generated[0];
            bias = (__bridge id<MTLComputePipelineState>)generated[1];
        } else {
            NSError *err = nil;
            auto lib = [device newLibraryWithSource:@R"(
#include <metal_stdlib>
using namespace metal;
kernel void activate(device const float2 *z [[buffer(0)]], device const float2 *bias [[buffer(1)]], device float *h [[buffer(2)]], constant uint &width [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= width) return;
    uint i = p.y*width+p.x;
    float2 v = z[i]+bias[p.x];
    float g = v.x > 7.f ? 7.f : v.x;
    float l = v.y < -7.f ? -7.f : (v.y > 7.f ? 7.f : v.y);
    h[i] = (g*(1.f/(1.f+exp(-1.702f*g))))*(l+1.f);
}
kernel void add_bias(device float *y [[buffer(0)]], device const float *bias [[buffer(1)]], constant uint2 &d [[buffer(2)]], device const float *partial [[buffer(3)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= d.x) return;
    uint i = p.y*d.x+p.x;
    float v = y[i];
    if (d.y) v = (v+partial[i])+partial[d.y+i];
    y[i] = v+bias[p.x];
}
)" options:rowMathOptions() error:&err];
            if (!lib) { NSLog(@"%@", err); return nullptr; }
            activate = makePipeline(device, [lib newFunctionWithName:@"activate"], &err, false);
            bias = makePipeline(device, [lib newFunctionWithName:@"add_bias"], &err, false);
            if (!activate || !bias) { NSLog(@"%@", err); return nullptr; }
            count(1); count(1);
        }
        auto mode = MTLResourceStorageModeShared;
        auto a = [device newBufferWithBytes:b1 length:size_t(pairs)*8 options:mode];
        auto b = [device newBufferWithBytes:b2 length:size_t(width)*4 options:mode];
        if (!a || !b) return nullptr;
        count(0); count(0);
        id<MTLSharedEvent> ready = nil;
        if (@available(macOS 26.0, *)) {
            if (down->tile && down->tileCols == 32 && width <= pairs && rows >= 33) ready = [device newSharedEvent];
        }
        return new ExpertSteps{activate, bias, a, b, ready, 0};
    }
}

extern "C" void tensil_metal_drop_steps(ExpertSteps *steps) {
    @autoreleasepool { delete steps; }
}

extern "C" bool tensil_metal_run(ResidualPlan *plan, void *workspace, void *x, void *r, void *out, unsigned n) {
    @autoreleasepool {
        if (m2MlpDownInvalid() || m2PrefillInvalid() || m1PrefillInvalid() || prefill8Invalid() || prefillAttnInvalid() || qkv32Cols() == ~0u || tileBands() == ~0u || postQkvInvalid() || prefillGemmInvalid() || prefill32OnlyInvalid()) return false;
        if (!drained(*static_cast<Workspace *>(workspace))) return false;
        auto cb = [static_cast<Workspace *>(workspace)->queue commandBuffer];
        if (!cb) return false;
        count(2);
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        count(3);
        encodeProjection(enc, plan, (__bridge id<MTLBuffer>)x, (__bridge id<MTLBuffer>)r, (__bridge id<MTLBuffer>)out, n);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return false; }
        return true;
    }
}

extern "C" bool tensil_metal_run_expert(ResidualPlan *up, ResidualPlan *down, ExpertSteps *steps, void *workspace, void *scratchZ, void *scratchH, void *input, void *output, unsigned n) {
    @autoreleasepool {
        if (m2MlpDownInvalid() || m2PrefillInvalid() || m1PrefillInvalid() || prefill8Invalid() || prefillAttnInvalid() || qkv32Cols() == ~0u || tileBands() == ~0u || postQkvInvalid() || prefillGemmInvalid() || prefill32OnlyInvalid()) return false;
        if (!drained(*static_cast<Workspace *>(workspace))) return false;
        auto cb = [static_cast<Workspace *>(workspace)->queue commandBuffer];
        if (!cb) return false;
        count(2);
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        count(3);
        id<MTLBuffer> out = (__bridge id<MTLBuffer>)output;
        id<MTLBuffer> z = (__bridge id<MTLBuffer>)scratchZ, h = (__bridge id<MTLBuffer>)scratchH;
        encodeProjection(enc, up, (__bridge id<MTLBuffer>)input, nil, z, n);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        unsigned pairs = up->width/2;
        bindPipeline(enc, steps->activate);
        [enc setBuffer:z offset:0 atIndex:0];
        [enc setBuffer:steps->b1 offset:0 atIndex:1];
        [enc setBuffer:h offset:0 atIndex:2];
        [enc setBytes:&pairs length:sizeof(pairs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((size_t(pairs)+31)/32,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        bool split = down->tile && down->tileCols == 32 && n >= down->minTileRows && n <= 64 && down->width <= pairs;
        encodeProjection(enc, down, h, nil, out, n, split ? z : nil);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        bindPipeline(enc, steps->bias);
        [enc setBuffer:out offset:0 atIndex:0];
        [enc setBuffer:steps->b2 offset:0 atIndex:1];
        unsigned dims[] = {down->width, split ? n*down->width : 0};
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc setBuffer:z offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((size_t(down->width)+31)/32,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        auto ready = split && n >= 33 ? steps->ready : nil;
        if (ready) [cb encodeSignalEvent:ready value:++steps->generation];
        [cb commit];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (ready) [ready waitUntilSignaledValue:steps->generation timeoutMS:1000];
        }
#endif
        if (!ready || cb.status != MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return false; }
        return true;
    }
}
static NSString *const attentionShader = @R"msl(
#include <metal_stdlib>
using namespace metal;
struct Shape { uint qh, kh, d, window, n, history, cursor, sinks; float scale; };

kernel void attention(device const float *q [[buffer(0)]], device const float *keys [[buffer(1)]],
                      device const float *values [[buffer(2)]], device const float *cacheK [[buffer(3)]],
                      device const float *cacheV [[buffer(4)]], device const float *sinks [[buffer(5)]],
                      device float *out [[buffer(6)]], constant Shape &s [[buffer(7)]],
                      threadgroup float *scores [[threadgroup(0)]],
                      uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint head = g.x, row = g.y, kv = head / (s.qh / s.kh);
    uint end = s.history + row + 1, len = min(end, s.window), start = end - len;
    uint oldest = (s.cursor + s.window - s.history) % s.window;
    size_t stride = size_t(s.kh) * s.d;
    size_t qi = (size_t(row) * s.qh + head) * s.d;
    for (uint i = sg; i < len; i += 4) {
        uint t = start+i;
        bool old = t < s.history;
        size_t j = size_t(old ? (oldest+t)%s.window : t-s.history)*stride + kv*s.d;
        device const float *k = (old ? cacheK : keys) + j;
        float dot = 0;
        for (uint d = lane; d < s.d; d += 32) dot += q[qi+d]*k[d];
        float logit = simd_sum(dot)*s.scale;
        if (!lane) scores[i] = logit;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float sink = s.sinks ? sinks[head] : -INFINITY;
        float m = sink;
        for (uint i = lane; i < len; i += 32) m = max(m,scores[i]);
        m = simd_max(m);
        float z = lane == 0 && s.sinks ? exp(sink-m) : 0;
        for (uint i = lane; i < len; i += 32) {
            float p = exp(scores[i]-m);
            scores[i] = p;
            z += p;
        }
        z = simd_sum(z);
        if (!lane) scores[s.window] = 1/z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = tid; d < s.d; d += 128) {
        float sum = 0;
        for (uint i = 0; i < len; ++i) {
            uint t = start+i;
            bool old = t < s.history;
            size_t j = size_t(old ? (oldest+t)%s.window : t-s.history)*stride + kv*s.d+d;
            sum += scores[i]*(old ? cacheV[j] : values[j]);
        }
        out[qi+d] = sum*scores[s.window];
    }
}

kernel void attention_online(device const float *q [[buffer(0)]], device const float *keys [[buffer(1)]],
                             device const float *values [[buffer(2)]], device const float *cacheK [[buffer(3)]],
                             device const float *cacheV [[buffer(4)]], device const float *sinks [[buffer(5)]],
                             device float *out [[buffer(6)]], constant Shape &s [[buffer(7)]],
                             uint3 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint tile = 128;
    threadgroup float scores[tile], rescale, denom;
    uint head = g.x, row = g.y, kv = head / (s.qh / s.kh), d = g.z*128+tid;
    uint end = s.history+row+1, start = end-min(end,s.window);
    uint oldest = s.cursor >= s.history ? s.cursor-s.history : s.window-(s.history-s.cursor);
    size_t stride = size_t(s.kh)*s.d;
    size_t qi = (size_t(row)*s.qh+head)*s.d;
    float m = s.sinks ? sinks[head] : -INFINITY;
    float z = isfinite(m) ? 1.f : 0.f;
    float sum = 0;
    for (uint base = start; base < end;) {
        uint len = min(tile,end-base);
        for (uint i = sg; i < len; i += 4) {
            uint t = base+i;
            bool old = t < s.history;
            uint slot = t >= s.window-oldest ? t-(s.window-oldest) : oldest+t;
            size_t j = size_t(old ? slot : t-s.history)*stride+kv*s.d;
            device const float *k = (old ? cacheK : keys)+j;
            float dot = 0;
            for (uint f = lane; f < s.d; f += 32) dot += q[qi+f]*k[f];
            float logit = simd_sum(dot)*s.scale;
            if (!lane) scores[i] = logit;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float next = m;
            for (uint i = lane; i < len; i += 32) next = max(next,scores[i]);
            next = simd_max(next);
            // The sink and all previous keys are already in the old max's exponent frame.
            float factor = exp(m-next), mass = 0;
            for (uint i = lane; i < len; i += 32) {
                float p = exp(scores[i]-next);
                scores[i] = p;
                mass += p;
            }
            z = z*factor+simd_sum(mass);
            m = next;
            if (!lane) { rescale = factor; denom = z; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (d < s.d) {
            sum *= rescale;
            for (uint i = 0; i < len; ++i) {
                uint t = base+i;
                bool old = t < s.history;
                uint slot = t >= s.window-oldest ? t-(s.window-oldest) : oldest+t;
                size_t j = size_t(old ? slot : t-s.history)*stride+kv*s.d+d;
                sum += scores[i]*(old ? cacheV[j] : values[j]);
            }
        }
        base += len;
        if (base == end) {
            if (d < s.d) out[qi+d] = sum/denom;
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void commit_kv(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                      device float *cacheK [[buffer(2)]], device float *cacheV [[buffer(3)]],
                      constant Shape &s [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    size_t stride = size_t(s.kh)*s.d;
    if (p.x >= stride) return;
    uint t = s.n-min(s.n,s.window)+p.y;
    size_t src = size_t(t)*stride+p.x, dst = size_t((s.cursor+t)%s.window)*stride+p.x;
    cacheK[dst] = k[src];
    cacheV[dst] = v[src];
}
)msl";

struct AttentionShape { unsigned qh, kh, d, window, n, history, cursor, sinks; float scale; };
struct AttentionPlan {
    AttentionShape shape;
    unsigned capacity;
    size_t qbytes, kvbytes, shared;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> attention, commit;
    id<MTLBuffer> q, k, v, y, cacheK, cacheV, sinks;
    bool valid;
};

extern "C" AttentionPlan *tensil_metal_attention_prepare(unsigned qh, unsigned kh, unsigned dim,
                                                          unsigned window, unsigned capacity,
                                                          float scale, const float *sinks, bool online,
                                                          const char *const *generated) {
    @autoreleasepool {
        auto device = sharedDevice();
        if (!device || !qh || !kh || qh%kh || !dim || !window || !capacity ||
            uint64_t(window)+capacity > UINT32_MAX || !__builtin_isfinite(scale)) return nullptr;
        size_t shared = online ? 0 : ((size_t(window)+1)*sizeof(float)+15)&~size_t(15);
        auto rowBytes = [dim](unsigned heads) -> size_t {
            size_t bytes;
            return __builtin_mul_overflow(size_t(heads)*dim, sizeof(float), &bytes) ? 0 : bytes;
        };
        size_t qb = rowBytes(qh), kb = rowBytes(kh), limit = device.maxBufferLength;
        if (!qb || !kb || qb > limit/capacity || kb > limit/MAX(capacity,window) || kb/4 > UINT32_MAX-127) return nullptr;
        if (sinks) for (unsigned i=0; i<qh; ++i)
            if (!__builtin_isfinite(sinks[i]) && sinks[i] != -__builtin_inff()) return nullptr;
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        NSError *err = nil;
        // `generated` holds the selected attention kernel followed by commit_kv.
        auto library = [&](unsigned i) {
            auto text = generated ? [NSString stringWithUTF8String:generated[i]] : attentionShader;
            return [device newLibraryWithSource:text options:options error:&err];
        };
        auto lib = library(0), commitLib = generated ? library(1) : lib;
        if (!lib || !commitLib) { NSLog(@"%@",err); return nullptr; }
        auto a = makePipeline(device, [lib newFunctionWithName:(shared ? @"attention" : @"attention_online")], &err, generated != nullptr);
        if (!a) { NSLog(@"%@",err); return nullptr; }
        auto c = makePipeline(device, [commitLib newFunctionWithName:@"commit_kv"], &err, generated != nullptr);
        if (!c) { NSLog(@"%@",err); return nullptr; }
        if (a.threadExecutionWidth != 32 || a.maxTotalThreadsPerThreadgroup < 128 ||
            c.maxTotalThreadsPerThreadgroup < 128 || shared+a.staticThreadgroupMemoryLength > device.maxThreadgroupMemoryLength) return nullptr;
        count(1); count(1);
        auto alloc = [device](size_t size, MTLResourceOptions flags) {
            auto b = [device newBufferWithLength:size options:flags];
            if (b) count(0);
            return b;
        };
        auto q = alloc(qb*capacity,MTLResourceStorageModeShared), y = alloc(qb*capacity,MTLResourceStorageModeShared);
        auto k = alloc(kb*capacity,MTLResourceStorageModeShared), v = alloc(kb*capacity,MTLResourceStorageModeShared);
        auto ck = alloc(kb*window,MTLResourceStorageModePrivate), cv = alloc(kb*window,MTLResourceStorageModePrivate);
        auto sb = alloc(sinks ? qh*sizeof(float) : sizeof(float),MTLResourceStorageModeShared);
        auto queue = [device newCommandQueue];
        if (!q || !y || !k || !v || !ck || !cv || !sb || !queue) return nullptr;
        if (sinks) std::memcpy(sb.contents,sinks,qh*sizeof(float));
        return new AttentionPlan{{qh,kh,dim,window,0,0,0,unsigned(sinks!=nullptr),scale},capacity,qb,kb,shared,queue,a,c,q,k,v,y,ck,cv,sb,true};
    }
}

extern "C" void tensil_metal_attention_reset(AttentionPlan *p) {
    p->shape.history = p->shape.cursor = 0;
    p->valid = true;
}

extern "C" void tensil_metal_attention_drop(AttentionPlan *p) {
    @autoreleasepool { delete p; }
}

extern "C" bool tensil_metal_attention_run(AttentionPlan *p, unsigned rows, const float *q,
                                           const float *k, const float *v, float *out) {
    if (!p || !p->valid || !rows || rows > p->capacity || !q || !k || !v || !out) return false;
    @autoreleasepool {
        auto &s = p->shape;
        s.n = rows;
        std::memcpy(p->q.contents,q,rows*p->qbytes);
        std::memcpy(p->k.contents,k,rows*p->kvbytes);
        std::memcpy(p->v.contents,v,rows*p->kvbytes);
        auto cb = [p->queue commandBuffer];
        if (!cb) return false;
        count(2);
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        count(3);
        bindPipeline(enc, p->attention);
        [enc setBuffer:p->q offset:0 atIndex:0];
        [enc setBuffer:p->k offset:0 atIndex:1];
        [enc setBuffer:p->v offset:0 atIndex:2];
        [enc setBuffer:p->cacheK offset:0 atIndex:3];
        [enc setBuffer:p->cacheV offset:0 atIndex:4];
        [enc setBuffer:p->sinks offset:0 atIndex:5];
        [enc setBuffer:p->y offset:0 atIndex:6];
        [enc setBytes:&s length:sizeof(s) atIndex:7];
        if (p->shared && !p->attention.staticThreadgroupMemoryLength) [enc setThreadgroupMemoryLength:p->shared atIndex:0];
        size_t slices = p->shared ? 1 : (size_t(s.d)+127)/128;
        [enc dispatchThreadgroups:MTLSizeMake(s.qh,rows,slices) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        bindPipeline(enc, p->commit);
        [enc setBuffer:p->k offset:0 atIndex:0];
        [enc setBuffer:p->v offset:0 atIndex:1];
        [enc setBuffer:p->cacheK offset:0 atIndex:2];
        [enc setBuffer:p->cacheV offset:0 atIndex:3];
        [enc setBytes:&s length:sizeof(s) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((p->kvbytes/4+127)/128,MIN(rows,s.window),1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { p->valid = false; NSLog(@"%@",cb.error); return false; }
        s.history = MIN(s.history+rows,s.window);
        s.cursor = (s.cursor+rows)%s.window;
        std::memcpy(out,p->y.contents,rows*p->qbytes);
        return true;
    }
}
