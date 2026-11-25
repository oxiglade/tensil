#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstring>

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
    uint row = group.y*32, col = group.x*cols;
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

struct ResidualPlan {
    id<MTLComputePipelineState> project;
    id<MTLComputePipelineState> vec;
    id<MTLComputePipelineState> tile;
    id<MTLBuffer> weights;
    id<MTLBuffer> scales;
    id<MTLBuffer> nvTable;
    unsigned groups, width, minTileRows, tileCols, vecCols;
};

#ifdef TENSIL_METAL_COUNTERS
static std::atomic_uint resources[4]; // buffers, pipelines, command buffers, encoders
extern "C" unsigned tensil_metal_count(unsigned i) { return resources[i].load(); }
static void count(unsigned i) { ++resources[i]; }
#else
static void count(unsigned) {}
#endif

static id<MTLDevice> sharedDevice() {
    static id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    return device.hasUnifiedMemory ? device : nil;
}

extern "C" void *tensil_metal_buffer(size_t bytes, void **contents) {
    @autoreleasepool {
        auto buffer = [sharedDevice() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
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

extern "C" void *tensil_metal_workspace_new() {
    @autoreleasepool { return (__bridge_retained void *)[sharedDevice() newCommandQueue]; }
}

extern "C" void tensil_metal_workspace_drop(void *workspace) {
    @autoreleasepool { CFRelease(workspace); }
}

extern "C" void *tensil_metal_copy_prepare(uint32_t rank, const uint32_t *shape, const int64_t *strides,
                                           uint64_t offset, uint32_t input_dtype, uint32_t output_dtype,
                                           uint32_t numeric_cast) {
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
        auto lib = [device newLibraryWithSource:copyShader options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return nullptr; }
        auto pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"strided_copy"] error:&err];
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
    [enc setComputePipelineState:plan->pipeline];
    [enc setBuffer:input offset:0 atIndex:0];
    [enc setBuffer:output offset:0 atIndex:1];
    [enc setBuffer:plan->layout offset:0 atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(MIN(n,plan->pipeline.threadExecutionWidth),1,1)];
}

extern "C" bool tensil_metal_copy_run(void *plan, void *workspace, void *input, void *output, uint32_t n) {
    @autoreleasepool {
        auto cb = [(__bridge id<MTLCommandQueue>)workspace commandBuffer];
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

extern "C" ResidualPlan *tensil_metal_prepare(const void *weights, const void *scales, const float *nvTable, unsigned bits, unsigned inputs, unsigned width, unsigned minRows, unsigned maxRows, bool fused, bool bf16) {
    @autoreleasepool {
        auto device = sharedDevice();
        NSError *err = nil;
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        const bool mx = scales && !nvTable && !bits;
        const unsigned groups = mx ? inputs/32 : nvTable ? inputs/16 : inputs;
        const unsigned minTileRows = fused ? 32 : (mx ? 4 : 1);
        const bool apple7 = [device supportsFamily:MTLGPUFamilyApple7];
        const bool tiled = (mx || (!scales && inputs%32==0)) && width%64==0 && maxRows>=minTileRows && apple7;
        const bool vector = mx && !fused && apple7 && inputs>=128 && minRows<minTileRows;
        const bool wideVec = vector && inputs>=2048 && width>=2048 && width%4==0;
        unsigned vecCols = vector ? 1 : 0;
        const bool wideMx = tiled && mx && !fused && inputs>=768 && width>64;
        bool groupLoad = false;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 120000
        if (@available(macOS 12.0, *)) {
            if (![device supportsFamily:MTLGPUFamilyApple8]) {
                groupLoad = wideMx;
                if (wideVec) vecCols = 4;
            }
        }
#endif
        unsigned tileCols = 64;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if ([device supportsFamily:MTLGPUFamilyApple10]) {
                if (wideMx) tileCols = width > inputs && maxRows <= 128 ? 16 : 32;
                if (wideVec) vecCols = 4;
            }
        }
#endif
        options.preprocessorMacros = @{@"TENSIL_FUSED": @(int(fused)), @"TENSIL_MX": @(int(mx)), @"TENSIL_NV": @(int(nvTable != nullptr)), @"TENSIL_BITS": @(bits), @"TENSIL_MX_VEC": @(vecCols), @"TENSIL_TILE_COLS": @(tileCols), @"TENSIL_GROUP_LOAD": @(int(groupLoad)), @"TENSIL_BF16": @(int(bf16))};
        auto lib = [device newLibraryWithSource:(tiled ? [shader stringByAppendingString:tileShader] : shader) options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return nullptr; }
        id<MTLComputePipelineState> tile = nil;
        if (tiled) {
            auto fn = [lib newFunctionWithName:@"project_tile"];
            tile = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!tile) { NSLog(@"%@", err); return nullptr; }
            count(1);
            if (tile.threadExecutionWidth != 32 || tile.maxTotalThreadsPerThreadgroup < 128) tile = nil;
        }
        id<MTLComputePipelineState> vec = nil;
        if (vector) {
            auto fn = [lib newFunctionWithName:@"project_mx_vec"];
            if (fn) vec = [device newComputePipelineStateWithFunction:fn error:&err];
            if (vec) count(1);
            if (vec.threadExecutionWidth != 32 || vec.maxTotalThreadsPerThreadgroup < 32) vec = nil;
        }
        id<MTLComputePipelineState> project = nil;
        if (!vec || (!tile && maxRows>=minTileRows)) {
            auto name = bits ? @"project_int" : scales ? @"project_fp4" : @"project_f32";
            project = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            if (!project) { NSLog(@"%@", err); return nullptr; }
            count(1);
        }
        size_t stride = bits ? (size_t(inputs)*bits+7)/8 : scales ? inputs/2 : size_t(inputs)*(bf16 ? sizeof(uint16_t) : sizeof(float));
        id<MTLBuffer> w;
        if (bits == 4) {
            w = [device newBufferWithLength:width*stride options:MTLResourceStorageModeShared];
            if (!w) return nullptr;
            auto *dst = static_cast<uint8_t *>(w.contents);
            auto *src = static_cast<const uint8_t *>(weights);
            for (size_t first = 0; first < width; first += 32) {
                size_t lanes = MIN(size_t(32), width-first);
                for (size_t k = 0; k < stride; ++k)
                    for (size_t j = 0; j < lanes; ++j)
                        dst[first*stride+k*lanes+j] = src[(first+j)*stride+k];
            }
        } else {
            w = [device newBufferWithBytes:weights length:width*stride options:MTLResourceStorageModeShared];
        }
        auto s = scales ? [device newBufferWithBytes:scales length:size_t(width)*(bits ? sizeof(float) : groups) options:MTLResourceStorageModeShared] : nil;
        auto table = nvTable ? [device newBufferWithBytes:nvTable length:128*sizeof(float) options:MTLResourceStorageModeShared] : nil;
        if (w) count(0);
        if (s) count(0);
        if (table) count(0);
        if (!w || (scales && !s) || (nvTable && !table)) return nullptr;
        return new ResidualPlan{project, vec, tile, w, s, table, groups, width, minTileRows, tileCols, vecCols};
    }
}

extern "C" void tensil_metal_drop_plan(ResidualPlan *plan) {
    @autoreleasepool {
        delete plan;
    }
}

static void encodeProjection(id<MTLComputeCommandEncoder> enc, const ResidualPlan *plan, id<MTLBuffer> x, id<MTLBuffer> r, id<MTLBuffer> out, unsigned n, id<MTLBuffer> partial=nil) {
    bool tiled = plan->tile && n>=plan->minTileRows;
    bool vector = plan->vec && n<plan->minTileRows;
    [enc setComputePipelineState:tiled ? plan->tile : vector ? plan->vec : plan->project];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:partial ? partial : (r ? r : x) offset:0 atIndex:1];
    [enc setBuffer:plan->weights offset:0 atIndex:2];
    [enc setBuffer:out offset:0 atIndex:3];
    unsigned dims[] = {n, plan->groups, plan->width, r != nullptr};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    if (plan->scales) [enc setBuffer:plan->scales offset:0 atIndex:5];
    if (plan->nvTable) [enc setBuffer:plan->nvTable offset:0 atIndex:6];
    if (tiled) {
        [enc dispatchThreadgroups:MTLSizeMake(plan->width/plan->tileCols,(size_t(n)+31)/32,partial ? 3 : 1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    } else if (vector) {
        [enc dispatchThreadgroups:MTLSizeMake(plan->width/plan->vecCols,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    } else {
        [enc dispatchThreadgroups:MTLSizeMake((size_t(plan->width)+31)/32,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
}

extern "C" void *tensil_metal_scratch(size_t elements) {
    @autoreleasepool {
        auto buffer = [sharedDevice() newBufferWithLength:elements*sizeof(float) options:MTLResourceStorageModePrivate];
        if (buffer) count(0);
        return (__bridge_retained void *)buffer;
    }
}

struct Stage {
    const void *plan;
    uint32_t kind, width;
};

extern "C" bool tensil_metal_run_stages(void *workspace, const Stage *stages, size_t len,
                                       void *input, void *output, void *const *scratch, uint32_t rows) {
    @autoreleasepool {
        auto cb = [(__bridge id<MTLCommandQueue>)workspace commandBuffer];
        if (!cb) return false;
        count(2);
        auto enc = [cb computeCommandEncoder];
        if (!enc) return false;
        count(3);
        auto src = (__bridge id<MTLBuffer>)input;
        for (size_t i = 0; i < len; ++i) {
            auto dst = (__bridge id<MTLBuffer>)(i == len-1 ? output : scratch[i%2]);
            const auto &stage = stages[i];
            if (stage.kind == 0) {
                encodeCopy(enc, static_cast<const CopyPlan *>(stage.plan), src, dst, rows*stage.width);
            } else {
                encodeProjection(enc, static_cast<const ResidualPlan *>(stage.plan), src, nil, dst, rows);
            }
            if (i != len-1) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            src = dst;
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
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

extern "C" ExpertSteps *tensil_metal_expert_steps(const float *b1, const float *b2, ResidualPlan *up, ResidualPlan *down, unsigned rows) {
    @autoreleasepool {
        unsigned pairs = up->width/2;
        unsigned width = down->width;
        if (up->vec && down->vec && up->vecCols == 4 && down->vecCols == 4 &&
            up->tile && down->tile && up->tileCols == 32 && down->tileCols == 32) {
            up->minTileRows = down->minTileRows = 8;
        }
        auto device = sharedDevice();
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else options.fastMathEnabled = NO;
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
)" options:options error:&err];
        if (!lib) { NSLog(@"%@", err); return nullptr; }
        auto activate = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"activate"] error:&err];
        auto bias = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"add_bias"] error:&err];
        if (!activate || !bias) { NSLog(@"%@", err); return nullptr; }
        auto mode = MTLResourceStorageModeShared;
        auto a = [device newBufferWithBytes:b1 length:size_t(pairs)*8 options:mode];
        auto b = [device newBufferWithBytes:b2 length:size_t(width)*4 options:mode];
        if (!a || !b) return nullptr;
        count(1); count(1);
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
        auto cb = [(__bridge id<MTLCommandQueue>)workspace commandBuffer];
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
        auto cb = [(__bridge id<MTLCommandQueue>)workspace commandBuffer];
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
        [enc setComputePipelineState:steps->activate];
        [enc setBuffer:z offset:0 atIndex:0];
        [enc setBuffer:steps->b1 offset:0 atIndex:1];
        [enc setBuffer:h offset:0 atIndex:2];
        [enc setBytes:&pairs length:sizeof(pairs) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((size_t(pairs)+31)/32,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        bool split = down->tile && down->tileCols == 32 && n >= down->minTileRows && n <= 64 && down->width <= pairs;
        encodeProjection(enc, down, h, nil, out, n, split ? z : nil);
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:steps->bias];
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
                                                          float scale, const float *sinks) {
    @autoreleasepool {
        auto device = sharedDevice();
        if (!device || !qh || !kh || qh%kh || !dim || !window || !capacity ||
            uint64_t(window)+capacity > UINT32_MAX || !__builtin_isfinite(scale)) return nullptr;
        size_t shared = window <= 128 ? ((size_t(window)+1)*sizeof(float)+15)&~size_t(15) : 0;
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
        auto lib = [device newLibraryWithSource:attentionShader options:options error:&err];
        if (!lib) { NSLog(@"%@",err); return nullptr; }
        auto a = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:(shared ? @"attention" : @"attention_online")] error:&err];
        if (!a) { NSLog(@"%@",err); return nullptr; }
        auto c = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"commit_kv"] error:&err];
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
        [enc setComputePipelineState:p->attention];
        [enc setBuffer:p->q offset:0 atIndex:0];
        [enc setBuffer:p->k offset:0 atIndex:1];
        [enc setBuffer:p->v offset:0 atIndex:2];
        [enc setBuffer:p->cacheK offset:0 atIndex:3];
        [enc setBuffer:p->cacheV offset:0 atIndex:4];
        [enc setBuffer:p->sinks offset:0 atIndex:5];
        [enc setBuffer:p->y offset:0 atIndex:6];
        [enc setBytes:&s length:sizeof(s) atIndex:7];
        if (p->shared) [enc setThreadgroupMemoryLength:p->shared atIndex:0];
        size_t slices = p->shared ? 1 : (size_t(s.d)+127)/128;
        [enc dispatchThreadgroups:MTLSizeMake(s.qh,rows,slices) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:p->commit];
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
