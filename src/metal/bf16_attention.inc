// Prefill attention and RMSNorm for WorkingPrecision::Bf16Inputs.
// flash_bf16 is a causal GQA flash-attention tile after MLX's steel_attention: 32 queries
// by 16 keys per step, head dim 128, Q/K/V rounded to BF16 as they load, FP32 scores,
// online softmax and FP32 output accumulation.
static NSString *const bf16AttentionShader = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float bf16_round(float v) {
    uint u = as_type<uint>(v);
    return isnan(v) ? v : as_type<float>(((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) << 16);
}

inline ushort to_bf16(float v) {
    uint u = as_type<uint>(v);
    return isnan(v) ? ushort((u >> 16) | 0x40u) : ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline void put(device float *p, float2 v) { *reinterpret_cast<device float2 *>(p) = v; }
inline void put(device ushort *p, float2 v) { *reinterpret_cast<device ushort2 *>(p) = ushort2(to_bf16(v.x), to_bf16(v.y)); }
inline void put(device float4 *p, float4 v) { *p = v; }
inline void put(device ushort4 *p, float4 v) { *p = ushort4(to_bf16(v.x), to_bf16(v.y), to_bf16(v.z), to_bf16(v.w)); }

struct FlashShape { uint queries, keys, qHeads, kvHeads, qStride, kvStride; float scale; };

constant constexpr uint BQ = 32, BK = 16, D = 128, LD = D + 4;

// TENSIL_FLASH_F32 builds flash_f32 instead of the BF16 kernels: flash without the BF16 rounding,
// which, like prefill8, gives NaN in every column whose V holds a non-finite value at a key past a
// row's last visible one. Inside the tiles a zero weight times it does that, and bad covers the keys
// past the last tile. It divides by the softmax sum only at the end, so finite inputs whose unnormalised
// sum overflows, or a first tile whose scores are all -inf, can give Inf or NaN where prefill8 does not.
#ifdef TENSIL_FLASH_F32
#define ROUND(x) (x)
#define BAD_PARAM , threadgroup bool *bad
#else
#define ROUND(x) bf16_round(x)
#define BAD_PARAM
#endif

// Y is float, or ushort for a BF16 output.
template <typename Y>
void flash(device const float *q, device const float *k, device const float *v, device Y *y, constant FlashShape &s,
           uint2 g, uint tid, ushort sg, ushort lane, threadgroup float *mem BAD_PARAM) {
    threadgroup float *ks = mem, *vs = mem + BK*LD;
    const uint head = g.x, kh = head / (s.qHeads / s.kvHeads), q0 = g.y*BQ;
    const uint offset = s.keys - s.queries;
    q += head*D; y += head*D; k += kh*D; v += kh*D;
    for (uint t = tid; t < BQ*D/4; t += 128) {
        uint r = t/(D/4), c = (t%(D/4))*4;
        float4 x = q0+r < s.queries ? *reinterpret_cast<device const float4 *>(q + (q0+r)*s.qStride + c) : float4(0.f);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) mem[r*LD+c+j] = ROUND(x[j]);
    }
#ifdef TENSIL_FLASH_F32
    {
        bool finite = true;
        for (uint t = min(s.keys, s.keys - s.queries + q0 + BQ); t < s.keys; ++t) finite &= isfinite(v[t*s.kvStride + tid]);
        bad[tid] = !finite;
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 qf[D/8];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < D/8; ++d) simdgroup_load(qf[d], mem + (sg*8)*LD + 8*d, LD);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Lane layout of an 8x8 simdgroup matrix, as in MLX's steel MMA fragments.
    const ushort qid = lane / 4;
    const ushort fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
    const uint row = q0 + sg*8 + fm;
    const uint visible = min(row + offset + 1, s.keys);
    const float scale = s.scale * M_LOG2E_F;
    float m = -INFINITY, l = 0.f;
    simdgroup_float8x8 o[D/8];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < D/8; ++j) o[j] = simdgroup_float8x8(0.f);
    const uint end = min(s.keys, offset + q0 + BQ);
    for (uint kb = 0; kb < end; kb += BK) {
        for (uint t = tid; t < BK*D/4; t += 128) {
            uint r = t/(D/4), c = (t%(D/4))*4;
            bool live = kb+r < s.keys;
            float4 a = live ? *reinterpret_cast<device const float4 *>(k + (kb+r)*s.kvStride + c) : float4(0.f);
            float4 b = live ? *reinterpret_cast<device const float4 *>(v + (kb+r)*s.kvStride + c) : float4(0.f);
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) { ks[r*LD+c+j] = ROUND(a[j]); vs[r*LD+c+j] = ROUND(b[j]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 sc[4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) sc[i] = simdgroup_float8x8(0.f);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < D/8; ++d) {
            #pragma clang loop unroll(full)
            for (uint f = 0; f < 2; ++f) {
                simdgroup_float8x8 kt;
                simdgroup_load(kt, ks + (8*f)*LD + 8*d, LD, ulong2(0), true);
                simdgroup_multiply_accumulate(sc[2*f + d%2], qf[d], kt, sc[2*f + d%2]);
            }
        }
        float p[4], best = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 2; ++f)
            #pragma clang loop unroll(full)
            for (uint e = 0; e < 2; ++e) {
                float x = sc[2*f].thread_elements()[e] + sc[2*f+1].thread_elements()[e];
                p[2*f+e] = kb + 8*f + fn + e < visible ? x*scale : -INFINITY;
                best = max(best, p[2*f+e]);
            }
        best = max(best, simd_shuffle_xor(best, 1));
        best = max(best, simd_shuffle_xor(best, 8));
        const float next = max(m, best), alpha = exp2(m - next);
        float sum = 0.f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) { p[i] = exp2(p[i] - next); sum += p[i]; }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 8);
        l = l*alpha + sum;
        m = next;
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 2; ++f) {
            sc[2*f].thread_elements()[0] = p[2*f];
            sc[2*f].thread_elements()[1] = p[2*f+1];
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < D/8; ++j) {
            o[j].thread_elements()[0] *= alpha;
            o[j].thread_elements()[1] *= alpha;
        }
        #pragma clang loop unroll(full)
        for (uint f = 0; f < 2; ++f)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < D/8; ++j) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, vs + (8*f)*LD + 8*j, LD);
                simdgroup_multiply_accumulate(o[j], sc[2*f], vf, o[j]);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row >= s.queries) return;
    device Y *out = y + row*s.qStride + fn;
    #pragma clang loop unroll(full)
#ifdef TENSIL_FLASH_F32
    for (uint j = 0; j < D/8; ++j)
        put(out + 8*j, select(float2(o[j].thread_elements()[0], o[j].thread_elements()[1]) / l, float2(NAN),
                              bool2(bad[8*j+fn], bad[8*j+fn+1])));
#else
    for (uint j = 0; j < D/8; ++j) put(out + 8*j, float2(o[j].thread_elements()[0], o[j].thread_elements()[1]) / l);
#endif
}

#define FLASH_ARGS(Y) device const float *q [[buffer(0)]], device const float *k [[buffer(1)]], \
    device const float *v [[buffer(2)]], device Y *y [[buffer(3)]], constant FlashShape &s [[buffer(4)]], \
    uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
// mem holds Q while it stages, then K in its first half and V in its second.
#ifdef TENSIL_FLASH_F32
kernel void flash_f32(FLASH_ARGS(float)) {
    threadgroup float mem[BQ*LD];
    threadgroup bool bad[D];
    flash(q, k, v, y, s, g, tid, sg, lane, mem, bad);
}
#else
kernel void flash_bf16(FLASH_ARGS(float)) {
    threadgroup float mem[BQ*LD];
    flash(q, k, v, y, s, g, tid, sg, lane, mem);
}
kernel void flash_bf16_out(FLASH_ARGS(ushort)) {
    threadgroup float mem[BQ*LD];
    flash(q, k, v, y, s, g, tid, sg, lane, mem);
}
#endif

// One simdgroup per row: x * gain / sqrt(mean(x^2) + eps), accumulated in FP32 as MLX does.
template <typename Y>
void rms_gain(device const float *src, device Y *dst, constant uint4 &d, device const float *gain, uint row, uint lane) {
    const uint n = d.x / 4;
    device const float4 *x = reinterpret_cast<device const float4 *>(src) + row*n;
    device Y *out = dst + row*n;
    device const float4 *w = reinterpret_cast<device const float4 *>(gain);
    float sum = 0.f;
    for (uint i = lane; i < n; i += 32) sum += dot(x[i], x[i]);
    sum = simd_sum(sum);
    const float inv = 1.f / sqrt(sum / float(d.x) + as_type<float>(d.w));
    for (uint i = lane; i < n; i += 32) put(out + i, x[i] * inv * w[i]);
}

#define RMS_ARGS(Y) device const float *src [[buffer(0)]], device Y *dst [[buffer(1)]], constant uint4 &d [[buffer(2)]], \
    device const float *gain [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
kernel void rms_gain_bf16(RMS_ARGS(float4)) { rms_gain(src, dst, d, gain, row, lane); }
kernel void rms_gain_bf16_out(RMS_ARGS(ushort4)) { rms_gain(src, dst, d, gain, row, lane); }
)";

static uint16_t bf16Bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// The _out pipelines write BF16 for a value only BF16 GEMMs read.
struct Bf16Stages {
    void *attention, *rms, *attentionOut, *rmsOut;
};

struct FlashShape { uint32_t queries, keys, qHeads, kvHeads, qStride, kvStride; float scale; };

static void dispatchBf16Attention(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline,
                                  id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> y, const FlashShape &s) {
    bindPipeline(enc, pipeline);
    [enc setBuffer:q offset:0 atIndex:0];
    [enc setBuffer:k offset:0 atIndex:1];
    [enc setBuffer:v offset:0 atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    [enc setBytes:&s length:sizeof(s) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(s.qHeads,(s.queries+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

// Compares 40 queries after a 5-key prefix, 4 query heads over 2 KV heads, with a host
// FP64 softmax of the same BF16-rounded inputs.
static bool checkBf16Attention(id<MTLComputePipelineState> pipeline, id<MTLComputePipelineState> narrow) {
    const FlashShape s{40, 45, 4, 2, 4*128, 2*128, 0.0883883476f};
    auto device = pipeline.device;
    auto round = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); u = ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) << 16; std::memcpy(&f, &u, 4); return f; };
    auto q = [device newBufferWithLength:s.queries*s.qStride*4 options:MTLResourceStorageModeShared];
    auto k = [device newBufferWithLength:s.keys*s.kvStride*4 options:MTLResourceStorageModeShared];
    auto v = [device newBufferWithLength:s.keys*s.kvStride*4 options:MTLResourceStorageModeShared];
    auto y = [device newBufferWithLength:s.queries*s.qStride*4 options:MTLResourceStorageModeShared];
    auto yh = [device newBufferWithLength:s.queries*s.qStride*2 options:MTLResourceStorageModeShared];
    if (!q || !k || !v || !y || !yh) return false;
    auto qs = static_cast<float *>(q.contents), kv = static_cast<float *>(k.contents), vv = static_cast<float *>(v.contents);
    for (unsigned i = 0; i < s.queries*s.qStride; ++i) qs[i] = 2.f*std::sin(0.71f*i);
    for (unsigned i = 0; i < s.keys*s.kvStride; ++i) { kv[i] = 2.f*std::cos(0.37f*i + 1.f); vv[i] = std::sin(1.3f*i); }
    auto queue = [device newCommandQueue];
    auto cb = [queue commandBuffer];
    auto enc = [cb computeCommandEncoder];
    dispatchBf16Attention(enc, pipeline, q, k, v, y, s);
    dispatchBf16Attention(enc, narrow, q, k, v, yh, s);
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    auto ys = static_cast<const float *>(y.contents);
    for (unsigned i = 0; i < s.queries*s.qStride; ++i)
        if (static_cast<const uint16_t *>(yh.contents)[i] != bf16Bits(ys[i])) return false;
    for (unsigned h = 0; h < s.qHeads; ++h) {
        const unsigned kh = h / (s.qHeads/s.kvHeads);
        for (unsigned r = 0; r < s.queries; ++r) {
            const unsigned visible = r + s.keys - s.queries + 1;
            double score[64], top = -1e300, total = 0;
            for (unsigned j = 0; j < visible; ++j) {
                double dot = 0;
                for (unsigned d = 0; d < 128; ++d)
                    dot += double(round(qs[r*s.qStride + h*128 + d])) * round(kv[j*s.kvStride + kh*128 + d]);
                score[j] = dot*s.scale;
                top = std::max(top, score[j]);
            }
            for (unsigned j = 0; j < visible; ++j) total += score[j] = std::exp(score[j] - top);
            for (unsigned d = 0; d < 128; ++d) {
                double want = 0;
                for (unsigned j = 0; j < visible; ++j) want += score[j]/total * round(vv[j*s.kvStride + kh*128 + d]);
                if (!(std::abs(ys[r*s.qStride + h*128 + d] - want) <= 2e-5)) return false;
            }
        }
    }
    return true;
}

static bool checkBf16Rms(id<MTLComputePipelineState> pipeline, id<MTLComputePipelineState> narrow) {
    constexpr uint32_t rows = 3, width = 1536;
    const float eps = 1e-6f;
    auto device = pipeline.device;
    auto src = [device newBufferWithLength:rows*width*4 options:MTLResourceStorageModeShared];
    auto dst = [device newBufferWithLength:rows*width*4 options:MTLResourceStorageModeShared];
    auto half = [device newBufferWithLength:rows*width*2 options:MTLResourceStorageModeShared];
    auto gain = [device newBufferWithLength:width*4 options:MTLResourceStorageModeShared];
    if (!src || !dst || !half || !gain) return false;
    auto xs = static_cast<float *>(src.contents), gs = static_cast<float *>(gain.contents);
    for (unsigned i = 0; i < rows*width; ++i) xs[i] = std::sin(0.37f*i) * (1 + i%5) * (i/width + 0.25f);
    for (unsigned i = 0; i < width; ++i) gs[i] = 0.5f + std::cos(0.11f*i);
    uint32_t dims[4] = {width, width, 0, 0};
    std::memcpy(&dims[3], &eps, 4);
    auto cb = [[device newCommandQueue] commandBuffer];
    auto enc = [cb computeCommandEncoder];
    for (auto [p, out] : {std::pair{pipeline, dst}, std::pair{narrow, half}}) {
        bindPipeline(enc, p);
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc setBuffer:gain offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return false;
    auto ys = static_cast<const float *>(dst.contents);
    for (unsigned i = 0; i < rows*width; ++i)
        if (static_cast<const uint16_t *>(half.contents)[i] != bf16Bits(ys[i])) return false;
    for (unsigned r = 0; r < rows; ++r) {
        double sum = 0;
        for (unsigned i = 0; i < width; ++i) sum += double(xs[r*width + i])*xs[r*width + i];
        const double inv = 1/std::sqrt(sum/width + eps);
        for (unsigned i = 0; i < width; ++i) {
            const double want = xs[r*width + i]*inv*gs[i];
            if (!(std::abs(ys[r*width + i] - want) <= 4e-6*std::abs(want) + 1e-7)) return false;
        }
    }
    return true;
}

static std::atomic_int attentionCheck, rmsCheck;

extern "C" const Bf16Stages *tensil_metal_bf16_stages() {
    static const Bf16Stages *stages = []() -> const Bf16Stages * {
        @autoreleasepool {
            attentionCheck = Unavailable;
            rmsCheck = Unavailable;
            auto device = sharedDevice();
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
            else options.fastMathEnabled = NO;
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:bf16AttentionShader options:options error:&error];
            id<MTLComputePipelineState> p[4];
            NSString *names[] = {@"flash_bf16", @"rms_gain_bf16", @"flash_bf16_out", @"rms_gain_bf16_out"};
            for (unsigned i = 0; i < 4; ++i) {
                auto fn = [lib newFunctionWithName:names[i]];
                p[i] = makePipeline(device, fn, &error, false);
                if (!p[i] || p[i].threadExecutionWidth != 32 || p[i].maxTotalThreadsPerThreadgroup < 128) {
                    NSLog(@"BF16 %@ unavailable: %@", names[i], error.localizedDescription ?: @"incompatible pipeline");
                    return nullptr;
                }
                count(1);
            }
            if (!checkBf16Attention(p[0], p[2])) {
                NSLog(@"BF16 attention failed its self-check");
                attentionCheck = Failed;
                return nullptr;
            }
            attentionCheck = Passed;
            if (!checkBf16Rms(p[1], p[3])) {
                NSLog(@"BF16 RMSNorm failed its self-check");
                rmsCheck = Failed;
                return nullptr;
            }
            rmsCheck = Passed;
            return new Bf16Stages{(__bridge_retained void *)p[0], (__bridge_retained void *)p[1],
                                  (__bridge_retained void *)p[2], (__bridge_retained void *)p[3]};
        }
    }();
    return stages;
}

// The BF16 stages compiled from `sources`, in Bf16Stages order, once per process; null if they fail to
// build or the stock self-checks.
extern "C" const Bf16Stages *tensil_metal_bf16_stages_generated(const char *const *sources) {
    static const Bf16Stages *stages = [&]() -> const Bf16Stages * {
        @autoreleasepool {
            auto device = sharedDevice();
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
            else options.fastMathEnabled = NO;
            id<MTLComputePipelineState> p[4];
            NSString *names[] = {@"flash_bf16", @"rms_gain_bf16", @"flash_bf16_out", @"rms_gain_bf16_out"};
            for (unsigned i = 0; i < 4; ++i) {
                NSError *error = nil;
                auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:sources[i]] options:options error:&error];
                auto fn = [lib newFunctionWithName:names[i]];
                p[i] = makePipeline(device, fn, &error, true);
                if (!p[i] || p[i].threadExecutionWidth != 32 || p[i].maxTotalThreadsPerThreadgroup < (i % 2 ? 32u : 128u)) {
                    NSLog(@"generated %@ unavailable: %@", names[i], error.localizedDescription ?: @"incompatible pipeline");
                    return nullptr;
                }
                count(1);
            }
            if (!checkBf16Attention(p[0], p[2]) || !checkBf16Rms(p[1], p[3])) {
                NSLog(@"generated BF16 stages failed their self-check");
                return nullptr;
            }
            return new Bf16Stages{(__bridge_retained void *)p[0], (__bridge_retained void *)p[1],
                                  (__bridge_retained void *)p[2], (__bridge_retained void *)p[3]};
        }
    }();
    return stages;
}

// Preparing a BF16-input plan needs every GEMM variant its schedule may route to.
extern "C" bool tensil_metal_bf16_inputs_available() {
    const Bf16Gemm *g = bf16Gemm(sharedDevice());
    if (!g || !g->multi || !g->splitMulti || !g->residual || !g->splitResidual) return false;
    for (const auto &variant : g->bf16X)
        if (!variant[0] || !variant[1]) return false;
    return tensil_metal_bf16_stages();
}

extern "C" void *tensil_metal_post_qkv_any() {
    @autoreleasepool {
        static auto pipeline = rowPipeline(14);
        return (__bridge void *)pipeline;
    }
}

static bool encodeBf16Attention(id<MTLComputeCommandEncoder> enc, const Bf16Stages &b, const Prefill &p,
                                uint32_t queries, uint32_t keys, const Slots &slots, uint32_t out, bool narrow) {
    // Fewer rows keep the FP32 attention, as projections do.
    if (queries < 32) return false;
    ++flashSkips;
    if (keys < queries) return false;
    const uint32_t heads = p.heads*p.groups;
    const FlashShape s{queries, keys, heads, p.heads, heads*128, p.heads*128, p.scale};
    id<MTLBuffer> buffers[] = {slots[p.q], slots[p.k], slots[p.v], slots[out]};
    const size_t counts[] = {size_t(queries)*s.qStride, size_t(keys)*s.kvStride, size_t(keys)*s.kvStride, size_t(queries)*s.qStride};
    for (unsigned i = 0; i < 4; ++i)
        if (buffers[i].length/sizeof(float) < counts[i]) return false;
    dispatchBf16Attention(enc, (__bridge id<MTLComputePipelineState>)(narrow ? b.attentionOut : b.attention),
                          buffers[0], buffers[1], buffers[2], buffers[3], s);
    --flashSkips;
    ++flashRuns;
    return true;
}

// TENSIL_PREFILL_ATTN=flash runs FP32 prefill attention of 32 or more rows as flash_f32 on any Apple7
// GPU; its online softmax changes the summation order. With the pipeline unavailable the stages run as
// before and only flash_f32_dispatches shows it. Any other value makes every run fail.
static bool prefillAttnInvalid() {
    static const bool invalid = [] {
        const char *mode = std::getenv("TENSIL_PREFILL_ATTN");
        if (!mode || !strcmp(mode, "flash")) return false;
        NSLog(@"invalid TENSIL_PREFILL_ATTN=%s: expected flash", mode);
        return true;
    }();
    return invalid;
}

static std::atomic_uint flashF32Runs;

// Built with the prefill pipeline at prepare, so no run compiles it.
static id<MTLComputePipelineState> flashF32Pipeline() {
    static const id<MTLComputePipelineState> pipeline = []() -> id<MTLComputePipelineState> {
        auto device = sharedDevice();
        if (!std::getenv("TENSIL_PREFILL_ATTN") || prefillAttnInvalid() || !hasFamily(device, MTLGPUFamilyApple7)) return nil;
        auto options = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        else options.fastMathEnabled = NO;
        options.preprocessorMacros = @{@"TENSIL_FLASH_F32": @1};
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:bf16AttentionShader options:options error:&error];
        auto fn = [lib newFunctionWithName:@"flash_f32"];
        auto pso = makePipeline(device, fn, &error, false);
        if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128) {
            NSLog(@"flash_f32 unavailable: %@", error.localizedDescription ?: @"incompatible pipeline");
            return nil;
        }
        count(1);
        return pso;
    }();
    return pipeline;
}

// flash_f32 for a plan: the stock pipeline, or with `source` one compiled from it once per process; null
// without TENSIL_PREFILL_ATTN=flash.
extern "C" void *tensil_metal_flash_f32(const char *source) {
    @autoreleasepool {
        if (!source || !flashF32Pipeline()) return (__bridge void *)flashF32Pipeline();
        static const id<MTLComputePipelineState> pipeline = [&]() -> id<MTLComputePipelineState> {
            auto device = sharedDevice();
            auto options = [MTLCompileOptions new];
            if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
            else options.fastMathEnabled = NO;
            NSError *error = nil;
            auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
            auto fn = [lib newFunctionWithName:@"flash_f32"];
            auto pso = makePipeline(device, fn, &error, true);
            if (!pso || pso.threadExecutionWidth != 32 || pso.maxTotalThreadsPerThreadgroup < 128) {
                NSLog(@"generated flash_f32 unavailable: %@", error.localizedDescription ?: @"incompatible pipeline");
                return nil;
            }
            count(1);
            return pso;
        }();
        return (__bridge void *)pipeline;
    }
}

static bool encodeFlashF32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline, const Prefill &p,
                           uint32_t queries, uint32_t keys, const Slots &slots, uint32_t out) {
    if (!pipeline || queries < 32 || keys < queries) return false;
    const uint32_t heads = p.heads*p.groups;
    const FlashShape s{queries, keys, heads, p.heads, heads*128, p.heads*128, p.scale};
    id<MTLBuffer> buffers[] = {slots[p.q], slots[p.k], slots[p.v], slots[out]};
    const size_t counts[] = {size_t(queries)*s.qStride, size_t(keys)*s.kvStride, size_t(keys)*s.kvStride, size_t(queries)*s.qStride};
    for (unsigned i = 0; i < 4; ++i)
        if (buffers[i].length/sizeof(float) < counts[i]) return false;
    dispatchBf16Attention(enc, pipeline, buffers[0], buffers[1], buffers[2], buffers[3], s);
    ++flashF32Runs;
    return true;
}

static std::atomic_uint attnF32Runs;

// True when `pipeline` runs 32-wide simdgroups in threadgroups of 128, as encodeAttnF32 dispatches it, and
// matches a host FP64 causal attention on 2 query heads sharing a key head, 32 queries after 21 cached
// keys, so the last 16-key block holds five keys and most rows' masks end partway through a block.
extern "C" bool tensil_metal_check_attn_f32(void *pipeline) {
    @autoreleasepool {
        auto p = (__bridge id<MTLComputePipelineState>)pipeline;
        if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128) return false;
        const unsigned Q = 32, K = 53, H = 2, D = 128;
        auto device = p.device;
        auto shared = [&](size_t n) { return [device newBufferWithLength:n*4 options:MTLResourceStorageModeShared]; };
        id<MTLBuffer> q = shared(Q*H*D), k = shared(K*D), v = shared(K*D), y = shared(Q*H*D);
        if (!q || !k || !v || !y) return false;
        auto qs = static_cast<float *>(q.contents), ks = static_cast<float *>(k.contents), vs = static_cast<float *>(v.contents);
        for (unsigned i = 0; i < Q*H*D; ++i) qs[i] = std::sin(0.37f*i + 0.1f);
        for (unsigned i = 0; i < K*D; ++i) ks[i] = std::cos(0.53f*i) * (1.f + i%3);
        for (unsigned i = 0; i < K*D; ++i) vs[i] = std::sin(0.71f*i + 0.3f) * 2;
        const float scale = 0.0883883476f;
        uint32_t bits;
        std::memcpy(&bits, &scale, 4);
        const uint32_t s[] = {Q, K, H, 1, K - Q, bits, 0, 0};
        auto cb = [[device newCommandQueue] commandBuffer];
        auto enc = [cb computeCommandEncoder];
        bindPipeline(enc, p);
        id<MTLBuffer> buffers[] = {q, k, v, y};
        for (unsigned i = 0; i < 4; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
        [enc setBytes:s length:sizeof(s) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(H,Q/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        auto ys = static_cast<const float *>(y.contents);
        for (unsigned h = 0; h < H; ++h) for (unsigned r = 0; r < Q; ++r) {
            const unsigned last = K - Q + r;
            double score[K], peak = -INFINITY, sum = 0;
            for (unsigned t = 0; t <= last; ++t) {
                double dot = 0;
                for (unsigned d = 0; d < D; ++d) dot += double(qs[(r*H + h)*D + d])*ks[t*D + d];
                score[t] = dot*scale;
                peak = std::max(peak, score[t]);
            }
            for (unsigned t = 0; t <= last; ++t) sum += score[t] = std::exp(score[t] - peak);
            for (unsigned d = 0; d < D; ++d) {
                double want = 0, size = 0;
                for (unsigned t = 0; t <= last; ++t) {
                    want += score[t]/sum*vs[t*D + d];
                    size += std::abs(score[t]/sum*vs[t*D + d]);
                }
                if (!(std::abs(ys[(r*H + h)*D + d] - want) <= 1e-5*size + 1e-6)) return false;
            }
        }
        return true;
    }
}

// The generated attn_f32 for 32-row multiples of FP32 causal prefill with 128-wide heads.
static bool encodeAttnF32(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pipeline, const Prefill &p,
                          uint32_t queries, uint32_t keys, const Slots &slots, uint32_t out) {
    if (!pipeline || queries < 32 || queries % 32 || keys < queries) return false;
    const uint32_t heads = p.heads*p.groups;
    uint32_t bits;
    std::memcpy(&bits, &p.scale, 4);
    const uint32_t s[] = {queries, keys, heads, p.heads, keys - queries, bits, 0, 0};
    id<MTLBuffer> buffers[] = {slots[p.q], slots[p.k], slots[p.v], slots[out]};
    const size_t counts[] = {size_t(queries)*heads*128, size_t(keys)*p.heads*128, size_t(keys)*p.heads*128, size_t(queries)*heads*128};
    for (unsigned i = 0; i < 4; ++i)
        if (buffers[i].length/sizeof(float) < counts[i]) return false;
    bindPipeline(enc, pipeline);
    for (unsigned i = 0; i < 4; ++i) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:s length:sizeof(s) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(heads,queries/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    ++attnF32Runs;
    return true;
}

// Cached pipelines outlive a route reset, so their prepare failures must too.
static std::mutex fallbackLock;
static NSMutableDictionary<NSString *, NSNumber *> *implementationFallbacks;

extern "C" void tensil_metal_note_fallback(const char *entry) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(fallbackLock);
        if (!implementationFallbacks) implementationFallbacks = [NSMutableDictionary dictionary];
        NSString *name = @(entry);
        implementationFallbacks[name] = @(implementationFallbacks[name].unsignedLongLongValue + 1);
    }
}

// JSON receipt of the BF16 route since the last reset; returns its length, writing at most cap bytes.
extern "C" size_t tensil_metal_route(char *out, size_t cap, bool reset) {
    @autoreleasepool {
        auto device = sharedDevice();
        NSMutableArray *families = [NSMutableArray array];
        if (device) {
        for (NSInteger f = MTLGPUFamilyApple1; f <= MTLGPUFamilyApple1 + 9; ++f)
            if ([device supportsFamily:MTLGPUFamily(f)]) [families addObject:[NSString stringWithFormat:@"Apple%ld", long(f - MTLGPUFamilyApple1 + 1)]];
        if ([device supportsFamily:MTLGPUFamilyMetal3]) [families addObject:@"Metal3"];
        }
        id metal4 = NSNull.null;
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) if (device) metal4 = @([device supportsFamily:MTLGPUFamilyMetal4]);
#endif
        NSArray *checkNames = @[@"not_run", @"passed", @"failed", @"unavailable"];
        NSMutableArray *gemms = [NSMutableArray array];
        for (unsigned i = 0; i < 16; ++i) {
            const uint64_t key = reset ? gemmShapes[i].exchange(0) : gemmShapes[i].load();
            const unsigned dispatches = reset ? gemmCounts[i].exchange(0) : gemmCounts[i].load();
            if (key) [gemms addObject:@{@"rows": @(uint32_t(key >> 36) & 0xffffff), @"k": @(uint32_t(key >> 18) & 0x3ffff),
                                         @"n": @(uint32_t(key) & 0x3ffff), @"swiglu": @(bool(key >> 61 & 1)),
                                         @"split_k": @(bool(key >> 60 & 1)), @"dispatches": @(dispatches)}];
        }
        const char *path = gemmPath.load();
        // Buffers and pipelines created since the last reset, where a warm timed call creates none,
        // and command buffers and encoders.
        static unsigned seen[4];
        static std::mutex seenLock;
        unsigned created[4];
        {
            std::lock_guard<std::mutex> lock(seenLock);
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned now = resources[i].load();
                created[i] = now - seen[i];
                if (reset) seen[i] = now;
            }
        }
        const unsigned splitCount = reset ? splitRuns.exchange(0) : splitRuns.load();
        const unsigned vectorCount = reset ? vectorRuns.exchange(0) : vectorRuns.load();
        const unsigned unsplitCount = reset ? unsplitRuns.exchange(0) : unsplitRuns.load();
        NSMutableArray *attn = [NSMutableArray array];
        if (splitCount) [attn addObject:@"split"];
        if (vectorCount) [attn addObject:@"decode_vector"];
        if (unsplitCount) [attn addObject:@"unsplit"];
        const unsigned rmsSingle = reset ? rmsSingleRuns.exchange(0) : rmsSingleRuns.load();
        const unsigned rmsStaged = reset ? rmsStagedRuns.exchange(0) : rmsStagedRuns.load();
        NSString *rms = rmsSingle && rmsStaged ? @"rms_single+rms_single_staged" : rmsSingle ? @"rms_single" : rmsStaged ? @"rms_single_staged" : nil;
        NSMutableDictionary *mlpRuns = [NSMutableDictionary dictionary];
        NSMutableArray *mlp = [NSMutableArray array];
        for (unsigned k = 0; k < MlpKernels; ++k) {
            const unsigned runs = reset ? mlpKernelRuns[k].exchange(0) : mlpKernelRuns[k].load();
            mlpRuns[@(mlpKernelNames[k])] = @(runs);
            if (runs) [mlp addObject:@(mlpKernelNames[k])];
        }
        const unsigned scan1 = reset ? prefillScanRuns[0].exchange(0) : prefillScanRuns[0].load();
        const unsigned scan4 = reset ? prefillScanRuns[1].exchange(0) : prefillScanRuns[1].load();
        NSString *scan = scan1 && scan4 ? @"scan1+scan4" : scan1 ? @"scan1" : scan4 ? @"scan4" : nil;
        const unsigned cores = tensil_metal_gpu_cores();
        NSMutableDictionary *route = [@{
            @"device": device ? device.name : NSNull.null,
            @"gpu_cores": cores ? @(cores) : NSNull.null,
            @"gpu_families": families,
            @"metal4": metal4,
            @"m2_prefill": @[@"off", @"pending", @"stock", @"default"][MIN(tensil_metal_m2_prefill_state(), 3u)],
            @"gemm_path": path ? @(path) : NSNull.null,
            @"self_checks": @{@"gemm_simdgroup": checkNames[gemmChecks[0].load()], @"gemm_mpp": checkNames[gemmChecks[1].load()],
                              @"flash_bf16": checkNames[attentionCheck.load()], @"rms_gain_bf16": checkNames[rmsCheck.load()],
                              @"fp16x2": checkNames[fp16x2Check.load()],
                              @"strict_swiglu": @[@"not_run", @"available", @"unavailable"][strictSwiGluState.load()],
                              @"fp16x2_subnormal_half": @[@"not_run", @"kept", @"flushed"][fp16x2Subnormal.load()]},
            @"gemms": gemms,
            @"metal_buffers_created": @(created[0]),
            @"metal_pipelines_compiled": @(created[1]),
            @"metal_command_buffers": @(created[2]),
            @"metal_encoders": @(created[3]),
            @"gemm_shapes_overflow": @(reset ? gemmOverflow.exchange(false) : gemmOverflow.load()),
            @"generated_mpp_below_os_floor": @(!tensil_metal_generated_mpp_allowed()),
            @"flash_bf16_dispatches": @(reset ? flashRuns.exchange(0) : flashRuns.load()),
            @"flash_bf16_declined": @(reset ? flashSkips.exchange(0) : flashSkips.load()),
            @"flash_f32_dispatches": @(reset ? flashF32Runs.exchange(0) : flashF32Runs.load()),
            @"attn_f32_dispatches": @(reset ? attnF32Runs.exchange(0) : attnF32Runs.load()),
            @"rms_gain_bf16_dispatches": @(reset ? rmsRuns.exchange(0) : rmsRuns.load()),
            @"rms_ordered_dispatches": @(reset ? rmsOrderedRuns.exchange(0) : rmsOrderedRuns.load()),
            @"generated_rms_dispatches": @(reset ? rmsGeneratedRuns.exchange(0) : rmsGeneratedRuns.load()),
            @"post_qkv_dispatches": @(reset ? postQkvRuns.exchange(0) : postQkvRuns.load()),
            @"fused_qkv_dispatches": @(reset ? fusedQkvRuns.exchange(0) : fusedQkvRuns.load()),
            @"fp16x2_fallbacks": @(fp16x2FallbackRuns(reset)),
            @"fp32_projections": @(reset ? fp32Projections.exchange(0) : fp32Projections.load()),
            @"decode_mma_dispatches": @0,
            @"decode_gemv_tile": @(decodeGemv() == DecodeGemv::Tile),
            @"decode_gemv_dispatches": @(reset ? decodeGemvRuns.exchange(0) : decodeGemvRuns.load()),
            @"decode_wide4_dispatches": @(reset ? decodeWideRuns.exchange(0) : decodeWideRuns.load()),
            @"decode_gemv_bypasses": @(reset ? decodeBypassRuns.exchange(0) : decodeBypassRuns.load()),
            @"decode_gemv_prepare_failures": @(reset ? decodeGemvFailures.exchange(0) : decodeGemvFailures.load()),
            @"decode_split_dispatches": @(splitCount+vectorCount),
            @"decode_attn_dispatches": @{@"split": @(splitCount), @"decode_vector": @(vectorCount), @"unsplit": @(unsplitCount)},
            @"decode_attn_fn": attn.count ? [attn componentsJoinedByString:@"+"] : NSNull.null,
            @"decode_split_unavailable": @(splitFailed.load()),
            @"decode_rms_fn": rms ?: NSNull.null,
            @"decode_rms_dispatches": @{@"rms_single": @(rmsSingle), @"rms_single_staged": @(rmsStaged)},
            @"prefill_mlp_fn": mlp.count ? [mlp componentsJoinedByString:@"+"] : NSNull.null,
            @"prefill_mlp_dispatches": mlpRuns,
            @"p512_limbs_generated_dispatches": @(reset ? generatedLimbRuns.exchange(0) : generatedLimbRuns.load()),
            @"prefill_scan": scan ?: NSNull.null,
            @"prefill_scan_dispatches": @{@"scan1": @(scan1), @"scan4": @(scan4)},
            @"v_tag_dispatches": @{@"post_vtags": @(reset ? vTagRuns[0][0].exchange(0) : vTagRuns[0][0].load()),
                                   @"post_vtags_generated": @(reset ? vTagRuns[0][1].exchange(0) : vTagRuns[0][1].load()),
                                   @"prefill8_vtags": @(reset ? vTagRuns[1][0].exchange(0) : vTagRuns[1][0].load()),
                                   @"prefill8_vtags_generated": @(reset ? vTagRuns[1][1].exchange(0) : vTagRuns[1][1].load())},
            @"prefill8_variant": !scan ? NSNull.null : prefillReg ? @"reg" : @"base",
            @"qkv_p32_tile_dispatches": @(reset ? qkvTileRuns.exchange(0) : qkvTileRuns.load()),
            @"joined_projection_dispatches": @(reset ? joinedRuns.exchange(0) : joinedRuns.load()),
            @"rope_qkv_dispatches": @(reset ? ropeQkvRuns.exchange(0) : ropeQkvRuns.load()),
            @"residual_projection_dispatches": @(reset ? residualRuns.exchange(0) : residualRuns.load()),
            @"fp32_splitk_dispatches": @(reset ? splitkRuns.exchange(0) : splitkRuns.load()),
            @"residual_gemv_dispatches": @(reset ? residualGemvRuns.exchange(0) : residualGemvRuns.load()),
            @"bf16_scratch_writes": @(reset ? scratchWrites.exchange(0) : scratchWrites.load()),
            @"bf16_scratch_reads": @(reset ? scratchReads.exchange(0) : scratchReads.load()),
        } mutableCopy];
        {
            std::lock_guard<std::mutex> lock(fallbackLock);
            route[@"implementation_fallbacks"] = [implementationFallbacks copy] ?: @{};
        }
        NSMutableDictionary *counts = [NSMutableDictionary dictionary];
        {
            std::lock_guard lock(implementationLock);
            for (NSString *key in implementations) {
                auto pair = implementations[key];
                auto read = [reset](TensilDispatchCount *counter) {
                    return reset ? counter->runs.exchange(0) : counter->runs.load();
                };
                auto stock = read(pair[0]), generated = read(pair[1]);
                if (stock || generated) counts[[@"kernel:" stringByAppendingString:key]] = @[@(stock), @(generated)];
            }
        }
        route[@"implementations"] = counts;
        route[@"missing_implementation"] = @(missingImplementation.load());
        // Only under the switch, so receipts without it keep their fields.
        if (tileBands()) {
            route[@"tile_bands"] = @(tileBands());
            route[@"tile_bands_dispatches"] = @(reset ? bandedTileRuns.exchange(0) : bandedTileRuns.load());
        }
        if (tensil_metal_prefill_32_only())
            route[@"rms_lanes32_dispatches"] = @(reset ? rmsLanes32Runs.exchange(0) : rmsLanes32Runs.load());
        if (wideDecodeGemv()) {
            NSMutableDictionary *plain = [NSMutableDictionary dictionary], *wide = [NSMutableDictionary dictionary];
            NSMutableDictionary *quartet = [NSMutableDictionary dictionary];
            for (auto &shape : gemvShapes) {
                NSString *key = [NSString stringWithFormat:@"%ux%u", shape.inputs, shape.width];
                plain[key] = @(reset ? shape.plain.exchange(0) : shape.plain.load());
                wide[key] = @(reset ? shape.wide.exchange(0) : shape.wide.load());
                quartet[key] = @(reset ? shape.quartet.exchange(0) : shape.quartet.load());
            }
            route[@"decode_gemv_shapes"] = @{@"plain": plain, @"wide4": wide, @"quartet": quartet,
                @"quartet_k": @(reset ? quartetKeyRuns.exchange(0) : quartetKeyRuns.load()),
                @"quartet_v": @(reset ? quartetValueRuns.exchange(0) : quartetValueRuns.load()),
                @"fused_k": @(reset ? fusedKeyRuns.exchange(0) : fusedKeyRuns.load()),
                @"fused_v": @(reset ? fusedValueRuns.exchange(0) : fusedValueRuns.load())};
        }
        // Only under TENSIL_P32_SPLITK, so a timed arm without them is not the split.
        if (const char *parts = std::getenv("TENSIL_P32_SPLITK")) {
            route[@"p32_splitk_parts"] = @(atoi(parts));
            route[@"p32_splitk_dispatches"] = @(reset ? p32SplitRuns.exchange(0) : p32SplitRuns.load());
            route[@"p32_splitk_fused_adds"] = @(reset ? p32SplitAdds.exchange(0) : p32SplitAdds.load());
        }
        NSData *json = [NSJSONSerialization dataWithJSONObject:route options:NSJSONWritingSortedKeys error:nil];
        std::memcpy(out, json.bytes, std::min<size_t>(cap, json.length));
        return json.length;
    }
}

static bool encodeBf16Rms(id<MTLComputeCommandEncoder> enc, const Bf16Stages &b, const ScanPlan *plan, uint32_t rows,
                          id<MTLBuffer> src, id<MTLBuffer> gain, id<MTLBuffer> dst, bool narrow) {
    const uint32_t width = plan->dims[0];
    if (!plan->norm || plan->dims[2] != 0 || plan->dims[1] != width || width%4 || gain == dst ||
        src.length < size_t(rows)*width*4 || dst.length < size_t(rows)*width*4 || gain.length < width*4) return false;
    ++rmsRuns;
    bindPipeline(enc, (__bridge id<MTLComputePipelineState>)(narrow ? b.rmsOut : b.rms));
    [enc setBuffer:src offset:0 atIndex:0];
    [enc setBuffer:dst offset:0 atIndex:1];
    [enc setBytes:plan->dims length:sizeof(plan->dims) atIndex:2];
    [enc setBuffer:gain offset:0 atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    return true;
}
