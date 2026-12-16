// BF16-input, FP32-accumulate prefill projections for WorkingPrecision::Bf16Inputs.
// Activations are FP32 in memory and round to nearest-even BF16 as tiles load, except
// values only these GEMMs read, which are stored already rounded.
// TENSIL_NAX uses Metal Performance Primitives matmul2d fragments loaded straight
// from device memory, as in MLX's steel NAX GEMM; otherwise a steel-style
// threadgroup-staged simdgroup_matrix tile runs on Apple7 and later.
static NSString *const bf16GemmShader = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if TENSIL_NAX
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;
// With TENSIL_MULTI one dispatch runs up to three projections of the same input: the first
// seg.x column tiles use w and y, the next seg.y use wb and yb (seg.z outputs), the rest wc
// and yc (seg.w outputs).
#if TENSIL_MULTI
#define TENSIL_SELECT \
    if (group.x >= seg.x) { \
        group.x -= seg.x; \
        if (group.x >= seg.y) { group.x -= seg.y; w = wc; y = yc; N = seg.w; } \
        else { w = wb; y = yb; N = seg.z; } \
    }
#else
#define TENSIL_SELECT
#endif
// With TENSIL_RESIDUAL the epilogue adds r, which has the output's shape, in FP32.
#if TENSIL_RESIDUAL
#define TENSIL_R r
#else
#define TENSIL_R nullptr
#endif
// With TENSIL_XB, x holds BF16 values, and a SwiGLU output is written as BF16.
#if TENSIL_XB
#define TENSIL_X ushort
#else
#define TENSIL_X float
#endif
#if TENSIL_XB && TENSIL_SWIGLU
#define TENSIL_Y ushort
#else
#define TENSIL_Y float
#endif

inline ushort round_bf16(float v) {
    uint u = as_type<uint>(v);
    return isnan(v) ? ushort((u >> 16) | 0x40u) : ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16_value(ushort u) { return as_type<float>(uint(u) << 16); }
inline void put(device float *p, float2 v) { *reinterpret_cast<device float2 *>(p) = v; }
inline void put(device ushort *p, float2 v) { *reinterpret_cast<device ushort2 *>(p) = ushort2(round_bf16(v.x), round_bf16(v.y)); }
inline void put(device float *p, float4 v) { *reinterpret_cast<device float4 *>(p) = v; }
inline void put(device ushort *p, float4 v) {
    *reinterpret_cast<device ushort4 *>(p) = ushort4(round_bf16(v.x), round_bf16(v.y), round_bf16(v.z), round_bf16(v.w));
}

kernel void copy4(device const float4 *src [[buffer(0)]], device float4 *dst [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
}

float exp_tail(float x, float scale) {
    float scaled = exp(x+88.722839111673f)*abs(scale);
    if (scaled >= 4.f) return copysign((scaled*0x1p-64f)*0x1p-64f,scale);
    return as_type<float>((as_type<uint>(scale)&0x80000000u) | uint(rint(scaled*0x1p21f)));
}
float sigmoid(float x) {
    if (x < -80.f) return exp_tail(x,1.f);
    float e = exp(-abs(x));
    return (x < 0.f ? e : 1.f)/(1.f+e);
}
inline float silu_mul(float g, float u) {
    float s = (g < -80.f && isfinite(g)) ? exp_tail(g,g) : g*sigmoid(g);
    return s*u;
}

#if TENSIL_NAX
constant constexpr short TM = TENSIL_TM, TN = TENSIL_TN;

inline void mma(thread float (&c0)[8], thread float (&c1)[8], thread const bfloat (&a)[8],
                thread const bfloat (&b0)[8], thread const bfloat (&b1)[8]) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto cc = op.template get_destination_cooperative_tensor<decltype(ca), decltype(cb), float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ca[i] = a[i]; cb[i] = b0[i]; cb[8+i] = b1[i]; cc[i] = c0[i]; cc[8+i] = c1[i];
    }
    op.run(ca, cb, cc);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) { c0[i] = cc[i]; c1[i] = cc[8+i]; }
}

inline void load_w(thread bfloat (&b)[TN][8], device const bfloat *const (&w)[TN][2], uint k) {
    #pragma clang loop unroll(full)
    for (short n = 0; n < TN; ++n)
        #pragma clang loop unroll(full)
        for (short i = 0; i < 2; ++i) {
            bfloat4 v = *reinterpret_cast<device const bfloat4 *>(w[n][i] + k);
            for (short j = 0; j < 4; ++j) b[n][4*i+j] = v[j];
        }
}

#if TENSIL_SPLIT
inline void reduce_split(thread float (&acc)[TM][TN][8], threadgroup float (&partial)[3][TM*TN*8][32],
                         ushort sg, ushort lane) {
    if (sg)
        #pragma clang loop unroll(full)
        for (short i = 0; i < TM*TN*8; ++i) partial[sg-1][i][lane] = acc[i/(TN*8)][i/8%TN][i%8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg)
        #pragma clang loop unroll(full)
        for (short i = 0; i < TM*TN*8; ++i)
            acc[i/(TN*8)][i/8%TN][i%8] += (partial[0][i][lane] + partial[1][i][lane]) + partial[2][i][lane];
}

#endif
// Each simdgroup owns a 16*TM x 16*TN output tile; four simdgroups form the threadgroup tile.
// With TENSIL_SPLIT the four simdgroups share one tile and each sums a quarter of K, which
// keeps short calls from running a few long serial K loops.
kernel void gemm_bf16(device const TENSIL_X *x [[buffer(0)]], device const bfloat *w [[buffer(2)]],
                      device TENSIL_Y *y [[buffer(3)]], constant uint4 &d [[buffer(4)]],
#if TENSIL_SWIGLU
                      device const bfloat *w2 [[buffer(5)]],
#endif
#if TENSIL_MULTI
                      device const bfloat *wb [[buffer(6)]], device const bfloat *wc [[buffer(7)]],
                      device float *yb [[buffer(8)]], device float *yc [[buffer(9)]], constant uint4 &seg [[buffer(10)]],
#endif
#if TENSIL_RESIDUAL
                      device const float *r [[buffer(11)]],
#endif
                      uint2 group [[threadgroup_position_in_grid]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint M = d.x, K = d.y;
    uint N = d.z;
    TENSIL_SELECT
    const ushort q = lane >> 2;
    const ushort fr = (q & 4) | ((lane >> 1) & 3), fc = ((q & 2) | (lane & 1)) * 4;
#if TENSIL_SPLIT
    const uint row0 = group.y*(16*TM) + fr, col0 = group.x*(16*TN) + fc;
    const uint kbegin = sg*(K/4), kend = kbegin + K/4;
#else
    const uint row0 = group.y*(32*TM) + (sg >> 1)*(16*TM) + fr;
    const uint col0 = group.x*(32*TN) + (sg & 1)*(16*TN) + fc;
    const uint kbegin = 0, kend = K;
#endif
    float acc[TM][TN][8];
#if TENSIL_SWIGLU
    float acc2[TM][TN][8];
    device const bfloat *wr2[TN][2];
#endif
    device const TENSIL_X *xr[TM][2];
    device const bfloat *wr[TN][2];
    bool live[TM][2];
    #pragma clang loop unroll(full)
    for (short m = 0; m < TM; ++m)
        for (short i = 0; i < 2; ++i) {
            uint r = row0 + 16*m + 8*i;
            live[m][i] = r < M;
            xr[m][i] = x + min(r, M-1)*K + fc;
            for (short n = 0; n < TN; ++n) for (short e = 0; e < 8; ++e) {
                acc[m][n][e] = 0.f;
#if TENSIL_SWIGLU
                acc2[m][n][e] = 0.f;
#endif
            }
        }
    #pragma clang loop unroll(full)
    for (short n = 0; n < TN; ++n)
        for (short i = 0; i < 2; ++i) {
            uint c = col0 - fc + 16*n + fr + 8*i;
            wr[n][i] = w + c*K + fc;
#if TENSIL_SWIGLU
            wr2[n][i] = w2 + c*K + fc;
#endif
        }
    for (uint k = kbegin; k < kend; k += 16) {
        bfloat a[TM][8], b[TN][8];
        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m)
            #pragma clang loop unroll(full)
            for (short i = 0; i < 2; ++i) {
#if TENSIL_XB
                const bfloat4 v = live[m][i] ? *reinterpret_cast<device const bfloat4 *>(xr[m][i] + k) : bfloat4(bfloat(0.f));
                for (short j = 0; j < 4; ++j) a[m][4*i+j] = v[j];
#else
                float4 v = live[m][i] ? *reinterpret_cast<device const float4 *>(xr[m][i] + k) : float4(0.f);
                for (short j = 0; j < 4; ++j) a[m][4*i+j] = bfloat(v[j]);
#endif
            }
        load_w(b, wr, k);
        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m)
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; n += 2) mma(acc[m][n], acc[m][n+1], a[m], b[n], b[n+1]);
#if TENSIL_SWIGLU
        load_w(b, wr2, k);
        #pragma clang loop unroll(full)
        for (short m = 0; m < TM; ++m)
            #pragma clang loop unroll(full)
            for (short n = 0; n < TN; n += 2) mma(acc2[m][n], acc2[m][n+1], a[m], b[n], b[n+1]);
#endif
    }
#if TENSIL_SPLIT
    threadgroup float partial[3][TM*TN*8][32];
    reduce_split(acc, partial, sg, lane);
#if TENSIL_SWIGLU
    threadgroup_barrier(mem_flags::mem_threadgroup);
    reduce_split(acc2, partial, sg, lane);
#endif
    if (sg) return;
#endif
    #pragma clang loop unroll(full)
    for (short m = 0; m < TM; ++m)
        for (short i = 0; i < 2; ++i) {
            if (!live[m][i]) continue;
            device TENSIL_Y *out = y + (row0 + 16*m + 8*i)*N + col0;
            for (short n = 0; n < TN; ++n) {
                float4 v;
                for (short j = 0; j < 4; ++j) {
#if TENSIL_SWIGLU
                    v[j] = silu_mul(acc[m][n][4*i+j], acc2[m][n][4*i+j]);
#else
                    v[j] = acc[m][n][4*i+j];
#endif
                }
#if TENSIL_RESIDUAL
                v += *reinterpret_cast<device const float4 *>(r + (out - y) + 16*n);
#endif
                put(out + 16*n, v);
            }
        }
}
#else
// Steel's simdgroup GEMM for (BM, BN, BK) = (64, 64, 16) with 2 x 2 simdgroups: BF16 tiles
// padded by 8 elements, 16-byte loads from device straight to threadgroup memory, one
// buffer with two barriers per K step, and per-lane 8x8 fragments whose simdgroup tiles
// interleave at a 16-element stride. X rounds to BF16 as it loads.
constant constexpr uint BM = 64, BN = 64, BK = 16, LDS = BK + 8;

inline uint pack_bf16(float lo, float hi) { return uint(round_bf16(lo)) | (uint(round_bf16(hi)) << 16); }

inline uint4 load_x(device const float *x, uint row, uint M, uint K, uint k) {
    if (row >= M) return uint4(0);
    device const float4 *p = reinterpret_cast<device const float4 *>(x + row*K + k);
    float4 a = p[0], b = p[1];
    return uint4(pack_bf16(a.x, a.y), pack_bf16(a.z, a.w), pack_bf16(b.x, b.y), pack_bf16(b.z, b.w));
}

inline uint4 load_x(device const ushort *x, uint row, uint M, uint K, uint k) {
    return row < M ? *reinterpret_cast<device const uint4 *>(x + row*K + k) : uint4(0);
}

inline uint4 load_w(device const ushort *w, uint col, uint K, uint k) {
    return *reinterpret_cast<device const uint4 *>(w + col*K + k);
}

inline void store8(threadgroup ushort *dst, uint4 v) { *reinterpret_cast<threadgroup uint4 *>(dst) = v; }

// C[i][j] += A[i] * B[j] over BK for one simdgroup tile of TMxTN fragments spaced by STRIDE,
// from tiles with row pitch LD.
template <uint TM, uint TN, uint STRIDE, uint LD = LDS>
inline void tile_mma(thread simdgroup_float8x8 (&c)[TM][TN], const threadgroup ushort *as, const threadgroup ushort *bs,
                     ushort sm, ushort sn) {
    #pragma clang loop unroll(full)
    for (uint kk = 0; kk < BK; kk += 8) {
        simdgroup_float8x8 a[TM], b[TN];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < TM; ++i) {
            const threadgroup ushort *p = as + (STRIDE*i + sm)*LD + kk + sn;
            a[i].thread_elements()[0] = bf16_value(p[0]);
            a[i].thread_elements()[1] = bf16_value(p[1]);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < TN; ++j) {
            const threadgroup ushort *p = bs + (STRIDE*j + sn)*LD + kk + sm;
            b[j].thread_elements()[0] = bf16_value(p[0]);
            b[j].thread_elements()[1] = bf16_value(p[LD]);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < TM; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < TN; ++j) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
    }
}

template <uint TM, uint TN, uint STRIDE, typename Y>
inline void store_tile(device Y *y, device const float *r, uint M, uint N, uint row, uint col,
                       thread simdgroup_float8x8 (&c)[TM][TN], thread simdgroup_float8x8 (&c2)[TM][TN]) {
    #pragma clang loop unroll(full)
    for (uint i = 0; i < TM; ++i) {
        if (row + STRIDE*i >= M) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < TN; ++j) {
            float2 v(c[i][j].thread_elements()[0], c[i][j].thread_elements()[1]);
#if TENSIL_SWIGLU
            v = float2(silu_mul(v.x, c2[i][j].thread_elements()[0]), silu_mul(v.y, c2[i][j].thread_elements()[1]));
#endif
            const uint at = (row + STRIDE*i)*N + col + STRIDE*j;
#if TENSIL_RESIDUAL
            v += *reinterpret_cast<device const float2 *>(r + at);
#endif
            put(y + at, v);
        }
    }
}

// Adds simdgroups 1-3's tiles into simdgroup 0's, in a fixed order.
inline void reduce_split(thread simdgroup_float8x8 (&acc)[4][4], threadgroup float *partial, ushort sg, ushort lane) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg)
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i) partial[((sg-1)*32 + i)*32 + lane] = acc[i/8][i/2%4].thread_elements()[i%2];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg)
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 32; ++i)
            acc[i/8][i/2%4].thread_elements()[i%2] +=
                (partial[i*32 + lane] + partial[(32 + i)*32 + lane]) + partial[(64 + i)*32 + lane];
}

kernel void gemm_bf16(device const TENSIL_X *x [[buffer(0)]], device const ushort *w [[buffer(2)]],
                      device TENSIL_Y *y [[buffer(3)]], constant uint4 &d [[buffer(4)]],
#if TENSIL_SWIGLU
                      device const ushort *w2 [[buffer(5)]],
#endif
#if TENSIL_MULTI
                      device const ushort *wb [[buffer(6)]], device const ushort *wc [[buffer(7)]],
                      device float *yb [[buffer(8)]], device float *yc [[buffer(9)]], constant uint4 &seg [[buffer(10)]],
#endif
#if TENSIL_RESIDUAL
                      device const float *r [[buffer(11)]],
#endif
                      uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint M = d.x, K = d.y;
    uint N = d.z;
    TENSIL_SELECT
    const ushort qid = lane / 4;
    const ushort sm = (qid & 4) + ((lane / 2) % 4), sn = (qid & 2) * 2 + (lane % 2) * 2;
#if TENSIL_SPLIT
    // A 32 x 32 tile stages 64-wide K slabs cooperatively; each simdgroup multiplies one
    // 16-wide quarter of every slab, and the four partial tiles are summed at the end.
    constexpr uint T = 4, SK = 64, LDK = SK + 8;
    threadgroup uint mem[3*32*LDK/2];
    threadgroup ushort *as = reinterpret_cast<threadgroup ushort *>(mem), *bs = as + 32*LDK;
    const uint row = group.y*32, col = group.x*32;
    simdgroup_float8x8 c[T][T], c2[T][T];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < T; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < T; ++j) c[i][j] = c2[i][j] = simdgroup_float8x8(0.f);
    for (uint k = 0; k < K; k += SK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint h = 0; h < 2; ++h) {
            const uint r = tid/8 + 16*h, v = 8*(tid%8);
            store8(as + r*LDK + v, load_x(x, row + r, M, K, k + v));
            store8(bs + r*LDK + v, load_w(w, col + r, K, k + v));
#if TENSIL_SWIGLU
            store8(bs + 32*LDK + r*LDK + v, load_w(w2, col + r, K, k + v));
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile_mma<T, T, 8, LDK>(c, as + 16*sg, bs + 16*sg, sm, sn);
#if TENSIL_SWIGLU
        tile_mma<T, T, 8, LDK>(c2, as + 16*sg, bs + 32*LDK + 16*sg, sm, sn);
#endif
    }
    threadgroup float *partial = reinterpret_cast<threadgroup float *>(mem);
    reduce_split(c, partial, sg, lane);
#if TENSIL_SWIGLU
    reduce_split(c2, partial, sg, lane);
#endif
    if (sg) return;
    store_tile<T, T, 8>(y, TENSIL_R, M, N, row + sm, col + sn, c, c2);
#else
    constexpr uint T = 4;
    threadgroup ushort as[BM*LDS], bs[BN*LDS];
    const uint tm = 8*(sg/2), tn = 8*(sg%2);
    const uint bi = tid/2, bj = 8*(tid%2);
#if TENSIL_SWIGLU
    // The B tile stacks 32 gate rows over the same 32 up rows, so each simdgroup's fragment
    // columns j and j + 2 hold the gate and up sums of one output and the tile keeps the
    // plain kernel's 16 accumulators. Output tiles are 32 wide.
    const uint row = group.y*BM, col = group.x*(BN/2);
    device const ushort *wt = bi < BN/2 ? w : w2 - BN/2*K;
#else
    const uint row = group.y*BM, col = group.x*BN;
    device const ushort *wt = w;
#endif
    simdgroup_float8x8 c[T][T];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < T; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < T; ++j) c[i][j] = simdgroup_float8x8(0.f);
    for (uint k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        store8(as + bi*LDS + bj, load_x(x, row + bi, M, K, k + bj));
        store8(bs + bi*LDS + bj, load_w(wt, col + bi, K, k + bj));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tile_mma<T, T, 16>(c, as + tm*LDS, bs + tn*LDS, sm, sn);
    }
#if TENSIL_SWIGLU
    #pragma clang loop unroll(full)
    for (uint i = 0; i < T; ++i) {
        const uint r = row + tm + sm + 16*i;
        if (r >= M) continue;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            const thread auto &g = c[i][j].thread_elements(), &u = c[i][j+2].thread_elements();
            put(y + r*N + col + tn + sn + 16*j, float2(silu_mul(g[0], u[0]), silu_mul(g[1], u[1])));
        }
    }
#else
    store_tile<T, T, 16>(y, TENSIL_R, M, N, row + tm + sm, col + tn + sn, c, c);
#endif
#endif
}
#endif
)";

struct Bf16Gemm {
    id<MTLComputePipelineState> plain, swiglu, copy;
    unsigned rows, cols;
    const char *path;
    // MPP split-K tiles for calls of at most splitRows rows, with K a multiple of 64.
    id<MTLComputePipelineState> splitPlain, splitSwiglu;
    unsigned splitRows;
    // Up to three projections of one input in one dispatch.
    id<MTLComputePipelineState> multi, splitMulti;
    // A projection whose epilogue adds a residual of the output's shape.
    id<MTLComputePipelineState> residual, splitResidual;
    // The unsplit SwiGLU tile is half as wide, as it holds gate and up columns side by side.
    bool narrowSwiglu;
    // SwiGLU, multi and residual tiles, unsplit and split, that load BF16 x; SwiGLU also
    // writes BF16.
    id<MTLComputePipelineState> bf16X[3][2];
    // FP32-x Q/K/V multi tiles ending in post_qkv's bias and RoPE, unsplit and split.
    id<MTLComputePipelineState> rope[2];
};

// Route receipt, read by tensil_metal_route: self-check results and the GEMM shapes and
// attention kernels encoded since the last reset. Encoding only updates atomics.
enum RouteCheck : int { NotRun, Passed, Failed, Unavailable };
static std::atomic_int gemmChecks[2]; // simdgroup, mpp
static std::atomic<const char *> gemmPath;
// Shape keys: width in bits 0-17, k in 18-35, rows in 36-59, split-K in 60, SwiGLU in 61.
static std::atomic_uint64_t gemmShapes[16];
static std::atomic_uint gemmCounts[16];
// Set when a shape could not be recorded: a 17th distinct key, or a field too wide for its bits.
static std::atomic_bool gemmOverflow;
// Projections of 32 rows or more in a BF16-input plan that ran an FP32 kernel instead.
static std::atomic_uint flashRuns, flashSkips, rmsRuns, postQkvRuns, fp32Projections, joinedRuns, residualRuns, fusedQkvRuns, residualGemvRuns,
    decodeGemvRuns, decodeWideRuns, decodeBypassRuns, decodeGemvFailures, ropeQkvRuns;
static struct {
    unsigned inputs, width;
    std::atomic_uint plain, wide, quartet;
} gemvShapes[] = {{1536,256}, {1536,1536}, {1536,8960}, {8960,1536}, {1536,17920}, {1536,151936}};
static std::atomic_uint fusedKeyRuns, fusedValueRuns, quartetKeyRuns, quartetValueRuns;
static std::atomic<void *> quartetPipeline, quartetQkvPipeline;
// Set only by tests, to run the joined GEMM and post_qkv that the RoPE GEMM replaces.
static std::atomic_bool ropeQkvOff;
extern "C" void tensil_metal_test_rope_qkv_off(bool off) { ropeQkvOff = off; }
// BF16 values written for, and loaded by, BF16 GEMMs.
static std::atomic_uint scratchWrites, scratchReads;

static bool splitBf16Gemm(const Bf16Gemm &g, unsigned n, unsigned k) {
    return g.splitPlain && n <= g.splitRows && k%64 == 0;
}

static void noteGemm(const Bf16Gemm &g, bool fused, unsigned n, unsigned k, unsigned width) {
    if (width >> 18 || k >> 18 || n >> 24) {
        gemmOverflow = true;
        return;
    }
    const uint64_t key = uint64_t(fused) << 61 | uint64_t(splitBf16Gemm(g, n, k)) << 60 | uint64_t(n) << 36 |
                         uint64_t(k) << 18 | width;
    for (unsigned i = 0; i < 16; ++i) {
        uint64_t seen = gemmShapes[i].load(std::memory_order_relaxed);
        if (!seen) gemmShapes[i].compare_exchange_strong(seen, key, std::memory_order_relaxed);
        if (!seen || seen == key) {
            gemmCounts[i].fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    gemmOverflow = true;
}

// The split variants read x and the weights as 16-byte vectors: gate, up, Bf16Part::wOffset and
// ResidualPlan::weightOffset must be multiples of 16, and x binds at offset 0.
static void encodeBf16Gemm(id<MTLComputeCommandEncoder> enc, const Bf16Gemm &g, bool fused, id<MTLBuffer> x,
                           id<MTLBuffer> w, size_t gate, size_t up, id<MTLBuffer> y, unsigned n, unsigned k, unsigned width,
                           id<MTLBuffer> residual = nil, bool xb = false) {
    const bool split = splitBf16Gemm(g, n, k);
    [enc setComputePipelineState:xb ? g.bf16X[residual ? 2 : 0][split]
                                 : residual ? (split ? g.splitResidual : g.residual)
                                            : split ? (fused ? g.splitSwiglu : g.splitPlain) : (fused ? g.swiglu : g.plain)];
    if (residual) [enc setBuffer:residual offset:0 atIndex:11];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:gate atIndex:2];
    [enc setBuffer:y offset:0 atIndex:3];
    if (fused) [enc setBuffer:w offset:up atIndex:5];
    const unsigned dims[] = {n, k, width, 0};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    const unsigned rows = split ? g.rows/2 : g.rows, cols = split || (fused && g.narrowSwiglu) ? g.cols/2 : g.cols;
    if (!split && !strcmp(g.path, "simdgroup-f32"))
        [enc dispatchThreadgroups:MTLSizeMake((n+rows-1)/rows,width/cols,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    else [enc dispatchThreadgroups:MTLSizeMake(width/cols,(n+rows-1)/rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static std::atomic_uint splitkRuns;

// Gives a projection TENSIL_FP32_SPLITK's partial and sum kernels, or false, leaving it unsplit, when they
// do not have the 32-wide SIMD groups and 128 and 256 threads their dispatches use.
extern "C" bool tensil_metal_use_splitk(ResidualPlan *plan, void *partial, void *sum) {
    auto p = (__bridge id<MTLComputePipelineState>)partial, s = (__bridge id<MTLComputePipelineState>)sum;
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128 || s.maxTotalThreadsPerThreadgroup < 256)
        return false;
    plan->splitkPartial = p;
    plan->splitkSum = s;
    return true;
}

extern "C" void tensil_metal_drop_splitk(ResidualPlan *plan) {
    plan->splitkPartial = plan->splitkSum = nil;
    plan->p32Split = plan->p32Sum = nil;
}

// K cut into parts of at least four 64-wide slabs, at most 16; 0 parts when an n-row call would not split.
static unsigned splitkParts(const ResidualPlan &plan, unsigned n) {
    const auto *g = plan.bf16Gemm;
    if (!plan.splitkSum || !g || strcmp(g->path, "simdgroup-f32") || n < 32 || !splitBf16Gemm(*g, n, plan.groups)) return 0;
    const unsigned slabs = plan.groups/64, chunk = std::max(4u, (slabs+15)/16), parts = (slabs+chunk-1)/chunk;
    return parts < 2 ? 0 : parts;
}

// The planes the projection's largest split call, of at most `rows` rows, writes.
extern "C" size_t tensil_metal_splitk_bytes(const ResidualPlan *plan, unsigned rows) {
    const unsigned n = plan->bf16Gemm ? std::min(rows, plan->bf16Gemm->splitRows) : 0;
    return size_t(splitkParts(*plan, n))*n*plan->width*sizeof(float);
}

// A split FP32-x residual projection, each part written to its own plane of `scratch`, then summed in
// plane order with the residual. False, encoding nothing, when the call would not split or its planes do
// not fit.
static bool encodeBf16SplitK(id<MTLComputeCommandEncoder> enc, const ResidualPlan &plan, id<MTLBuffer> x, id<MTLBuffer> y,
                             id<MTLBuffer> residual, id<MTLBuffer> scratch, unsigned n) {
    const unsigned parts = splitkParts(plan, n), k = plan.groups, width = plan.width;
    const unsigned slabs = k/64, chunk = std::max(4u, (slabs+15)/16);
    const unsigned len = n*width;
    const auto &g = *plan.bf16Gemm;
    if (!parts || !scratch || size_t(parts)*len*sizeof(float) > scratch.length) return false;
    [enc setComputePipelineState:plan.splitkPartial];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:plan.weights offset:plan.weightOffset atIndex:2];
    [enc setBuffer:scratch offset:0 atIndex:3];
    const unsigned dims[] = {n, k, width, 64*chunk};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(width/(g.cols/2),(n+g.rows/2-1)/(g.rows/2),parts)
        threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:plan.splitkSum];
    [enc setBuffer:scratch offset:0 atIndex:0];
    [enc setBuffer:residual offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    const unsigned sum[] = {len, parts};
    [enc setBytes:sum length:sizeof(sum) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((len+255)/256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    ++splitkRuns;
    return true;
}

struct Bf16Part { id<MTLBuffer> w; size_t wOffset; id<MTLBuffer> y; size_t yOffset; unsigned width; };

// Three projections of x, each width a multiple of the tile width, in one dispatch.
static void encodeBf16Multi(id<MTLComputeCommandEncoder> enc, const Bf16Gemm &g, id<MTLBuffer> x, const Bf16Part (&p)[3],
                            unsigned n, unsigned k, bool xb = false) {
    const bool split = splitBf16Gemm(g, n, k);
    const unsigned rows = split ? g.rows/2 : g.rows, cols = split ? g.cols/2 : g.cols;
    [enc setComputePipelineState:xb ? g.bf16X[1][split] : split ? g.splitMulti : g.multi];
    [enc setBuffer:x offset:0 atIndex:0];
    const unsigned wSlots[] = {2, 6, 7}, ySlots[] = {3, 8, 9};
    for (unsigned i = 0; i < 3; ++i) {
        [enc setBuffer:p[i].w offset:p[i].wOffset atIndex:wSlots[i]];
        [enc setBuffer:p[i].y offset:p[i].yOffset atIndex:ySlots[i]];
    }
    const unsigned dims[] = {n, k, p[0].width, 0}, seg[] = {p[0].width/cols, p[1].width/cols, p[1].width, p[2].width};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    [enc setBytes:seg length:sizeof(seg) atIndex:10];
    const unsigned tiles = (p[0].width + p[1].width + p[2].width)/cols;
    [enc dispatchThreadgroups:MTLSizeMake(tiles,(n+rows-1)/rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

static bool checkCopy4(id<MTLComputePipelineState> copy) {
    auto device = copy.device;
    auto a = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    auto b = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
    if (!a || !b) return false;
    auto as = static_cast<float *>(a.contents);
    for (unsigned i = 0; i < 1024; ++i) as[i] = 0.5f*i - 7.f;
    std::memset(b.contents, 0xff, 4096);
    auto cb = [[device newCommandQueue] commandBuffer];
    auto enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:copy];
    [enc setBuffer:a offset:0 atIndex:0];
    [enc setBuffer:b offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(256,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted && !std::memcmp(a.contents, b.contents, 4096);
}

// Runs 40 and 104 rows (split and full tiles, both with a row tail) by 64 by two tiles and
// compares them with a host FP64 product of the same BF16-rounded inputs, or with `f32` of the
// unrounded FP32 inputs.
static bool checkBf16Gemm(const Bf16Gemm &g, bool f32 = false) {
    if (!checkCopy4(g.copy)) return false;
    const unsigned M = 104, K = 64, N = 2*g.cols;
    auto device = g.plain.device;
    auto round = [](float v) { uint32_t u; std::memcpy(&u, &v, 4); return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); };
    auto widen = [](uint16_t h) { uint32_t u = uint32_t(h) << 16; float f; std::memcpy(&f, &u, 4); return f; };
    auto x = [device newBufferWithLength:M*K*4 options:MTLResourceStorageModeShared];
    auto xh = [device newBufferWithLength:M*K*2 options:MTLResourceStorageModeShared];
    auto w = [device newBufferWithLength:2*N*K*2 options:MTLResourceStorageModeShared];
    auto y = [device newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
    auto y2 = [device newBufferWithLength:M*N*4 options:MTLResourceStorageModeShared];
    if (!x || !xh || !w || !y || !y2) return false;
    auto xs = static_cast<float *>(x.contents);
    auto ws = static_cast<uint16_t *>(w.contents);
    for (unsigned i = 0; i < M*K; ++i) xs[i] = std::sin(0.37f*i + 0.1f) * (1.f + i%7);
    for (unsigned i = 0; i < 2*N*K; ++i) ws[i] = round(std::cos(0.91f*i) * 0.5f);
    for (unsigned i = 0; i < M*K; ++i) static_cast<uint16_t *>(xh.contents)[i] = round(xs[i]);
    auto queue = [device newCommandQueue];
    // Mode 2 runs one projection of all N gate rows into y and two halves of the up rows
    // into the two halves of y2, which then holds the same values as y2 = x * up.
    // Mode 3 adds y2 as a residual.
    for (unsigned rows : {40u, M}) for (int mode : {0, 1, 2, 3}) {
        const bool fused = mode == 1;
        std::memset(y.contents, 0xff, M*N*4);
        std::memset(y2.contents, 0xff, M*N*4);
        auto rs = static_cast<float *>(y2.contents);
        if (mode == 3) for (unsigned i = 0; i < M*N; ++i) rs[i] = std::sin(0.13f*i)*3;
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        const unsigned half = N/2;
        const Bf16Part parts[3] = {{w, 0, y, 0, N}, {w, N*K*2, y2, 0, half}, {w, (N + half)*K*2, y2, rows*half*4, half}};
        if (mode == 2) encodeBf16Multi(enc, g, x, parts, rows, K);
        else encodeBf16Gemm(enc, g, fused, x, w, 0, N*K*2, y, rows, K, N, mode == 3 ? y2 : nil);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        auto ys = static_cast<const float *>(y.contents);
        for (unsigned m = 0; m < M; ++m) for (unsigned n = 0; n < N; ++n) {
            if (m >= rows) {
                if (!std::isnan(ys[m*N+n])) return false;
                continue;
            }
            double s[2] = {0, 0}, scale = 0;
            for (unsigned k = 0; k < K; ++k) {
                double a = f32 ? xs[m*K+k] : widen(round(xs[m*K+k]));
                s[0] += a*widen(ws[n*K+k]);
                s[1] += a*widen(ws[N*K+n*K+k]);
                scale += std::abs(a*widen(ws[n*K+k]));
            }
            double want = fused ? s[0]/(1+std::exp(-s[0]))*s[1] : s[0];
            if (mode == 3) want += rs[m*N+n];
            if (fused) scale *= 1 + std::abs(s[1]);
            if (!(std::abs(ys[m*N+n] - want) <= 1e-5*scale + 1e-6)) return false;
            if (mode == 2) {
                const float got = static_cast<const float *>(y2.contents)[(n/half)*rows*half + m*half + n%half];
                double upScale = 0;
                for (unsigned k = 0; k < K; ++k)
                    upScale += std::abs((f32 ? xs[m*K+k] : widen(round(xs[m*K+k])))*widen(ws[N*K+n*K+k]));
                if (!(std::abs(got - s[1]) <= 1e-5*upScale + 1e-6)) return false;
            }
        }
        // The BF16-x variant of the same mode matches bit for bit; its SwiGLU output is BF16.
        if (!mode || f32) continue;
        NSData *want = [NSData dataWithBytes:ys length:M*N*4], *want2 = [NSData dataWithBytes:rs length:M*N*4];
        std::memset(y.contents, 0xff, M*N*4);
        if (mode == 2) std::memset(y2.contents, 0xff, M*N*4);
        cb = [queue commandBuffer];
        enc = [cb computeCommandEncoder];
        if (mode == 2) encodeBf16Multi(enc, g, xh, parts, rows, K, true);
        else encodeBf16Gemm(enc, g, fused, xh, w, 0, N*K*2, y, rows, K, N, mode == 3 ? y2 : nil, true);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        if (fused) {
            for (unsigned i = 0; i < rows*N; ++i)
                if (static_cast<const uint16_t *>(y.contents)[i] != round(static_cast<const float *>(want.bytes)[i])) return false;
        } else if (std::memcmp(ys, want.bytes, M*N*4) || (mode == 2 && std::memcmp(rs, want2.bytes, M*N*4))) {
            return false;
        }
    }
    return true;
}

// Q, K and V as one GEMM whose epilogue is post_qkv's: each projection's bias, then RoPE on Q's and K's
// 128-wide heads by each row's 2x2 rotations, 256 floats per row in `rot`. Every width is a multiple of
// 128; p[1] and p[2] may sit at a cache offset.
static void encodeBf16Rope(id<MTLComputeCommandEncoder> enc, const Bf16Gemm &g, id<MTLBuffer> x, const Bf16Part (&p)[3],
                           id<MTLBuffer> const (&bias)[3], id<MTLBuffer> rot, unsigned n, unsigned k) {
    const bool split = splitBf16Gemm(g, n, k);
    [enc setComputePipelineState:g.rope[split]];
    [enc setBuffer:x offset:0 atIndex:0];
    const unsigned wSlots[] = {2, 6, 7}, ySlots[] = {3, 8, 9};
    for (unsigned i = 0; i < 3; ++i) {
        [enc setBuffer:p[i].w offset:p[i].wOffset atIndex:wSlots[i]];
        [enc setBuffer:p[i].y offset:p[i].yOffset atIndex:ySlots[i]];
        [enc setBuffer:bias[i] offset:0 atIndex:14 + i];
    }
    [enc setBuffer:rot offset:0 atIndex:17];
    const unsigned dims[] = {n, k, p[0].width, 0}, seg[] = {p[0].width/64, p[1].width/64, p[1].width, p[2].width};
    [enc setBytes:dims length:sizeof(dims) atIndex:4];
    [enc setBytes:seg length:sizeof(seg) atIndex:10];
    const unsigned rows = split ? g.rows/2 : g.rows, tiles = (p[0].width + p[1].width + p[2].width)/64;
    [enc dispatchThreadgroups:MTLSizeMake(tiles,(n+rows-1)/rows,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

// The RoPE tiles against the multi tile of the same x followed by post_qkv's arithmetic on the host, bit
// for bit, with zero rotations whose -0 products must come out +0, on 40 and 104 rows, with K and V
// written 3 rows into their caches.
static bool checkRopeGemm(const Bf16Gemm &g) {
    const unsigned M = 104, K = 64, W[3] = {256, 128, 128}, at = 3;
    auto device = g.plain.device;
    auto round = [](float v) { uint32_t u; std::memcpy(&u, &v, 4); return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); };
    auto shared = [&](size_t bytes) { return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared]; };
    auto x = shared(M*K*4), w = shared(512*K*2), rot = shared(M*256*4);
    id<MTLBuffer> bias[3], ref[3], got[3];
    for (unsigned i = 0; i < 3; ++i) {
        bias[i] = shared(W[i]*4);
        ref[i] = shared((M + at)*W[i]*4);
        got[i] = shared((M + at)*W[i]*4);
        if (!bias[i] || !ref[i] || !got[i]) return false;
        for (unsigned j = 0; j < W[i]; ++j) static_cast<float *>(bias[i].contents)[j] = std::sin(0.71f*j + i);
    }
    if (!x || !w || !rot) return false;
    auto xs = static_cast<float *>(x.contents), rs = static_cast<float *>(rot.contents);
    for (unsigned i = 0; i < M*K; ++i) xs[i] = std::sin(0.37f*i + 0.1f) * (1.f + i%7);
    for (unsigned i = 0; i < 512*K; ++i) static_cast<uint16_t *>(w.contents)[i] = round(std::cos(0.91f*i) * 0.5f);
    for (unsigned i = 0; i < M*256; ++i) rs[i] = (i/2)%7 == 0 ? 0.f : std::sin(0.29f*i);
    auto queue = [device newCommandQueue];
    for (unsigned rows : {40u, M}) {
        Bf16Part refParts[3], gotParts[3];
        size_t wOffset = 0;
        for (unsigned i = 0; i < 3; ++i) {
            const size_t yOffset = i ? at*W[i]*4 : 0;
            refParts[i] = {w, wOffset, ref[i], yOffset, W[i]};
            gotParts[i] = {w, wOffset, got[i], yOffset, W[i]};
            wOffset += W[i]*K*2;
            std::memset(ref[i].contents, 0xff, ref[i].length);
            std::memset(got[i].contents, 0xff, got[i].length);
        }
        auto cb = [queue commandBuffer];
        auto enc = [cb computeCommandEncoder];
        encodeBf16Multi(enc, g, x, refParts, rows, K);
        encodeBf16Rope(enc, g, x, gotParts, bias, rot, rows, K);
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return false;
        for (unsigned i = 0; i < 3; ++i) {
            const size_t base = i ? at*W[i] : 0;
            auto r = static_cast<float *>(ref[i].contents) + base;
            const auto *b = static_cast<const float *>(bias[i].contents);
            for (unsigned m = 0; m < rows; ++m) for (unsigned c = 0; c < W[i]; c += 128) for (unsigned e = 0; e < 64; ++e) {
                float *ra = r + m*W[i] + c + e, *rb = ra + 64;
                const float a = *ra + b[c+e], v = *rb + b[c+e+64];
                if (i == 2) { *ra = a; *rb = v; continue; }
                const float *q = rs + m*256 + e*4;
                const float p0 = q[0]*a, p1 = q[1]*v, p2 = q[2]*a, p3 = q[3]*v;
                const float s0 = 0.f + p0, s1 = 0.f + p1, s2 = 0.f + p2, s3 = 0.f + p3;
                *ra = s0 + s1;
                *rb = s2 + s3;
            }
            if (std::memcmp(ref[i].contents, got[i].contents, ref[i].length)) return false;
        }
    }
    return true;
}

// With `sources`, the variants compile from that text instead, in variant order, and take `copy` as their
// copy pipeline; the route receipt keeps the stock self-check result. With `f32` the sources are only the
// five FP32-x kinds, unsplit and split, and there are no BF16-x variants.
static Bf16Gemm makeBf16Gemm(id<MTLDevice> device, bool nax, const char *const *sources = nullptr,
                             id<MTLComputePipelineState> copy = nil, bool f32 = false) {
    auto options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
    else options.fastMathEnabled = NO;
    constexpr unsigned tm = 2, tn = 2;
    if (!sources) gemmChecks[nax] = Unavailable;
    if (nax) {
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) options.languageVersion = MTLLanguageVersion4_0;
        else return {};
#else
        return {};
#endif
    }
    Bf16Gemm g{nil, nil, nil, 32*tm, 32*tn, f32 ? "simdgroup-f32" : nax ? "mpp-matmul2d" : "simdgroup-matrix", nil, nil, 64, nil, nil, nil, nil, !nax};
    // Variants: plain, SwiGLU, multi and residual, then BF16-x SwiGLU, multi and residual, or with
    // `f32` RoPE multi, each unsplit (even) and split (odd).
    for (unsigned variant = 0; variant < (f32 ? 10u : 14u); ++variant) {
        const unsigned kind = variant < 8 || f32 ? variant/2 : variant/2 - 3;
        const bool split = variant & 1, fused = kind == 1, multi = kind == 2, residual = kind == 3, xb = !f32 && variant >= 8;
        options.preprocessorMacros = @{@"TENSIL_NAX": @(int(nax)), @"TENSIL_SWIGLU": @(int(fused)), @"TENSIL_TM": @(tm),
                                       @"TENSIL_TN": @(tn), @"TENSIL_SPLIT": @(int(split)), @"TENSIL_MULTI": @(int(multi)),
                                       @"TENSIL_RESIDUAL": @(int(residual)), @"TENSIL_XB": @(int(xb))};
        NSError *error = nil;
        auto text = sources ? [NSString stringWithUTF8String:sources[variant]] : bf16GemmShader;
        auto lib = [device newLibraryWithSource:text options:options error:&error];
        auto fn = [lib newFunctionWithName:@"gemm_bf16"];
        auto p = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128) {
            NSLog(@"BF16 GEMM %s unavailable: %@", g.path, error.localizedDescription ?: @"incompatible pipeline");
            return {};
        }
        count(1);
        id<MTLComputePipelineState> __strong *slot[][2] = {{&g.plain, &g.splitPlain}, {&g.swiglu, &g.splitSwiglu},
                                                            {&g.multi, &g.splitMulti}, {&g.residual, &g.splitResidual}};
        if (xb) g.bf16X[kind - 1][split] = p;
        else if (kind == 4) g.rope[split] = p;
        else *slot[kind][split] = p;
        if (!variant && sources) g.copy = copy;
        else if (!variant) {
            g.copy = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"copy4"] error:&error];
            if (!g.copy) return {};
            count(1);
        }
    }
    if (!checkBf16Gemm(g, f32) || (f32 && !checkRopeGemm(g))) {
        NSLog(@"BF16 GEMM %s failed its self-check", g.path);
        if (!sources) gemmChecks[nax] = Failed;
        return {};
    }
    if (!sources) gemmChecks[nax] = Passed;
    return g;
}

static const Bf16Gemm *bf16Gemm(id<MTLDevice> device) {
    static const Bf16Gemm gemm = [&] {
        // As in MLX, Apple7-Apple9 GPUs run simdgroup_matrix and Apple10 uses MPP. A GPU
        // reporting neither family, such as a paravirtual one, tries MPP first.
        bool older = hasFamily(device, MTLGPUFamilyApple7);
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) older = older && !hasFamily(device, MTLGPUFamilyApple10);
#endif
        const char *force = getenv("TENSIL_BF16_GEMM");
        Bf16Gemm g{};
        if (force ? !strcmp(force, "mpp") : !older) g = makeBf16Gemm(device, true);
        if (!g.plain && (!force || !strcmp(force, "simdgroup"))) g = makeBf16Gemm(device, false);
        if (g.plain) NSLog(@"BF16 GEMM path: %s, %ux%u tiles", g.path, g.rows, g.cols);
        gemmPath = g.plain ? g.path : nullptr;
        return g;
    }();
    return gemm.plain ? &gemm : nullptr;
}

// SwiGLU into `out`, as BF16 with xb. When `out` is also the input, the product lands in
// `spare` first.
static bool encodeBf16SwiGlu(id<MTLComputeCommandEncoder> enc, const Bf16Gemm &g, id<MTLBuffer> x, id<MTLBuffer> w,
                             size_t gate, size_t up, id<MTLBuffer> out, id<MTLBuffer> spare, unsigned n, unsigned k, unsigned width,
                             bool xb = false) {
    const size_t bytes = size_t(n)*width*(xb ? 2 : 4);
    if (out != x) {
        noteGemm(g, true, n, k, width);
        encodeBf16Gemm(enc, g, true, x, w, gate, up, out, n, k, width, nil, xb);
        return true;
    }
    if (spare == x || spare == w || spare.length < bytes) return false;
    noteGemm(g, true, n, k, width);
    encodeBf16Gemm(enc, g, true, x, w, gate, up, spare, n, k, width, nil, xb);
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    [enc setComputePipelineState:g.copy];
    [enc setBuffer:spare offset:0 atIndex:0];
    [enc setBuffer:out offset:0 atIndex:3];
    [enc dispatchThreads:MTLSizeMake(bytes/16,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
    return true;
}
