static NSString *const decodeShader = @R"(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
using Dense4 = ushort4;
inline float4 widen(ushort4 u) { return as_type<float4>(uint4(u) << 16); }
kernel void decode_mma(device const float *x [[buffer(0)]], device const Dense4 *w [[buffer(2)]],
                         device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]], uint g [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 scratch[4][128];
    threadgroup float4 activations[8][16];
    uint tid = sg*32+lane;
    if (tid >= 16) activations[tid/16][tid%16] = float4(0.f);
    uint col = g*32+sg*8;
    simdgroup_float8x8 sum(0.f);
    for (uint k=0; k<d.y; k+=64) {
        if (tid < 16) activations[0][tid] = reinterpret_cast<device const float4 *>(x)[k/4+tid];
        for (uint t=lane; t<128; t+=32) scratch[sg][t] = widen(w[(col+t/16)*(d.y/4)+k/4+t%16]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=0; j<64; j+=8) {
            simdgroup_float8x8 a,b;
            simdgroup_load(a,reinterpret_cast<threadgroup float *>(activations)+j,64);
            simdgroup_load(b,reinterpret_cast<threadgroup float *>(scratch[sg])+j,64,ulong2(0),true);
            simdgroup_multiply_accumulate(sum,a,b,sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *dst = reinterpret_cast<threadgroup float *>(scratch[sg]);
    simdgroup_store(sum,dst,8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane<8) y[col+lane] = dst[lane];
}
)";
