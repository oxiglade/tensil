static NSString *const gemvShader = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void decode_gemv(device const float4 *input [[buffer(0)]], device const ushort4 *weights [[buffer(2)]],
                        device float4 *output [[buffer(3)]], constant uint4 &dims [[buffer(4)]],
                        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint quartet = tid / 32;
    uint stride = dims.y / 4;
    device const ushort4 *base = weights + quartet * 4 * stride;
    float4 total(0.f);
    for (uint block = lane; block < stride; block += 32) {
        float4 x = input[block];
        for (uint row = 0; row != 4; ++row) {
            float4 w = as_type<float4>(uint4(base[row * stride + block]) << 16);
            total[row] += x.x * w.x;
            total[row] += x.y * w.y;
            total[row] += x.z * w.z;
            total[row] += x.w * w.w;
        }
    }
    float4 reduced = simd_sum(total);
    if (lane == 0) output[quartet] = reduced;
}
)";
