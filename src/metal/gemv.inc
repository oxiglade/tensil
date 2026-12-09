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

// Opt-in decode GEMVs, compiled only when their switches are set so the default text above stays
// dev's. decode_gemv_residual (TENSIL_METAL_FUSE_RESIDUAL=1) adds the residual to the sum.
static NSString *const gemvExtraShader = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void decode_gemv_residual(device const float4 *input [[buffer(0)]], device const float4 *residual [[buffer(1)]],
                                 device const ushort4 *weights [[buffer(2)]],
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
    if (lane == 0) output[quartet] = residual[quartet] + reduced;
}

// Opt-in variant (TENSIL_DECODE_GEMV=wide4): each lane loads 16 bytes, eight weights, of each of
// R rows per step, and a simdgroup owns R rows.
kernel void decode_gemv_wide4(device const float4 *input [[buffer(0)]], device const float *residual [[buffer(1)]],
                              device const uint4 *weights [[buffer(2)]], device float *output [[buffer(3)]],
                              constant uint4 &dims [[buffer(4)]], uint tid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = 4;
    uint first = tid / 32 * R;
    uint stride = dims.y / 8;
    device const uint4 *base = weights + first * stride;
    float total[R];
    for (uint row = 0; row != R; ++row) total[row] = 0.f;
    for (uint block = lane; block < stride; block += 32) {
        float4 x = input[2 * block], y = input[2 * block + 1];
        uint4 w[R];
        for (uint row = 0; row != R; ++row) w[row] = base[row * stride + block];
        for (uint row = 0; row != R; ++row) {
            float4 lo = as_type<float4>(uint4(w[row].x << 16, w[row].x & 0xffff0000u, w[row].y << 16, w[row].y & 0xffff0000u));
            float4 hi = as_type<float4>(uint4(w[row].z << 16, w[row].z & 0xffff0000u, w[row].w << 16, w[row].w & 0xffff0000u));
            total[row] += x.x * lo.x;
            total[row] += x.y * lo.y;
            total[row] += x.z * lo.z;
            total[row] += x.w * lo.w;
            total[row] += y.x * hi.x;
            total[row] += y.y * hi.y;
            total[row] += y.z * hi.z;
            total[row] += y.w * hi.w;
        }
    }
    for (uint row = 0; row != R; ++row) {
        float reduced = simd_sum(total[row]);
        if (lane == 0) output[first + row] = dims.w ? residual[first + row] + reduced : reduced;
    }
}

// decode_gemv_wide4's dot products for four rows of one simdgroup.
float4 wide_dots(device const float4 *input, device const uint4 *weights, uint stride, uint lane, uint4 rows) {
    float total[4] = {0.f, 0.f, 0.f, 0.f};
    for (uint block = lane; block < stride; block += 32) {
        float4 x = input[2 * block], y = input[2 * block + 1];
        uint4 w[4];
        for (uint row = 0; row != 4; ++row) w[row] = weights[rows[row] * stride + block];
        for (uint row = 0; row != 4; ++row) {
            float4 lo = as_type<float4>(uint4(w[row].x << 16, w[row].x & 0xffff0000u, w[row].y << 16, w[row].y & 0xffff0000u));
            float4 hi = as_type<float4>(uint4(w[row].z << 16, w[row].z & 0xffff0000u, w[row].w << 16, w[row].w & 0xffff0000u));
            total[row] += x.x * lo.x;
            total[row] += x.y * lo.y;
            total[row] += x.z * lo.z;
            total[row] += x.w * lo.w;
            total[row] += y.x * hi.x;
            total[row] += y.y * hi.y;
            total[row] += y.z * hi.z;
            total[row] += y.w * hi.w;
        }
    }
    return float4(simd_sum(total[0]), simd_sum(total[1]), simd_sum(total[2]), simd_sum(total[3]));
}

// decode_gemv_wide4 for one token, ending in post_qkv. With rotation (shape.x, the width) a
// simdgroup owns columns c, c+1 and their partners c+64, c+65.
kernel void decode_gemv_qkv(device const float4 *input [[buffer(0)]], device const float *bias [[buffer(1)]],
                            device const uint4 *weights [[buffer(2)]], device float *dst [[buffer(3)]],
                            constant uint4 &dims [[buffer(4)]], device const float *rot [[buffer(5)]],
                            constant uint2 &shape [[buffer(6)]], uint tid [[thread_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint group = tid / 32;
    uint4 rows = shape.x ? uint4(group / 32 * 128 + group % 32 * 2) + uint4(0, 1, 64, 65) : uint4(group * 4) + uint4(0, 1, 2, 3);
    float4 r = wide_dots(input, weights, dims.y / 8, lane, rows);
    if (lane) return;
    if (!shape.x) {
        for (uint k = 0; k != 4; ++k) dst[shape.y+rows[k]] = r[k]+bias[rows[k]%256];
        return;
    }
    for (uint k = 0; k != 2; ++k) {
        uint col = rows[k];
        float a = r[k]+bias[col], b = r[k+2]+bias[col+64];
        device const float *m = rot+col%64*4;
        dst[shape.y+col] = (0.f+m[0]*a)+(0.f+m[1]*b);
        dst[shape.y+col+64] = (0.f+m[2]*a)+(0.f+m[3]*b);
    }
}
)";
