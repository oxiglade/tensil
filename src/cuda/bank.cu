// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE bank.cu -o bank.ptx
#include <stdint.h>

struct BankSpec { uint32_t inputs, outputs, experts, routes, route_stride, ids, id_stride, checked; };

extern "C" __global__ void indexed_projection(const uint8_t *weights, const float *input,
                                              float *output, const uint32_t *ids, uint32_t *status,
                                              uint32_t count, BankSpec s, uint32_t packed) {
    uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t route = uint32_t(i) / s.outputs;
    uint32_t channel = uint32_t(i) % s.outputs;
    uint64_t token = route / s.routes;
    uint32_t slot = route % s.routes;
    uint32_t expert = ids[token * s.id_stride + slot];
    if (s.checked && expert >= s.experts) {
        if (channel == 0) atomicExch(status, 1u);
        output[i] = 0.f;
        return;
    }

    auto x = input + (s.route_stride ? uint64_t(route) : token) * s.inputs;
    float sum = 0.f;
    if (packed) {
        uint32_t groups = s.inputs / 32;
        uint64_t scale_bytes = uint64_t(s.outputs) * groups;
        auto bank = weights + expert * (scale_bytes * 17);
        auto codes = bank + uint64_t(channel) * groups * 16;
        auto scales = bank + scale_bytes * 16 + uint64_t(channel) * groups;
        for (uint32_t g = 0; g < groups; ++g) {
            float scale = __uint_as_float(uint32_t(scales[g]) << 23);
            for (uint32_t k = 0; k < 16; ++k) {
                uint32_t pair = *codes++;
                for (uint32_t lane = 0; lane < 2; ++lane, pair >>= 4) {
                    float a = float((0xc8643210u >> ((pair & 7) * 4)) & 15) * 0.5f;
                    if (pair & 8) a = -a;
                    sum += (a * scale) * *x++;
                }
            }
        }
    } else {
        uint64_t row = uint64_t(expert) * s.outputs + channel;
        auto w = reinterpret_cast<const float *>(weights) + row * s.inputs;
        for (uint32_t k = 0; k < s.inputs; ++k) sum += w[k] * x[k];
    }
    output[i] = sum;
}
