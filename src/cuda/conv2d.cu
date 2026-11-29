// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE conv2d.cu -o conv2d.ptx
#include <stdint.h>

struct Conv2dSpec {
    uint32_t channels, height, width, outputs, groupChannels, kh, kw, oh, ow, groups;
    uint64_t stride[2], padding[2], dilation[2];
};

extern "C" __global__ void conv2d(const float *x, const float *w, float *y, Conv2dSpec s, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t plane = i / s.ow / s.oh, o = plane % s.outputs;
    uint32_t c0 = o / (s.outputs / s.groups) * s.groupChannels;
    uint64_t top = (i / s.ow % s.oh) * s.stride[0], left = (i % s.ow) * s.stride[1];
    float sum = 0.f;
    for (uint32_t c = 0; c < s.groupChannels; ++c) {
        for (uint32_t ky = 0; ky < s.kh; ++ky) {
            uint64_t h = top + ky * s.dilation[0] - s.padding[0];
            if (h >= s.height) continue;
            for (uint32_t kx = 0; kx < s.kw; ++kx) {
                uint64_t col = left + kx * s.dilation[1] - s.padding[1];
                if (col < s.width) {
                    uint32_t a = ((plane / s.outputs * s.channels + c0 + c) * s.height + uint32_t(h)) * s.width + uint32_t(col);
                    uint32_t b = ((o * s.groupChannels + c) * s.kh + ky) * s.kw + kx;
                    sum += x[a] * w[b];
                }
            }
        }
    }
    y[i] = sum;
}
