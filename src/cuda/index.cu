// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE index.cu -o index.ptx
#include <math.h>
#include <stdint.h>

struct IndexSpec { uint32_t op, width, count, b, c, br, cr, size; };

template<class T>
__device__ void gather(const void *input, void *output, const uint32_t *indices,
                       uint32_t *status, uint64_t row, IndexSpec s) {
    auto y = static_cast<T *>(output) + row * s.count;
    for (uint32_t i = 0; i < s.count; ++i) {
        uint32_t j = indices[row * s.br + i];
        if (j < s.width) {
            y[i] = static_cast<const T *>(input)[row * s.width + j];
        } else {
            atomicExch(status, 1u);
            y[i] = 0;
        }
    }
}

extern "C" __global__ void row_index(const void *input, void *output, const uint32_t *indices,
                                     const float *updates, uint32_t *status, uint32_t rows, IndexSpec s) {
    uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    if (s.op == 0) {
        if (!s.count) return;
        if (s.size == 1) gather<uint8_t>(input, output, indices, status, row, s);
        else if (s.size == 2) gather<uint16_t>(input, output, indices, status, row, s);
        else gather<uint32_t>(input, output, indices, status, row, s);
        return;
    }
    auto x = static_cast<const uint32_t *>(input);
    auto y = static_cast<uint32_t *>(output);
    uint64_t base = row * s.width;
    for (uint32_t i = 0; i < s.width; ++i) y[base + i] = x[base + i];
    for (uint32_t i = 0; i < s.count; ++i) {
        uint32_t j = indices[row * s.br + i];
        if (j >= s.width) {
            atomicExch(status, 1u);
            continue;
        }
        float b = updates[row * s.cr + i];
        float a = __uint_as_float(y[base + j]);
        float value = b;
        if (s.op == 2) value = a + b;
        else if (s.op == 3) value = a * b;
        else if (s.op >= 4 && (isnan(a) || (s.op == 4 ? a < b : a > b))) value = a;
        y[base + j] = __float_as_uint(value);
    }
}
