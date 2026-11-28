// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE index.cu -o index.ptx
#include <math.h>
#include <stdint.h>

struct IndexSpec { uint32_t op, width, count, b, c, br, cr, size, start, step; };

template<class T>
__device__ void gather(const void *input, void *output, const uint32_t *indices,
                       uint32_t *status, uint64_t row, IndexSpec s) {
    auto y = static_cast<T *>(output) + row * s.count;
    for (uint32_t i = 0; i < s.count; ++i) {
        uint32_t j = indices[row * s.br + i];
        if (s.op == 14 || j < s.width) {
            y[i] = static_cast<const T *>(input)[row * s.width + j];
        } else {
            atomicExch(status, 1u);
            y[i] = 0;
        }
    }
}

__device__ bool numeric_before(float a, float b) {
    return !isnan(a) && (isnan(b) || a < b);
}

extern "C" __global__ void row_index(const void *input, void *output, const void *arg,
                                     const float *updates, uint32_t *status, uint32_t rows, IndexSpec s) {
    uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    auto indices = static_cast<const uint32_t *>(arg);
    if (s.op == 15) {
        auto x = static_cast<const float *>(input) + row * s.width;
        auto mask = static_cast<const uint8_t *>(arg) + row * s.width;
        uint32_t best = UINT32_MAX;
        for (uint32_t i = 0; i < s.width; ++i) {
            if (!mask[i]) continue;
            if (isnan(x[i])) { best = i; break; }
            if (best == UINT32_MAX || x[i] > x[best]) best = i;
        }
        static_cast<uint32_t *>(output)[row] = best;
        return;
    }
    if (s.op == 0 || s.op == 14) {
        if (!s.count) return;
        if (s.size == 1) gather<uint8_t>(input, output, indices, status, row, s);
        else if (s.size == 2) gather<uint16_t>(input, output, indices, status, row, s);
        else gather<uint32_t>(input, output, indices, status, row, s);
        return;
    }
    if (s.op == 6 || s.op == 7) {
        auto values = static_cast<const float *>(input);
        auto queries = static_cast<const float *>(arg);
        auto result = static_cast<uint32_t *>(output);
        for (uint32_t i = 0; i < s.count; ++i) {
            float query = queries[row * s.br + i];
            uint32_t lo = 0, hi = s.width;
            while (lo < hi) {
                uint32_t mid = lo + (hi - lo) / 2;
                float value = values[row * s.width + mid];
                bool before = s.op == 6 ? numeric_before(value, query) : !numeric_before(query, value);
                if (before) lo = mid + 1;
                else hi = mid;
            }
            result[row * s.count + i] = lo;
        }
        return;
    }
    auto x = static_cast<const uint32_t *>(input);
    auto y = static_cast<uint32_t *>(output);
    uint64_t base = row * s.width;
    for (uint32_t i = 0; i < s.width; ++i) y[base + i] = x[base + i];
    if (s.op == 8) {
        auto mask = static_cast<const uint8_t *>(arg);
        uint32_t next = 0;
        for (uint32_t i = 0; i < s.width && next < s.count; ++i) {
            if (mask[row * s.br + i]) y[base + i] = __float_as_uint(updates[row * s.cr + next++]);
        }
        return;
    }
    uint32_t scatter = s.op >= 9 ? s.op - 8 : s.op;
    for (uint32_t i = 0; i < s.count; ++i) {
        uint32_t j = s.op >= 9 ? s.start + i * s.step : indices[row * s.br + i];
        if (s.op <= 5 && j >= s.width) {
            atomicExch(status, 1u);
            continue;
        }
        float b = updates[row * s.cr + i];
        float a = __uint_as_float(y[base + j]);
        float value = b;
        if (scatter == 2) value = a + b;
        else if (scatter == 3) value = a * b;
        else if (scatter >= 4 && (isnan(a) || (scatter == 4 ? a < b : a > b))) value = a;
        y[base + j] = __float_as_uint(value);
    }
}
