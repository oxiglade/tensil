// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE scan.cu -o scan.ptx
#include <math.h>
#include <stdint.h>

__device__ float scan_combine(uint32_t op, float a, float b) {
    switch (op) {
        case 0: return a + b;
        case 1: return a * b;
        case 2: return isnan(b) || b < a ? b : a;
        case 3: return isnan(a) || a > b ? a : b;
        default:
            if (a == -INFINITY) return b;
            if (b == -INFINITY) return a;
            if (isnan(a)) return a;
            if (isnan(b)) return b;
            if (a == b) return a + 0.6931471805599453f;
            return fmaxf(a, b) + log1pf(expf(-fabsf(a - b)));
    }
}

extern "C" __global__ void row_scan(const void *input, void *output, uint32_t rows, uint32_t width,
                                    uint32_t op, uint32_t reverse, uint32_t mode) {
    uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || width == 0) return;
    uint64_t base = row * width;
    const float *x = static_cast<const float *>(input);
    float *y = static_cast<float *>(output);
    if (mode == 2) {
        if (op >= 8) {
            const uint8_t *bits = static_cast<const uint8_t *>(input) + base;
            bool all = op == 8;
            bool acc = all;
            for (uint32_t i = 0; i < width; ++i) {
                bool value = bits[i] != 0;
                acc = all ? acc && value : acc || value;
            }
            static_cast<uint8_t *>(output)[row] = acc;
        } else if (op >= 6) {
            uint32_t best = 0;
            float a = x[base];
            for (uint32_t i = 1; i < width && !isnan(a); ++i) {
                float b = x[base + i];
                if (isnan(b) || (op == 6 ? b < a : b > a)) {
                    best = i;
                    a = b;
                }
            }
            static_cast<uint32_t *>(output)[row] = best;
        } else {
            bool first = op >= 2 && op <= 4;
            float acc = first ? x[base] : op == 1 ? 1.0f : 0.0f;
            for (uint32_t i = first; i < width; ++i) {
                acc = scan_combine(op == 5 ? 0 : op, acc, x[base + i]);
            }
            y[row] = op == 5 ? acc / float(width) : acc;
        }
        return;
    }
    float acc = op == 0 ? 0.0f : op == 1 ? 1.0f : op == 2 ? INFINITY : -INFINITY;
    for (uint32_t i = 0; i < width; ++i) {
        uint64_t at = base + (reverse ? width - 1 - i : i);
        float value = x[at];
        float prev = acc;
        acc = mode && i == 0 ? value : scan_combine(op, acc, value);
        y[at] = mode ? acc : prev;
    }
}
