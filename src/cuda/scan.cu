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

extern "C" __global__ void row_scan(const float *x, float *y, uint32_t rows, uint32_t width,
                                    uint32_t op, uint32_t reverse, uint32_t inclusive) {
    uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows || width == 0) return;
    uint64_t base = row * width;
    float acc = op == 0 ? 0.0f : op == 1 ? 1.0f : op == 2 ? INFINITY : -INFINITY;
    for (uint32_t i = 0; i < width; ++i) {
        uint64_t at = base + (reverse ? width - 1 - i : i);
        float value = x[at];
        float prev = acc;
        acc = inclusive && i == 0 ? value : scan_combine(op, acc, value);
        y[at] = inclusive ? acc : prev;
    }
}
