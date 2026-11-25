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

__device__ bool order_before(const float *x, uint32_t i, uint32_t j, bool descending) {
    float a = x[i], b = x[j];
    bool an = isnan(a), bn = isnan(b);
    if (an != bn) return !an;
    if (!an && a != b) return descending ? a > b : a < b;
    return i < j;
}

__device__ void order_sift(const float *x, uint32_t *indices, uint64_t root,
                           uint64_t size, bool descending) {
    uint32_t value = indices[root];
    for (uint64_t child = 2 * root + 1; child < size; child = 2 * root + 1) {
        if (child + 1 < size && order_before(x, indices[child], indices[child + 1], descending)) ++child;
        if (!order_before(x, value, indices[child], descending)) break;
        indices[root] = indices[child];
        root = child;
    }
    indices[root] = value;
}

__device__ double centered_mean(const float *x, uint32_t n) {
    double sum = 0.0, low = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        double v = x[i], next = sum + v;
        low += fabs(sum) >= fabs(v) ? (sum - next) + v : (v - next) + sum;
        sum = next;
    }
    return (sum + low) / n;
}

extern "C" __global__ void row_scan(const void *input, void *output, uint32_t rows, uint32_t width,
                                    uint32_t op, uint32_t reverse, uint32_t mode,
                                    uint32_t group_width, float eps) {
    uint64_t row = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    uint64_t base = row * width;
    const float *x = static_cast<const float *>(input);
    float *y = static_cast<float *>(output);
    if (mode == 5 || mode == 6) {
        uint32_t count = 0;
        uint32_t limit = mode == 6 ? width : group_width;
        uint64_t out = row * group_width;
        float prev = 0.0f;
        for (uint32_t i = 0; i < width && count < limit; ++i) {
            float value = x[base + i];
            if (i == 0 || value != prev) {
                if (mode == 5) y[out + count] = value;
                ++count;
            }
            prev = value;
        }
        if (mode == 6) static_cast<uint32_t *>(output)[row] = count;
        else for (; count < limit; ++count) y[out + count] = eps;
        return;
    }
    if (width == 0) return;
    if (mode == 4) {
        for (uint64_t start = base; start < base + width; start += group_width) {
            double mean = op == 1 ? centered_mean(x + start, group_width) : 0.0;
            double squares = 0.0;
            for (uint32_t i = 0; i < group_width; ++i) {
                double v = double(x[start + i]) - mean;
                squares += v * v;
            }
            double denom = op == 2 ? sqrt(squares) : sqrt(squares / group_width + double(eps));
            if (op == 2 && denom < eps) denom = eps;
            for (uint32_t i = 0; i < group_width; ++i) {
                double v = double(x[start + i]) - mean;
                y[start + i] = float(v / denom);
            }
        }
        return;
    }
    if (mode == 3) {
        const float *values = x + base;
        uint32_t *indices = static_cast<uint32_t *>(output) + base;
        for (uint32_t i = 0; i < width; ++i) indices[i] = i;
        for (uint64_t i = width / 2; i > 0; --i) order_sift(values, indices, i - 1, width, reverse);
        for (uint64_t end = width - 1; end > 0; --end) {
            uint32_t last = indices[end];
            indices[end] = indices[0];
            indices[0] = last;
            order_sift(values, indices, 0, end, reverse);
        }
        return;
    }
    if (mode == 2) {
        if (op == 13) {
            float last = x[base + width - 1];
            float mid = x[base + width / 2];
            y[row] = isnan(last) ? last : width % 2 ? mid
                : float((double(x[base + width / 2 - 1]) + double(mid)) * 0.5);
        } else if (op == 12) {
            uint32_t count = 0;
            for (uint32_t i = 0; i < width; ++i) {
                count += (__float_as_uint(x[base + i]) & 0x7fffffffu) != 0;
            }
            static_cast<uint32_t *>(output)[row] = count;
        } else if (op == 10 || op == 11) {
            double mean = centered_mean(x + base, width);
            double squares = 0.0;
            for (uint32_t i = 0; i < width; ++i) {
                double v = double(x[base + i]) - mean;
                squares += v * v;
            }
            double variance = squares / width;
            y[row] = float(op == 11 ? sqrt(variance) : variance);
        } else if (op == 8 || op == 9) {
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
