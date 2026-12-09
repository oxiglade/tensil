// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE pointwise.cu -o pointwise.ptx
#include <math.h>
#include <stdint.h>

template<class T>
__device__ T read(const void *ptr, uint64_t index) {
    return static_cast<const T *>(ptr)[index];
}

template<class T>
__device__ void write(void *ptr, uint32_t index, T value) {
    static_cast<T *>(ptr)[index] = value;
}

__device__ float sigmoid(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

__device__ float extreme(float a, float b, bool max) {
    if (isnan(a)) return a;
    return (max ? a > b : a < b) ? a : b;
}

__device__ float hard_sigmoid(float x) {
    return extreme(extreme((x + 3.0f) / 6.0f, 0.0f, true), 1.0f, false);
}

__device__ float remainder_floor(float a, float b) {
    float m = fmodf(a, b);
    return m != 0.0f && signbit(m) != signbit(b) ? m + b : m;
}

extern "C" __global__ void pointwise(
    const void *x, void *y, const void *b, const void *c,
    uint32_t count, uint32_t width, uint32_t queries, uint32_t op,
    uint32_t br, uint32_t bc, uint32_t cr, uint32_t cc,
    float p, float q, float r, float t
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t row = i / width, col = i % width;
    uint64_t bi = uint64_t(row) * br + uint64_t(col) * bc;
    uint64_t ci = uint64_t(row) * cr + uint64_t(col) * cc;
    if (op >= 112) {
        bool yes = read<uint8_t>(x, i) != 0;
        const void *source = yes ? b : c;
        uint64_t j = yes ? bi : ci;
        if (op == 116) write(y, i, read<uint8_t>(source, j));
        else if (op == 115) write(y, i, read<uint16_t>(source, j));
        else write(y, i, read<uint32_t>(source, j));
        return;
    }
    if (op >= 100) {
        uint32_t a = read<uint32_t>(x, i);
        uint32_t d = op == 103 ? 0 : read<uint32_t>(b, bi);
        uint32_t z = 0;
        switch (op) {
            case 100: z = a & d; break;
            case 101: z = a | d; break;
            case 102: z = a ^ d; break;
            case 103: z = ~a; break;
            case 104: z = d < 32 ? a << d : 0; break;
            case 105: z = d < 32 ? a >> d : 0; break;
        }
        write(y, i, z);
        return;
    }
    if (op >= 96) {
        bool a = read<uint8_t>(x, i) != 0;
        bool d = op != 99 && read<uint8_t>(b, bi) != 0;
        bool z = op == 96 ? a && d : op == 97 ? a || d : op == 98 ? a != d : !a;
        write(y, i, uint8_t(z));
        return;
    }
    float a = read<float>(x, i);
    if (op >= 80) {
        float d = op <= 86 ? read<float>(b, bi) : 0.0f;
        bool z = false;
        switch (op) {
            case 80: z = a == d; break;
            case 81: z = a != d; break;
            case 82: z = a < d; break;
            case 83: z = a <= d; break;
            case 84: z = a > d; break;
            case 85: z = a >= d; break;
            case 86: z = a == d || (isfinite(a) && isfinite(d) && fabsf(a - d) <= q + p * fabsf(d))
                             || (r != 0.0f && isnan(a) && isnan(d)); break;
            case 87: z = isnan(a); break;
            case 88: z = isinf(a); break;
            case 89: z = isfinite(a); break;
            case 90: z = isinf(a) && a < 0.0f; break;
            case 91: z = isinf(a) && a > 0.0f; break;
        }
        write(y, i, uint8_t(z));
        return;
    }
    float z = a;
    if (op >= 64) {
        float d = read<float>(b, bi);
        switch (op) {
            case 64: z = a + d; break;
            case 65: z = a - d; break;
            case 66: z = a * d; break;
            case 67: z = a / d; break;
            case 68: z = floorf(a / d); break;
            case 69: z = remainder_floor(a, d); break;
            case 70: z = powf(a, d); break;
            case 71: z = extreme(a, d, true); break;
            case 72: z = extreme(a, d, false); break;
            case 73: z = atan2f(a, d); break;
            case 74: z = a == d ? a + 0.6931471805599453f
                                : extreme(a, d, true) + log1pf(expf(-fabsf(a - d))); break;
            case 75: z = extreme(extreme(a, d, true), read<float>(c, ci), false); break;
            case 76: {
                float gate = extreme(a, p, false);
                float up = extreme(extreme(d, -p, true), p, false);
                z = (gate * sigmoid(q * gate)) * (up + r);
                break;
            }
        }
    } else {
        switch (op) {
            case 0: z = expf(a); break;
            case 1: z = sinf(a); break;
            case 2: z = cosf(a); break;
            case 3: z = a * sigmoid(a); break;
            case 4: z = a * (0.5f * erfcf(-a * 0.7071067811865475f)); break;
            case 5: z = fabsf(a); break;
            case 6: z = ceilf(a); break;
            case 7: z = floorf(a); break;
            case 8: z = rintf(a); break;
            case 9: z = truncf(a); break;
            case 10: z = float(int(a > 0.0f) - int(a < 0.0f)); break;
            case 11: z = -a; break;
            case 12: z = 1.0f / a; break;
            case 13: z = sqrtf(a); break;
            case 14: z = 1.0f / sqrtf(a); break;
            case 15: z = a * a; break;
            case 16: z = expm1f(a); break;
            case 17: z = logf(a); break;
            case 18: z = log1pf(a); break;
            case 19: z = tanf(a); break;
            case 20: z = sinhf(a); break;
            case 21: z = coshf(a); break;
            case 22: z = tanhf(a); break;
            case 23: z = asinf(a); break;
            case 24: z = acosf(a); break;
            case 25: z = atanf(a); break;
            case 26: z = asinhf(a); break;
            case 27: z = acoshf(a); break;
            case 28: z = atanhf(a); break;
            case 29: z = erff(a); break;
            case 30: z = erfinvf(a); break;
            case 31: z = sigmoid(a); break;
            case 32: z = isnan(a) ? p : isinf(a) ? (a < 0.0f ? r : q) : a; break;
            case 33: z = a < 0.0f ? 0.0f : a; break;
            case 34: z = a * (0.5f * (1.0f + tanhf(0.7978845608028654f * (a + 0.044715f * a * a * a)))); break;
            case 35: z = a * sigmoid(1.702f * a); break;
            case 36: z = float(a > 0.0f); break;
            case 37: z = a > 0.0f ? a : expm1f(a); break;
            case 38: z = hard_sigmoid(a); break;
            case 39: z = a * hard_sigmoid(a); break;
            case 40: z = extreme(a, 0.0f, true) + log1pf(expf(-fabsf(a))); break;
            case 41: z = a < 0.0f ? p * a : a; break;
            case 42: z = a > 0.0f ? q * a * a + r * a
                                   : (expm1f(extreme(a, t, false)) - a) * p + r * a; break;
            case 43: z = a * p; break;
            case 44: z = col <= width - queries + row % queries ? a : -INFINITY; break;
            case 45: {
                uint32_t last = width - queries + row % queries;
                z = col <= last && last - col < uint32_t(p) ? a : -INFINITY;
                break;
            }
        }
    }
    write(y, i, z);
}
