// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE embedding.cu -o embedding.ptx
#include <stdint.h>

struct Embedding { uint32_t width, vocab, format; };

extern "C" __global__ void embedding(const uint32_t *ids, const uint8_t *w, float *dst,
                                     uint32_t *status, Embedding s, uint32_t count) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t id = ids[i / s.width], col = i % s.width;
    if (id >= s.vocab) {
        if (!col) atomicExch(status, 1u);
        dst[i] = 0.f;
        return;
    }
    uint64_t k = uint64_t(id) * s.width + col;
    if (s.format == 0) dst[i] = reinterpret_cast<const float *>(w)[k];
    else if (s.format == 1) dst[i] = __uint_as_float(uint32_t(reinterpret_cast<const uint16_t *>(w)[k]) << 16);
    else if (s.format <= 8) {
        uint32_t bits = s.format, sign = 1u << (bits - 1);
        uint64_t stride = (uint64_t(s.width) * bits + 7) / 8, bit = uint64_t(col) * bits;
        auto p = w + uint64_t(s.vocab) * 4 + id * stride + bit / 8;
        uint32_t pair = p[0];
        if ((bit % 8) + bits > 8) pair |= uint32_t(p[1]) << 8;
        uint32_t code = (pair >> (bit % 8)) & (2 * sign - 1);
        dst[i] = float(int(code ^ sign) - int(sign)) * reinterpret_cast<const float *>(w)[id];
    } else {
        bool nv = s.format == 10;
        auto codes = w + (nv ? 128 * sizeof(float) : 0);
        auto scales = codes + uint64_t(s.vocab) * s.width / 2;
        uint32_t e = scales[k / (nv ? 16 : 32)];
        float scale = nv ? reinterpret_cast<const float *>(w)[e] : __uint_as_float(e << 23);
        uint32_t n = (codes[k / 2] >> ((k % 2) * 4)) & 15;
        float v = float((0xc8643210u >> (4 * (n & 7))) & 15) * .5f;
        dst[i] = ((n & 8) ? -v : v) * scale;
    }
}
