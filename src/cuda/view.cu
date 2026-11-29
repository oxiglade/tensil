// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE view.cu -o view.ptx
#include "run_size.cuh"

extern "C" __global__ void view_copy(const void *input, void *output, RunSize size,
                                     uint32_t element_bytes) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size.rows) return;
    uint64_t source = 0;
    uint32_t index = i;
    for (uint32_t axis = size.rank; axis > 0; --axis) {
        uint32_t n = size.shape[axis - 1];
        source += uint64_t(index % n) * size.strides[axis - 1];
        index /= n;
    }
    if (element_bytes == 1)
        static_cast<uint8_t *>(output)[i] = static_cast<const uint8_t *>(input)[source];
    else if (element_bytes == 2)
        static_cast<uint16_t *>(output)[i] = static_cast<const uint16_t *>(input)[source];
    else
        static_cast<uint32_t *>(output)[i] = static_cast<const uint32_t *>(input)[source];
}

extern "C" __global__ void concat_rows(const void *a, const void *b, const void *c, void *out,
                                      RunSize size, uint32_t bytes) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size.rows) return;
    uint32_t col = i % size.width, row = i / size.width, width = size.strides[0];
    const void *src = a;
    if (col >= width) {
        col -= width; width = size.strides[1]; src = b;
        if (col >= width) { col -= width; width = size.strides[2]; src = c; }
    }
    uint32_t j = row * width + col;
    if (bytes == 4) static_cast<uint32_t *>(out)[i] = static_cast<const uint32_t *>(src)[j];
    else if (bytes == 2) static_cast<uint16_t *>(out)[i] = static_cast<const uint16_t *>(src)[j];
    else static_cast<uint8_t *>(out)[i] = static_cast<const uint8_t *>(src)[j];
}
