// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE view.cu -o view.ptx
#include <stdint.h>

struct RunSize { uint32_t rows, width, rank, shape[16], strides[16]; };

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
