// CUDA 12.9: nvcc -arch=compute_61 --ptx --fmad=false -U_GNU_SOURCE matmul.cu -o matmul.ptx
#include "run_size.cuh"

extern "C" __global__ void matmul(const float *lhs, const float *rhs, float *output, RunSize s) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.rows) return;
    uint32_t m_axis = s.rank - 2, n_axis = s.rank - 1;
    uint32_t n = s.shape[n_axis], m = s.shape[m_axis];
    uint32_t row = i / n, batch = row / m;
    uint64_t left = uint64_t(row % m) * s.strides[m_axis];
    uint64_t right = uint64_t(i % n) * s.rhs_strides[n_axis];
    for (uint32_t axis = m_axis; axis > 0; --axis) {
        uint32_t extent = s.shape[axis - 1];
        uint32_t coord = batch % extent;
        left += uint64_t(coord) * s.strides[axis - 1];
        right += uint64_t(coord) * s.rhs_strides[axis - 1];
        batch /= extent;
    }
    float sums[2] = {};
    for (uint32_t t = 0; t < s.width; ++t) {
        sums[t & 1] += lhs[left + uint64_t(t) * s.strides[n_axis]]
                     * rhs[right + uint64_t(t) * s.rhs_strides[m_axis]];
    }
    output[i] = sums[0] + sums[1];
}
