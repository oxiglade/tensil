template <unsigned R, unsigned C>
__device__ __forceinline__ void
project(const unsigned short *weights, const float *input,
        const float *residual, float *output, unsigned inputs, unsigned outputs,
        unsigned count, unsigned fused) {
  __shared__ float w[C][33], x[R][33];
  unsigned tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  unsigned cols = (outputs - 1) / C + 1, rows = count / outputs;
  unsigned col = blockIdx.x % cols * C, row = blockIdx.x / cols * R;
  float sum = 0;
  for (unsigned k = 0;;) {
    unsigned n = min(inputs - k, 32u);
    for (unsigned c = warp; c < C; c += 4) {
      if (c < outputs - col && lane < n) {
        auto bits = weights[(unsigned long long)(col + c) * inputs + k + lane];
        w[c][lane] = __uint_as_float((unsigned)bits << 16);
      }
    }
    for (unsigned r = warp; r < R; r += 4) {
      if (r < rows - row && lane < n)
        x[r][lane] = input[(unsigned long long)(row + r) * inputs + k + lane];
    }
    __syncthreads();
    if (tid % C < outputs - col && tid / C < rows - row) {
      if (n == 32) {
#pragma unroll
        for (unsigned j = 0; j < 32; ++j)
          sum = __fadd_rn(sum, __fmul_rn(w[tid % C][j], x[tid / C][j]));
      } else {
        for (unsigned j = 0; j < n; ++j)
          sum = __fadd_rn(sum, __fmul_rn(w[tid % C][j], x[tid / C][j]));
      }
    }
    if (n == inputs - k)
      break;
    __syncthreads();
    k += 32;
  }
  if (tid % C < outputs - col && tid / C < rows - row) {
    unsigned i = (row + tid / C) * outputs + col + tid % C;
    if (fused & 1)
      sum = fmaxf(__fadd_rn(sum, residual[i]), 0.0f);
    output[i] = sum;
  }
}

extern "C" __global__ void dense_prefill(const unsigned short *w,
                                         const float *x, const float *r,
                                         float *y, unsigned k, unsigned c,
                                         unsigned count, unsigned f) {
  project<8, 16>(w, x, r, y, k, c, count, f);
}

extern "C" __global__ void dense_decode(const unsigned short *w, const float *x,
                                        const float *r, float *y, unsigned k,
                                        unsigned c, unsigned count,
                                        unsigned f) {
  project<1, 128>(w, x, r, y, k, c, count, f);
}
extern "C" __global__ void dense_prefill16(const unsigned short *w,
                                           const float *x, const float *r,
                                           float *y, unsigned k, unsigned c,
                                           unsigned count, unsigned fused) {
  __shared__ float weights[16][33], inputs[16][33];
  unsigned tid = threadIdx.x, lane = tid % 32;
  unsigned col = blockIdx.x % (c / 16) * 16, row = blockIdx.x / (c / 16) * 16;
  float first = 0, second = 0;
  for (unsigned i = 0; i < k; i += 32) {
#pragma unroll
    for (unsigned j = tid / 32; j < 16; j += 4) {
      auto bits = w[(unsigned long long)(col + j) * k + i + lane];
      weights[j][lane] = __uint_as_float((unsigned)bits << 16);
      inputs[j][lane] = x[(unsigned long long)(row + j) * k + i + lane];
    }
    __syncthreads();
#pragma unroll
    for (unsigned j = 0; j < 32; ++j) {
      float a = weights[tid % 16][j];
      first = __fadd_rn(first, __fmul_rn(a, inputs[tid / 16][j]));
      second = __fadd_rn(second, __fmul_rn(a, inputs[8 + tid / 16][j]));
    }
    __syncthreads();
  }
  unsigned out = (row + tid / 16) * c + col + tid % 16;
  if (fused & 1) {
    first = fmaxf(__fadd_rn(first, r[out]), 0.0f);
    second = fmaxf(__fadd_rn(second, r[out + 8 * c]), 0.0f);
  }
  y[out] = first;
  y[out + 8 * c] = second;
}
// Adapted from llama.cpp mul_mat_vec_f (BF16, single row):
// https://github.com/ggml-org/llama.cpp/blob/5917b39ff7b58a808eced9d5c3d63b06f57d6972/ggml/src/ggml-cuda/mmvf.cu
// Copyright (c) 2023-2026 The ggml authors. MIT; see THIRD_PARTY_NOTICES.
extern "C" __global__ void dense_decode_k(const ushort2 *weights,
                                          const float2 *x,
                                          const float *residual, float *out,
                                          unsigned inputs, unsigned outputs,
                                          unsigned count, unsigned flags) {
  const unsigned pairs = inputs / 2, row = blockIdx.x, tid = threadIdx.x;
  weights += (unsigned long long)row * pairs;
  float sum = 0;
  for (unsigned i = tid; i < pairs; i += 256) {
    const ushort2 w = weights[i];
    const float2 v = x[i];
    sum = __fmaf_rn(__uint_as_float((unsigned)w.x << 16), v.x, sum);
    sum = __fmaf_rn(__uint_as_float((unsigned)w.y << 16), v.y, sum);
  }
  for (int d = 16; d; d >>= 1)
    sum += __shfl_down_sync(0xffffffff, sum, d);
  __shared__ float warps[8];
  if (!(tid % 32))
    warps[tid / 32] = sum;
  __syncthreads();
  if (tid < 32) {
    sum = tid < 8 ? warps[tid] : 0;
    for (int d = 4; d; d >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, d);
    if (!tid)
      out[row] = flags & 1 ? fmaxf(sum + residual[row], 0.0f) : sum;
  }
}
template <unsigned M, unsigned N>
__device__ __forceinline__ void tile32(const unsigned short *w, const float *x,
                                       const float *r, float *y, unsigned k,
                                       unsigned c, unsigned f) {
  __shared__ float a[16][M + 1], b[16][N + 1];
  unsigned t = threadIdx.x, cx = blockIdx.x % (c / N) * N,
           rx = blockIdx.x / (c / N) * M;
  unsigned rr = t / 16, cc = t % 16;
  float acc[M / 8][N / 16] = {};
  for (unsigned p = 0; p < k; p += 16) {
    for (unsigned n = t / 16; n < N; n += 8) {
      unsigned h = w[(size_t)(cx + n) * k + p + cc];
      b[cc][n] = __uint_as_float(h << 16);
    }
    for (unsigned m = rr; m < M; m += 8)
      a[cc][m] = x[(size_t)(rx + m) * k + p + cc];
    __syncthreads();
#pragma unroll
    for (unsigned z = 0; z < 16; z++) {
#pragma unroll
      for (unsigned i = 0; i < M / 8; i++) {
        float v = a[z][rr + 8 * i];
#pragma unroll
        for (unsigned j = 0; j < N / 16; j++)
          acc[i][j] = __fmaf_rn(v, b[z][cc + 16 * j], acc[i][j]);
      }
    }
    __syncthreads();
  }
  for (unsigned i = 0; i < M / 8; i++)
    for (unsigned j = 0; j < N / 16; j++) {
      unsigned pos = (rx + rr + 8 * i) * c + cx + cc + 16 * j;
      y[pos] = f & 1 ? fmaxf(acc[i][j] + r[pos], 0.0f) : acc[i][j];
    }
}
#define PREFILL(name, m, n)                                                    \
  extern "C" __global__ void name(const unsigned short *w, const float *x,     \
                                  const float *r, float *y, unsigned k,        \
                                  unsigned c, unsigned count, unsigned f) {    \
    tile32<m, n>(w, x, r, y, k, c, f);                                         \
  }
PREFILL(prefill32x64, 32, 64)
