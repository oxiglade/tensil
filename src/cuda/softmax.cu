#include <math.h>

extern "C" __global__ void causal_softmax(const float *x, float *y,
                                          unsigned width, unsigned queries,
                                          float scale) {
  unsigned lane = threadIdx.x, row = blockIdx.x;
  x += (unsigned long long)row * width;
  y += (unsigned long long)row * width;
  unsigned last = width - queries + row % queries;
  float a = lane <= last ? x[lane] * scale : -INFINITY;
  float b = lane + 256 <= last ? x[lane + 256] * scale : -INFINITY;
  float c = lane + 512 <= last ? x[lane + 512] * scale : -INFINITY;
  __shared__ float s[256];
  s[lane] = fmaxf(fmaxf(a, b), c);
  __syncthreads();
  for (unsigned d = 128; d; d /= 2) {
    if (lane < d)
      s[lane] = fmaxf(s[lane], s[lane + d]);
    __syncthreads();
  }
  float maximum = s[0];
  a = expf(a - maximum);
  b = expf(b - maximum);
  c = expf(c - maximum);
  __syncthreads();
  s[lane] = (a + b) + c;
  __syncthreads();
  for (unsigned d = 128; d; d /= 2) {
    if (lane < d)
      s[lane] += s[lane + d];
    __syncthreads();
  }
  if (lane < width)
    y[lane] = a / s[0];
  if (lane + 256 < width)
    y[lane + 256] = b / s[0];
  if (lane + 512 < width)
    y[lane + 512] = c / s[0];
}
