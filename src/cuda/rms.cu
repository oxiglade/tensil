extern "C" __global__ void treerms(const float *x, float *y, unsigned width,
                                   float eps) {
  unsigned t = threadIdx.x;
  x += (unsigned long long)width * blockIdx.x;
  y += (unsigned long long)width * blockIdx.x;
  double p = 0.;
  for (unsigned j = t; j < width; j += 256) {
    double v = x[j];
    p = __dadd_rn(p, __dmul_rn(v, v));
  }
  for (int d = 16; d; d >>= 1)
    p += __shfl_down_sync(~0u, p, d);
  __shared__ double sh[8];
  if (!(t % 32))
    sh[t / 32] = p;
  __syncthreads();
  if (t < 32) {
    p = t < 8 ? sh[t] : 0.;
    for (int d = 4; d; d >>= 1)
      p += __shfl_down_sync(~0u, p, d);
    if (!t)
      sh[0] = __dsqrt_rn(__dadd_rn(__ddiv_rn(p, (double)width), eps));
  }
  __syncthreads();
  for (unsigned j = t; j < width; j += 256)
    y[j] = __double2float_rn(__ddiv_rn(double(x[j]), sh[0]));
}
