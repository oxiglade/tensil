extern "C" __global__ void gated32(const float *x, const unsigned short *gate,
                                   const unsigned short *up, float *y) {
  __shared__ float a[32][33], w[2][32][65];
  int t = threadIdx.x, p = t >> 7, l = t & 127, col = 64 * blockIdx.x;
  auto weight = p ? up : gate;
  float acc[4][4] = {};
  for (int k = 0; k < 1536; k += 32) {
    for (int s = t; s < 1024; s += 256)
      a[s & 31][s >> 5] = x[(s >> 5) * 1536 + k + (s & 31)];
    for (int s = l; s < 2048; s += 128)
      w[p][s & 31][s >> 5] = __uint_as_float(
          unsigned(weight[(col + (s >> 5)) * 1536 + k + (s & 31)]) << 16);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < 32; q++) {
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++)
          acc[i][j] = __fmaf_rn(a[q][(l >> 4) + 8 * i],
                                w[p][q][(l & 15) + 16 * j], acc[i][j]);
      }
    }
    __syncthreads();
  }
  __shared__ float gates[128][4][4];
  if (!p) {
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++)
        gates[l][i][j] = acc[i][j];
  }
  __syncthreads();
  if (p)
    for (int i = 0; i < 4; i++)
      for (int j = 0; j < 4; j++) {
        float g = gates[l][i][j], e = expf(-fabsf(g));
        y[((l >> 4) + 8 * i) * 8960 + col + (l & 15) + 16 * j] =
            (g * ((g < 0 ? e : 1.f) / (1.f + e))) * acc[i][j];
      }
}
extern "C" __global__ void actmul(const float4 *g, const float4 *u, float4 *y,
                                  unsigned count) {
  unsigned i = blockIdx.x * 256 + threadIdx.x;
  if (i >= count)
    return;
  float4 z = g[i], v = u[i];
  float *a = (float *)&z, *b = (float *)&v;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    float e = expf(-fabsf(a[k]));
    a[k] = (a[k] * ((a[k] < 0 ? e : 1.f) / (1.f + e))) * b[k];
  }
  y[i] = z;
}
