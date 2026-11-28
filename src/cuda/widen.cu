extern "C" __global__ void widen(const ushort4 *src, uint4 *dst,
                                 unsigned count) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += gridDim.x * blockDim.x) {
    auto v = src[i];
    dst[i] = make_uint4(unsigned(v.x) << 16, unsigned(v.y) << 16,
                        unsigned(v.z) << 16, unsigned(v.w) << 16);
  }
}
extern "C" __global__ void widet(const unsigned short *w, float *y, unsigned k,
                                 unsigned n) {
  __shared__ float tile[32][33];
  unsigned ix = blockIdx.x * 32 + threadIdx.x,
           iy = blockIdx.y * 32 + threadIdx.y;
  for (int i = 0; i < 32; i += 8)
    tile[threadIdx.y + i][threadIdx.x] =
        __uint_as_float(unsigned(w[(iy + i) * k + ix]) << 16);
  __syncthreads();
  ix = blockIdx.y * 32 + threadIdx.x;
  iy = blockIdx.x * 32 + threadIdx.y;
  for (int i = 0; i < 32; i += 8)
    y[(iy + i) * n + ix] = tile[threadIdx.x][threadIdx.y + i];
}
extern "C" __global__ void transpose_f32(const float *w, float *y, unsigned k,
                                         unsigned n) {
  __shared__ float tile[32][33];
  unsigned ix = blockIdx.x * 32 + threadIdx.x,
           iy = blockIdx.y * 32 + threadIdx.y;
  for (int i = 0; i < 32; i += 8)
    tile[threadIdx.y + i][threadIdx.x] = w[(iy + i) * k + ix];
  __syncthreads();
  ix = blockIdx.y * 32 + threadIdx.x;
  iy = blockIdx.x * 32 + threadIdx.y;
  for (int i = 0; i < 32; i += 8)
    y[(iy + i) * n + ix] = tile[threadIdx.x][threadIdx.y + i];
}
extern "C" __global__ void gated_t(const float *g, const float *u, float *y) {
  const unsigned k = 512, n = 8960;
  __shared__ float tile[32][33];
  unsigned ix = blockIdx.x * 32 + threadIdx.x,
           iy = blockIdx.y * 32 + threadIdx.y;
  for (int i = 0; i < 32; i += 8) {
    unsigned j = (iy + i) * k + ix;
    float a = g[j], e = expf(-fabsf(a));
    tile[threadIdx.y + i][threadIdx.x] =
        (a * ((a < 0 ? e : 1.f) / (1.f + e))) * u[j];
  }
  __syncthreads();
  ix = blockIdx.y * 32 + threadIdx.x;
  iy = blockIdx.x * 32 + threadIdx.y;
  for (int i = 0; i < 32; i += 8)
    y[(iy + i) * n + ix] = tile[threadIdx.x][threadIdx.y + i];
}
