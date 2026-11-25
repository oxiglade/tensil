constant uint format [[function_constant(0)]]; // packed, folded INT8, dense FP32
constant uint tile [[function_constant(1)]];

kernel void unpack(device const uchar *codes [[buffer(0)]], device const uchar *scales [[buffer(1)]], device char *scratch [[buffer(2)]], constant uint4 &d [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    uint count = d.y * d.z * 32;
    if (i >= count / 2) return;
    uint base = uchar(scratch[count + i / (16*d.y)]);
    int factor = 1 << (scales[i / 16] - base);
    uchar pair = codes[i];
    scratch[2*i] = char(int(e2m1[pair & 15] * 2.f) * factor);
    scratch[2*i+1] = char(int(e2m1[pair >> 4] * 2.f) * factor);
}

kernel void reuse(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]], device const uchar *scales [[buffer(2)]], device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]], uint2 p [[thread_position_in_grid]]) {
    uint k = d.y * 32, first = p.y * tile;
    if (p.x >= d.z || first >= d.x) return;
    float sums[8] = {};
    float rowScale = 1.f;
    if (format == 1) rowScale = as_type<float>((uint(w[d.z*k + p.x])-1) << 23);
    for (uint g = 0; g < d.y; ++g) {
        uint block = p.x*d.y + g;
        float scale = 1.f;
        if (format == 0) scale = as_type<float>(uint(scales[block]) << 23);
        for (uint j = 0; j < 16; ++j) {
            uint pair = block*16+j;
            float a, b;
            if (format == 0) {
                uchar v = w[pair];
                a = e2m1[v & 15] * scale;
                b = e2m1[v >> 4] * scale;
            } else if (format == 1) {
                a = float(as_type<char>(w[2*pair])) * rowScale;
                b = float(as_type<char>(w[2*pair+1])) * rowScale;
            } else {
                device const float *dense = reinterpret_cast<device const float *>(w);
                a = dense[2*pair];
                b = dense[2*pair+1];
            }
            for (uint t = 0; t < tile; ++t) {
                if (first+t < d.x) {
                    uint i = (first+t)*k + g*32 + 2*j;
                    sums[t] += a*x[i];
                    sums[t] += b*x[i+1];
                }
            }
        }
    }
    for (uint t = 0; t < tile && first+t < d.x; ++t) y[(first+t)*d.z + p.x] = sums[t];
}

#include <metal_simdgroup_matrix>

kernel void blocked_project(device const float4 *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                          device const uchar *scales [[buffer(2)]],
                          device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.y * 32, col = group.x * 64, k4 = d.y * 8;
    threadgroup float4 xs[32][9], ws[64][9];
    simdgroup_float8x8 sums[2][4];
    for (uint i=0; i<2; ++i) for (uint j=0; j<4; ++j) sums[i][j] = simdgroup_float8x8(0.f);
    uint r = (sg / 2) * 16, c = (sg % 2) * 32;
    for (uint k=0; k<k4; k+=8) {
        for (uint t=tid; t<32*8; t+=128) {
            uint rr = row+t/8;
            xs[t/8][t%8] = rr < d.x ? x[rr*k4+k+t%8] : float4(0.f);
        }
        for (uint t=tid; t<64*8; t+=128) {
            uint rr = col+t/8, p = rr*k4+k+t%8;
            float4 v;
            if (format == 0) {
                ushort u = reinterpret_cast<device const ushort *>(w)[p];
                float scale = as_type<float>(uint(scales[p/8]) << 23);
                v = float4(e2m1[u & 15], e2m1[(u>>4) & 15], e2m1[(u>>8) & 15], e2m1[u>>12]) * scale;
            } else if (format == 1) {
                float scale = as_type<float>((uint(w[d.z*k4*4+rr])-1) << 23);
                v = float4(reinterpret_cast<device const char4 *>(w)[p]) * scale;
            } else v = reinterpret_cast<device const float4 *>(w)[p];
            ws[t/8][t%8] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint z=0; z<8; z+=2) {
            simdgroup_float8x8 a[2], b[4];
            for (uint i=0; i<2; ++i)
                simdgroup_load(a[i], reinterpret_cast<threadgroup float *>(&xs[r+8*i][z]), 36);
            for (uint j=0; j<4; ++j)
                simdgroup_load(b[j], reinterpret_cast<threadgroup float *>(&ws[c+8*j][z]), 36, ulong2(0), true);
            for (uint i=0; i<2; ++i) for (uint j=0; j<4; ++j)
                simdgroup_multiply_accumulate(sums[i][j], a[i], b[j], sums[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *tail = reinterpret_cast<threadgroup float *>(xs) + sg*64;
    for (uint i=0; i<2; ++i) {
        uint first = row+r+8*i;
        if (first >= d.x) continue;
        for (uint j=0; j<4; ++j) {
            device float *dst = y+first*d.z+col+c+8*j;
            if (first+8 <= d.x) simdgroup_store(sums[i][j], dst, d.z);
            else {
                simdgroup_store(sums[i][j], tail, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint p=lane; p<8*(d.x-first); p+=32) dst[(p/8)*d.z+p%8] = tail[p];
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
