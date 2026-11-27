static NSString *const tileShaderGeometry = @R"(
#include <metal_simdgroup_matrix>
template<uint rows>
inline void mlp_tile(device const float *x, device const Dense4 *w, device float *y,
                     uint4 d, uint2 g, uint tid, uint sg, threadgroup float4 *ws) {
    uint row = g.y*rows + (sg/2)*(rows/2), col = g.x*32, c = (sg%2)*16;
    simdgroup_float8x8 sums[rows/16][2];
    for (uint i=0; i<rows/16; ++i) for (uint j=0; j<2; ++j) sums[i][j] = simdgroup_float8x8(0.f);
    for (uint k=0; k<d.y; k+=64) {
        for (uint t=tid; t<512; t+=128)
            ws[(t/16)*17+t%16] = widen(w[(col+t/16)*(d.y/4)+k/4+t%16]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint z=0; z<64; z+=8) {
            simdgroup_float8x8 a[rows/16], b[2];
            for (uint i=0; i<rows/16; ++i) simdgroup_load(a[i],x+(row+8*i)*d.y+k+z,d.y);
            for (uint j=0; j<2; ++j) simdgroup_load(b[j],reinterpret_cast<threadgroup float *>(ws)+(c+8*j)*68+z,68,ulong2(0),true);
            for (uint i=0; i<rows/16; ++i) for (uint j=0; j<2; ++j) simdgroup_multiply_accumulate(sums[i][j],a[i],b[j],sums[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i=0; i<rows/16; ++i) for (uint j=0; j<2; ++j) simdgroup_store(sums[i][j],y+(row+8*i)*d.z+col+c+8*j,d.z);
}

kernel void mlp_k64(device const float *x [[buffer(0)]], device const Dense4 *w [[buffer(2)]],
                    device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 ws[32*17];
    if (d.x == 32) mlp_tile<32>(x,w,y,d,g,tid,sg,ws);
    else mlp_tile<64>(x,w,y,d,g,tid,sg,ws);
}
)";

static NSString *const expand16Shader = @R"(
#include <metal_simdgroup_matrix>
kernel void expand16(device const float *x [[buffer(0)]], device const Dense4 *w [[buffer(2)]],
                    device float *y [[buffer(3)]], constant uint4 &d [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
        threadgroup float4 ws[64*5];
        threadgroup float4 xs[64*5];
        uint lane=tid%32, r=((lane>>2)&4)+((lane>>1)&3), p=((lane>>2)&2)*2+(lane&1)*2;
        uint row=g.y*64, col=g.x*64, tm=(sg/2)*8, tn=(sg%2)*8;
        simdgroup_float8x8 sums[4][4];
#define EACH(X) X(0,0) X(0,1) X(0,2) X(0,3) X(1,3) X(1,2) X(1,1) X(1,0) X(2,0) X(2,1) X(2,2) X(2,3) X(3,3) X(3,2) X(3,1) X(3,0)
#define INIT(i,j) sums[i][j]=simdgroup_float8x8(0.f);
        EACH(INIT)
        for(uint k=0;k<d.y;k+=16){
            for(uint t=tid;t<256;t+=128){
                xs[(t/4)*5+t%4]=reinterpret_cast<device const float4 *>(x)[(row+t/4)*(d.y/4)+k/4+t%4];
                ws[(t/4)*5+t%4]=widen(w[(col+t/4)*(d.y/4)+k/4+t%4]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint z=0;z<16;z+=8){
                simdgroup_float8x8 a[4],b[4];
#define LOAD(i) simdgroup_load(a[i],reinterpret_cast<threadgroup float *>(xs)+(tm+16*i)*20+z,20); b[i].thread_elements()[0]=reinterpret_cast<threadgroup float *>(ws)[(tn+16*i+p)*20+z+r]; b[i].thread_elements()[1]=reinterpret_cast<threadgroup float *>(ws)[(tn+16*i+p+1)*20+z+r];
                LOAD(0) LOAD(1) LOAD(2) LOAD(3)
#define MMA(i,j) simdgroup_multiply_accumulate(sums[i][j],a[i],b[j],sums[i][j]);
                EACH(MMA)
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#define STORE(i,j) simdgroup_store(sums[i][j],y+(row+tm+16*i)*d.z+col+tn+16*j,d.z);
        EACH(STORE)
}
)";
