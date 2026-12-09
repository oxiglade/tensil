#pragma STDC FP_CONTRACT OFF
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned long long int uint64_t;
typedef signed char int8_t;
typedef signed short int16_t;
typedef signed int int32_t;
typedef signed long long int int64_t;

template <typename T, size_t N>
struct array {
    T data[N];
    __device__ T& operator[](size_t i) { return data[i]; }
    __device__ const T& operator[](size_t i) const { return data[i]; }
};


typedef struct CUtensorMap_st {
alignas(128) unsigned long long int opaque[16];
} CUtensorMap;

struct info_st {
    
};
extern "C" __global__ void __launch_bounds__(128)  broadcast_add(float const* const __restrict__ v1, float * const __restrict__ v5, float const* const __restrict__ v9, uint32_t const v13) {
bool inv_terminate_flag_v43_store = true;
bool * inv_terminate_flag_v43 = &inv_terminate_flag_v43_store;uint32_t const v44 = blockIdx.x;
uint32_t const v49 = 128;
uint32_t const v46 = v44 * v49;
uint32_t const v47 = threadIdx.x;
uint32_t const v48 = v46 + v47;
bool const v15 = v48 < v13;
if(v15) {
uint32_t const v16 = 17;
uint32_t const v21 = v48 % v16;
uint32_t const v25 = uint32_t(v48);
float const* const v29 = &v1[v25];
float const v30 = *v29;
uint32_t const v31 = uint32_t(v21);
float const* const v35 = &v9[v31];
float const v36 = *v35;
float const v37 = v30 + v36;
float * const v42 = &v5[v25];
*v42 = v37;
}
return;
}
