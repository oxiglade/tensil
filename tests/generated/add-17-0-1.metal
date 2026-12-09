#pragma STDC FP_CONTRACT OFF

#include <metal_stdlib>
using namespace metal;
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned long int uint64_t;
typedef signed char int8_t;
typedef signed short int16_t;
typedef signed int int32_t;
typedef signed long int int64_t;

struct info_st {
    
};
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void broadcast_add(device float const* const v1 [[buffer(0)]], device float * const v5 [[buffer(1)]], device float const* const v9 [[buffer(2)]], uint3 const thread_position_in_grid_v45 [[thread_position_in_grid]]) {
bool inv_terminate_flag_v43_store = true;
thread bool * inv_terminate_flag_v43 = &inv_terminate_flag_v43_store;uint32_t const v46 = thread_position_in_grid_v45[0];
uint32_t const v14 = 4294967295;
bool const v15 = v46 < v14;
if(v15) {
uint32_t const v16 = 17;
uint32_t const v21 = v46 % v16;
uint32_t const v25 = uint32_t(v46);
device float const* const v29 = &v1[v25];
float const v30 = *v29;
uint32_t const v31 = uint32_t(v21);
device float const* const v35 = &v9[v31];
float const v36 = *v35;
float const v37 = v30 + v36;
device float * const v42 = &v5[v25];
*v42 = v37;
}
return;
}
