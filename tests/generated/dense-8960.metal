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
struct alignas(8) uint16_t_4 { uint16_t i_0; uint16_t i_1; uint16_t i_2; uint16_t i_3; };
struct alignas(16) float_4 { float i_0; float i_1; float i_2; float i_3; };

struct info_st {
    
};
[[max_total_threads_per_threadgroup(64)]] [[kernel]] void project_dense_vec(device float_4 const* const v1 [[buffer(0)]], device uint16_t_4 const* const v5 [[buffer(2)]], device float * const v9 [[buffer(3)]], uint32_t const v13 [[thread_index_in_simdgroup]], uint3 const threadgroup_position_in_grid_v135 [[threadgroup_position_in_grid]]) {
bool inv_terminate_flag_v101_store = true;
thread bool * inv_terminate_flag_v101 = &inv_terminate_flag_v101_store;uint32_t const v136 = threadgroup_position_in_grid_v135[0];
float const v15 = 0;
float_4 const v16 = float_4{v15, v15, v15, v15};
float_4 v102_store;
thread float_4 * v102 = &v102_store;*v102 = v16;
uint32_t v103_store;
thread uint32_t * v103 = &v103_store;*v103 = v13;
bool inv_break_flag_v104_store = true;
thread bool * inv_break_flag_v104 = &inv_break_flag_v104_store;while([&]{
uint32_t const v19 = *v103;
uint32_t const v20 = 2240;
bool const v21 = v19 < v20;
return v21;
}()) {
bool inv_continue_flag_v105_store = true;
thread bool * inv_continue_flag_v105 = &inv_continue_flag_v105_store;uint32_t const v24 = 2240;
uint32_t const v25 = v136 * v24;
uint32_t const v26 = *v103;
uint32_t const v27 = v25 + v26;
uint32_t const v28 = uint32_t(v27);
device uint16_t_4 const* const v32 = &v5[v28];
uint16_t_4 const v33 = *v32;
bool inv_break_flag_v108_store = true;
thread bool * inv_break_flag_v108 = &inv_break_flag_v108_store;bool inv_continue_flag_v109_store = true;
thread bool * inv_continue_flag_v109 = &inv_continue_flag_v109_store;uint16_t const v41 = v33.i_0;
uint32_t const v42 = uint32_t(v41);
uint32_t const v43 = 16;
uint32_t const v44 = v42 << v43;
float const v45 = reinterpret_cast<const thread float&>(v44);
uint16_t const v48 = v33.i_1;
uint32_t const v49 = uint32_t(v48);
uint32_t const v51 = v49 << v43;
float const v52 = reinterpret_cast<const thread float&>(v51);
uint16_t const v55 = v33.i_2;
uint32_t const v56 = uint32_t(v55);
uint32_t const v58 = v56 << v43;
float const v59 = reinterpret_cast<const thread float&>(v58);
uint16_t const v62 = v33.i_3;
uint32_t const v63 = uint32_t(v62);
uint32_t const v65 = v63 << v43;
float const v66 = reinterpret_cast<const thread float&>(v65);
uint32_t const v69 = *v103;
uint32_t const v70 = uint32_t(v69);
device float_4 const* const v74 = &v1[v70];
float_4 const v75 = *v74;
float_4 const v77 = *v102;
float const v110 = v75.i_0;
float const v112 = v77.i_0;
float const v113 = fma(v110, v45, v112);
float const v114 = v75.i_1;
float const v116 = v77.i_1;
float const v117 = fma(v114, v52, v116);
float const v118 = v75.i_2;
float const v120 = v77.i_2;
float const v121 = fma(v118, v59, v120);
float const v122 = v75.i_3;
float const v124 = v77.i_3;
float const v125 = fma(v122, v66, v124);
float_4 const v126 = float_4{v113, v117, v121, v125};
*v102 = v126;
uint32_t const v80 = 32;
uint32_t const v81 = v69 + v80;
*v103 = v81;
}
float_4 const v82 = *v102;
float const v83 = v82.i_0;
float const v85 = v82.i_1;
float const v86 = v83 + v85;
float const v88 = v82.i_2;
float const v90 = v82.i_3;
float const v91 = v88 + v90;
float const v92 = v86 + v91;
float const v93 = simd_sum(v92);
uint32_t const v94 = 0;
bool const v95 = v13 == v94;
if(v95) {
uint32_t const v96 = uint32_t(v136);
device float * const v100 = &v9[v96];
*v100 = v93;
}
return;
}
