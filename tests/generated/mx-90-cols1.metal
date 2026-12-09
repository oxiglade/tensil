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
struct alignas(16) float_4 { float i_0; float i_1; float i_2; float i_3; };

struct info_st {
    
};
[[max_total_threads_per_threadgroup(64)]] [[kernel]] void project_mx_vec(device float_4 const* const v1 [[buffer(0)]], device float * const v5 [[buffer(3)]], device uint8_t const* const v9 [[buffer(5)]], device uint16_t const* const v13 [[buffer(2)]], uint32_t const v17 [[thread_index_in_simdgroup]], uint3 const threadgroup_position_in_grid_v175 [[threadgroup_position_in_grid]]) {
alignas(4) threadgroup char v162[64];
bool inv_terminate_flag_v164_store = true;
thread bool * inv_terminate_flag_v164 = &inv_terminate_flag_v164_store;threadgroup array<float, 16> * const v163 = reinterpret_cast<threadgroup array<float, 16> *>(&v162[0]);
uint32_t const v22 = 16;
bool const v23 = v17 < v22;
if(v23) {
uint32_t const v24 = 7;
uint32_t const v25 = v17 & v24;
uint32_t const v26 = 4;
uint32_t const v27 = v25 * v26;
uint32_t const v28 = 3362009616;
uint32_t const v29 = v28 >> v27;
uint32_t const v30 = 15;
uint32_t const v31 = v29 & v30;
float const v32 = float(v31);
float const v33 = 0.5;
float const v34 = v32 * v33;
uint32_t const v35 = 8;
bool const v36 = v17 >= v35;
float const v37 = -v34;
float const v38 = v36 ? v37 : v34;
uint32_t const v39 = uint32_t(v17);
threadgroup float * const v43 = &(*v163)[v39];
*v43 = v38;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
uint32_t const v176 = threadgroup_position_in_grid_v175[0];
float const v45 = 0;
float v165_store;
thread float * v165 = &v165_store;*v165 = v45;
uint32_t v166_store;
thread uint32_t * v166 = &v166_store;*v166 = v17;
bool inv_break_flag_v167_store = true;
thread bool * inv_break_flag_v167 = &inv_break_flag_v167_store;while([&]{
uint32_t const v49 = *v166;
uint32_t const v50 = 720;
bool const v51 = v49 < v50;
return v51;
}()) {
bool inv_continue_flag_v168_store = true;
thread bool * inv_continue_flag_v168 = &inv_continue_flag_v168_store;uint32_t const v54 = 720;
uint32_t const v55 = v176 * v54;
uint32_t const v56 = *v166;
uint32_t const v57 = v55 + v56;
uint32_t const v58 = 8;
uint32_t const v59 = v57 / v58;
uint32_t const v60 = uint32_t(v59);
device uint8_t const* const v64 = &v9[v60];
uint8_t const v65 = *v64;
uint32_t const v66 = uint32_t(v65);
uint32_t const v67 = 23;
uint32_t const v68 = v66 << v67;
float const v69 = reinterpret_cast<const thread float&>(v68);
uint32_t const v70 = uint32_t(v57);
device uint16_t const* const v74 = &v13[v70];
uint16_t const v75 = *v74;
float_4 const v77 = float_4{v45, v45, v45, v45};
bool inv_break_flag_v171_store = true;
thread bool * inv_break_flag_v171 = &inv_break_flag_v171_store;bool inv_continue_flag_v172_store = true;
thread bool * inv_continue_flag_v172 = &inv_continue_flag_v172_store;uint32_t const v83 = uint32_t(v75);
uint32_t const v86 = 15;
uint32_t const v87 = v83 & v86;
uint32_t const v88 = uint32_t(v87);
threadgroup float * const v92 = &(*v163)[v88];
float const v93 = *v92;
float const v94 = v93 * v69;
float_4 const v96 = [&]{
float_4 tmp = v77;
tmp.i_0 = v94;
return tmp;
}();
uint32_t const v98 = 4;
uint32_t const v99 = v83 >> v98;
uint32_t const v101 = v99 & v86;
uint32_t const v102 = uint32_t(v101);
threadgroup float * const v106 = &(*v163)[v102];
float const v107 = *v106;
float const v108 = v107 * v69;
float_4 const v110 = [&]{
float_4 tmp = v96;
tmp.i_1 = v108;
return tmp;
}();
uint32_t const v113 = v83 >> v58;
uint32_t const v115 = v113 & v86;
uint32_t const v116 = uint32_t(v115);
threadgroup float * const v120 = &(*v163)[v116];
float const v121 = *v120;
float const v122 = v121 * v69;
float_4 const v124 = [&]{
float_4 tmp = v110;
tmp.i_2 = v122;
return tmp;
}();
uint32_t const v126 = 12;
uint32_t const v127 = v83 >> v126;
uint32_t const v129 = v127 & v86;
uint32_t const v130 = uint32_t(v129);
threadgroup float * const v134 = &(*v163)[v130];
float const v135 = *v134;
float const v136 = v135 * v69;
float_4 const v138 = [&]{
float_4 tmp = v124;
tmp.i_3 = v136;
return tmp;
}();
uint32_t const v139 = *v166;
uint32_t const v140 = uint32_t(v139);
device float_4 const* const v144 = &v1[v140];
float_4 const v145 = *v144;
float const v147 = dot(reinterpret_cast<const thread float4&>(v138), reinterpret_cast<const thread float4&>(v145));
float const v148 = *v165;
float const v149 = v148 + v147;
*v165 = v149;
uint32_t const v151 = 32;
uint32_t const v152 = v139 + v151;
*v166 = v152;
}
float const v153 = *v165;
float const v154 = simd_sum(v153);
uint32_t const v155 = 0;
bool const v156 = v17 == v155;
if(v156) {
uint32_t const v157 = uint32_t(v176);
device float * const v161 = &v5[v157];
*v161 = v154;
}
return;
}
