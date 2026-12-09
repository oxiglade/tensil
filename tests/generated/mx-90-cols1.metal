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
[[max_total_threads_per_threadgroup(64)]] [[kernel]] void project_mx_vec(device float_4 const* const v1 [[buffer(0)]], device float * const v5 [[buffer(3)]], device uint8_t const* const v9 [[buffer(5)]], device uint16_t const* const v13 [[buffer(2)]], uint32_t const v17 [[thread_index_in_simdgroup]], uint3 const threadgroup_position_in_grid_v183 [[threadgroup_position_in_grid]]) {
bool inv_terminate_flag_v172_store = true;
thread bool * inv_terminate_flag_v172 = &inv_terminate_flag_v172_store;uint32_t const v184 = threadgroup_position_in_grid_v183[0];
float const v19 = 0;
float v173_store;
thread float * v173 = &v173_store;*v173 = v19;
uint32_t v174_store;
thread uint32_t * v174 = &v174_store;*v174 = v17;
bool inv_break_flag_v175_store = true;
thread bool * inv_break_flag_v175 = &inv_break_flag_v175_store;while([&]{
uint32_t const v23 = *v174;
uint32_t const v24 = 720;
bool const v25 = v23 < v24;
return v25;
}()) {
bool inv_continue_flag_v176_store = true;
thread bool * inv_continue_flag_v176 = &inv_continue_flag_v176_store;uint32_t const v28 = 720;
uint32_t const v29 = v184 * v28;
uint32_t const v30 = *v174;
uint32_t const v31 = v29 + v30;
uint32_t const v32 = 8;
uint32_t const v33 = v31 / v32;
uint32_t const v34 = uint32_t(v33);
device uint8_t const* const v38 = &v9[v34];
uint8_t const v39 = *v38;
uint32_t const v40 = uint32_t(v39);
uint32_t const v41 = 23;
uint32_t const v42 = v40 << v41;
float const v43 = reinterpret_cast<const thread float&>(v42);
uint32_t const v44 = uint32_t(v31);
device uint16_t const* const v48 = &v13[v44];
uint16_t const v49 = *v48;
float_4 const v51 = float_4{v19, v19, v19, v19};
bool inv_break_flag_v179_store = true;
thread bool * inv_break_flag_v179 = &inv_break_flag_v179_store;bool inv_continue_flag_v180_store = true;
thread bool * inv_continue_flag_v180 = &inv_continue_flag_v180_store;uint32_t const v57 = uint32_t(v49);
uint32_t const v60 = 15;
uint32_t const v61 = v57 & v60;
uint32_t const v62 = 7;
uint32_t const v63 = v61 & v62;
uint32_t const v64 = 4;
uint32_t const v65 = v63 * v64;
uint32_t const v66 = 3362009616;
uint32_t const v67 = v66 >> v65;
uint32_t const v69 = v67 & v60;
float const v70 = float(v69);
float const v71 = 0.5;
float const v72 = v70 * v71;
bool const v74 = v61 >= v32;
float const v75 = -v72;
float const v76 = v74 ? v75 : v72;
float const v77 = v76 * v43;
float_4 const v79 = [&]{
float_4 tmp = v51;
tmp.i_0 = v77;
return tmp;
}();
uint32_t const v82 = v57 >> v64;
uint32_t const v84 = v82 & v60;
uint32_t const v86 = v84 & v62;
uint32_t const v88 = v86 * v64;
uint32_t const v90 = v66 >> v88;
uint32_t const v92 = v90 & v60;
float const v93 = float(v92);
float const v95 = v93 * v71;
bool const v97 = v84 >= v32;
float const v98 = -v95;
float const v99 = v97 ? v98 : v95;
float const v100 = v99 * v43;
float_4 const v102 = [&]{
float_4 tmp = v79;
tmp.i_1 = v100;
return tmp;
}();
uint32_t const v105 = v57 >> v32;
uint32_t const v107 = v105 & v60;
uint32_t const v109 = v107 & v62;
uint32_t const v111 = v109 * v64;
uint32_t const v113 = v66 >> v111;
uint32_t const v115 = v113 & v60;
float const v116 = float(v115);
float const v118 = v116 * v71;
bool const v120 = v107 >= v32;
float const v121 = -v118;
float const v122 = v120 ? v121 : v118;
float const v123 = v122 * v43;
float_4 const v125 = [&]{
float_4 tmp = v102;
tmp.i_2 = v123;
return tmp;
}();
uint32_t const v127 = 12;
uint32_t const v128 = v57 >> v127;
uint32_t const v130 = v128 & v60;
uint32_t const v132 = v130 & v62;
uint32_t const v134 = v132 * v64;
uint32_t const v136 = v66 >> v134;
uint32_t const v138 = v136 & v60;
float const v139 = float(v138);
float const v141 = v139 * v71;
bool const v143 = v130 >= v32;
float const v144 = -v141;
float const v145 = v143 ? v144 : v141;
float const v146 = v145 * v43;
float_4 const v148 = [&]{
float_4 tmp = v125;
tmp.i_3 = v146;
return tmp;
}();
uint32_t const v149 = *v174;
uint32_t const v150 = uint32_t(v149);
device float_4 const* const v154 = &v1[v150];
float_4 const v155 = *v154;
float const v157 = dot(reinterpret_cast<const thread float4&>(v148), reinterpret_cast<const thread float4&>(v155));
float const v158 = *v173;
float const v159 = v158 + v157;
*v173 = v159;
uint32_t const v161 = 32;
uint32_t const v162 = v149 + v161;
*v174 = v162;
}
float const v163 = *v173;
float const v164 = simd_sum(v163);
uint32_t const v165 = 0;
bool const v166 = v17 == v165;
if(v166) {
uint32_t const v167 = uint32_t(v184);
device float * const v171 = &v5[v167];
*v171 = v164;
}
return;
}
