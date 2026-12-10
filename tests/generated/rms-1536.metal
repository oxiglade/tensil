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
[[max_total_threads_per_threadgroup(64)]] [[kernel]] void rms_ordered(device float const* const v1 [[buffer(0)]], device float * const v5 [[buffer(1)]], device uint32_t const* const v9 [[buffer(2)]], uint32_t const v13 [[thread_index_in_simdgroup]], uint3 const threadgroup_position_in_grid_v338 [[threadgroup_position_in_grid]]) {
alignas(4) threadgroup char v316[6144];
bool inv_terminate_flag_v318_store = true;
thread bool * inv_terminate_flag_v318 = &inv_terminate_flag_v318_store;uint32_t const v339 = threadgroup_position_in_grid_v338[0];
uint32_t const v15 = 1536;
uint32_t const v16 = v339 * v15;
uint32_t const v17 = 0;
uint32_t v319_store;
thread uint32_t * v319 = &v319_store;*v319 = v17;
uint32_t v320_store;
thread uint32_t * v320 = &v320_store;*v320 = v13;
bool inv_break_flag_v321_store = true;
thread bool * inv_break_flag_v321 = &inv_break_flag_v321_store;while([&]{
uint32_t const v21 = *v320;
bool const v23 = v21 < v15;
return v23;
}()) {
bool inv_continue_flag_v322_store = true;
thread bool * inv_continue_flag_v322 = &inv_continue_flag_v322_store;uint32_t const v26 = *v320;
uint32_t const v27 = v16 + v26;
uint32_t const v28 = uint32_t(v27);
device float const* const v32 = &v1[v28];
float const v33 = *v32;
uint32_t const v34 = reinterpret_cast<const thread uint32_t&>(v33);
uint32_t const v35 = 2147483647;
uint32_t const v36 = v34 & v35;
uint32_t const v37 = *v319;
uint32_t const v38 = max(v37, v36);
*v319 = v38;
uint32_t const v40 = 32;
uint32_t const v41 = v26 + v40;
*v320 = v41;
}
uint32_t const v42 = *v319;
uint32_t const v43 = simd_max(v42);
*v319 = v43;
uint32_t const v44 = *v319;
bool const v46 = v44 == v17;
uint32_t const v48 = 2139095040;
bool const v49 = v44 >= v48;
bool const v50 = v46 || v49;
if(v50) {
uint32_t v323_store;
thread uint32_t * v323 = &v323_store;*v323 = v13;
bool inv_break_flag_v324_store = true;
thread bool * inv_break_flag_v324 = &inv_break_flag_v324_store;while([&]{
uint32_t const v52 = *v323;
bool const v54 = v52 < v15;
return v54;
}()) {
bool inv_continue_flag_v325_store = true;
thread bool * inv_continue_flag_v325 = &inv_continue_flag_v325_store;uint32_t const v57 = *v323;
uint32_t const v58 = v16 + v57;
uint32_t const v59 = uint32_t(v58);
device float const* const v63 = &v1[v59];
float const v64 = *v63;
uint32_t const v65 = *v319;
bool const v67 = v65 > v48;
uint32_t const v68 = 2143289344;
float const v69 = reinterpret_cast<const thread float&>(v68);
float const v71 = reinterpret_cast<const thread float&>(v48);
float const v72 = v64 / v71;
float const v73 = v67 ? v69 : v72;
bool const v76 = v65 == v17;
float const v77 = v76 ? v64 : v73;
device float * const v84 = &v5[v59];
*v84 = v77;
uint32_t const v86 = 32;
uint32_t const v87 = v57 + v86;
*v323 = v87;
}
}
 else {
uint32_t const v90 = 3;
device uint32_t const* const v92 = &v9[v90];
uint32_t const v93 = *v92;
float const v94 = reinterpret_cast<const thread float&>(v93);
uint32_t const v95 = 8388608;
bool const v96 = v93 < v95;
uint32_t const v97 = reinterpret_cast<const thread uint32_t&>(v94);
uint32_t const v98 = 2147483647;
uint32_t const v99 = v97 & v98;
float const v100 = float(v99);
uint32_t const v101 = 16777216;
float const v102 = reinterpret_cast<const thread float&>(v101);
float const v103 = v100 * v102;
uint32_t const v104 = reinterpret_cast<const thread uint32_t&>(v103);
uint32_t const v105 = 2147483648;
uint32_t const v106 = v97 & v105;
uint32_t const v107 = v104 | v106;
float const v108 = reinterpret_cast<const thread float&>(v107);
bool const v110 = v99 < v95;
uint32_t const v111 = 1266679808;
float const v112 = reinterpret_cast<const thread float&>(v111);
float const v113 = v94 * v112;
float const v114 = v110 ? v108 : v113;
float const v115 = sqrt(v114);uint32_t const v116 = 964689920;
float const v117 = reinterpret_cast<const thread float&>(v116);
float const v118 = v115 * v117;
float const v119 = sqrt(v94);float const v120 = v96 ? v118 : v119;
uint32_t const v121 = reinterpret_cast<const thread uint32_t&>(v120);
uint32_t const v123 = max(v44, v121);
bool const v125 = v123 < v95;
uint32_t const v126 = clz(v123);
int32_t const v127 = int32_t(v126);
int32_t const v128 = 118;
int32_t const v129 = v127 + v128;
uint32_t const v130 = 23;
uint32_t const v131 = v123 >> v130;
int32_t const v132 = int32_t(v131);
int32_t const v133 = 127;
int32_t const v134 = v133 - v132;
int32_t const v135 = v125 ? v129 : v134;
threadgroup array<float, 1536> * const v317 = reinterpret_cast<threadgroup array<float, 1536> *>(&v316[0]);
uint32_t v326_store;
thread uint32_t * v326 = &v326_store;*v326 = v13;
bool inv_break_flag_v327_store = true;
thread bool * inv_break_flag_v327 = &inv_break_flag_v327_store;while([&]{
uint32_t const v141 = *v326;
bool const v143 = v141 < v15;
return v143;
}()) {
bool inv_continue_flag_v328_store = true;
thread bool * inv_continue_flag_v328 = &inv_continue_flag_v328_store;uint32_t const v146 = *v326;
uint32_t const v147 = v16 + v146;
uint32_t const v148 = uint32_t(v147);
device float const* const v152 = &v1[v148];
float const v153 = *v152;
uint32_t const v154 = reinterpret_cast<const thread uint32_t&>(v153);
uint32_t const v156 = v154 & v98;
bool const v158 = v156 < v95;
float const v162 = float(v156);
float const v165 = v162 * v102;
uint32_t const v166 = reinterpret_cast<const thread uint32_t&>(v165);
uint32_t const v168 = v154 & v105;
uint32_t const v169 = v166 | v168;
float const v170 = reinterpret_cast<const thread float&>(v169);
float const v175 = v153 * v112;
float const v176 = v158 ? v170 : v175;
int32_t const v177 = 24;
int32_t const v178 = v135 - v177;
float const v179 = ldexp(v176, v178);
float const v180 = ldexp(v153, v135);
float const v181 = v158 ? v179 : v180;
float const v182 = v181 * v181;
uint32_t const v184 = uint32_t(v146);
threadgroup float * const v188 = &(*v317)[v184];
*v188 = v182;
uint32_t const v190 = 32;
uint32_t const v191 = v146 + v190;
*v326 = v191;
}
simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
float const v192 = 0;
float v329_store;
thread float * v329 = &v329_store;*v329 = v192;
bool const v196 = v13 == v17;
if(v196) {
float v330_store;
thread float * v330 = &v330_store;*v330 = v192;
float v331_store;
thread float * v331 = &v331_store;*v331 = v192;
uint32_t const v205 = 1;
bool inv_break_flag_v332_store = true;
thread bool * inv_break_flag_v332 = &inv_break_flag_v332_store;for(uint32_t v206 = v17; v206 < v15; v206 += v205) {
bool inv_continue_flag_v333_store = true;
thread bool * inv_continue_flag_v333 = &inv_continue_flag_v333_store;uint32_t const v209 = uint32_t(v206);
threadgroup float * const v213 = &(*v317)[v209];
float const v214 = *v213;
float const v215 = *v331;
float const v216 = v214 - v215;
float const v217 = *v330;
float const v218 = v217 + v216;
float const v220 = v218 - v217;
float const v221 = v220 - v216;
*v331 = v221;
*v330 = v218;
}
uint32_t const v224 = v121 & v98;
bool const v226 = v224 < v95;
float const v230 = float(v224);
float const v233 = v230 * v102;
uint32_t const v234 = reinterpret_cast<const thread uint32_t&>(v233);
uint32_t const v236 = v121 & v105;
uint32_t const v237 = v234 | v236;
float const v238 = reinterpret_cast<const thread float&>(v237);
float const v243 = v120 * v112;
float const v244 = v226 ? v238 : v243;
int32_t const v245 = 24;
int32_t const v246 = v135 - v245;
float const v247 = ldexp(v244, v246);
float const v248 = ldexp(v120, v135);
float const v249 = v226 ? v247 : v248;
float const v250 = v249 * v249;
float const v251 = *v330;
float const v252 = 1536;
float const v253 = v251 / v252;
float const v254 = v250 + v253;
float const v255 = sqrt(v254);*v329 = v255;
}
float const v256 = *v329;
float const v257 = simd_shuffle(v256, 0);;
*v329 = v257;
uint32_t v334_store;
thread uint32_t * v334 = &v334_store;*v334 = v13;
bool inv_break_flag_v335_store = true;
thread bool * inv_break_flag_v335 = &inv_break_flag_v335_store;while([&]{
uint32_t const v259 = *v334;
bool const v261 = v259 < v15;
return v261;
}()) {
bool inv_continue_flag_v336_store = true;
thread bool * inv_continue_flag_v336 = &inv_continue_flag_v336_store;uint32_t const v264 = *v334;
uint32_t const v265 = v16 + v264;
uint32_t const v266 = uint32_t(v265);
device float const* const v270 = &v1[v266];
float const v271 = *v270;
uint32_t const v272 = reinterpret_cast<const thread uint32_t&>(v271);
uint32_t const v274 = v272 & v98;
bool const v276 = v274 < v95;
float const v280 = float(v274);
float const v283 = v280 * v102;
uint32_t const v284 = reinterpret_cast<const thread uint32_t&>(v283);
uint32_t const v286 = v272 & v105;
uint32_t const v287 = v284 | v286;
float const v288 = reinterpret_cast<const thread float&>(v287);
float const v293 = v271 * v112;
float const v294 = v276 ? v288 : v293;
int32_t const v295 = 24;
int32_t const v296 = v135 - v295;
float const v297 = ldexp(v294, v296);
float const v298 = ldexp(v271, v135);
float const v299 = v276 ? v297 : v298;
float const v300 = *v329;
bool const v302 = v300 == v192;
float const v304 = v299 / v300;
float const v305 = v302 ? v299 : v304;
device float * const v312 = &v5[v266];
*v312 = v305;
uint32_t const v314 = 32;
uint32_t const v315 = v264 + v314;
*v334 = v315;
}
}
return;
}
