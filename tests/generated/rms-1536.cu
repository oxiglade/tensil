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
extern "C" __global__ void __launch_bounds__(256)  treerms(float const* const __restrict__ v1, float * const __restrict__ v5) {
extern __shared__ __align__(8) char v145[];bool inv_terminate_flag_v147_store = true;
bool * inv_terminate_flag_v147 = &inv_terminate_flag_v147_store;uint32_t const v2 = 0;
uint32_t const v9 = threadIdx.x;
uint32_t const v10 = blockIdx.x;
uint32_t const v11 = 1536;
uint32_t const v12 = v10 * v11;
array<double, 8> * const v146 = reinterpret_cast<array<double, 8> *>(&v145[0]);
double const v17 = 0;
double v148_store;
double * v148 = &v148_store;*v148 = v17;
uint32_t v149_store;
uint32_t * v149 = &v149_store;*v149 = v9;
bool inv_break_flag_v150_store = true;
bool * inv_break_flag_v150 = &inv_break_flag_v150_store;while([&]{
uint32_t const v21 = *v149;
bool const v23 = v21 < v11;
return v23;
}()) {
bool inv_continue_flag_v151_store = true;
bool * inv_continue_flag_v151 = &inv_continue_flag_v151_store;uint32_t const v26 = *v149;
uint32_t const v27 = v12 + v26;
uint32_t const v28 = uint32_t(v27);
float const* const v32 = &v1[v28];
float const v33 = *v32;
double const v34 = double(v33);
double const v35 = v34 * v34;
double const v36 = *v148;
double const v37 = v36 + v35;
*v148 = v37;
uint32_t const v39 = 256;
uint32_t const v40 = v26 + v39;
*v149 = v40;
}
uint32_t const v41 = 16;
uint32_t v152_store;
uint32_t * v152 = &v152_store;*v152 = v41;
bool inv_break_flag_v153_store = true;
bool * inv_break_flag_v153 = &inv_break_flag_v153_store;while([&]{
uint32_t const v44 = *v152;
uint32_t const v45 = 0;
bool const v46 = v44 > v45;
return v46;
}()) {
bool inv_continue_flag_v154_store = true;
bool * inv_continue_flag_v154 = &inv_continue_flag_v154_store;double const v49 = *v148;
uint32_t const v50 = *v152;
double const v51 = __shfl_down_sync(__activemask(), v49, v50);
double const v53 = v49 + v51;
*v148 = v53;
uint32_t const v55 = 2;
uint32_t const v56 = v50 / v55;
*v152 = v56;
}
uint32_t const v57 = 31;
uint32_t const v58 = v9 & v57;
uint32_t const v59 = 0;
bool const v60 = v58 == v59;
if(v60) {
uint32_t const v61 = 32;
uint32_t const v62 = v9 / v61;
uint32_t const v63 = uint32_t(v62);
double * const v67 = &(*v146)[v63];
double const v68 = *v148;
*v67 = v68;
}
__syncthreads();
uint32_t const v69 = 32;
bool const v70 = v9 < v69;
if(v70) {
uint32_t const v71 = 8;
bool const v72 = v9 < v71;
uint32_t const v74 = v9 % v71;
uint32_t const v75 = uint32_t(v74);
double * const v79 = &(*v146)[v75];
double const v80 = *v79;
double const v82 = v72 ? v80 : v17;
*v148 = v82;
uint32_t const v83 = 4;
uint32_t v155_store;
uint32_t * v155 = &v155_store;*v155 = v83;
bool inv_break_flag_v156_store = true;
bool * inv_break_flag_v156 = &inv_break_flag_v156_store;while([&]{
uint32_t const v86 = *v155;
bool const v88 = v86 > v59;
return v88;
}()) {
bool inv_continue_flag_v157_store = true;
bool * inv_continue_flag_v157 = &inv_continue_flag_v157_store;double const v91 = *v148;
uint32_t const v92 = *v155;
double const v93 = __shfl_down_sync(__activemask(), v91, v92);
double const v95 = v91 + v93;
*v148 = v95;
uint32_t const v97 = 2;
uint32_t const v98 = v92 / v97;
*v155 = v98;
}
bool const v100 = v9 == v59;
if(v100) {
double const v163 = 1536;
double const v103 = *v148;
double const v104 = v103 / v163;
uint32_t const v105 = 897988541;
float const v106 = reinterpret_cast<const float&>(v105);
double const v107 = double(v106);
double const v108 = v104 + v107;
double const v109 = sqrt(v108);double * const v114 = &(*v146)[v2];
*v114 = v109;
}
}
__syncthreads();
double * const v119 = &(*v146)[v2];
double const v120 = *v119;
uint32_t v158_store;
uint32_t * v158 = &v158_store;*v158 = v9;
bool inv_break_flag_v159_store = true;
bool * inv_break_flag_v159 = &inv_break_flag_v159_store;while([&]{
uint32_t const v122 = *v158;
bool const v124 = v122 < v11;
return v124;
}()) {
bool inv_continue_flag_v160_store = true;
bool * inv_continue_flag_v160 = &inv_continue_flag_v160_store;uint32_t const v127 = *v158;
uint32_t const v128 = v12 + v127;
uint32_t const v129 = uint32_t(v128);
float const* const v133 = &v1[v129];
float const v134 = *v133;
double const v135 = double(v134);
double const v136 = v135 / v120;
float const v137 = float(v136);
float * const v141 = &v5[v129];
*v141 = v137;
uint32_t const v143 = 256;
uint32_t const v144 = v127 + v143;
*v158 = v144;
}
return;
}
