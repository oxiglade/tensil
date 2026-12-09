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
extern "C" __global__ void __launch_bounds__(128)  mx_raw_row(uint8_t const* const __restrict__ v1, float const* const __restrict__ v5, float * const __restrict__ v9) {
bool inv_terminate_flag_v122_store = true;
bool * inv_terminate_flag_v122 = &inv_terminate_flag_v122_store;uint32_t const v128 = blockIdx.x;
uint32_t const v133 = 128;
uint32_t const v130 = v128 * v133;
uint32_t const v131 = threadIdx.x;
uint32_t const v132 = v130 + v131;
uint32_t const v14 = 5760;
bool const v15 = v132 < v14;
if(v15) {
float const v16 = 0;
float v123_store;
float * v123 = &v123_store;*v123 = v16;
uint32_t const v19 = 0;
uint32_t const v20 = 90;
uint32_t const v21 = 1;
bool inv_break_flag_v124_store = true;
bool * inv_break_flag_v124 = &inv_break_flag_v124_store;for(uint32_t v22 = v19; v22 < v20; v22 += v21) {
bool inv_continue_flag_v125_store = true;
bool * inv_continue_flag_v125 = &inv_continue_flag_v125_store;uint32_t const v26 = v132 * v20;
uint32_t const v27 = v26 + v22;
uint32_t const v28 = 8294400;
uint32_t const v29 = v28 + v27;
uint32_t const v30 = uint32_t(v29);
uint8_t const* const v34 = &v1[v30];
uint8_t const v35 = *v34;
uint32_t const v36 = uint32_t(v35);
uint32_t const v37 = 23;
uint32_t const v38 = v36 << v37;
float const v39 = reinterpret_cast<const float&>(v38);
uint32_t const v41 = 16;
bool inv_break_flag_v126_store = true;
bool * inv_break_flag_v126 = &inv_break_flag_v126_store;for(uint32_t v43 = v19; v43 < v41; v43 += v21) {
bool inv_continue_flag_v127_store = true;
bool * inv_continue_flag_v127 = &inv_continue_flag_v127_store;uint32_t const v47 = v27 * v41;
uint32_t const v48 = v47 + v43;
uint32_t const v49 = uint32_t(v48);
uint8_t const* const v53 = &v1[v49];
uint8_t const v54 = *v53;
uint32_t const v55 = uint32_t(v54);
uint32_t const v56 = 32;
uint32_t const v57 = v22 * v56;
uint32_t const v58 = 2;
uint32_t const v59 = v43 * v58;
uint32_t const v60 = v57 + v59;
uint32_t const v61 = uint32_t(v60);
uint32_t const v62 = 15;
uint32_t const v63 = v55 & v62;
uint32_t const v64 = 7;
uint32_t const v65 = v63 & v64;
uint32_t const v66 = 4;
uint32_t const v67 = v65 * v66;
uint32_t const v68 = 3362009616;
uint32_t const v69 = v68 >> v67;
uint32_t const v71 = v69 & v62;
float const v72 = float(v71);
float const v73 = 0.5;
float const v74 = v72 * v73;
uint32_t const v75 = 8;
bool const v76 = v63 >= v75;
float const v77 = -v74;
float const v78 = v76 ? v77 : v74;
float const v79 = v78 * v39;
float const* const v83 = &v5[v61];
float const v84 = *v83;
float const v85 = v79 * v84;
float const v86 = *v123;
float const v87 = v86 + v85;
*v123 = v87;
uint32_t const v89 = v55 >> v66;
uint32_t const v91 = v89 & v64;
uint32_t const v93 = v91 * v66;
uint32_t const v95 = v68 >> v93;
uint32_t const v97 = v95 & v62;
float const v98 = float(v97);
float const v100 = v98 * v73;
bool const v102 = v89 >= v75;
float const v103 = -v100;
float const v104 = v102 ? v103 : v100;
float const v105 = v104 * v39;
uint32_t const v106 = 1;
uint32_t const v107 = v61 + v106;
float const* const v111 = &v5[v107];
float const v112 = *v111;
float const v113 = v105 * v112;
float const v114 = *v123;
float const v115 = v114 + v113;
*v123 = v115;
}
}
uint32_t const v116 = uint32_t(v132);
float * const v120 = &v9[v116];
float const v121 = *v123;
*v120 = v121;
}
return;
}
