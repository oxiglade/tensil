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
extern "C" __global__ void __launch_bounds__(64)  actmul(float const* const __restrict__ v1, float const* const __restrict__ v5, float * const __restrict__ v9) {
bool inv_terminate_flag_v138_store = true;
bool * inv_terminate_flag_v138 = &inv_terminate_flag_v138_store;uint32_t const v13 = blockIdx.x;
uint32_t const v14 = 64;
uint32_t const v15 = v13 * v14;
uint32_t const v16 = threadIdx.x;
uint32_t const v17 = v15 + v16;
uint32_t const v18 = 4;
uint32_t const v19 = v17 * v18;
bool inv_break_flag_v139_store = true;
bool * inv_break_flag_v139 = &inv_break_flag_v139_store;bool inv_continue_flag_v140_store = true;
bool * inv_continue_flag_v140 = &inv_continue_flag_v140_store;uint32_t const v24 = uint32_t(v19);
float const* const v28 = &v1[v24];
float const v29 = *v28;
float const v30 = fabs(v29);
float const v31 = -v30;
float const v32 = exp(v31);float const v33 = 0;
bool const v34 = v29 < v33;
float const v35 = 1;
float const v36 = v34 ? v32 : v35;
float const v38 = v35 + v32;
float const v39 = v36 / v38;
float const v40 = v29 * v39;
float const* const v44 = &v5[v24];
float const v45 = *v44;
float const v46 = v40 * v45;
float * const v50 = &v9[v24];
*v50 = v46;
uint32_t const v51 = 1;
uint32_t const v52 = v19 + v51;
uint32_t const v53 = uint32_t(v52);
float const* const v57 = &v1[v53];
float const v58 = *v57;
float const v59 = fabs(v58);
float const v60 = -v59;
float const v61 = exp(v60);bool const v63 = v58 < v33;
float const v65 = v63 ? v61 : v35;
float const v67 = v35 + v61;
float const v68 = v65 / v67;
float const v69 = v58 * v68;
float const* const v73 = &v5[v53];
float const v74 = *v73;
float const v75 = v69 * v74;
float * const v79 = &v9[v53];
*v79 = v75;
uint32_t const v80 = 2;
uint32_t const v81 = v19 + v80;
uint32_t const v82 = uint32_t(v81);
float const* const v86 = &v1[v82];
float const v87 = *v86;
float const v88 = fabs(v87);
float const v89 = -v88;
float const v90 = exp(v89);bool const v92 = v87 < v33;
float const v94 = v92 ? v90 : v35;
float const v96 = v35 + v90;
float const v97 = v94 / v96;
float const v98 = v87 * v97;
float const* const v102 = &v5[v82];
float const v103 = *v102;
float const v104 = v98 * v103;
float * const v108 = &v9[v82];
*v108 = v104;
uint32_t const v109 = 3;
uint32_t const v110 = v19 + v109;
uint32_t const v111 = uint32_t(v110);
float const* const v115 = &v1[v111];
float const v116 = *v115;
float const v117 = fabs(v116);
float const v118 = -v117;
float const v119 = exp(v118);bool const v121 = v116 < v33;
float const v123 = v121 ? v119 : v35;
float const v125 = v35 + v119;
float const v126 = v123 / v125;
float const v127 = v116 * v126;
float const* const v131 = &v5[v111];
float const v132 = *v131;
float const v133 = v127 * v132;
float * const v137 = &v9[v111];
*v137 = v133;
return;
}
