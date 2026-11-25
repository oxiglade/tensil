#pragma once
#include <stdint.h>

struct RunSize { uint32_t rows, width, rank, shape[16], strides[16], rhs_strides[16]; };
