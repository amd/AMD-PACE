/******************************************************************************
 * Copyright (c) 2026 Advanced Micro Devices, Inc.
 * All rights reserved.
 * Portions of this file consist of AI-generated content
 ******************************************************************************/

#ifndef AOCL_DLP_KERNELS_H_
#define AOCL_DLP_KERNELS_H_

#include <cstdlib>
#include "aocl_dlp.h"

enum class PostOpType { NONE = 0, RELU, GELU, SILU, MUL };

struct MatmulConfig {
  float alpha;
  float beta;
  char order;
  char transa;
  char transb;
  char mem_format_a;
  char mem_format_b;

  MatmulConfig()
      : alpha(1.0f),
        beta(0.0f),
        order('R'),
        transa('N'),
        transb('N'),
        mem_format_a('N'),
        mem_format_b('N') {}
};

// Templated over AOCL element type (bfloat16 / float16). Defined in
// aocl_dlp_linear_kernel.cpp with explicit instantiations for those types.
template <typename T>
void aocl_dlp_matmul(
    const T* A,
    const T* B,
    T* C,
    unsigned int M,
    unsigned int K,
    unsigned int N,
    const T* bias = nullptr,
    PostOpType post_op = PostOpType::NONE,
    const T* mul_input = nullptr,
    const MatmulConfig* config = nullptr);

template <typename T>
size_t aocl_dlp_reshape_buf_size(
    char order,
    char trans,
    char matrix_type,
    unsigned int M,
    unsigned int N);

template <typename T>
void aocl_dlp_reshape(
    T* output,
    T* input,
    char trans,
    unsigned int M,
    unsigned int N,
    int ld,
    char order = 'R',
    char matrix_type = 'B');

#endif
