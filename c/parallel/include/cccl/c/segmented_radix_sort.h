//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA Core Compute Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#pragma once
// NOLINTBEGIN(modernize-use-using)

#ifndef CCCL_C_EXPERIMENTAL
#  error "C exposure is experimental and subject to change. Define CCCL_C_EXPERIMENTAL to acknowledge this notice."
#endif // !CCCL_C_EXPERIMENTAL

#include <cuda.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <cccl/c/extern_c.h>
#include <cccl/c/types.h>

CCCL_C_EXTERN_C_BEGIN

//! @brief Compiled kernels for one combination of key, value, offset types and sort order.
//! The result owns the loaded library. Copies share the same handle and must not be cleaned up separately.
typedef struct cccl_device_segmented_radix_sort_build_result_t
{
  int cc;
  CUlibrary library;
  CUkernel regular_kernel;
  CUkernel alternate_kernel;
  cccl_type_info key_type;
  cccl_type_info value_type;
  cccl_type_info offset_type;
  cccl_sort_order_t order;
} cccl_device_segmented_radix_sort_build_result_t;

//! @brief Build a stable segmented radix sort for primitive types and pointer iterators.
//! Pass a null values pointer for keys only. Both offsets must use the same 32- or 64-bit integer type.
//! The result must not own a library. Call cleanup before reusing a successful result.
//! On failure, the result is unchanged.
CCCL_C_API CUresult cccl_device_segmented_radix_sort_build(
  cccl_device_segmented_radix_sort_build_result_t* build,
  cccl_sort_order_t order,
  cccl_iterator_t keys,
  cccl_iterator_t values,
  cccl_iterator_t offsets,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path);

//! @brief Build a segmented radix sort with optional compiler settings.
//! The same ownership and failure rules apply as for cccl_device_segmented_radix_sort_build.
CCCL_C_API CUresult cccl_device_segmented_radix_sort_build_ex(
  cccl_device_segmented_radix_sort_build_result_t* build,
  cccl_sort_order_t order,
  cccl_iterator_t keys,
  cccl_iterator_t values,
  cccl_iterator_t offsets,
  int cc_major,
  int cc_minor,
  const char* cub_path,
  const char* thrust_path,
  const char* libcudacxx_path,
  const char* ctk_path,
  const cccl_build_config* config);

//! @brief Sort disjoint segments [begin, end) using key bits [begin_bit, end_bit).
//! The input, output and temporary buffers must not overlap.
//! Each segment must fit in a signed 32-bit count. Pass null temporary storage to query its size.
//! A storage query accepts a null selector and leaves it unchanged.
//! Returns CUDA_ERROR_INVALID_VALUE if the required temporary storage exceeds SIZE_MAX.
//! A successful execution sets the selector to 0 for the input buffers or 1 for the output buffers.
//! Set is_overwrite_okay to false to preserve the input. Pass null value pointers for keys only.
CCCL_C_API CUresult cccl_device_segmented_radix_sort(
  cccl_device_segmented_radix_sort_build_result_t build,
  void* d_temp_storage,
  size_t* temp_storage_bytes,
  cccl_iterator_t d_keys_in,
  cccl_iterator_t d_keys_out,
  cccl_iterator_t d_values_in,
  cccl_iterator_t d_values_out,
  int64_t num_items,
  int64_t num_segments,
  cccl_iterator_t d_begin_offsets,
  cccl_iterator_t d_end_offsets,
  int begin_bit,
  int end_bit,
  bool is_overwrite_okay,
  int* selector,
  CUstream stream);

//! @brief Unload the kernels after all work using the build result has completed.
//! A zero-initialized or previously cleaned build result is valid.
CCCL_C_API CUresult cccl_device_segmented_radix_sort_cleanup(cccl_device_segmented_radix_sort_build_result_t* build);

CCCL_C_EXTERN_C_END
// NOLINTEND(modernize-use-using)
