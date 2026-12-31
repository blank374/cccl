//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA Core Compute Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cub/detail/double_buffer.cuh>
#include <cub/detail/launcher/cuda_driver.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_segmented_radix_sort.cuh>
#include <cub/device/dispatch/tuning/tuning_segmented_radix_sort.cuh>

#include <cuda/__cmath/round_up.h>
#include <cuda/__device/compute_capability.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <format>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <cuda.h>

#include <cccl/c/segmented_radix_sort.h>
#include <cccl/c/types.h>
#include <nvrtc/command_list.h>
#include <util/build_utils.h>
#include <util/context.h>
#include <util/errors.h>
#include <util/types.h>

namespace
{
using build_t = cccl_device_segmented_radix_sort_build_result_t;

struct kernel_source
{
  const build_t& build;

  CUkernel SegmentedRadixSortKernel() const
  {
    return build.regular_kernel;
  }

  CUkernel AltSegmentedRadixSortKernel() const
  {
    return build.alternate_kernel;
  }

  size_t KeySize() const
  {
    return build.key_type.size;
  }

  size_t ValueSize() const
  {
    return build.value_type.size;
  }
};

bool matches(cccl_iterator_t it, cccl_type_info type)
{
  return it.type == CCCL_POINTER && it.value_type.type == type.type && it.value_type.size == type.size;
}

bool valid_type(cccl_type_info type)
{
  switch (type.type)
  {
    case CCCL_BOOLEAN:
    case CCCL_INT8:
    case CCCL_UINT8:
      return type.size == 1;
    case CCCL_INT16:
    case CCCL_UINT16:
    case CCCL_FLOAT16:
    case CCCL_BFLOAT16:
      return type.size == 2;
    case CCCL_INT32:
    case CCCL_UINT32:
    case CCCL_FLOAT32:
      return type.size == 4;
    case CCCL_INT64:
    case CCCL_UINT64:
    case CCCL_FLOAT64:
      return type.size == 8;
    default:
      return false;
  }
}

cub::detail::segmented_radix_sort::policy_selector make_policy_selector(const build_t& build)
{
  return {static_cast<int>(build.key_type.size), static_cast<int>(build.value_type.size)};
}

bool workspace_fits(const build_t& build, uint64_t num_items)
{
  // Match cub::detail::alias_temporaries. Reserve the initial padding so the remaining budget is aligned.
  constexpr size_t alignment = 256;
  size_t remaining           = (std::numeric_limits<size_t>::max)() - (alignment - 1);
  for (const size_t size : {build.key_type.size, build.value_type.size})
  {
    if (size != 0)
    {
      if (num_items > remaining / size)
      {
        return false;
      }
      remaining -= cuda::round_up(static_cast<size_t>(num_items) * size, alignment);
    }
  }
  return true;
}

bool valid_offset(cccl_type_info type)
{
  return ((type.type == CCCL_INT32 || type.type == CCCL_UINT32) && type.size == 4)
      || ((type.type == CCCL_INT64 || type.type == CCCL_UINT64) && type.size == 8);
}
} // namespace

CUresult cccl_device_segmented_radix_sort_build_ex(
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
  const cccl_build_config* config)
try
{
  const bool keys_only = values.state == nullptr;
  if (!build || !cub_path || !thrust_path || !libcudacxx_path || !ctk_path
      || (order != CCCL_ASCENDING && order != CCCL_DESCENDING) || keys.type != CCCL_POINTER
      || values.type != CCCL_POINTER || offsets.type != CCCL_POINTER || !valid_offset(offsets.value_type)
      || !valid_type(keys.value_type) || (!keys_only && !valid_type(values.value_type)) || cc_major <= 0 || cc_minor < 0
      || cc_minor > 9 || cc_major > ((std::numeric_limits<int>::max)() - cc_minor) / 10)
  {
    return CUDA_ERROR_INVALID_VALUE;
  }

  build_t result{};
  result.cc          = cc_major * 10 + cc_minor;
  result.order       = order;
  result.key_type    = keys.value_type;
  result.value_type  = keys_only ? cccl_type_info{} : values.value_type;
  result.offset_type = offsets.value_type;
  std::ostringstream host_policy;
  host_policy << make_policy_selector(result)(cuda::compute_capability{cc_major, cc_minor});

  const auto key    = cccl_type_enum_to_name(keys.value_type.type);
  const auto value  = keys_only ? "cub::NullType" : cccl_type_enum_to_name(values.value_type.type);
  const auto offset = cccl_type_enum_to_name(offsets.value_type.type);
  const auto source = std::format(
    R"(
#include <cub/device/dispatch/kernels/kernel_segmented_radix_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
using key_t_ = {};
using value_t_ = {};
using offset_t_ = {};
using policy_t = cub::detail::segmented_radix_sort::policy_selector_from_types<key_t_, value_t_, int>;
using namespace cub;
static_assert(policy_t()(cub::detail::current_tuning_cc()) == {}, "Host generated and JIT compiled policy mismatch");
static_assert(sizeof(key_t_) == {});
static_assert(cuda::std::is_same_v<value_t_, cub::NullType> || sizeof(value_t_) == {});
)",
    key,
    value,
    offset,
    host_policy.str(),
    keys.value_type.size,
    keys_only ? 0 : values.value_type.size);

  const auto expression = [order](bool alternate) {
    return std::format(
      "cub::detail::segmented_radix_sort::DeviceSegmentedRadixSortKernel<policy_t, {}, cub::SortOrder::{}, "
      "key_t_, value_t_, const offset_t_*, const offset_t_*, int>",
      alternate,
      order == CCCL_ASCENDING ? "Ascending" : "Descending");
  };

  const auto regular            = expression(false);
  const auto alternate          = expression(true);
  const auto arch               = std::format("-arch=sm_{}{}", cc_major, cc_minor);
  std::vector<const char*> args = {
    arch.c_str(),
    cub_path,
    thrust_path,
    libcudacxx_path,
    ctk_path,
    "-rdc=true",
    "-dlto",
    "-default-device",
    "-DCUB_DISABLE_CDP",
    "-std=c++20"};
  cccl::detail::extend_args_with_build_config(args, config);
  const char* link_args[] = {"-lto", arch.c_str()};
  std::string regular_name;
  std::string alternate_name;
  const auto image =
    begin_linking_nvrtc_program(2, link_args)
      ->add_program(nvrtc_translation_unit{source.c_str(), "segmented_radix_sort"})
      ->add_expression({regular})
      ->add_expression({alternate})
      ->compile_program({args.data(), args.size()})
      ->get_name({regular, regular_name})
      ->get_name({alternate, alternate_name})
      ->link_program()
      ->finalize_program();

  auto status = cuLibraryLoadData(&result.library, image.data.get(), nullptr, nullptr, 0, nullptr, nullptr, 0);
  if (status != CUDA_SUCCESS)
  {
    return status;
  }
  status = cuLibraryGetKernel(&result.regular_kernel, result.library, regular_name.c_str());
  if (status == CUDA_SUCCESS)
  {
    status = cuLibraryGetKernel(&result.alternate_kernel, result.library, alternate_name.c_str());
  }
  if (status != CUDA_SUCCESS)
  {
    // Preserve the original kernel lookup error.
    (void) cuLibraryUnload(result.library);
    return status;
  }
  *build = result;
  return CUDA_SUCCESS;
}
catch (const std::exception& exc)
{
  std::fprintf(stderr, "cccl_device_segmented_radix_sort_build_ex: %s\n", exc.what());
  return CUDA_ERROR_UNKNOWN;
}

CUresult cccl_device_segmented_radix_sort_build(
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
  const char* ctk_path)
{
  return cccl_device_segmented_radix_sort_build_ex(
    build, order, keys, values, offsets, cc_major, cc_minor, cub_path, thrust_path, libcudacxx_path, ctk_path, nullptr);
}

CUresult cccl_device_segmented_radix_sort(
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
  CUstream stream)
{
  const bool keys_only = build.value_type.size == 0;
  const bool executing = d_temp_storage && num_items && num_segments;
  if (!build.library || !build.regular_kernel || !build.alternate_kernel
      || (build.order != CCCL_ASCENDING && build.order != CCCL_DESCENDING) || (d_temp_storage && !selector)
      || !temp_storage_bytes || num_items < 0 || num_segments < 0 || begin_bit < 0 || end_bit < begin_bit
      || end_bit > static_cast<int>(8 * build.key_type.size) || !matches(d_keys_in, build.key_type)
      || !matches(d_keys_out, build.key_type) || !matches(d_begin_offsets, build.offset_type)
      || !matches(d_end_offsets, build.offset_type) || (keys_only && (d_values_in.state || d_values_out.state))
      || (!keys_only && (!matches(d_values_in, build.value_type) || !matches(d_values_out, build.value_type)))
      || (executing
          && (!d_keys_in.state || !d_keys_out.state || d_keys_in.state == d_keys_out.state || !d_begin_offsets.state
              || !d_end_offsets.state
              || (!keys_only
                  && (!d_values_in.state || !d_values_out.state || d_values_in.state == d_values_out.state)))))
  {
    return CUDA_ERROR_INVALID_VALUE;
  }

  if (!is_overwrite_okay && num_segments > 0 && !workspace_fits(build, static_cast<uint64_t>(num_items)))
  {
    return CUDA_ERROR_INVALID_VALUE;
  }

  cub::DoubleBuffer<void> keys(d_keys_in.state, d_keys_out.state);
  bool pushed     = false;
  CUresult status = CUDA_ERROR_UNKNOWN;
  try
  {
    pushed = try_push_context();
    CUdevice device;
    check(cuCtxGetDevice(&device));
    cub::DoubleBuffer<void> values(d_values_in.state, d_values_out.state);
    const auto dispatch = [&]<cub::SortOrder Order, typename OffsetT>() {
      return cub::detail::segmented_radix_sort::dispatch<Order, int>(
        d_temp_storage,
        *temp_storage_bytes,
        keys,
        values,
        num_items,
        num_segments,
        static_cast<const OffsetT*>(d_begin_offsets.state),
        static_cast<const OffsetT*>(d_end_offsets.state),
        begin_bit,
        end_bit,
        is_overwrite_okay,
        stream,
        {},
        make_policy_selector(build),
        kernel_source{build},
        cub::detail::CudaDriverLauncherFactory{device, build.cc});
    };
    const auto sort = [&]<typename OffsetT>() {
      return build.order == CCCL_ASCENDING
             ? dispatch.template operator()<cub::SortOrder::Ascending, OffsetT>()
             : dispatch.template operator()<cub::SortOrder::Descending, OffsetT>();
    };
    switch (build.offset_type.type)
    {
      case CCCL_INT32:
        status = static_cast<CUresult>(sort.template operator()<int32_t>());
        break;
      case CCCL_UINT32:
        status = static_cast<CUresult>(sort.template operator()<uint32_t>());
        break;
      case CCCL_INT64:
        status = static_cast<CUresult>(sort.template operator()<int64_t>());
        break;
      case CCCL_UINT64:
        status = static_cast<CUresult>(sort.template operator()<uint64_t>());
        break;
      default:
        status = CUDA_ERROR_INVALID_VALUE;
        break;
    }
  }
  catch (const std::exception& exc)
  {
    std::fprintf(stderr, "cccl_device_segmented_radix_sort: %s\n", exc.what());
  }
  if (pushed)
  {
    CUcontext context;
    const auto pop = cuCtxPopCurrent(&context);
    if (status == CUDA_SUCCESS)
    {
      status = pop;
    }
  }
  if (status == CUDA_SUCCESS && d_temp_storage)
  {
    *selector = keys.selector;
  }
  return status;
}

CUresult cccl_device_segmented_radix_sort_cleanup(cccl_device_segmented_radix_sort_build_result_t* build)
{
  if (!build)
  {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (!build->library)
  {
    return CUDA_SUCCESS;
  }
  const auto status = cuLibraryUnload(build->library);
  if (status == CUDA_SUCCESS)
  {
    *build = {};
  }
  return status;
}
