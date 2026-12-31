// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <cub/detail/double_buffer.cuh>
#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/detail/null_type.cuh>
#include <cub/device/dispatch/dispatch_common.cuh>
#include <cub/device/dispatch/dispatch_segmented_radix_sort.cuh>

#include <thrust/detail/vector_base.h>
#include <thrust/device_ptr.h>
#include <thrust/system/cuda/detail/core/triple_chevron_launch.h>

#include <cuda/__cccl_config>
#include <cuda/iterator>

#include <cstddef>

#include <cuda_runtime.h>

#include "cub_test_macros.h"
#include <c2h/catch2_test_helper.h>
#include <c2h/vector.h>

namespace segmented_radix_sort_test
{
struct row_offset
{
  _CCCL_HOST_DEVICE_API int operator()(int i) const
  {
    return 3 * i;
  }
};

struct counting_factory : cub::detail::TripleChevronFactory
{
  int& launches;

  _CCCL_CDP_API THRUST_NS_QUALIFIER::cuda_cub::detail::triple_chevron
  operator()(dim3 grid, dim3 block, std::size_t smem, cudaStream_t stream) const
  {
    ++launches;
    return cub::detail::TripleChevronFactory::operator()(grid, block, smem, stream);
  }
};
} // namespace segmented_radix_sort_test

CUB_TEST_CASE("Segmented radix sort uses the supplied launcher for each pass",
              "[device][segmented_radix_sort]",
              CUB_SMALL)
{
  c2h::device_vector<int> in{4, 2, 2, 1, 0};
  c2h::device_vector<int> out(5, thrust::no_init);
  c2h::device_vector<int> indices{0, 1, 2, 3, 4};
  c2h::device_vector<int> sorted_indices(5, thrust::no_init);
  c2h::device_vector<int> offsets{0, 3, 5};
  cub::DoubleBuffer<int> keys(thrust::raw_pointer_cast(in.data()), thrust::raw_pointer_cast(out.data()));
  cub::DoubleBuffer<int> values(
    thrust::raw_pointer_cast(indices.data()), thrust::raw_pointer_cast(sorted_indices.data()));
  const auto* begins = thrust::raw_pointer_cast(offsets.data());

  int launches      = 0;
  std::size_t bytes = 0;
  const auto sort   = [&](void* storage) {
    return cub::detail::segmented_radix_sort::dispatch<cub::SortOrder::Ascending, int>(
      storage,
      bytes,
      keys,
      values,
      5,
      2,
      begins,
      begins + 1,
      0,
      32,
      false,
      nullptr,
      {},
      {},
      {},
      segmented_radix_sort_test::counting_factory{{}, launches});
  };
  REQUIRE(sort(nullptr) == cudaSuccess);
  REQUIRE(launches == 0);
  c2h::device_vector<char> storage(bytes, thrust::no_init);
  REQUIRE(sort(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(launches > 1);
  REQUIRE(keys.selector == 1);
  REQUIRE(values.selector == 1);
  CHECK(out == c2h::device_vector<int>{2, 2, 4, 0, 1});
  CHECK(sorted_indices == c2h::device_vector<int>{1, 2, 0, 4, 3});
}

CUB_TEST_CASE("Segmented radix sort uses computed offsets and selects the final key buffer",
              "[device][segmented_radix_sort]",
              CUB_SMALL)
{
  c2h::device_vector<int> in{1, 4, 2, 3, 0, 6};
  c2h::device_vector<int> out(6, thrust::no_init);
  cub::DoubleBuffer<int> keys(thrust::raw_pointer_cast(in.data()), thrust::raw_pointer_cast(out.data()));
  cub::DoubleBuffer<cub::NullType> values;
  const auto offsets = cuda::transform_iterator(cuda::counting_iterator(0), segmented_radix_sort_test::row_offset{});

  int launches      = 0;
  std::size_t bytes = 0;
  const auto sort   = [&](void* storage) {
    return cub::detail::segmented_radix_sort::dispatch<cub::SortOrder::Descending, int>(
      storage,
      bytes,
      keys,
      values,
      6,
      2,
      offsets,
      offsets + 1,
      0,
      32,
      true,
      nullptr,
      {},
      {},
      {},
      segmented_radix_sort_test::counting_factory{{}, launches});
  };
  REQUIRE(sort(nullptr) == cudaSuccess);
  REQUIRE(launches == 0);
  c2h::device_vector<char> storage(bytes, thrust::no_init);
  REQUIRE(sort(thrust::raw_pointer_cast(storage.data())) == cudaSuccess);
  REQUIRE(launches > 1);
  REQUIRE(keys.selector == (launches & 1));
  CHECK((keys.selector == 0 ? in : out) == c2h::device_vector<int>{4, 2, 1, 6, 3, 0});
}
