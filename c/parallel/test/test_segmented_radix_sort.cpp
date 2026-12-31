//===----------------------------------------------------------------------===//
//
// Part of CUDA Experimental in CUDA Core Compute Libraries,
// under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
//
//===----------------------------------------------------------------------===//

#include <cuda/__cccl_config>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

#include <cuda.h>
#if _CCCL_HAS_NVBF16()
#  include <cuda_bf16.h>
#endif
#if _CCCL_HAS_NVFP16()
#  include <cuda_fp16.h>
#endif
#include <cuda_runtime.h>

#include "algorithm_execution.h"
#include "test_util.h"
#include <c2h/catch2_test_helper.h>
#include <cccl/c/segmented_radix_sort.h>
#include <cccl/c/types.h>

namespace
{
using build_t = cccl_device_segmented_radix_sort_build_result_t;

CUresult build_sort(
  build_t& build, cccl_sort_order_t order, cccl_iterator_t keys, cccl_iterator_t values, cccl_iterator_t offsets)
{
  const auto& info = BuildInformation<>::init();
  return cccl_device_segmented_radix_sort_build(
    &build,
    order,
    keys,
    values,
    offsets,
    info.get_cc_major(),
    info.get_cc_minor(),
    info.get_cub_path(),
    info.get_thrust_path(),
    info.get_libcudacxx_path(),
    info.get_ctk_path());
}

template <typename Key, typename Value, typename Offset>
void test_sort(cccl_sort_order_t order, bool pairs)
{
  constexpr int key_bits = static_cast<int>(sizeof(Key) * 8);
  constexpr size_t gap   = 3;
  const std::vector<Offset> begins{0, 0, 4, 5, 5, 8198};
  const std::vector<Offset> ends{0, 3, 5, 5, 8198, 8201};
  const auto count    = static_cast<size_t>(ends.back());
  const auto segments = begins.size();
  pointer_t<Offset> d_begins(begins);
  pointer_t<Offset> d_ends(ends);
  std::vector<Key> keys(count);
  std::vector<Value> values(count);
  std::iota(values.begin(), values.end(), Value{0});
  for (size_t i = 0; i < count; ++i)
  {
    if constexpr (std::is_same_v<Key, uint32_t>)
    {
      keys[i] = static_cast<uint32_t>(i % 257) * 0x9e3779b9u;
    }
    else
    {
      keys[i] = static_cast<Key>(static_cast<int>(i * 17 % 41) - 20);
    }
  }

  pointer_t<Key> output(count);
  pointer_t<Value> output_values(count);
  const cccl_iterator_t no_values{};
  build_t build{};
  REQUIRE(build_sort(build, order, output, pairs ? static_cast<cccl_iterator_t>(output_values) : no_values, d_begins)
          == CUDA_SUCCESS);

  cudaStream_t stream{};
  REQUIRE(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
  const auto run = [&](bool overwrite, int first_bit, int last_bit) {
    CAPTURE(overwrite, first_bit, last_bit);
    pointer_t<Key> input(keys);
    pointer_t<Value> input_values(values);
    int selector = -1;
    size_t bytes = 0;
    REQUIRE(cudaMemsetAsync(output.ptr, 0, count * sizeof(Key), stream) == cudaSuccess);
    REQUIRE(cudaMemsetAsync(output_values.ptr, 0, count * sizeof(Value), stream) == cudaSuccess);
    const auto sort = [&](void* storage, int* result, int begin_bit, int end_bit, int64_t n) {
      return cccl_device_segmented_radix_sort(
        build,
        storage,
        &bytes,
        input,
        output,
        pairs ? static_cast<cccl_iterator_t>(input_values) : no_values,
        pairs ? static_cast<cccl_iterator_t>(output_values) : no_values,
        n,
        segments,
        d_begins,
        d_ends,
        begin_bit,
        end_bit,
        overwrite,
        result,
        stream);
    };

    CHECK(sort(nullptr, &selector, 3, 2, count) == CUDA_ERROR_INVALID_VALUE);
    REQUIRE(sort(nullptr, nullptr, first_bit, last_bit, 0) == CUDA_SUCCESS);
    CHECK(bytes > 0);
    REQUIRE(sort(nullptr, &selector, first_bit, last_bit, count) == CUDA_SUCCESS);
    CHECK(selector == -1);
    CHECK(bytes > 0);
    if (!overwrite)
    {
      CHECK(bytes >= count * (sizeof(Key) + (pairs ? sizeof(Value) : 0)));
    }
    pointer_t<char> storage(bytes);
    CHECK(sort(storage.ptr, nullptr, first_bit, last_bit, count) == CUDA_ERROR_INVALID_VALUE);
    if (!overwrite)
    {
      const auto required = bytes;
      bytes               = 1;
      CHECK(sort(storage.ptr, &selector, first_bit, last_bit, count) == CUDA_ERROR_INVALID_VALUE);
      CHECK(selector == -1);
      bytes = required;
    }
    REQUIRE(sort(storage.ptr, &selector, first_bit, last_bit, count) == CUDA_SUCCESS);
    REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);
    REQUIRE((selector == 0 || selector == 1));
    if (!overwrite || last_bit - first_bit == 1)
    {
      CHECK(selector == 1);
    }
    if (!overwrite)
    {
      CHECK(std::vector<Key>(input) == keys);
      if (pairs)
      {
        CHECK(std::vector<Value>(input_values) == values);
      }
    }
    if (first_bit == last_bit && overwrite)
    {
      CHECK(selector == 0);
    }
    const auto project = [&](Key key) {
      if constexpr (sizeof(Key) == sizeof(uint32_t))
      {
        // CUB transforms signed and floating-point keys before extracting the requested bits.
        constexpr uint32_t sign = uint32_t{1} << 31;
        auto bits               = std::bit_cast<uint32_t>(key);
        if constexpr (std::is_floating_point_v<Key>)
        {
          bits ^= (bits & sign) ? ~uint32_t{0} : sign;
        }
        else if constexpr (std::is_signed_v<Key>)
        {
          bits ^= sign;
        }
        const auto mask = (uint64_t{1} << (last_bit - first_bit)) - 1;
        return static_cast<uint32_t>((bits >> first_bit) & mask);
      }
      else
      {
        return first_bit == last_bit ? Key{0} : key;
      }
    };
    auto expected = values;
    for (size_t i = 0; i < segments; ++i)
    {
      std::stable_sort(expected.begin() + static_cast<std::ptrdiff_t>(begins[i]),
                       expected.begin() + static_cast<std::ptrdiff_t>(ends[i]),
                       [&](Value a, Value b) {
                         const auto lhs = project(keys[a]);
                         const auto rhs = project(keys[b]);
                         return order == CCCL_ASCENDING ? lhs < rhs : lhs > rhs;
                       });
    }
    std::vector<Key> expected_keys(count);
    std::transform(expected.begin(), expected.end(), expected_keys.begin(), [&](Value i) {
      return keys[i];
    });
    CHECK(input[gap] == keys[gap]);
    CHECK(output[gap] == Key{0});
    if (pairs)
    {
      CHECK(input_values[gap] == values[gap]);
      CHECK(output_values[gap] == Value{0});
    }
    if (selector == 1)
    {
      expected_keys[gap] = Key{0};
      expected[gap]      = Value{0};
    }
    CHECK(std::vector<Key>(selector == 0 ? input : output) == expected_keys);
    if (pairs)
    {
      CHECK(std::vector<Value>(selector == 0 ? input_values : output_values) == expected);
    }
  };
  run(false, 0, key_bits);
  run(true, 0, key_bits);
  run(false, 3, 3);
  run(true, 3, 3);
  if constexpr (sizeof(Key) == sizeof(uint32_t))
  {
    run(true, 2, 3);
    run(false, 0, 4);
    run(true, 3, 11);
    run(false, 5, 21);
    run(true, 16, 32);
    run(false, 1, 31);
  }
  REQUIRE(cudaStreamDestroy(stream) == cudaSuccess);
  REQUIRE(cccl_device_segmented_radix_sort_cleanup(&build) == CUDA_SUCCESS);
  CHECK(build.library == nullptr);
  CHECK(cccl_device_segmented_radix_sort_cleanup(&build) == CUDA_SUCCESS);
}
} // namespace

C2H_TEST("Segmented radix sort handles empty, singleton and long segments", "[segmented_radix_sort]")
{
  test_sort<int32_t, int32_t, int32_t>(CCCL_ASCENDING, false);
  test_sort<float, int32_t, uint64_t>(CCCL_DESCENDING, false);
}

C2H_TEST("Segmented radix sort preserves the order of equal keys", "[segmented_radix_sort]")
{
  test_sort<uint32_t, uint32_t, int64_t>(CCCL_ASCENDING, true);
  test_sort<int16_t, uint64_t, uint32_t>(CCCL_DESCENDING, true);
}

C2H_TEST("Segmented radix sort checks temporary storage arithmetic", "[segmented_radix_sort]")
{
  pointer_t<uint32_t> keys(1);
  pointer_t<uint32_t> values(1);
  pointer_t<uint64_t> offsets;
  build_t build{};
  REQUIRE(build_sort(build, CCCL_ASCENDING, keys, values, offsets) == CUDA_SUCCESS);

  size_t bytes     = 0;
  const auto query = [&](int64_t count, bool overwrite = false) {
    return cccl_device_segmented_radix_sort(
      build, nullptr, &bytes, keys, keys, values, values, count, 1, offsets, offsets, 0, 32, overwrite, nullptr, nullptr);
  };

  // Two 256-byte aligned buffers plus up to 255 bytes of initial padding.
  constexpr auto max_bytes          = (std::numeric_limits<size_t>::max)();
  constexpr auto max_pairs          = static_cast<int64_t>(max_bytes / (2 * sizeof(uint32_t)));
  constexpr int64_t items_per_block = 256 / sizeof(uint32_t);
  constexpr auto last_valid         = max_pairs - (items_per_block - 1);
  REQUIRE(query(last_valid) == CUDA_SUCCESS);
  CHECK(bytes == max_bytes - 256);
  CHECK(query(last_valid + 1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(query(max_pairs + 1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(query(static_cast<int64_t>(max_bytes / sizeof(uint32_t)) + 1) == CUDA_ERROR_INVALID_VALUE);
  CHECK(query(max_pairs + 1, true) == CUDA_SUCCESS);
  REQUIRE(cccl_device_segmented_radix_sort_cleanup(&build) == CUDA_SUCCESS);
}

C2H_TEST("Segmented radix sort supports Boolean and 16-bit floating-point keys", "[segmented_radix_sort]")
{
  const auto check = []<typename T>(T low, T high) {
    const std::vector<T> expected{low, high, high, low, high};
    pointer_t<T> input(std::vector<T>{high, low, high, high, low});
    pointer_t<T> output(expected.size());
    pointer_t<int> begins(std::vector<int>{0, 3});
    pointer_t<int> ends(std::vector<int>{3, 5});
    const auto iterator = [](pointer_t<T>& storage) -> cccl_iterator_t {
      if constexpr (std::is_same_v<T, uint8_t>)
      {
        return make_boolean_iterator(storage);
      }
      return storage;
    };
    const auto in  = iterator(input);
    const auto out = iterator(output);
    build_t build{};
    REQUIRE(build_sort(build, CCCL_ASCENDING, in, {}, begins) == CUDA_SUCCESS);
    size_t bytes    = 0;
    int selector    = -1;
    const auto sort = [&](void* storage) {
      return cccl_device_segmented_radix_sort(
        build,
        storage,
        &bytes,
        in,
        out,
        {},
        {},
        5,
        2,
        begins,
        ends,
        0,
        static_cast<int>(sizeof(T) * 8),
        false,
        &selector,
        nullptr);
    };
    REQUIRE(sort(nullptr) == CUDA_SUCCESS);
    pointer_t<char> storage(bytes);
    REQUIRE(sort(storage.ptr) == CUDA_SUCCESS);
    CHECK(selector == 1);
    const std::vector<T> result(output);
    CHECK(std::memcmp(result.data(), expected.data(), expected.size() * sizeof(T)) == 0);
    REQUIRE(cccl_device_segmented_radix_sort_cleanup(&build) == CUDA_SUCCESS);
  };
  check(uint8_t{0}, uint8_t{1});
#if _CCCL_HAS_NVFP16()
  check(__float2half(-1.0f), __float2half(1.0f));
#endif
#if _CCCL_HAS_NVBF16()
  check(__float2bfloat16_rn(-1.0f), __float2bfloat16_rn(1.0f));
#endif
}

C2H_TEST("Segmented radix sort rejects invalid descriptors", "[segmented_radix_sort]")
{
  build_t build{};
  pointer_t<int> keys;
  pointer_t<float> offsets;
  CHECK(cccl_device_segmented_radix_sort_cleanup(&build) == CUDA_SUCCESS);
  CHECK(cccl_device_segmented_radix_sort_cleanup(nullptr) == CUDA_ERROR_INVALID_VALUE);
  cccl_iterator_t invalid = keys;
  invalid.value_type.size = 1;
  CHECK(build_sort(build, CCCL_ASCENDING, invalid, {}, keys) == CUDA_ERROR_INVALID_VALUE);
  pointer_t<int> values(1);
  invalid                 = values;
  invalid.value_type.type = CCCL_STORAGE;
  CHECK(build_sort(build, CCCL_ASCENDING, keys, invalid, keys) == CUDA_ERROR_INVALID_VALUE);
  CHECK(build_sort(build, CCCL_ASCENDING, keys, {}, offsets) == CUDA_ERROR_INVALID_VALUE);
}
