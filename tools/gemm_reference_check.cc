#include "gemm_reference.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

int main() {
  using aaml::GemmReference;
  using aaml::GemmReferenceStatus;

  const std::int8_t a[] = {1, -2, 3, 0, 4, -1};
  const std::int8_t b[] = {2, 1, -1, 3, 4, -2};
  const std::array<std::int32_t, 4> expected = {{16, -11, -8, 14}};
  std::array<std::int32_t, 4> result = {};
  if (GemmReference(a, b, result.data(), 2, 2, 3) !=
          GemmReferenceStatus::kOk ||
      result != expected) {
    std::cerr << "Signed GEMM with a K tail failed\n";
    return 1;
  }

  const std::int8_t one_row[] = {-128, 127};
  const std::int8_t three_columns[] = {-128, 0, 127, 127, -128, 0};
  const std::array<std::int32_t, 3> expected_tail = {{32513, -16256, -16256}};
  std::array<std::int32_t, 3> tail_result = {};
  if (GemmReference(one_row, three_columns, tail_result.data(), 1, 3, 2) !=
          GemmReferenceStatus::kOk ||
      tail_result != expected_tail) {
    std::cerr << "M=1, N tail or signed INT8 boundary failed\n";
    return 1;
  }

  const int overflow_k = std::numeric_limits<std::int32_t>::max() / 16384 + 1;
  const std::vector<std::int8_t> large_input(overflow_k, -128);
  if (GemmReference(nullptr, b, result.data(), 2, 2, 3) !=
          GemmReferenceStatus::kInvalidArgument ||
      GemmReference(a, b, result.data(), 2, 2, 0) !=
          GemmReferenceStatus::kInvalidArgument ||
      GemmReference(large_input.data(), large_input.data(), result.data(), 1,
                    1, overflow_k) !=
          GemmReferenceStatus::kAccumulatorOverflow) {
    std::cerr << "Invalid arguments or INT32 overflow handling failed\n";
    return 1;
  }

  std::cout << "GEMM reference checks passed\n";
  return 0;
}
