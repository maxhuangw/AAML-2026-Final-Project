#include "gemm_reference.h"

#include <cstddef>
#include <limits>

namespace aaml {
namespace {

bool MatrixFitsAddressSpace(int rows, int columns, std::size_t element_size) {
  if (rows <= 0 || columns <= 0) {
    return false;
  }
  const std::size_t max_elements =
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
      element_size;
  return static_cast<std::size_t>(rows) <=
         max_elements / static_cast<std::size_t>(columns);
}

}  // namespace

GemmReferenceStatus GemmReference(const std::int8_t* a, const std::int8_t* b,
                                  std::int32_t* c, int m, int n, int k) {
  if (a == nullptr || b == nullptr || c == nullptr ||
      !MatrixFitsAddressSpace(m, k, sizeof(*a)) ||
      !MatrixFitsAddressSpace(k, n, sizeof(*b)) ||
      !MatrixFitsAddressSpace(m, n, sizeof(*c))) {
    return GemmReferenceStatus::kInvalidArgument;
  }

  for (int row = 0; row < m; ++row) {
    const std::size_t a_start = static_cast<std::size_t>(row) * k;
    const std::size_t c_start = static_cast<std::size_t>(row) * n;
    for (int column = 0; column < n; ++column) {
      std::int64_t sum = 0;
      for (int depth = 0; depth < k; ++depth) {
        const std::size_t b_index = static_cast<std::size_t>(depth) * n + column;
        sum += static_cast<std::int32_t>(a[a_start + depth]) * b[b_index];
      }
      if (sum < std::numeric_limits<std::int32_t>::min() ||
          sum > std::numeric_limits<std::int32_t>::max()) {
        return GemmReferenceStatus::kAccumulatorOverflow;
      }
      c[c_start + column] = static_cast<std::int32_t>(sum);
    }
  }
  return GemmReferenceStatus::kOk;
}

}  // namespace aaml
