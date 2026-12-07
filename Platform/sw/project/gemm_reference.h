#ifndef AAML_GEMM_REFERENCE_H_
#define AAML_GEMM_REFERENCE_H_

#include <cstdint>

namespace aaml {

enum class GemmReferenceStatus {
  kOk,
  kInvalidArgument,
  kAccumulatorOverflow,
};

// Computes C[M,N] = A[M,K] * B[K,N] with signed INT8 inputs and signed INT32
// outputs. Matrices are contiguous row-major buffers. C must not overlap A or B.
// No quantization offsets, bias or requantization are applied. Discard C on
// failure. The caller supplies storage for all three logical matrices.
GemmReferenceStatus GemmReference(const std::int8_t* a, const std::int8_t* b,
                                  std::int32_t* c, int m, int n, int k);

}  // namespace aaml

#endif  // AAML_GEMM_REFERENCE_H_
