#ifndef AAML_NPU_GEMM_H_
#define AAML_NPU_GEMM_H_

#include <stdint.h>

namespace tflite {
struct FullyConnectedParams;
}

namespace aaml {

enum class GemmRhsLayout { kRowsOfK, kRowsOfN };

// A is contiguous [M,K]. B is [N,K] or [K,N] according to rhs_layout.
// The driver packs unaligned inputs and transposes [K,N] directly into the
// padded DMA layout. Pass false for CPU requantization diagnostics.
// A false result requires recomputing all of C.
bool NpuGemmInt8(const int8_t* a, const int8_t* b, const int32_t* bias,
                 int m, int n, int k,
                 const tflite::FullyConnectedParams& params, int8_t* c,
                 bool requantize_on_npu = true,
                 GemmRhsLayout rhs_layout = GemmRhsLayout::kRowsOfK);

}  // namespace aaml

#endif  // AAML_NPU_GEMM_H_
