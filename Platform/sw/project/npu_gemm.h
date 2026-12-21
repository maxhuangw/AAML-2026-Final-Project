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

// Bytes from one row to the next. b counts rows as laid out by rhs_layout.
struct GemmStrides {
  int a, b, c;
};

// NpuGemmInt8 for matrices whose rows are apart, e.g. one attention head
// inside [tokens, heads, depth]. Bytes of C between rows are not touched.
bool NpuGemmInt8Strided(const int8_t* a, const int8_t* b, const int32_t* bias,
                        int m, int n, int k, const GemmStrides& strides,
                        const tflite::FullyConnectedParams& params, int8_t* c,
                        bool requantize_on_npu, GemmRhsLayout rhs_layout);

// table[i][j] = clamp(requant((i - 128 + row_offset) * (j - 128 + col_offset))
// + output_offset, act_min, act_max): the int8 MUL of every pair of bytes.
// The table must be 4-byte aligned. A false result leaves it undefined.
bool NpuMulTableInt8(int32_t row_offset, int32_t col_offset,
                     int32_t multiplier, int shift, int32_t output_offset,
                     int32_t act_min, int32_t act_max, int8_t table[256][256]);

}  // namespace aaml

#endif  // AAML_NPU_GEMM_H_
