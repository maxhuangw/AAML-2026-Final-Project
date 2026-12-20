#include "npu_gemm.h"

#include <algorithm>
#include <string.h>

#include "cbo.h"
#include "cfu.h"
#include "npu_isa.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace aaml {
namespace {

constexpr int kCacheLine = 32;
constexpr int kPackedBRows = 128;

// TFLM runs these kernels synchronously on the platform's single CPU.
alignas(kCacheLine) int8_t packed_a[NPU_MAX_M * NPU_MAX_K];
alignas(kCacheLine) int8_t packed_b[kPackedBRows * NPU_MAX_K];
alignas(kCacheLine) NpuQuantEntry quant_table[NPU_MAX_N];
alignas(kCacheLine) int8_t packed_c[NPU_MAX_M * NPU_MAX_N];
alignas(kCacheLine) int32_t accumulators[NPU_MAX_M * NPU_MAX_N];

bool NeedsPacking(const int8_t* data, int stride) {
  return ((reinterpret_cast<uintptr_t>(data) | stride) & 3u) != 0;
}

void PackRows(const int8_t* src, int rows, int k, int stride, int8_t* dst) {
  for (int row = 0; row < rows; ++row) {
    memcpy(dst, src, k);
    memset(dst + k, 0, stride - k);
    src += k;
    dst += stride;
  }
}

// Combine the RHS transpose and DMA padding in a single pass.
void PackTransposedRows(const int8_t* src, int cols, int k, int src_stride,
                        int dst_stride, int8_t* dst) {
  for (int col = 0; col < cols; ++col) {
    for (int depth = 0; depth < k; ++depth) {
      dst[depth] = src[static_cast<size_t>(depth) * src_stride + col];
    }
    memset(dst + k, 0, dst_stride - k);
    dst += dst_stride;
  }
}

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
void InvalidateOutput(const void* data, size_t bytes) {
  const uintptr_t start = reinterpret_cast<uintptr_t>(data);
  const uintptr_t end = start + bytes;
  for (uintptr_t line = start & ~uintptr_t(kCacheLine - 1); line < end;
       line += kCacheLine) {
    cbo_invalidate(reinterpret_cast<const void*>(line));
  }
}

void CleanDataCache() {
  // This SoC stalls fence.i until the D-cache writeback walk completes.
  asm volatile("fence.i" ::: "memory");
}
#else
void InvalidateOutput(const void*, size_t) {}
void CleanDataCache() {}
#endif

bool RunTile(const int8_t* a, const int8_t* b, int m, int n, int k, int lda,
             int ldb, int a_offset, int b_offset, void* c, int ldc,
             const NpuQuantEntry* quant, uint32_t quant_word) {
  const size_t output_bytes = (m - 1) * ldc +
                              (quant ? n : n * sizeof(int32_t));
  if (cfu_raw_op(NPU_SET_SHAPE, NPU_FUNCT7, m, (n << 16) | k) != NPU_OK ||
      cfu_raw_op(NPU_SET_MATRIX, NPU_FUNCT7_A, a, lda) != NPU_OK ||
      cfu_raw_op(NPU_SET_MATRIX, NPU_FUNCT7_B, b, ldb) != NPU_OK ||
      cfu_raw_op(NPU_SET_MATRIX, NPU_FUNCT7_C, c, ldc) != NPU_OK ||
      cfu_raw_op(NPU_SET_OFFSET, NPU_FUNCT7, a_offset, b_offset) != NPU_OK) {
    return false;
  }
  if (quant &&
      cfu_raw_op(NPU_SET_QUANT, NPU_FUNCT7, quant, quant_word) != NPU_OK) {
    return false;
  }
  CleanDataCache();
  const uint32_t mode = quant ? NPU_MODE_REQUANT_I8 : NPU_MODE_RAW_I32;
  if (cfu_raw_op(NPU_STATE, NPU_FUNCT7_START, mode, 0) != NPU_OK) {
    return false;
  }
  // Poll instead of WAIT(BLOCK): on the board a blocking WAIT hung the first
  // FC for some firmware layouts (3 of 3 runs), while polling ran 5/5.
  uint32_t status;
  do {
    status = cfu_raw_op(NPU_STATE, NPU_FUNCT7_WAIT, NPU_WAIT_POLL, 0);
  } while (status & NPU_POLL_BUSY);
  InvalidateOutput(c, output_bytes);
  return status == NPU_OK;
}

}  // namespace

bool NpuGemmInt8(const int8_t* a, const int8_t* b, const int32_t* bias,
                 int m, int n, int k,
                 const tflite::FullyConnectedParams& params, int8_t* c,
                 bool requantize_on_npu, GemmRhsLayout rhs_layout) {
  if (m <= 0 || n <= 0 || k <= 0 || k > static_cast<int>(NPU_MAX_K)) {
    return false;
  }
#if TFLITE_SINGLE_ROUNDING
  // The NPU implements TFLM's double-rounding quantized multiplier.
  requantize_on_npu = false;
#endif
  const bool use_requant =
      requantize_on_npu && n <= static_cast<int>(NPU_MAX_N) &&
      params.output_multiplier >= 0 && params.output_shift >= -31 &&
      params.output_shift <= 30 && params.output_offset >= -128 &&
      params.output_offset <= 127 && params.quantized_activation_min >= -128 &&
      params.quantized_activation_max <= 127 &&
      params.quantized_activation_min <= params.quantized_activation_max;
  uint32_t quant_word = 0;
  if (use_requant) {
    const int entries = bias ? n : 1;
    for (int i = 0; i < entries; ++i) {
      quant_table[i] = {bias ? bias[i] : 0, params.output_multiplier,
                        params.output_shift};
    }
    quant_word = NPU_QUANT_WORD(params.output_offset,
                               bias ? NPU_QUANT_PER_CHANNEL : 0,
                               params.quantized_activation_min,
                               params.quantized_activation_max);
  }

  const int packed_stride = (k + 3) & ~3;
  const bool pack_a = NeedsPacking(a, k);
  const bool transpose_b = rhs_layout == GemmRhsLayout::kRowsOfN;
  const bool pack_b = transpose_b || NeedsPacking(b, k);
  const int lda = pack_a ? packed_stride : k;
  const int ldb = pack_b ? packed_stride : k;
  const int max_n = pack_b ? kPackedBRows : static_cast<int>(NPU_MAX_N);

  for (int row = 0; row < m;) {
    const int rows = std::min(m - row, static_cast<int>(NPU_MAX_M));
    const int8_t* a_tile = a + static_cast<size_t>(row) * k;
    if (pack_a) {
      PackRows(a_tile, rows, k, lda, packed_a);
      a_tile = packed_a;
    }
    for (int col = 0; col < n;) {
      const int cols = std::min(n - col, max_n);
      const int8_t* b_tile = b + static_cast<size_t>(col) * k;
      if (transpose_b) {
        PackTransposedRows(b + col, cols, k, n, ldb, packed_b);
        b_tile = packed_b;
      } else if (pack_b) {
        PackRows(b_tile, cols, k, ldb, packed_b);
        b_tile = packed_b;
      }
      int8_t* output_tile = c + static_cast<size_t>(row) * n + col;
      const bool direct_output =
          use_requant && cols == n && !NeedsPacking(output_tile, n);
      int ldc = cols * sizeof(int32_t);
      void* npu_output = accumulators;
      if (use_requant) {
        ldc = direct_output ? n : ((cols + 3) & ~3);
        npu_output = direct_output ? output_tile : packed_c;
      }
      const NpuQuantEntry* quant = use_requant ? quant_table + (bias ? col : 0)
                                              : nullptr;
      if (!RunTile(a_tile, b_tile, rows, cols, k, lda, ldb,
                   params.input_offset, params.weights_offset, npu_output, ldc,
                   quant, quant_word)) {
        return false;
      }

      if (!direct_output) {
        for (int i = 0; i < rows; ++i) {
          int8_t* output = output_tile + static_cast<size_t>(i) * n;
          if (use_requant) {
            memcpy(output, packed_c + i * ldc, cols);
            continue;
          }
          for (int j = 0; j < cols; ++j) {
            int32_t acc = accumulators[i * cols + j];
            if (bias) acc += bias[col + j];
            acc = tflite::MultiplyByQuantizedMultiplier(
                acc, params.output_multiplier, params.output_shift);
            acc += params.output_offset;
            acc = std::max(acc, params.quantized_activation_min);
            acc = std::min(acc, params.quantized_activation_max);
            output[j] = static_cast<int8_t>(acc);
          }
        }
      }
      col += cols;
    }
    row += rows;
  }
  return true;
}

}  // namespace aaml
