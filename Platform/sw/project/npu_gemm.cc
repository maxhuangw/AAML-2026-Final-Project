#include "npu_gemm.h"

#include <algorithm>
#include <string.h>

#include "cbo.h"
#include "cfu.h"
#include "npu_isa.h"
#include "tensorflow/lite/kernels/internal/common.h"

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
extern "C" {
extern const uint8_t _srodata[];
extern const uint8_t _erodata[];
}
#endif

namespace aaml {
namespace {

constexpr int kCacheLine = 32;
constexpr int kPackedBRows = 128;

// TFLM runs these kernels synchronously on the platform's single CPU.
alignas(kCacheLine) int8_t packed_a[NPU_MAX_M * NPU_MAX_K];
alignas(kCacheLine) int8_t packed_b[kPackedBRows * NPU_MAX_K];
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

#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
void MaintainCache(const void* data, size_t bytes, bool clean, bool invalidate) {
  const uintptr_t start = reinterpret_cast<uintptr_t>(data);
  const uintptr_t end = start + bytes;
  // Model weights can be read directly by AXI from the immutable model blob.
  if (clean && !invalidate && start >= reinterpret_cast<uintptr_t>(_srodata) &&
      end <= reinterpret_cast<uintptr_t>(_erodata)) {
    return;
  }
  for (uintptr_t line = start & ~uintptr_t(kCacheLine - 1); line < end;
       line += kCacheLine) {
    const void* address = reinterpret_cast<const void*>(line);
    if (clean) cbo_clean(address);
    if (invalidate) cbo_invalidate(address);
  }
}
#else
void MaintainCache(const void*, size_t, bool, bool) {}
#endif

bool RunTile(const int8_t* a, const int8_t* b, int m, int n, int k, int lda,
             int ldb, int a_offset, int b_offset) {
  const size_t output_bytes = m * n * sizeof(int32_t);
  if (cfu_raw_op(NPU_SET_SHAPE, NPU_FUNCT7, m, (n << 16) | k) != NPU_OK ||
      cfu_raw_op(NPU_SET_A, NPU_FUNCT7, a, lda) != NPU_OK ||
      cfu_raw_op(NPU_SET_B, NPU_FUNCT7, b, ldb) != NPU_OK ||
      cfu_raw_op(NPU_SET_C, NPU_FUNCT7, accumulators, n * sizeof(int32_t)) !=
          NPU_OK ||
      cfu_raw_op(NPU_SET_OFFSET, NPU_FUNCT7, a_offset, b_offset) != NPU_OK) {
    return false;
  }
  MaintainCache(a, m * lda, true, false);
  MaintainCache(b, n * ldb, true, false);
  MaintainCache(accumulators, output_bytes, true, true);
  if (cfu_raw_op(NPU_START, NPU_FUNCT7, NPU_MODE_RAW_I32, 0) != NPU_OK) {
    return false;
  }
  const uint32_t status = cfu_raw_op(NPU_WAIT, NPU_FUNCT7, NPU_WAIT_BLOCK, 0);
  MaintainCache(accumulators, output_bytes, false, true);
  return status == NPU_OK;
}

}  // namespace

bool NpuGemmInt8(const int8_t* a, const int8_t* b, const int32_t* bias,
                 int m, int n, int k,
                 const tflite::FullyConnectedParams& params, int8_t* c) {
  if (m <= 0 || n <= 0 || k <= 0 || k > static_cast<int>(NPU_MAX_K)) {
    return false;
  }
  const int packed_stride = (k + 3) & ~3;
  const bool pack_a = NeedsPacking(a, k);
  const bool pack_b = NeedsPacking(b, k);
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
      if (pack_b) {
        PackRows(b_tile, cols, k, ldb, packed_b);
        b_tile = packed_b;
      }
      if (!RunTile(a_tile, b_tile, rows, cols, k, lda, ldb,
                   params.input_offset, params.weights_offset)) {
        return false;
      }

      for (int i = 0; i < rows; ++i) {
        int8_t* output = c + static_cast<size_t>(row + i) * n + col;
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
      col += cols;
    }
    row += rows;
  }
  return true;
}

}  // namespace aaml
