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

typedef uint32_t __attribute__((__may_alias__)) Word;

// memcpy for buffers whose addresses differ mod 4. newlib's memcpy copies
// those one byte at a time; this aligns the destination and builds each
// destination word from two aligned source words (little-endian). Source
// reads never leave the words that hold src[0, bytes).
void CopyBytes(int8_t* dst, const int8_t* src, int bytes) {
  while (bytes > 0 && (reinterpret_cast<uintptr_t>(dst) & 3u)) {
    *dst++ = *src++;
    --bytes;
  }
  const unsigned shift = (reinterpret_cast<uintptr_t>(src) & 3u) * 8;
  if (shift == 0) {
    memcpy(dst, src, bytes);
    return;
  }
  const Word* s = reinterpret_cast<const Word*>(
      reinterpret_cast<uintptr_t>(src) & ~uintptr_t(3));
  Word* d = reinterpret_cast<Word*>(dst);
  uint32_t lo = s[0];
  int words = bytes >> 2;
  for (; words >= 4; words -= 4) {
    const uint32_t w1 = s[1], w2 = s[2], w3 = s[3], w4 = s[4];
    d[0] = (lo >> shift) | (w1 << (32 - shift));
    d[1] = (w1 >> shift) | (w2 << (32 - shift));
    d[2] = (w2 >> shift) | (w3 << (32 - shift));
    d[3] = (w3 >> shift) | (w4 << (32 - shift));
    lo = w4;
    s += 4;
    d += 4;
  }
  for (; words > 0; --words) {
    const uint32_t hi = s[1];
    *d++ = (lo >> shift) | (hi << (32 - shift));
    lo = hi;
    ++s;
  }
  const int done = bytes & ~3;
  for (int i = done; i < bytes; ++i) dst[i] = src[i];
}

void PackRows(const int8_t* src, int rows, int k, int src_stride, int stride,
              int8_t* dst) {
  for (int row = 0; row < rows; ++row) {
    CopyBytes(dst, src, k);
    memset(dst + k, 0, stride - k);
    src += src_stride;
    dst += stride;
  }
}

// dst[c][d] = src[d][c] for a 4x4 block of bytes: four source rows of four
// columns in, four destination rows of four depths out (little-endian).
inline void Transpose4x4(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                         Word* d0, Word* d1, Word* d2, Word* d3) {
  const uint32_t t0 = (w0 & 0x00ff00ffu) | ((w1 & 0x00ff00ffu) << 8);
  const uint32_t t1 = ((w0 >> 8) & 0x00ff00ffu) | (w1 & 0xff00ff00u);
  const uint32_t t2 = (w2 & 0x00ff00ffu) | ((w3 & 0x00ff00ffu) << 8);
  const uint32_t t3 = ((w2 >> 8) & 0x00ff00ffu) | (w3 & 0xff00ff00u);
  *d0 = (t0 & 0xffffu) | (t2 << 16);
  *d1 = (t1 & 0xffffu) | (t3 << 16);
  *d2 = (t0 >> 16) | (t2 & 0xffff0000u);
  *d3 = (t1 >> 16) | (t3 & 0xffff0000u);
}

// BERT V is interleaved across eight heads. The NPU needs one padded
// 128-byte row per channel, with the 125 tokens contiguous in each row.
constexpr int kValueTokens = 125;
constexpr int kValueChannels = 64;
constexpr int kValueInputStride = 8 * kValueChannels;
constexpr int kValuePackedStride = (kValueTokens + 3) & ~3;

void PackValueHead(const int8_t* src, int8_t* dst) {
  constexpr int kFullTokens = kValueTokens & ~3;
  constexpr int kInputWords = kValueInputStride / sizeof(Word);
  constexpr int kPackedWords = kValuePackedStride / sizeof(Word);
  const auto* input = reinterpret_cast<const Word*>(src);
  auto* output = reinterpret_cast<Word*>(dst);
  for (int depth = 0; depth < kFullTokens; depth += 4) {
    const Word* in = input + depth * kInputWords;
    for (int col = 0; col < kValueChannels; col += 4, ++in) {
      Word* out = output + col * kPackedWords + depth / sizeof(Word);
      Transpose4x4(in[0], in[kInputWords], in[2 * kInputWords],
                   in[3 * kInputWords], out, out + kPackedWords,
                   out + 2 * kPackedWords, out + 3 * kPackedWords);
    }
  }

  // Token 124 is the only byte in the last word of each packed row.
  // The unsigned byte load supplies all three zero padding bytes.
  const auto* tail =
      reinterpret_cast<const uint8_t*>(src + kFullTokens * kValueInputStride);
  for (int col = 0; col < kValueChannels; ++col) {
    output[col * kPackedWords + kFullTokens / sizeof(Word)] = tail[col];
  }
}

// Combine the RHS transpose and DMA padding in a single pass.
void PackTransposedRows(const int8_t* src, int cols, int k, int src_stride,
                        int dst_stride, int8_t* dst) {
  if (cols == kValueChannels && k == kValueTokens &&
      src_stride == kValueInputStride && dst_stride == kValuePackedStride &&
      (reinterpret_cast<uintptr_t>(src) & 3u) == 0) {
    PackValueHead(src, dst);
    return;
  }
  int col = 0;
  // Word path: whole 4x4 blocks; the last partial block of depths reads
  // zeros for the missing rows, which is the DMA padding.
  if (((reinterpret_cast<uintptr_t>(src) | src_stride | dst_stride) & 3u) ==
          0 &&
      dst_stride == ((k + 3) & ~3)) {
    // Depth on the outside: four source rows at a time stay in the D-cache
    // even when src_stride is large (rows 512 apart share few cache sets).
    for (int depth = 0; depth < k; depth += 4) {
      const int8_t* in0 = src + static_cast<size_t>(depth) * src_stride;
      const int8_t* in1 = in0 + src_stride;
      const int8_t* in2 = in1 + src_stride;
      const int8_t* in3 = in2 + src_stride;
      const int left = k - depth;
      int8_t* out = dst + depth;
      for (col = 0; col + 4 <= cols; col += 4) {
        const uint32_t w0 = *reinterpret_cast<const Word*>(in0 + col);
        const uint32_t w1 =
            left > 1 ? *reinterpret_cast<const Word*>(in1 + col) : 0;
        const uint32_t w2 =
            left > 2 ? *reinterpret_cast<const Word*>(in2 + col) : 0;
        const uint32_t w3 =
            left > 3 ? *reinterpret_cast<const Word*>(in3 + col) : 0;
        Word* o0 = reinterpret_cast<Word*>(out);
        Word* o1 = reinterpret_cast<Word*>(out + dst_stride);
        Word* o2 = reinterpret_cast<Word*>(out + 2 * dst_stride);
        Word* o3 = reinterpret_cast<Word*>(out + 3 * dst_stride);
        Transpose4x4(w0, w1, w2, w3, o0, o1, o2, o3);
        out += 4 * dst_stride;
      }
    }
    dst += static_cast<size_t>(col) * dst_stride;
  }
  for (; col < cols; ++col) {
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
  const int row_bytes = quant ? n : n * static_cast<int>(sizeof(int32_t));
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
  if (ldc >= row_bytes + 2 * kCacheLine) {
    // Rows far apart: skip the lines between them.
    for (int row = 0; row < m; ++row) {
      InvalidateOutput(static_cast<const int8_t*>(c) + row * ldc, row_bytes);
    }
  } else {
    InvalidateOutput(c, (m - 1) * ldc + row_bytes);
  }
  return status == NPU_OK;
}

// Whether mode 1 accepts these requantization parameters.
bool CanRequant(int32_t multiplier, int shift, int32_t output_offset,
                int32_t act_min, int32_t act_max) {
  return multiplier >= 0 && shift >= -31 && shift <= 30 &&
         output_offset >= -128 && output_offset <= 127 && act_min >= -128 &&
         act_max <= 127 && act_min <= act_max;
}

}  // namespace

bool NpuMulTableInt8(int32_t row_offset, int32_t col_offset,
                     int32_t multiplier, int shift, int32_t output_offset,
                     int32_t act_min, int32_t act_max,
                     int8_t table[256][256]) {
#if TFLITE_SINGLE_ROUNDING
  return false;
#endif
  if (!CanRequant(multiplier, shift, output_offset, act_min, act_max)) {
    return false;
  }
  // Every int8 value as a K = 1 row, padded to the 4-byte stride.
  alignas(kCacheLine) static int8_t ramp[256][4];
  for (int i = 0; i < 256; ++i) ramp[i][0] = static_cast<int8_t>(i - 128);
  quant_table[0] = {0, multiplier, shift};
  const uint32_t quant_word =
      NPU_QUANT_WORD(output_offset, 0, act_min, act_max);
  constexpr int kRows = static_cast<int>(NPU_MAX_M);
  for (int row = 0; row < 256; row += kRows) {
    if (!RunTile(ramp[row], ramp[0], kRows, 256, 1, 4, 4, row_offset,
                 col_offset, table[row], 256, quant_table, quant_word)) {
      return false;
    }
  }
  return true;
}

bool NpuGemmInt8(const int8_t* a, const int8_t* b, const int32_t* bias,
                 int m, int n, int k,
                 const tflite::FullyConnectedParams& params, int8_t* c,
                 bool requantize_on_npu, GemmRhsLayout rhs_layout) {
  const GemmStrides strides = {
      k, rhs_layout == GemmRhsLayout::kRowsOfN ? n : k, n};
  return NpuGemmInt8Strided(a, b, bias, m, n, k, strides, params, c,
                            requantize_on_npu, rhs_layout);
}

bool NpuGemmInt8Strided(const int8_t* a, const int8_t* b, const int32_t* bias,
                        int m, int n, int k, const GemmStrides& strides,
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
      CanRequant(params.output_multiplier, params.output_shift,
                 params.output_offset, params.quantized_activation_min,
                 params.quantized_activation_max);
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
  const bool pack_a = NeedsPacking(a, strides.a);
  const bool transpose_b = rhs_layout == GemmRhsLayout::kRowsOfN;
  const bool pack_b = transpose_b || NeedsPacking(b, strides.b);
  const int lda = pack_a ? packed_stride : strides.a;
  const int ldb = pack_b ? packed_stride : strides.b;
  const int max_n = pack_b ? kPackedBRows : static_cast<int>(NPU_MAX_N);

  for (int row = 0; row < m;) {
    const int rows = std::min(m - row, static_cast<int>(NPU_MAX_M));
    const int8_t* a_tile = a + static_cast<size_t>(row) * strides.a;
    if (pack_a) {
      PackRows(a_tile, rows, k, strides.a, lda, packed_a);
      a_tile = packed_a;
    }
    for (int col = 0; col < n;) {
      const int cols = std::min(n - col, max_n);
      const int8_t* b_tile = b + static_cast<size_t>(col) * strides.b;
      if (transpose_b) {
        PackTransposedRows(b + col, cols, k, strides.b, ldb, packed_b);
        b_tile = packed_b;
      } else if (pack_b) {
        PackRows(b_tile, cols, k, strides.b, ldb, packed_b);
        b_tile = packed_b;
      }
      int8_t* output_tile = c + static_cast<size_t>(row) * strides.c + col;
      const bool direct_output =
          use_requant && cols == n && !NeedsPacking(output_tile, strides.c);
      int ldc = cols * sizeof(int32_t);
      void* npu_output = accumulators;
      if (use_requant) {
        ldc = direct_output ? strides.c : ((cols + 3) & ~3);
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
          int8_t* output = output_tile + static_cast<size_t>(i) * strides.c;
          if (use_requant) {
            CopyBytes(output, packed_c + i * ldc, cols);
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
