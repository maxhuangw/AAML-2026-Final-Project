// Host checks for the NPU software emulator (Platform/sw/project/npu_emulator).
// Instructions go through software_cfu_raw(), the same path the firmware uses
// with USE_SOFTWARE_CFU := 1. Expected values come from TFLM's own reference
// kernels, so passing here means "the contract in docs/npu-isa.md reproduces
// TFLM" for the FC and BMM mappings described there.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <vector>

#include "gemm_reference.h"
#include "npu_emulator.h"
#include "npu_gemm.h"
#include "npu_isa.h"
#include "software_cfu.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"

namespace {

int failures = 0;

#define EXPECT(cond, ...)                                    \
  do {                                                       \
    if (!(cond)) {                                           \
      ++failures;                                            \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);       \
      std::printf(__VA_ARGS__);                              \
      std::printf("\n");                                     \
    }                                                        \
  } while (0)

uint32_t Npu(uint32_t opcode, uintptr_t rs1, uintptr_t rs2) {
  return software_cfu_raw(opcode & 7u, opcode >> 3, (CfuWord)rs1, (CfuWord)rs2);
}

uint32_t Rng() {
  static uint32_t state = 0x12345678u;
  state = state * 1664525u + 1013904223u;
  return state >> 8;
}
int RandInt(int lo, int hi) { return lo + (int)(Rng() % (uint32_t)(hi - lo + 1)); }
void Fill(std::vector<int8_t>& v) {
  for (auto& x : v) x = (int8_t)RandInt(-128, 127);
}
int RoundUp4(int v) { return (v + 3) & ~3; }
tflite::RuntimeShape Shape(std::initializer_list<int32_t> dims) {
  return tflite::RuntimeShape((int)dims.size(), dims.begin());
}

// Copies rows x cols int8 from a dense buffer into one with the given stride.
std::vector<int8_t> Pad(const int8_t* src, int rows, int cols, int stride) {
  std::vector<int8_t> dst((size_t)rows * stride, 0x5A);
  for (int r = 0; r < rows; ++r) std::memcpy(&dst[(size_t)r * stride], src + (size_t)r * cols, cols);
  return dst;
}

struct Gemm {
  const int8_t* a; int lda;
  const int8_t* b; int ldb;
  void* c; int ldc;
  int m, n, k;
  int a_offset, b_offset;
};

uint32_t Run(const Gemm& g, uint32_t mode, const NpuQuantEntry* table = nullptr,
             uint32_t quant_word = 0) {
  Npu(NPU_OP_SET_SHAPE, g.m, ((uint32_t)g.n << 16) | (uint32_t)g.k);
  Npu(NPU_OP_SET_A, (uintptr_t)g.a, g.lda);
  Npu(NPU_OP_SET_B, (uintptr_t)g.b, g.ldb);
  Npu(NPU_OP_SET_C, (uintptr_t)g.c, g.ldc);
  uint32_t s = Npu(NPU_OP_SET_OFFSET, (uintptr_t)(intptr_t)g.a_offset, (uintptr_t)(intptr_t)g.b_offset);
  if (s != NPU_OK) return s;
  if (mode == NPU_MODE_REQUANT_I8) Npu(NPU_OP_SET_QUANT, (uintptr_t)table, quant_word);
  s = Npu(NPU_OP_START, mode, 0);
  if (s != NPU_OK) return s;
  return Npu(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
}

void CheckHandVector() {
  const int8_t a[] = {1, -2, 3, 0, 0, 4, -1, 0};   // [2,3], lda 4
  const int8_t bt[] = {2, -1, 4, 0, 1, 3, -2, 0};  // Bᵀ [2,3], ldb 4
  int32_t c[4] = {};
  const uint32_t s = Run({a, 4, bt, 4, c, 8, 2, 2, 3, 0, 0}, NPU_MODE_RAW_I32);
  EXPECT(s == NPU_OK, "hand vector status %u", s);
  const int32_t want[] = {16, -11, -8, 14};
  for (int i = 0; i < 4; ++i) EXPECT(c[i] == want[i], "hand C[%d]=%d want %d", i, c[i], want[i]);
}

// Raw mode, zero offsets, against aaml::GemmReference (B given as [K,N]).
void CheckRawAgainstGemmReference(int m, int n, int k) {
  std::vector<int8_t> a((size_t)m * k), bt((size_t)n * k), b((size_t)k * n);
  Fill(a);
  Fill(bt);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < k; ++j) b[(size_t)j * n + i] = bt[(size_t)i * k + j];
  std::vector<int32_t> want((size_t)m * n), got((size_t)m * n, 0x7777);
  aaml::GemmReference(a.data(), b.data(), want.data(), m, n, k);
  const int lda = RoundUp4(k);
  auto ap = Pad(a.data(), m, k, lda), bp = Pad(bt.data(), n, k, lda);
  const uint32_t s = Run({ap.data(), lda, bp.data(), lda, got.data(), n * 4, m, n, k, 0, 0},
                         NPU_MODE_RAW_I32);
  EXPECT(s == NPU_OK, "raw %dx%dx%d status %u", m, n, k, s);
  int bad = 0;
  for (size_t i = 0; i < want.size(); ++i) bad += want[i] != got[i];
  EXPECT(bad == 0, "raw %dx%dx%d: %d mismatches", m, n, k, bad);
}

// Raw mode with offsets and a padded C stride against a direct loop.
void CheckRawOffsets(int m, int n, int k, int a_off, int b_off) {
  std::vector<int8_t> a((size_t)m * k), bt((size_t)n * k);
  Fill(a);
  Fill(bt);
  const int lda = RoundUp4(k) + 8, ldc = n * 4 + 16;
  auto ap = Pad(a.data(), m, k, lda), bp = Pad(bt.data(), n, k, lda);
  std::vector<uint8_t> c((size_t)m * ldc, 0xEE);
  const uint32_t s = Run({ap.data(), lda, bp.data(), lda, c.data(), ldc, m, n, k, a_off, b_off},
                         NPU_MODE_RAW_I32);
  EXPECT(s == NPU_OK, "offset raw status %u", s);
  int bad = 0;
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      int32_t want = 0;
      for (int t = 0; t < k; ++t)
        want += (a[(size_t)i * k + t] + a_off) * (bt[(size_t)j * k + t] + b_off);
      int32_t got;
      std::memcpy(&got, &c[(size_t)i * ldc + j * 4], 4);
      bad += got != want;
    }
    // Bytes between rows must stay untouched.
    for (int p = n * 4; p < ldc; ++p) bad += c[(size_t)i * ldc + p] != 0xEE;
  }
  EXPECT(bad == 0, "offset raw %dx%dx%d (%d,%d): %d mismatches", m, n, k, a_off, b_off, bad);
}

NpuQuantEntry RandomQuant(bool with_bias) {
  NpuQuantEntry q;
  q.bias = with_bias ? RandInt(-40000, 40000) : 0;
  q.multiplier = (int32_t)((1u << 30) + (Rng() % (1u << 30)));  // [2^30, 2^31)
  q.shift = RandInt(-14, -6);
  return q;
}

// FC int8 per-channel: NPU A = input [M,K], B = filter [N,K], b_offset = 0.
void CheckFullyConnected(int m, int n, int k) {
  std::vector<int8_t> in((size_t)m * k), w((size_t)n * k);
  Fill(in);
  Fill(w);
  std::vector<int32_t> bias(n), mult(n);
  std::vector<int> shift(n);
  std::vector<NpuQuantEntry> table(n);
  for (int i = 0; i < n; ++i) {
    table[i] = RandomQuant(true);
    bias[i] = table[i].bias;
    mult[i] = table[i].multiplier;
    shift[i] = table[i].shift;
  }
  tflite::FullyConnectedParams p{};
  p.input_offset = RandInt(-127, 128);
  p.output_offset = RandInt(-128, 127);
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  std::vector<int8_t> want((size_t)m * n), got((size_t)m * n, 0x11);
  tflite::reference_integer_ops::FullyConnectedPerChannel(
      p, mult.data(), shift.data(), Shape({m, k}), in.data(),
      Shape({n, k}), w.data(), Shape({n}), bias.data(),
      Shape({m, n}), want.data());

  const int lda = RoundUp4(k);
  auto ip = Pad(in.data(), m, k, lda), wp = Pad(w.data(), n, k, lda);
  const int ldc = RoundUp4(n);
  std::vector<int8_t> c((size_t)m * ldc, 0x11);
  const uint32_t s = Run({ip.data(), lda, wp.data(), lda, c.data(), ldc, m, n, k, p.input_offset, 0},
                         NPU_MODE_REQUANT_I8, table.data(),
                         NPU_QUANT_WORD(p.output_offset, NPU_QUANT_PER_CHANNEL, -128, 127));
  EXPECT(s == NPU_OK, "FC status %u", s);
  int bad = 0;
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) bad += c[(size_t)i * ldc + j] != want[(size_t)i * n + j];
  EXPECT(bad == 0, "FC %dx%dx%d: %d mismatches vs TFLM", m, n, k, bad);
}

// BMM int8, one head, in TFLM reference layout: lhs [rows,K], rhs stored as
// [cols,K], output stored as [cols,rows]. NPU: A = rhs, B = lhs, C ldc = rows.
// Transposed FC (for V): NPU A = filter [N,K] as M rows, B = input [T,K],
// per-row quant. C[n][t] must equal TFLM's FC output transposed.
void CheckFullyConnectedTransposed(int tokens, int n, int k) {
  std::vector<int8_t> in((size_t)tokens * k), w((size_t)n * k);
  Fill(in);
  Fill(w);
  std::vector<int32_t> bias(n), mult(n);
  std::vector<int> shift(n);
  std::vector<NpuQuantEntry> table(n);
  for (int i = 0; i < n; ++i) {
    table[i] = RandomQuant(true);
    bias[i] = table[i].bias;
    mult[i] = table[i].multiplier;
    shift[i] = table[i].shift;
  }
  tflite::FullyConnectedParams p{};
  p.input_offset = RandInt(-127, 128);
  p.output_offset = RandInt(-128, 127);
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  std::vector<int8_t> want((size_t)tokens * n);
  tflite::reference_integer_ops::FullyConnectedPerChannel(
      p, mult.data(), shift.data(), Shape({tokens, k}), in.data(), Shape({n, k}), w.data(),
      Shape({n}), bias.data(), Shape({tokens, n}), want.data());

  const int lda = RoundUp4(k), ldc = RoundUp4(tokens);  // 125 tokens -> stride 128
  auto wp = Pad(w.data(), n, k, lda), ip = Pad(in.data(), tokens, k, lda);
  std::vector<int8_t> c((size_t)n * ldc, 0x33);
  int bad = 0;
  // M is limited to NPU_MAX_M, so split the output channels into row blocks.
  for (int m0 = 0; m0 < n; m0 += (int)NPU_MAX_M) {
    const int rows = n - m0 < (int)NPU_MAX_M ? n - m0 : (int)NPU_MAX_M;
    const uint32_t s = Run({&wp[(size_t)m0 * lda], lda, ip.data(), lda, &c[(size_t)m0 * ldc], ldc,
                            rows, tokens, k, 0, p.input_offset},
                           NPU_MODE_REQUANT_I8, &table[m0],
                           NPU_QUANT_WORD(p.output_offset,
                                          NPU_QUANT_PER_CHANNEL | NPU_QUANT_PER_ROW, -128, 127));
    EXPECT(s == NPU_OK, "FCᵀ status %u", s);
  }
  for (int j = 0; j < n; ++j)
    for (int t = 0; t < tokens; ++t) bad += c[(size_t)j * ldc + t] != want[(size_t)t * n + j];
  EXPECT(bad == 0, "FCᵀ tokens=%d N=%d K=%d: %d mismatches vs TFLM", tokens, n, k, bad);
}

void CheckBatchMatMul(int rows, int cols, int k) {
  std::vector<int8_t> lhs((size_t)rows * k), rhs((size_t)cols * k);
  Fill(lhs);
  Fill(rhs);
  tflite::FullyConnectedParams p{};
  NpuQuantEntry q = RandomQuant(false);
  p.input_offset = RandInt(-127, 128);
  p.weights_offset = RandInt(-127, 128);
  p.output_offset = RandInt(-128, 127);
  p.output_multiplier = q.multiplier;
  p.output_shift = q.shift;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  std::vector<int8_t> want((size_t)rows * cols);
  tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
      p, Shape({1, rows, k}), lhs.data(), Shape({1, k, cols}),
      rhs.data(), Shape({1, cols, rows}), want.data());

  std::vector<int8_t> driver_output(want.size());
  EXPECT(aaml::NpuGemmInt8(rhs.data(), lhs.data(), nullptr, cols, rows, k,
                           p, driver_output.data()),
         "BMM driver rejected rows=%d cols=%d K=%d", rows, cols, k);
  EXPECT(driver_output == want, "BMM driver mismatch vs TFLM");

  // K = 125 rows are not 4-byte aligned: repack to a stride of 128.
  const int ld = RoundUp4(k), ldc = RoundUp4(rows);
  auto ap = Pad(rhs.data(), cols, k, ld), bp = Pad(lhs.data(), rows, k, ld);
  std::vector<int8_t> c((size_t)cols * ldc, 0x22);
  const uint32_t s = Run({ap.data(), ld, bp.data(), ld, c.data(), ldc, cols, rows, k,
                          p.input_offset, p.weights_offset},
                         NPU_MODE_REQUANT_I8, &q, NPU_QUANT_WORD(p.output_offset, 0, -128, 127));
  EXPECT(s == NPU_OK, "BMM status %u", s);
  int bad = 0;
  for (int j = 0; j < cols; ++j)
    for (int i = 0; i < rows; ++i) bad += c[(size_t)j * ldc + i] != want[(size_t)j * rows + i];
  EXPECT(bad == 0, "BMM rows=%d cols=%d K=%d: %d mismatches vs TFLM", rows, cols, k, bad);
}

void CheckFullyConnectedDriver() {
  // Exercise unaligned bases, both tile boundaries and per-output bias.
  constexpr int m = 129;
  constexpr int n = 131;
  constexpr int k = 7;
  std::vector<int8_t> input(m * k + 1), weights(n * k + 1);
  Fill(input);
  Fill(weights);
  std::vector<int32_t> bias(n);
  for (int32_t& value : bias) value = RandInt(-1000, 1000);

  tflite::FullyConnectedParams params{};
  params.input_offset = -19;
  params.weights_offset = 43;
  params.output_offset = 22;
  params.output_multiplier = 1 << 30;
  params.output_shift = -7;
  params.quantized_activation_min = -100;
  params.quantized_activation_max = 99;
  std::vector<int8_t> want(m * n), got(want.size());
  tflite::reference_integer_ops::FullyConnected(
      params, Shape({m, k}), input.data() + 1, Shape({n, k}),
      weights.data() + 1, Shape({n}), bias.data(), Shape({m, n}), want.data());
  EXPECT(aaml::NpuGemmInt8(input.data() + 1, weights.data() + 1, bias.data(),
                           m, n, k, params, got.data()),
         "FC driver rejected tiled input");
  EXPECT(got == want, "FC mode 1 driver mismatch vs TFLM");
  std::fill(got.begin(), got.end(), 0);
  EXPECT(aaml::NpuGemmInt8(input.data() + 1, weights.data() + 1, bias.data(),
                           m, n, k, params, got.data(), false),
         "FC RAW_I32 driver rejected tiled input");
  EXPECT(got == want, "FC RAW_I32 driver mismatch vs TFLM");
  std::vector<int8_t> rhs_k_by_n(k * n);
  for (int depth = 0; depth < k; ++depth) {
    for (int col = 0; col < n; ++col) {
      rhs_k_by_n[depth * n + col] = weights[1 + col * k + depth];
    }
  }
  std::fill(got.begin(), got.end(), 0);
  EXPECT(aaml::NpuGemmInt8(input.data() + 1, rhs_k_by_n.data(), bias.data(),
                           m, n, k, params, got.data(), true,
                           aaml::GemmRhsLayout::kRowsOfN),
         "Fused RHS packing rejected tiled input");
  EXPECT(got == want, "Fused RHS packing mismatch vs TFLM");
}

void CheckRequantMultiply() {
  int bad = 0;
  const int32_t xs[] = {0, 1, -1, 2, -2, 3, -3, 1 << 20, -(1 << 20), INT32_MAX, INT32_MIN};
  const int32_t ms[] = {0, 1, 1 << 30, (1 << 30) + 1, INT32_MAX};
  for (int32_t x : xs)
    for (int32_t mlt : ms)
      for (int sh = -31; sh <= 0; ++sh)
        bad += npu_requant_multiply(x, mlt, sh) != tflite::MultiplyByQuantizedMultiplier(x, mlt, sh);
  for (int i = 0; i < 200000; ++i) {
    const int32_t x = (int32_t)(Rng() << 8 | (Rng() & 0xFF));
    const int32_t mlt = (int32_t)(Rng() << 7);
    const int sh = RandInt(-31, 0);
    bad += npu_requant_multiply(x, mlt, sh) != tflite::MultiplyByQuantizedMultiplier(x, mlt, sh);
    const int32_t small = RandInt(-(1 << 16), 1 << 16);
    const int ls = RandInt(1, 14);
    bad += npu_requant_multiply(small, mlt, ls) != tflite::MultiplyByQuantizedMultiplier(small, mlt, ls);
  }
  EXPECT(bad == 0, "requant multiply: %d mismatches vs TFLM", bad);
}

void CheckErrors() {
  alignas(4) int8_t buf[64] = {};
  alignas(4) int32_t out[16] = {};
  const Gemm ok{buf, 4, buf, 4, out, 16, 2, 2, 3, 0, 0};
  Gemm g = ok;
  g.m = 0;
  EXPECT(Run(g, NPU_MODE_RAW_I32) == NPU_BAD_SHAPE, "M=0");
  EXPECT(Npu(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0) == NPU_BAD_SHAPE, "WAIT after rejected START");
  g = ok; g.m = NPU_MAX_M + 1;
  EXPECT(Run(g, NPU_MODE_RAW_I32) == NPU_BAD_SHAPE, "M too large");
  g = ok; g.k = NPU_MAX_K + 1;
  EXPECT(Run(g, NPU_MODE_RAW_I32) == NPU_BAD_SHAPE, "K too large");
  g = ok; g.a = buf + 1;
  EXPECT(Run(g, NPU_MODE_RAW_I32) == NPU_BAD_ALIGN, "misaligned A");
  g = ok; g.ldb = 6;
  EXPECT(Run(g, NPU_MODE_RAW_I32) == NPU_BAD_ALIGN, "misaligned ldb");
  g = ok; g.ldc = 4;
  EXPECT(Run(g, NPU_MODE_RAW_I32) == NPU_BAD_ARG, "ldc < N*4");
  g = ok; g.a_offset = 129;
  EXPECT(Run(g, NPU_MODE_RAW_I32) == NPU_BAD_ARG, "offset out of range");
  EXPECT(Run(ok, 2) == NPU_BAD_OP, "bad mode");
  EXPECT(Npu(NPU_OP_WAIT, 9, 0) == NPU_BAD_OP, "bad WAIT selector");
  NpuQuantEntry bad_q{0, 1 << 30, 31};
  EXPECT(Run(ok, NPU_MODE_REQUANT_I8, &bad_q, NPU_QUANT_WORD(0, 0, -128, 127)) == NPU_BAD_ARG,
         "shift out of range");
  EXPECT(Run(ok, NPU_MODE_RAW_I32) == NPU_OK, "valid run after errors");
  EXPECT(software_cfu_raw(1, 0x41, 0, 0) == NPU_BAD_OP,
         "reject unassigned funct3/funct7 pair");
  EXPECT(software_cfu_raw(5, 0x45, 0, 0) == NPU_BAD_OP,
         "reject reserved funct7");
  // Other funct7 values keep the template's behaviour.
  EXPECT(software_cfu_raw(0, 5, 1, 2) == 8, "template scalar op");
}

}  // namespace

int main() {
  npu_emulator_reset();
  CheckHandVector();
  CheckRawAgainstGemmReference(1, 2, 3);
  CheckRawAgainstGemmReference(125, 64, 125);
  CheckRawAgainstGemmReference(7, 33, 2048);
  CheckRawOffsets(5, 9, 13, -127, 128);
  CheckRawOffsets(125, 16, 64, 56, -3);
  CheckRequantMultiply();
  CheckFullyConnected(1, 2, 512);       // classifier
  CheckFullyConnected(125, 96, 512);    // projection (column subset)
  CheckFullyConnected(13, 40, 2048);    // FFN down
  CheckFullyConnectedTransposed(125, 160, 512);  // V projection written as Vᵀ
  CheckFullyConnectedDriver();
  CheckBatchMatMul(125, 125, 64);       // Q x Kᵀ, one head
  CheckBatchMatMul(64, 125, 125);       // Aligned INT8 output stride
  CheckBatchMatMul(125, 64, 125);       // P x V, one head
  CheckErrors();
  if (failures) {
    std::printf("NPU emulator checks FAILED (%d)\n", failures);
    return 1;
  }
  std::printf("NPU emulator checks passed\n");
  return 0;
}
