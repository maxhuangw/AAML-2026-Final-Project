#include "npu_emulator.h"

#include "npu_isa.h"

namespace {

struct NpuRegs {
  uint32_t m, n, k;
  uintptr_t a, b, c, quant;
  uint32_t lda, ldb, ldc;
  int32_t a_offset, b_offset;
  int32_t out_zp, act_min, act_max;
  uint32_t quant_flags;
  uint32_t status;
};

NpuRegs regs;

inline int32_t AsI32(uintptr_t v) { return (int32_t)(uint32_t)v; }
inline int32_t SignExtend8(uint32_t v) { return (int32_t)(int8_t)(uint8_t)v; }
inline bool Aligned4(uintptr_t v) { return (v & 3u) == 0; }

// gemmlowp::SaturatingRoundingDoublingHighMul for int32.
int32_t SaturatingRoundingDoublingHighMul(int32_t a, int32_t b) {
  if (a == b && a == INT32_MIN) return INT32_MAX;
  const int64_t ab = (int64_t)a * (int64_t)b;
  const int64_t nudge = ab >= 0 ? (1ll << 30) : (1ll - (1ll << 30));
  // C++ division truncates toward zero, as gemmlowp relies on.
  return (int32_t)((ab + nudge) / (1ll << 31));
}

// gemmlowp::RoundingDivideByPOT for int32, exponent in [0, 31].
int32_t RoundingDivideByPOT(int32_t x, int exponent) {
  const int32_t mask = (int32_t)((1ll << exponent) - 1);
  const int32_t remainder = x & mask;
  const int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

bool QuantEntryValid(const NpuQuantEntry& q) {
  return q.multiplier >= 0 && q.shift >= -31 && q.shift <= 30;
}

uint32_t Start(uint32_t mode) {
  if (mode != NPU_MODE_RAW_I32 && mode != NPU_MODE_REQUANT_I8) return NPU_BAD_OP;
  if (regs.m < 1 || regs.m > NPU_MAX_M || regs.n < 1 || regs.n > NPU_MAX_N ||
      regs.k < 1 || regs.k > NPU_MAX_K) {
    return NPU_BAD_SHAPE;
  }
  const bool requant = mode == NPU_MODE_REQUANT_I8;
  const uint32_t out_bytes = requant ? 1u : 4u;
  if (!Aligned4(regs.a) || !Aligned4(regs.b) || !Aligned4(regs.c) ||
      !Aligned4(regs.lda) || !Aligned4(regs.ldb) || !Aligned4(regs.ldc) ||
      (requant && !Aligned4(regs.quant))) {
    return NPU_BAD_ALIGN;
  }
  if (regs.lda < regs.k || regs.ldb < regs.k || regs.ldc < regs.n * out_bytes) {
    return NPU_BAD_ARG;
  }

  const NpuQuantEntry* table = (const NpuQuantEntry*)regs.quant;
  const bool per_channel = (regs.quant_flags & NPU_QUANT_PER_CHANNEL) != 0;
  const bool per_row = per_channel && (regs.quant_flags & NPU_QUANT_PER_ROW) != 0;
  if (requant) {
    if (regs.act_min > regs.act_max) return NPU_BAD_ARG;
    const uint32_t entries = per_row ? regs.m : per_channel ? regs.n : 1u;
    for (uint32_t i = 0; i < entries; ++i) {
      if (!QuantEntryValid(table[i])) return NPU_BAD_ARG;
    }
  }

  for (uint32_t m = 0; m < regs.m; ++m) {
    const int8_t* a_row = (const int8_t*)(regs.a + (uintptr_t)m * regs.lda);
    for (uint32_t n = 0; n < regs.n; ++n) {
      const int8_t* b_row = (const int8_t*)(regs.b + (uintptr_t)n * regs.ldb);
      // |(a+off)*(b+off)| <= 256*256 and K <= 2048, so int32 cannot overflow.
      int32_t acc = 0;
      for (uint32_t k = 0; k < regs.k; ++k) {
        acc += ((int32_t)a_row[k] + regs.a_offset) *
               ((int32_t)b_row[k] + regs.b_offset);
      }
      const uintptr_t c_row = regs.c + (uintptr_t)m * regs.ldc;
      if (!requant) {
        ((int32_t*)c_row)[n] = acc;
        continue;
      }
      const NpuQuantEntry& q = table[per_row ? m : per_channel ? n : 0];
      int32_t x = acc + q.bias;
      x = npu_requant_multiply(x, q.multiplier, q.shift);
      x += regs.out_zp;
      if (x < regs.act_min) x = regs.act_min;
      if (x > regs.act_max) x = regs.act_max;
      ((int8_t*)c_row)[n] = (int8_t)x;
    }
  }
  return NPU_OK;
}

}  // namespace

int32_t npu_requant_multiply(int32_t x, int32_t multiplier, int32_t shift) {
  const int left_shift = shift > 0 ? shift : 0;
  const int right_shift = shift > 0 ? 0 : -shift;
  // x * (1 << left_shift) with two's-complement wraparound, as on RV32.
  const int32_t shifted = (int32_t)((uint32_t)x << left_shift);
  return RoundingDivideByPOT(
      SaturatingRoundingDoublingHighMul(shifted, multiplier), right_shift);
}

// Matches the RTL reset: every register is zero.
void npu_emulator_reset(void) { regs = NpuRegs(); }

uint32_t npu_emulator_op(uint32_t opcode, uintptr_t rs1, uintptr_t rs2) {
  switch (opcode) {
    case NPU_OP_SET_SHAPE:
      regs.m = (uint32_t)rs1;
      regs.n = ((uint32_t)rs2 >> 16) & 0xFFFFu;
      regs.k = (uint32_t)rs2 & 0xFFFFu;
      return NPU_OK;
    case NPU_OP_SET_A:
      regs.a = rs1;
      regs.lda = (uint32_t)rs2;
      return NPU_OK;
    case NPU_OP_SET_B:
      regs.b = rs1;
      regs.ldb = (uint32_t)rs2;
      return NPU_OK;
    case NPU_OP_SET_C:
      regs.c = rs1;
      regs.ldc = (uint32_t)rs2;
      return NPU_OK;
    case NPU_OP_SET_OFFSET: {
      const int32_t a_off = AsI32(rs1);
      const int32_t b_off = AsI32(rs2);
      if (a_off < NPU_MIN_OFFSET || a_off > NPU_MAX_OFFSET ||
          b_off < NPU_MIN_OFFSET || b_off > NPU_MAX_OFFSET) {
        return NPU_BAD_ARG;
      }
      regs.a_offset = a_off;
      regs.b_offset = b_off;
      return NPU_OK;
    }
    case NPU_OP_SET_QUANT:
      regs.quant = rs1;
      regs.out_zp = SignExtend8((uint32_t)rs2);
      regs.quant_flags = ((uint32_t)rs2 >> 8) & 0xFFu;
      regs.act_min = SignExtend8((uint32_t)rs2 >> 16);
      regs.act_max = SignExtend8((uint32_t)rs2 >> 24);
      return NPU_OK;
    case NPU_OP_START:
      // The emulator finishes inside START, so it is never BUSY.
      regs.status = Start((uint32_t)rs1);
      return regs.status;
    case NPU_OP_WAIT:
      switch ((uint32_t)rs1) {
        case NPU_WAIT_BLOCK:
        case NPU_WAIT_POLL:
          return regs.status;
        case NPU_WAIT_CYCLES_LOAD:
        case NPU_WAIT_CYCLES_COMPUTE:
        case NPU_WAIT_CYCLES_STORE:
          return 0;  // No cycle model in the emulator.
        default:
          return NPU_BAD_OP;
      }
    default:
      return NPU_BAD_OP;
  }
}
