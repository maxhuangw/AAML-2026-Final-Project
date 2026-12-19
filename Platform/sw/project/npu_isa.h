// NPU instruction set shared by the driver, the software emulator and tests.
// The contract is docs/npu-isa.md; change that document before changing this.
#ifndef AAML_NPU_ISA_H_
#define AAML_NPU_ISA_H_

#include <stdint.h>

// cfu_raw_op_hw passes these instruction fields to the assembler as text.
#define NPU_FUNCT7 0x40
// funct7 0x41..0x4F are reserved for future NPU instruction groups.

// funct3 values.
#define NPU_SET_SHAPE 0   // rs1 = M, rs2 = (N << 16) | K
#define NPU_SET_A 1       // rs1 = A address, rs2 = lda (bytes)
#define NPU_SET_B 2       // rs1 = B address, rs2 = ldb (bytes)
#define NPU_SET_C 3       // rs1 = C address, rs2 = ldc (bytes)
#define NPU_SET_OFFSET 4  // rs1 = a_offset (-zA), rs2 = b_offset (-zB)
#define NPU_SET_QUANT 5   // rs1 = quant table address, rs2 = NPU_QUANT_WORD()
#define NPU_START 6       // rs1 = NPU_MODE_*
#define NPU_WAIT 7        // rs1 = NPU_WAIT_*

// START modes.
#define NPU_MODE_RAW_I32 0u    // C = raw int32 accumulators
#define NPU_MODE_REQUANT_I8 1u // C = requantized int8

// WAIT selectors.
#define NPU_WAIT_BLOCK 0u
#define NPU_WAIT_POLL 1u
#define NPU_WAIT_CYCLES_LOAD 2u
#define NPU_WAIT_CYCLES_COMPUTE 3u
#define NPU_WAIT_CYCLES_STORE 4u
#define NPU_POLL_BUSY 0x80000000u

// Status codes.
#define NPU_OK 0u
#define NPU_BUSY 1u
#define NPU_BAD_SHAPE 2u
#define NPU_BAD_ALIGN 3u
#define NPU_BAD_OP 4u
#define NPU_AXI_ERR 5u
#define NPU_BAD_ARG 6u

// Limits.
#define NPU_MAX_M 128u
#define NPU_MAX_N 4096u
#define NPU_MAX_K 2048u
#define NPU_MIN_OFFSET (-128)
#define NPU_MAX_OFFSET 128

// SET_QUANT flags.
#define NPU_QUANT_PER_CHANNEL 0x01u  // table has one entry per channel
#define NPU_QUANT_PER_ROW 0x02u      // with PER_CHANNEL: index by m (M entries), not n

#define NPU_QUANT_WORD(out_zp, flags, act_min, act_max)                  \
  ((((uint32_t)(uint8_t)(int8_t)(act_max)) << 24) |                      \
   (((uint32_t)(uint8_t)(int8_t)(act_min)) << 16) |                      \
   (((uint32_t)(uint8_t)(flags)) << 8) | ((uint32_t)(uint8_t)(int8_t)(out_zp)))

// One requant table entry, 12 bytes. shift follows TFLM: positive = left.
typedef struct {
  int32_t bias;
  int32_t multiplier;
  int32_t shift;
} NpuQuantEntry;

#endif  // AAML_NPU_ISA_H_
