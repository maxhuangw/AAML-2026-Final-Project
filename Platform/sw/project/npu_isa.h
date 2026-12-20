// NPU instruction set shared by the driver, the software emulator and tests.
// The contract is docs/npu-isa.md; change that document before changing this.
#ifndef AAML_NPU_ISA_H_
#define AAML_NPU_ISA_H_

#include <stdint.h>

// Keep the instruction fields as assembler immediates.
#define NPU_FUNCT7 0x40
#define NPU_SET_SHAPE 1
#define NPU_SET_MATRIX 2
#define NPU_FUNCT7_A 0x40
#define NPU_FUNCT7_B 0x41
#define NPU_FUNCT7_C 0x42
#define NPU_SET_OFFSET 3
#define NPU_SET_QUANT 4
#define NPU_STATE 5
#define NPU_FUNCT7_START 0x43
#define NPU_FUNCT7_WAIT 0x44
// funct7 0x45..0x4F are reserved.

// Packed keys for software decoding and instruction traces.
#define NPU_OPCODE(funct3, funct7) (((funct7) << 3) | (funct3))
#define NPU_OP_SET_SHAPE NPU_OPCODE(NPU_SET_SHAPE, NPU_FUNCT7)
#define NPU_OP_SET_A NPU_OPCODE(NPU_SET_MATRIX, NPU_FUNCT7_A)
#define NPU_OP_SET_B NPU_OPCODE(NPU_SET_MATRIX, NPU_FUNCT7_B)
#define NPU_OP_SET_C NPU_OPCODE(NPU_SET_MATRIX, NPU_FUNCT7_C)
#define NPU_OP_SET_OFFSET NPU_OPCODE(NPU_SET_OFFSET, NPU_FUNCT7)
#define NPU_OP_SET_QUANT NPU_OPCODE(NPU_SET_QUANT, NPU_FUNCT7)
#define NPU_OP_START NPU_OPCODE(NPU_STATE, NPU_FUNCT7_START)
#define NPU_OP_WAIT NPU_OPCODE(NPU_STATE, NPU_FUNCT7_WAIT)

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
