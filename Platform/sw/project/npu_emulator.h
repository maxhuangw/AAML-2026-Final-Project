// Software model of the NPU in docs/npu-isa.md. It is the executable form of
// the contract: the RTL and the driver must both agree with it bit for bit.
// software_cfu_raw() routes packed NPU operation keys here when the firmware is
// built with USE_SOFTWARE_CFU := 1.
#ifndef AAML_NPU_EMULATOR_H_
#define AAML_NPU_EMULATOR_H_

#include <stdint.h>

// Executes one NPU instruction. rs1/rs2 carry addresses as uintptr_t so the
// same model also runs in 64-bit host tests. START completes synchronously.
uint32_t npu_emulator_op(uint32_t opcode, uintptr_t rs1, uintptr_t rs2);

// Clears all emulated registers to their reset values.
void npu_emulator_reset(void);

// TFLM MultiplyByQuantizedMultiplier, double-rounding variant (the build does
// not define TFLITE_SINGLE_ROUNDING), written with plain integer operations
// so the RTL can follow it step by step.
int32_t npu_requant_multiply(int32_t x, int32_t multiplier, int32_t shift);

#endif  // AAML_NPU_EMULATOR_H_
