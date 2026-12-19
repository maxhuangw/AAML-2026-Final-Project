#ifndef AAML_NPU_GEMM_H_
#define AAML_NPU_GEMM_H_

#include <stdint.h>

namespace tflite {
struct FullyConnectedParams;
}

namespace aaml {

// A and B are contiguous [M,K] and [N,K] respectively. The driver packs
// unaligned inputs as needed. A false result requires recomputing all of C.
bool NpuGemmInt8(const int8_t* a, const int8_t* b, const int32_t* bias,
                 int m, int n, int k,
                 const tflite::FullyConnectedParams& params, int8_t* c);

}  // namespace aaml

#endif  // AAML_NPU_GEMM_H_
