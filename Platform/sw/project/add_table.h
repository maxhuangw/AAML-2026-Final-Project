#ifndef PLATFORM_SW_PROJECT_ADD_TABLE_H_
#define PLATFORM_SW_PROJECT_ADD_TABLE_H_

#include "tensorflow/lite/c/common.h"

// int8 ADD through a per-node 256 x 256 table.
//
// An int8 ADD output byte depends only on the two input bytes and on the
// node's quantization parameters, so each ADD node gets a table
// out = T[x][y]. Rows are built on first use, from the TFLM formula:
//
//     s1[x] = rescale(x)            (TFLM: scaled_input1_val, exact call)
//     s2[y] = rescale(y)            (TFLM: scaled_input2_val, exact call)
//     out   = g(s1[x] + s2[y])      (TFLM: rescale of raw_sum, then clamp)
//
// g is non-decreasing in its argument (every rounding step is), so it is
// described by the smallest argument that reaches each output value; those
// 255 thresholds are found once per node with the exact TFLM g. A row is
// then filled with compares instead of 256 fixed-point rescales.
//
// Same-shape inputs and "one input repeats over the leading dimensions" are
// table driven; anything else, and int16, runs the original kernel.
namespace aaml {

TfLiteRegistration WrapTableAdd(const TfLiteRegistration& original);

// Host test hooks. Disabled: the original kernel runs.
void SetAddTableEnabled(bool enabled);
int AddTableNodeCount();
// Fills every row of every table in use and compares all 65536 entries with
// the TFLM per-element ADD. Returns the number of entries that differ.
long AddTableExhaustiveCheck();

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_ADD_TABLE_H_
