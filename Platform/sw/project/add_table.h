#ifndef PLATFORM_SW_PROJECT_ADD_TABLE_H_
#define PLATFORM_SW_PROJECT_ADD_TABLE_H_

#include <cstdint>

#include "tensorflow/lite/c/common.h"

// int8 ADD through a per-node 256 x 256 table.
//
// An int8 ADD output byte depends only on the two input bytes and on the
// node's quantization parameters, so each ADD node gets a table
// out = T[x][y], filled once (by PrepareAddTable, or at the node's first
// inference) from the TFLM formula:
//
//     s1[x] = rescale(x)            (TFLM: scaled_input1_val, exact call)
//     s2[y] = rescale(y)            (TFLM: scaled_input2_val, exact call)
//     out   = g(s1[x] + s2[y])      (TFLM: rescale of raw_sum, then clamp)
//
// g is non-decreasing in its argument (every rounding step is), so it is
// described by the smallest argument that reaches each output value; those
// 255 thresholds are found once per node with the exact TFLM g. The table is
// then filled with compares instead of 65536 fixed-point rescales.
//
// Same-shape inputs and "one input repeats over the leading dimensions" are
// table driven; anything else, and int16, runs the original kernel.
namespace aaml {

TfLiteRegistration WrapTableAdd(const TfLiteRegistration& original);

// Fills the table of an already prepared ADD node now, during Prepare, instead
// of at its first inference.
void PrepareAddTable(TfLiteContext* context, TfLiteNode* node);

// ADD for all rows (or only the first), handing out each row of `depth` bytes and
// its sum while the row is still in the D-cache. Returns false, without having
// written anything, unless both inputs have the output's shape, everything is
// 4-byte aligned and depth is a multiple of 4 up to 512; run the node normally
// then.
typedef void (*AddRowFn)(void* arg, int row, const int8_t* data, int32_t sum);
bool AddTableByRows(TfLiteContext* context, TfLiteNode* node, int depth,
                    bool first_row_only,
                    AddRowFn fn, void* arg);

// Host test hooks. Disabled: the original kernel runs.
void SetAddTableEnabled(bool enabled);
int AddTableNodeCount();
// Compares all 65536 entries of every table in use with the TFLM per-element
// ADD. Returns the number of entries that differ.
long AddTableExhaustiveCheck();

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_ADD_TABLE_H_
