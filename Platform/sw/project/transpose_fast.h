#ifndef PLATFORM_SW_PROJECT_TRANSPOSE_FAST_H_
#define PLATFORM_SW_PROJECT_TRANSPOSE_FAST_H_

#include "tensorflow/lite/c/common.h"

// TRANSPOSE that keeps the last dimension in place (perm[last] == last),
// e.g. the attention head split (0, 2, 1, 3). Every output row of the last
// dimension is a contiguous run of the input, so it is copied with memcpy
// instead of one element at a time. Same bytes as the TFLM kernel; other
// permutations and types run the original kernel.
namespace aaml {

TfLiteRegistration WrapTransposeFast(const TfLiteRegistration& original);

// Host test hook. Disabled: the original kernel runs.
void SetTransposeFastEnabled(bool enabled);

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_TRANSPOSE_FAST_H_
