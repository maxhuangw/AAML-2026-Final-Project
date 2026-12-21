#ifndef PLATFORM_SW_PROJECT_ATTENTION_FUSION_H_
#define PLATFORM_SW_PROJECT_ATTENTION_FUSION_H_

#include <cstdint>

#include "tensorflow/lite/c/common.h"

// Attention-score path: SOFTMAX and the three ops that feed it.
//
// 1. SOFTMAX (int8 -> int8) gives the same bytes as the TFLM reference kernel,
//    but evaluates exp() through tables. The reference computes, per element,
//    exp(input - row_max) twice with gemmlowp fixed point. input - row_max is
//    an integer in [-255, 0], so every value the reference can produce is
//    tabulated once per parameter set with the same gemmlowp calls.
//
// 2. In each attention layer
//        t1 = MUL(scores, c0)      c0: constant, one element
//        t2 = ADD(t1, mask)        mask: per column (or same shape)
//        t3 = ADD(t2, c2)          c2: constant, one element
//        p  = SOFTMAX(t3)
//    t3 depends on (score byte, mask byte) only, so it is a 256-entry table per
//    mask value, built with the TFLM per-element MUL/ADD formulas. MUL computes
//    t3 for every element into a static buffer while scores and mask are
//    alive; the two ADDs do nothing; SOFTMAX reads the buffer. With one mask
//    value per column, SOFTMAX instead looks up each row as it needs it.
//
// The ops of a chain must run in order; otherwise Invoke returns an error.
namespace aaml {

TfLiteRegistration WrapAttentionMul(const TfLiteRegistration& original);
TfLiteRegistration WrapAttentionAdd(const TfLiteRegistration& original);
TfLiteRegistration WrapAttentionSoftmax(const TfLiteRegistration& original);

// Whether this run keeps the tensor's rows PaddedStride apart instead of
// contiguous (transpose_view.h): the scores and the probabilities of a fused
// chain whose buffers have the room. BATCH_MATMUL asks before it writes the
// scores and before it reads the probabilities.
bool AttentionTensorIsPadded(TfLiteContext* context, int tensor);

// Host test hooks. Disabled: every op runs its original kernel.
void SetAttentionFusionEnabled(bool enabled);
int AttentionFusedChainCount();
// index counts SOFTMAX ops since the last SetSoftmaxTrace call.
typedef void (*SoftmaxTraceFn)(int index, const int8_t* p, int size);
void SetSoftmaxTrace(SoftmaxTraceFn fn);

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_ATTENTION_FUSION_H_
