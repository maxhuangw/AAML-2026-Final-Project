#ifndef PLATFORM_SW_PROJECT_LAYERNORM_FUSION_H_
#define PLATFORM_SW_PROJECT_LAYERNORM_FUSION_H_

#include <cstdint>

#include "tensorflow/lite/c/common.h"

// LayerNorm fusion.
//
// This BERT model spells every LayerNorm as ten TFLM ops:
//   m  = MEAN(x)                 v2 = ADD(v, eps)      a = MUL(x, s)
//   d  = SQUARED_DIFFERENCE(x, m) rs = RSQRT(v2)       b = MUL(m, s)
//   v  = MEAN(d)                 s  = MUL(rs, gamma)   c = SUB(beta, b)
//                                                      y = ADD(a, c)
// The wrapped kernels below recognise that chain from the tensor wiring and
// compute it one row at a time, reusing each original kernel's own integer
// arithmetic and quantization parameters, so y is bit-identical to running
// the ten ops. Any chain that does not match exactly runs the original ops.
//
// When x comes from an ADD that add_table.h handles, m and v2 are computed in
// that ADD, one row behind it, and staged until the ops that own them run.
//
// The lookup tables depend only on constants and quantization parameters. They
// are filled when the chain's last op is prepared; a row that is missing at
// inference is filled then.
//
// Every tensor is only read or written while TFLM's memory plan keeps it
// alive: m and v2 are written by their own producers, RSQRT runs unchanged,
// and y is computed when the final ADD runs, straight into its output. That
// reads x, m and rs after their last planned use, which is safe because only
// skipped ops lie in between. If the ops are not adjacent or the buffers
// overlap badly, y is computed earlier and staged in a private buffer.
namespace aaml {

// True for the two FFN outputs that feed a matched token-zero-only tail.
bool ClsOnlyFullyConnected(TfLiteContext* context, int output_tensor);
// Both LayerNorm chains must match before attention may omit other tokens.
bool ClsAttentionTailReady(TfLiteContext* context);

TfLiteRegistration WrapLayerNormMean(const TfLiteRegistration& original);
TfLiteRegistration WrapLayerNormSquaredDifference(
    const TfLiteRegistration& original);
TfLiteRegistration WrapLayerNormAdd(const TfLiteRegistration& original);
TfLiteRegistration WrapLayerNormRsqrt(const TfLiteRegistration& original);
TfLiteRegistration WrapLayerNormMul(const TfLiteRegistration& original);
TfLiteRegistration WrapLayerNormSub(const TfLiteRegistration& original);

// Host test hooks. Fusion is on by default. With fusion off, chains are
// still matched and the original ops run; the trace callback then sees each
// chain's output either way, so a test can compare the two paths.
void SetLayerNormFusionEnabled(bool enabled);
// Host check: filled table entries that differ from the direct TFLM formula
// (and, in *entries, how many were compared). MUL rows the CPU filled, which
// use that formula, are not counted.
long LayerNormTableCheck(long* entries);
int LayerNormFusedChainCount();
typedef void (*LayerNormTraceFn)(int chain, const int8_t* y, int size);
void SetLayerNormTrace(LayerNormTraceFn fn);

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_LAYERNORM_FUSION_H_
