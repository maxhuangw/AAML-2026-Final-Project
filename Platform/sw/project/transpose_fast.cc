#include "transpose_fast.h"

#include <cstdint>
#include <cstring>
#ifdef CFU_SOFTWARE_DEFINED
#include <vector>
#endif

#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "transpose_view.h"

namespace aaml {
namespace {

TfLiteRegistration g_original;
bool g_enabled = true;

constexpr int kMaxDims = 6;

// A TRANSPOSE whose output shares the input's buffer (transpose_view.h).
TfLiteStatus InvokeView(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  output->data.data = input->data.data;  // the planner left it null
  if (TransposeViewsEnabled()) return kTfLiteOk;
#ifdef CFU_SOFTWARE_DEFINED
  // Host comparison: the original kernel, through a separate buffer.
  std::vector<int8_t> result(input->dims->data[1] * input->dims->data[2] *
                             input->dims->data[3]);
  int8_t* const shared = output->data.int8;
  output->data.int8 = result.data();
  const TfLiteStatus status = g_original.invoke(context, node);
  output->data.int8 = shared;
  std::memcpy(shared, result.data(), result.size());
  return status;
#else
  return kTfLiteError;
#endif
}

TfLiteStatus Invoke(TfLiteContext* context, TfLiteNode* node) {
  if (IsTransposeView(node->inputs->data[0], node->outputs->data[0])) {
    return InvokeView(context, node);
  }
  if (!g_enabled) return g_original.invoke(context, node);
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor* perm_t = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  const int n = input->dims->size;
  if (input->type != output->type || perm_t->type != kTfLiteInt32 || n < 2 ||
      n > kMaxDims || output->dims->size != n || perm_t->dims->size != 1 ||
      perm_t->dims->data[0] != n) {
    return g_original.invoke(context, node);
  }
  size_t elem;
  switch (input->type) {
    case kTfLiteInt8:
    case kTfLiteUInt8:
      elem = 1;
      break;
    case kTfLiteInt16:
      elem = 2;
      break;
    case kTfLiteInt32:
    case kTfLiteFloat32:
      elem = 4;
      break;
    default:
      return g_original.invoke(context, node);
  }
  const int32_t* perm = perm_t->data.i32;
  if (perm[n - 1] != n - 1) return g_original.invoke(context, node);
  int in_dims[kMaxDims], out_dims[kMaxDims];
  size_t in_stride[kMaxDims];
  bool seen[kMaxDims] = {};
  for (int i = 0; i < n; ++i) {
    if (perm[i] < 0 || perm[i] >= n || seen[perm[i]]) {
      return g_original.invoke(context, node);
    }
    seen[perm[i]] = true;
    in_dims[i] = input->dims->data[i];
    out_dims[i] = output->dims->data[i];
  }
  for (int i = 0; i < n; ++i) {
    if (out_dims[i] != in_dims[perm[i]]) return g_original.invoke(context, node);
  }
  in_stride[n - 1] = 1;
  for (int i = n - 2; i >= 0; --i) in_stride[i] = in_stride[i + 1] * in_dims[i + 1];

  // Walk the output in order, one run of the last dimension at a time.
  const size_t run = static_cast<size_t>(out_dims[n - 1]) * elem;
  size_t runs = 1;
  for (int i = 0; i < n - 1; ++i) runs *= out_dims[i];
  const uint8_t* src = static_cast<const uint8_t*>(input->data.data);
  uint8_t* dst = static_cast<uint8_t*>(output->data.data);
  int idx[kMaxDims] = {};
  size_t offset = 0;  // input element offset of the current run
  for (size_t r = 0; r < runs; ++r) {
    std::memcpy(dst, src + offset * elem, run);
    dst += run;
    // Advance the output index over dims n-2 .. 0, keeping offset in step.
    for (int d = n - 2; d >= 0; --d) {
      const size_t stride = in_stride[perm[d]];
      if (++idx[d] < out_dims[d]) {
        offset += stride;
        break;
      }
      offset -= stride * (out_dims[d] - 1);
      idx[d] = 0;
    }
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration WrapTransposeFast(const TfLiteRegistration& original) {
  g_original = original;
  TfLiteRegistration r = original;
  r.invoke = Invoke;
  return r;
}

void SetTransposeFastEnabled(bool enabled) { g_enabled = enabled; }

}  // namespace aaml
