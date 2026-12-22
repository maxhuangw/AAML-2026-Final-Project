#ifndef PLATFORM_SW_PROJECT_TRANSPOSE_VIEW_H_
#define PLATFORM_SW_PROJECT_TRANSPOSE_VIEW_H_

#include "tensorflow/lite/schema/schema_generated.h"

// Attention head split and merge without moving data.
//
// BERT splits each projection into heads with
//     [1, tokens, heads, depth] --TRANSPOSE(0, 2, 1, 3)--> [1, heads, tokens, depth]
// before a BATCH_MATMUL, and merges the heads with the same TRANSPOSE after
// one. The NPU takes a row stride, so it can read or write head h directly in
// the interleaved layout: rows of `depth` bytes, heads * depth bytes apart.
//
// Such a TRANSPOSE is planned as a view: input and output share one buffer,
// which always holds the interleaved [tokens, heads, depth] layout, TRANSPOSE
// does nothing, and the BATCH_MATMUL kernel uses the stride. The memory
// planner (tflm_patches, micro_allocation_info.cc) decides, using the checks
// here; the kernels ask which tensors are views. One model at a time.
namespace aaml {

// Whether operator op_index of the graph's only subgraph is such a TRANSPOSE:
// every reader of its output is an int8 BATCH_MATMUL the strided path handles,
// or its input comes from one; and nothing else reads the shared buffer.
bool TransposeCanBeView(const tflite::Model* model, int op_index);

// Called by the planner: forget all views, then record each one it plans.
void ClearTransposeViews();
bool HasRoomForTransposeView();
void AddTransposeView(const tflite::Model* model, int op_index);

// Whether this TRANSPOSE (by its tensors) was planned as a view.
bool IsTransposeView(int input_tensor, int output_tensor);

// Whether a BATCH_MATMUL operand / output tensor, by its index, holds the
// interleaved layout. Always false while views are disabled.
bool OperandIsInterleaved(int tensor);
bool OutputIsInterleaved(int tensor);

// Padded rows. The attention scores and their SOFTMAX have rows of `tokens`
// bytes, but the NPU needs row strides that are a multiple of 4. The planner
// gives these tensors room for rows rounded up to PaddedStride, so that the
// NPU can write the scores and read the probabilities in place. Whether a run
// uses that layout is decided by attention_fusion.h; otherwise the rows are
// contiguous as usual.
inline int PaddedStride(int depth) { return (depth + 3) & ~3; }

// The output tensor of operator op_index if it should get padded room (and,
// in *bytes, how much), else -1: BATCH_MATMUL read by one MUL, or SOFTMAX read
// by one BATCH_MATMUL as its first operand.
int PaddableOutput(const tflite::Model* model, int op_index, int* bytes);
// Called by the planner once the tensor has the room. ClearTransposeViews
// forgets these too.
void AddPaddedTensor(int tensor);
bool HasPaddedRoom(int tensor);

// The tensors around one attention SOFTMAX, by index; -1 where the graph does
// not have the expected ops or something else reads a tensor in between.
//     query, key --(split heads)--> scores --MUL, ADD, ADD--> SOFTMAX: probs
//     probs x V: context --(merge heads)--> FULLY_CONNECTED: output
struct AttentionBlock {
  int query, key;       // FULLY_CONNECTED outputs, only used for the scores
  int scores, probs;
  int context, output;  // set together; the head merge is a planned view
};
// Called by the planner once the views are planned. ClearTransposeViews
// forgets these too.
void RecordAttentionBlocks(const tflite::Model* model);
// The block that has `tensor` in one of the roles above, or nullptr.
const AttentionBlock* AttentionBlockOf(int tensor);

// Graph-verified FFN and LayerNorm whose only live token is token zero.
struct ClsTail {
  int expand, project, residual, normalized;
  int attention_output, attention_residual, attention_normalized;
  int attention_query;  // projection with a planned head-split view
};
void RecordClsTail(const tflite::Model* model);
const ClsTail& GetClsTail();

// Host test hook. Disabled: a planned TRANSPOSE permutes its shared buffer
// for real, and BATCH_MATMUL sees ordinary tensors.
void SetTransposeViewsEnabled(bool enabled);
bool TransposeViewsEnabled();
int TransposeViewCount();

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_TRANSPOSE_VIEW_H_
