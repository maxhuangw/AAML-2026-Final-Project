#include "transpose_view.h"

#include <cstdint>
#include <cstring>

namespace aaml {
namespace {

constexpr int kMaxViews = 64;
struct View {
  int in, out;
  bool feeds_matmul;  // else its input is a BATCH_MATMUL output
};
View g_views[kMaxViews];
int g_view_count = 0;
constexpr int kMaxPadded = 64;
int g_padded[kMaxPadded];
int g_padded_count = 0;
constexpr int kMaxBlocks = 32;
AttentionBlock g_blocks[kMaxBlocks];
int g_block_count = 0;
bool g_enabled = true;
ClsTail g_cls_tail = {-1, -1, -1, -1, -1, -1, -1, -1};

struct Graph {
  const tflite::Model* model;
  const tflite::SubGraph* sub;

  tflite::BuiltinOperator Code(const tflite::Operator* op) const {
    return model->operator_codes()->Get(op->opcode_index())->builtin_code();
  }
  const tflite::Operator* Op(int i) const { return sub->operators()->Get(i); }
  const tflite::Tensor* T(int i) const { return sub->tensors()->Get(i); }
  int ops() const { return static_cast<int>(sub->operators()->size()); }

  int Readers(int tensor) const {
    int n = 0;
    for (int i = 0; i < ops(); ++i) {
      const auto* in = Op(i)->inputs();
      for (unsigned k = 0; in != nullptr && k < in->size(); ++k) {
        n += in->Get(k) == tensor;
      }
    }
    return n;
  }
  // The one op that reads `tensor`, as its input `input`, if nothing else
  // does; else nullptr.
  const tflite::Operator* OnlyReader(int tensor, unsigned input) const {
    if (Readers(tensor) != 1 || IsGraphInputOrOutput(tensor)) return nullptr;
    for (int i = 0; i < ops(); ++i) {
      const auto* in = Op(i)->inputs();
      if (in != nullptr && in->size() > input &&
          static_cast<int>(in->Get(input)) == tensor) {
        return Op(i);
      }
    }
    return nullptr;
  }
  bool Is(const tflite::Operator* op, tflite::BuiltinOperator code) const {
    return op != nullptr && Code(op) == code;
  }
  const tflite::Operator* Producer(int tensor) const {
    for (int i = 0; i < ops(); ++i) {
      const auto* out = Op(i)->outputs();
      for (unsigned k = 0; out != nullptr && k < out->size(); ++k) {
        if (out->Get(k) == tensor) return Op(i);
      }
    }
    return nullptr;
  }
  bool IsGraphInputOrOutput(int tensor) const {
    for (const auto* list : {sub->inputs(), sub->outputs()}) {
      for (unsigned k = 0; list != nullptr && k < list->size(); ++k) {
        if (list->Get(k) == tensor) return true;
      }
    }
    return false;
  }
  bool IsConst(int tensor) const {
    const auto* b = model->buffers()->Get(T(tensor)->buffer());
    return b->data() != nullptr && b->data()->size() > 0;
  }
  // int8 [1, a, b, c] computed at run time.
  bool IsBatchOfOne(int tensor) const {
    const auto* t = T(tensor);
    return t->type() == tflite::TensorType_INT8 && t->shape() != nullptr &&
           t->shape()->size() == 4 && t->shape()->Get(0) == 1 &&
           !IsConst(tensor);
  }
  bool IsHeadwiseMatMul(const tflite::Operator* op) const {
    if (op == nullptr || Code(op) != tflite::BuiltinOperator_BATCH_MATMUL ||
        op->inputs()->size() != 2 || op->outputs()->size() != 1) {
      return false;
    }
    const auto* options = op->builtin_options_as_BatchMatMulOptions();
    const int a = op->inputs()->Get(0), b = op->inputs()->Get(1);
    const int c = op->outputs()->Get(0);
    return options != nullptr && !options->adj_x() && IsBatchOfOne(a) &&
           IsBatchOfOne(b) && IsBatchOfOne(c) &&
           T(a)->shape()->Get(1) == T(b)->shape()->Get(1);
  }
};

// The FFN preserves the first two dimensions and works independently on
// each token. Match the ordinary builtin int8 FC, including its weights.
bool IsTokenFc(const Graph& g, int op_index, int tokens) {
  const auto* op = g.Op(op_index);
  if (!g.Is(op, tflite::BuiltinOperator_FULLY_CONNECTED) ||
      op->inputs()->size() != 3 || op->outputs()->size() != 1) {
    return false;
  }
  const auto* options = op->builtin_options_as_FullyConnectedOptions();
  if (!options || options->weights_format() !=
                      tflite::FullyConnectedOptionsWeightsFormat_DEFAULT) {
    return false;
  }
  const auto* input = g.T(op->inputs()->Get(0));
  const auto* output = g.T(op->outputs()->Get(0));
  const auto* weight = g.T(op->inputs()->Get(1));
  const auto* x = input->shape();
  const auto* y = output->shape();
  const auto* w = weight->shape();
  const auto has_tokens = [tokens](const flatbuffers::Vector<int32_t>* dims) {
    return dims && ((dims->size() == 2 && dims->Get(0) == tokens) ||
                    (dims->size() == 3 && dims->Get(0) == 1 &&
                     dims->Get(1) == tokens));
  };
  return input->type() == tflite::TensorType_INT8 &&
         output->type() == tflite::TensorType_INT8 &&
         weight->type() == tflite::TensorType_INT8 &&
         has_tokens(x) && has_tokens(y) && w && w->size() == 2 &&
         w->Get(1) == x->Get(x->size() - 1) &&
         w->Get(0) == y->Get(y->size() - 1);
}

bool IsClsSlice(const Graph& g, const tflite::Operator* op) {
  if (!g.Is(op, tflite::BuiltinOperator_STRIDED_SLICE) ||
      op->inputs()->size() != 4 || op->outputs()->size() != 1) {
    return false;
  }
  const auto* options = op->builtin_options_as_StridedSliceOptions();
  if (!options || options->begin_mask() != 5 || options->end_mask() != 5 ||
      options->shrink_axis_mask() != 2 || options->ellipsis_mask() != 0 ||
      options->new_axis_mask() != 0) {
    return false;
  }
  // Masks select the entire batch and channel axes and shrink the token axis.
  // Check the constant begin, end and stride tensors emitted by this model.
  const int32_t expected[3][3] = {{0, 0, 0}, {0, 1, 512}, {1, 1, 1}};
  for (unsigned i = 0; i < 3; ++i) {
    const auto* tensor = g.T(op->inputs()->Get(i + 1));
    const auto* data = g.model->buffers()->Get(tensor->buffer())->data();
    if (tensor->type() != tflite::TensorType_INT32 || tensor->is_variable() ||
        !data || data->size() != sizeof(expected[i])) {
      return false;
    }
    for (unsigned j = 0; j < 3; ++j) {
      if (flatbuffers::ReadScalar<int32_t>(data->Data() + j * sizeof(int32_t)) !=
          expected[i][j]) {
        return false;
      }
    }
  }
  return true;
}

bool Feeds(const Graph& g, int tensor) {
  int n = 0;
  for (int i = 0; i < g.ops(); ++i) {
    const auto* in = g.Op(i)->inputs();
    for (unsigned k = 0; in != nullptr && k < in->size(); ++k) {
      if (in->Get(k) != tensor) continue;
      if (!g.IsHeadwiseMatMul(g.Op(i))) return false;
      ++n;
    }
  }
  return n > 0;
}

// The FULLY_CONNECTED output that reaches `tensor` through RESHAPE and
// TRANSPOSE only, when nothing else reads it or the tensors in between.
int ProjectionBehind(const Graph& g, int tensor) {
  for (;;) {
    if (g.Readers(tensor) != 1 || g.IsGraphInputOrOutput(tensor)) return -1;
    const tflite::Operator* op = g.Producer(tensor);
    if (op == nullptr || op->outputs()->size() != 1) return -1;
    if (g.Code(op) == tflite::BuiltinOperator_FULLY_CONNECTED) return tensor;
    if (g.Code(op) != tflite::BuiltinOperator_RESHAPE &&
        g.Code(op) != tflite::BuiltinOperator_TRANSPOSE) {
      return -1;
    }
    tensor = op->inputs()->Get(0);
  }
}

// Follows the probabilities through P x V, the head merge and the output
// projection, filling b->context and b->output.
void FindOutputSide(const Graph& g, AttentionBlock* b) {
  const auto* matmul = g.OnlyReader(b->probs, 0);
  if (!g.IsHeadwiseMatMul(matmul) ||
      matmul->builtin_options_as_BatchMatMulOptions()->adj_y()) {
    return;
  }
  const int context = matmul->outputs()->Get(0);
  const auto* merge = g.OnlyReader(context, 0);
  if (!g.Is(merge, tflite::BuiltinOperator_TRANSPOSE)) return;
  const int merged = merge->outputs()->Get(0);
  if (!IsTransposeView(context, merged)) return;
  int flat = merged;
  const auto* reader = g.OnlyReader(flat, 0);
  if (g.Is(reader, tflite::BuiltinOperator_RESHAPE)) {
    flat = reader->outputs()->Get(0);
    reader = g.OnlyReader(flat, 0);
  }
  if (!g.Is(reader, tflite::BuiltinOperator_FULLY_CONNECTED)) return;
  // One input row of the projection must be one token: heads * depth bytes.
  const auto* shape = g.T(merged)->shape();  // [1, tokens, heads, depth]
  const auto* in = g.T(flat)->shape();
  const int output = reader->outputs()->Get(0);
  if (in == nullptr || in->size() < 1 || g.IsGraphInputOrOutput(output) ||
      g.T(output)->type() != tflite::TensorType_INT8 ||
      static_cast<int>(in->Get(in->size() - 1)) !=
          shape->Get(2) * shape->Get(3)) {
    return;
  }
  b->context = context;
  b->output = output;
}

}  // namespace

void RecordClsTail(const tflite::Model* model) {
  g_cls_tail = {-1, -1, -1, -1, -1, -1, -1, -1};
  if (model->subgraphs()->size() != 1) return;
  const Graph g = {model, model->subgraphs()->Get(0)};
  using namespace tflite;
  const BuiltinOperator chain[] = {
      BuiltinOperator_ADD, BuiltinOperator_MEAN,
      BuiltinOperator_SQUARED_DIFFERENCE, BuiltinOperator_MEAN,
      BuiltinOperator_ADD, BuiltinOperator_RSQRT, BuiltinOperator_MUL,
      BuiltinOperator_MUL, BuiltinOperator_MUL, BuiltinOperator_SUB,
      BuiltinOperator_ADD};
  constexpr int kChainSize = sizeof(chain) / sizeof(chain[0]);
  const auto private_chain = [&](int first, int end, int last_reader) {
    for (int i = first; i < end; ++i) {
      const auto* op = g.Op(i);
      if (op->outputs()->size() != 1) return false;
      const int out = op->outputs()->Get(0);
      if (g.IsGraphInputOrOutput(out) || g.T(out)->is_variable()) return false;
      for (int reader = 0; reader < g.ops(); ++reader) {
        if (reader > i && reader < end) continue;
        if (i == end - 1 && (reader == end || reader == last_reader)) continue;
        const auto* inputs = g.Op(reader)->inputs();
        if (!inputs) continue;
        for (int input : *inputs) {
          if (input == out) return false;
        }
      }
    }
    return true;
  };
  const auto norm_tail = [&](int first) {
    for (int j = 0; j < kChainSize; ++j) {
      if (!g.Is(g.Op(first + j), chain[j])) return false;
    }
    return true;
  };
  for (int slice = kChainSize + 2; slice < g.ops(); ++slice) {
    if (!IsClsSlice(g, g.Op(slice))) continue;
    const int first = slice - kChainSize - 2;
    if (!IsTokenFc(g, first, 125) || !IsTokenFc(g, first + 1, 125) ||
        !norm_tail(first + 2) || !private_chain(first, slice, slice)) {
      continue;
    }
    const auto* expand = g.Op(first);
    const auto* project = g.Op(first + 1);
    const auto* residual = g.Op(first + 2);
    const int x = expand->inputs()->Get(0);
    const int hidden = expand->outputs()->Get(0);
    const int projected = project->outputs()->Get(0);
    const int normalized = g.Op(slice - 1)->outputs()->Get(0);
    const auto* shape = g.T(normalized)->shape();
    if (g.OnlyReader(hidden, 0) != project ||
        g.Op(slice)->inputs()->Get(0) != normalized ||
        g.OnlyReader(normalized, 0) != g.Op(slice) ||
        residual->inputs()->size() != 2 || !shape || shape->size() != 3 ||
        shape->Get(0) != 1 || shape->Get(1) != 125 || shape->Get(2) != 512 ||
        g.T(x)->shape()->size() != 3 || g.T(x)->shape()->Get(2) != 512 ||
        g.T(projected)->shape()->size() != 3 ||
        g.T(projected)->shape()->Get(2) != 512) {
      continue;
    }
    const int left = residual->inputs()->Get(0);
    const int right = residual->inputs()->Get(1);
    if (!((left == x && right == projected) ||
          (left == projected && right == x)) ||
        g.Readers(projected) != 1) {
      continue;
    }
    g_cls_tail = {hidden, projected, residual->outputs()->Get(0), normalized,
                  -1, -1, -1, -1};
    // The FFN input also feeds its residual ADD. Those are the only two
    // consumers of the preceding attention LayerNorm output.
    if (first < kChainSize + 1 || g.Readers(x) != 2 ||
        g.Op(first - 1)->outputs()->size() != 1 ||
        g.Op(first - 1)->outputs()->Get(0) != x) {
      return;
    }
    const int add = first - kChainSize;
    if (!norm_tail(add) || !private_chain(add, first, first + 2)) return;
    const auto* projection = g.Op(add - 1);
    if (!IsTokenFc(g, add - 1, 125)) {
      return;
    }
    const int output = projection->outputs()->Get(0);
    const AttentionBlock* block = AttentionBlockOf(output);
    const auto* add_op = g.Op(add);
    if (!block || block->output != output || add_op->inputs()->size() != 2 ||
        (g.OnlyReader(output, 0) != add_op &&
         g.OnlyReader(output, 1) != add_op)) {
      return;
    }
    const int skip = add_op->inputs()->Get(add_op->inputs()->Get(0) == output ? 1 : 0);
    const auto token_matrix = [&](int tensor) {
      const auto* t = g.T(tensor);
      const auto* dims = t->shape();
      if (!dims || t->type() != TensorType_INT8) return false;
      const unsigned rank = dims->size();
      return (rank == 2 || (rank == 3 && dims->Get(0) == 1)) &&
             dims->Get(rank - 2) == 125 && dims->Get(rank - 1) == 512;
    };
    const int attention_residual = add_op->outputs()->Get(0);
    if (!token_matrix(output) || !token_matrix(skip) ||
        !token_matrix(attention_residual)) {
      return;
    }
    g_cls_tail.attention_output = output;
    g_cls_tail.attention_residual = attention_residual;
    g_cls_tail.attention_normalized = x;
    const int query = g.Producer(block->scores)->inputs()->Get(0);
    if (OperandIsInterleaved(query)) g_cls_tail.attention_query = block->query;
    return;
  }
}

const ClsTail& GetClsTail() { return g_cls_tail; }

void RecordAttentionBlocks(const tflite::Model* model) {
  if (model->subgraphs()->size() != 1) return;
  const Graph g = {model, model->subgraphs()->Get(0)};
  for (int i = 0; i < g.ops() && g_block_count < kMaxBlocks; ++i) {
    const tflite::Operator* softmax = g.Op(i);
    if (g.Code(softmax) != tflite::BuiltinOperator_SOFTMAX) continue;
    AttentionBlock b = {-1, -1, -1, softmax->outputs()->Get(0), -1, -1};
    // Back through ADD, ADD, MUL to the matmul that makes the scores.
    int t = softmax->inputs()->Get(0);
    bool ok = true;
    for (tflite::BuiltinOperator code :
         {tflite::BuiltinOperator_ADD, tflite::BuiltinOperator_ADD,
          tflite::BuiltinOperator_MUL}) {
      const tflite::Operator* op = ok ? g.Producer(t) : nullptr;
      ok = g.Is(op, code) && g.Readers(t) == 1 && !g.IsGraphInputOrOutput(t);
      if (ok) t = op->inputs()->Get(0);
    }
    const tflite::Operator* matmul = ok ? g.Producer(t) : nullptr;
    if (!g.IsHeadwiseMatMul(matmul) || g.Readers(t) != 1 ||
        g.IsGraphInputOrOutput(t)) {
      continue;
    }
    b.scores = t;
    b.query = ProjectionBehind(g, matmul->inputs()->Get(0));
    b.key = ProjectionBehind(g, matmul->inputs()->Get(1));
    FindOutputSide(g, &b);
    g_blocks[g_block_count++] = b;
  }
}

const AttentionBlock* AttentionBlockOf(int tensor) {
  for (int i = 0; i < g_block_count; ++i) {
    const AttentionBlock& b = g_blocks[i];
    for (int t : {b.query, b.key, b.scores, b.probs, b.context, b.output}) {
      if (t >= 0 && t == tensor) return &b;
    }
  }
  return nullptr;
}

bool TransposeCanBeView(const tflite::Model* model, int op_index) {
  if (model->subgraphs()->size() != 1) return false;
  const Graph g = {model, model->subgraphs()->Get(0)};
  const tflite::Operator* op = g.Op(op_index);
  if (g.Code(op) != tflite::BuiltinOperator_TRANSPOSE ||
      op->inputs()->size() != 2 || op->outputs()->size() != 1) {
    return false;
  }
  const int in = op->inputs()->Get(0), perm = op->inputs()->Get(1);
  const int out = op->outputs()->Get(0);
  if (!g.IsBatchOfOne(in) || !g.IsBatchOfOne(out) || !g.IsConst(perm) ||
      g.T(perm)->type() != tflite::TensorType_INT32) {
    return false;
  }
  const int32_t want[4] = {0, 2, 1, 3};
  const auto* data = model->buffers()->Get(g.T(perm)->buffer())->data();
  if (data->size() != sizeof(want) ||
      std::memcmp(data->data(), want, sizeof(want)) != 0) {
    return false;
  }
  if (g.IsGraphInputOrOutput(in) || g.IsGraphInputOrOutput(out) ||
      Feeds(g, out) == g.IsHeadwiseMatMul(g.Producer(in))) {
    return false;
  }
  // The buffer may be shared further up through RESHAPEs planned in place.
  int t = in;
  for (;;) {
    if (g.Readers(t) != 1 || g.IsGraphInputOrOutput(t)) return false;
    const tflite::Operator* producer = g.Producer(t);
    if (producer == nullptr) return false;
    if (g.Code(producer) != tflite::BuiltinOperator_RESHAPE) return true;
    t = producer->inputs()->Get(0);
  }
}

void ClearTransposeViews() {
  g_view_count = 0;
  g_padded_count = 0;
  g_block_count = 0;
}
bool HasRoomForTransposeView() { return g_view_count < kMaxViews; }

void AddTransposeView(const tflite::Model* model, int op_index) {
  const Graph g = {model, model->subgraphs()->Get(0)};
  const tflite::Operator* op = g.Op(op_index);
  View& v = g_views[g_view_count++];
  v.in = op->inputs()->Get(0);
  v.out = op->outputs()->Get(0);
  v.feeds_matmul = Feeds(g, v.out);
}

bool IsTransposeView(int input_tensor, int output_tensor) {
  for (int i = 0; i < g_view_count; ++i) {
    if (g_views[i].in == input_tensor && g_views[i].out == output_tensor) {
      return true;
    }
  }
  return false;
}

bool OperandIsInterleaved(int tensor) {
  for (int i = 0; g_enabled && i < g_view_count; ++i) {
    if (g_views[i].feeds_matmul && g_views[i].out == tensor) return true;
  }
  return false;
}

bool OutputIsInterleaved(int tensor) {
  for (int i = 0; g_enabled && i < g_view_count; ++i) {
    if (!g_views[i].feeds_matmul && g_views[i].in == tensor) return true;
  }
  return false;
}

int PaddableOutput(const tflite::Model* model, int op_index, int* bytes) {
  if (model->subgraphs()->size() != 1) return -1;
  const Graph g = {model, model->subgraphs()->Get(0)};
  const tflite::Operator* op = g.Op(op_index);
  const bool scores = g.IsHeadwiseMatMul(op);
  if (!scores && g.Code(op) != tflite::BuiltinOperator_SOFTMAX) return -1;
  const int out = op->outputs()->Get(0);
  if (!g.IsBatchOfOne(out) || g.IsGraphInputOrOutput(out) ||
      g.Readers(out) != 1) {
    return -1;
  }
  const auto* shape = g.T(out)->shape();
  const int depth = shape->Get(3);
  if (depth % 4 == 0) return -1;
  const tflite::Operator* reader = nullptr;
  for (int i = 0; i < g.ops() && reader == nullptr; ++i) {
    const auto* in = g.Op(i)->inputs();
    if (in != nullptr && in->size() > 0 && in->Get(0) == out) reader = g.Op(i);
  }
  if (reader == nullptr) return -1;
  if (scores ? g.Code(reader) != tflite::BuiltinOperator_MUL
             : !g.IsHeadwiseMatMul(reader)) {
    return -1;
  }
  *bytes = shape->Get(1) * shape->Get(2) * PaddedStride(depth);
  return out;
}

void AddPaddedTensor(int tensor) {
  if (g_padded_count < kMaxPadded) g_padded[g_padded_count++] = tensor;
}

bool HasPaddedRoom(int tensor) {
  for (int i = 0; i < g_padded_count; ++i) {
    if (g_padded[i] == tensor) return true;
  }
  return false;
}

void SetTransposeViewsEnabled(bool enabled) { g_enabled = enabled; }
bool TransposeViewsEnabled() { return g_enabled; }
int TransposeViewCount() { return g_view_count; }

}  // namespace aaml
