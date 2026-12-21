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
bool g_enabled = true;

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

}  // namespace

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
