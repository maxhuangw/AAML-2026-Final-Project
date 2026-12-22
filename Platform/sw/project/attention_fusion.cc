#include "attention_fusion.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "transpose_view.h"
#include "layernorm_fusion.h"

namespace aaml {
namespace {

using tflite::ArithmeticParams;

enum Kind { kMul, kAdd, kSoftmax, kKinds };
enum Role { kNone = -1, kScale = 0, kMask, kBias, kProb };

constexpr int kMaxEntries = 256;
constexpr int kMaxChains = 32;
constexpr int kMaxElements = 8 * 128 * 128;

struct Entry {
  TfLiteNode* node;
  Kind kind;
  int in0, in1, out;
  bool in0_const, in1_const;
  int chain;
  Role role;
};

struct Chain {
  int entry[4];  // indexed by Role
  bool constant;  // t3 does not depend on the scores
};

TfLiteRegistration g_original[kKinds];
Entry g_entries[kMaxEntries];
int g_entry_count = 0;
bool g_resolved = false;
bool g_enabled = true;
SoftmaxTraceFn g_trace = nullptr;
Chain g_chains[kMaxChains];
int g_chain_count = 0;
// SOFTMAX nodes whose chain ScoresNeverMatter, found at Prepare.
const TfLiteNode* g_constant_nodes[kMaxChains];
int g_constant_node_count = 0;
int g_softmax_seen = 0;  // trace index within one Invoke

int g_active_chain = -1;
int g_stage = -1;
int8_t g_t3[kMaxElements];

const TfLiteEvalTensor* Eval(TfLiteContext* context, int index) {
  return context->GetEvalTensor(context, index);
}

int FlatSize(const TfLiteEvalTensor* t) {
  int n = 1;
  for (int i = 0; i < t->dims->size; ++i) n *= t->dims->data[i];
  return n;
}

bool SameShape(const TfLiteEvalTensor* a, const TfLiteEvalTensor* b) {
  if (a->dims->size != b->dims->size) return false;
  for (int i = 0; i < a->dims->size; ++i) {
    if (a->dims->data[i] != b->dims->data[i]) return false;
  }
  return true;
}

bool IsInt8(const TfLiteEvalTensor* t) {
  return t != nullptr && t->type == kTfLiteInt8;
}

bool InputIsConst(TfLiteContext* context, TfLiteNode* node, int i) {
  tflite::MicroContext* micro_context = tflite::GetMicroContext(context);
  TfLiteTensor* t = micro_context->AllocateTempInputTensor(node, i);
  if (t == nullptr) return false;
  const bool result = t->allocation_type == kTfLiteMmapRo;
  micro_context->DeallocateTempTfLiteTensor(t);
  return result;
}

// ---- Per-element arithmetic, as in add.cc / mul_common.cc. ----

ArithmeticParams AddParams(const tflite::OpDataAdd* d) {
  ArithmeticParams p = {};
  p.left_shift = d->left_shift;
  p.input1_offset = d->input1_offset;
  p.input1_multiplier = d->input1_multiplier;
  p.input1_shift = d->input1_shift;
  p.input2_offset = d->input2_offset;
  p.input2_multiplier = d->input2_multiplier;
  p.input2_shift = d->input2_shift;
  p.output_offset = d->output_offset;
  p.output_multiplier = d->output_multiplier;
  p.output_shift = d->output_shift;
  tflite::SetActivationParams(d->output_activation_min,
                              d->output_activation_max, &p);
  return p;
}

ArithmeticParams MulParams(const tflite::OpDataMul* d) {
  ArithmeticParams p = {};
  p.quantized_activation_min = d->output_activation_min;
  p.quantized_activation_max = d->output_activation_max;
  p.input1_offset = -d->input1_zero_point;
  p.input2_offset = -d->input2_zero_point;
  p.output_offset = d->output_zero_point;
  p.output_multiplier = d->output_multiplier;
  p.output_shift = d->output_shift;
  return p;
}

int8_t Add(int8_t x, int8_t y, const ArithmeticParams& p) {
  return tflite::reference_integer_ops::AddFunc(x, y, p);
}

int8_t Mul(int8_t x, int8_t y, const ArithmeticParams& p) {
  int8_t out;
  tflite::reference_integer_ops::MulElementwise(1, p, &x, &y, &out);
  return out;
}

// ---- Softmax, reference_ops::Softmax<int8_t, int8_t> with exp() tabulated.

constexpr int kScaledDiffIntegerBits = 5;
constexpr int kAccumulationIntegerBits = 12;
using FixedPointScaledDiff =
    gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
using FixedPointAccum = gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits>;
using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

// Index d + 255 for d = input - row_max in [-255, 0].
struct ExpTable {
  int32_t multiplier, left_shift, diff_min;
  bool used[256];      // d >= diff_min
  int32_t accum[256];  // Rescale<12>(exp(d)).raw(), 0 when !used
  int32_t exp0[256];   // exp(d).raw()
};

constexpr int kMaxTables = 16;
ExpTable g_tables[kMaxTables];
int g_table_count = 0;

const ExpTable* TableFor(const tflite::SoftmaxParams& p) {
  for (int i = 0; i < g_table_count; ++i) {
    const ExpTable& t = g_tables[i];
    if (t.multiplier == p.input_multiplier &&
        t.left_shift == p.input_left_shift && t.diff_min == p.diff_min) {
      return &t;
    }
  }
  if (g_table_count == kMaxTables) return nullptr;
  ExpTable& t = g_tables[g_table_count++];
  t.multiplier = p.input_multiplier;
  t.left_shift = p.input_left_shift;
  t.diff_min = p.diff_min;
  for (int d = -255; d <= 0; ++d) {
    const int k = d + 255;
    t.used[k] = d >= p.diff_min;
    t.accum[k] = 0;
    t.exp0[k] = 0;
    if (!t.used[k]) continue;
    const int32_t rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
        d, p.input_multiplier, p.input_left_shift);
    const FixedPoint0 e =
        exp_on_negative_values(FixedPointScaledDiff::FromRaw(rescaled));
    t.exp0[k] = e.raw();
    t.accum[k] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
  }
  return &t;
}

// Output byte per table index for the current row, filled on first use in
// that row: (row tag << 8) | byte. One load checks the tag and holds the
// byte; tags start at 1, so the zeroed array starts empty.
int32_t g_row_ent[256];
int32_t g_row_tag = 0;

__attribute__((noinline)) int32_t RowEntry(const ExpTable& t, int k,
                                           int32_t shifted_scale_raw,
                                           int out_shift, int32_t tag) {
  int8_t v = -128;
  if (t.used[k]) {
    const int32_t unsat = gemmlowp::RoundingDivideByPOT(
        (FixedPoint0::FromRaw(shifted_scale_raw) *
         FixedPoint0::FromRaw(t.exp0[k]))
            .raw(),
        out_shift);
    v = static_cast<int8_t>(
        std::max<int32_t>(std::min<int32_t>(unsat - 128, 127), -128));
  }
  const int32_t e = (tag << 8) | static_cast<uint8_t>(v);
  g_row_ent[k] = e;
  return e;
}

// Softmax of one row x of `depth` bytes whose largest value is max_in_row,
// into y; bytes from depth to out_stride are set to 0.
void SoftmaxRow(const ExpTable& t, const int8_t* x, int max_in_row, int8_t* y,
                int depth, int out_stride) {
  const int depth4 = depth & ~3;
  int c = 0;
  const int base = 255 - max_in_row;  // table index = x + base

  // FixedPointAccum raw; the reference adds without saturation (the
  // int32 adds wrap the same way in any order).
  const int32_t* acc = t.accum + base;
  int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
  for (c = 0; c < depth4; c += 4) {
    s0 += acc[x[c]];
    s1 += acc[x[c + 1]];
    s2 += acc[x[c + 2]];
    s3 += acc[x[c + 3]];
  }
  for (; c < depth; ++c) s0 += acc[x[c]];
  const int32_t sum = static_cast<int32_t>(
      static_cast<uint32_t>(s0) + static_cast<uint32_t>(s1) +
      static_cast<uint32_t>(s2) + static_cast<uint32_t>(s3));

  int num_bits_over_unit;
  const int32_t shifted_scale = tflite::GetReciprocal(
      sum, kAccumulationIntegerBits, &num_bits_over_unit);
  const int out_shift = num_bits_over_unit + 31 - 8;

  if (++g_row_tag >= (1 << 23)) {
    std::memset(g_row_ent, 0, sizeof(g_row_ent));
    g_row_tag = 1;
  }
  const int32_t tag = g_row_tag;
  const int32_t* ent = g_row_ent + base;
  auto one = [&](int k) __attribute__((always_inline)) {
    int32_t e = ent[x[k]];
    if (__builtin_expect((e >> 8) != tag, 0)) {
      e = RowEntry(t, x[k] + base, shifted_scale, out_shift, tag);
    }
    y[k] = static_cast<int8_t>(e);
  };
  for (c = 0; c < depth4; c += 4) {
    one(c);
    one(c + 1);
    one(c + 2);
    one(c + 3);
  }
  for (; c < depth; ++c) one(c);
  for (; c < out_stride; ++c) y[c] = 0;
}

void SoftmaxRows(const ExpTable& t, const int8_t* in, int8_t* out, int rows,
                 int depth) {
  for (int r = 0; r < rows; ++r) {
    const int8_t* x = in + r * depth;
    int m = -128;
    for (int c = 0; c < depth; ++c) m = std::max<int>(m, x[c]);
    SoftmaxRow(t, x, m, out + r * depth, depth, depth);
  }
}

// The exp table, rows and depth for a softmax node this file handles, or
// nullptr (the caller falls back).
const ExpTable* SoftmaxSetup(TfLiteContext* context, TfLiteNode* node,
                             int* rows, int* depth) {
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  if (!IsInt8(input) || !IsInt8(output) || node->user_data == nullptr ||
      input->dims->size < 1 || !SameShape(input, output)) {
    return nullptr;
  }
  const tflite::SoftmaxParams& p =
      *static_cast<const tflite::SoftmaxParams*>(node->user_data);
  const ExpTable* t = TableFor(p);
  *depth = input->dims->data[input->dims->size - 1];
  // 255 * 2^19 per element must not overflow the int32 sum.
  if (t == nullptr || *depth <= 0 || *depth > 4096) return nullptr;
  *rows = FlatSize(input) / *depth;
  return t;
}

// Runs the table softmax from `in` into the node's output. Returns false
// when this node is not a case it handles (the caller falls back).
bool FastSoftmax(TfLiteContext* context, TfLiteNode* node, const int8_t* in) {
  int rows, depth;
  const ExpTable* t = SoftmaxSetup(context, node, &rows, &depth);
  if (t == nullptr) return false;
  const TfLiteEvalTensor* input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor* output = tflite::micro::GetEvalOutput(context, node, 0);
  SoftmaxRows(*t, in != nullptr ? in : input->data.int8, output->data.int8,
              rows, depth);
  return true;
}

// ---- Chain detection. ----

int ProducerOf(int tensor) {
  for (int i = 0; i < g_entry_count; ++i) {
    if (g_entries[i].out == tensor) return i;
  }
  return -1;
}

// Readers among the recorded MUL/ADD/SOFTMAX ops. Other op kinds are not
// recorded; for this model the tensors checked here have one reader each
// (verified from the flatbuffer).
int ReaderCount(int tensor) {
  int n = 0;
  for (int i = 0; i < g_entry_count; ++i) {
    n += (g_entries[i].in0 == tensor) + (g_entries[i].in1 == tensor);
  }
  return n;
}

bool IsScalarConst(TfLiteContext* context, int tensor) {
  const TfLiteEvalTensor* t = Eval(context, tensor);
  return IsInt8(t) && FlatSize(t) == 1;
}

bool MatchChain(TfLiteContext* context, int softmax, Chain* c) {
  const Entry& es = g_entries[softmax];
  const int bias = ProducerOf(es.in0);
  if (bias < 0) return false;
  const Entry& eb = g_entries[bias];
  if (eb.kind != kAdd || !eb.in1_const || eb.in0_const ||
      ReaderCount(eb.out) != 1 || !IsScalarConst(context, eb.in1)) {
    return false;
  }
  const int mask = ProducerOf(eb.in0);
  if (mask < 0) return false;
  const Entry& em = g_entries[mask];
  if (em.kind != kAdd || em.in0_const || ReaderCount(em.out) != 1) return false;
  const int scale = ProducerOf(em.in0);
  if (scale < 0) return false;
  const Entry& ec = g_entries[scale];
  if (ec.kind != kMul || ec.in0_const || !ec.in1_const ||
      ReaderCount(ec.out) != 1 || !IsScalarConst(context, ec.in1)) {
    return false;
  }
  // Execution order: scale, mask, bias, softmax.
  if (!(ec.node < em.node && em.node < eb.node && eb.node < es.node)) {
    return false;
  }
  const TfLiteEvalTensor* scores = Eval(context, ec.in0);
  const TfLiteEvalTensor* t1 = Eval(context, ec.out);
  const TfLiteEvalTensor* m = Eval(context, em.in1);
  const TfLiteEvalTensor* t2 = Eval(context, em.out);
  const TfLiteEvalTensor* t3 = Eval(context, eb.out);
  if (!IsInt8(scores) || !IsInt8(t1) || !IsInt8(m) || !IsInt8(t2) ||
      !IsInt8(t3) || !SameShape(scores, t1) || !SameShape(t1, t2) ||
      !SameShape(t2, t3) || t1->dims->size < 1) {
    return false;
  }
  const int n = FlatSize(t1);
  const int depth = t1->dims->data[t1->dims->size - 1];
  // Mask: same shape as t1, or one value per column ([1, ..., 1, depth]).
  const bool full = SameShape(m, t1);
  const bool per_column = FlatSize(m) == depth &&
                          m->dims->size >= 1 &&
                          m->dims->data[m->dims->size - 1] == depth;
  if (n > kMaxElements || !(full || per_column)) return false;
  c->entry[kScale] = scale;
  c->entry[kMask] = mask;
  c->entry[kBias] = bias;
  c->entry[kProb] = softmax;
  return true;
}

// t3 for a score whose t1 is known.
struct ChainParams {
  int8_t c0, c2;
  ArithmeticParams p1, p2, p3;

  ChainParams(TfLiteContext* context, const Chain& c) {
    const Entry& ec = g_entries[c.entry[kScale]];
    const Entry& em = g_entries[c.entry[kMask]];
    const Entry& eb = g_entries[c.entry[kBias]];
    c0 = Eval(context, ec.in1)->data.int8[0];
    c2 = Eval(context, eb.in1)->data.int8[0];
    p1 = MulParams(static_cast<const tflite::OpDataMul*>(ec.node->user_data));
    p2 = AddParams(static_cast<const tflite::OpDataAdd*>(em.node->user_data));
    p3 = AddParams(static_cast<const tflite::OpDataAdd*>(eb.node->user_data));
  }
  int8_t T1(int score) const { return Mul(static_cast<int8_t>(score), c0, p1); }
  int8_t T3(int8_t t1, int8_t mask) const { return Add(Add(t1, mask, p2), c2, p3); }
};

// Whether t3 is the same for all 256 scores, for each of the 256 mask values.
bool ScoresNeverMatter(TfLiteContext* context, const Chain& c) {
  const ChainParams p(context, c);
  int8_t lo = 127, hi = -128;
  for (int x = -128; x < 128; ++x) {
    const int8_t t1 = p.T1(x);
    lo = std::min(lo, t1);
    hi = std::max(hi, t1);
  }
  // Requantization with positive multipliers never decreases when its input
  // grows, so t3 at the ends bounds t3 in between.
  if (p.p2.input1_multiplier < 0 || p.p2.output_multiplier < 0 ||
      p.p3.input1_multiplier < 0 || p.p3.output_multiplier < 0) {
    return false;
  }
  for (int m = -128; m < 128; ++m) {
    if (p.T3(lo, static_cast<int8_t>(m)) != p.T3(hi, static_cast<int8_t>(m))) {
      return false;
    }
  }
  return true;
}

void Resolve(TfLiteContext* context) {
  g_chain_count = 0;
  for (int i = 0; i < g_entry_count; ++i) {
    g_entries[i].chain = -1;
    g_entries[i].role = kNone;
  }
  for (int i = 0; i < g_entry_count && g_chain_count < kMaxChains; ++i) {
    if (g_entries[i].kind != kSoftmax) continue;
    Chain c;
    if (!MatchChain(context, i, &c)) continue;
    bool taken = false;
    for (int r = 0; r < 4; ++r) taken |= g_entries[c.entry[r]].chain >= 0;
    if (taken) continue;
    for (int r = 0; r < 4; ++r) {
      g_entries[c.entry[r]].chain = g_chain_count;
      g_entries[c.entry[r]].role = static_cast<Role>(r);
    }
    c.constant = false;
    for (int k = 0; k < g_constant_node_count; ++k) {
      c.constant |= g_constant_nodes[k] == g_entries[i].node;
    }
    g_chains[g_chain_count++] = c;
  }
  g_resolved = true;
}

Entry* Find(TfLiteNode* node) {
  for (int i = 0; i < g_entry_count; ++i) {
    if (g_entries[i].node == node) return &g_entries[i];
  }
  return nullptr;
}

// t3 for every element: one 256-entry table per mask byte in use.
int8_t g_lut[256][256];
bool g_lut_ready[256];
constexpr int kMaxDepth = 4096;
const int8_t* g_col_lut[kMaxDepth];  // RunScores: table of each mask column
// Per-column case: the scores RunScores left for RunProb to look up.
const int8_t* g_scores = nullptr;
int g_scores_n = 0, g_scores_depth = 0, g_scores_stride = 0;
bool g_scores_pending = false;
int8_t g_score_row[kMaxDepth];
// The one table every mask column uses, or nullptr if they differ.
const int8_t* g_one_lut = nullptr;
// Every column's table gives the same output for all scores, so no score can
// change the softmax.
bool g_scores_unused = false;

// Row r of t3: the scores row through each column's table. Also returns the
// row's largest value, which the softmax needs first.
inline const int8_t* ScoreRow(int r, int* max) {
  const int depth = g_scores_depth;
  const int8_t* in = g_scores + r * g_scores_stride;
  const int8_t* const* lut = g_col_lut;
  int8_t* t3 = g_score_row;
  int8_t* const end = g_score_row + depth;
  int m = -128;
  for (; t3 + 4 <= end; t3 += 4, in += 4, lut += 4) {
    const int v0 = lut[0][in[0]], v1 = lut[1][in[1]];
    const int v2 = lut[2][in[2]], v3 = lut[3][in[3]];
    t3[0] = static_cast<int8_t>(v0);
    t3[1] = static_cast<int8_t>(v1);
    t3[2] = static_cast<int8_t>(v2);
    t3[3] = static_cast<int8_t>(v3);
    if (__builtin_expect(v0 > m, 0)) m = v0;
    if (__builtin_expect(v1 > m, 0)) m = v1;
    if (__builtin_expect(v2 > m, 0)) m = v2;
    if (__builtin_expect(v3 > m, 0)) m = v3;
  }
  for (; t3 != end; ++t3) {
    const int v = (*lut++)[*in++];
    *t3 = static_cast<int8_t>(v);
    m = std::max(m, v);
  }
  *max = m;
  return g_score_row;
}

typedef uint32_t __attribute__((__may_alias__)) Word;

// Whether lo <= x[c] <= hi for every c in [0, n); x is 4-byte aligned.
//
// Four elements per step. Flipping each byte's top bit adds 128, giving
// unsigned v; in a 16-bit lane, bit 8 of v + (256 - lo) is set when v >= lo,
// and bit 8 of (256 + hi) - v when v <= hi.
bool AllInRange(const int8_t* x, int n, int lo, int hi) {
  constexpr uint32_t kEven = 0x00ff00ffu, kFlip = 0x80808080u;
  constexpr uint32_t kBit8 = 0x01000100u, kLanes = 0x00010001u;
  const uint32_t add_lo = static_cast<uint32_t>(256 - (lo + 128)) * kLanes;
  const uint32_t from_hi = static_cast<uint32_t>(256 + (hi + 128)) * kLanes;
  const Word* w = reinterpret_cast<const Word*>(x);
  const Word* const end = w + n / 4;
  while (w != end) {
    const uint32_t v = *w++ ^ kFlip;
    const uint32_t even = v & kEven, odd = (v >> 8) & kEven;
    const uint32_t ok = (even + add_lo) & (from_hi - even) & (odd + add_lo) &
                        (from_hi - odd);
    if ((ok & kBit8) != kBit8) return false;
  }
  for (int c = n & ~3; c < n; ++c) {
    if (x[c] < lo || x[c] > hi) return false;
  }
  return true;
}

// The softmax of the pending scores, row by row. A row whose t3 values are all
// equal has an output that depends on that one value only, so it is computed
// once and copied. In this model the mask ADD has such a coarse output scale
// that this is nearly every row.
class PendingSoftmax {
 public:
  // row_step > 1: only every row_step-th row of the output is needed.
  PendingSoftmax(const ExpTable& t, int8_t* out, int row_step = 1)
      : t_(t), out_(out), row_step_(row_step) {}

  void Run() {
    const int depth = g_scores_depth, stride = g_scores_stride;
    const int rows = g_scores_n / depth;
    if (g_scores_unused) {
      // The first row's t3 is every row's t3, whatever the scores are.
      int max;
      const int8_t* t3 = ScoreRow(0, &max);
      SoftmaxRow(t_, t3, max, g_flat_row, depth, stride);
      for (int r = 0; r < rows; r += row_step_) CopyFlatRow(r);
      return;
    }
    const bool flat_check =
        g_one_lut != nullptr &&
        ((reinterpret_cast<uintptr_t>(g_scores) | stride) & 3u) == 0;
    for (int r = 0; r < rows; r += row_step_) {
      // Row r of the scores is read before row r of the output is written.
      if (flat_check && FlatRow(g_scores + r * stride, depth, stride)) {
        CopyFlatRow(r);
        continue;
      }
      int max;
      const int8_t* t3 = ScoreRow(r, &max);
      SoftmaxRow(t_, t3, max, out_ + r * stride, depth, stride);
    }
  }

 private:
  // True if all of row x maps to one t3 value; g_flat_row is then its softmax.
  bool FlatRow(const int8_t* x, int depth, int stride) {
    const int first = x[0];
    if (first < lo_ || first > hi_) {
      // The scores around x[0] that share its t3 value.
      const int8_t v = g_one_lut[first];
      lo_ = hi_ = first;
      while (lo_ > -128 && g_one_lut[lo_ - 1] == v) --lo_;
      while (hi_ < 127 && g_one_lut[hi_ + 1] == v) ++hi_;
      flat_ready_ = false;
    }
    if (!AllInRange(x, depth, lo_, hi_)) return false;
    if (!flat_ready_) {
      const int8_t v = g_one_lut[first];
      std::memset(g_score_row, v, depth);
      SoftmaxRow(t_, g_score_row, v, g_flat_row, depth, stride);
      flat_ready_ = true;
    }
    return true;
  }

  void CopyFlatRow(int r) {
    std::memcpy(out_ + r * g_scores_stride, g_flat_row, g_scores_stride);
  }

  alignas(4) static int8_t g_flat_row[kMaxDepth + 4];
  const ExpTable& t_;
  int8_t* out_;
  const int row_step_;
  int lo_ = 1, hi_ = 0;  // empty range: nothing known yet
  bool flat_ready_ = false;
};
alignas(4) int8_t PendingSoftmax::g_flat_row[kMaxDepth + 4];

// t3 written out in full, for the paths that need it as a buffer.
void MaterializeScores() {
  int max;
  for (int r = 0; r * g_scores_depth < g_scores_n; ++r) {
    std::memcpy(g_t3 + r * g_scores_depth, ScoreRow(r, &max), g_scores_depth);
  }
  g_scores_pending = false;
}

// Whether the chain runs with padded rows. Everything it depends on is fixed
// once the tensors are allocated, so each op of the chain gets one answer.
bool ChainIsPadded(TfLiteContext* context, const Chain& c) {
  const Entry& ec = g_entries[c.entry[kScale]];
  const Entry& es = g_entries[c.entry[kProb]];
  if (!HasPaddedRoom(ec.in0) || !HasPaddedRoom(es.out)) return false;
  const TfLiteEvalTensor* scores = Eval(context, ec.in0);
  const TfLiteEvalTensor* mask = Eval(context, g_entries[c.entry[kMask]].in1);
  int rows, depth;
  if (SoftmaxSetup(context, es.node, &rows, &depth) == nullptr ||
      depth > kMaxDepth || FlatSize(mask) != depth ||
      FlatSize(scores) != rows * depth || rows * depth == depth) {
    return false;
  }
  // The softmax writes row r after reading row r of the scores.
  const int8_t* in = scores->data.int8;
  const int8_t* out = Eval(context, es.out)->data.int8;
  const int n = rows * PaddedStride(depth);
  return out + n <= in || out <= in || in + n <= out;
}

TfLiteStatus RunScores(TfLiteContext* context, const Chain& c) {
  const TfLiteEvalTensor* scores =
      Eval(context, g_entries[c.entry[kScale]].in0);
  const TfLiteEvalTensor* mask = Eval(context, g_entries[c.entry[kMask]].in1);
  const ChainParams p(context, c);

  int8_t t1[256];
  for (int x = -128; x < 128; ++x) {
    t1[x + 128] = c.constant && x > -128 ? t1[0] : p.T1(x);
  }
  std::memset(g_lut_ready, 0, sizeof(g_lut_ready));

  const int n = FlatSize(scores);
  const int depth = scores->dims->data[scores->dims->size - 1];
  const bool per_column = FlatSize(mask) != n;
  const int8_t* s = scores->data.int8;
  const int8_t* mk = mask->data.int8;
  const auto lut_for = [&](int8_t mv) -> const int8_t* {
    int8_t* lut = g_lut[mv + 128];
    if (!g_lut_ready[mv + 128]) {
      if (c.constant) {
        std::memset(lut, p.T3(t1[0], mv), 256);
      } else {
        for (int x = 0; x < 256; ++x) lut[x] = p.T3(t1[x], mv);
      }
      g_lut_ready[mv + 128] = true;
    }
    return lut + 128;
  };
  g_scores_pending = false;
  if (per_column) {
    // Mask repeats every `depth` elements: one table pointer per column.
    if (depth <= 0 || depth > kMaxDepth || n % depth != 0) return kTfLiteError;
    g_one_lut = lut_for(mk[0]);
    for (int col = 0; col < depth; ++col) {
      g_col_lut[col] = lut_for(mk[col]);
      if (g_col_lut[col] != g_one_lut) g_one_lut = nullptr;
    }
    g_scores_unused = true;
    for (int v = 0; v < 256; ++v) {
      if (!g_lut_ready[v]) continue;
      const int8_t* const lut = g_lut[v];
      for (int x = 1; x < 256; ++x) g_scores_unused &= lut[x] == lut[0];
    }
    // The lookups themselves run row by row inside the softmax (RunProb).
    g_scores = s;
    g_scores_n = n;
    g_scores_depth = depth;
    g_scores_stride = ChainIsPadded(context, c) ? PaddedStride(depth) : depth;
    g_scores_pending = true;
  } else {
    for (int i = 0; i < n; ++i) g_t3[i] = lut_for(mk[i])[s[i]];
  }
  return kTfLiteOk;
}

TfLiteStatus SoftmaxOriginalOrFast(TfLiteContext* context, TfLiteNode* node,
                                   const int8_t* in) {
  if (g_enabled && FastSoftmax(context, node, in)) return kTfLiteOk;
  if (in != nullptr) return kTfLiteError;  // the input tensor was not written
  return g_original[kSoftmax].invoke(context, node);
}

void TraceSoftmax(TfLiteContext* context, TfLiteNode* node, int stride = 0,
                  int row_step = 1) {
  if (g_trace == nullptr) return;
  const TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(context, node, 0);
  const int depth = out->dims->data[out->dims->size - 1];
  if (stride > depth || row_step > 1) {
    int size = 0;
    for (int r = 0; r * depth < FlatSize(out); r += row_step) {
      std::memcpy(g_t3 + size, out->data.int8 + r * stride, depth);
      size += depth;
    }
    g_trace(g_softmax_seen++, g_t3, size);
    return;
  }
  g_trace(g_softmax_seen++, out->data.int8, FlatSize(out));
}

TfLiteStatus Invoke(Kind kind, TfLiteContext* context, TfLiteNode* node) {
  if (!g_resolved) Resolve(context);
  Entry* e = Find(node);
  const bool fused = g_enabled && e != nullptr && e->chain >= 0;
  if (!fused) {
    TfLiteStatus status;
    if (kind == kSoftmax) {
      status = SoftmaxOriginalOrFast(context, node, nullptr);
      if (status == kTfLiteOk) TraceSoftmax(context, node);
    } else {
      status = g_original[kind].invoke(context, node);
    }
    return status;
  }
  const bool starts = e->role == kScale;
  if (!starts && (g_active_chain != e->chain || g_stage != e->role - 1)) {
    return kTfLiteError;
  }
  g_active_chain = e->chain;
  g_stage = e->role;
  switch (e->role) {
    case kScale:
      return RunScores(context, g_chains[e->chain]);
    case kProb: {
      g_active_chain = -1;
      g_stage = -1;
      if (g_scores_pending) {
        // Look up each row as the softmax reads it, when writing the output
        // cannot reach scores rows not yet read: no overlap, or the output
        // starts at or before the scores (row r is read before it is written).
        int rows = 0, depth = 0;
        const ExpTable* t = SoftmaxSetup(context, node, &rows, &depth);
        int8_t* out = tflite::micro::GetEvalOutput(context, node, 0)->data.int8;
        const int n = g_scores_n;
        const bool safe = g_scores_stride != g_scores_depth ||
                          out + n <= g_scores || g_scores + n <= out ||
                          out <= g_scores;
        if (t != nullptr && safe && depth == g_scores_depth &&
            rows * depth == n) {
          g_scores_pending = false;
          // P x V may need only the first row of each head.
          const TfLiteIntArray* dims = Eval(context, e->out)->dims;
          const AttentionBlock* block = AttentionBlockOf(e->out);
          const bool cls_only = AttentionClsOnly(context, e->out);
          const bool one_row = cls_only ||
              (g_trace == nullptr && block != nullptr &&
               AttentionRowsEqual(context, block->context));
          const int row_step = one_row ? dims->data[dims->size - 2] : 1;
          PendingSoftmax(*t, out, row_step).Run();
          TraceSoftmax(context, node, g_scores_stride, row_step);
          return kTfLiteOk;
        }
        // ChainIsPadded has checked the same conditions, and the reader of
        // the output expects padded rows.
        if (g_scores_stride != g_scores_depth) return kTfLiteError;
        MaterializeScores();
      }
      const TfLiteStatus status = SoftmaxOriginalOrFast(context, node, g_t3);
      if (status == kTfLiteOk) TraceSoftmax(context, node);
      return status;
    }
    default:
      return kTfLiteOk;  // kMask, kBias: folded into the table
  }
}

TfLiteStatus Prepare(Kind kind, TfLiteContext* context, TfLiteNode* node) {
  const TfLiteStatus status = g_original[kind].prepare(context, node);
  if (status != kTfLiteOk) return status;
  bool seen = false;
  for (int i = 0; i < g_entry_count; ++i) seen |= g_entries[i].node == node;
  if (g_resolved || seen) {
    g_constant_node_count = 0;
    g_entry_count = 0;
    g_resolved = false;
  }
  g_active_chain = -1;
  g_stage = -1;
  if (kind == kSoftmax && node->user_data != nullptr) {
    TableFor(*static_cast<const tflite::SoftmaxParams*>(node->user_data));
  }
  if (g_entry_count >= kMaxEntries || node->outputs->size != 1 ||
      node->inputs->size < 1 || node->inputs->size > 2) {
    return kTfLiteOk;  // not recorded: never fused
  }
  Entry& e = g_entries[g_entry_count++];
  e.node = node;
  e.kind = kind;
  e.in0 = node->inputs->data[0];
  e.in1 = node->inputs->size > 1 ? node->inputs->data[1] : -1;
  e.out = node->outputs->data[0];
  e.in0_const = InputIsConst(context, node, 0);
  e.in1_const = node->inputs->size > 1 && InputIsConst(context, node, 1);
  e.chain = -1;
  e.role = kNone;
  Chain c;
  if (kind == kSoftmax && g_constant_node_count < kMaxChains &&
      MatchChain(context, g_entry_count - 1, &c) &&
      ScoresNeverMatter(context, c)) {
    g_constant_nodes[g_constant_node_count++] = node;
  }
  return kTfLiteOk;
}

template <Kind K>
TfLiteStatus PrepareK(TfLiteContext* context, TfLiteNode* node) {
  return Prepare(K, context, node);
}

template <Kind K>
TfLiteStatus InvokeK(TfLiteContext* context, TfLiteNode* node) {
  return Invoke(K, context, node);
}

template <Kind K>
TfLiteRegistration Wrap(const TfLiteRegistration& original) {
  g_original[K] = original;
  TfLiteRegistration r = original;
  r.prepare = PrepareK<K>;
  r.invoke = InvokeK<K>;
  return r;
}

}  // namespace

TfLiteRegistration WrapAttentionMul(const TfLiteRegistration& original) {
  return Wrap<kMul>(original);
}
TfLiteRegistration WrapAttentionAdd(const TfLiteRegistration& original) {
  return Wrap<kAdd>(original);
}
TfLiteRegistration WrapAttentionSoftmax(const TfLiteRegistration& original) {
  return Wrap<kSoftmax>(original);
}

bool AttentionTensorIsPadded(TfLiteContext* context, int tensor) {
  if (!g_enabled || !HasPaddedRoom(tensor)) return false;
  if (!g_resolved) Resolve(context);
  for (int i = 0; i < g_chain_count; ++i) {
    const Chain& c = g_chains[i];
    if (g_entries[c.entry[kScale]].in0 == tensor ||
        g_entries[c.entry[kProb]].out == tensor) {
      return ChainIsPadded(context, c);
    }
  }
  return false;
}

namespace {
// The chain of the block, if it runs fused and its scores never matter.
const Chain* ConstantChain(TfLiteContext* context, const AttentionBlock* b) {
  if (!g_enabled || b == nullptr) return nullptr;
  if (!g_resolved) Resolve(context);
  for (int i = 0; i < g_chain_count; ++i) {
    const Chain& c = g_chains[i];
    if (g_entries[c.entry[kScale]].in0 == b->scores &&
        g_entries[c.entry[kProb]].out == b->probs) {
      return c.constant ? &c : nullptr;
    }
  }
  return nullptr;
}
}  // namespace

bool AttentionOutputUnused(TfLiteContext* context, int tensor) {
  const AttentionBlock* b = AttentionBlockOf(tensor);
  return b != nullptr &&
         (tensor == b->query || tensor == b->key || tensor == b->scores) &&
         ConstantChain(context, b) != nullptr;
}

bool AttentionRowsEqual(TfLiteContext* context, int tensor) {
  const AttentionBlock* b = AttentionBlockOf(tensor);
  if (b == nullptr || tensor < 0 ||
      (tensor != b->context && tensor != b->output) ||
      !OutputIsInterleaved(b->context)) {
    return false;
  }
  const Chain* c = ConstantChain(context, b);
  if (c == nullptr) return false;
  // t3 is then a function of the mask alone: the same in each row if the mask
  // has one value per column.
  const TfLiteEvalTensor* probs = Eval(context, b->probs);
  const TfLiteEvalTensor* mask = Eval(context, g_entries[c->entry[kMask]].in1);
  return FlatSize(mask) == probs->dims->data[probs->dims->size - 1];
}

bool AttentionClsOnly(TfLiteContext* context, int tensor) {
  const ClsTail& tail = GetClsTail();
  const int output = tail.attention_output;
  if (!g_enabled || tensor < 0 || output < 0) return false;
  const AttentionBlock* b = AttentionBlockOf(tensor);
  if (!b || b->output != output ||
      (tensor != tail.attention_query && tensor != b->scores && tensor != b->probs &&
       tensor != b->context && tensor != b->output) ||
      !OutputIsInterleaved(b->context) || !ClsAttentionTailReady(context)) {
    return false;
  }
  // Padded score and probability rows guarantee the fused softmax path and
  // the strided BMM kernels. Their head strides still span all 125 rows.
  return AttentionTensorIsPadded(context, b->scores);
}

void SetAttentionFusionEnabled(bool enabled) {
  g_enabled = enabled;
  g_resolved = false;
  g_active_chain = -1;
  g_stage = -1;
}

int AttentionFusedChainCount() { return g_chain_count; }

int AttentionConstantChainCount() {
  int n = 0;
  for (int i = 0; i < g_chain_count; ++i) n += g_chains[i].constant;
  return n;
}

void SetSoftmaxTrace(SoftmaxTraceFn fn) {
  g_trace = fn;
  g_softmax_seen = 0;
}

}  // namespace aaml
