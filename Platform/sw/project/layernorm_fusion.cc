#include "layernorm_fusion.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "add_table.h"
#include "attention_fusion.h"
#include "npu_gemm.h"
#include "requant_thresholds.h"
#include "transpose_view.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/max.h"
#include "tensorflow/lite/kernels/internal/min.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace aaml {
namespace {

using tflite::ArithmeticParams;

enum Kind { kMean, kSquaredDifference, kAdd, kRsqrt, kMul, kSub, kKinds };

// Position of an op inside a matched chain; see layernorm_fusion.h.
enum Role {
  kNone = -1,
  kMeanX = 0,   // m = MEAN(x): m (own output) and v2 for every row, unless the
                // ADD that made x has already computed them (RunAddWithStats)
  kSqDiff,      // skipped
  kMeanD,       // skipped
  kAddEps,      // writes the staged v2 into its own output
  kRsqrtV2,     // through a 256-entry table
  kMulGamma,    // computes y into g_y, unless deferred to kAddOut
  kMulX,        // skipped
  kMulM,        // skipped
  kSubBeta,     // skipped
  kAddOut,      // computes y into its output, or copies it from g_y
  kRoles
};

// Mirrors the private OpData of squared_difference.cc.
struct SquaredDifferenceOpData {
  bool requires_broadcast;
  ArithmeticParams arithmetic_params;
};

// Mirrors the private OpDataAbsRsqrt of elementwise.cc.
struct RsqrtOpData {
  int32_t multiplier;
  int shift;
  int input_offset;
  int output_offset;
  bool needs_rescale;
  TfLiteQuantizationType input_quantization_type;
  TfLiteType input_type;
};

constexpr int kMaxEntries = 512;
constexpr int kMaxRows = 512;
constexpr int kMaxElements = 128 * 512;

struct Entry {
  TfLiteNode* node;
  Kind kind;
  int in0, in1, out;
  bool in0_const, in1_const;
  int chain;  // -1 when not part of a fused chain
  Role role;
  int feeds;  // chain whose x this ADD produces, or -1
};

struct Chain {
  int entry[kRoles];
  int rows, depth;
};

TfLiteRegistration g_original[kKinds];
Entry g_entries[kMaxEntries];
int g_entry_count = 0;
bool g_resolved = false;
bool g_enabled = true;
LayerNormTraceFn g_trace = nullptr;
Chain g_chains[kMaxEntries / kRoles];
int g_chain_count = 0;
int g_cls_chain = -1;
Chain g_cls_row;
int g_cls_attention_chain = -1;
Chain g_cls_attention_row;
int g_cursor = 0;

// State handed from one op of the running chain to the next.
int g_active_chain = -1;
int g_stage = -1;
int8_t g_v2[kMaxRows], g_m[kMaxRows];
int g_stats_chain = -1;    // chain whose statistics its input ADD left there
// RunOutput: (rs, m) << 16 | row, sorted so rows sharing pass 1 are adjacent.
uint32_t g_row_order[kMaxRows];
int8_t g_y[kMaxElements];  // output, when it cannot be written in place
bool g_deferred = false;   // the running chain computes at kAddOut
// Per-column state of the row being normalized (RunOutput), four columns j to
// j + 3 per word so that the loops move four bytes per load or store. "+128"
// maps an int8 value to its table index.
typedef uint32_t __attribute__((__may_alias__)) Word;
constexpr uint32_t kEven = 0x00ff00ffu;  // bytes 0 and 2: columns j, j + 2
constexpr uint32_t kFlip = 0x80808080u;  // adds 128 to each byte
constexpr int kMaxWords = (kMaxElements + 3) / 4;
Word g_gamma_w[kMaxWords];  // gamma + 128
Word g_beta_w[kMaxWords];   // beta + 128
Word g_s_w[kMaxWords];      // s + 128
// Table positions for two columns each, one per 16-bit half: the table row in
// the high byte, and 128 in the low byte, which is XORed with the int8 input.
struct ColRows {
  Word a02, a13;  // rows of the a table for s
  Word y02, y13;  // rows of the y table for c
};
ColRows g_col[kMaxWords];

const TfLiteEvalTensor* Eval(TfLiteContext* context, int index) {
  return context->GetEvalTensor(context, index);
}

int FlatSize(const TfLiteEvalTensor* t) {
  int n = 1;
  for (int i = 0; i < t->dims->size; ++i) n *= t->dims->data[i];
  return n;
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

// ---- Per-element arithmetic, taken from each original kernel. ----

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

ArithmeticParams SubParams(const tflite::OpDataSub* d) {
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

inline int8_t Add(int8_t x, int8_t y, const ArithmeticParams& p) {
  return tflite::reference_integer_ops::AddFunc(x, y, p);
}

inline int8_t Mul(int8_t x, int8_t y, const ArithmeticParams& p) {
  int8_t out;
  tflite::reference_integer_ops::MulElementwise(1, p, &x, &y, &out);
  return out;
}

inline int8_t Sub(int8_t x, int8_t y, const ArithmeticParams& p) {
  int8_t out;
  tflite::reference_ops::SubElementwise(1, p, &x, &y, &out);
  return out;
}

// squared_difference.cc, SquaredDifference(int8_t, int8_t, params).
inline int8_t SquaredDifference(int8_t x, int8_t y,
                                const ArithmeticParams& params) {
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val =
      tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val =
      tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_diff = scaled_input1_val - scaled_input2_val;
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output =
      tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          squared_raw_diff, params.output_multiplier, params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

// reference_ops::QuantizedMeanOrSum (compute_sum = false) for one output.
inline int8_t MeanOfRow(const tflite::OpDataReduce* d, int32_t sum,
                        int count) {
  const float scale = d->input_scale / d->output_scale;
  const float bias = -d->input_zp * scale;
  float float_mean = static_cast<float>(sum) / static_cast<float>(count);
  float result = tflite::TfLiteMin(
      tflite::TfLiteRound(float_mean * scale + bias) + d->output_zp,
      static_cast<float>(std::numeric_limits<int8_t>::max()));
  result = tflite::TfLiteMax(
      result, static_cast<float>(std::numeric_limits<int8_t>::min()));
  return static_cast<int8_t>(result);
}

// elementwise.cc, RsqrtEvalQuantized<int8_t>, for i >= input_offset.
int8_t Rsqrt(const RsqrtOpData& d, int32_t i) {
  const int32_t value = i - d.input_offset;
  constexpr int kShift = 20;
  if (value == 0) return 127;
  int32_t inv_sqrt_multiplier;
  int inv_sqrt_shift;
  tflite::GetInvSqrtQuantizedMultiplierExp(
      value, tflite::kReverseShift, &inv_sqrt_multiplier, &inv_sqrt_shift);
  const int32_t data = tflite::MultiplyByQuantizedMultiplier(
      static_cast<int32_t>(1), inv_sqrt_multiplier, inv_sqrt_shift + kShift);
  const int32_t output = tflite::MultiplyByQuantizedMultiplier(
                             data, d.multiplier, d.shift - kShift) +
                         d.output_offset;
  return static_cast<int8_t>(std::min<int32_t>(std::max<int32_t>(output, -128), 127));
}

// MeanOfRow in fixed point. Software float takes hundreds of instructions,
// so the float formula runs only when the value before rounding is within
// `margin` of a rounding boundary; elsewhere both round alike.
//
// Let v = sum / count * scale + bias, before rounding. The float path rounds
// after the divide, the multiply and the add, so it is off by at most
// (2 |bias| + 3 |v|) * 2^-24. For |v| <= 512 that is under half the margin's
// first term below; for larger |v| both results clamp to the same end. The
// fixed-point constants add at most (|sum| + 1) * 2^-29, under 2^-11 for
// |sum| <= 2^17, which the second term covers.
constexpr int kMeanBits = 28;  // fraction bits
constexpr int64_t kMeanOne = static_cast<int64_t>(1) << kMeanBits;
struct FastMean {
  tflite::OpDataReduce d;
  int count;
  int64_t bias;     // includes the 0.5 of the rounding
  int32_t slope;    // 0: always use the float formula
  uint32_t margin;
};

FastMean MakeFastMean(const tflite::OpDataReduce* d, int count) {
  FastMean f;
  f.d = *d;
  f.count = count;
  f.bias = 0;
  f.slope = 0;
  f.margin = 0;
  const float scale = d->input_scale / d->output_scale;
  const float bias = -d->input_zp * scale;
  const double one = static_cast<double>(kMeanOne);
  const double slope = static_cast<double>(scale) / count * one;
  const double margin =
      (std::abs(static_cast<double>(bias)) + 1024) * 4 / 16777216.0 +
      1 / 1024.0;
  if (slope >= 1 && slope < 2147483647.0 && margin < 0.125 && count <= 1024) {
    f.slope = static_cast<int32_t>(slope + 0.5);
    f.bias = static_cast<int64_t>(static_cast<double>(bias) * one) +
             kMeanOne / 2;
    f.margin = static_cast<uint32_t>(margin * one);
  }
  return f;
}

inline int8_t MeanOfRow(const FastMean& f, int32_t sum) {
  const int64_t t = static_cast<int64_t>(sum) * f.slope + f.bias;
  const uint32_t fraction = static_cast<uint32_t>(t) & (kMeanOne - 1);
  if (__builtin_expect(f.slope == 0 || fraction < f.margin ||
                           fraction > kMeanOne - f.margin, 0)) {
    return MeanOfRow(&f.d, sum, f.count);
  }
  const int32_t v = static_cast<int32_t>(t >> kMeanBits) + f.d.output_zp;
  return static_cast<int8_t>(std::min<int32_t>(std::max<int32_t>(v, -128), 127));
}

// ---- Hot-loop forms of the same formulas. ----
// The struct-by-reference helpers above force a reload of every parameter
// after each int8 store (char stores may alias anything). These take the
// same values by value, so they live in registers; the arithmetic is the
// same TFLM call sequence.

struct MulQ {
  int32_t in1, in2, out, mult, lo, hi;
  int shift;
};
struct AddQ {  // also used for SUB, with the sign of input 2 flipped
  int32_t in1, in2, out, m1, m2, mo, lo, hi;
  int s1, s2, so, left;
};

MulQ MakeMulQ(const ArithmeticParams& p) {
  MulQ q;
  q.in1 = p.input1_offset; q.in2 = p.input2_offset; q.out = p.output_offset;
  q.mult = p.output_multiplier; q.shift = p.output_shift;
  q.lo = p.quantized_activation_min; q.hi = p.quantized_activation_max;
  return q;
}
AddQ MakeAddQ(const ArithmeticParams& p) {
  AddQ q;
  q.in1 = p.input1_offset; q.in2 = p.input2_offset; q.out = p.output_offset;
  q.m1 = p.input1_multiplier; q.s1 = p.input1_shift;
  q.m2 = p.input2_multiplier; q.s2 = p.input2_shift;
  q.mo = p.output_multiplier; q.so = p.output_shift;
  q.left = p.left_shift;
  q.lo = p.quantized_activation_min; q.hi = p.quantized_activation_max;
  return q;
}

// reference_integer_ops::MulElementwise, one element.
inline int8_t MulS(int32_t x, int32_t y, const MulQ q) {
  const int32_t v = q.out + tflite::MultiplyByQuantizedMultiplier(
                                (q.in1 + x) * (q.in2 + y), q.mult, q.shift);
  return static_cast<int8_t>(std::min(q.hi, std::max(q.lo, v)));
}

// reference_integer_ops::AddFunc (kSign = +1) and
// reference_ops::SubElementwise (kSign = -1), one element.
template <int kSign>
inline int8_t AddSubS(int32_t x, int32_t y, const AddQ q) {
  const int32_t a = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (q.in1 + x) * (1 << q.left), q.m1, q.s1);
  const int32_t b = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (q.in2 + y) * (1 << q.left), q.m2, q.s2);
  const int32_t raw = kSign > 0 ? a + b : a - b;
  const int32_t v =
      tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(raw, q.mo, q.so) +
      q.out;
  return static_cast<int8_t>(std::min(q.hi, std::max(q.lo, v)));
}

// SquaredDifference above, one element.
inline int8_t SquaredDifferenceS(int32_t x, int32_t y, const AddQ q) {
  const int32_t a = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (q.in1 + x) * (1 << q.left), q.m1, q.s1);
  const int32_t b = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (q.in2 + y) * (1 << q.left), q.m2, q.s2);
  const int32_t d = a - b;
  const int32_t v =
      tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(d * d, q.mo, q.so) +
      q.out;
  return static_cast<int8_t>(std::min(q.hi, std::max(q.lo, v)));
}

// ---- Lookup tables. ----
// Every per-element op above maps two int8 inputs to one int8 output with
// parameters fixed per node, so it is memoized as a 256 x 256 table. A
// table is filled one row (one value of the first key) at a time, the first
// time that row is needed, with the same function the direct path calls.
// The bytes are identical to the direct path for any input.

struct Table {
  int8_t v[256][256];  // v[key + 128][x + 128]
  bool ready[256];
  int ready_lo, ready_hi;  // ReadyRows: these rows are ready (none if lo > hi)
  // ADD/SUB/SquaredDifference tables only (FillAddQ): the rescaled x term
  // for every x, and thr[w + 128], the smallest pre-requant sum whose output
  // is >= w (lo < w <= hi). Both depend only on the node's parameters.
  bool aux_ready;
  bool walkable;  // the sums stay in the range FillByThresholds allows
  int kind;       // 0 none, else an OpKind, for the host check
  AddQ q;
  MulQ mul;       // MUL tables filled by the NPU
  int32_t xterm[256];
  // thr[w + 128] for lo_eff < w <= hi_eff: every raw gives an output in
  // [lo_eff, hi_eff], so these thresholds all fit in int32. The entries on
  // either side hold the sentinels of FillByThresholds.
  int32_t lo_eff;
  int32_t thr[257];
};

// One set per fused chain (up to kMaxTableChains; later chains use the
// direct path).
struct ChainTables {
  bool mul_tried;  // s, b and a were offered to the NPU (FillMulTable)
  bool means_ready;
  int8_t gamma_lo, gamma_hi;  // range of the constants, set with mul_tried
  int8_t beta_lo, beta_hi;
  FastMean mean_x, mean_d;
  bool rs_ready[256];
  int8_t rs[256];  // RSQRT by v2 + 128
  Table sd;  // SquaredDifference(x, mean):   key mean,  x
  Table s;   // MUL(rs, gamma):               key rs,    x gamma
  Table b;   // MUL(m, s):                    key m,     x s
  Table c;   // SUB(beta, b):                 key beta,  x b
  Table a;   // MUL(x, s):                    key s,     x x
  Table y;   // ADD(a, c):                    key c,     x a
};

constexpr int kMaxTableChains = 20;
ChainTables g_tables[kMaxTableChains];
// Node of each set's chain (its first MEAN). The tables depend only on that
// chain's op parameters, so they stay valid across Invokes and inputs, and
// are cleared when a set is handed to a different chain.
const TfLiteNode* g_table_owner[kMaxTableChains];
int g_prepared_chains = 0;  // chains PrepareTables has seen in this plan

void ClaimTables(int chain, const TfLiteNode* owner) {
  if (chain >= kMaxTableChains || g_table_owner[chain] == owner) return;
  ChainTables& t = g_tables[chain];
  t.mul_tried = false;
  t.means_ready = false;
  std::memset(t.rs_ready, 0, sizeof(t.rs_ready));
  for (Table* table : {&t.sd, &t.s, &t.b, &t.c, &t.a, &t.y}) {
    std::memset(table->ready, 0, sizeof(table->ready));
    table->ready_lo = 1;
    table->ready_hi = 0;
    table->aux_ready = false;
    table->kind = 0;
  }
  g_table_owner[chain] = owner;
}

// Fills row `key` of `t` with f(key, x) for x in [-128, 127]. Kept out of
// line so the hot loops that call it stay small.
template <typename F>
__attribute__((noinline)) void Fill(Table& t, int32_t key, F f) {
  int8_t* row = t.v[key + 128];
  for (int x = -128; x < 128; ++x) row[x + 128] = f(key, x);
  t.ready[key + 128] = true;
}

// Row `key` of `t`, filled on first use.
template <typename F>
inline const int8_t* Row(Table& t, int32_t key, F f) {
  if (!t.ready[key + 128]) Fill(t, key, f);
  return t.v[key + 128];
}

// The AddSubS / SquaredDifferenceS tail: requantize the sum and clamp.
inline int32_t AddQOut(int32_t raw, const AddQ& q) {
  const int32_t v =
      tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(raw, q.mo, q.so) +
      q.out;
  return std::min(q.hi, std::max(q.lo, v));
}
inline int32_t AddQIn1(int32_t x, const AddQ& q) {
  return tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (q.in1 + x) * (1 << q.left), q.m1, q.s1);
}
inline int32_t AddQIn2(int32_t y, const AddQ& q) {
  return tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      (q.in2 + y) * (1 << q.left), q.m2, q.s2);
}

// What a table holds; the first three are the FillAddQ variants.
enum OpKind {
  kSubKeyFirst = 1,  // AddSubS<-1>(key, x)
  kAddKeySecond,     // AddSubS<+1>(x, key)
  kSqDiffKeySecond,  // SquaredDifferenceS(x, key)
  kMulNpu,           // MulS(key, x), with the offsets in that order
};

template <int kKind>
inline int32_t AddQRaw(int32_t key_term, int32_t x_term) {
  if (kKind == kSubKeyFirst) return key_term - x_term;
  if (kKind == kAddKeySecond) return x_term + key_term;
  const int32_t d = x_term - key_term;
  return d * d;
}

// Same bytes as Fill with the direct function, for a positive output
// multiplier (AddQOut is then non-decreasing in the sum); see
// requant_thresholds.h. Returns false if the row must be filled directly.
template <int kKind>
__attribute__((noinline)) bool FillAddQ(Table& t, int32_t key, const AddQ& q) {
  const auto key_in = [&q](int32_t k) {
    return kKind == kSubKeyFirst ? AddQIn1(k, q) : AddQIn2(k, q);
  };
  if (!t.aux_ready) {
    for (int x = -128; x < 128; ++x) {
      t.xterm[x + 128] = kKind == kSubKeyFirst ? AddQIn2(x, q) : AddQIn1(x, q);
    }
    // Both terms are monotonic, so their largest magnitudes are at the ends.
    int64_t most = 0;
    for (int64_t v : {t.xterm[0], t.xterm[255], key_in(-128), key_in(127)}) {
      most = std::max(most, v < 0 ? -v : v);
    }
    t.walkable = most < (kKind == kSqDiffKeySecond ? 23000 : 1 << 30);
    int64_t thr[257];
    BuildThresholds([&q](int32_t raw) { return AddQOut(raw, q); }, q.lo, q.hi,
                    INT32_MIN, INT32_MAX, thr);
    // Outputs every raw reaches (threshold INT32_MIN) and none reaches
    // (threshold past INT32_MAX) bound the walk instead of a threshold.
    int32_t lo_eff = q.lo, hi_eff = q.hi;
    while (lo_eff < q.hi && thr[lo_eff + 1 + 128] <= INT32_MIN) ++lo_eff;
    while (hi_eff > lo_eff && thr[hi_eff + 128] > INT32_MAX) --hi_eff;
    for (int w = lo_eff + 1; w <= hi_eff; ++w) {
      t.thr[w + 128] = static_cast<int32_t>(thr[w + 128]);
    }
    t.thr[lo_eff + 128] = INT32_MIN;
    t.thr[hi_eff + 1 + 128] = INT32_MAX;
    t.lo_eff = lo_eff;
    t.q = q;
    t.kind = kKind;
    t.aux_ready = true;
  }
  if (!t.walkable) return false;
  const int32_t key_term = key_in(key);
  const int32_t* xterm = t.xterm;
  FillByThresholds<kKind == kSubKeyFirst>(
      t.thr, t.lo_eff,
      [key_term, xterm](int i) { return AddQRaw<kKind>(key_term, xterm[i]); },
      t.v[key + 128]);
  t.ready[key + 128] = true;
  return true;
}

// FillAddQ where it applies, else the direct fill.
template <int kKind, typename F>
inline void FillRowAddQ(Table& t, int32_t key, const AddQ& q, F f) {
  if (q.mo <= 0 || !FillAddQ<kKind>(t, key, q)) Fill(t, key, f);
}

// Makes rows [lo, hi] of `t` ready. fill_row(key) fills one row.
template <typename F>
inline void ReadyRows(Table& t, int lo, int hi, F fill_row) {
  // ready_lo..ready_hi is one run of ready rows, grown towards what is asked.
  if (t.ready_lo > t.ready_hi) {
    t.ready_lo = lo;
    t.ready_hi = lo - 1;
  }
  while (t.ready_lo > lo) {
    if (!t.ready[t.ready_lo - 1 + 128]) fill_row(t.ready_lo - 1);
    --t.ready_lo;
  }
  while (t.ready_hi < hi) {
    if (!t.ready[t.ready_hi + 1 + 128]) fill_row(t.ready_hi + 1);
    ++t.ready_hi;
  }
}

// Whole MUL table on the NPU: a MUL is a K = 1 matrix product with the same
// requantization. key_offset and x_offset are the two inputs' offsets. If the
// NPU cannot take it, rows are filled by the CPU on first use as before.
void FillMulTable(Table& t, int32_t key_offset, int32_t x_offset,
                  const MulQ& q) {
  if (NpuMulTableInt8(key_offset, x_offset, q.mult, q.shift, q.out, q.lo, q.hi,
                      t.v)) {
    std::memset(t.ready, true, sizeof(t.ready));
    t.ready_lo = -128;
    t.ready_hi = 127;
    t.mul = q;
    t.mul.in1 = key_offset;
    t.mul.in2 = x_offset;
    t.kind = kMulNpu;
  }
}

// ---- Chain detection. ----

int ProducerOf(int tensor) {
  for (int i = 0; i < g_entry_count; ++i) {
    if (g_entries[i].out == tensor) return i;
  }
  return -1;
}

// True when only the listed entries read `tensor`.
bool OnlyReadBy(int tensor, const int* readers, int n) {
  for (int i = 0; i < g_entry_count; ++i) {
    const Entry& e = g_entries[i];
    if (e.in0 != tensor && e.in1 != tensor) continue;
    bool listed = false;
    for (int k = 0; k < n; ++k) listed |= (readers[k] == i);
    if (!listed) return false;
  }
  return true;
}

// Finds the single entry of `kind` that reads `a` (and `b` when b >= 0).
int ReaderOf(Kind kind, int a, int b) {
  int found = -1;
  for (int i = 0; i < g_entry_count; ++i) {
    const Entry& e = g_entries[i];
    if (e.kind != kind) continue;
    const bool hit = (b < 0) ? (e.in0 == a)
                             : ((e.in0 == a && e.in1 == b));
    if (!hit) continue;
    if (found >= 0) return -2;
    found = i;
  }
  return found;
}

bool MatchChain(TfLiteContext* context, int first, Chain* c) {
  const Entry& e0 = g_entries[first];
  if (e0.kind != kMean || e0.in0_const || !e0.in1_const) return false;
  const int x = e0.in0, m = e0.out;
  int* id = c->entry;
  id[kMeanX] = first;
  id[kSqDiff] = ReaderOf(kSquaredDifference, x, m);
  if (id[kSqDiff] < 0) return false;
  const int d = g_entries[id[kSqDiff]].out;
  id[kMeanD] = ReaderOf(kMean, d, -1);
  if (id[kMeanD] < 0 || !g_entries[id[kMeanD]].in1_const) return false;
  const int v = g_entries[id[kMeanD]].out;
  id[kAddEps] = ReaderOf(kAdd, v, -1);
  if (id[kAddEps] < 0 || !g_entries[id[kAddEps]].in1_const) return false;
  const int eps = g_entries[id[kAddEps]].in1, v2 = g_entries[id[kAddEps]].out;
  id[kRsqrtV2] = ReaderOf(kRsqrt, v2, -1);
  if (id[kRsqrtV2] < 0) return false;
  const int rs = g_entries[id[kRsqrtV2]].out;
  id[kMulGamma] = ReaderOf(kMul, rs, -1);
  if (id[kMulGamma] < 0 || !g_entries[id[kMulGamma]].in1_const) return false;
  const int gamma = g_entries[id[kMulGamma]].in1;
  const int s = g_entries[id[kMulGamma]].out;
  id[kMulX] = ReaderOf(kMul, x, s);
  id[kMulM] = ReaderOf(kMul, m, s);
  if (id[kMulX] < 0 || id[kMulM] < 0) return false;
  const int a = g_entries[id[kMulX]].out, b = g_entries[id[kMulM]].out;
  id[kSubBeta] = -1;
  for (int i = 0; i < g_entry_count; ++i) {
    const Entry& e = g_entries[i];
    if (e.kind == kSub && e.in1 == b && e.in0_const) {
      if (id[kSubBeta] >= 0) return false;
      id[kSubBeta] = i;
    }
  }
  if (id[kSubBeta] < 0) return false;
  const int beta = g_entries[id[kSubBeta]].in0, cc = g_entries[id[kSubBeta]].out;
  id[kAddOut] = ReaderOf(kAdd, a, cc);
  if (id[kAddOut] < 0) return false;
  const int y = g_entries[id[kAddOut]].out;

  // Execution order must follow the chain, and every skipped tensor must stay
  // private to it (none of them is ever written).
  if (!(id[kMeanX] < id[kSqDiff] && id[kSqDiff] < id[kMeanD] &&
        id[kMeanD] < id[kAddEps] && id[kAddEps] < id[kRsqrtV2] &&
        id[kRsqrtV2] < id[kMulGamma] && id[kMulGamma] < id[kMulX] &&
        id[kMulX] < id[kMulM] && id[kMulM] < id[kSubBeta] &&
        id[kSubBeta] < id[kAddOut])) {
    return false;
  }
  {
    int r[] = {id[kMeanD]};
    if (!OnlyReadBy(d, r, 1)) return false;
  }
  {
    int r[] = {id[kAddEps]};
    if (!OnlyReadBy(v, r, 1)) return false;
  }
  {
    int r[] = {id[kMulX], id[kMulM]};
    if (!OnlyReadBy(s, r, 2)) return false;
  }
  {
    int r[] = {id[kAddOut]};
    if (!OnlyReadBy(a, r, 1) || !OnlyReadBy(cc, r, 1)) return false;
  }
  {
    int r[] = {id[kSubBeta]};
    if (!OnlyReadBy(b, r, 1)) return false;
  }
  // m is read again (by MUL m*s) after the ops that are skipped; it is
  // written for real, so other readers are fine. Same for v2 and rs.
  if (ProducerOf(x) == id[kAddOut]) return false;

  // Shapes and types.
  const TfLiteEvalTensor* tx = Eval(context, x);
  if (!IsInt8(tx) || tx->dims->size < 1) return false;
  const int depth = tx->dims->data[tx->dims->size - 1];
  const int total = FlatSize(tx);
  if (depth <= 0 || total % depth != 0) return false;
  const int rows = total / depth;
  if (rows > kMaxRows || total > kMaxElements) return false;
  const int row_tensors[] = {m, v, v2, rs};
  for (int t : row_tensors) {
    const TfLiteEvalTensor* e = Eval(context, t);
    if (!IsInt8(e) || FlatSize(e) != rows || e->dims->size < 1 ||
        e->dims->data[e->dims->size - 1] != 1) {
      return false;
    }
  }
  const int full_tensors[] = {d, s, a, b, cc, y};
  for (int t : full_tensors) {
    const TfLiteEvalTensor* e = Eval(context, t);
    if (!IsInt8(e) || FlatSize(e) != total) return false;
  }
  const TfLiteEvalTensor* tg = Eval(context, gamma);
  const TfLiteEvalTensor* tb = Eval(context, beta);
  const TfLiteEvalTensor* te = Eval(context, eps);
  if (!IsInt8(tg) || !IsInt8(tb) || !IsInt8(te) || FlatSize(tg) != depth ||
      FlatSize(tb) != depth || FlatSize(te) != 1) {
    return false;
  }

  // Both MEANs reduce the last axis only and keep it.
  const int means[] = {id[kMeanX], id[kMeanD]};
  for (int k : means) {
    TfLiteNode* node = g_entries[k].node;
    const TfLiteEvalTensor* axis = Eval(context, g_entries[k].in1);
    const auto* params =
        static_cast<const TfLiteReducerParams*>(node->builtin_data);
    if (axis == nullptr || axis->type != kTfLiteInt32 || FlatSize(axis) != 1 ||
        params == nullptr || !params->keep_dims) {
      return false;
    }
    const int a0 = axis->data.i32[0];
    const int nd = Eval(context, g_entries[k].in0)->dims->size;
    if (a0 != nd - 1 && a0 != -1) return false;
    // The fused MEAN reproduces only the requantizing branch.
    const auto* od =
        static_cast<const tflite::OpDataReduce*>(node->user_data);
    if (od->input_zp == od->output_zp && od->input_scale == od->output_scale) {
      return false;
    }
  }
  // Broadcast MUL/SUB/ADD must not carry a fused activation we do not model:
  // the activation range is taken from each op's own OpData, so any value
  // is reproduced. Nothing else to check.
  c->rows = rows;
  c->depth = depth;
  return true;
}

void Resolve(TfLiteContext* context) {
  g_resolved = true;
  g_chain_count = 0;
  g_cls_chain = -1;
  g_cls_attention_chain = -1;
  const ClsTail& tail = GetClsTail();
  for (int i = 0; i < g_entry_count; ++i) {
    g_entries[i].chain = -1;
    g_entries[i].role = kNone;
    g_entries[i].feeds = -1;
  }
  for (int i = 0; i < g_entry_count; ++i) {
    if (g_entries[i].kind != kMean || g_entries[i].chain >= 0) continue;
    Chain c;
    if (!MatchChain(context, i, &c)) continue;
    bool free_entries = true;
    for (int r = 0; r < kRoles; ++r) free_entries &= g_entries[c.entry[r]].chain < 0;
    if (!free_entries) continue;
    const int k = g_chain_count++;
    g_chains[k] = c;
    ClaimTables(k, g_entries[c.entry[kMeanX]].node);
    for (int r = 0; r < kRoles; ++r) {
      g_entries[c.entry[r]].chain = k;
      g_entries[c.entry[r]].role = static_cast<Role>(r);
    }
    const int producer = ProducerOf(g_entries[c.entry[kMeanX]].in0);
    if (producer >= 0 && g_entries[producer].kind == kAdd) {
      g_entries[producer].feeds = k;
      const int normalized = g_entries[c.entry[kAddOut]].out;
      const int residual = g_entries[producer].out;
      const bool final = residual == tail.residual && normalized == tail.normalized;
      const bool attention = residual == tail.attention_residual &&
                             normalized == tail.attention_normalized;
      if ((final || attention) && c.rows == 125 && c.depth == 512 && k < kMaxTableChains &&
          producer + 1 == c.entry[kMeanX]) {
        bool consecutive = true;
        for (int role = 1; role < kRoles; ++role) {
          consecutive &= c.entry[role] == c.entry[kMeanX] + role;
        }
        if (consecutive) {
          (final ? g_cls_chain : g_cls_attention_chain) = k;
          Chain& row = final ? g_cls_row : g_cls_attention_row;
          row = c;
          row.rows = 1;
        }
      }
    }
  }
}

Entry* Find(TfLiteNode* node) {
  if (g_cursor < g_entry_count && g_entries[g_cursor].node == node) {
    return &g_entries[g_cursor++];
  }
  for (int i = 0; i < g_entry_count; ++i) {
    if (g_entries[i].node == node) {
      g_cursor = i + 1;
      return &g_entries[i];
    }
  }
  return nullptr;
}

// ---- Fused evaluation. ----

// Mean and variance of each row of x: m, and v2 = variance + eps, into g_m
// and g_v2.
struct Stats {
  FastMean fast_x, fast_d;
  ArithmeticParams add_eps;
  AddQ sdq;
  int8_t eps;
  int depth;
  Table* sd;  // null: compute the squared differences directly

  Stats(TfLiteContext* context, const Chain& c, int chain);
  void FillSquares(int mean) const;  // row `mean` of *sd
  void Row(int r, const int8_t* row, int32_t sum) const;
};

Stats::Stats(TfLiteContext* context, const Chain& c, int chain) {
  const Entry& em = g_entries[c.entry[kMeanX]];
  const Entry& esd = g_entries[c.entry[kSqDiff]];
  const Entry& emd = g_entries[c.entry[kMeanD]];
  const Entry& eeps = g_entries[c.entry[kAddEps]];
  const auto* mean_x = static_cast<const tflite::OpDataReduce*>(em.node->user_data);
  const auto* mean_d = static_cast<const tflite::OpDataReduce*>(emd.node->user_data);
  eps = Eval(context, eeps.in1)->data.int8[0];
  sdq = MakeAddQ(static_cast<const SquaredDifferenceOpData*>(esd.node->user_data)
                     ->arithmetic_params);
  add_eps = AddParams(static_cast<const tflite::OpDataAdd*>(eeps.node->user_data));
  depth = c.depth;
  if (chain < kMaxTableChains) {
    ChainTables& t = g_tables[chain];
    if (!t.means_ready) {
      t.mean_x = MakeFastMean(mean_x, depth);
      t.mean_d = MakeFastMean(mean_d, depth);
      t.means_ready = true;
    }
    fast_x = t.mean_x;
    fast_d = t.mean_d;
    sd = &t.sd;
  } else {
    fast_x = MakeFastMean(mean_x, depth);
    fast_d = MakeFastMean(mean_d, depth);
    sd = nullptr;
  }
}

void Stats::FillSquares(int mean) const {
  const AddQ q = sdq;
  FillRowAddQ<kSqDiffKeySecond>(*sd, mean, q, [q](int32_t k, int32_t v) {
    return SquaredDifferenceS(v, k, q);
  });
}

// sum is the sum of the row's `depth` bytes.
inline void Stats::Row(int r, const int8_t* row, int32_t sum) const {
  const int8_t mean = MeanOfRow(fast_x, sum);
  g_m[r] = mean;
  int32_t sum_sq = 0;
  if (sd != nullptr) {
    if (!sd->ready[mean + 128]) FillSquares(mean);
    const int8_t* sq = sd->v[mean + 128] + 128;
    int32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    int j = 0;
    if ((reinterpret_cast<uintptr_t>(row) & 3u) == 0) {
      const int8_t* const sq_u = sq - 128;  // indexed by x + 128
      const Word* w = reinterpret_cast<const Word*>(row);
      for (; j + 4 <= depth; j += 4) {
        const uint32_t v = *w++ ^ kFlip;
        q0 += sq_u[v & 0xffu];
        q1 += sq_u[(v >> 8) & 0xffu];
        q2 += sq_u[(v >> 16) & 0xffu];
        q3 += sq_u[v >> 24];
      }
    }
    for (; j < depth; ++j) q0 += sq[row[j]];
    sum_sq = q0 + q1 + q2 + q3;
  } else {
    for (int j = 0; j < depth; ++j) sum_sq += SquaredDifferenceS(row[j], mean, sdq);
  }
  g_v2[r] = Add(MeanOfRow(fast_d, sum_sq), eps, add_eps);
}

void RunStats(TfLiteContext* context, const Chain& c, int chain) {
  const Stats stats(context, c, chain);
  const int8_t* x = Eval(context, g_entries[c.entry[kMeanX]].in0)->data.int8;
  const int depth = c.depth;
  for (int r = 0; r < c.rows; ++r) {
    const int8_t* row = x + r * depth;
    int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int j = 0;
    for (; j + 4 <= depth; j += 4) {
      s0 += row[j];
      s1 += row[j + 1];
      s2 += row[j + 2];
      s3 += row[j + 3];
    }
    for (; j < depth; ++j) s0 += row[j];
    stats.Row(r, row, s0 + s1 + s2 + s3);
  }
}

bool ClsOnlyChain(TfLiteContext* context, int chain) {
  return chain == g_cls_chain ||
         (chain == g_cls_attention_chain &&
          AttentionClsOnly(context, GetClsTail().attention_output));
}

// The ADD that produces a chain's x: computes x and, row by row, the chain's
// statistics. They wait in g_m and g_v2 for the chain's first MEAN. False if
// the ADD must run normally.
bool RunAddWithStats(TfLiteContext* context, TfLiteNode* node, int chain) {
  const Chain& c = g_chains[chain];
  const Stats stats(context, c, chain);
  const bool cls_only = ClsOnlyChain(context, chain);
  const auto record_stats = [](void* arg, int r, const int8_t* row, int32_t sum) {
    static_cast<const Stats*>(arg)->Row(r, row, sum);
  };
  if (AddTableByRows(context, node, c.depth, cls_only, record_stats,
                     const_cast<Stats*>(&stats))) {
    return true;
  }
  if (!cls_only) return false;
  // The graph check proved this residual is a same-shape int8 ADD. If the
  // table path cannot run, use the original arithmetic on the live row.
  const auto params =
      AddParams(static_cast<const tflite::OpDataAdd*>(node->user_data));
  const int8_t* x = Eval(context, node->inputs->data[0])->data.int8;
  const int8_t* y = Eval(context, node->inputs->data[1])->data.int8;
  int8_t* out = Eval(context, node->outputs->data[0])->data.int8;
  int32_t sum = 0;
  for (int i = 0; i < c.depth; ++i) {
    out[i] = Add(x[i], y[i], params);
    sum += out[i];
  }
  stats.Row(0, out, sum);
  return true;
}

// RSQRT of v2. False when the original kernel must run: no table set, or a
// value below the zero point, which it reports as an error.
bool RunRsqrt(TfLiteContext* context, const Chain& c, int chain) {
  if (chain >= kMaxTableChains) return false;
  const Entry& e = g_entries[c.entry[kRsqrtV2]];
  const auto& d = *static_cast<const RsqrtOpData*>(e.node->user_data);
  const int8_t* v2 = Eval(context, e.in0)->data.int8;
  int8_t* rs = Eval(context, e.out)->data.int8;
  ChainTables& t = g_tables[chain];
  for (int r = 0; r < c.rows; ++r) {
    const int v = v2[r];
    if (!t.rs_ready[v + 128]) {
      if (v < d.input_offset) return false;
      t.rs[v + 128] = Rsqrt(d, v);
      t.rs_ready[v + 128] = true;
    }
    rs[r] = t.rs[v + 128];
  }
  return true;
}

// Whether the output can be computed at kAddOut, straight into its tensor.
// That reads x, m and rs after their planned last use, so the ops from
// kMulGamma to kAddOut must be adjacent (the skipped ones write nothing). The
// output may start exactly at x (each element is read before it is written)
// or miss it entirely; rs and m are copied into g_row_order first.
bool CanDefer(TfLiteContext* context, const Chain& c, int chain) {
  if (chain >= kMaxTableChains) return false;
  for (int r = kMulGamma; r < kAddOut; ++r) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(g_entries[c.entry[r]].node);
    const uintptr_t b = reinterpret_cast<uintptr_t>(g_entries[c.entry[r + 1]].node);
    if (b - a != sizeof(tflite::NodeAndRegistration)) return false;
  }
  const int8_t* x = Eval(context, g_entries[c.entry[kMulX]].in0)->data.int8;
  const int8_t* y = Eval(context, g_entries[c.entry[kAddOut]].out)->data.int8;
  const uintptr_t xa = reinterpret_cast<uintptr_t>(x), ya = reinterpret_cast<uintptr_t>(y);
  const uintptr_t n = static_cast<uintptr_t>(c.rows) * c.depth;
  return xa == ya || xa + n <= ya || ya + n <= xa;
}

// The five ops from kMulGamma to kAddOut: constants, parameters, and how each
// table row is filled.
struct OutputOps {
  const int8_t* gamma;
  const int8_t* beta;
  int depth;
  MulQ q_s, q_a, q_b;
  AddQ q_c, q_y;

  OutputOps(TfLiteContext* context, const Chain& c);
  // The MUL tables, on the NPU when it takes them, and the rows of c.
  void ReadyConstantTables(ChainTables& t) const;
  const int8_t* RowS(ChainTables& t, int rs) const {
    const MulQ q = q_s;
    return Row(t.s, rs, [q](int32_t k, int32_t v) { return MulS(k, v, q); });
  }
  const int8_t* RowB(ChainTables& t, int m) const {
    const MulQ q = q_b;
    return Row(t.b, m, [q](int32_t k, int32_t v) { return MulS(k, v, q); });
  }
  void ReadyA(ChainTables& t, int lo, int hi) const {
    const MulQ q = q_a;
    ReadyRows(t.a, lo, hi, [&t, q](int s) {
      Fill(t.a, s, [q](int32_t k, int32_t v) { return MulS(v, k, q); });
    });
  }
  void ReadyC(ChainTables& t, int lo, int hi) const {
    const AddQ& q = q_c;
    ReadyRows(t.c, lo, hi, [&t, &q](int key) {
      FillRowAddQ<kSubKeyFirst>(t.c, key, q, [q](int32_t k, int32_t v) {
        return AddSubS<-1>(k, v, q);
      });
    });
  }
  void ReadyY(ChainTables& t, int lo, int hi) const {
    const AddQ& q = q_y;
    ReadyRows(t.y, lo, hi, [&t, &q](int key) {
      FillRowAddQ<kAddKeySecond>(t.y, key, q, [q](int32_t k, int32_t v) {
        return AddSubS<+1>(v, k, q);
      });
    });
  }
};

OutputOps::OutputOps(TfLiteContext* context, const Chain& c) {
  const Entry& eg = g_entries[c.entry[kMulGamma]];
  const Entry& ex = g_entries[c.entry[kMulX]];
  const Entry& em = g_entries[c.entry[kMulM]];
  const Entry& eb = g_entries[c.entry[kSubBeta]];
  const Entry& eo = g_entries[c.entry[kAddOut]];
  gamma = Eval(context, eg.in1)->data.int8;
  beta = Eval(context, eb.in0)->data.int8;
  depth = c.depth;
  q_s = MakeMulQ(
      MulParams(static_cast<const tflite::OpDataMul*>(eg.node->user_data)));
  q_a = MakeMulQ(
      MulParams(static_cast<const tflite::OpDataMul*>(ex.node->user_data)));
  q_b = MakeMulQ(
      MulParams(static_cast<const tflite::OpDataMul*>(em.node->user_data)));
  q_c = MakeAddQ(
      SubParams(static_cast<const tflite::OpDataSub*>(eb.node->user_data)));
  q_y = MakeAddQ(
      AddParams(static_cast<const tflite::OpDataAdd*>(eo.node->user_data)));
}

void OutputOps::ReadyConstantTables(ChainTables& t) const {
  if (!t.mul_tried) {
    t.mul_tried = true;
    t.gamma_lo = *std::min_element(gamma, gamma + depth);
    t.gamma_hi = *std::max_element(gamma, gamma + depth);
    t.beta_lo = *std::min_element(beta, beta + depth);
    t.beta_hi = *std::max_element(beta, beta + depth);
    FillMulTable(t.s, q_s.in1, q_s.in2, q_s);
    FillMulTable(t.b, q_b.in1, q_b.in2, q_b);
    FillMulTable(t.a, q_a.in2, q_a.in1, q_a);  // key is MUL's second input
  }
  ReadyC(t, t.beta_lo, t.beta_hi);
}

TfLiteStatus RunOutput(TfLiteContext* context, const Chain& c, int chain,
                       int8_t* y_out) {
  const OutputOps ops(context, c);
  const int8_t* const gamma = ops.gamma;
  const int8_t* const beta = ops.beta;
  const int8_t* rs = Eval(context, g_entries[c.entry[kMulGamma]].in0)->data.int8;
  const int8_t* x = Eval(context, g_entries[c.entry[kMulX]].in0)->data.int8;
  const int8_t* m = Eval(context, g_entries[c.entry[kMulM]].in0)->data.int8;
  const int depth = c.depth;
  if (chain >= kMaxTableChains) {
    for (int r = 0; r < c.rows; ++r) {
      const int8_t* row = x + r * depth;
      int8_t* out = y_out + r * depth;
      const int32_t rs_r = rs[r], m_r = m[r];
      for (int j = 0; j < depth; ++j) {
        const int8_t s = MulS(rs_r, gamma[j], ops.q_s);
        const int8_t a = MulS(row[j], s, ops.q_a);
        const int8_t b = MulS(m_r, s, ops.q_b);
        const int8_t cc = AddSubS<-1>(beta[j], b, ops.q_c);
        out[j] = AddSubS<+1>(a, cc, ops.q_y);
      }
    }
    return kTfLiteOk;
  }
  // Same five ops, each through its table (see ChainTables).
  ChainTables& t = g_tables[chain];
  ops.ReadyConstantTables(t);
  // The unused columns of the last word get valid values too.
  const int words = (depth + 3) / 4;
  std::memset(&g_gamma_w[words - 1], gamma[0], 4);
  std::memset(&g_beta_w[words - 1], beta[0], 4);
  std::memcpy(g_gamma_w, gamma, depth);
  std::memcpy(g_beta_w, beta, depth);
  for (int k = 0; k < words; ++k) {
    g_gamma_w[k] ^= kFlip;
    g_beta_w[k] ^= kFlip;
  }
  // The tables, indexed by (key + 128) << 8 | (x + 128).
  const auto* const av = reinterpret_cast<const uint8_t*>(&t.a.v[0][0]);
  const auto* const yv = reinterpret_cast<const uint8_t*>(&t.y.v[0][0]);
  const auto* const cv = reinterpret_cast<const uint8_t*>(&t.c.v[0][0]);
  // Looks up two columns, whose positions are the halves of p.
  const auto two = [](const uint8_t* table, uint32_t p)
      __attribute__((always_inline)) {
    return static_cast<uint32_t>(table[p & 0xffffu]) |
           static_cast<uint32_t>(table[p >> 16]) << 16;
  };
  const auto output_word = [&](const ColRows& col, uint32_t v)
      __attribute__((always_inline)) {
    const uint32_t a02 = two(av, col.a02 ^ (v & kEven));
    const uint32_t a13 = two(av, col.a13 ^ ((v >> 8) & kEven));
    const uint32_t y02 = two(yv, col.y02 ^ a02);
    const uint32_t y13 = two(yv, col.y13 ^ a13);
    return y02 | y13 << 8;
  };
  // Pass 1 depends only on the row's (rs, m). On the model about two thirds
  // of the rows repeat an earlier pair, so visit rows sorted by that pair
  // and redo pass 1 only when it changes; s depends on rs alone, so its part
  // is redone only when rs changes. Rows are independent outputs.
  const int rows = c.rows;
  for (int i = 0; i < rows; ++i) {
    const uint16_t key = static_cast<uint16_t>(((rs[i] + 128) << 8) | (m[i] + 128));
    g_row_order[i] = static_cast<uint32_t>(key) << 16 | static_cast<uint32_t>(i);
  }
  std::sort(g_row_order, g_row_order + rows);
  uint32_t last_key = ~0u;
  int s_lo = 0, s_hi = 0;
  for (int i = 0; i < rows; ++i) {
    const int r = static_cast<int>(g_row_order[i] & 0xffffu);
    const uint32_t key = g_row_order[i] >> 16;
    const int8_t* row = x + r * depth;
    int8_t* out = y_out + r * depth;
    if (key != last_key) {
      const int32_t rs_r = static_cast<int32_t>(key >> 8) - 128;
      const int32_t m_r = static_cast<int32_t>(key & 0xff) - 128;
      // Pass 1a: s per column, and the row of a it selects.
      if ((key ^ last_key) >> 8) {
        const int8_t* const s_row = ops.RowS(t, rs_r) + 128;
        // Every table row is monotonic, so the ends of the input range give
        // the ends of the output range.
        s_lo = std::min(s_row[t.gamma_lo], s_row[t.gamma_hi]);
        s_hi = std::max(s_row[t.gamma_lo], s_row[t.gamma_hi]);
        ops.ReadyA(t, s_lo, s_hi);
        const auto* const su = reinterpret_cast<const uint8_t*>(s_row - 128);
        for (int k = 0; k < words; ++k) {
          const uint32_t g = g_gamma_w[k];
          const uint32_t v = (su[g & 0xffu] | su[(g >> 8) & 0xffu] << 8 |
                              su[(g >> 16) & 0xffu] << 16 |
                              static_cast<uint32_t>(su[g >> 24]) << 24) ^
                             kFlip;
          g_s_w[k] = v;
          g_col[k].a02 = ((v & kEven) << 8) | (kFlip & kEven);
          g_col[k].a13 = (v & ~kEven) | (kFlip & kEven);
        }
      }
      last_key = key;
      // Pass 1b: c per column, and the row of y it selects.
      const int8_t* const b_row = ops.RowB(t, m_r) + 128;
      const int b_lo = std::min(b_row[s_lo], b_row[s_hi]);
      const int b_hi = std::max(b_row[s_lo], b_row[s_hi]);
      ops.ReadyY(t, t.c.v[t.beta_lo + 128][b_hi + 128],
                 t.c.v[t.beta_hi + 128][b_lo + 128]);
      const auto* const bu = reinterpret_cast<const uint8_t*>(b_row - 128);
      for (int k = 0; k < words; ++k) {
        const uint32_t v = g_s_w[k], beta4 = g_beta_w[k];
        const uint32_t b02 = bu[v & 0xffu] | bu[(v >> 16) & 0xffu] << 16;
        const uint32_t b13 = bu[(v >> 8) & 0xffu] | bu[v >> 24] << 16;
        const uint32_t c02 = two(cv, (((beta4 & kEven) << 8) |
                                      (kFlip & kEven)) ^ b02);
        const uint32_t c13 = two(cv, ((beta4 & ~kEven) |
                                      (kFlip & kEven)) ^ b13);
        g_col[k].y02 = (c02 << 8) ^ kFlip;
        g_col[k].y13 = (c13 << 8) ^ kFlip;
      }
    }
    // Pass 2: two lookups per element, no checks.
    int j = 0;
    if (((reinterpret_cast<uintptr_t>(row) | reinterpret_cast<uintptr_t>(out)) &
         3u) == 0) {
      const ColRows* col = g_col;
      const ColRows* const end = g_col + depth / 4;
      const Word* xw = reinterpret_cast<const Word*>(row);
      Word* ow = reinterpret_cast<Word*>(out);
      // Adjacent rows with the same (rs, m) use the same column indices.
      // Read those indices once for both rows. Depth aligned to a word
      // also guarantees the second row is aligned and has no byte tail.
      if ((depth & 3) == 0 && i + 1 < rows &&
          (g_row_order[i + 1] >> 16) == key) {
        const int next = static_cast<int>(g_row_order[++i] & 0xffffu);
        const auto* next_x = reinterpret_cast<const Word*>(x + next * depth);
        auto* next_y = reinterpret_cast<Word*>(y_out + next * depth);
        for (; col != end; ++col) {
          const ColRows indices = *col;
          const uint32_t y0 = output_word(indices, *xw++);
          const uint32_t y1 = output_word(indices, *next_x++);
          *ow++ = y0;
          *next_y++ = y1;
        }
        continue;
      }
      for (; col != end; ++col) *ow++ = output_word(*col, *xw++);
      j = depth & ~3;
    }
    for (; j < depth; ++j) {
      const ColRows& col = g_col[j / 4];
      const int shift = (j & 2) * 8;
      const uint32_t a_at = ((j & 1) ? col.a13 : col.a02) >> shift & 0xffffu;
      const uint32_t y_at = ((j & 1) ? col.y13 : col.y02) >> shift & 0xffffu;
      out[j] = static_cast<int8_t>(
          yv[y_at ^ av[a_at ^ static_cast<uint8_t>(row[j])]]);
    }
  }
  return kTfLiteOk;
}

TfLiteStatus Invoke(Kind kind, TfLiteContext* context, TfLiteNode* node) {
  if (!g_resolved) Resolve(context);
  Entry* e = Find(node);
  if (kind == kAdd && e != nullptr && e->chain < 0 && e->feeds >= 0) {
    g_stats_chain = -1;
    if (g_enabled && RunAddWithStats(context, node, e->feeds)) {
      g_stats_chain = e->feeds;
      return kTfLiteOk;
    }
  }
  if (e == nullptr || e->chain < 0) {
    return g_original[kind].invoke(context, node);
  }
  if (!g_enabled) {
    // Chains are still matched so a host test can compare both paths.
    const TfLiteStatus status = g_original[kind].invoke(context, node);
    if (g_trace != nullptr && e->role == kAddOut && status == kTfLiteOk) {
      const Chain& c = g_chains[e->chain];
      g_trace(e->chain, Eval(context, e->out)->data.int8, c.rows * c.depth);
    }
    return status;
  }
  const bool cls_only = ClsOnlyChain(context, e->chain);
  const Chain& c = !cls_only ? g_chains[e->chain]
                            : e->chain == g_cls_chain ? g_cls_row
                                                       : g_cls_attention_row;
  // Each role must follow the previous one of the same chain.
  const bool starts = e->role == kMeanX;
  if (!starts && (g_active_chain != e->chain || g_stage != e->role - 1)) {
    return kTfLiteError;
  }
  g_active_chain = e->chain;
  g_stage = e->role;
  switch (e->role) {
    case kMeanX:
      if (g_stats_chain != e->chain) RunStats(context, c, e->chain);
      g_stats_chain = -1;
      std::memcpy(Eval(context, e->out)->data.int8, g_m, c.rows);
      return kTfLiteOk;
    case kAddEps: {
      int8_t* v2 = Eval(context, e->out)->data.int8;
      std::memcpy(v2, g_v2, c.rows);
      return kTfLiteOk;
    }
    case kRsqrtV2:
      if (RunRsqrt(context, c, e->chain)) return kTfLiteOk;
      if (cls_only) return kTfLiteError;
      return g_original[kind].invoke(context, node);
    case kMulGamma:
      g_deferred = CanDefer(context, c, e->chain);
      return g_deferred ? kTfLiteOk : RunOutput(context, c, e->chain, g_y);
    case kAddOut: {
      int8_t* y = Eval(context, e->out)->data.int8;
      if (g_deferred) {
        const TfLiteStatus status = RunOutput(context, c, e->chain, y);
        if (status != kTfLiteOk) return status;
      } else {
        std::memcpy(y, g_y, static_cast<size_t>(c.rows) * c.depth);
      }
      if (g_trace != nullptr) g_trace(e->chain, y, c.rows * c.depth);
      g_active_chain = -1;
      g_stage = -1;
      return kTfLiteOk;
    }
    default:
      return kTfLiteOk;  // kSqDiff, kMeanD, kMulX, kMulM, kSubBeta
  }
}

// Fills every table of the chain that ends at entry `last`, and of the ADD
// that feeds it. They depend only on constants and quantization parameters,
// all known by now. A chain is numbered here as Resolve will number it; if the
// numbers ever differed, ClaimTables would clear the set and inference would
// fill it on first use.
void PrepareTables(TfLiteContext* context, int last) {
  for (int i = 0; i < last; ++i) {
    Chain c;
    if (g_entries[i].kind != kMean || !MatchChain(context, i, &c) ||
        c.entry[kAddOut] != last) {
      continue;
    }
    const int chain = g_prepared_chains++;
    if (chain >= kMaxTableChains) return;
    const Entry& first = g_entries[c.entry[kMeanX]];
    ClaimTables(chain, first.node);
    ChainTables& t = g_tables[chain];

    const Stats stats(context, c, chain);
    for (int mean = -128; mean < 128; ++mean) {
      if (!t.sd.ready[mean + 128]) stats.FillSquares(mean);
    }
    const auto& rsqrt = *static_cast<const RsqrtOpData*>(
        g_entries[c.entry[kRsqrtV2]].node->user_data);
    for (int v = std::max<int>(rsqrt.input_offset, -128); v < 128; ++v) {
      t.rs[v + 128] = Rsqrt(rsqrt, v);
      t.rs_ready[v + 128] = true;
    }
    const OutputOps ops(context, c);
    ops.ReadyConstantTables(t);
    ops.ReadyY(t, -128, 127);

    const int producer = ProducerOf(first.in0);
    if (producer >= 0 && g_entries[producer].kind == kAdd) {
      PrepareAddTable(context, g_entries[producer].node);
    }
    return;
  }
}

TfLiteStatus Prepare(Kind kind, TfLiteContext* context, TfLiteNode* node) {
  const TfLiteStatus status = g_original[kind].prepare(context, node);
  if (status != kTfLiteOk) return status;
  // A new interpreter (or a repeated AllocateTensors) starts a new plan.
  bool seen = false;
  for (int i = 0; i < g_entry_count; ++i) seen |= g_entries[i].node == node;
  if (g_resolved || seen) {
    g_entry_count = 0;
    g_resolved = false;
    // New plan: op parameters may differ even at the same node addresses.
    for (int i = 0; i < kMaxTableChains; ++i) g_table_owner[i] = nullptr;
    g_prepared_chains = 0;
  }
  g_cursor = 0;
  g_stats_chain = -1;
  g_active_chain = -1;
  g_stage = -1;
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
  e.feeds = -1;
  if (kind == kAdd && g_enabled) PrepareTables(context, g_entry_count - 1);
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

TfLiteRegistration WrapLayerNormMean(const TfLiteRegistration& original) {
  return Wrap<kMean>(original);
}
TfLiteRegistration WrapLayerNormSquaredDifference(
    const TfLiteRegistration& original) {
  return Wrap<kSquaredDifference>(original);
}
TfLiteRegistration WrapLayerNormAdd(const TfLiteRegistration& original) {
  return Wrap<kAdd>(original);
}
TfLiteRegistration WrapLayerNormRsqrt(const TfLiteRegistration& original) {
  return Wrap<kRsqrt>(original);
}
TfLiteRegistration WrapLayerNormMul(const TfLiteRegistration& original) {
  return Wrap<kMul>(original);
}
TfLiteRegistration WrapLayerNormSub(const TfLiteRegistration& original) {
  return Wrap<kSub>(original);
}

long LayerNormTableCheck(long* entries) {
  long bad = 0, n = 0;
  for (int c = 0; c < kMaxTableChains; ++c) {
    ChainTables& ct = g_tables[c];
    if (ct.means_ready) {
      for (const FastMean* f : {&ct.mean_x, &ct.mean_d}) {
        for (int sum = -128 * f->count; sum <= 127 * f->count; ++sum) {
          bad += MeanOfRow(*f, sum) != MeanOfRow(&f->d, sum, f->count);
          ++n;
        }
      }
    }
    for (Table* t : {&ct.sd, &ct.s, &ct.b, &ct.c, &ct.a, &ct.y}) {
      if (t->kind == 0) continue;
      for (int k = -128; k < 128; ++k) {
        if (!t->ready[k + 128]) continue;
        for (int x = -128; x < 128; ++x) {
          int8_t want;
          if (t->kind == kSubKeyFirst) want = AddSubS<-1>(k, x, t->q);
          else if (t->kind == kAddKeySecond) want = AddSubS<+1>(x, k, t->q);
          else if (t->kind == kMulNpu) want = MulS(k, x, t->mul);
          else want = SquaredDifferenceS(x, k, t->q);
          bad += t->v[k + 128][x + 128] != want;
          ++n;
        }
      }
    }
  }
  if (entries != nullptr) *entries = n;
  return bad;
}

bool ClsOnlyFullyConnected(TfLiteContext* context, int output_tensor) {
  const ClsTail& tail = GetClsTail();
  if (!g_enabled || output_tensor < 0 ||
      (output_tensor != tail.expand && output_tensor != tail.project)) {
    return false;
  }
  if (!g_resolved) Resolve(context);
  return g_cls_chain >= 0;
}

bool ClsAttentionTailReady(TfLiteContext* context) {
  if (!g_enabled) return false;
  if (!g_resolved) Resolve(context);
  return g_cls_chain >= 0 && g_cls_attention_chain >= 0;
}

void SetLayerNormFusionEnabled(bool enabled) {
  g_enabled = enabled;
  g_resolved = false;
}

int LayerNormFusedChainCount() { return g_chain_count; }

void SetLayerNormTrace(LayerNormTraceFn fn) { g_trace = fn; }

}  // namespace aaml
