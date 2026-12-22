#include "add_table.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "requant_thresholds.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

namespace aaml {
namespace {

TfLiteRegistration g_original;
bool g_enabled = true;

// Everything in OpDataAdd that the int8 kernel reads.
struct Key {
  int32_t v[11];
};

Key MakeKey(const tflite::OpDataAdd& d) {
  Key k = {{d.input1_shift, d.input2_shift, d.output_activation_min,
            d.output_activation_max, d.input1_multiplier, d.input2_multiplier,
            d.output_multiplier, d.output_shift, d.left_shift, d.input1_offset,
            d.input2_offset}};
  return k;
}

bool SameKey(const Key& a, const Key& b, int32_t out_a, int32_t out_b) {
  return out_a == out_b && memcmp(a.v, b.v, sizeof(a.v)) == 0;
}

// Same fields, same order as EvalAddQuantized (kernels/add.cc).
tflite::ArithmeticParams MakeParams(const tflite::OpDataAdd& d) {
  tflite::ArithmeticParams p;
  p.left_shift = d.left_shift;
  p.input1_offset = d.input1_offset;
  p.input1_multiplier = d.input1_multiplier;
  p.input1_shift = d.input1_shift;
  p.input2_offset = d.input2_offset;
  p.input2_multiplier = d.input2_multiplier;
  p.input2_shift = d.input2_shift;
  p.output_offset = d.output_offset;
  p.output_multiplier = d.output_multiplier;
  p.output_shift = d.output_shift;
  tflite::SetActivationParams(d.output_activation_min, d.output_activation_max,
                              &p);
  return p;
}

// Pieces of reference_integer_ops::AddFunc, same calls in the same order.
int32_t Scaled(int32_t q, int32_t offset, int left_shift, int32_t multiplier,
               int shift) {
  const int32_t val = offset + q;
  const int32_t shifted = val * (1 << left_shift);
  return tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
      shifted, multiplier, shift);
}

int32_t Out(int32_t raw_sum, const tflite::ArithmeticParams& p) {
  const int32_t raw_output =
      tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          raw_sum, p.output_multiplier, p.output_shift) +
      p.output_offset;
  return std::min(p.quantized_activation_max,
                  std::max(p.quantized_activation_min, raw_output));
}

struct Slot {
  const void* owner;
  Key key;
  int32_t output_offset;
  int32_t lo, hi;  // output range after clamp
  int32_t s1[256], s2[256];
  // thr[v + 128]: smallest raw_sum whose output is >= v, for v in (lo, hi].
  // INT32_MIN for lo and INT32_MAX for hi + 1, so a search stops there.
  int32_t thr[257];
  int8_t t[256][256];
};

typedef uint32_t __attribute__((__may_alias__)) Word;

constexpr int kMaxSlots = 48;
Slot g_slots[kMaxSlots];
int g_used;

__attribute__((noinline)) void FillRow(Slot* s, int i) {
  const int32_t a = s->s1[i];
  const int32_t* s2 = s->s2;
  FillByThresholds<false>(
      s->thr, s->lo, [a, s2](int j) { return a + s2[j]; }, s->t[i]);
}

void Build(Slot* s, const tflite::OpDataAdd& d) {
  const tflite::ArithmeticParams p = MakeParams(d);
  s->key = MakeKey(d);
  s->output_offset = d.output_offset;
  s->lo = std::max<int32_t>(p.quantized_activation_min, -128);
  s->hi = std::min<int32_t>(p.quantized_activation_max, 127);
  int64_t min1 = INT64_MAX, max1 = INT64_MIN, min2 = INT64_MAX,
          max2 = INT64_MIN;
  for (int q = -128; q < 128; ++q) {
    const int32_t a = Scaled(q, p.input1_offset, p.left_shift,
                             p.input1_multiplier, p.input1_shift);
    const int32_t b = Scaled(q, p.input2_offset, p.left_shift,
                             p.input2_multiplier, p.input2_shift);
    s->s1[q + 128] = a;
    s->s2[q + 128] = b;
    min1 = std::min<int64_t>(min1, a);
    max1 = std::max<int64_t>(max1, a);
    min2 = std::min<int64_t>(min2, b);
    max2 = std::max<int64_t>(max2, b);
  }
  // Only sums in [min_sum, max_sum] ever occur.
  const int64_t min_sum = min1 + min2, max_sum = max1 + max2;
  int64_t thr[257];
  BuildThresholds([&p](int32_t raw) { return Out(raw, p); }, s->lo, s->hi,
                  min_sum, max_sum, thr);
  for (int v = s->lo + 1; v <= s->hi; ++v) {
    s->thr[v + 128] =
        static_cast<int32_t>(std::min<int64_t>(thr[v + 128], INT32_MAX));
  }
  s->thr[s->lo + 128] = INT32_MIN;
  s->thr[s->hi + 1 + 128] = INT32_MAX;
  for (int i = 0; i < 256; ++i) FillRow(s, i);
}

Slot* Find(const void* owner, const tflite::OpDataAdd& d) {
  const Key key = MakeKey(d);
  for (int i = 0; i < g_used; ++i) {
    Slot* s = &g_slots[i];
    if (s->owner != owner) continue;
    if (!SameKey(s->key, key, s->output_offset, d.output_offset)) Build(s, d);
    return s;
  }
  if (g_used == kMaxSlots) return nullptr;
  Slot* s = &g_slots[g_used++];
  s->owner = owner;
  Build(s, d);
  return s;
}

// Element count of the shape with leading 1s dropped, if those dims are a
// suffix of out's; -1 otherwise.
int SuffixSize(const tflite::RuntimeShape& in, const tflite::RuntimeShape& out) {
  int first = 0;
  while (first < in.DimensionsCount() && in.Dims(first) == 1) ++first;
  const int n = in.DimensionsCount() - first;
  if (n > out.DimensionsCount()) return -1;
  int size = 1;
  for (int k = 0; k < n; ++k) {
    const int d = in.Dims(first + k);
    if (d != out.Dims(out.DimensionsCount() - n + k)) return -1;
    size *= d;
  }
  return size;
}

// One int8 ADD this file handles: tensors, sizes and its table.
struct Op {
  const int8_t* x;
  const int8_t* y;
  int8_t* o;
  int n, n1, n2;  // elements of the output, and of each input (it repeats)
  Slot* s;
};

// Data pointers may still be null when called from Prepare.
bool Setup(TfLiteContext* context, TfLiteNode* node, Op* op) {
  if (!g_enabled) return false;
  const TfLiteEvalTensor* in1 =
      tflite::micro::GetEvalInput(context, node, tflite::kAddInputTensor1);
  const TfLiteEvalTensor* in2 =
      tflite::micro::GetEvalInput(context, node, tflite::kAddInputTensor2);
  TfLiteEvalTensor* out =
      tflite::micro::GetEvalOutput(context, node, tflite::kAddOutputTensor);
  if (out->type != kTfLiteInt8 || in1->type != kTfLiteInt8 ||
      in2->type != kTfLiteInt8 || node->user_data == nullptr) {
    return false;
  }
  const tflite::RuntimeShape out_shape = tflite::micro::GetTensorShape(out);
  op->n = out_shape.FlatSize();
  op->n1 = SuffixSize(tflite::micro::GetTensorShape(in1), out_shape);
  op->n2 = SuffixSize(tflite::micro::GetTensorShape(in2), out_shape);
  if (op->n1 <= 0 || op->n2 <= 0 || op->n % op->n1 != 0 ||
      op->n % op->n2 != 0) {
    return false;
  }
  op->s = Find(node, *static_cast<const tflite::OpDataAdd*>(node->user_data));
  op->x = in1->data.int8;
  op->y = in2->data.int8;
  op->o = out->data.int8;
  return op->s != nullptr;
}

bool WordAligned(const Op& op) {
  return ((reinterpret_cast<uintptr_t>(op.x) |
           reinterpret_cast<uintptr_t>(op.y) |
           reinterpret_cast<uintptr_t>(op.o)) & 3u) == 0;
}

// o = t[x][y] for n elements, n a multiple of 4, all pointers 4-byte aligned.
// With kSum (n <= 512) returns the sum of the outputs, else 0.
//
// Four elements per step (little-endian). The table index is
// (x + 128) << 8 | (y + 128); flipping each byte's top bit adds 128, and each
// of p02, p13 holds two indices. The sum adds output + 128 in two 16-bit
// lanes, which hold 256 values of at most 255.
template <bool kSum>
inline int32_t AddWords(const int8_t* t, const int8_t* x, const int8_t* y,
                        int8_t* o, int n) {
  constexpr uint32_t kEven = 0x00ff00ffu, kFlip = 0x80808080u;
  const auto* tu = reinterpret_cast<const uint8_t*>(t);
  const Word* xw = reinterpret_cast<const Word*>(x);
  const Word* yw = reinterpret_cast<const Word*>(y);
  Word* ow = reinterpret_cast<Word*>(o);
  Word* const end = ow + n / 4;
  uint32_t lanes = 0;
  while (ow != end) {
    const uint32_t a = *xw++ ^ kFlip, b = *yw++ ^ kFlip;
    const uint32_t p02 = ((a & kEven) << 8) | (b & kEven);
    const uint32_t p13 = (a & ~kEven) | ((b >> 8) & kEven);
    const uint32_t v0 = tu[p02 & 0xffffu], v1 = tu[p13 & 0xffffu];
    const uint32_t v2 = tu[p02 >> 16], v3 = tu[p13 >> 16];
    const uint32_t v02 = v0 | (v2 << 16), v13 = v1 | (v3 << 16);
    *ow++ = v02 | (v13 << 8);
    if (kSum) {
      lanes += v02 ^ (kFlip & kEven);
      lanes += v13 ^ (kFlip & kEven);
    }
  }
  if (!kSum) return 0;
  return static_cast<int32_t>((lanes & 0xffffu) + (lanes >> 16)) - 128 * n;
}

TfLiteStatus Invoke(TfLiteContext* context, TfLiteNode* node) {
  Op op;
  if (!Setup(context, node, &op)) return g_original.invoke(context, node);
  const Slot* const s = op.s;
  const int8_t* const x = op.x;
  const int8_t* const y = op.y;
  int8_t* const o = op.o;
  const int n = op.n, n1 = op.n1, n2 = op.n2;
  if (n1 == n && n2 == n) {
    const int8_t* const t = &s->t[0][0];
    int k = 0;
    if (WordAligned(op)) {
      k = n & ~3;
      AddWords<false>(t, x, y, o, k);
    }
    for (; k < n; ++k) o[k] = t[(x[k] + 128) * 256 + y[k] + 128];
    return kTfLiteOk;
  }
  int j1 = 0, j2 = 0;
  for (int i = 0; i < n; ++i) {
    o[i] = s->t[x[j1] + 128][y[j2] + 128];
    if (++j1 == n1) j1 = 0;
    if (++j2 == n2) j2 = 0;
  }
  return kTfLiteOk;
}

}  // namespace

TfLiteRegistration WrapTableAdd(const TfLiteRegistration& original) {
  g_original = original;
  TfLiteRegistration r = original;
  r.invoke = Invoke;
  return r;
}

void PrepareAddTable(TfLiteContext* context, TfLiteNode* node) {
  Op op;
  Setup(context, node, &op);
}

bool AddTableByRows(TfLiteContext* context, TfLiteNode* node, int depth,
                    bool first_row_only,
                    AddRowFn fn, void* arg) {
  Op op;
  if (depth <= 0 || depth > 512 || depth % 4 != 0 ||
      !Setup(context, node, &op) || op.n1 != op.n || op.n2 != op.n ||
      op.n % depth != 0 || !WordAligned(op)) {
    return false;
  }
  const int rows = first_row_only ? 1 : op.n / depth;
  for (int r = 0; r < rows; ++r) {
    const int at = r * depth;
    const int32_t sum = AddWords<true>(&op.s->t[0][0], op.x + at, op.y + at,
                                       op.o + at, depth);
    fn(arg, r, op.o + at, sum);
  }
  return true;
}

void SetAddTableEnabled(bool enabled) { g_enabled = enabled; }

int AddTableNodeCount() { return g_used; }

long AddTableExhaustiveCheck() {
  long bad = 0;
  for (int i = 0; i < g_used; ++i) {
    Slot& s = g_slots[i];
    tflite::OpDataAdd d = {};
    d.input1_shift = s.key.v[0];
    d.input2_shift = s.key.v[1];
    d.output_activation_min = s.key.v[2];
    d.output_activation_max = s.key.v[3];
    d.input1_multiplier = s.key.v[4];
    d.input2_multiplier = s.key.v[5];
    d.output_multiplier = s.key.v[6];
    d.output_shift = s.key.v[7];
    d.left_shift = s.key.v[8];
    d.input1_offset = s.key.v[9];
    d.input2_offset = s.key.v[10];
    d.output_offset = s.output_offset;
    const tflite::ArithmeticParams p = MakeParams(d);
    for (int a = -128; a < 128; ++a) {
      const int8_t* row = s.t[a + 128];
      for (int b = -128; b < 128; ++b) {
        const int8_t want = tflite::reference_integer_ops::AddFunc(
            static_cast<int8_t>(a), static_cast<int8_t>(b), p);
        bad += row[b + 128] != want;
      }
    }
  }
  return bad;
}

}  // namespace aaml
