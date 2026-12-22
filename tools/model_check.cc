// Host check for the fused kernels (layernorm_fusion, attention_fusion,
// add_table, transpose_fast).
//
// Runs the real model on the host twice per input: once with every fused
// path off (original TFLM kernels), once with them on. Compares, byte for
// byte, every LayerNorm output (17), every SOFTMAX output (8) and the model
// output. The NPU runs on the emulator (CFU_SOFTWARE_DEFINED).
//
//   model_check MODEL.tflite [RANDOM_CASES]
//
// Cases: the public test inputs, then RANDOM_CASES inputs with random token
// ids and a random valid length in the attention mask.
// Environment:
//   FUSED_FIRST=1   run the fused pass before the original one in each case
//                   (on the board the first Invoke is the fused one)
//   NO_SOFTMAX_TRACE=1  compare only LayerNorm and model outputs, letting the
//                   fused softmax skip rows that no op reads, as on the board
//   ARENA_FILL=0xNN fill the tensor arena with this byte before allocation
//                   (unset: left uninitialized, useful under valgrind)
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

#include "add_table.h"
#include "attention_fusion.h"
#include "layernorm_fusion.h"
#include "model_io.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#include "transpose_fast.h"
#include "transpose_view.h"

namespace {

constexpr int kLayerNorms = 17;
constexpr int kSoftmaxes = 8;
const bool g_trace_softmax = getenv("NO_SOFTMAX_TRACE") == nullptr;
constexpr size_t kArenaSize = 16 * 1024 * 1024;

typedef std::vector<std::vector<int8_t>> Traces;
Traces g_ln, g_sm;

void TraceLayerNorm(int i, const int8_t* y, int n) {
  if (static_cast<int>(g_ln.size()) <= i) g_ln.resize(i + 1);
  g_ln[i].assign(y, y + n);
}

void TraceSoftmax(int i, const int8_t* y, int n) {
  if (static_cast<int>(g_sm.size()) <= i) g_sm.resize(i + 1);
  g_sm[i].assign(y, y + n);
}

struct Run {
  Traces ln, sm;
  std::vector<uint8_t> out;
};

bool Invoke(tflite::MicroInterpreter* interp, bool fused, Run* run) {
  aaml::SetLayerNormFusionEnabled(fused);
  aaml::SetAttentionFusionEnabled(fused);
  aaml::SetAddTableEnabled(fused);
  aaml::SetTransposeFastEnabled(fused);
  aaml::SetTransposeViewsEnabled(fused);
  aaml::SetSoftmaxTrace(g_trace_softmax ? TraceSoftmax : nullptr);
  g_ln.clear();
  g_sm.clear();
  if (interp->Invoke() != kTfLiteOk) return false;
  TfLiteTensor* out = interp->output(0);
  run->ln = g_ln;
  run->sm = g_sm;
  run->out.assign(out->data.uint8, out->data.uint8 + out->bytes);
  return true;
}

// Number of traces that differ; adds differing bytes to *bad_bytes.
int Compare(const Traces& ref, const Traces& got, long* bad_bytes) {
  int bad = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (i < got.size() && got[i] == ref[i]) continue;
    ++bad;
    if (i >= got.size() || got[i].size() != ref[i].size()) continue;
    for (size_t j = 0; j < ref[i].size(); ++j) *bad_bytes += got[i][j] != ref[i][j];
  }
  return bad + static_cast<int>(got.size() > ref.size() ? got.size() - ref.size() : 0);
}

void RandomizeInputs(std::mt19937* rng, TfLiteTensor* in0, TfLiteTensor* in1) {
  for (TfLiteTensor* t : {in0, in1}) {
    if (t->type != kTfLiteInt32) continue;
    int32_t* d = t->data.i32;
    const int n = static_cast<int>(t->bytes / 4);
    int maxv = 0;
    for (int i = 0; i < n; ++i) maxv = d[i] > maxv ? d[i] : maxv;
    if (maxv <= 1) {  // attention mask: random valid length
      const int len = 1 + static_cast<int>((*rng)() % n);
      for (int i = 0; i < n; ++i) d[i] = i < len;
    } else {  // token ids
      for (int i = 0; i < n; ++i) d[i] = static_cast<int32_t>((*rng)() % 30522);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s MODEL.tflite [RANDOM_CASES]\n", argv[0]);
    return 2;
  }
  const int random_cases = argc > 2 ? atoi(argv[2]) : 0;
  const bool fused_first = getenv("FUSED_FIRST") != nullptr;

  std::ifstream f(argv[1], std::ios::binary);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
  if (raw.empty()) {
    fprintf(stderr, "cannot read %s\n", argv[1]);
    return 2;
  }
  void* model_buf = aligned_alloc(16, (raw.size() + 15) & ~size_t(15));
  memcpy(model_buf, raw.data(), raw.size());
  const tflite::Model* model = tflite::GetModel(model_buf);

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  uint8_t* arena = static_cast<uint8_t*>(aligned_alloc(16, kArenaSize));
  if (const char* fill = getenv("ARENA_FILL")) {
    memset(arena, static_cast<int>(strtol(fill, nullptr, 0)), kArenaSize);
  }
  tflite::MicroInterpreter interp(model, resolver, arena, kArenaSize);
  if (interp.AllocateTensors() != kTfLiteOk) {
    puts("AllocateTensors failed");
    return 1;
  }
  printf("transposes planned as views: %d\n", aaml::TransposeViewCount());
  aaml::SetLayerNormTrace(TraceLayerNorm);
  TfLiteTensor* in0 = interp.input(0);
  TfLiteTensor* in1 = interp.input(1);

  std::mt19937 rng(12345);
  const int samples = static_cast<int>(model_io_sample_count());
  const int cases = samples + random_cases;
  int failures = 0;
  for (int k = 0; k < cases; ++k) {
    model_io_prepare_input(in0, k % samples);
    model_io_prepare_input(in1, k % samples);
    if (k >= samples) RandomizeInputs(&rng, in0, in1);
    const std::vector<uint8_t> save0(in0->data.uint8, in0->data.uint8 + in0->bytes);
    const std::vector<uint8_t> save1(in1->data.uint8, in1->data.uint8 + in1->bytes);

    Run ref, got;
    for (int pass = 0; pass < 2; ++pass) {
      const bool fused = (pass == 0) == fused_first;
      memcpy(in0->data.uint8, save0.data(), save0.size());
      memcpy(in1->data.uint8, save1.data(), save1.size());
      if (!Invoke(&interp, fused, fused ? &got : &ref)) {
        printf("case %d: Invoke failed (%s)\n", k, fused ? "fused" : "original");
        return 1;
      }
    }

    long ln_bytes = 0, sm_bytes = 0;
    // Both LayerNorms in the final encoder now only produce token zero.
    bool cls_only = ref.ln.size() == kLayerNorms && got.ln.size() == kLayerNorms;
    if (cls_only) {
      for (int i = kLayerNorms - 2; i < kLayerNorms; ++i) {
        const bool row_only = ref.ln[i].size() == 125 * 512 && got.ln[i].size() == 512;
        if (row_only) ref.ln[i].resize(512);
        cls_only &= row_only;
      }
    }
    if (g_trace_softmax && ref.sm.size() == kSoftmaxes &&
        got.sm.size() == kSoftmaxes) {
      auto& last = ref.sm.back();
      const bool row_only = last.size() == 8 * 125 * 125 &&
                            got.sm.back().size() == 8 * 125;
      if (row_only) {
        // Keep each head's first query row, in head order.
        for (int h = 1; h < 8; ++h) {
          memcpy(last.data() + h * 125, last.data() + h * 125 * 125, 125);
        }
        last.resize(8 * 125);
      }
      cls_only &= row_only;
    }
    const int bad_ln = Compare(ref.ln, got.ln, &ln_bytes);
    const int bad_sm = Compare(ref.sm, got.sm, &sm_bytes);
    const bool out_ok = got.out == ref.out;
    const size_t softmaxes = g_trace_softmax ? kSoftmaxes : 0;
    const bool counts_ok = ref.ln.size() == kLayerNorms && got.ln.size() == kLayerNorms &&
                           ref.sm.size() == softmaxes && got.sm.size() == softmaxes;
    printf("case %2d (%s): layernorm fused=%d bad=%d (%ld B) | softmax fused=%d bad=%d (%ld B)"
           " | output %s\n",
           k, k < samples ? "public" : "random", aaml::LayerNormFusedChainCount(), bad_ln,
           ln_bytes, aaml::AttentionFusedChainCount(), bad_sm, sm_bytes,
           out_ok ? "same" : "DIFF");
    if (!cls_only) printf("case %d: expected last encoder attention and LayerNorms to write only token zero\n", k);
    failures += bad_ln + bad_sm + !out_ok + !counts_ok + !cls_only;
  }
  printf("attention layers whose scores are not computed: %d\n",
         aaml::AttentionConstantChainCount());
  const long bad_table = aaml::AddTableExhaustiveCheck();
  printf("add tables: %d nodes, %ld of %d entries differ from TFLM AddFunc\n",
         aaml::AddTableNodeCount(), bad_table, aaml::AddTableNodeCount() * 65536);
  failures += bad_table != 0;
  long ln_entries = 0;
  const long bad_ln_table = aaml::LayerNormTableCheck(&ln_entries);
  printf("layernorm tables: %ld of %ld filled entries differ from TFLM\n",
         bad_ln_table, ln_entries);
  failures += bad_ln_table != 0 || ln_entries == 0;
  printf(failures ? "FAIL (%d)\n" : "PASS\n", failures);
  return failures ? 1 : 0;
}

// Symbols the TFLM objects expect from the firmware / test runner.
extern "C" void DebugLog(const char* s) { fputs(s, stdout); }
namespace micro_test {
bool did_test_fail = false;
}
