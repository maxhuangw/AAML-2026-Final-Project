// Generates RTL test vectors by running the real driver (npu_gemm.cc) and a
// few hand-written instruction sequences against the software emulator.
//
// Every NPU instruction the driver issues goes through software_cfu_raw()
// below, which records it and executes it on npu_emulator_op(). At each
// START that the emulator accepts, the A, B and C regions the registers
// point to are copied into a device memory image (keeping each region's
// offset inside its 4 KiB page, so bursts split the same way they would on
// the board). The emulator's result becomes the expected memory.
//
// Output (into the directory given as argv[1]):
//   vec_params.vh  `define VEC_BYTES / VEC_BASE for the testbench
//   vec_init.hex   initial memory image, one byte per line
//   vec_ops.hex    4 words per entry: kind, rs1, rs2, expected NPU_out
//                  kind = packed instruction key (funct7 << 3) | funct3,
//                  kind 8 = start of case rs1, kind 15 = end of program
//   vec_patch.hex  for each final WAIT (WAIT(0), or WAIT(1) not busy): change
//                  count, then {offset[23:0], byte}
//   vec_cases.txt  case number -> name and the STARTs it issues
// With --quick only the small cases are generated.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "npu_emulator.h"
#include "npu_gemm.h"
#include "npu_isa.h"
#include "software_cfu.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace {

constexpr uint32_t kBase = 0x60000000u;
constexpr uint32_t kImageBytes = 1u << 21;  // 2 MiB

uint32_t rng_state = 0x13579bdfu;
uint32_t Rng() {
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 17;
  rng_state ^= rng_state << 5;
  return rng_state;
}
int RandInt(int lo, int hi) { return lo + (int)(Rng() % (uint32_t)(hi - lo + 1)); }
void Fill(std::vector<int8_t>& v) {
  for (auto& x : v) x = (int8_t)RandInt(-128, 127);
}

void Fail(const char* msg) {
  fprintf(stderr, "npu_vectors: %s\n", msg);
  exit(1);
}

// ---- device image ----
std::vector<uint8_t> init_img(kImageBytes), exp_img(kImageBytes), last_img;
uint32_t cursor = 0x1000;

// A host buffer copied into the device image.
struct Region {
  uintptr_t host = 0;
  uint32_t len = 0;
  uint32_t dev = 0;  // offset into the image
};

uint32_t Place(uintptr_t host, uint32_t len) {
  // Same offset inside the 4 KiB page as on the host, plus a random gap.
  uint32_t off = (cursor & ~0xFFFu) + (uint32_t)(host & 0xFFFu);
  if (off < cursor) off += 0x1000;
  off += 0x1000u * (uint32_t)RandInt(0, 1);
  if (off + len + 0x1000 > kImageBytes) Fail("device image full");
  cursor = off + len + 64;
  return off;
}

// ---- recorded program ----
struct Entry {
  uint32_t kind;
  uintptr_t rs1, rs2;
  uint32_t out;
  int region = -1;  // SET_A/B/C: index into regions, allocated at START
};
std::vector<Entry> program;
std::vector<Region> regions;
std::vector<std::vector<std::pair<uint32_t, uint8_t>>> patches;

struct Tracked {
  uint32_t m = 0, n = 0, k = 0;
  int ra = -1, rb = -1, rc = -1, rq = -1;  // program entries of the live SET_A/B/C/QUANT
  uint32_t lda = 0, ldb = 0, ldc = 0;
  uint32_t qword = 0;  // rs2 of the live SET_QUANT
} live;

struct CaseInfo {
  std::string name;
  std::vector<std::string> starts;
};
std::vector<CaseInfo> cases;

uint32_t RowBytes(uint32_t k) { return (k + 3) & ~3u; }

// Makes sure the region behind SET entry `e` is in the image, then checks
// that its host bytes still match what the device holds.
void Bind(int e, uint32_t len, bool is_c) {
  Entry& s = program[e];
  if (s.region < 0) {
    Region r;
    r.host = s.rs1;
    r.len = len;
    r.dev = Place(r.host, len);
    memcpy(&init_img[r.dev], (const void*)r.host, len);
    memcpy(&exp_img[r.dev], (const void*)r.host, len);
    memcpy(&last_img[r.dev], (const void*)r.host, len);
    s.region = (int)regions.size();
    regions.push_back(r);
    return;
  }
  Region& r = regions[s.region];
  if (len > r.len) Fail("region grew after it was placed");
  if (!is_c && memcmp(&exp_img[r.dev], (const void*)r.host, len) != 0)
    Fail("input changed but SET was not issued again");
}

}  // namespace

// Replaces app/software_cfu.cc: record, then run on the emulator.
uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1, CfuWord rs2) {
  const uint32_t opcode = NPU_OPCODE(funct3, funct7);
  Entry e{opcode, rs1, rs2, 0};
  const int idx = (int)program.size();
  switch (opcode) {
    case NPU_OP_SET_SHAPE:
      live.m = (uint32_t)rs1;
      live.n = ((uint32_t)rs2 >> 16) & 0xFFFF;
      live.k = (uint32_t)rs2 & 0xFFFF;
      break;
    case NPU_OP_SET_A: live.ra = idx; live.lda = (uint32_t)rs2; break;
    case NPU_OP_SET_B: live.rb = idx; live.ldb = (uint32_t)rs2; break;
    case NPU_OP_SET_C: live.rc = idx; live.ldc = (uint32_t)rs2; break;
    case NPU_OP_SET_QUANT: live.rq = idx; live.qword = (uint32_t)rs2; break;
    default: break;
  }
  program.push_back(e);
  if (opcode == NPU_OP_START) {
    // Copy the regions in before the emulator writes C. Only a START that
    // passes every check touches memory; the emulator must agree.
    // mode 1 adds the requant table. The hardware does not check table
    // entries (the spec allows that), so this generator never writes bad ones.
    const bool requant = rs1 == NPU_MODE_REQUANT_I8;
    const uint32_t ob = requant ? 1 : 4;
    const uint32_t flags = (live.qword >> 8) & 0xFF;
    const uint32_t entries = (flags & 1) ? ((flags & 2) ? live.m : live.n) : 1;
    const bool good =
        (rs1 == NPU_MODE_RAW_I32 || requant) && live.m >= 1 && live.m <= NPU_MAX_M &&
        live.n >= 1 && live.n <= NPU_MAX_N && live.k >= 1 && live.k <= NPU_MAX_K &&
        live.ra >= 0 && live.rb >= 0 && live.rc >= 0 && (!requant || live.rq >= 0) &&
        ((program[live.ra].rs1 | program[live.rb].rs1 | program[live.rc].rs1 | live.lda |
          live.ldb | live.ldc | (requant ? program[live.rq].rs1 : 0)) & 3) == 0 &&
        live.lda >= live.k && live.ldb >= live.k && live.ldc >= ob * live.n &&
        (!requant || (int8_t)(live.qword >> 16) <= (int8_t)(live.qword >> 24));
    if (good) {
      Bind(live.ra, (live.m - 1) * live.lda + RowBytes(live.k), false);
      Bind(live.rb, (live.n - 1) * live.ldb + RowBytes(live.k), false);
      Bind(live.rc, (live.m - 1) * live.ldc + ob * live.n, true);
      if (requant) Bind(live.rq, 12 * entries, false);
    }
    const uint32_t st = npu_emulator_op(opcode, rs1, rs2);
    if (good != (st == NPU_OK)) Fail("generator and emulator disagree on a START check");
    if (st == NPU_OK) {
      const Region& rc = regions[program[live.rc].region];
      memcpy(&exp_img[rc.dev], (const void*)rc.host, rc.len);
      char buf[96];
      snprintf(buf, sizeof buf, "mode %u M=%u N=%u K=%u lda=%u ldb=%u ldc=%u%s",
               (unsigned)rs1, live.m, live.n, live.k, live.lda, live.ldb, live.ldc,
               !requant ? "" : (flags & 2) ? " per-row" : (flags & 1) ? " per-channel"
                                                                     : " per-tensor");
      cases.back().starts.push_back(buf);
    }
    program.back().out = st;
    return st;
  }
  const uint32_t r = npu_emulator_op(opcode, rs1, rs2);
  program.back().out = r;
  // A WAIT that returns a final status: WAIT(0), or WAIT(1) once the NPU is
  // idle (the driver polls WAIT(1) until then; the testbench does the same).
  if (opcode == NPU_OP_WAIT &&
      ((uint32_t)rs1 == NPU_WAIT_BLOCK ||
       ((uint32_t)rs1 == NPU_WAIT_POLL && !(r & NPU_POLL_BUSY)))) {
    std::vector<std::pair<uint32_t, uint8_t>> p;
    for (uint32_t i = 0; i < kImageBytes; ++i)
      if (exp_img[i] != last_img[i]) p.push_back({i, exp_img[i]});
    patches.push_back(p);
    last_img = exp_img;
  }
  return r;
}

namespace {

void BeginCase(const char* name) {
  program.push_back({8, (uintptr_t)cases.size(), 0, 0});
  cases.push_back({name, {}});
}

tflite::FullyConnectedParams Params(int a_off, int b_off) {
  tflite::FullyConnectedParams p{};
  p.input_offset = a_off;
  p.weights_offset = b_off;
  p.output_multiplier = 1 << 30;
  p.output_shift = -8;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  return p;
}

// Host buffers live until exit so later cases cannot reuse their addresses.
std::vector<std::vector<int8_t>*> keep;
int8_t* Buffer(size_t bytes, int misalign) {
  auto* v = new std::vector<int8_t>(bytes + 64);
  Fill(*v);
  keep.push_back(v);
  uintptr_t p = ((uintptr_t)v->data() + 31) & ~(uintptr_t)31;
  return (int8_t*)p + misalign;
}

// One driver call, exactly as the TFLM kernels make it.
void Driver(const char* name, int m, int n, int k, int a_off, int b_off, int misalign = 0) {
  BeginCase(name);
  int8_t* a = Buffer((size_t)m * k, misalign);
  int8_t* b = Buffer((size_t)n * k, misalign);
  std::vector<int8_t> c((size_t)m * n);
  if (!aaml::NpuGemmInt8(a, b, nullptr, m, n, k, Params(a_off, b_off), c.data()))
    Fail(name);
}

uint32_t Op(uint32_t opcode, uintptr_t rs1, uintptr_t rs2) {
  return software_cfu_raw(opcode & 7u, opcode >> 3, rs1, rs2);
}

// Raw instruction sequences: errors, register reuse, offset extremes.
void Sequences() {
  BeginCase("errors: shape, alignment, stride, offset range, mode");
  int8_t* a = Buffer(64 * 16, 0);
  int8_t* b = Buffer(64 * 16, 0);
  int32_t* c = (int32_t*)Buffer(64 * 64 * 4, 0);
  Op(NPU_OP_SET_A, (uintptr_t)a, 16);
  Op(NPU_OP_SET_B, (uintptr_t)b, 16);
  Op(NPU_OP_SET_C, (uintptr_t)c, 64 * 4);
  Op(NPU_OP_SET_OFFSET, 3, (uintptr_t)(uint32_t)-5);
  const uint32_t bad_shapes[][2] = {{0, (8u << 16) | 16}, {129, (8u << 16) | 16},
                                    {261, (8u << 16) | 16}, {4, (0u << 16) | 16},
                                    {4, (4097u << 16) | 16}, {4, (8u << 16) | 0},
                                    {4, (8u << 16) | 2049}};
  for (auto& s : bad_shapes) {
    Op(NPU_OP_SET_SHAPE, s[0], s[1]);
    Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
    Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  }
  Op(NPU_OP_SET_SHAPE, 4, (8u << 16) | 16);
  Op(NPU_OP_START, 2, 0);  // unknown mode
  Op(NPU_OP_WAIT, NPU_WAIT_POLL, 0);
  Op(NPU_OP_SET_A, (uintptr_t)a + 2, 16);
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_A, (uintptr_t)a, 12);  // lda < K
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_A, (uintptr_t)a, 16);
  Op(NPU_OP_SET_C, (uintptr_t)c, 8 * 4 - 4);  // ldc < 4N
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  // Out-of-range offsets are refused and leave the old offsets in place.
  Op(NPU_OP_SET_OFFSET, 129, 0);
  Op(NPU_OP_SET_OFFSET, 0, (uintptr_t)(uint32_t)-129);
  Op(NPU_OP_SET_C, (uintptr_t)c, 64 * 4);
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_POLL, 0);

  BeginCase("register reuse: only SET_C / SET_OFFSET / SET_SHAPE change");
  int32_t* c2 = (int32_t*)Buffer(64 * 64 * 4, 0);
  Op(NPU_OP_SET_C, (uintptr_t)c2, 40 * 4);
  Op(NPU_OP_SET_OFFSET, (uintptr_t)(uint32_t)-128, 128);
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_OFFSET, 128, (uintptr_t)(uint32_t)-128);
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_SHAPE, 3, (5u << 16) | 13);
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
}

// ---- mode 1 (requant) ----
// A table of `entries` random entries: realistic multipliers and shifts
// mostly, extremes sometimes, all within the spec's limits.
NpuQuantEntry* Table(int entries, bool extreme) {
  auto* t = (NpuQuantEntry*)Buffer(12 * (size_t)entries, 0);
  for (int i = 0; i < entries; ++i) {
    const uint32_t r = Rng() % 8;
    t[i].bias = (Rng() & 1) ? RandInt(-200000, 200000) : 0;
    t[i].multiplier = (int32_t)(0x40000000u + (Rng() & 0x3FFFFFFFu));
    t[i].shift = RandInt(-12, 0);
    if (extreme) {
      if (r == 0) t[i].multiplier = 0;
      if (r == 1) t[i].multiplier = 0x7FFFFFFF;
      if (r == 2) t[i].shift = RandInt(-31, 30);
      if (r == 3) t[i].bias = (Rng() & 1) ? 0x7FFFFFFF : (int32_t)0x80000000;
      if (r == 4) t[i].shift = RandInt(1, 4);
    }
  }
  return t;
}

// One mode 1 START with fresh A, B, C and table.
void Requant(const char* name, int m, int n, int k, uint32_t flags, int zp, int lo, int hi,
             int a_off, int b_off, uint32_t ldc_pad, bool extreme) {
  BeginCase(name);
  const uint32_t ld = RowBytes(k);
  int8_t* a = Buffer((size_t)m * ld, 0);
  int8_t* b = Buffer((size_t)n * ld, 0);
  const uint32_t ldc = ((n + 3) & ~3u) + ldc_pad;
  int8_t* c = Buffer((size_t)m * ldc, 0);
  const int entries = (flags & 1) ? ((flags & 2) ? m : n) : 1;
  NpuQuantEntry* t = Table(entries, extreme);
  Op(NPU_OP_SET_SHAPE, m, ((uint32_t)n << 16) | k);
  Op(NPU_OP_SET_A, (uintptr_t)a, ld);
  Op(NPU_OP_SET_B, (uintptr_t)b, ld);
  Op(NPU_OP_SET_C, (uintptr_t)c, ldc);
  Op(NPU_OP_SET_OFFSET, (uintptr_t)(uint32_t)a_off, (uintptr_t)(uint32_t)b_off);
  Op(NPU_OP_SET_QUANT, (uintptr_t)t, NPU_QUANT_WORD(zp, flags, lo, hi));
  if (Op(NPU_OP_START, NPU_MODE_REQUANT_I8, 0) != NPU_OK) Fail(name);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
}

void RequantSequences() {
  BeginCase("mode 1 errors, then mode 1 / mode 0 / mode 1 on the same registers");
  int8_t* a = Buffer(16 * 20, 0);
  int8_t* b = Buffer(40 * 20, 0);
  int8_t* c = Buffer(16 * 160, 0);
  NpuQuantEntry* t = Table(40, false);
  Op(NPU_OP_SET_SHAPE, 16, (40u << 16) | 20);
  Op(NPU_OP_SET_A, (uintptr_t)a, 20);
  Op(NPU_OP_SET_B, (uintptr_t)b, 20);
  Op(NPU_OP_SET_C, (uintptr_t)c, 160);
  Op(NPU_OP_SET_OFFSET, 7, (uintptr_t)(uint32_t)-3);
  Op(NPU_OP_SET_QUANT, (uintptr_t)t + 2, NPU_QUANT_WORD(0, 1, -128, 127));  // misaligned
  Op(NPU_OP_START, NPU_MODE_REQUANT_I8, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_QUANT, (uintptr_t)t, NPU_QUANT_WORD(0, 1, 5, -5));  // min > max
  Op(NPU_OP_START, NPU_MODE_REQUANT_I8, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_C, (uintptr_t)c, 36);  // ldc < N
  Op(NPU_OP_SET_QUANT, (uintptr_t)t, NPU_QUANT_WORD(-3, 1, -100, 90));
  Op(NPU_OP_START, NPU_MODE_REQUANT_I8, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_C, (uintptr_t)c, 40);
  Op(NPU_OP_START, NPU_MODE_REQUANT_I8, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_C, (uintptr_t)c, 160);
  Op(NPU_OP_START, NPU_MODE_RAW_I32, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);
  Op(NPU_OP_SET_C, (uintptr_t)c + 4, 44);
  Op(NPU_OP_SET_QUANT, (uintptr_t)t, NPU_QUANT_WORD(9, 0, -128, 127));  // per-tensor now
  Op(NPU_OP_START, NPU_MODE_REQUANT_I8, 0);
  Op(NPU_OP_WAIT, NPU_WAIT_BLOCK, 0);

  Requant("mode 1 tiny: M=1 N=1 K=1", 1, 1, 1, 0, 0, -128, 127, 0, 0, 0, false);
  Requant("mode 1 per-channel, N%4 != 0 (partial words): M=7 N=37 K=9", 7, 37, 9, 1, -5,
          -128, 127, 3, -11, 4, false);
  Requant("mode 1 extremes: every shift, mult 0 / max, bias min / max, narrow clamp", 33, 70,
          45, 1, 17, -20, 33, -128, 128, 0, true);
  Requant("mode 1 per-row (V^T): M=128 N=13 K=21", 128, 13, 21, 3, 4, -128, 127, 1, 2, 8,
          true);
  Requant("mode 1 rows cross 4 KiB pages: M=40 N=203 K=5, ldc=232", 40, 203, 5, 1, 0, -128,
          127, -1, 1, 28, false);
}

void Write(const std::string& dir) {
  auto open = [&](const char* f) {
    FILE* fp = fopen((dir + "/" + f).c_str(), "w");
    if (!fp) Fail("cannot write output");
    return fp;
  };
  FILE* fp = open("vec_params.vh");
  fprintf(fp, "`define VEC_BYTES %u\n`define VEC_BASE 32'h%08x\n", kImageBytes, kBase);
  fclose(fp);
  fp = open("vec_init.hex");
  for (uint8_t v : init_img) fprintf(fp, "%02x\n", v);
  fclose(fp);
  fp = open("vec_ops.hex");
  for (const Entry& e : program) {
    uint32_t rs1 = (uint32_t)e.rs1;
    if (e.region >= 0) rs1 = kBase + regions[e.region].dev;
    else if ((e.kind == NPU_OP_SET_A || e.kind == NPU_OP_SET_B ||
              e.kind == NPU_OP_SET_C || e.kind == NPU_OP_SET_QUANT) &&
             e.rs1 > 0xFFFFFFFFu)
      rs1 = kBase + (uint32_t)(e.rs1 & 0xFFF);  // never used by a good START
    fprintf(fp, "%08x\n%08x\n%08x\n%08x\n", e.kind, rs1, (uint32_t)e.rs2, e.out);
  }
  fprintf(fp, "0000000f\n00000000\n00000000\n00000000\n");
  fclose(fp);
  fp = open("vec_patch.hex");
  for (const auto& p : patches) {
    fprintf(fp, "%08zx\n", p.size());
    for (const auto& c : p) fprintf(fp, "%08x\n", (c.first << 8) | c.second);
  }
  fclose(fp);
  fp = open("vec_cases.txt");
  for (size_t i = 0; i < cases.size(); ++i) {
    fprintf(fp, "case %zu: %s\n", i, cases[i].name.c_str());
    for (const auto& s : cases[i].starts) fprintf(fp, "    START %s\n", s.c_str());
  }
  fclose(fp);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) Fail("usage: npu_vectors OUT_DIR [--quick]");
  const bool quick = argc > 2 && strcmp(argv[2], "--quick") == 0;
  for (auto& v : init_img) v = (uint8_t)Rng();
  exp_img = init_img;
  last_img = init_img;
  npu_emulator_reset();

  // Small cases first: they are the --quick subset.
  Sequences();
  RequantSequences();
  Driver("FC tiles: M=129 N=131 K=7, unaligned (packing, 2x2 tiles)", 129, 131, 7, -19, 43, 1);
  Driver("classifier: M=1 N=2 K=512", 1, 2, 512, -56, 0);
  Driver("random tail K=13, offsets -128/+128", 5, 9, 13, -128, 128);
  Driver("random tail K=127, offsets +128/-128", 17, 6, 127, 128, -128);
  if (!quick) {
    Driver("FC QKV/out (N cut 512->24): M=125 K=512", 125, 24, 512, -56, 0);
    Driver("FFN up (N cut 2048->16): M=125 K=512", 125, 16, 512, 37, 0);
    Driver("FFN down (N cut 512->8): M=125 K=2048", 125, 8, 2048, -3, 0);
    Driver("pooler (N cut 512->32): M=1 K=512", 1, 32, 512, 12, 0);
    // BatchMatMul calls the driver as (rhs, lhs, M=rhs_cols, N=lhs_rows, K).
    Driver("Q x Kt: M=125 N=125 K=64", 125, 125, 64, 21, -7);
    Driver("P x V: M=64 N=125 K=125 (packed to stride 128), P zp -128", 64, 125, 125, -9, 128);
    Requant("mode 1 FC (N cut 512->40): M=125 K=512 per-channel", 125, 40, 512, 1, -7, -128,
            127, 56, 0, 0, false);
    Requant("mode 1 FFN up, GELU-free clamp (N cut 2048->72): M=125 K=512", 125, 72, 512, 1,
            0, -128, 127, -12, 0, 0, false);
    Requant("mode 1 Q x Kt per-tensor: M=125 N=125 K=64", 125, 125, 64, 0, 3, -128, 127, 21,
            -7, 0, false);
    Requant("mode 1 V^T per-row: M=128 N=125 K=512", 128, 125, 512, 3, -1, -128, 127, 0, 56,
            0, false);
  }
  Write(argv[1]);
  printf("npu_vectors: %zu cases, %zu instructions, %zu WAITs, image %u KiB used\n",
         cases.size(), program.size(), patches.size(), cursor / 1024);
  return 0;
}
