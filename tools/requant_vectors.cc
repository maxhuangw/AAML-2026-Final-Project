// Test vectors for the RTL requant pipeline (Platform/hw/srcs/npu_requant.v).
//
// Each line of the output is one element:
//   acc bias mult shift zp act_min act_max expected      (hex)
// with expected computed by the software emulator's npu_requant_multiply(),
// the same integer steps TFLM uses (tools check verifies that against TFLM).
//
// Usage: requant_vectors OUT_FILE [COUNT]
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "npu_emulator.h"

namespace {

uint64_t state = 0x2545F4914F6CDD1Dull;
uint32_t Rng() {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return (uint32_t)state;
}
int32_t Pick(const int32_t* v, int n) { return v[Rng() % (uint32_t)n]; }

const int32_t kEdge32[] = {0, 1, -1, 2, -2, 127, -128, 0x7FFFFFFF, (int32_t)0x80000000,
                           0x40000000, -0x40000000, 0x3FFFFFFF, (int32_t)0xC0000001, 65536,
                           -65536, 12345, -12345};
const int32_t kEdgeMult[] = {0, 1, 0x40000000, 0x7FFFFFFF, 0x7FFFFFFE, 0x40000001,
                             0x5A827999, 0x10000000};

void Emit(FILE* fp, int32_t acc, int32_t bias, int32_t mult, int32_t shift, int32_t zp,
          int32_t lo, int32_t hi) {
  int32_t x = (int32_t)((uint32_t)acc + (uint32_t)bias);
  x = npu_requant_multiply(x, mult, shift);
  x = (int32_t)((uint32_t)x + (uint32_t)zp);
  if (x < lo) x = lo;
  if (x > hi) x = hi;
  fprintf(fp, "%08x %08x %08x %02x %02x %02x %02x %02x\n", (uint32_t)acc, (uint32_t)bias,
          (uint32_t)mult, (uint32_t)shift & 0x3F, (uint32_t)zp & 0xFF, (uint32_t)lo & 0xFF,
          (uint32_t)hi & 0xFF, (uint32_t)x & 0xFF);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: requant_vectors OUT_FILE [COUNT]\n");
    return 1;
  }
  const long count = argc > 2 ? atol(argv[2]) : 200000;
  FILE* fp = fopen(argv[1], "w");
  if (!fp) return 1;
  long n = 0;
  // Every shift with edge accumulators and multipliers.
  for (int32_t shift = -31; shift <= 30; ++shift)
    for (int32_t acc : kEdge32)
      for (int32_t mult : kEdgeMult) {
        Emit(fp, acc, 0, mult, shift, 0, -128, 127);
        ++n;
      }
  // Random mix: realistic ranges most of the time, extremes sometimes.
  for (; n < count; ++n) {
    const uint32_t r = Rng() % 8;
    int32_t acc = r == 0 ? Pick(kEdge32, 17) : r < 4 ? (int32_t)(Rng() % 2000001) - 1000000
                                                     : (int32_t)Rng();
    int32_t bias = r == 1 ? Pick(kEdge32, 17) : (Rng() & 1) ? (int32_t)(Rng() % 200001) - 100000
                                                            : 0;
    int32_t mult = r == 2 ? Pick(kEdgeMult, 8) : (int32_t)(0x40000000u + (Rng() & 0x3FFFFFFFu));
    int32_t shift = (Rng() & 3) ? (int32_t)(Rng() % 16) - 14 : (int32_t)(Rng() % 62) - 31;
    int32_t zp = (int32_t)(int8_t)Rng();
    int32_t lo = (int32_t)(int8_t)Rng(), hi = (int32_t)(int8_t)Rng();
    if (Rng() & 1) { lo = -128; hi = 127; }
    if (lo > hi) { int32_t t = lo; lo = hi; hi = t; }
    Emit(fp, acc, bias, mult, shift, zp, lo, hi);
  }
  fclose(fp);
  printf("requant_vectors: %ld elements\n", n);
  return 0;
}
