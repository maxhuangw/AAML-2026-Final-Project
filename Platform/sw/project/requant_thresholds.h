#ifndef PLATFORM_SW_PROJECT_REQUANT_THRESHOLDS_H_
#define PLATFORM_SW_PROJECT_REQUANT_THRESHOLDS_H_

#include <algorithm>
#include <cstdint>

// Filling a table row out(raw(x)) without requantizing every entry.
//
// out (requantize, then clamp to int8) is non-decreasing in raw, so it is
// described by the smallest raw that reaches each output value. With those
// thresholds a row is filled by compares, moving from each output to the next.
namespace aaml {

// thr[w + 128] = smallest raw in [dmin, dmax] with out(raw) >= w, or
// dmax + 1 if none, for lo < w <= hi; out must be non-decreasing on
// [dmin, dmax]. Consecutive thresholds are nearly evenly spaced, so each is
// first guessed from the previous gap and moved a few steps until it is the
// smallest raw reaching w; after 8 steps it falls back to binary search.
template <typename F>
void BuildThresholds(F out, int32_t lo, int32_t hi, int64_t dmin, int64_t dmax,
                     int64_t* thr) {
  int64_t prev = dmin, gap = -1;
  for (int32_t w = lo + 1; w <= hi; ++w) {
    // ge(r): r reaches w; dmax + 1 counts as reaching (the "none" result).
    const auto ge = [&](int64_t r) {
      return r > dmax || out(static_cast<int32_t>(r)) >= w;
    };
    int64_t p = prev;
    bool found = false;
    if (gap >= 0) {
      p = std::min(prev + gap, dmax + 1);
      int steps = 0;
      while (steps < 8 && p > prev && ge(p - 1)) { --p; ++steps; }
      while (steps < 8 && !ge(p)) { ++p; ++steps; }
      found = ge(p) && (p == prev || !ge(p - 1));
    }
    if (!found) {
      int64_t a = prev, b = dmax + 1;  // ge(b) holds
      while (a < b) {
        const int64_t mid = a + (b - a) / 2;
        if (ge(mid)) b = mid; else a = mid + 1;
      }
      p = a;
    }
    thr[w + 128] = p;
    if (w > lo + 1) gap = p - prev;
    prev = p;
  }
}

// row[i] = out(raw(i)) for i in [0, 256). thr is as from BuildThresholds for
// (lo, hi], plus thr[lo + 128] = INT32_MIN and thr[hi + 1 + 128] = INT32_MAX,
// which stop the walk without a bound check; raw must stay below INT32_MAX.
// Right for any raw, and fast when it rises steadily in visiting order
// (i downwards if kDown).
template <bool kDown, typename Raw>
inline void FillByThresholds(const int32_t* thr, int32_t lo, Raw raw,
                             int8_t* row) {
  const int32_t* next = &thr[lo + 1 + 128];  // threshold of w + 1
  int32_t w = lo, below = next[-1], above = next[0];
  for (int n = 0; n < 256; ++n) {
    const int i = kDown ? 255 - n : n;
    const int32_t r = raw(i);
    while (r >= above) {
      ++w;
      below = above;
      above = *++next;
    }
    while (__builtin_expect(r < below, 0)) {
      --w;
      above = below;
      below = *(--next - 1);
    }
    row[i] = static_cast<int8_t>(w);
  }
}

}  // namespace aaml

#endif  // PLATFORM_SW_PROJECT_REQUANT_THRESHOLDS_H_
