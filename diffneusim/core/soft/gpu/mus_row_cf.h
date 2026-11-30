#pragma once
// The moment-arm row's closed-form group sums, on the host (2026-11-08; tools/d16_bodies/rowcf/PREREG_ROWCF.md, the review of ROW_PHASE.md). A body
// built with D16_BODY_ROW_CF stores in each joint entry's record (erec_i.y) the code of its site mask instead of the mask: a mask is a contiguous,
// non-empty, non-full prefix or suffix of the muscle's sites, so its group sums telescope to the one segment k that crosses the joint, with a sign:
//   suffix [a, n): k = a - 1, sigma +1;   prefix [0, b): k = b - 1, sigma -1;   code = k << 1 | (sigma < 0)
// Equal masks give equal codes, so row_ms_rec_cf's change test is today's. Any other mask aborts here: the closed form does not cover it.
// No device or CUDA dependency (every builder calls it: mus_upload_tables, the engine binding's build(), mus_classes.h's class records).
// KMUS_ROWCF_PLANT 1 (gate builds only): every prefix code gets sigma +1, which kmus_gate's G1 must catch.
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef KMUS_ROWCF_PLANT
#define KMUS_ROWCF_PLANT 0
#endif

namespace js::soft::gpu {

inline int mus_row_code(int mask, int n, int m, int e) {
  const unsigned u = static_cast<unsigned>(mask);
  const unsigned all = n >= 32 ? 0xffffffffu : ((1u << n) - 1u);
  if (n < 2 || (u & ~all) != 0 || u == 0 || u == all) {
    std::fprintf(stderr, "mus_row_code: muscle %d entry %d: mask 0x%x over %d sites is empty, full or out of range\n", m, e, u, n);
    std::abort();
  }
  int a = 0;
  while (!((u >> a) & 1u)) ++a;
  int b = a;
  while (b < n && ((u >> b) & 1u)) ++b;
  if ((u >> b) != 0u) { std::fprintf(stderr, "mus_row_code: muscle %d entry %d: mask 0x%x is not contiguous\n", m, e, u); std::abort(); }
  if (b == n) return (a - 1) << 1;                       // suffix: sigma +1
  if (a == 0) return ((b - 1) << 1) | (KMUS_ROWCF_PLANT == 1 ? 0 : 1);   // prefix: sigma -1
  std::fprintf(stderr, "mus_row_code: muscle %d entry %d: mask 0x%x over %d sites is neither a prefix nor a suffix\n", m, e, u, n);
  std::abort();
}

// every entry's code: code[e] for the entries of muscle m (jent_off), over its site count (site_off)
inline void mus_row_codes(int nm, const int* site_off, const int* jent_off, const int* jent_mask, std::vector<int>& code) {
  code.assign(static_cast<size_t>(jent_off[nm]), 0);
  for (int m = 0; m < nm; ++m)
    for (int e = jent_off[m]; e < jent_off[m + 1]; ++e) code[e] = mus_row_code(jent_mask[e], site_off[m + 1] - site_off[m], m, e);
}

}  // namespace js::soft::gpu
