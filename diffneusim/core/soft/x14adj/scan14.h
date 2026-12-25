#pragma once
// D16 14x adjoint, the tree scans, shared with the kernel P:
// the in-place Hillis-Steele prefix sums over the 14x tree's bodies 2..65 (the root, body 1, the base) and their transpose, the
// subtree sums by gathering from the 2^r-th descendants. Both run kNR rounds on 2 slots per lane (b = 2 + lane + 32 s; the host
// builds 64 in order, the same per-element arithmetic), with the per-lane tables in registers, loaded from coalesced __device__
// globals the launcher fills once (t14_anc_table, t14_desc_table); a lane-divergent __constant__ table serializes.
// Measured (scan_round_bench.cu, 4 worlds per SM): 378 cycles per scan round (9 / 13 / 3 words), 524 per gather round; at 8 per
// SM 716 / 857.
#include "x14adj_common.h"
#if defined(D16_NV_GT64)
#include <cstdio>
#include <cstdlib>
// X14ADJ_PLANT 61 (the gates' planted-bug build only): the gather and the children's add read one descendant word, so a wrist's fifth child is dropped
#ifndef X14ADJ_PLANT
#define X14ADJ_PLANT 0
#endif
#endif
#if defined(D16_BODY_FAN4)   // a body whose gather has 3 or 4 descendants at a body in a round (the x14 header sets it, gen14.py): 4 to the packed word
#if defined(D16_NV_GT64)
#error "D16_BODY_FAN4 is the 14x shapes' gather word; a phase B body reads its own descendant words (MD::FANIN)"
#endif
// X14ADJ_PLANT 94 (the gates' planted-bug build only): the gather and the children's add read three of the four descendants
#ifndef X14ADJ_PLANT
#define X14ADJ_PLANT 0
#endif
#if defined(D16_BODY_FAN8)   // 5 to 8 descendants (the header sets it beside D16_BODY_FAN4): an 8-byte word
#define X14_FAN 8
#define X14_FAN_PLANT 5   // (X14ADJ_PLANT 94: five are read)
#else
#define X14_FAN 4
#define X14_FAN_PLANT X14_FAN - 1
#endif
#else
#define X14_FAN 2
#endif
#if defined(D16_BODY_FAN8)   // the packed descendant word: a signed byte per descendant, -1 past the last
#define X14_DW long long
#define X14_UDW unsigned long long
#define X14_DW_NONE 0xFFFFFFFFFFFFFFFFull
#define X14_DW_BYTE 0xFFull
#else
#define X14_DW int
#define X14_UDW unsigned
#define X14_DW_NONE 0xFFFFFFFFu
#define X14_DW_BYTE 0xFFu
#endif

namespace d16::x14adj {

#if defined(D16_BODY_SCAN_SLOTS)   // a body its dof class's slots below do not hold (the x14 header sets its count, gen14.py): the last slot part-filled
#if defined(D16_NV_GT64)
#error "D16_BODY_SCAN_SLOTS is for a body of nv <= 64; a phase B body has its own slots"
#endif
#define X14_NSD D16_BODY_SCAN_SLOTS
constexpr int nr_of_depth(int nlev) { int r = 0; while ((1 << r) <= nlev) ++r; return r; }
constexpr int kNR = nr_of_depth(NLEV), kNScan = NB - 2;
static_assert(kNScan > 32 * (X14_NSD - 1) && kNScan <= 32 * X14_NSD && (1 << kNR) > NLEV, "the scan's slots and rounds cover this tree");
static_assert(NB <= 128, "a descendant is one signed byte");
#elif defined(D16_NV_LE32)   // a body with at most 32 scan bodies: one slot, part-filled, and the rounds its depth needs
#define X14_NSD 1
constexpr int nr_of_depth(int nlev) { int r = 0; while ((1 << r) <= nlev) ++r; return r; }
constexpr int kNR = nr_of_depth(NLEV), kNScan = NB - 2;
static_assert(kNScan <= 32 && (1 << kNR) > NLEV, "the scan's slot and rounds cover this tree");
#elif defined(D16_NV_GT64)   // a phase B body: 4 slots, the last part-filled (the 416: 104 scan bodies, depth 38)
#define X14_NSD 4
constexpr int kNR = 6, kNScan = NB - 2;
static_assert(kNScan > 32 * (X14_NSD - 1) && kNScan <= 32 * X14_NSD && (1 << kNR) > NLEV, "the scan's 4 slots and 6 rounds cover this tree");
// the gather's descendants: up to MD::FANIN per (round, body), 4 to a word (body ids < 128, -1 bytes past the last), in global memory read through __ldg
// (lane-divergent __constant__ reads serialize; the 14x's 2 per lane fit one register word, these do not)
constexpr int kDW = (MD::FANIN + 3) / 4;
static_assert(NB <= 128, "a descendant is one signed byte");
#else
#define X14_NSD 2
constexpr int kNR = 6, kNScan = NB - 2;
static_assert(kNScan == 64 && (1 << kNR) > NLEV, "the scan's slots and rounds cover the 14x tree");
#endif
#if defined(D16_BODY_FAN4)
static_assert(NB <= 128, "a descendant is one signed byte (body ids below 128)");
#endif
#if defined(__CUDA_ARCH__)
constexpr int kNS = X14_NSD;
#else
constexpr int kNS = kNScan;
#endif
#if defined(__CUDACC__)
static __device__ int gAnc14[kNR][X14_NSD][32];
#endif
// the 2^r-th ancestor of b (the root counts, the world does not); -1 past the root
inline int t14_anc_host(int r, int b) {
  int x = b;
  for (int k = 0; k < (1 << r) && x >= 1; ++k) x = x >= 2 ? MD::kParent[x] : -1;
  return x >= 1 ? x : -1;
}
// the launcher's table: [kNR][2][32], slot s of lane l is body 2 + l + 32 s (past the last body: -1)
inline void t14_anc_table(int* out) {
  for (int r = 0; r < kNR; ++r)
    for (int sl = 0; sl < X14_NSD; ++sl)
#if defined(D16_NV_LE32) || defined(D16_NV_GT64) || defined(D16_BODY_SCAN_SLOTS)
      for (int l = 0; l < 32; ++l) out[(r * X14_NSD + sl) * 32 + l] = 2 + l + 32 * sl < NB ? t14_anc_host(r, 2 + l + 32 * sl) : -1;
#else
      for (int l = 0; l < 32; ++l) out[(r * X14_NSD + sl) * 32 + l] = t14_anc_host(r, 2 + l + 32 * sl);
#endif
}
template <class T> DN_HOST_DEVICE inline void t14_anc_load(int (&A)[kNR][kNS], int lane) {
  (void)lane;
#if defined(__CUDA_ARCH__)
#pragma unroll
  for (int r = 0; r < kNR; ++r)
#pragma unroll
    for (int sl = 0; sl < X14_NSD; ++sl) A[r][sl] = gAnc14[r][sl][lane];
#else
  for (int r = 0; r < kNR; ++r)
    for (int sl = 0; sl < kNS; ++sl) A[r][sl] = t14_anc_host(r, 2 + sl);
#endif
}
#if defined(__CUDA_ARCH__) && defined(D16_BODY_SCAN_SLOTS)   // unrolled over the slots, the lanes past the last body sit out
#define X14_SLOTS(sl, b) _Pragma("unroll") for (int sl = 0, b = 2 + lane; sl < kNS; ++sl, b += 32) if (b < NB)
#elif defined(__CUDA_ARCH__) && defined(D16_NV_LE32)   // the lanes past the last body sit out
#define X14_SLOTS(sl, b) for (int sl = 0, b = 2 + lane; sl < kNS && b < NB; ++sl, b += 32)
#elif defined(__CUDA_ARCH__) && defined(D16_NV_GT64)   // unrolled over the 4 slots (the per-slot arrays stay in registers), the lanes past the last body sit out
#define X14_SLOTS(sl, b) _Pragma("unroll") for (int sl = 0, b = 2 + lane; sl < kNS; ++sl, b += 32) if (b < NB)
#elif defined(__CUDA_ARCH__)
#define X14_SLOTS(sl, b) _Pragma("unroll") for (int sl = 0, b = 2 + lane; sl < kNS; ++sl, b += 32)
#else
#define X14_SLOTS(sl, b) for (int sl = 0, b = 2; sl < kNS; ++sl, ++b)
#endif
template <class T, int NC>
DN_HOST_DEVICE inline void t14_scan(T (*const (&x)[NC])[3], const int (&A)[kNR][kNS], int lane) {
  (void)lane;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int r = 0; r < kNR; ++r) {
    T t[kNS][3 * NC];
    X14_SLOTS(sl, b) {
      (void)b;
      const int a = A[r][sl];
      for (int c = 0; c < NC; ++c)
        for (int k = 0; k < 3; ++k) t[sl][3 * c + k] = a >= 0 ? x[c][a][k] : T(0);
    }
    X14_SYNC();
    X14_SLOTS(sl, b) {
      if (A[r][sl] >= 0)
        for (int c = 0; c < NC; ++c)
          for (int k = 0; k < 3; ++k) x[c][b][k] = x[c][b][k] + t[sl][3 * c + k];
    }
    X14_SYNC();
  }
}

#if defined(__CUDACC__)
static __device__ X14_DW gDesc14[kNR][X14_NSD][32];
static __device__ int gKid14[4];
#endif
inline int t14_desc_host(int r, int b, int j) {   // the j-th c in 2..65 (body order) whose 2^r-th ancestor is b
  int n = 0;
  for (int c = 2; c < NB; ++c)
    if (t14_anc_host(r, c) == b) { if (n == j) return c; ++n; }
  return -1;
}
inline X14_DW t14_desc_pack(int r, int b) {
  X14_UDW pk = X14_DW_NONE;
  for (int j = 0; j < X14_FAN; ++j) {
    const int c = t14_desc_host(r, b, j);
    if (c >= 0) pk = (pk & ~(X14_DW_BYTE << (8 * j))) | (static_cast<X14_UDW>(c) << (8 * j));
  }
  return static_cast<X14_DW>(pk);
}
inline int t14_kid1_host(int j) {   // the root's children in body order
  int n = 0;
  for (int c = 2; c < NB; ++c)
    if (MD::kParent[c] == 1) { if (n == j) return c; ++n; }
  return -1;
}
#if !defined(D16_NV_GT64)   // (a phase B body's launcher calls t14_upload_tables below; a caller of the 2-per-lane table stops at compile time)
// the launcher's tables: [kNR][2][32] packed descendants (fan-in asserted <= 2, <= 4 or 8 under D16_BODY_FAN4 or FAN8), the root's children [4]
inline void t14_desc_table(X14_DW* out, int* kids) {
  for (int r = 0; r < kNR; ++r)
    for (int sl = 0; sl < X14_NSD; ++sl)
      for (int l = 0; l < 32; ++l) {
        const int b = 2 + l + 32 * sl;
#if defined(D16_BODY_FAN8)
        assert(t14_desc_host(r, b, 8) < 0 && "tree14: the gather's fan-in over 2..65 exceeds 8");
#elif defined(D16_BODY_FAN4)
        assert(t14_desc_host(r, b, 4) < 0 && "tree14: the gather's fan-in over 2..65 exceeds 4");
#else
        assert(t14_desc_host(r, b, 2) < 0 && "tree14: the gather's fan-in over 2..65 exceeds 2");
#endif
        out[(r * X14_NSD + sl) * 32 + l] = t14_desc_pack(r, b);
      }
  assert(t14_kid1_host(4) < 0 && "tree14: the root has more than 4 children");
  for (int j = 0; j < 4; ++j) kids[j] = t14_kid1_host(j);
}
#endif
#if defined(D16_NV_GT64)
// a check that holds under -DNDEBUG (the tables decide what the gather reads, with no other error)
inline void t14_need(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "scan14: %s\n", what); std::abort(); }
}
// word jw of the descendants of b in round r: entries 4 jw .. 4 jw + 3 in body order, a byte each, 0xFF past the last
inline int t14_desc_word_host(int r, int b, int jw) {
  unsigned pk = 0xFFFFFFFFu;
  for (int jj = 0; jj < 4; ++jj) {
    const int c = t14_desc_host(r, b, 4 * jw + jj);
    if (c >= 0) pk = (pk & ~(0xFFu << (8 * jj))) | (static_cast<unsigned>(c) << (8 * jj));
  }
  return static_cast<int>(pk);
}
// the host's table, slot sl = body 2 + sl, built once (t14_desc_host is a scan over the bodies), with the fan-in checked against MD::FANIN
struct T14DescHost {
  int w[kNR][kNScan][kDW];
  T14DescHost() {
    for (int r = 0; r < kNR; ++r)
      for (int sl = 0; sl < kNScan; ++sl) {
        t14_need(t14_desc_host(r, 2 + sl, MD::FANIN) < 0, "a body's descendants in one round exceed the header's FANIN");
        for (int jw = 0; jw < kDW; ++jw) w[r][sl][jw] = t14_desc_word_host(r, 2 + sl, jw);
      }
  }
};
inline const T14DescHost& t14_desc_host_tab() {
  static const T14DescHost t;
  return t;
}
#if defined(__CUDACC__)
static __device__ int gDescB14[kNR][X14_NSD][kDW][32];
// the launcher's tables for a phase B body, this translation unit's copies (before any capture): the ancestors, the descendant words, the root's children
static inline void t14_upload_tables() {
  static int anc[kNR * X14_NSD * 32], desc[kNR][X14_NSD][kDW][32], kids[4];
  t14_anc_table(anc);
  const T14DescHost& H = t14_desc_host_tab();
  for (int r = 0; r < kNR; ++r)
    for (int sl = 0; sl < X14_NSD; ++sl)
      for (int jw = 0; jw < kDW; ++jw)
        for (int l = 0; l < 32; ++l) {
          const int b = 2 + l + 32 * sl;
          desc[r][sl][jw][l] = b < NB ? H.w[r][b - 2][jw] : -1;
        }
  t14_need(t14_kid1_host(4) < 0, "the root has more than 4 children");
  for (int j = 0; j < 4; ++j) kids[j] = t14_kid1_host(j);
  t14_need(cudaMemcpyToSymbol(gAnc14, anc, sizeof(anc)) == cudaSuccess, "the ancestor table");
  t14_need(cudaMemcpyToSymbol(gDescB14, desc, sizeof(desc)) == cudaSuccess, "the descendant words");
  t14_need(cudaMemcpyToSymbol(gKid14, kids, sizeof(kids)) == cudaSuccess, "the root's children");
}
#endif
#endif
template <class T> DN_HOST_DEVICE inline void t14_desc_load(X14_DW (&D)[kNR][kNS], int lane) {
  (void)lane;
#if defined(D16_NV_GT64)   // the gather reads the descendant words itself (t14_desc_word); D is not read
  for (int r = 0; r < kNR; ++r)
    for (int sl = 0; sl < kNS; ++sl) D[r][sl] = 0;
#elif defined(__CUDA_ARCH__)
#pragma unroll
  for (int r = 0; r < kNR; ++r)
#pragma unroll
    for (int sl = 0; sl < X14_NSD; ++sl) D[r][sl] = gDesc14[r][sl][lane];
#else
  for (int r = 0; r < kNR; ++r)
    for (int sl = 0; sl < kNS; ++sl) D[r][sl] = t14_desc_pack(r, 2 + sl);
#endif
}
DN_HOST_DEVICE inline int t14_dj(X14_DW pk, int j) { return static_cast<signed char>((pk >> (8 * j)) & 0xFF); }
DN_HOST_DEVICE inline int t14_kid1(int j) {
#if defined(__CUDA_ARCH__)
  return gKid14[j];
#else
  return t14_kid1_host(j);
#endif
}
#if defined(D16_NV_GT64)
// word jw of slot sl's descendants in round r (the device: slot sl of this lane is body 2 + lane + 32 sl; the host: body 2 + sl)
DN_HOST_DEVICE inline int t14_desc_word(int r, int sl, int jw, int lane) {
#if defined(__CUDA_ARCH__)
  return __ldg(&gDescB14[r][sl][jw][lane]);
#else
  (void)lane;
  return t14_desc_host_tab().w[r][sl][jw];
#endif
}
// subtree sums over the scan bodies of the words o[w] .. o[w] + 2, in place: each body adds its 2^r-th descendants (up to FANR[r]; the words end at
// the first -1) in body order, the same order on the host and the device
template <class T, int NW, int KS>
DN_HOST_DEVICE inline void t14_gather(T (*acc)[KS], const int (&o)[NW], const int (&D)[kNR][kNS], int lane) {
  (void)lane; (void)D;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int r = kNR - 1; r >= 0; --r) {
    T t[kNS][3 * NW];
    bool any[kNS];
    X14_SLOTS(sl, b) {
      (void)b;
      for (int w = 0; w < 3 * NW; ++w) t[sl][w] = T(0);
      any[sl] = false;
      for (int jw = 0; jw < (X14ADJ_PLANT == 61 ? 1 : kDW); ++jw) {
        const int pk = t14_desc_word(r, sl, jw, lane);
        if (t14_dj(pk, 0) < 0) break;
        any[sl] = true;
        for (int jj = 0; jj < 4; ++jj) {
          const int c = t14_dj(pk, jj);
          if (c >= 0)
            for (int w = 0; w < NW; ++w)
              for (int k = 0; k < 3; ++k) t[sl][3 * w + k] = t[sl][3 * w + k] + acc[c][o[w] + k];
        }
      }
    }
    X14_SYNC();
    X14_SLOTS(sl, b) {
      if (any[sl])
        for (int w = 0; w < NW; ++w)
          for (int k = 0; k < 3; ++k) acc[b][o[w] + k] = acc[b][o[w] + k] + t[sl][3 * w + k];
    }
    X14_SYNC();
  }
}
// the children's contributions tmp[c] into acc[p][o .. o + 2]: the scan bodies by the round-0 descendants (up to FANR[0]), the root on one lane
template <class T, int KS>
DN_HOST_DEVICE inline void t14_kids_add(T (*acc)[KS], int o, const T (*tmp)[3], const int (&D)[kNR][kNS], int lane) {
  (void)lane; (void)D;
  X14_SLOTS(sl, b) {
    for (int jw = 0; jw < (X14ADJ_PLANT == 61 ? 1 : kDW); ++jw) {
      const int pk = t14_desc_word(0, sl, jw, lane);
      if (t14_dj(pk, 0) < 0) break;
      for (int jj = 0; jj < 4; ++jj) {
        const int c = t14_dj(pk, jj);
        if (c >= 0)
          for (int k = 0; k < 3; ++k) acc[b][o + k] = acc[b][o + k] + tmp[c][k];
      }
    }
  }
#if defined(__CUDA_ARCH__)
  if (lane == 0)
#endif
    for (int j = 0; j < 4; ++j) {
      const int c = t14_kid1(j);
      if (c >= 0)
        for (int k = 0; k < 3; ++k) acc[1][o + k] = acc[1][o + k] + tmp[c][k];
    }
}
#else
// subtree sums over 2..65 of the words o[w] .. o[w] + 2, in place (each body adds its 2^r-th descendants: up to 2 in a word's low bytes, up to 4
// under D16_BODY_FAN4, 8 under D16_BODY_FAN8)
template <class T, int NW, int KS>
DN_HOST_DEVICE inline void t14_gather(T (*acc)[KS], const int (&o)[NW], const X14_DW (&D)[kNR][kNS], int lane) {
  (void)lane;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int r = kNR - 1; r >= 0; --r) {
    T t[kNS][3 * NW];
    X14_SLOTS(sl, b) {
      (void)b;
      for (int w = 0; w < 3 * NW; ++w) t[sl][w] = T(0);
#if defined(D16_BODY_FAN4)
      for (int j = 0; j < (X14ADJ_PLANT == 94 ? X14_FAN_PLANT : X14_FAN); ++j) {
#else
      for (int j = 0; j < 2; ++j) {
#endif
        const int c = t14_dj(D[r][sl], j);
        if (c >= 0)
          for (int w = 0; w < NW; ++w)
            for (int k = 0; k < 3; ++k) t[sl][3 * w + k] = t[sl][3 * w + k] + acc[c][o[w] + k];
      }
    }
    X14_SYNC();
    X14_SLOTS(sl, b) {
      if (t14_dj(D[r][sl], 0) >= 0)
        for (int w = 0; w < NW; ++w)
          for (int k = 0; k < 3; ++k) acc[b][o[w] + k] = acc[b][o[w] + k] + t[sl][3 * w + k];
    }
    X14_SYNC();
  }
}
// the children's contributions tmp[c] into acc[p][o .. o + 2]: bodies 2..65 by the round-0 descendants, the root on one lane
template <class T, int KS>
DN_HOST_DEVICE inline void t14_kids_add(T (*acc)[KS], int o, const T (*tmp)[3], const X14_DW (&D)[kNR][kNS], int lane) {
  (void)lane;
  X14_SLOTS(sl, b) {
#if defined(D16_BODY_FAN4)
    for (int j = 0; j < (X14ADJ_PLANT == 94 ? X14_FAN_PLANT : X14_FAN); ++j) {
#else
    for (int j = 0; j < 2; ++j) {
#endif
      const int c = t14_dj(D[0][sl], j);
      if (c >= 0)
        for (int k = 0; k < 3; ++k) acc[b][o + k] = acc[b][o + k] + tmp[c][k];
    }
  }
#if defined(__CUDA_ARCH__)
  if (lane == 0)
#endif
    for (int j = 0; j < 4; ++j) {
      const int c = t14_kid1(j);
      if (c >= 0)
        for (int k = 0; k < 3; ++k) acc[1][o + k] = acc[1][o + k] + tmp[c][k];
    }
}
#endif
// the root's total of the words o .. o + 2: its own plus its children's subtree sums
template <class T, int KS> DN_HOST_DEVICE inline void t14_root_tot(const T (*acc)[KS], int o, T* out) {
  for (int k = 0; k < 3; ++k) out[k] = acc[1][o + k];
  for (int j = 0; j < 4; ++j) {
    const int c = t14_kid1(j);
    if (c >= 0)
      for (int k = 0; k < 3; ++k) out[k] = out[k] + acc[c][o + k];
  }
}
}  // namespace d16::x14adj
