#pragma once
// The record layout follows NablaEngine's tape.py (https://github.com/sailab-ai/NablaEngine at 70d0c8c), Copyright 2026 The
// NablaEngine Authors, Apache License, Version 2.0; the code here is this project's own. See core/soft/NOTICE.md.
// D16 L4: the tape record, one per world and substep, that engine B's adjoint megakernel reads. The
// layout is NablaEngine's (src/nablaengine/g1_engine/tape.py at 70d0c8c: hdr,
// flags, min_nu, clamp, zone bits, contact table, q, v, a*, a_adv, L_H, L_Q), sized from our model and capacities. For the G1
// (nq 36, nv 35, 64 contacts, 192 rows) it is NablaEngine's table word for word: L_H at 192, L_Q at 832, 1472 words.
//
// Words are T (float in production, double for the f64 build B's dot test runs); the offsets are in words and the same for
// both. Integer fields are stored bitwise: a u32 in a float word, the same u32 zero-extended in a double word (decode by
// reinterpreting, never by value). Records and their large blocks start on 32-word boundaries; padding words are zero.
//
//   hdr      1         ncon | nefc << 8 | nlim << 16 | niter << 24 (u8 each; a wide layout: the low 8 bits of ncon and nefc)
//   flags    1         kTape* bits below
//   min_nu   1         T: the smallest core distance (dist + both radii) of a sphere / capsule self contact, +inf without one
//   reserved 1         0; a wide layout (maxcon or maxrows over 255, tape_wide): ncon >> 8 | (nefc >> 8) << 8, so a record whose
//                      counts fit 8 bits is the same bytes in either form
//   clamp    nv/32     bit d: dof d's actuator force at or past its range (implicitfast leaves its kd out of L_Q)
//   zone     rows/32   bit r: row r (limits first, then contacts in contact order, 4 pyramid rows each) QUADRATIC at a*
//   con      con/2     u16 per contact in row order, low half first: pair | slot << 9; kTapeConNone past ncon
//   qpos     nq        the substep's input
//   qvel     nv
//   qacc     nv        a*: the final Newton acceleration (also the next substep's warm start)
//   qacc_adv nv        a_adv = qH^-1 (qfrc_smooth + qfrc_constraint): qvel' = qvel + h a_adv
//   (pad to 32)
//   L_H      nv(nv+1)/2  chol(M + sum over QUADRATIC rows of D J'J) at a*'s zones (chol(M) with no rows), packed TRI(i, j)
//   (pad to 32)
//   L_Q      nv(nv+1)/2  chol(M + h kd on the unclamped actuated dofs), packed TRI(i, j); absent (LQ -1) for a body without
//                      implicitfast (the 14x: Euler, no actuator kd; tape_layout's lq false). The G1's record is unchanged.
//   (pad to 32)
//   POSE     7 npose   optional (npose > 0): the bodies' frames at the substep's
//                      input q, as L1 computed them and L2 used them: xpos [npose][3], then xquat [npose][4] (kernel P's hand
//                      order, so its pose writes can target this slot). xmat is not stored: forward and adjoint derive it from
//                      xquat with the same rounded helper. Present iff the flags carry kTapePose; npose 0 is NablaEngine's
//                      record word for word. Kept only if an A/B (recompute against read) shows read faster.
//   (pad to 32)
//   MUS      nmus      optional (nmus > 0; the muscle stage): lce_prev [nmus], each muscle's fibre length at the
//                      substep's input. Present iff the flags carry kTapeMus; nmus 0 leaves the record as above.
//   (pad to 32)
// The muscles' per-control-step values (the activation a_0 at the step's start and the excitation u, [nmus] each) are not in
// the substep records: they go in a separate per-control-step record, tape_ctl_layout / tape_ctl_pack below.
//
// Flags (NablaEngine's bit where the meaning is the same): kTapeOverflow (a capacity was exceeded: the record is not valid),
// kTapeNonconv (the iterations ran out before a stopping test held), kTapeSingular (min_nu < kTapeSingularNu), kTapeWarm (the
// warm start was kept), kTapeStalled (the line search returned alpha 0), kTapeImpactCap (the impact phase's sweeps reached the cap without
// meeting tolerance; set beside kTapeOverflow so readers can distinguish a capped impact from a contact or row overflow).
// NablaEngine's REFACT has no counterpart: our solve always refactors H at the final zones (newton.h), so L_H is never an
// incremental factor.
//
// The writer is one function for both sides: tape_pack(rec, layout, in, lane, nlanes) writes every word of the record, lane
// strided (GPU: lane 0..31 of the world's warp, nlanes 32, coalesced; CPU: lane 0, nlanes 1). Each word has exactly one
// writer, so the record is the same bits whatever nlanes is, and no word needs a prior memset. tape_pack_range writes the
// words in [w0, w1) only, with the same code (k_post: L_H at the solve's end, the rest after implicitfast, k_pre: POSE).
#include <cmath>
#include <cstdint>
#include <cstring>

#include "diffneusim/macros.h"
#if defined(D16_NV_GT64)
#include <cassert>   // (tape_pack_range's split-factor check)
#endif

namespace js::soft {

constexpr uint32_t kTapeOverflow = 1u << 0, kTapeNonconv = 1u << 9, kTapeSingular = 1u << 10, kTapeWarm = 1u << 12,
                   kTapeStalled = 1u << 13, kTapePose = 1u << 14, kTapeMus = 1u << 15, kTapeImpactCap = 1u << 16;
constexpr double kTapeSingularNu = 5e-3;   // m (NablaEngine's SINGULAR_NU)
constexpr uint32_t kTapeConNone = 0xFFFFu;
constexpr int kTapeAlign = 32;

struct TapeLayout {
  int nq, nv, ntri, maxcon, maxrows;
  int hdr, flags, min_nu, reserved, clamp, zone, con, qpos, qvel, qacc, qadv, LH, LQ, words;
  int n_clamp, n_zone, n_con;
  int npose, pose;   // the optional POSE block: npose bodies at word pose (-1 without it)
  int nmus, mus;     // the optional MUS block: nmus muscles' lce_prev at word mus (-1 without it)
};

DN_HOST_DEVICE constexpr int tape_ceil(int a, int b) { return (a + b - 1) / b; }

#if defined(D16_NV_GT64)   // a body whose limit mask needs more words than its dofs: the clamp words hold that mask on the 14x family's path.
// the factor blocks (L_H, L_Q) are the split storage's mwords words (::d16::split::WORDS), as the solve keeps them. Required: left at
// -1, ntri is -1 and tape_layout_ok false, so a reader that forgets them fails where the layout is checked
DN_HOST_DEVICE constexpr TapeLayout tape_layout(int nq, int nv, int maxcon, int maxrows, int npose = 0, int nmus = 0,
                                                      bool lq = true, int nlim = 0, int mwords = -1) {
#else
DN_HOST_DEVICE constexpr TapeLayout tape_layout(int nq, int nv, int maxcon, int maxrows, int npose = 0, int nmus = 0,
                                                      bool lq = true) {
#endif
  TapeLayout t{};
#if defined(D16_NV_GT64)
  t.nq = nq; t.nv = nv; t.ntri = mwords > 0 ? mwords : -1; t.maxcon = maxcon; t.maxrows = maxrows;
#else
  t.nq = nq; t.nv = nv; t.ntri = nv * (nv + 1) / 2; t.maxcon = maxcon; t.maxrows = maxrows;
#endif
  // at least 2 clamp words: the limit mask lives there, and l3.cuh and adj14.cuh read two of
  // them, so at NV <= 32 a second word would land on the zone block. NV 33..64 keeps ceil(nv / 32) = 2.
  t.n_clamp = nv <= 64 ? 2 : tape_ceil(nv, 32); t.n_zone = tape_ceil(maxrows, 32); t.n_con = tape_ceil(maxcon, 2);
#if defined(D16_NV_GT64)
  if (tape_ceil(nlim, 32) > t.n_clamp) t.n_clamp = tape_ceil(nlim, 32);
#endif
  int o = 0;
  t.hdr = o++; t.flags = o++; t.min_nu = o++; t.reserved = o++;
  t.clamp = o; o += t.n_clamp;
  t.zone = o; o += t.n_zone;
  t.con = o; o += t.n_con;
  t.qpos = o; o += nq;
  t.qvel = o; o += nv;
  t.qacc = o; o += nv;
  t.qadv = o; o += nv;
  o = tape_ceil(o, kTapeAlign) * kTapeAlign;
#if defined(D16_NV_GT64)   // (an invalid layout, ntri -1, keeps its blocks empty; tape_layout_ok refuses it)
  t.LH = o; o += t.ntri > 0 ? t.ntri : 0;
  o = tape_ceil(o, kTapeAlign) * kTapeAlign;
  t.LQ = -1;
  if (lq) { t.LQ = o; o += t.ntri > 0 ? t.ntri : 0; o = tape_ceil(o, kTapeAlign) * kTapeAlign; }
#else
  t.LH = o; o += t.ntri;
  o = tape_ceil(o, kTapeAlign) * kTapeAlign;
  t.LQ = -1;
  if (lq) { t.LQ = o; o += t.ntri; o = tape_ceil(o, kTapeAlign) * kTapeAlign; }
#endif
  t.npose = npose; t.pose = -1;
  if (npose > 0) { t.pose = o; o += 7 * npose; }
  o = tape_ceil(o, kTapeAlign) * kTapeAlign;
  t.nmus = nmus; t.mus = -1;
  if (nmus > 0) { t.mus = o; o += nmus; }
  t.words = tape_ceil(o, kTapeAlign) * kTapeAlign;
  return t;
}

// a wide layout: a capacity past the hdr's u8 counts, whose high bits go to the reserved word (tape_pack_range; tape_ncon / tape_nefc)
DN_HOST_DEVICE constexpr bool tape_wide(const TapeLayout& t) { return t.maxcon > 255 || t.maxrows > 255; }

// the field widths the packing assumes (pair 9 bits, slot 7, the counts: u8, or 16 bits in a wide layout's hdr + reserved,
// clamp <= 2 words)
DN_HOST_DEVICE constexpr bool tape_layout_ok(const TapeLayout& t, int npair) {
#if defined(D16_NV_GT64)   // the dofs are u8 fields nowhere in the record past the clamp mask's words; the factors' split words given
  return t.nv <= 255 && t.ntri > 0 && npair <= 512 && t.maxcon <= 255 && t.maxrows <= 1023;
#else
  return t.nv <= 64 && npair <= 512 && t.maxcon <= 255 && t.maxrows <= 1023;
#endif
}

// a record's counts from its hdr and reserved words (the reserved word is 0 in a narrow layout)
DN_HOST_DEVICE constexpr int tape_ncon(uint32_t hdr, uint32_t res) { return static_cast<int>((hdr & 255u) | (res & 255u) << 8); }
DN_HOST_DEVICE constexpr int tape_nefc(uint32_t hdr, uint32_t res) { return static_cast<int>(((hdr >> 8) & 255u) | ((res >> 8) & 255u) << 8); }

// One substep's record content, as the producer holds it (S: its scalar; the record's T may be narrower: rounded on store)
template <class S> struct TapeIn {
  int ncon = 0, nefc = 0, nlim = 0, niter = 0;
  uint32_t flags = 0;
  S min_nu = S(0);              // the caller stores +inf (or any value >= 1e30, mapped to +inf) without a self contact
  const int* clamp = nullptr;   // [nv] nonzero: clamped
  const int* zone = nullptr;    // [nefc] nonzero: QUADRATIC
  const int* con_pair = nullptr;
  const int* con_slot = nullptr;   // [ncon]
  const S* q = nullptr; const S* v = nullptr; const S* a_star = nullptr; const S* a_adv = nullptr;   // [nq], [nv] x 3
  const S* L_H = nullptr; const S* L_Q = nullptr;   // lower triangles: ld 0 packed TRI(i, j); else full storage, row stride ld
  int ld_H = 0, ld_Q = 0;
  const S* xpos = nullptr; const S* xquat = nullptr;   // the POSE block's source: [npose][3], [npose][4] (layout npose > 0)
  // optional sources in the forms k_post holds them (used when not null, instead of the arrays
  // above): the clamp and zone bit words ([n_clamp], [ceil(nefc / 32)]; zone bits past nefc are masked here), and the hand's
  // conmeta words (hand.h; words of the record's scalar, read bitwise; bits 0-11 = pair | slot << 9 are the tape's entry)
  const uint32_t* clamp_bits = nullptr;
  const uint32_t* zone_bits = nullptr;
  const S* con_meta = nullptr;
  const S* lce_prev = nullptr;   // the MUS block's source: [nmus] (layout nmus > 0)
};

// A tape word's store. JS_TAPE_STREAM (a build's choice; the 14x binding defines it, the G1's does not): an evict-first store
// (st.global.cs): the tape is written once per step and read only in the backward, so it should not evict the next kernel's
// working set from L2. Otherwise a plain store (the G1's record, unchanged).
template <class X> DN_HOST_DEVICE inline void tape_st(X* p, X v) {
#if defined(__CUDA_ARCH__) && defined(JS_TAPE_STREAM)
  __stcs(p, v);
#else
  *p = v;
#endif
}

template <class T> struct TapeWord;
template <> struct TapeWord<float> { using U = uint32_t; };
template <> struct TapeWord<double> { using U = uint64_t; };

template <class T> DN_HOST_DEVICE inline void tape_put_u(T* rec, int w, uint32_t v) {
  using U = typename TapeWord<T>::U;
  const U u = static_cast<U>(v);
#ifdef __CUDA_ARCH__
  tape_st(reinterpret_cast<U*>(rec) + w, u);
#else
  std::memcpy(rec + w, &u, sizeof(U));
#endif
}

template <class T> DN_HOST_DEVICE inline uint32_t tape_get_u(const T* rec, int w) {
  using U = typename TapeWord<T>::U;
  U u;
#ifdef __CUDA_ARCH__
  u = reinterpret_cast<const U*>(rec)[w];
#else
  std::memcpy(&u, rec + w, sizeof(U));
#endif
  return static_cast<uint32_t>(u);
}

// row i of the packed lower triangle that holds entry k (exact: the float estimate is corrected by integer steps)
DN_HOST_DEVICE inline int tri_row(int k) {
  int i = static_cast<int>((sqrtf(8.f * static_cast<float>(k) + 1.f) - 1.f) * 0.5f);
  while (i > 0 && i * (i + 1) / 2 > k) --i;
  while ((i + 1) * (i + 2) / 2 <= k) ++i;
  return i;
}

template <class S> DN_HOST_DEVICE inline uint32_t tape_flags(bool overflow, bool ran_out, bool warm, bool stalled, S min_nu) {
  return (overflow ? kTapeOverflow : 0u) | (ran_out ? kTapeNonconv : 0u) | (min_nu < S(kTapeSingularNu) ? kTapeSingular : 0u) |
         (warm ? kTapeWarm : 0u) | (stalled ? kTapeStalled : 0u);
}

template <class T, class S>
DN_HOST_DEVICE inline void tape_pack_range(T* rec, const TapeLayout& t, const TapeIn<S>& in, int w0, int w1, int lane,
                                                 int nlanes) {
  // each section's loop runs over its words inside [w0, w1); the code per word is the same as a whole-record pack
  auto lo = [&](int a) { return a > w0 ? a : w0; };
  auto hi = [&](int b) { return b < w1 ? b : w1; };
  // scalars and bit words (each word one writer)
  for (int w = lo(0) + lane; w < hi(t.qpos); w += nlanes) {
    if (w == t.hdr && tape_wide(t)) {   // (a constant in a kernel's layout: the narrow form below compiles as it did)
      tape_put_u(rec, w, (static_cast<uint32_t>(in.ncon) & 255u) | (static_cast<uint32_t>(in.nefc) & 255u) << 8 |
                             static_cast<uint32_t>(in.nlim) << 16 | static_cast<uint32_t>(in.niter) << 24);
    } else if (w == t.hdr) {
      tape_put_u(rec, w, static_cast<uint32_t>(in.ncon) | static_cast<uint32_t>(in.nefc) << 8 |
                             static_cast<uint32_t>(in.nlim) << 16 | static_cast<uint32_t>(in.niter) << 24);
    } else if (w == t.flags) {
      tape_put_u(rec, w, in.flags | (t.npose > 0 ? kTapePose : 0u) | (t.nmus > 0 ? kTapeMus : 0u));
    } else if (w == t.min_nu) {
      tape_st(rec + w, in.min_nu >= S(1e30) ? static_cast<T>(INFINITY) : static_cast<T>(in.min_nu));
    } else if (w == t.reserved && tape_wide(t)) {
      tape_put_u(rec, w, static_cast<uint32_t>(in.ncon) >> 8 | (static_cast<uint32_t>(in.nefc) >> 8) << 8);
    } else if (w == t.reserved) {
      tape_put_u(rec, w, 0u);
    } else if (w < t.zone) {   // clamp
      const int b0 = 32 * (w - t.clamp);
      uint32_t bits = 0;
      if (in.clamp_bits) bits = in.clamp_bits[w - t.clamp];
      else for (int k = 0; k < 32 && b0 + k < t.nv; ++k) bits |= (in.clamp[b0 + k] ? 1u : 0u) << k;
      tape_put_u(rec, w, bits);
    } else if (w < t.con) {   // zone
      const int r0 = 32 * (w - t.zone);
      uint32_t bits = 0;
      if (in.zone_bits) {
        if (r0 < in.nefc) bits = in.zone_bits[w - t.zone] & (in.nefc - r0 >= 32 ? 0xFFFFFFFFu : (1u << (in.nefc - r0)) - 1u);
      } else {
        for (int k = 0; k < 32 && r0 + k < in.nefc; ++k) bits |= (in.zone[r0 + k] ? 1u : 0u) << k;
      }
      tape_put_u(rec, w, bits);
    } else {   // con: entries 2e (low half) and 2e + 1
      const int e = 2 * (w - t.con);
      uint32_t lo_e = kTapeConNone, hi_e = kTapeConNone;
      if (in.con_meta) {
        if (e < in.ncon) lo_e = tape_get_u(in.con_meta, e) & 0xFFFu;
        if (e + 1 < in.ncon) hi_e = tape_get_u(in.con_meta, e + 1) & 0xFFFu;
      } else {
        if (e < in.ncon) lo_e = static_cast<uint32_t>(in.con_pair[e]) | static_cast<uint32_t>(in.con_slot[e]) << 9;
        if (e + 1 < in.ncon) hi_e = static_cast<uint32_t>(in.con_pair[e + 1]) | static_cast<uint32_t>(in.con_slot[e + 1]) << 9;
      }
      tape_put_u(rec, w, lo_e | hi_e << 16);
    }
  }
  // vectors (and the padding up to L_H)
  for (int w = lo(t.qpos) + lane; w < hi(t.LH); w += nlanes) {
    if (w < t.qvel) tape_st(rec + w, static_cast<T>(in.q[w - t.qpos]));
    else if (w < t.qacc) tape_st(rec + w, static_cast<T>(in.v[w - t.qvel]));
    else if (w < t.qadv) tape_st(rec + w, static_cast<T>(in.a_star[w - t.qacc]));
    else if (w < t.qadv + t.nv) tape_st(rec + w, static_cast<T>(in.a_adv[w - t.qadv]));
    else tape_put_u(rec, w, 0u);
  }
  // the two factors, the POSE and MUS blocks (and their padding)
  for (int w = lo(t.LH) + lane; w < hi(t.words); w += nlanes) {
    if (t.nmus > 0 && w >= t.mus) {
      const int k = w - t.mus;
      if (k < t.nmus) tape_st(rec + w, static_cast<T>(in.lce_prev[k]));
      else tape_put_u(rec, w, 0u);
      continue;
    }
    if (t.npose > 0 && w >= t.pose) {
      const int k = w - t.pose;
      if (k < 3 * t.npose) tape_st(rec + w, static_cast<T>(in.xpos[k]));
      else if (k < 7 * t.npose) tape_st(rec + w, static_cast<T>(in.xquat[k - 3 * t.npose]));
      else tape_put_u(rec, w, 0u);
      continue;
    }
    const bool H = t.LQ < 0 || w < t.LQ;   // no L_Q: every factor word past L_H is padding (k >= ntri)
    const int k = w - (H ? t.LH : t.LQ);
    if (k >= t.ntri) { tape_put_u(rec, w, 0u); continue; }
#if defined(D16_NV_GT64)   // a factor block holds the split storage's words in their own order; a dense writer (ld > 0) has no place in it
    const S* L = H ? in.L_H : in.L_Q;
    assert((H ? in.ld_H : in.ld_Q) == 0 && "phase B: the tape's factors are the split words (ld 0)");
    tape_st(rec + w, static_cast<T>(L[k]));
#else
    const int i = tri_row(k), j = k - i * (i + 1) / 2;
    const S* L = H ? in.L_H : in.L_Q;
    const int ld = H ? in.ld_H : in.ld_Q;
    tape_st(rec + w, static_cast<T>(ld == 0 ? L[k] : L[static_cast<size_t>(i) * ld + j]));
#endif
  }
}

template <class T, class S>
DN_HOST_DEVICE inline void tape_pack(T* rec, const TapeLayout& t, const TapeIn<S>& in, int lane, int nlanes) {
  tape_pack_range(rec, t, in, 0, t.words, lane, nlanes);
}

// The muscles' per-control-step record [world][words]: a_0 [nmus] (the activation at the control step's start), then u [nmus]
// (the excitation the step holds), padded to 32 words. One per world and control step, beside the substep records.
struct TapeCtlLayout { int nmus, a0, u, words; };
DN_HOST_DEVICE constexpr TapeCtlLayout tape_ctl_layout(int nmus) {
  return TapeCtlLayout{nmus, 0, nmus, tape_ceil(2 * nmus, kTapeAlign) * kTapeAlign};
}
template <class T, class S>
DN_HOST_DEVICE inline void tape_ctl_pack(T* rec, const TapeCtlLayout& c, const S* a0, const S* u, int lane, int nlanes) {
  for (int w = lane; w < c.words; w += nlanes) {
    if (w < c.u) tape_st(rec + w, static_cast<T>(a0[w]));
    else if (w < c.u + c.nmus) tape_st(rec + w, static_cast<T>(u[w - c.u]));
    else tape_put_u(rec, w, 0u);
  }
}

}  // namespace js::soft
