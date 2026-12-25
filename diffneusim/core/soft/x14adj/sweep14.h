#pragma once
// A phase B body's UP as one fused level sweep, behind the body
// macro D16_BODY_UP_SWEEP. tree14_adj.h includes this file only under the macro, and tree14_up then calls t14_up_sweep in
// place of the tree scans' gathers (the 14x's and G1's tokens are unchanged).
//   The levels deepest first, one body per lane (the 416: at most 10 on a level, the fingers), one X14_SYNC per level. A body's visit:
//   1. its own words: LOCAL's cotangents and the rows' deposits (unchanged, before UP);
//   2. its children's 30 words, child by child in body order: each child's words carry its subtree sums and its contributions to this body;
//   3-7. tree14_up's per-slot setup, ao, al / lo / vo / voa, w / lw / wa and wrench bodies for this body, in that order (the segments between
//        `// UPSEG <stage>` and `// UPSEG end` are copies of tree14_up's, checked by a development script with a closed, counted
//        list of normalizations), with (ii) ao's and al's cw combined before one deposit and (iii) R = qmat(xquat[b]) computed once per body;
//   8. its contributions to its parent (cal, cw, cwa, clw, cr) added into its own words, after every read of them.
//   The root at level 0 (lane 0): its children's words, then tree14_up's two root blocks on its own row (it already holds its subtree totals).
// Pull, not push: siblings share a parent at one level, so a pull keeps one writer per row. Race-free and deterministic: a lane writes only
// its body's acc row and its expanded dofs' vb / xb; it reads its children's rows, finished before the previous level's sync, and its parent's
// DOWN chains, read-only in UP. The children table is generated (MD::kKidB14 / MD::gKidB14): nothing to upload.
// X14ADJ_PLANT 62 (the gates' planted-bug build only): level 19's bodies skip their children's words; 63: a body's T += cr runs before its
// wrench reads T, so it reads its own contribution to its parent back.
#include "x14adj_common.h"
#include "scan14.h"
#if !defined(D16_NV_GT64) || !defined(D16_BODY_UP_SWEEP)
#error "sweep14.h: the fused level sweep is a phase B body's UP (D16_BODY_UP_SWEEP, built with -DD16_NV_GT64)"
#endif
#if defined(D16_BODY_SLIDE)   // its UPSEG copies predate tree14_up's slide channel
#error "sweep14.h: the fused level sweep has no slide channel (mirror tree14_up's slide edits into the UPSEG copies first)"
#endif
#if defined(D16_BODY_NOFREE_ROOT)   // its UPSEG copies of the root blocks are the free root's
#error "sweep14.h: the fused level sweep has the free root's blocks only (mirror tree14_up's non-free root blocks first)"
#endif
#ifndef X14ADJ_PLANT
#define X14ADJ_PLANT 0
#endif

namespace d16::x14adj {

// ---- the tables, and their checks at compile time: the children table is kParent's children in body order; a child is one level below its
// parent; level 0 is the root alone; a level fits the lanes
constexpr int t14s_kid_ce(int b, int j) {
  const unsigned u = (static_cast<unsigned>(MD::kKidB14[b][j >> 2]) >> (8 * (j & 3))) & 0xFFu;
  return u >= 128u ? static_cast<int>(u) - 256 : static_cast<int>(u);
}
constexpr bool t14s_tables_ok() {
  int lev[NB] = {};
  for (int b = 0; b < NB; ++b) lev[b] = -1;
  if (MD::kLevOff[0] != 0 || MD::kLevOff[1] != 1 || MD::kLevBody[0] != 1 || MD::kLevOff[NLEV] != NB - 1) return false;
  for (int l = 0; l < NLEV; ++l) {
    if (MD::kLevOff[l + 1] - MD::kLevOff[l] > 32) return false;
    for (int i = MD::kLevOff[l]; i < MD::kLevOff[l + 1]; ++i) lev[MD::kLevBody[i]] = l;
  }
  for (int c = 2; c < NB; ++c)
    if (lev[c] != lev[MD::kParent[c]] + 1) return false;
  for (int b = 0; b < NB; ++b) {
    int j = 0;
    for (int c = 2; c < NB; ++c)
      if (MD::kParent[c] == b) {
        if (j >= 8 || t14s_kid_ce(b, j) != c) return false;
        ++j;
      }
    for (; j < 8; ++j)
      if (t14s_kid_ce(b, j) != -1) return false;
  }
  return true;
}
static_assert(NB <= 127, "sweep14: a child is one signed byte");
static_assert(t14s_tables_ok(), "sweep14: the generated children table (kKidB14) or the levels do not match kParent (regenerate the body header)");
#if X14ADJ_PLANT == 62
constexpr bool t14s_plant62_ok() {   // the plant's level holds bodies that have children (else it plants nothing)
  if (NLEV <= 19) return false;
  for (int i = MD::kLevOff[19]; i < MD::kLevOff[20]; ++i)
    if (t14s_kid_ce(MD::kLevBody[i], 0) < 0) return false;
  return true;
}
static_assert(t14s_plant62_ok(), "sweep14: plant 62's level 19 must hold bodies with children");
#endif

DN_HOST_DEVICE inline int t14s_levoff(int l) {
#if defined(__CUDA_ARCH__)
  return __ldg(&MD::gLevOff[l]);
#else
  return MD::kLevOff[l];
#endif
}
DN_HOST_DEVICE inline int t14s_levbody(int i) {
#if defined(__CUDA_ARCH__)
  return __ldg(&MD::gLevBody[i]);
#else
  return MD::kLevBody[i];
#endif
}
DN_HOST_DEVICE inline int t14s_parent(int b) {
#if defined(__CUDA_ARCH__)
  return __ldg(&MD::gParent[b]);
#else
  return MD::kParent[b];
#endif
}
DN_HOST_DEVICE inline int t14s_kidw(int b, int w) {
#if defined(__CUDA_ARCH__)
  return __ldg(&MD::gKidB14[b][w]);
#else
  return MD::kKidB14[b][w];
#endif
}
// the root's own row: it already holds its subtree totals (tree14_up's t14_root_tot sums its own and its children's)
template <class T, int KS> DN_HOST_DEVICE inline void t14s_root_own(const T (*acc)[KS], int o, T* out) {
  for (int k = 0; k < 3; ++k) out[k] = acc[1][o + k];
}
// step 2: body b's children's words into its own, child by child in body order
template <class T> DN_HOST_DEVICE inline void t14s_pull(Tree14<T>& s, int b) {
  T* g = s.acc[b];
  const int kw0 = t14s_kidw(b, 0), kw1 = t14s_kidw(b, 1);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
  for (int j = 0; j < 8; ++j) {
    const int c = t14_dj(j < 4 ? kw0 : kw1, j & 3);
    if (c >= 0)
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
      for (int k = 0; k < kMsg; ++k) g[k] = g[k] + s.acc[c][k];
  }
}

// one body's visit at level l (b >= 2)
template <class T> DN_HOST_DEVICE inline void t14s_body(Tree14<T>& s, const T* V, int b, int l) {
  (void)l;
  if (X14ADJ_PLANT != 62 || l != 19) t14s_pull<T>(s, b);
  const int p = t14s_parent(b), jt = X14T(Jtype)[b], e0 = X14T(J0)[b];
  T* g = s.acc[b];
  T rr[3], sw[3], swa[3], swl[3], rbar[3];
  // UPSEG setup
    const T* bv = bodyv(V, b);
    const T pos[3] = {bv[0], bv[1], bv[2]};
    T sl[3], sla[3], sll[3], R[9], Rp[9];
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    qmat(s.xquat[p], Rp);
    mv(Rp, pos, rr);
    mv(R, sl, sw); mv(R, sla, swa); mv(R, sll, swl);
    for (int k = 0; k < 3; ++k) rbar[k] = T(0);
  // UPSEG end
  // UPSEG ao
    const T* ab = s.acc[b] + kMAO;
    T cal[3] = {T(0), T(0), T(0)}, cw[3] = {T(0), T(0), T(0)};
    add_crs(cal, rr, ab);           // alpbar += r x aobar
    add_crs(rbar, ab, s.al[p]);     // rbar += aobar x alp
    wwr_bar(s.w[p], rr, ab, cw, rbar);
  // UPSEG end
  // UPSEG al
    T cwa[3] = {T(0), T(0), T(0)}, clw[3] = {T(0), T(0), T(0)};
    add_crs(cw, rr, g + kMVO);          // wpbar += r x vobar
    add_crs(rbar, g + kMVO, s.w[p]);    // rbar += vobar x wp
    add_crs(cwa, rr, g + kMVOA);        // wapbar += r x voabar
    add_crs(rbar, g + kMVOA, s.wa[p]);  // rbar += voabar x wap
    add_crs(cw, sw, g + kMAL);          // wpbar += sw x albar
    add_crs(clw, rr, g + kMLO);         // lwpbar += r x lobar
    add_crs(rbar, g + kMLO, s.lw[p]);   // rbar += lobar x lwp
  // UPSEG end
  // UPSEG w
    T swb[3], swab[3], swlb[3], Wt[3] = {T(0), T(0), T(0)}, rv[3], cr[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < 3; ++k) { swb[k] = g[kMW + k]; swab[k] = g[kMAL + k] + g[kMWA + k]; swlb[k] = g[kMLW + k]; }
    add_crs(swb, g + kMAL, s.w[p]);   // swbar += albar x wp
    if (X14ADJ_PLANT != 21) { add_crs(Wt, sw, swb); add_crs(Wt, swa, swab); add_crs(Wt, swl, swlb); }
    mtv(R, swb, rv);
    if (jt == 3) {
      const T* bv = bodyv(V, b);
      const T ax[3] = {bv[7], bv[8], bv[9]};
      s.vb[e0] = dot3(ax, rv);
    } else {
      for (int k = 0; k < 3; ++k) s.vb[e0 + k] = rv[k];
    }
    for (int k = 0; k < 3; ++k) g[kMT + k] = g[kMT + k] + Wt[k];
    if (X14ADJ_PLANT != 23) add_crs(cr, rr, rbar);   // r is attached to the parent's frame: its couple
  // UPSEG end
  if (X14ADJ_PLANT == 63)
    for (int k = 0; k < 3; ++k) g[kMT + k] = g[kMT + k] + cr[k];
  // UPSEG wrench
    T xo[3], tb[3];
    for (int k = 0; k < 3; ++k) xo[k] = s.xpos[b][k] - s.xpos[1][k];
    crs(xo, g + kMF, tb);   // the torque about the joint point x_b: Wt - (x_b - O) x Wf
    for (int k = 0; k < 3; ++k) tb[k] = g[kMT + k] - tb[k];
    if (jt == 3) {
      const T* bv = bodyv(V, b);
      const T ax[3] = {bv[7], bv[8], bv[9]};
      T aw[3];
      mv(R, ax, aw);
      s.xb[e0] = dot3(aw, tb);
    } else {
      for (int k = 0; k < 3; ++k) s.xb[e0 + k] = R[k] * tb[0] + R[3 + k] * tb[1] + R[6 + k] * tb[2];
    }
  // UPSEG end
  // UPSEG adds (step 8: this body's contributions to its parent, into its own words after every read of them)
  for (int k = 0; k < 3; ++k) {
    g[kMAL + k] = g[kMAL + k] + cal[k];
    g[kMW + k] = g[kMW + k] + cw[k];
    g[kMWA + k] = g[kMWA + k] + cwa[k];
    g[kMLW + k] = g[kMLW + k] + clw[k];
    if (X14ADJ_PLANT != 63) g[kMT + k] = g[kMT + k] + cr[k];
  }
  // UPSEG end
}

// the root (body 1) at level 0: its children's words, then tree14_up's two root blocks on its own row
template <class T> DN_HOST_DEVICE inline void t14s_root(Tree14<T>& s, const T* V) {
  t14s_pull<T>(s, 1);
  {
  // UPSEG root_w
    const int b = 1, e0 = X14T(J0)[b];
    T sl[3], sla[3], sll[3], R[9], rsw[3], rswa[3], rswl[3], swb[3], swab[3], swlb[3], t1[3], t2[3], Wt[3] = {T(0), T(0), T(0)};
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    mv(R, sl, rsw); mv(R, sla, rswa); mv(R, sll, rswl);
    t14s_root_own<T, kMsg>(s.acc, kMW, swb);
    t14s_root_own<T, kMsg>(s.acc, kMAL, t1); t14s_root_own<T, kMsg>(s.acc, kMWA, t2);
    for (int k = 0; k < 3; ++k) swab[k] = t1[k] + t2[k];
    t14s_root_own<T, kMsg>(s.acc, kMLW, swlb);
    if (X14ADJ_PLANT != 21) { add_crs(Wt, rsw, swb); add_crs(Wt, rswa, swab); add_crs(Wt, rswl, swlb); }
    T rv[3], vo[3];
    mtv(R, swb, rv);
    t14s_root_own<T, kMsg>(s.acc, kMVO, vo);
    for (int k = 0; k < 3; ++k) { s.vb[e0 + k] = vo[k]; s.vb[e0 + 3 + k] = rv[k]; s.acc[b][kMT + k] = s.acc[b][kMT + k] + Wt[k]; }
  // UPSEG end
  }
  {
  // UPSEG root_wrench
    const int e0 = X14T(J0)[1];
    T R[9], Wf[3], Wt[3];
    qmat(s.xquat[1], R);
    t14s_root_own<T, kMsg>(s.acc, kMF, Wf); t14s_root_own<T, kMsg>(s.acc, kMT, Wt);
    for (int k = 0; k < 3; ++k) {
      s.xb[e0 + k] = Wf[k];   // translation: the force
      s.xb[e0 + 3 + k] = R[k] * Wt[0] + R[3 + k] * Wt[1] + R[6 + k] * Wt[2];   // (R e_k) . torque (about O = x_root)
    }
  // UPSEG end
  }
}

// UP's setup through the wrench as one sweep (tree14_up's reduction follows, unchanged). The device: one body per lane, the level loop rolled
// (m2's form 6, as timed); the host: a level's bodies in order, the same per-body arithmetic.
template <class T> DN_HOST_DEVICE inline void t14_up_sweep(Tree14<T>& s, const T* V, int lane) {
  (void)lane;
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
  for (int l = NLEV - 1; l >= 0; --l) {
    const int o0 = t14s_levoff(l), cnt = t14s_levoff(l + 1) - o0;
#if defined(__CUDA_ARCH__)
    if (lane < cnt) {
      const int b = t14s_levbody(o0 + lane);
#else
    for (int i = 0; i < cnt; ++i) {
      const int b = t14s_levbody(o0 + i);
#endif
      if (b >= 2) t14s_body<T>(s, V, b, l);
      else t14s_root<T>(s, V);
    }
    X14_SYNC();
  }
}

}  // namespace d16::x14adj
