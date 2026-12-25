#pragma once
// Host-side upload of a muscle case's tables for k_mus / muscle_adj / muscle_adj_taped: the case the muscle
// export writes (52 arrays in a fixed order; the tables, in case_tables.TABLE's order, are a[0..42]
// and the perm a[51]), plus the per-entry records built here as the model build makes them. Shared by the test
// binding, the adjoint test binding and the engine binding, so every caller builds the same tables.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "k_mus.cuh"
#include "mus_case_fits.h"
#if defined(D16_BODY_ROW_CF)
#include "mus_row_cf.h"   // the row's closed form: the entry codes (no CUDA dependency)
#endif
#if defined(D16_BODY_MUS_SPLIT)
#include "mus_classes.h"   // the muscle split's host derivation (no CUDA dependency)
#endif
#if defined(D16_BODY_PATH_POLY) || defined(D16_BODY_PATH_PIECES)
#include <cmath>
#endif

namespace js::soft::gpu {

// dims, in case_tables.bind_dims' order
enum MusDim { kMusNQ, kMusNV, kMusNM, kMusNSITE, kMusNSLOT, kMusNLEV, kMusNROUND, kMusNNZ, kMusNJE, kMusNSEED, kMusNGENT, kMusNW, kMusKD };

// device allocations freed together; up(h, n) copies n elements from the host (h null: uninitialized)
struct MusPool {
  std::vector<void*> p;
  MusPool() = default;
  MusPool(const MusPool&) = delete;
  MusPool& operator=(const MusPool&) = delete;
  ~MusPool() { for (void* x : p) cudaFree(x); }
  template <class X> X* up(const void* h, size_t n) {
    X* d = nullptr;
    if (cudaMalloc(&d, n * sizeof(X) + 64) != cudaSuccess) return nullptr;
    p.push_back(d);
    if (h && n) cudaMemcpy(d, h, n * sizeof(X), cudaMemcpyHostToDevice);
    return d;
  }
};

// MusBall's host lists (k_mus.cuh): muscle m's joint entries on a ball, in entry order, as (jent_slot[e], vadr[jent_body[e]]).
// The engine binding and mus_upload_tables both build them here. KMUS_BALL_PLANT 1 (gate builds only) drops each muscle's last
// ball entry, which the bitwise gate must catch.
#ifndef KMUS_BALL_PLANT
#define KMUS_BALL_PLANT 0
#endif
inline void mus_ball_list(int nm, const int* jent_off, const int* jent_body, const int* jent_slot, const int* body_jtype,
                          const int* vadr, std::vector<int>& off, std::vector<int>& sv) {
  off.assign(static_cast<size_t>(nm) + 1, 0);
  sv.clear();
  for (int m = 0; m < nm; ++m) {
    int last = -1;
    for (int e = jent_off[m]; e < jent_off[m + 1]; ++e)
      if (body_jtype[jent_body[e]] == js::soft::kMJBall) last = e;
    int prev = -1, hits = 0;
    for (int e = jent_off[m]; e < jent_off[m + 1]; ++e) {
      if (body_jtype[jent_body[e]] != js::soft::kMJBall) continue;
      if (KMUS_BALL_PLANT == 1 && e == last) continue;
      if (e <= prev) { std::fprintf(stderr, "mus_ball_list: muscle %d entry %d out of order\n", m, e); std::abort(); }
      prev = e;
      sv.push_back(jent_slot[e]);
      sv.push_back(vadr[jent_body[e]]);
    }
    off[static_cast<size_t>(m) + 1] = static_cast<int>(sv.size() / 2);
    // the list's length equals the old loop's ball hits, counted independently (a duplicated or moved entry would
    // leave the outputs bitwise, since its writes repeat or land on distinct slots, so it must fail here instead)
    for (int e = jent_off[m]; e < jent_off[m + 1]; ++e) hits += body_jtype[jent_body[e]] == js::soft::kMJBall ? 1 : 0;
    const int len = off[static_cast<size_t>(m) + 1] - off[static_cast<size_t>(m)];
    if (len != hits - (KMUS_BALL_PLANT == 1 && hits > 0 ? 1 : 0)) {
      std::fprintf(stderr, "mus_ball_list: muscle %d lists %d ball entries, the tables have %d\n", m, len, hits);
      std::abort();
    }
  }
}

#ifdef D16_X14_MILLARD
// The Millard 2013 case's eleven arrays (the export appends them for a Millard model; case_tables.MILLARD, in this
// order): law [3] (kLawMillard, K sets, NC curves: 4 per set, then the muscles' own passive curves), mset [nm], pen_h, lce_min,
// pfl_a, pfl_b [nm], mc_i [NC][2], mc_f [NC][8], mc_knot [nk][3], mc_sinmax [K], pfl_curve [nm]. Checked on the host (the kernels
// carry no device asserts): the law, every muscle's set and passive curve in range, every curve at least 2 knots inside the knot
// array. Returns K, NC and the knot count nk.
inline void mus_millard_check(int nm, const int* law, const int* mset, const int* mc_i, const int* pfl_curve, int& K, int& NC, int& nk) {
  if (law[0] != kLawMillard || law[1] < 1 || law[2] < 4 * law[1]) {
    std::fprintf(stderr, "mus_millard_check: law %d, %d sets, %d curves\n", law[0], law[1], law[2]); std::abort();
  }
  K = law[1]; NC = law[2];
  nk = 0;
  for (int i = 0; i < NC; ++i) {
    if (mc_i[2 * i] < 0 || mc_i[2 * i + 1] < 2) { std::fprintf(stderr, "mus_millard_check: curve %d\n", i); std::abort(); }
    if (mc_i[2 * i] + mc_i[2 * i + 1] > nk) nk = mc_i[2 * i] + mc_i[2 * i + 1];
  }
  for (int m = 0; m < nm; ++m) {
    if (mset[m] < 0 || mset[m] >= K) { std::fprintf(stderr, "mus_millard_check: muscle %d set %d of %d\n", m, mset[m], K); std::abort(); }
    const bool own = pfl_curve[m] >= 4 * K && pfl_curve[m] < NC, set = pfl_curve[m] == 4 * mset[m] + kMCurvePFL;
    if (!own && !set) { std::fprintf(stderr, "mus_millard_check: muscle %d passive curve %d\n", m, pfl_curve[m]); std::abort(); }
  }
}

// The Millard knots as cell records (MuscleTables::mc_cell, muscle.h MKnotCell): cell k holds knots k and k + 1 (y, dy/dx, d2y/dx2
// each) and two zero words, 8 values, so a lookup reads its cell in one aligned 32-byte record. A curve's cells are its first n - 1
// knots', so the second half of a curve's last knot's cell (the next curve's first knot, or zeros after the last knot) is never read.
template <class T> std::vector<T> mus_millard_cells(int nk, const T* knot) {
  std::vector<T> c(8 * static_cast<size_t>(nk), T(0));
  for (int k = 0; k < nk; ++k)
    for (int j = 0; j < 3; ++j) {
      c[8 * static_cast<size_t>(k) + j] = knot[3 * static_cast<size_t>(k) + j];
      if (k + 1 < nk) c[8 * static_cast<size_t>(k) + 3 + j] = knot[3 * static_cast<size_t>(k + 1) + j];
    }
  return c;
}
#endif
#if defined(D16_BODY_PATH_POLY)
// The polynomial paths' eight arrays (case_tables.POLY, in this order: pp_off [nm + 1], pp_var [nm + 1], pv_kind, pv_q, pv_slot [nvar],
// pv_box [nvar][2], pp_exp [nterm][kPolyNV], pp_coef [nterm]; muscle.h section 2p), checked on the host (the kernels trust them):
// nvar = pp_var[nm], nterm = pp_off[nm]; the arrays' dtypes and sizes are the caller's to check against them. Returns null, or what is
// wrong with at the muscle, variable or term. The box limits are compared in T, so a box at a limit passes in float32 as in float64
template <class T>
inline const char* mus_poly_check(int nm, int nq, const int* row_off, const int* off, const int* var, const int* kind, const int* qv,
                                  const int* slot, const T* box, const int* ex, const T* coef, int& at) {
  auto bad = [&at](const char* what, int i) { at = i; return what; };
  const T mid_max = static_cast<T>(1.4707963267948966), pi = static_cast<T>(3.141592653589793);
  if (off[0] != 0 || var[0] != 0) return bad("the offsets start at 0", 0);
  for (int m = 0; m < nm; ++m)   // every offset first: the loops below index up to them
    if (off[m + 1] < off[m] || var[m + 1] < var[m]) return bad("the offsets ascend", m);
  for (int m = 0; m < nm; ++m) {
    const int nt = off[m + 1] - off[m], nv = var[m + 1] - var[m], nd = row_off[m + 1] - row_off[m];
    if ((nt > 0) != (nv > 0) || nv > D16_BODY_PATH_POLY_NV) return bad("a muscle with terms has 1 to D16_BODY_PATH_POLY_NV variables", m);
    for (int v = var[m]; v < var[m + 1]; ++v) {
      const int k = kind[v];
      const T lo = box[2 * v], hi = box[2 * v + 1];
      if (k < -1 || k > 2) return bad("a variable's kind is -1 (a hinge) or a ball's angle 0..2", v);
      if (qv[v] < 0 || qv[v] + (k < 0 ? 1 : 4) > nq) return bad("a variable's q index", v);
      if (slot[v] < 0 || slot[v] + (k < 0 ? 1 : 3) > nd) return bad("a variable's row slot", v);
      if (!(std::isfinite(lo) && std::isfinite(hi) && lo < hi)) return bad("a variable has a finite box with lo < hi", v);
      if (k == 1 && !(lo >= -mid_max && hi <= mid_max))
        return bad("a ball's middle angle's box keeps 0.1 rad inside +-pi/2 (model/mjcf.py POLY_POLE_MARGIN)", v);
      if ((k == 0 || k == 2) && !(lo >= -pi && hi <= pi)) return bad("a ball's angle 0 or 2 has its box inside [-pi, pi]", v);
      for (int w = var[m]; w < v; ++w)
        if (qv[w] == qv[v] && kind[w] == k) return bad("a variable is given twice", v);
      bool mid = k < 0;
      for (int w = var[m]; w < var[m + 1]; ++w) mid = mid || (qv[w] == qv[v] && kind[w] == 1);
      if (!mid) return bad("a ball's angle 0 or 2 needs its middle angle as a variable", v);
    }
    for (int tt = off[m]; tt < off[m + 1]; ++tt) {
      int deg = 0;
      for (int i = 0; i < kPolyNV; ++i) {
        const int e = ex[kPolyNV * tt + i];
        if (e < 0 || e > D16_BODY_PATH_POLY_DEG || (i >= nv && e != 0))
          return bad("a term's exponents are 0 to D16_BODY_PATH_POLY_DEG, and 0 past the muscle's variables", tt);
        deg += e;
      }
      if (deg > D16_BODY_PATH_POLY_DEG) return bad("a term's total degree exceeds D16_BODY_PATH_POLY_DEG", tt);
      if (!std::isfinite(coef[tt])) return bad("a term's coefficient is finite", tt);
    }
  }
  return nullptr;
}
// mus_poly_check on mus_upload_tables' argument array (the eight arrays at a[52 ..], a Millard build's a[63 ..])
template <class T>
inline const char* mus_poly_check_tables(int nm, int nq, void* const* a, int& at) {
#ifdef D16_X14_MILLARD
  constexpr int pa = 63;
#else
  constexpr int pa = 52;
#endif
  return mus_poly_check<T>(nm, nq, static_cast<const int*>(a[17]), static_cast<const int*>(a[pa]), static_cast<const int*>(a[pa + 1]),
                           static_cast<const int*>(a[pa + 2]), static_cast<const int*>(a[pa + 3]), static_cast<const int*>(a[pa + 4]),
                           static_cast<const T*>(a[pa + 5]), static_cast<const int*>(a[pa + 6]), static_cast<const T*>(a[pa + 7]), at);
}
#endif

#if defined(JS_MUS_ACT_LAW)
// The activation's two arrays (case_tables.ACT: act_min, act_vrest [nm]): their place in mus_upload_tables' a, after the polynomial
// paths' where the build has them, and the check of their values (case_tables.check_act_law refuses a bad case first, with a message)
#if defined(D16_BODY_PATH_POLY)
constexpr int kMusActTab = 71;
#else
constexpr int kMusActTab = 63;
#endif
template <class T> void mus_act_check(int nm, const T* act_min, const T* act_vrest) {
  for (int m = 0; m < nm; ++m)
    if (!(act_min[m] >= T(0) && act_min[m] < T(1) && act_vrest[m] > T(0) && act_vrest[m] <= T(1))) {
      std::fprintf(stderr, "mus_act_check: muscle %d act_min %g (in [0, 1)), act_vrest %g (in (0, 1])\n", m, static_cast<double>(act_min[m]),
                   static_cast<double>(act_vrest[m]));
      std::abort();
    }
}
#endif
#if defined(D16_BODY_PATH_PIECES)
// The paths in pieces' seven arrays (case_tables.PIECES, in this order: sw_off [nm + 1], sw_q, sw_at, sw_add [nsw], sw_path [nm],
// crv_off [nslot + 1], crv [nrow][6]; muscle.h section 2v): their place in mus_upload_tables' a, after every other array the build has
constexpr int kMusPiecesTab = 52
#ifdef D16_X14_MILLARD
    + 11
#endif
#if defined(D16_BODY_PATH_POLY)
    + 8
#endif
#if defined(JS_MUS_ACT_LAW)
    + 2
#endif
    ;
constexpr int kMusPieces = 7;
// the paths in all: the muscles' own and what their switches add
inline int mus_npath(int nm, const int* sw_off, const int* sw_add) {
  int n = nm;
  for (int i = 0; i < sw_off[nm]; ++i) n += sw_add[i];
  return n;
}
// checked on the host (the kernels trust them; the arrays' dtypes and sizes are the caller's to check): returns null, or what is wrong
// with at the muscle, switch, path or slot. The other tables: site_off, jent_off [npath + 1], cpl_qadr [nslot]; NS the build's sites a path
template <class T>
inline const char* mus_pieces_check(int nm, int nq, int nslot, int NS, const int* site_off, const int* jent_off, const int* cpl_qadr,
                                    const int* sw_off, const int* sw_q, const T* sw_at, const int* sw_add, const int* sw_path,
                                    const int* crv_off, const T* crv, int& at) {
  auto bad = [&at](const char* what, int i) { at = i; return what; };
  if (sw_off[0] != 0 || crv_off[0] != 0) return bad("the offsets start at 0", 0);
  for (int m = 0; m < nm; ++m)   // every offset first: the loops below index up to them
    if (sw_off[m + 1] < sw_off[m]) return bad("the switches' offsets ascend", m);
  int n = nm;
  for (int m = 0; m < nm; ++m) {
    if (sw_path[m] != n) return bad("a muscle's further paths follow the muscles before it", m);
    for (int i = sw_off[m]; i < sw_off[m + 1]; ++i) {
      if (sw_q[i] < 0 || sw_q[i] >= nq) return bad("a switch's q index", i);
      if (!std::isfinite(sw_at[i]) || sw_add[i] < 1) return bad("a switch has a finite value and a step above 0", i);
      n += sw_add[i];
    }
  }
  if (site_off[0] != 0 || jent_off[0] != 0) return bad("the paths' offsets start at 0", 0);
  for (int p = 0; p < n; ++p) {
    if (site_off[p + 1] - site_off[p] < 2 || site_off[p + 1] - site_off[p] > NS) return bad("a path has 2 to D16_BODY_NS sites", p);
    if (jent_off[p + 1] < jent_off[p]) return bad("the paths' joint entries ascend", p);
  }
  for (int s = 0; s < nslot; ++s) {
    if (crv_off[s + 1] < crv_off[s]) return bad("the curves' offsets ascend", s);
    if (crv_off[s + 1] > crv_off[s] && cpl_qadr[s] < 0) return bad("a joint on a curve follows a coordinate", s);
    for (int r = crv_off[s]; r < crv_off[s + 1]; ++r)
      for (int k = 0; k < js::soft::kCurveWords; ++k)
        if (!std::isfinite(crv[js::soft::kCurveWords * r + k]) || (k == 0 && r > crv_off[s] + 1 && !(crv[js::soft::kCurveWords * r] > crv[js::soft::kCurveWords * (r - 1)])))
          return bad("a curve's rows are finite and their starts rise from the second on", s);
  }
  return nullptr;
}
// mus_pieces_check on mus_upload_tables' argument array
template <class T> inline const char* mus_pieces_check_tables(int nm, int nq, int nslot, int NS, void* const* a, int& at) {
  void* const* b = a + kMusPiecesTab;
  return mus_pieces_check<T>(nm, nq, nslot, NS, static_cast<const int*>(a[16]), static_cast<const int*>(a[19]), static_cast<const int*>(a[31]),
                             static_cast<const int*>(b[0]), static_cast<const int*>(b[1]), static_cast<const T*>(b[2]), static_cast<const int*>(b[3]),
                             static_cast<const int*>(b[4]), static_cast<const int*>(b[5]), static_cast<const T*>(b[6]), at);
}
// mus_ball_list over every path of a muscle: the balls any of them crosses, each once (a ball has one place in the muscle's row)
inline void mus_ball_list_paths(int nm, const int* jent_off, const int* jent_body, const int* jent_slot, const int* body_jtype,
                                const int* vadr, std::vector<int>& off, std::vector<int>& sv, const int* sw_off, const int* sw_add, const int* sw_path) {
  std::vector<int> joff(1, 0), jb, js;   // the muscles' entries on a ball, joined
  for (int m = 0; m < nm; ++m) {
    int more = 0;
    for (int i = sw_off[m]; i < sw_off[m + 1]; ++i) more += sw_add[i];
    const size_t first = jb.size();
    for (int k = 0; k <= more; ++k) {
      const int p = k == 0 ? m : sw_path[m] + k - 1;
      for (int e = jent_off[p]; e < jent_off[p + 1]; ++e) {
        bool seen = body_jtype[jent_body[e]] != js::soft::kMJBall;
        for (size_t i = first; i < jb.size(); ++i) seen = seen || jb[i] == jent_body[e];
        if (!seen) { jb.push_back(jent_body[e]); js.push_back(jent_slot[e]); }
      }
    }
    joff.push_back(static_cast<int>(jb.size()));
  }
  mus_ball_list(nm, joff.data(), jb.data(), js.data(), body_jtype, vadr, off, sv);
}
#endif
// The muscles' records for the GPU kernels (MuscleTables::mus_rec, muscle.h muscle_activation / millard_par): per muscle 16 values,
// tau_act, tau_deact, tausmooth, 0, then (mil, a Millard case's arrays, else zeros) fmax, lopt, lslack, vmax, beta, pen_h, lce_min, pfl_a,
// pfl_b, sin(phi_max) of the muscle's set, and the words rigid and set | passive curve << 12 (their bits stored in a T). A set past 12 bits
// or a curve past 19 aborts.
template <class T> struct MusRecSrc {
  const T *tau_act, *tau_deact, *tausmooth, *fmax, *lopt, *lslack, *vmax, *beta;
  const int* rigid;
  const T *pen_h = nullptr, *lce_min = nullptr, *pfl_a = nullptr, *pfl_b = nullptr, *sinmax = nullptr;   // a Millard case's (else null)
  const int *mset = nullptr, *pfl = nullptr;
#if defined(JS_MUS_ACT_LAW)
  const T *act_min = nullptr, *act_vrest = nullptr;   // the activation's two numbers (case_tables.ACT)
#endif
};
template <class T> void mus_rec_word(T* d, int w) {
  if constexpr (sizeof(T) == 4) std::memcpy(d, &w, 4);
  else *d = static_cast<T>(w);
}
template <class T> std::vector<T> mus_muscle_recs(int nm, const MusRecSrc<T>& a) {
  std::vector<T> r(16 * static_cast<size_t>(nm), T(0));
  for (int m = 0; m < nm; ++m) {
    T* o = r.data() + 16 * static_cast<size_t>(m);
    o[0] = a.tau_act[m]; o[1] = a.tau_deact[m]; o[2] = a.tausmooth[m];
    if (a.mset == nullptr) continue;
    if (a.mset[m] < 0 || a.mset[m] > 0xfff || a.pfl[m] < 0 || a.pfl[m] >= (1 << 19)) {
      std::fprintf(stderr, "mus_muscle_recs: muscle %d set %d passive curve %d past the packed word\n", m, a.mset[m], a.pfl[m]);
      std::abort();
    }
    o[4] = a.fmax[m]; o[5] = a.lopt[m]; o[6] = a.lslack[m]; o[7] = a.vmax[m];
    o[8] = a.beta[m]; o[9] = a.pen_h[m]; o[10] = a.lce_min[m]; o[11] = a.pfl_a[m];
    o[12] = a.pfl_b[m]; o[13] = a.sinmax[a.mset[m]];
#if defined(JS_MUS_ACT_LAW)   // word 3 the smallest activation, word 14 act_vrest with the rigid flag as its sign
    o[3] = a.act_min[m]; o[14] = a.rigid[m] ? -a.act_vrest[m] : a.act_vrest[m];
#else
    mus_rec_word(o + 14, a.rigid[m]);
#endif
    mus_rec_word(o + 15, a.mset[m] | (a.pfl[m] << 12));
  }
  return r;
}

// The sites' records for the GPU kernels (MuscleTables::site_rec, muscle.h muscle_site_world): per site the fixed offset x, y, z (zeros
// for a moving site) and the word body | moving << 16 (its bits stored in a T); a body index past 16 bits aborts. site_mmask [nm]: bit j
// set when the muscle's site j moves (k_mus.cuh's row), at most 31 sites a muscle.
template <class T> std::vector<T> mus_site_recs(int nsite, const int* site_body, const int* site_moving, const T* off3) {
  std::vector<T> r(4 * static_cast<size_t>(nsite), T(0));
  for (int s = 0; s < nsite; ++s) {
    if (site_body[s] < 0 || site_body[s] > 0xffff) { std::fprintf(stderr, "mus_site_recs: site %d body %d\n", s, site_body[s]); std::abort(); }
    const int w = site_body[s] | ((site_moving[s] ? 1 : 0) << 16);
    if (!site_moving[s])
      for (int k = 0; k < 3; ++k) r[4 * static_cast<size_t>(s) + k] = off3[3 * static_cast<size_t>(s) + k];
    if constexpr (sizeof(T) == 4) std::memcpy(&r[4 * static_cast<size_t>(s) + 3], &w, 4);
    else r[4 * static_cast<size_t>(s) + 3] = static_cast<T>(w);
  }
  return r;
}
inline std::vector<int> mus_site_mmask(int nm, const int* site_off, const int* site_moving) {
  std::vector<int> mm(static_cast<size_t>(nm), 0);
  for (int m = 0; m < nm; ++m) {
    if (site_off[m + 1] - site_off[m] > 31) { std::fprintf(stderr, "mus_site_mmask: muscle %d has %d sites\n", m, site_off[m + 1] - site_off[m]); std::abort(); }
    for (int j = 0; j < site_off[m + 1] - site_off[m]; ++j)
      if (site_moving[site_off[m] + j]) mm[m] |= 1 << j;
  }
  return mm;
}

// a: the case's host arrays (T for the float tables, int32 for the integer ones), dm: its dims. NQ / NV are the model's.
// A Millard build (-DD16_X14_MILLARD) also reads the law's eleven arrays at a[52 ..] (mus_millard_check).
template <class T, int NQ, int NV>
void mus_upload_tables(MusPool& P, const int* dm, void* const* a, MuscleTables<T>& t, MusSlots<T>& sl, MusBall& bl) {
  const int nm = dm[kMusNM], nsite = dm[kMusNSITE], ns = dm[kMusNSLOT];
#if defined(D16_BODY_PATH_PIECES)
  void* const* pt = a + kMusPiecesTab;   // the bindings check first and refuse in their own way; a caller that did not stops here
  const int *sw_off = static_cast<const int*>(pt[0]), *sw_add = static_cast<const int*>(pt[3]), *sw_path = static_cast<const int*>(pt[4]);
  {
    int at = 0;
    if (const char* why = mus_pieces_check_tables<T>(nm, NQ, ns, 31, a, at)) {
      std::fprintf(stderr, "mus_pieces_check: %s (%d)\n", why, at);
      std::abort();
    }
    const size_t nsw = static_cast<size_t>(sw_off[nm]), nrow = static_cast<size_t>(static_cast<const int*>(pt[5])[ns]);
    t.sw_off = P.up<int>(pt[0], nm + 1); t.sw_q = P.up<int>(pt[1], nsw); t.sw_at = P.up<T>(pt[2], nsw); t.sw_add = P.up<int>(pt[3], nsw);
    t.sw_path = P.up<int>(pt[4], nm); t.crv_off = P.up<int>(pt[5], ns + 1); t.crv = P.up<T>(pt[6], js::soft::kCurveWords * nrow);
    sl.crv_off = t.crv_off; sl.crv = t.crv;
  }
  const int npath = mus_npath(nm, sw_off, sw_add);
#endif
  t.nm = nm; t.nsite = nsite; t.nv = NV; t.nq = NQ; t.nbody = ns;
  const T** vals[15] = {&t.fmax, &t.lopt, &t.lslack, &t.vmax, &t.W, &t.C, &t.N, &t.K, &t.eref, &t.pe_rest, &t.pe_eps, &t.beta,
                        &t.tau_act, &t.tau_deact, &t.tausmooth};
  for (int i = 0; i < 15; ++i) *vals[i] = P.up<T>(a[i], nm);
  t.rigid = P.up<int>(a[15], nm); t.site_off = P.up<int>(a[16], D16_PP_ELSE(npath, nm) + 1); t.row_off = P.up<int>(a[17], nm + 1);
  t.row_dof = P.up<int>(a[18], dm[kMusNNZ]); t.jent_off = P.up<int>(a[19], D16_PP_ELSE(npath, nm) + 1); t.jent_body = P.up<int>(a[20], dm[kMusNJE]);
  t.jent_mask = P.up<int>(a[21], dm[kMusNJE]); t.jent_slot = P.up<int>(a[22], dm[kMusNJE]);
  t.site_body = P.up<int>(a[23], nsite); t.site_off3 = P.up<T>(a[24], 3 * nsite); t.site_moving = P.up<int>(a[25], nsite);
  t.site_cdof_q = P.up<int>(a[26], nsite); t.site_slot = P.up<int>(a[27], nsite); t.site_coef = P.up<T>(a[28], 15 * nsite);
  t.body_jtype = P.up<int>(a[29], ns); t.body_jaxis = P.up<T>(a[30], 3 * ns); t.body_cpl_qadr = P.up<int>(a[31], ns);
  t.body_cpl_coef = P.up<T>(a[32], 5 * ns);
  {
    const std::vector<T> sr = mus_site_recs<T>(nsite, static_cast<const int*>(a[23]), static_cast<const int*>(a[25]), static_cast<const T*>(a[24]));
    const std::vector<int> mm = mus_site_mmask(D16_PP_ELSE(npath, nm), static_cast<const int*>(a[16]), static_cast<const int*>(a[25]));
    t.site_rec = P.up<T>(sr.data(), sr.size()); t.site_mmask = P.up<int>(mm.data(), mm.size());
  }
  sl.nslot = ns; sl.nlev = dm[kMusNLEV]; sl.nround = dm[kMusNROUND]; sl.nseed = dm[kMusNSEED];
  sl.lev_off = P.up<int>(a[33], dm[kMusNLEV] + 1); sl.parent = P.up<int>(a[34], ns); sl.kjt = P.up<int>(a[35], ns);
  sl.qadr = P.up<int>(a[36], ns); sl.vadr = P.up<int>(a[37], ns); sl.pos = P.up<T>(a[38], 3 * ns); sl.quat = P.up<T>(a[39], 4 * ns);
  sl.cpl_qadr = t.body_cpl_qadr; sl.cpl_coef = t.body_cpl_coef; sl.axis = t.body_jaxis;
  sl.g_off = P.up<int>(a[40], dm[kMusNROUND] * NV + 1); sl.g_ent = P.up<int>(a[41], dm[kMusNGENT]);
  sl.seed = P.up<int>(a[42], 3 * dm[kMusNSEED]);
  sl.perm = P.up<int>(a[51], nm);   // the rounds' muscle order (identity unless the case is cost-sorted)
  // the per-entry records: (body, mask, slot, jtype | (cpl_qadr + 1) << 8; c1..c4 of the coupling polynomial, the joint axis)
  const int nje = dm[kMusNJE];
  const int* jb = static_cast<const int*>(a[20]); const int* jm = static_cast<const int*>(a[21]); const int* js = static_cast<const int*>(a[22]);
  const int* bj = static_cast<const int*>(a[29]); const T* bax = static_cast<const T*>(a[30]);
  const int* bcq = static_cast<const int*>(a[31]); const T* bcc = static_cast<const T*>(a[32]);
#if defined(D16_BODY_ROW_CF)   // the records carry the entries' codes (mus_row_cf.h), not their masks
  std::vector<int> rcode;
  mus_row_codes(D16_PP_ELSE(npath, nm), static_cast<const int*>(a[16]), static_cast<const int*>(a[19]), jm, rcode);
  jm = rcode.data();
#endif
  std::vector<int> ri(4 * static_cast<size_t>(nje)); std::vector<T> rf(8 * static_cast<size_t>(nje), T(0));
  for (int e = 0; e < nje; ++e) {
    const int b = jb[e];
    ri[4 * e] = b; ri[4 * e + 1] = jm[e]; ri[4 * e + 2] = js[e]; ri[4 * e + 3] = bj[b] | ((bcq[b] + 1) << 8);
    for (int k = 0; k < 4; ++k) rf[8 * e + k] = bcc[5 * b + 1 + k];
    for (int k = 0; k < 3; ++k) rf[8 * e + 4 + k] = bax[3 * b + k];
  }
  sl.erec_i = reinterpret_cast<const int4*>(P.up<int>(ri.data(), ri.size())); sl.erec_f = P.up<T>(rf.data(), rf.size());
  std::vector<int> boff, bsv;   // the ball term's lists (MusBall)
  D16_PP_ELSE(mus_ball_list_paths, mus_ball_list)(nm, static_cast<const int*>(a[19]), jb, js, bj, static_cast<const int*>(a[37]), boff, D16_PP_ARG(bsv, sw_off, sw_add, sw_path));
  bl.off = P.up<int>(boff.data(), boff.size()); bl.sv = P.up<int>(bsv.data(), bsv.size());
  MusRecSrc<T> rs{static_cast<const T*>(a[12]), static_cast<const T*>(a[13]), static_cast<const T*>(a[14]), static_cast<const T*>(a[0]),
                  static_cast<const T*>(a[1]), static_cast<const T*>(a[2]), static_cast<const T*>(a[3]), static_cast<const T*>(a[11]),
                  static_cast<const int*>(a[15])};
#ifdef D16_X14_MILLARD
  {
    int K = 0, NC = 0, nk = 0;
    mus_millard_check(nm, static_cast<const int*>(a[52]), static_cast<const int*>(a[53]), static_cast<const int*>(a[58]),
                      static_cast<const int*>(a[62]), K, NC, nk);
    t.law = kLawMillard; t.nmset = K; t.ncurve = NC; t.pfl_curve = P.up<int>(a[62], nm);
    t.mset = P.up<int>(a[53], nm); t.pen_h = P.up<T>(a[54], nm); t.lce_min = P.up<T>(a[55], nm); t.pfl_a = P.up<T>(a[56], nm);
    t.pfl_b = P.up<T>(a[57], nm); t.mc_i = P.up<int>(a[58], 2 * static_cast<size_t>(NC)); t.mc_f = P.up<T>(a[59], 8 * static_cast<size_t>(NC));
    t.mc_knot = P.up<T>(a[60], 3 * static_cast<size_t>(nk)); t.mc_sinmax = P.up<T>(a[61], K);
    const std::vector<T> cells = mus_millard_cells<T>(nk, static_cast<const T*>(a[60]));
    t.mc_cell = P.up<T>(cells.data(), cells.size());
    rs.pen_h = static_cast<const T*>(a[54]); rs.lce_min = static_cast<const T*>(a[55]); rs.pfl_a = static_cast<const T*>(a[56]);
    rs.pfl_b = static_cast<const T*>(a[57]); rs.sinmax = static_cast<const T*>(a[61]);
    rs.mset = static_cast<const int*>(a[53]); rs.pfl = static_cast<const int*>(a[62]);
  }
#endif
#if defined(JS_MUS_ACT_LAW)
  {   // the activation's two arrays, the last (case_tables.law_names)
    rs.act_min = static_cast<const T*>(a[kMusActTab]); rs.act_vrest = static_cast<const T*>(a[kMusActTab + 1]);
    mus_act_check<T>(nm, rs.act_min, rs.act_vrest);
    t.act_min = P.up<T>(rs.act_min, nm); t.act_vrest = P.up<T>(rs.act_vrest, nm);
  }
#endif
#if defined(D16_BODY_PATH_POLY)
  {   // the polynomial paths' eight arrays after the law's (case_tables.law_names): a[52 ..], a Millard build's a[63 ..]
#ifdef D16_X14_MILLARD
    constexpr int pa = 63;
#else
    constexpr int pa = 52;
#endif
    const int* off = static_cast<const int*>(a[pa]);
    const int* var = static_cast<const int*>(a[pa + 1]);
    int at = 0;   // the bindings check first and refuse in their own way; a caller that did not stops here
    if (const char* why = mus_poly_check_tables<T>(nm, NQ, a, at)) {
      std::fprintf(stderr, "mus_poly_check: %s (%d)\n", why, at);
      std::abort();
    }
    const size_t nvar = static_cast<size_t>(var[nm]), nterm = static_cast<size_t>(off[nm]);
    t.pp_off = P.up<int>(a[pa], nm + 1); t.pp_var = P.up<int>(a[pa + 1], nm + 1); t.pv_kind = P.up<int>(a[pa + 2], nvar);
    t.pv_q = P.up<int>(a[pa + 3], nvar); t.pv_slot = P.up<int>(a[pa + 4], nvar); t.pv_box = P.up<T>(a[pa + 5], 2 * nvar);
    t.pp_exp = P.up<int>(a[pa + 6], kPolyNV * nterm); t.pp_coef = P.up<T>(a[pa + 7], nterm);
  }
#endif
  {
    const std::vector<T> mr = mus_muscle_recs<T>(nm, rs);
    t.mus_rec = P.up<T>(mr.data(), mr.size());
  }
}

// one substep k of the 14x reverse: muscle_adj_taped on n worlds, the stream s. The caller zeroes u_bar before
// k = 4 and chains (lce_k_bar, a_k_bar) into substep k - 1's (lce_{k+1}_bar, a_{k+1}_bar).
template <class T, int NS, int KD, int NSLOT, int NQ, int NV, int KMUS_P(NM)>
void launch_muscle_adj_taped(const MuscleTables<T>& t, const MusSlots<T>& sl, const MusBall& bl, const AdjTape<T>& tp, T dt, int n,
                             const T* tau_bar, const T* lce_next_bar, const T* a_next_bar, T* qmus, T* lce_bar, T* a_bar,
                             cudaStream_t s = 0) {
  muscle_adj_taped<T, NS, KD, NSLOT, NQ, NV, KMUS_A(NM)><<<n, 32, 0, s>>>(t, sl, tp, dt, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar,
                                                                  bl);
}


#if defined(D16_BODY_MUS_SPLIT)
// ---- The muscle stage by class ----
// A body header that defines D16_BODY_MUS_SPLIT names two classes, 0 narrow and 1 wide, with each one's muscle count,
// widths and slot count. Each class runs its own instantiation of the muscle stage on its own tables, derived on the host from the same case
// arrays as the full tables (mus_classes.h), which stay uploaded: k_mus_equil runs on them. The class kernels loop over their
// class's muscles while every stride, tape word and per-muscle index stays global (NM).
static_assert(D16_BODY_NV > 64, "the muscle split is a phase B body's (NV > 64)");
static_assert(D16_BODY_MC0_NM + D16_BODY_MC1_NM == D16_BODY_NM && D16_BODY_MC0_NM > 0 && D16_BODY_MC1_NM > 0, "the two classes cover the body's muscles");
static_assert(D16_BODY_MC0_NS <= D16_BODY_NS && D16_BODY_MC0_KD <= D16_BODY_MKD && D16_BODY_MC1_NS <= D16_BODY_NS && D16_BODY_MC1_KD <= D16_BODY_MKD &&
                  D16_BODY_MC0_NSLOT <= D16_BODY_NSLOT && D16_BODY_MC1_NSLOT <= D16_BODY_NSLOT,
              "each class's widths are within the body's");
// KMUS_SPLIT_PLANT 1 (gate builds only): the wide class starts from acc = 0 instead of continuing the narrow sum (a planted break), which
// the split gate's bitwise comparison must catch in tau and q_bar
#ifndef KMUS_SPLIT_PLANT
#define KMUS_SPLIT_PLANT 0
#endif
constexpr bool kMusWideAccIn = KMUS_SPLIT_PLANT != 1;
#if defined(D16_BODY_MC_FILL)
constexpr bool kMusFill = true;   // the 12-round partition (mus_classes.h mus_class_vec): the binding's perm'' control takes the same rule
#else
constexpr bool kMusFill = false;
#endif
// A class's site records (mus_class_upload): mus_site_recs' records for the class's own sites, whose class slots o.site_body holds, and
// for a site of the other class (o.site_body -1 there, mus_classes.h) a record no kernel may use: body 0, not moving, NaN offsets. The
// class kernels reach sites only through their own muscles (k_mus.cuh: m = sl.perm[mi] for mi under the class's count; muscle_path:
// site_off[m] .. site_off[m + 1] - 1), so those records are never read; if one were, the site's world position, the muscle's length
// and the state would turn NaN, which the step's divergence check flags, rather than another site's offset taking its place. Any
// other negative body still aborts in mus_site_recs.
template <class T> std::vector<T> mus_class_site_recs(int nsite, const int* class_body, const int* site_moving, const T* off3) {
  std::vector<int> body(class_body, class_body + nsite), moving(site_moving, site_moving + nsite);
  for (int s = 0; s < nsite; ++s)
    if (body[s] == -1) { body[s] = 0; moving[s] = 0; }
  std::vector<T> r = mus_site_recs<T>(nsite, body.data(), moving.data(), off3);
  for (int s = 0; s < nsite; ++s)
    if (class_body[s] == -1)
      for (int k = 0; k < 3; ++k) r[4 * static_cast<size_t>(s) + k] = static_cast<T>(std::nan(""));
  return r;
}
template <class T> struct MusClasses {
  MuscleTables<T> t[2];
  MusSlots<T> sl[2];
};

// Derive (with mus_classes_host's checks), check against the header and upload both classes' tables. dm / a: the case as
// mus_upload_tables takes it; t / sl: the full tables uploaded from the same arrays (the classes copy their value arrays, MusBall, seed and
// erec_f); mc: out.
template <class T, int NV>
void mus_class_upload(MusPool& P, const int* dm, void* const* a, const MuscleTables<T>& t, const MusSlots<T>& sl, MusClasses<T>& mc) {
  constexpr int CNS[2] = {D16_BODY_MC0_NS, D16_BODY_MC1_NS}, CKD[2] = {D16_BODY_MC0_KD, D16_BODY_MC1_KD};
  constexpr int CNM[2] = {D16_BODY_MC0_NM, D16_BODY_MC1_NM}, CNSLOT[2] = {D16_BODY_MC0_NSLOT, D16_BODY_MC1_NSLOT};
  if (dm[kMusNV] != NV || dm[kMusNM] != D16_BODY_NM || dm[kMusNSLOT] != D16_BODY_NSLOT) mus_class_fail("the case is not this body's", -1, dm[kMusNM]);
  MusClassHost<T> h[2];
#if defined(D16_BODY_MC_FILL)
  mus_classes_host<T>(dm, a, CNS, CKD, true, h);   // the 12-round partition
#else
  mus_classes_host<T>(dm, a, CNS, CKD, false, h);
#endif
  for (int c = 0; c < 2; ++c) {
    if (h[c].nm != CNM[c]) mus_class_fail("the class's muscle count is not the header's", c, h[c].nm);
    if (h[c].nslot != CNSLOT[c]) mus_class_fail("the class's slot count is not the header's", c, h[c].nslot);
    const MusClassHost<T>& o = h[c];
    MuscleTables<T>& ct = mc.t[c];
    ct = t;
    ct.nbody = o.nslot;
    ct.site_body = P.up<int>(o.site_body.data(), o.site_body.size()); ct.jent_body = P.up<int>(o.jent_body.data(), o.jent_body.size());
    {   // the class's site records: its sites' class slots, the other class's sites unusable (site_mmask is the full tables')
      const std::vector<T> sr = mus_class_site_recs<T>(dm[kMusNSITE], o.site_body.data(), static_cast<const int*>(a[25]), static_cast<const T*>(a[24]));
      ct.site_rec = P.up<T>(sr.data(), sr.size());
    }
    ct.body_jtype = P.up<int>(o.jtype.data(), o.jtype.size()); ct.body_jaxis = P.up<T>(o.axis.data(), o.axis.size());
    ct.body_cpl_qadr = P.up<int>(o.cpl_qadr.data(), o.cpl_qadr.size()); ct.body_cpl_coef = P.up<T>(o.cpl_coef.data(), o.cpl_coef.size());
    MusSlots<T>& cs = mc.sl[c];
    cs = sl;   // nseed, seed (q indices) and erec_f (per-entry values) stay the full tables'
    cs.nslot = o.nslot; cs.nlev = o.nlev; cs.nround = o.nround;
    cs.lev_off = P.up<int>(o.lev_off.data(), o.lev_off.size()); cs.parent = P.up<int>(o.parent.data(), o.parent.size());
    cs.kjt = P.up<int>(o.kjt.data(), o.kjt.size()); cs.qadr = P.up<int>(o.qadr.data(), o.qadr.size()); cs.vadr = P.up<int>(o.vadr.data(), o.vadr.size());
    cs.pos = P.up<T>(o.pos.data(), o.pos.size()); cs.quat = P.up<T>(o.quat.data(), o.quat.size());
    cs.cpl_qadr = ct.body_cpl_qadr; cs.cpl_coef = ct.body_cpl_coef; cs.axis = ct.body_jaxis;
    cs.g_off = P.up<int>(o.g_off.data(), o.g_off.size()); cs.g_ent = P.up<int>(o.g_ent.data(), o.g_ent.size());
    cs.perm = P.up<int>(o.perm.data(), o.perm.size());
    cs.erec_i = reinterpret_cast<const int4*>(P.up<int>(o.erec_i.data(), o.erec_i.size()));
    for (const void* p : {static_cast<const void*>(ct.site_body), static_cast<const void*>(ct.body_cpl_coef), static_cast<const void*>(cs.g_ent),
                          static_cast<const void*>(cs.perm), static_cast<const void*>(cs.erec_i)})
      if (p == nullptr) mus_class_fail("a device allocation failed", c, -1);
  }
}

#if defined(D16_BODY_MUS_W2)
constexpr bool kMusW2 = true;   // the narrow class at two warps per world (k_mus.cuh's _w2 kernels, 64 threads)
#else
constexpr bool kMusW2 = false;
#endif
// One class's forward launch: c 0 the narrow class (at two warps when w2), 1 the wide class (continuing tau). Tp: NoMusTape (k_mus) or a
// tape policy (k_mus_taped).
template <class T, int NQ, int NV, int NM, class Tp>
void mus_fwd_one(int c, bool w2, const MusClasses<T>& C, unsigned n, cudaStream_t s, const T* q, const T* lce, const T* a, const T* u, T dt, int niter,
                 T* tau, T* lce_o, T* a_o, T* F_o, Tp tp) {
  constexpr bool kTaped = !std::is_same_v<Tp, NoMusTape>;
  if (c == 0) {
#if defined(D16_BODY_MUS_W2)
    if (w2) {
      if constexpr (kTaped)
        k_mus_taped_w2<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, Tp, D16_BODY_MC0_NM><<<n, 64, 0, s>>>(
            C.t[0], C.sl[0], q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
      else
        k_mus_w2<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM><<<n, 64, 0, s>>>(
            C.t[0], C.sl[0], q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o);
      return;
    }
#endif
    if (w2) { std::fprintf(stderr, "mus_fwd_one: two warps requested in a build without D16_BODY_MUS_W2\n"); std::abort(); }
    if constexpr (kTaped)
      k_mus_taped<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, Tp, D16_BODY_MC0_NM, false><<<n, 32, 0, s>>>(
          C.t[0], C.sl[0], q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
    else
      k_mus<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM, false><<<n, 32, 0, s>>>(
          C.t[0], C.sl[0], q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o);
    return;
  }
  if constexpr (kTaped)
    k_mus_taped<T, D16_BODY_MC1_NS, D16_BODY_MC1_KD, D16_BODY_MC1_NSLOT, NQ, NV, NM, Tp, D16_BODY_MC1_NM, kMusWideAccIn><<<n, 32, 0, s>>>(
        C.t[1], C.sl[1], q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
  else
    k_mus<T, D16_BODY_MC1_NS, D16_BODY_MC1_KD, D16_BODY_MC1_NSLOT, NQ, NV, NM, D16_BODY_MC1_NM, kMusWideAccIn><<<n, 32, 0, s>>>(
        C.t[1], C.sl[1], q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o);
}
// The forward's two launches, narrow from acc = 0 (at two warps in a D16_BODY_MUS_W2 build) and then wide continuing tau, on stream s.
// step_t and the gate binding call this, so no caller can launch one class alone.
template <class T, int NQ, int NV, int NM, class Tp>
void mus_fwd_cls(const MusClasses<T>& c, unsigned n, cudaStream_t s, const T* q, const T* lce, const T* a, const T* u, T dt, int niter, T* tau,
                 T* lce_o, T* a_o, T* F_o, Tp tp) {
  mus_fwd_one<T, NQ, NV, NM>(0, kMusW2, c, n, s, q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
  mus_fwd_one<T, NQ, NV, NM>(1, false, c, n, s, q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
}
// The test builds' selection (bindings/muscle_gpu_test.cu's variants 2-6 as sel = variant - 2): 0 both classes (mus_fwd_cls), 1 the narrow class
// alone, 2 the wide class alone (its sum from a zeroed tau), 3 both with the narrow class at one warp, 4 the narrow class alone at one warp. One
// class alone does not compute the stage; it times or profiles it. Sel 3 is the two-warp build's per-muscle bitwise and summation-order control.
template <class T, int NQ, int NV, int NM, class Tp>
void mus_fwd_cls_sel(int sel, const MusClasses<T>& c, unsigned n, cudaStream_t s, const T* q, const T* lce, const T* a, const T* u, T dt, int niter,
                     T* tau, T* lce_o, T* a_o, T* F_o, Tp tp) {
  if (sel == 2) {
    cudaMemsetAsync(tau, 0, sizeof(T) * static_cast<size_t>(n) * NV, s);
    mus_fwd_one<T, NQ, NV, NM>(1, false, c, n, s, q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
    return;
  }
  mus_fwd_one<T, NQ, NV, NM>(0, kMusW2 && sel < 3, c, n, s, q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
  if (sel == 0 || sel == 3) mus_fwd_one<T, NQ, NV, NM>(1, false, c, n, s, q, lce, a, u, dt, niter, tau, lce_o, a_o, F_o, tp);
}
// One class's adjoint launch (muscle_adj_taped, one substep): c 0 narrow (two warps when w2) writing qmus, 1 wide continuing it. MusBall is
// global (indexed by the global muscle, holding row slots and dofs), so both classes take the full tables'.
template <class T, int NQ, int NV, int NM>
void muscle_adj_taped_one(int c, bool w2, const MusClasses<T>& C, const MusBall& bl, const AdjTape<T>& tp, T dt, int n, const T* tau_bar,
                          const T* lce_next_bar, const T* a_next_bar, T* qmus, T* lce_bar, T* a_bar, cudaStream_t s) {
  if (c == 0) {
#if defined(D16_BODY_MUS_W2)
    if (w2) {
      muscle_adj_taped_w2<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM><<<n, 64, 0, s>>>(
          C.t[0], C.sl[0], tp, dt, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, bl);
      return;
    }
#endif
    if (w2) { std::fprintf(stderr, "muscle_adj_taped_one: two warps requested in a build without D16_BODY_MUS_W2\n"); std::abort(); }
    launch_muscle_adj_taped<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM, false>(
        C.t[0], C.sl[0], bl, tp, dt, n, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, s);
    return;
  }
  launch_muscle_adj_taped<T, D16_BODY_MC1_NS, D16_BODY_MC1_KD, D16_BODY_MC1_NSLOT, NQ, NV, NM, D16_BODY_MC1_NM, kMusWideAccIn>(
      C.t[1], C.sl[1], bl, tp, dt, n, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, s);
}
// The adjoint's two launches (adj14_control_step_mus's), narrow writing qmus and then wide continuing it
template <class T, int NQ, int NV, int NM>
void launch_muscle_adj_taped_cls(const MusClasses<T>& c, const MusBall& bl, const AdjTape<T>& tp, T dt, int n, const T* tau_bar,
                                 const T* lce_next_bar, const T* a_next_bar, T* qmus, T* lce_bar, T* a_bar, cudaStream_t s = 0) {
  muscle_adj_taped_one<T, NQ, NV, NM>(0, kMusW2, c, bl, tp, dt, n, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, s);
  muscle_adj_taped_one<T, NQ, NV, NM>(1, false, c, bl, tp, dt, n, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, s);
}
// the taped adjoint's selection (as mus_fwd_cls_sel's sel)
template <class T, int NQ, int NV, int NM>
void launch_muscle_adj_taped_cls_sel(int sel, const MusClasses<T>& c, const MusBall& bl, const AdjTape<T>& tp, T dt, int n, const T* tau_bar,
                                     const T* lce_next_bar, const T* a_next_bar, T* qmus, T* lce_bar, T* a_bar, cudaStream_t s = 0) {
  if (sel == 2) {
    cudaMemsetAsync(qmus, 0, sizeof(T) * static_cast<size_t>(n) * NV, s);
    muscle_adj_taped_one<T, NQ, NV, NM>(1, false, c, bl, tp, dt, n, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, s);
    return;
  }
  muscle_adj_taped_one<T, NQ, NV, NM>(0, kMusW2 && sel < 3, c, bl, tp, dt, n, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, s);
  if (sel == 0 || sel == 3) muscle_adj_taped_one<T, NQ, NV, NM>(1, false, c, bl, tp, dt, n, tau_bar, lce_next_bar, a_next_bar, qmus, lce_bar, a_bar, s);
}
// One class's contiguous adjoint launch (muscle_adj: the gate binding's reference path)
template <class T, int NQ, int NV, int NM>
void muscle_adj_one(int c, bool w2, const MusClasses<T>& C, int n, const T* q, const T* lce, const T* a, const T* u, const T* lnew, T dt, const T* tb,
                    const T* lb, const T* ab, T* qb, T* lpb, T* apb, T* ub, const MusBall& bl, cudaStream_t s) {
  if (c == 0) {
#if defined(D16_BODY_MUS_W2)
    if (w2) {
      muscle_adj_w2<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM><<<n, 64, 0, s>>>(
          C.t[0], C.sl[0], q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl);
      return;
    }
#endif
    if (w2) { std::fprintf(stderr, "muscle_adj_one: two warps requested in a build without D16_BODY_MUS_W2\n"); std::abort(); }
    muscle_adj<T, D16_BODY_MC0_NS, D16_BODY_MC0_KD, D16_BODY_MC0_NSLOT, NQ, NV, NM, D16_BODY_MC0_NM, false><<<n, 32, 0, s>>>(
        C.t[0], C.sl[0], q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl);
    return;
  }
  muscle_adj<T, D16_BODY_MC1_NS, D16_BODY_MC1_KD, D16_BODY_MC1_NSLOT, NQ, NV, NM, D16_BODY_MC1_NM, kMusWideAccIn><<<n, 32, 0, s>>>(
      C.t[1], C.sl[1], q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl);
}
template <class T, int NQ, int NV, int NM>
void launch_muscle_adj_cls(const MusClasses<T>& c, int n, const T* q, const T* lce, const T* a, const T* u, const T* lnew, T dt, const T* tb,
                           const T* lb, const T* ab, T* qb, T* lpb, T* apb, T* ub, const MusBall& bl, cudaStream_t s = 0) {
  muscle_adj_one<T, NQ, NV, NM>(0, kMusW2, c, n, q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl, s);
  muscle_adj_one<T, NQ, NV, NM>(1, false, c, n, q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl, s);
}
// the contiguous adjoint's selection (as mus_fwd_cls_sel's sel; the wide class alone continues a zeroed q_bar)
template <class T, int NQ, int NV, int NM>
void launch_muscle_adj_cls_sel(int sel, const MusClasses<T>& c, int n, const T* q, const T* lce, const T* a, const T* u, const T* lnew, T dt,
                               const T* tb, const T* lb, const T* ab, T* qb, T* lpb, T* apb, T* ub, const MusBall& bl, cudaStream_t s = 0) {
  if (sel == 2) {
    cudaMemsetAsync(qb, 0, sizeof(T) * static_cast<size_t>(n) * NV, s);
    muscle_adj_one<T, NQ, NV, NM>(1, false, c, n, q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl, s);
    return;
  }
  muscle_adj_one<T, NQ, NV, NM>(0, kMusW2 && sel < 3, c, n, q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl, s);
  if (sel == 0 || sel == 3) muscle_adj_one<T, NQ, NV, NM>(1, false, c, n, q, lce, a, u, lnew, dt, tb, lb, ab, qb, lpb, apb, ub, bl, s);
}
#endif

}  // namespace js::soft::gpu
