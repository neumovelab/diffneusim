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

// The muscles' records for the GPU kernels (MuscleTables::mus_rec, muscle.h muscle_activation / millard_par): per muscle 16 values,
// tau_act, tau_deact, tausmooth, 0, then (mil, a Millard case's arrays, else zeros) fmax, lopt, lslack, vmax, beta, pen_h, lce_min, pfl_a,
// pfl_b, sin(phi_max) of the muscle's set, and the words rigid and set | passive curve << 12 (their bits stored in a T). A set past 12 bits
// or a curve past 19 aborts.
template <class T> struct MusRecSrc {
  const T *tau_act, *tau_deact, *tausmooth, *fmax, *lopt, *lslack, *vmax, *beta;
  const int* rigid;
  const T *pen_h = nullptr, *lce_min = nullptr, *pfl_a = nullptr, *pfl_b = nullptr, *sinmax = nullptr;   // a Millard case's (else null)
  const int *mset = nullptr, *pfl = nullptr;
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
    mus_rec_word(o + 14, a.rigid[m]);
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
  t.nm = nm; t.nsite = nsite; t.nv = NV; t.nq = NQ; t.nbody = ns;
  const T** vals[15] = {&t.fmax, &t.lopt, &t.lslack, &t.vmax, &t.W, &t.C, &t.N, &t.K, &t.eref, &t.pe_rest, &t.pe_eps, &t.beta,
                        &t.tau_act, &t.tau_deact, &t.tausmooth};
  for (int i = 0; i < 15; ++i) *vals[i] = P.up<T>(a[i], nm);
  t.rigid = P.up<int>(a[15], nm); t.site_off = P.up<int>(a[16], nm + 1); t.row_off = P.up<int>(a[17], nm + 1);
  t.row_dof = P.up<int>(a[18], dm[kMusNNZ]); t.jent_off = P.up<int>(a[19], nm + 1); t.jent_body = P.up<int>(a[20], dm[kMusNJE]);
  t.jent_mask = P.up<int>(a[21], dm[kMusNJE]); t.jent_slot = P.up<int>(a[22], dm[kMusNJE]);
  t.site_body = P.up<int>(a[23], nsite); t.site_off3 = P.up<T>(a[24], 3 * nsite); t.site_moving = P.up<int>(a[25], nsite);
  t.site_cdof_q = P.up<int>(a[26], nsite); t.site_slot = P.up<int>(a[27], nsite); t.site_coef = P.up<T>(a[28], 15 * nsite);
  t.body_jtype = P.up<int>(a[29], ns); t.body_jaxis = P.up<T>(a[30], 3 * ns); t.body_cpl_qadr = P.up<int>(a[31], ns);
  t.body_cpl_coef = P.up<T>(a[32], 5 * ns);
  {
    const std::vector<T> sr = mus_site_recs<T>(nsite, static_cast<const int*>(a[23]), static_cast<const int*>(a[25]), static_cast<const T*>(a[24]));
    const std::vector<int> mm = mus_site_mmask(nm, static_cast<const int*>(a[16]), static_cast<const int*>(a[25]));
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
  mus_row_codes(nm, static_cast<const int*>(a[16]), static_cast<const int*>(a[19]), jm, rcode);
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
  mus_ball_list(nm, static_cast<const int*>(a[19]), jb, js, bj, static_cast<const int*>(a[37]), boff, bsv);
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
    {   // the class's site records: its sites' class slots (site_mmask is the full tables')
      const std::vector<T> sr = mus_site_recs<T>(dm[kMusNSITE], o.site_body.data(), static_cast<const int*>(a[25]), static_cast<const T*>(a[24]));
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
