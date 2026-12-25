#pragma once
// The lane-per-world muscle stage's host side (k_mus_lw.cuh): the program's pointers, the scratch, and the launches of a control step's
// muscle stage and of its VJP. The engine binding (-DD16_X14_LANE_WORLD) and a bench of the stage alone can share it.
//
// Between the substeps of a control step l_ce and the activations stay by chunks (LwArr): the forward turns its inputs once and its
// outputs once, and a taped step keeps each substep's previous l_ce in place in the records' MUS blocks, where the backward reads it
// (engine/lane_world.py mus_block turns such blocks back into [world][muscle]).
#include <cuda_runtime.h>

#include <cassert>
#include <cstddef>

#include "k_mus_lw.cuh"

namespace js::soft::gpu {

// the program from its sizes d (engine/lane_world.py SIZES) and arrays (ARRAYS' order): I(k) and F(k) give array k on the device
constexpr int kLwSizes = 13, kLwArrays = 22;
template <class T, class FI, class FF> LwProg<T> lw_prog(const long long* d, FI I, FF F) {
  LwProg<T> P{};
  P.nq = static_cast<int>(d[0]); P.nv = static_cast<int>(d[1]); P.nm = static_cast<int>(d[2]); P.ns = static_cast<int>(d[3]);
  P.nlist = static_cast<int>(d[4]); P.nwalk = static_cast<int>(d[5]); P.nent = static_cast<int>(d[6]); P.nx = static_cast<int>(d[7]);
  P.npart = static_cast<int>(d[8]); P.ncell = static_cast<int>(d[9]); P.nshare = static_cast<int>(d[11]); P.nxg = static_cast<int>(d[12]);
  assert(d[10] == 1 && "k_mus_lw.cuh parks one wrench a walk");
  P.lists = I(0); P.mi = reinterpret_cast<const int4*>(I(1)); P.mf = F(2); P.ci = reinterpret_cast<const int4*>(I(3)); P.cf = F(4);
  P.msi = reinterpret_cast<const int4*>(I(5)); P.msf = F(6); P.wo = I(7); P.si = reinterpret_cast<const int4*>(I(8)); P.sf = F(9);
  P.go = I(10); P.gs = reinterpret_cast<const int4*>(I(11)); P.up = reinterpret_cast<const int4*>(I(12)); P.ti = reinterpret_cast<const int2*>(I(13));
  P.dof_off = I(14); P.dof_src = I(15); P.cell = F(16); P.cell6 = F(17);
  P.ho = I(18); P.hs = reinterpret_cast<const int4*>(I(19)); P.xo = I(20); P.xg = reinterpret_cast<const int4*>(I(21));
  return P;
}

inline unsigned lw_chunks(int n) { return static_cast<unsigned>((n + 31) / 32); }
template <int NM> unsigned lw_turn_grid(int n) { return lw_chunks(n) * static_cast<unsigned>((NM + 31) / 32); }

// one control step's muscle stage: step() once per substep, in order
template <class T, int NM> struct LwFwd {
  using A = LwArr<T, NM>;
  LwProg<T> P;
  int n;
  cudaStream_t s;
  T dt;
  int niter, nsub;
  long long W;   // the words of a substep's record, and its MUS block's first word (taped steps)
  int mus;
  T *pose, *part, *xp, *u, *a[2], *l[2];
  int k = 0;
  static size_t words(const LwProg<T>& P, int n) {
    return static_cast<size_t>(lw_chunks(n)) * 32 *
           (static_cast<size_t>(P.ns) * kLwPose + static_cast<size_t>(P.nent + P.nshare) * 6 + P.nx + 5 * static_cast<size_t>(NM));
  }
  LwFwd(const LwProg<T>& P_, int n_, cudaStream_t s_, T dt_, int niter_, int nsub_, long long W_, int mus_, T* buf)
      : P(P_), n(n_), s(s_), dt(dt_), niter(niter_), nsub(nsub_), W(W_), mus(mus_) {
    const size_t c = static_cast<size_t>(lw_chunks(n)) * 32;
    T* p = buf;
    const auto take = [&](size_t w) { T* o = p; p += c * w; return o; };
    pose = take(static_cast<size_t>(P.ns) * kLwPose); part = take(static_cast<size_t>(P.nent + P.nshare) * 6); xp = take(P.nx); u = take(NM);
    for (int i = 0; i < 2; ++i) { a[i] = take(NM); l[i] = take(NM); }
    assert(static_cast<size_t>(p - buf) == words(P, n));
  }
  void in(const T* x, A o) const { lw_in<T, NM><<<lw_turn_grid<NM>(n), 32, 0, s>>>(n, x, o); }
  void out(A x, T* o) const { lw_out<T, NM><<<lw_turn_grid<NM>(n), 32, 0, s>>>(n, x, o); }
  // q [n][nq], lce0 / a0 / u0 [n][NM]: read at the first substep only; tau [n][nv]; lce1 / a1 [n][NM]: written at the last substep, or at
  // every one (each); rk: the substep's records, null untaped
  void step(const T* q, const T* lce0, const T* a0, const T* u0, T* lce1, T* a1, T* tau, T* rk, bool each) {
    assert(k < nsub);
    const A x = rk ? A{rk + mus, W, n} : A{l[k & 1], 0, n};
    const A y = rk && k + 1 < nsub ? A{rk + static_cast<size_t>(n) * W + mus, W, n} : A{l[(k + 1) & 1], 0, n};
    if (k == 0) { in(lce0, x); in(a0, A{a[0], 0, n}); in(u0, A{u, 0, n}); }
    const unsigned c = lw_chunks(n);
    lw_fk<T><<<c * P.nwalk, 32, 0, s>>>(P, n, q, P.nq, pose);
    lw_mus<T, NM><<<c * P.nlist, 32, 0, s>>>(P, n, q, P.nq, pose, x, a[k & 1], u, dt, niter, y, a[(k + 1) & 1], part, xp);
    lw_tau<T><<<c, P.nwalk * 32, lw_up_shared(P), s>>>(P, n, q, P.nq, pose, part, xp, tau);
    ++k;
    if (each || k == nsub) { out(y, lce1); out(A{a[k & 1], 0, n}, a1); }
  }
};

// its VJP: begin(), step() for k = nsub - 1 .. 0, end()
template <class T, int NM> struct LwAdj {
  using A = LwArr<T, NM>;
  LwProg<T> P;
  int n;
  cudaStream_t s;
  T dt;
  int nsub;
  long long W;
  int mus, qoff;   // the records' MUS block and q
  T *move, *part, *xp, *a, *u, *ub, *lb, *ab, *last;
  static size_t words(const LwProg<T>& P, int n, int nsub) {
    return static_cast<size_t>(lw_chunks(n)) * 32 *
           (static_cast<size_t>(P.ns) * kLwMove + static_cast<size_t>(P.nent + P.nshare) * 12 + P.nx + static_cast<size_t>(nsub + 5) * NM);
  }
  LwAdj(const LwProg<T>& P_, int n_, cudaStream_t s_, T dt_, int nsub_, long long W_, int mus_, int qoff_, T* buf)
      : P(P_), n(n_), s(s_), dt(dt_), nsub(nsub_), W(W_), mus(mus_), qoff(qoff_) {
    const size_t c = static_cast<size_t>(lw_chunks(n)) * 32;
    T* p = buf;
    const auto take = [&](size_t w) { T* o = p; p += c * w; return o; };
    move = take(static_cast<size_t>(P.ns) * kLwMove); part = take(static_cast<size_t>(P.nent + P.nshare) * 12); xp = take(P.nx);
    a = take(static_cast<size_t>(nsub) * NM); u = take(NM); ub = take(NM); lb = take(NM); ab = take(NM); last = take(NM);
    assert(static_cast<size_t>(p - buf) == words(P, n, nsub));
  }
  void in(const T* x, T* o) const { lw_in<T, NM><<<lw_turn_grid<NM>(n), 32, 0, s>>>(n, x, A{o, 0, n}); }
  void out(T* x, T* o) const { lw_out<T, NM><<<lw_turn_grid<NM>(n), 32, 0, s>>>(n, A{x, 0, n}, o); }
  // a0, u0: the control step's; lce_out: its last l_ce; wlce, wact: the loss's cotangents of its last l_ce and activation
  void begin(const T* a0, const T* u0, const T* lce_out, const T* wlce, const T* wact) const {
    in(a0, a); in(u0, u); in(lce_out, last); in(wlce, lb); in(wact, ab);
    if (nsub > 1) lw_act<T, NM><<<lw_chunks(n) * P.nlist, 32, 0, s>>>(P, n, u, dt, nsub - 1, a);
  }
  // tb: the substep's tau cotangent [n][nv]; qb: the path's q cotangent [n][nv]
  void step(int k, T* rec_k, const T* tb, T* qb) const {
    const unsigned c = lw_chunks(n);
    const T* q = rec_k + qoff;
    const A x{rec_k + mus, W, n}, y = k + 1 < nsub ? A{rec_k + static_cast<size_t>(n) * W + mus, W, n} : A{last, 0, n};
    lw_fk_adj<T><<<c * P.nwalk, 32, 0, s>>>(P, n, q, W, tb, move);
    lw_mus_adj<T, NM><<<c * P.nlist, 32, 0, s>>>(P, n, q, W, tb, move, x, a + static_cast<size_t>(k) * c * 32 * NM, u, y, lb, ab, dt, ub,
                                                k + 1 < nsub, part, xp);
    lw_q_adj<T><<<c, P.nwalk * 32, lw_up_shared(P), s>>>(P, n, q, W, tb, move, part, xp, qb);
  }
  void end(T* lcebar, T* actbar, T* ubar) const { out(lb, lcebar); out(ab, actbar); out(ub, ubar); }
};

}  // namespace js::soft::gpu
