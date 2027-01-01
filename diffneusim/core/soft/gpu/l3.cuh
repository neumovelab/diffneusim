#pragma once
// Portions of this file restate MuJoCo 3.16.0's primal Newton solve as core/soft/newton.h translates it
// (https://github.com/google-deepmind/mujoco), Copyright 2021 DeepMind Technologies Limited, and portions are derived from
// NablaEngine (https://github.com/sailab-ai/NablaEngine at 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820,
// src/nablaengine/g1_engine/step.py: substep_post's exact line search and its cap of 40 steps, hessian()'s per-contact
// coefficients, rows_jtf's support-mask gather, the voted warp-uniform branches of DK_UNIFORM, and NEWTON_REUSE's reuse of the
// factor of H when no row changed zone), Copyright 2026 The NablaEngine Authors; both licensed under the Apache License,
// Version 2.0. Changed by this project: rewritten as templated CUDA device code (float, double) on our hand and rows, with
// MuJoCo's warm start, island scale and stopping tests, register-resident contact metadata and staged J. See
// core/soft/NOTICE.md.
// D16 L3: kernel N's work on the GPU (k_post: the solve, implicitfast, the position update), one world
// per 32-thread block. The soft law's Newton solve, templated on the scalar T: float in
// production, double for the correctness gate (the same code, gated against core/soft/newton.h and step.h).
//
// Path R against newton.h (MuJoCo 3.16's mj_solPrimal, Newton):
//   - the same: the warm-start rule (cost comparison, a tie keeps the warm start), the island scale 1 / trace M, the
//     zero-iteration exits, H = M + J' D J on the QUADRATIC rows (MuJoCo's per-entry expression J[q, j] (J[q, i] D_q), rows in
//     order, M added last), Cholesky with newton.h's mindiag rule (MuJoCo's threshold, and the column below a clamped pivot
//     zeroed as mju_cholFactor does: chol_rn.cuh's header), the Newton direction -H^-1 grad, the incremental qacc / Ma /
//     Jaref updates, the stopping tests (improvement in (0, tol), gradient, decrement) and the loop order (step, constraint
//     update, factor, gradient, solve, tests);
//   - different: H is refactored from scratch whenever a row changed its zone and reused otherwise (no rank-1 updates);
//     the line search is an exact 1-D Newton on the piecewise-quadratic cost with a bracket, exiting when a Newton step
//     keeps every row on its piece (NablaEngine's), not PrimalSearch; one more stopping test, a step that changed no zone
//     (on one piece the Newton step lands on the minimizer of a strictly convex cost: exact termination); chol(M) is formed
//     only when the zero-iteration test needs M^-1 grad (MuJoCo's flg_gap matters only once flg_gradient holds) or when
//     there are no rows (the tape's L_H).
//   G1 (f64, v1): a* to 1.8e-13 against newton.h, niter equal to MuJoCo's on every corpus record.
// v2 (the falsifier's re-plan, ordered by v1's phase counters):
//   - the Hessian is assembled straight into the factor's row registers: each active row of J is loaded once (coalesced,
//     one row ahead), staged in shared memory for the broadcast, its all-zero 4-column groups skipped (uniform);
//   - the factor and the triangular solves are chol_rn.cuh's (reciprocal pivots, solves blocked by 8 rows);
//   - branches on warp-uniform values are voted (UNIFORM) so ptxas knows them uniform.
// Lanes: row-per-lane for M v, the assembly, the factor and the solves; lane-per-constraint-row for J v, the line search
// (each lane's rows in registers for all its steps) and the zones; lane-per-dof for J' f (rows in order).
// Deterministic: fixed lane ownership, xor-butterfly warp sums, no atomics. v2 still reads dense J rows from global memory
// (the tape corpus's and L2 v1's format); v3 reads the hand's contact-frame rows (con_J on the support dofs).
#include <cuda_runtime.h>

#include <cassert>
#include <type_traits>

#include "../collide.h"     // V3, normalize3 (mju_normalize3)
#include "../impedance.h"   // kMinVal (mjMINVAL)
#include "../kin.h"         // quat_mul, quat_normalize
#include "../hand.h"
#include "chol_rn.cuh"

// The hand's layout at k_post's six sites. A phase B body's hand holds
// M as kernel P's split storage of ::d16::split::WORDS words, the block L2 copies as it is (l2x14.cuh's HL); a layout without the
// split words is invalid (hand.h: ntri -1), so every reader names them. The bindings assert that this layout is L2's, field by field
// (hand_layout_same). Without D16_NV_GT64 the expansion is the call as it was, token for token.
#if defined(D16_NV_GT64)
#if !defined(D16_SPLIT_DEVICE)
#error "D16_NV_GT64: the body's generated split header (core/soft/gpu/generated/split_<tag>.cuh) comes before l3.cuh"
#endif
#define D16_L3_HAND_LAYOUT(NV, NC, NRH, KD) ::js::soft::hand_layout(NV, NC, NRH, KD, ::d16::split::WORDS)
#else
#define D16_L3_HAND_LAYOUT(NV, NC, NRH, KD) hand_layout(NV, NC, NRH, KD)
#endif

namespace js::soft::gpu::l3 {

constexpr unsigned kFull = 0xffffffffu;
using chol::tri;

// flags per world
constexpr int kFlagOverflow = 1;      // nefc > NR: not solved (the gate fails on any)
constexpr int kFlagWarm = 2;          // the warm start was kept
constexpr int kFlagCap = 4;           // the Newton loop ended at its iteration cap without a stopping test
constexpr int kFlagLsCap = 8;         // some line search ended at its step cap
constexpr int kFlagLanded = 16;       // the loop ended on the zone-stable test (no other test fired)
constexpr int kFlagRankLoss = 32;     // a factorization clamped a pivot to mindiag
constexpr int kFlagHandOrder = 64;    // a hand contact's support slots are not strictly ascending dofs (the gate fails)
constexpr int kFlagStalled = 128;     // the Newton loop ended on a zero step (MuJoCo: alpha 0), the tape's kTapeStalled
constexpr int kZoneWords = 6;         // zone words in shared memory, at least (Shared::kZW: NR / 32 above it; the 14x's big path
                                      // at NR 256 has 8, every G1 and fast-path solve keeps 6, so their layouts are unchanged)
constexpr int kTapeNpose = 32;        // the tape's POSE block (k_pre writes it): the G1's 32 bodies

// the launcher's check of a tape's stride (host side: no device assert in the kernel)
#if defined(D16_NV_GT64)   // a phase B record's layout needs the limit count and the split words (tape.h)
inline bool kpost_tape_ok(const void* tape, long long stride, int nv, int nc, int nrh, int nq, int npose, int nmus, bool lq, int nlim,
                          int mwords) {
  return tape == nullptr || stride >= tape_layout(nq ? nq : nv + 1, nv, nc, nrh, npose ? npose : kTapeNpose, nmus, lq, nlim, mwords).words;
}
#else
inline bool kpost_tape_ok(const void* tape, long long stride, int nv, int nc, int nrh, int nq = 0, int npose = 0, int nmus = 0,
                          bool lq = true) {
  return tape == nullptr || stride >= tape_layout(nq ? nq : nv + 1, nv, nc, nrh, npose ? npose : kTapeNpose, nmus, lq).words;
}
#endif
constexpr int kLsMax = 40;            // line-search steps per search (NablaEngine's cap)

// L3_PROFILE (default off, a separately named build): per-world clock64 cycles by phase, lane 0, a __syncwarp() at every
// mark. Phases: 0 load, 1 warm start, 2 initial gradient, 3 zero-iteration test on M, 4 Hessian assembly + factor (v2 fuses
// them), 5 (unused in v2), 6 solve with H, 7 line search, 8 step update / forces / J'f / tests, 9 implicitfast, 10 outputs
constexpr int kNprof = 11;
#ifdef L3_PROFILE
#define L3_MARK(k) do { __syncwarp(); if (lane == 0) { const long long t_ = clock64(); prof_[k] += t_ - tprev_; tprev_ = t_; } } while (0)
#else
#define L3_MARK(k) do { } while (0)
#endif

// L3_PROFILE's sub-phases inside the hand assembly (cycles summed per block, lane 0, a __syncwarp() at every mark) and its
// counters; the binding points g_l3_sub at a zeroed [grid][kNsub] buffer. 0 zero L, 1 limits (lane 0, one global rowmeta load
// each, dependent), 2 C coefficients + ballots, 3 the pair table, 4 the first contact's staging (one global load, then shared),
// 5 the per-contact loop (shuffles, pairs, the next contact's staging), 6 L += M, 7 the factor; counters: 8 calls, 9 active
// contacts, 10 limit rows
constexpr int kNsub = 11;
#ifdef L3_PROFILE
__device__ long long* g_l3_sub;
#define L3_SUB_START long long tsub_ = clock64()
#define L3_SUB(k) do { __syncwarp(); if (lane == 0) { const long long t_ = clock64(); g_l3_sub[blockIdx.x * kNsub + (k)] += t_ - tsub_; tsub_ = t_; } } while (0)
#define L3_SUB_COUNT(k, v) do { if (lane == 0) g_l3_sub[blockIdx.x * kNsub + (k)] += (v); } while (0)
#else
#define L3_SUB_START do { } while (0)
#define L3_SUB(k) do { } while (0)
#define L3_SUB_COUNT(k, v) do { } while (0)
#endif

// The model's compile-time options (the 14x). The defaults are the G1's, so its instantiations do not
// change. kEuler: MuJoCo's Euler with explicit damping (EULERDAMP off, MuscleMimic's training setup; the damping is in
// qfrc_smooth): qvel' = qvel + h a*, no implicitfast factor, and no L_Q in the tape. kNball: ball joints integrated after
// the free root (mju_quatIntegrate: wxyz qpos, angular velocity in the child's frame, the root rotation's step), one lane
// each; an options type with kNball > 0 also gives __host__ __device__ static constexpr ball_q(b) / ball_d(b) (qpos and dof
// addresses; the model's generated values, the interface note). Their dofs carry hinge_qadr -1
// kLimGuard: a hand with more than 64 limit rows (two per lane) is flagged overflow; the G1's never has (<= 29 active).
// kNq / kNpose: the tape's nq and POSE count (0: the G1's nv + 1 and kTapeNpose)
struct ImplicitFastOpts {
  static constexpr bool kEuler = false, kLimGuard = false;
  static constexpr int kNball = 0, kNq = 0, kNpose = 0;
};
struct EulerOpts {
  static constexpr bool kEuler = true, kLimGuard = false;
  static constexpr int kNball = 0, kNq = 0, kNpose = 0;
};
// the tape's MUS count (an options type may omit kNmus: 0, no MUS block). The record has no L_Q block in the Euler form
// (tape_layout's lq = !kEuler: the 14x record of 1,792 words)
#if defined(D16_NV_GT64)   // the body's limit count (the record's clamp words hold its active-limit mask): required for a phase B body
template <class O, class = void> struct OptNlim { static constexpr int value = -1; };
template <class O> struct OptNlim<O, std::void_t<decltype(O::kNlim)>> { static constexpr int value = O::kNlim; };
#define D16_L3_TAPE_LAYOUT(nq, nv, nc, nrh, np, nm, lq) tape_layout(nq, nv, nc, nrh, np, nm, lq, kTapeNlim, ::d16::split::WORDS)
#else
#define D16_L3_TAPE_LAYOUT(nq, nv, nc, nrh, np, nm, lq) tape_layout(nq, nv, nc, nrh, np, nm, lq)
#endif
template <class O, class = void> struct OptNmus { static constexpr int value = 0; };
template <class O> struct OptNmus<O, std::void_t<decltype(O::kNmus)>> { static constexpr int value = O::kNmus; };
// kLimitMask (the 14x): k_pre14 writes the active-limit mask into the record's clamp words, so k_post leaves them alone
// (an options type may omit it: false, k_post writes the clamp words as before)
template <class O, class = void> struct OptLimitMask { static constexpr bool value = false; };
template <class O> struct OptLimitMask<O, std::void_t<decltype(O::kLimitMask)>> { static constexpr bool value = O::kLimitMask; };

// a warp-uniform condition, voted so that ptxas knows the branch is uniform (NablaEngine's DK_UNIFORM)
__device__ __forceinline__ bool UNIFORM(bool c) { return __all_sync(kFull, c); }

#if defined(D16_B416_KPOST9) && !defined(D16_NV_GT64)
#error "D16_B416_KPOST9 is the 416's kpost14 layout lever (a phase B body, D16_NV_GT64); the 14x and G1 keep their layout"
#endif
// The rows' D, read in place from the world's input (the hand's efcD block, or the dense arrays' D) through the read-only cache: the
// kernels before k_post write those words and nothing changes them during it, so s.D[r] is the value a copy in shared memory held.
// (The copy took NR words per world, 512 B at NR 128, which held the 14x's fast path at 15 worlds per SM.)
template <class T> struct RowsD {
  const T* p;
  __device__ __forceinline__ T operator[](int r) const { return __ldg(p + r); }
};
template <class T, int NV, int NR> struct Shared {
#if defined(D16_NV_GT64)   // M, H and their factor in the body's split storage (chol_split.cuh); xs: a vector in split order
  static constexpr int kTri = ::d16::split::WORDS;
#else
  static constexpr int kTri = NV * (NV + 1) / 2;
#endif
  T L[kTri];   // (v3e: M, qfrc_smooth and qacc_smooth are read from the world's input in global memory through __ldg)
#if defined(D16_NV_GT64)   // (after L, which must stay the struct's first member: tape_copy_factor moves it four words at a time, 16-byte aligned;
  T xs[NV];                //  placed before L, it put L at word 77 and the taped forward faulted with a misaligned address on the device)
#endif
#if defined(D16_B416_KPOST9)   // (deck-only) Mv right after xs, where it is 16-byte aligned: the struct's two
  alignas(16) T Mv[NV];        // alignment paddings (4 B before Mv, 12 B before col) go, so <float, 77, 128> is 10,240 B and kpost14 runs 9 worlds per SM, not 8
#endif
  T qacc[NV], Ma[NV], grad[NV], Mgrad[NV], search[NV], qfrc_c[NV], rinv[NV];
#if !defined(D16_B416_KPOST9)
  alignas(16) T Mv[NV];         // M search; dead during the assembly, which stages rows in it (the second buffer)
#endif
  RowsD<T> D;                   // the rows' D in global memory (set by solve before any read)
  T Jaref[NR], Jv[NR];          // Jv: J search inside the line search, the rows' forces outside it
  static constexpr int kZW = NR / 32 > kZoneWords ? NR / 32 : kZoneWords;
  unsigned zw[kZW];             // the rows' zones (bit r: QUADRATIC), the same as every lane's registers; past NR / 32: 0
  unsigned clw[2];              // the clamp mask's words (the tape's clamp source)
  static_assert(NR % 32 == 0 && NR / 32 <= kZW, "the solve works in 32-row words");
  alignas(16) T col[32];        // the factor's column broadcast; the assembly's first row buffer
  // 16 blocks per SM on sm_86 and sm_89 need <= 5,376 B per block (100 KB per SM, 1 KB reserved per block, 128-byte granularity):
  // <float, 37, 128> (M356C's body) is 5,200 B
};

template <class T> struct Args {
  int nw, nq;
  // inputs, per world: M packed TRI; qfrc_smooth, qacc_smooth, warm start, qvel [NV]; qpos [nq]; nefc; J [NR][NV] row-major;
  // aref, D [NR]; clamp: 2 u32 words (bit d: dof d's actuator at its forcerange)
  const T *M, *qsm, *qa0, *warm, *J, *aref, *D, *qpos, *qvel;
  const int* nefc;
  const unsigned* clamp;
  // model: kd per dof (0: no actuator), hinge_qadr per dof (-1: a free-root dof), the free root at dofs 0..5 / qpos 0..6
  const T* kd;
  const int* hinge_qadr;
  T h, tol;
  int iterations;
  const int* order;   // dispatch: block b solves world order[b] (k_post's row-count sort); null: block b solves world b
  const T* hand;      // k_post: the hand records [nw][hand words] (the dense inputs above are then unused)
  // outputs, per world
  T *a_star, *a_adv, *qvel1, *qpos1, *qfrc_c, *LH, *LQ;
  unsigned* zone;   // [zone_words] per world, bit r: row r QUADRATIC at a* (words past the solve's NR / 32 written 0)
  int zone_words;   // the zone output's stride: >= NR / 32 of every instantiation that writes it
  int *niter, *flags, *nls, *nfact;
  long long* cycles;
  long long* prof;   // [kNprof] per world, written only by an L3_PROFILE build
  T* tape;            // k_post: this substep's tape records (null: none); every word but POSE is written here
#if defined(D16_X14_OBJ)   // the objects build: the worlds whose objects touch the body this substep (objx14.cuh), skipped by k_post's paths
  const int* coupled;
#endif
  long long tape_stride;   // words between consecutive worlds' records: REQUIRED with a tape (contiguous callers pass the
                           // record's words, the world-major [nw][nsub][words] tape passes nsub x words with tape = base +
                           // substep x words). The LAUNCHER asserts tape_stride >= the record's words (kpost_tape_ok):
                           // a device assert in this kernel cost ~1.8k SASS instructions and ~9% (A/B)
};

template <class T> __device__ __forceinline__ T warp_sum(T v) {
#if defined(D16_CPU_STANDIN)
  return __cpu_sum(v);
#else
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
  return v;
#endif
}

// two warp sums in 6 shuffles instead of 10 (v3n): the high half sends its a and the low half its b across, each half then
// reduces one value (4 butterfly steps), and one exchange gives every lane both. Every lane ends bitwise equal (each step
// adds the same two operands on both partners), as in warp_sum.
template <class T> __device__ __forceinline__ void warp_sum2(T& a, T& b, int lane) {
#if defined(D16_CPU_STANDIN)
  __cpu_sum2(a, b);
#else
  const bool hi = (lane & 16) != 0;
  const T recv = __shfl_xor_sync(kFull, hi ? a : b, 16);
  T v = hi ? b + recv : a + recv;
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(kFull, v, o);
  const T other = __shfl_xor_sync(kFull, v, 16);
  a = hi ? other : v;
  b = hi ? v : other;
#endif
}

// dot of two shared NV vectors
template <class T, int NV> __device__ __forceinline__ T vdot(const T* a, const T* b, int lane) {
  T s = T(0);
  for (int i = lane; i < NV; i += 32) s += a[i] * b[i];
  return warp_sum(s);
}

// vdot with a in global memory (read-only), the same order
template <class T, int NV> __device__ __forceinline__ T vdot_g(const T* a, const T* b, int lane) {
  T s = T(0);
  for (int i = lane; i < NV; i += 32) s += __ldg(a + i) * b[i];
  return warp_sum(s);
}

// out = A v, A symmetric as its packed lower triangle (global, read-only: the world's M), row per lane
template <class T, int NV> __device__ void matvec(const T* A, const T* v, T* out, int lane) {
  for (int i = lane; i < NV; i += 32) {
    T acc = T(0);
#pragma unroll
    for (int j = 0; j < NV; ++j) acc += __ldg(A + (j <= i ? tri(i, j) : tri(j, i))) * v[j];
    out[i] = acc;
  }
  __syncwarp();
}

// k_post's M and H operations on a phase B body's split storage. The solve's call sites name them
// through the L3_* macros below; without D16_NV_GT64 each macro expands to the dense call as it was, token for token.
#if defined(D16_NV_GT64)
// the split word of the dense entry (i, j), either order; -1 where the split holds a structural zero (gen_split.py's gSplitWord)
__device__ __forceinline__ int split_word(int i, int j) { return chol::split_ld(&::d16::split::gSplitWord[i >= j ? tri(i, j) : tri(j, i)]); }
// out = M v, M in split storage in global memory: a row per lane, the structural zeros skipped
template <class T, int NV> __device__ void matvec_split(const T* A, const T* v, T* out, int lane) {
  for (int i = lane; i < NV; i += 32) {
    T acc = T(0);
    for (int j = 0; j < NV; ++j) {
      const int w = split_word(i, j);
      if (w >= 0) acc += __ldg(A + w) * v[j];
    }
    out[i] = acc;
  }
  __syncwarp();
}
// the factor of s.L in place with the forward solve fused on s.Mgrad: s.xs = L^-1 Mgrad (split order); returns the clamped pivots
template <class T, int NV, int NR> __device__ __forceinline__ int split_factor_mgrad(Shared<T, NV, NR>& s, int lane) {
  chol::split_gather<T>(s.Mgrad, s.xs, lane);
  return chol::split_factor_fwd<T>(s.L, s.rinv, s.col, s.Mv, T(kMinVal), lane, s.xs);
}
// after split_factor_mgrad or split_solve_fwd_mgrad: Mgrad = L^-T xs (the global dof order)
template <class T, int NV, int NR> __device__ __forceinline__ void split_solve_bwd_mgrad(Shared<T, NV, NR>& s, int lane) {
  chol::split_solve_bwd<T>(s.L, s.rinv, s.xs, lane);
  chol::split_scatter<T>(s.xs, s.Mgrad, lane);
}
// on a stored factor: xs = L^-1 Mgrad (split order); split_solve_bwd_mgrad finishes
template <class T, int NV, int NR> __device__ __forceinline__ void split_solve_fwd_mgrad(Shared<T, NV, NR>& s, int lane) {
  chol::split_gather<T>(s.Mgrad, s.xs, lane);
  chol::split_solve_fwd<T>(s.L, s.rinv, s.xs, lane);
}
#define L3_FACTOR_M(s, lane) split_factor_mgrad<T, NV, NR>(s, lane)
#define L3_SOLVE_BWD(s, lane) split_solve_bwd_mgrad<T, NV, NR>(s, lane)
#define L3_SOLVE_FWD(s, lane) split_solve_fwd_mgrad<T, NV, NR>(s, lane)
#define L3_MATVEC(M, v, out, lane) matvec_split<T, NV>(M, v, out, lane)
#define L3_M_DIAG(M, i) __ldg(M + split_word(i, i))
#define L3_TRI(i, j) split_word(i, j)
#else
#define L3_FACTOR_M(s, lane) chol::factor_fwd<T, NV>(s.L, s.rinv, s.col, s.Mv, T(kMinVal), lane, s.Mgrad)
#define L3_SOLVE_BWD(s, lane) chol::solve_bwd<T, NV>(s.L, s.rinv, s.Mgrad, lane)
#define L3_SOLVE_FWD(s, lane) chol::solve_fwd<T, NV>(s.L, s.rinv, s.Mgrad, lane)
#define L3_MATVEC(M, v, out, lane) matvec<T, NV>(M, v, out, lane)
#define L3_M_DIAG(M, i) __ldg(M + tri(i, i))
#define L3_TRI(i, j) tri(i, j)
#endif

// out[r] = J[r] . v (- sub[r]) for the nefc rows, a row per lane (J in global memory, L1-cached)
template <class T, int NV> __device__ void rows_dot(const T* J, const T* v, const T* sub, T* out, int nefc, int lane) {
  for (int r = lane; r < nefc; r += 32) {
    const T* Jr = J + r * NV;
    T acc = T(0);
#pragma unroll 7
    for (int j = 0; j < NV; ++j) acc += __ldg(Jr + j) * v[j];
    out[r] = sub ? acc - __ldg(sub + r) : acc;
  }
  __syncwarp();
}

// out = J' f over the rows with f != 0 in row order (mju_mulMatTVec), a dof per lane
template <class T, int NV> __device__ void mul_JT(const T* J, const T* f, T* out, int nefc, int lane) {
  for (int i = lane; i < NV; i += 32) {
    T acc = T(0);
    for (int r = 0; r < nefc; ++r) {
      const T fr = f[r];
      if (fr != T(0)) acc += __ldg(J + r * NV + i) * fr;
    }
    out[i] = acc;
  }
  __syncwarp();
}

// the first QUADRATIC row after q (uniform; -1: none)
template <class T, int NV, int NR> __device__ __forceinline__ int next_row(const Shared<T, NV, NR>& s, int q) {
  const int q1 = q + 1;
  for (int t = q1 >> 5; t < NR / 32; ++t) {
    unsigned m = s.zw[t];
    const int b = q1 - 32 * t;
    if (b > 0) m &= ~0u << b;
    if (m) return 32 * t + __ffs(m) - 1;
  }
  return -1;
}

// H = M + J' D J over the QUADRATIC rows (s.zw), assembled into the factor's row registers, then factored into s.L / s.rinv.
// MuJoCo's order (mju_sqrMatTD_impl, then mju_addToSymSparse): per row in row order, entry (i, j) += J[q, j] (J[q, i] D_q)
// where J[q, i] != 0, then M. Lane r holds row r < 32; the tail rows' entries (32 + t, r) on lane r and their block on every
// lane, the factor's layout. Returns the number of clamped pivots.
template <class T, int NV, int NR>
__device__ __noinline__ int assemble_factor(Shared<T, NV, NR>& s, const T* J, const T* M, int lane) {
  constexpr int NT = chol::Dims<NV>::NT, NTB = chol::Dims<NV>::NTB;
  const int r = lane;
  T a[32], tt[NT], tb[NTB];
#pragma unroll
  for (int j = 0; j < 32; ++j) a[j] = T(0);
#pragma unroll
  for (int t = 0; t < NT; ++t) tt[t] = T(0);
#pragma unroll
  for (int u = 0; u < NTB; ++u) tb[u] = T(0);
  int q = next_row(s, -1);
  T jl = T(0), jt[NT], dq = T(0);
#pragma unroll
  for (int t = 0; t < NT; ++t) jt[t] = T(0);
  if (q >= 0) {
    const T* Jq = J + q * NV;
    jl = __ldg(Jq + r); dq = s.D[q];
#pragma unroll
    for (int t = 0; t < NT; ++t) jt[t] = __ldg(Jq + 32 + t);
  }
  int buf = 0;
  while (q >= 0) {
    const int qn = next_row(s, q);   // the next row's loads issued before this row's arithmetic
    T jln = T(0), jtn[NT], dqn = T(0);
#pragma unroll
    for (int t = 0; t < NT; ++t) jtn[t] = T(0);
    if (qn >= 0) {
      const T* Jq = J + qn * NV;
      jln = __ldg(Jq + r); dqn = s.D[qn];
#pragma unroll
      for (int t = 0; t < NT; ++t) jtn[t] = __ldg(Jq + 32 + t);
    }
    T* rb = buf ? s.Mv : s.col;   // double buffer: one __syncwarp() per row
    rb[r] = jl;
    const unsigned nz = __ballot_sync(kFull, jl != T(0));   // the row's nonzero columns 0..31
    __syncwarp();
    if (jl != T(0)) {
      const T sc = jl * dq;   // J[q, i] D_q of row i = r
#pragma unroll
      for (int g = 0; g < 32; g += 4) {
        if (!((nz >> g) & 0xfu)) continue;   // uniform: four zero columns add nothing
        if (g > r) continue;
        T c[4];
        chol::load4(rb + g, c);
#pragma unroll
        for (int m = 0; m < 4; ++m)
          if (g + m <= r) a[g + m] += c[m] * sc;
      }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      if (jt[t] == T(0)) continue;   // uniform
      const T sct = jt[t] * dq;    // J[q, 32 + t] D_q of row 32 + t
      tt[t] += jl * sct;
#pragma unroll
      for (int u = 0; u <= t; ++u) tb[t * (t + 1) / 2 + u] += jt[u] * sct;
    }
    jl = jln; dq = dqn;
#pragma unroll
    for (int t = 0; t < NT; ++t) jt[t] = jtn[t];
    q = qn;
    buf ^= 1;
  }
#pragma unroll
  for (int j = 0; j < 32; ++j)
    if (j <= r) a[j] += __ldg(M + tri(r, j));
#pragma unroll
  for (int t = 0; t < NT; ++t) {
    tt[t] += __ldg(M + tri(32 + t, r));
#pragma unroll
    for (int u = 0; u <= t; ++u) tb[t * (t + 1) / 2 + u] += __ldg(M + tri(32 + t, 32 + u));
  }
  __syncwarp();   // the last staged row is read before the factor reuses col
  return chol::factor_regs<T, NV, true>(a, tt, tb, s.L, s.rinv, s.col, s.Mv, T(kMinVal), lane, s.Mgrad);   // rhs (v3g)
}

// rows' forces into s.Jv (-D jar where jar < 0) and the zone words (every lane holds all RT words, s.zw too); returns the
// rows whose zone differs from old (when given)
template <class T, int NV, int NR>
__device__ __forceinline__ int constraint_update(Shared<T, NV, NR>& s, int nefc, unsigned* zw, const unsigned* old, int lane) {
  constexpr int RT = NR / 32;
  int nchg = 0;
#pragma unroll
  for (int t = 0; t < RT; ++t) {
    const int r = lane + 32 * t;
    bool q = false;
    if (r < nefc) {
      const T jar = s.Jaref[r];
      q = jar < T(0);
      s.Jv[r] = q ? -s.D[r] * jar : T(0);
    }
    zw[t] = __ballot_sync(kFull, q);
    if (lane == t) s.zw[t] = zw[t];
    if (old) nchg += __popc(zw[t] ^ old[t]);
  }
  __syncwarp();
  return nchg;
}

// The solve's object policy (free objects coupled to the body, docs/free-objects.md section 3.1; objx14.cuh ObjSolve): NoObj, the
// default, has none, and every hook below sits in an if constexpr on kOn, so a solve without objects compiles to what it was.
struct NoObj {
  static constexpr bool kOn = false;
};

// The exact line search along s.search: returns alpha and the cost decrease (improvement, MuJoCo's -p.cost). Mv = M search
// and Jv = J search are left in shared memory for the update. With objects (Obj::kOn) the objects' dofs join: their part of
// |search|^2, of search . (Ma - qfrc_smooth) and of search' M search, and their columns of J search.
template <class T, int NV, int NR, class Rows, class Obj = NoObj>
__device__ __forceinline__ T line_search(Shared<T, NV, NR>& s, const Rows& R, const T* M, const T* qsm, int nefc, int lane,
                                         T* impr, int* nsteps, bool* capped, Obj* ob = nullptr) {
  constexpr int RT = NR / 32;
  *impr = T(0);
  T ss = T(0), g1 = T(0);   // |search|^2 and quadGauss[1] = search . (Ma - qfrc_smooth), one paired reduction (v3n)
  for (int i = lane; i < NV; i += 32) {
    const T si = s.search[i];
    ss += si * si;
    g1 += si * (s.Ma[i] - __ldg(qsm + i));
  }
  if constexpr (Obj::kOn) ob->search_terms(ss, g1, lane);
  warp_sum2(ss, g1, lane);
  const T snorm = sqrt(ss);
  if (UNIFORM(snorm < T(kMinVal))) return T(0);
  L3_MATVEC(M, s.search, s.Mv, lane);
  R.jv(s, s.search, nullptr, s.Jv, lane);
  T g2 = T(0.5) * vdot<T, NV>(s.search, s.Mv, lane);                                     // quadGauss[2]
  if constexpr (Obj::kOn) {
    ob->mv_search(lane);
    ob->jv(Obj::kSearch, nullptr, s.Jv, lane);
    g2 += T(0.5) * ob->dot(Obj::kSearch, Obj::kMv, lane);
  }
  T x0[RT], jv[RT], dd[RT];
#pragma unroll
  for (int t = 0; t < RT; ++t) {
    const int r = lane + 32 * t;
    const bool v = r < nefc;
    x0[t] = v ? s.Jaref[r] : T(0);
    jv[t] = v ? s.Jv[r] : T(0);
    dd[t] = v ? s.D[r] : T(0);
  }
  if constexpr (Obj::kOn) ob->ls_prepare(s, dd, lane);   // the elliptic contacts' rows leave the per-row pieces; their cones' quadratics
  const T eps = T(sizeof(T) == 4 ? 1.1920929e-7 : 2.220446049250313e-16);
  T alpha = T(0), lo = T(0), hi = T(0), d0 = T(0);
  bool has_hi = false, newton = false;
  unsigned zprev = 0u;
  int k = 0;
  for (;; ++k) {
    T fd = T(0), fdd = T(0);
    unsigned z = 0u;
#pragma unroll
    for (int t = 0; t < RT; ++t) {
      const T x = x0[t] + alpha * jv[t];
      if (x < T(0)) { z |= 1u << t; fd += dd[t] * x * jv[t]; fdd += dd[t] * jv[t] * jv[t]; }
    }
    bool curved = false;   // an elliptic contact in its cone zone at alpha: the cost is not quadratic there (no exact piece)
    if constexpr (Obj::kOn) curved = ob->ls_terms(alpha, fd, fdd, z, lane);
    if (k > 0 && __all_sync(kFull, newton && z == zprev && !curved)) break;   // the Newton step stayed on its piece: exact
    if (k == kLsMax) { *capped = true; break; }
    warp_sum2(fd, fdd, lane);
    fd += g1 + T(2) * alpha * g2;
    fdd += T(2) * g2;
    if (k == 0) {
      d0 = fd;
      if (UNIFORM(!(d0 < T(0)))) break;   // not a descent direction (at the optimum up to roundoff): alpha stays 0
    }
    if (UNIFORM(fabs(fd) <= eps * fabs(d0))) break;   // stationary to roundoff
    if (fd < T(0)) lo = alpha; else { hi = alpha; has_hi = true; }
    T nx = alpha - fd / fdd;
    newton = nx > lo && (!has_hi || nx < hi);
    if (!newton) nx = has_hi ? T(0.5) * (lo + hi) : T(2) * fmax(alpha, T(1e-6));
    zprev = z;
    alpha = nx;
  }
  *nsteps += k;
  // the cost change at alpha (the rows on their pieces there, Gauss in closed form)
  T dc = T(0);
#pragma unroll
  for (int t = 0; t < RT; ++t) {
    const T x = x0[t] + alpha * jv[t];
    const T c1 = x < T(0) ? T(0.5) * dd[t] * x * x : T(0);
    const T c0 = x0[t] < T(0) ? T(0.5) * dd[t] * x0[t] * x0[t] : T(0);
    dc += c1 - c0;
  }
  if constexpr (Obj::kOn) dc += ob->ls_cost(alpha, lane);   // the elliptic contacts' cost change (ellipticCostDif)
  dc = warp_sum(dc) + alpha * g1 + alpha * alpha * g2;
  *impr = -dc;
  return alpha;
}

// mju_quatIntegrate (step.h quat_integrate): quat <- normalize4(quat) * axisangle(vel / |vel|, h |vel|)
template <class T> __device__ void quat_integrate(T* quat, const T* vel, T h) {
  V3<T> a{vel[0], vel[1], vel[2]};
  const T n = normalize3(a);
  const T angle = h * n;
  T qrot[4] = {T(1), T(0), T(0), T(0)};
  if (angle != T(0)) {
    const T sn = sin(T(0.5) * angle);
    qrot[0] = cos(T(0.5) * angle); qrot[1] = a.x * sn; qrot[2] = a.y * sn; qrot[3] = a.z * sn;
  }
  quat_normalize(quat);
  T rq[4];
  quat_mul(quat, qrot, rq);
  for (int k = 0; k < 4; ++k) quat[k] = rq[k];
}

// one world's inputs, from the dense arrays (the tape corpus's format) or from a hand record
template <class T> struct WorldIn {
  const T *M, *qsm, *qa0, *D, *aref;   // M packed TRI; aref, D [nefc]
  unsigned cl0, cl1;
  int nefc;
  bool overflow;
};

// one world: the solve, the tape's factors, implicitfast and the position update; Rows: the constraint rows' operations
// (jv: out = J v - sub; jtf: out = J' f over the rows with f != 0; assemble_factor: H at the zones s.zw into s.L, factored)
// Obj: the objects coupled to the body this substep (NoObj: none; objx14.cuh ObjSolve): the objects-first elimination of
// docs/free-objects.md section 3.1. Their dofs join every vector operation, their rows (the object-body contacts, hand contacts whose
// object columns ob holds, and the coupled objects' floor rows after the hand's) join J v and J' f, and the Newton direction is
// the exact one of the joint H through ob's 6 x 6 blocks and the Schur complement S = H_bb - W W' factored here at the body's nv.
template <class T, int NV, int NR, class Rows, class Opt = ImplicitFastOpts, class Obj = NoObj>
__device__ void solve(const Args<T>& A, Shared<T, NV, NR>& s, const WorldIn<T>& in, const Rows& R, int w, int lane, Obj* ob = nullptr) {
#if defined(D16_NV_GT64)   // M's and H's words in the split storage (the dense outputs below copy as many)
  constexpr int RT = NR / 32, NTRI = ::d16::split::WORDS;
#else
  constexpr int RT = NR / 32, NTRI = NV * (NV + 1) / 2;
#endif
  const long long t0 = clock64();
#ifdef L3_PROFILE
  long long prof_[kNprof];
  for (int k = 0; k < kNprof; ++k) prof_[k] = 0;
  long long tprev_ = t0;
#endif
  const T* M = in.M;       // global: read through __ldg (v3e)
  const T* qsm = in.qsm;   // qfrc_smooth, global
  const T* qa0 = in.qa0;   // qacc_smooth, global
  const T* aref = in.aref;
  const int nefc = in.nefc;
  const unsigned cl0 = in.cl0, cl1 = in.cl1;
#if defined(D16_NV_GT64)   // implicitfast's L_Q and the actuator clamp words cover NV <= 64; a phase B body runs Euler
  static_assert(Opt::kEuler, "a phase B body (NV > 64) runs the Euler form: no implicitfast factor in k_post");
#endif
  const T tol = A.tol;
  int flags = 0, niter = 0, nls = 0, nfact = 0;
  if (in.overflow || nefc > NR) {
    if (lane == 0) { A.flags[w] = kFlagOverflow; A.niter[w] = 0; A.nls[w] = 0; A.nfact[w] = 0; A.cycles[w] = 0; }
    R.tape_overflow(A, w, lane);
    // not solved: the substep HOLDS the state (q1 = q, v1 = v, the warm start carried, a_adv 0), a defined output whose VJP is the
    // identity (the G1 adjoint skips the record, shell_adj.h; the 14x's training path fails fast on the record, train14.Window14).
    // Earlier nothing was written here and the ping-pong output kept stale memory (the G1's substep 1: the slot's state from a
    // window earlier, zeros in the first window; the 14x: the state two substeps back)
    {
      const int nq = A.nq;
      const T* q = A.qpos + w * nq;
      T* q1 = A.qpos1 + w * nq;
      for (int i = lane; i < nq; i += 32) q1[i] = q[i];
      for (int i = lane; i < NV; i += 32) {
        A.qvel1[w * NV + i] = A.qvel[w * NV + i];
        A.a_star[w * NV + i] = A.warm[w * NV + i];
        A.a_adv[w * NV + i] = T(0);
      }
    }
    return;
  }
  for (int i = lane; i < NV; i += 32) s.qfrc_c[i] = T(0);
  if (lane == 0) s.D.p = in.D;
  if (lane < Shared<T, NV, NR>::kZW) s.zw[lane] = 0u;
  if (lane < 2) s.clw[lane] = lane ? cl1 : cl0;
  __syncwarp();
  L3_MARK(0);
  unsigned zw[RT];
#pragma unroll
  for (int t = 0; t < RT; ++t) zw[t] = 0u;
  bool lcur = false;   // s.L holds the factor of H at the current zones
  if (nefc == 0) {     // qacc = qacc_smooth, no rows: L_H = chol(M)
    for (int i = lane; i < NV; i += 32) { s.qacc[i] = __ldg(qa0 + i); s.Mgrad[i] = T(0); }   // (the fused rhs: unused)
    for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldg(M + e);
    __syncwarp();
    if (L3_FACTOR_M(s, lane)) flags |= kFlagRankLoss;
    lcur = true;
  } else {
    // warm start (engine_forward.c:1071-1150): the warm start's total cost against qacc_smooth's (Gauss 0 there)
    for (int i = lane; i < NV; i += 32) {
      const T a0 = __ldg(qa0 + i);
      s.qacc[i] = A.warm[w * NV + i];
      s.grad[i] = a0;                      // qacc_smooth staged (s.grad is free until the gradient)
      s.Mgrad[i] = s.qacc[i] - a0;         // da (scratch)
    }
    if constexpr (Obj::kOn) ob->warm_start(lane);   // the same three on the objects' dofs
    __syncwarp();
    flags |= R.jv(s, s.qacc, aref, s.Jaref, lane);   // jar at the warm start (and the hand's slot-order check)
    R.jv(s, s.grad, aref, s.Jv, lane);                // jar at qacc_smooth (scratch)
    if constexpr (Obj::kOn) { ob->jv(Obj::kQacc, aref, s.Jaref, lane); ob->jv(Obj::kGrad, aref, s.Jv, lane); }
    // (v3d's fused pair of passes, a second vector inside contact_jv, measured 12% slower overall in an interleaved A/B:
    // the hot line-search J v carried the doubled loop; reverted)
    L3_MATVEC(M, s.Mgrad, s.Mv, lane);                   // M da
    T cw = T(0), cs = T(0);
#pragma unroll
    for (int t = 0; t < RT; ++t) {
      const int r = lane + 32 * t;
      if (r < nefc) {
        const T jw = s.Jaref[r], js = s.Jv[r];
        if (jw < T(0)) cw += T(0.5) * s.D[r] * jw * jw;
        if (js < T(0)) cs += T(0.5) * s.D[r] * js * js;
      }
    }
    for (int i = lane; i < NV; i += 32) cw += T(0.5) * s.Mgrad[i] * s.Mv[i];   // + 0.5 da' M da, in the same sum (v3n)
    if constexpr (Obj::kOn) cw += ob->gauss_da(lane);
    warp_sum2(cw, cs, lane);
    if (UNIFORM(!(cw > cs))) flags |= kFlagWarm;
    else {   // qacc_smooth
      for (int i = lane; i < NV; i += 32) s.qacc[i] = s.grad[i];   // qacc_smooth (staged above)
      for (int r = lane; r < nefc; r += 32) s.Jaref[r] = s.Jv[r];
      if constexpr (Obj::kOn) ob->copy(Obj::kQacc, Obj::kGrad, lane);
      __syncwarp();
    }
    L3_MARK(1);
    // the solver's context: Ma, the rows at qacc, the gradient (mj_solPrimal :2853-2945)
    T trace = T(0);
    for (int i = lane; i < NV; i += 32) trace += L3_M_DIAG(M, i);
    if constexpr (Obj::kOn) trace += ob->trace(lane);   // the island's scale: 1 / trace of its M
    const T scale = T(1) / warp_sum(trace);
    L3_MATVEC(M, s.qacc, s.Ma, lane);
    if constexpr (Obj::kOn) ob->ma(lane);
    constraint_update<T, NV, NR>(s, nefc, zw, nullptr, lane);
    if constexpr (Obj::kOn) ob->cones(s, zw, nullptr, lane);   // the elliptic contacts' zones, forces and cone Hessians
    R.jtf(s, s.Jv, s.qfrc_c, lane);
    for (int i = lane; i < NV; i += 32) { const T g = s.Ma[i] - __ldg(qsm + i) - s.qfrc_c[i]; s.grad[i] = g; s.Mgrad[i] = g; }
    if constexpr (Obj::kOn) ob->gradient(s.Jv, lane);
    __syncwarp();
    L3_MARK(2);
    // zero-iteration exits: done = flg_gap && flg_gradient; flg_gap (M^-1 grad) is formed only when flg_gradient holds
    T gg = vdot<T, NV>(s.grad, s.grad, lane);
    if constexpr (Obj::kOn) gg += ob->dot(Obj::kGrad, Obj::kGrad, lane);
    const bool flg_gradient = UNIFORM(scale * sqrt(gg) < tol);
    bool done = false;
    if (flg_gradient) {
      for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldg(M + e);
      __syncwarp();
      L3_FACTOR_M(s, lane);   // chol(M) (MuJoCo: qLD), forward fused
      L3_SOLVE_BWD(s, lane);
      if constexpr (Obj::kOn) {
        ob->minv_grad(lane);   // the objects' M is diagonal
        done = UNIFORM(fmax(T(0), T(0.5) * scale * (vdot<T, NV>(s.grad, s.Mgrad, lane) + ob->dot(Obj::kGrad, Obj::kMgrad, lane))) < tol);
      } else {
        done = UNIFORM(fmax(T(0), T(0.5) * scale * vdot<T, NV>(s.grad, s.Mgrad, lane)) < tol);
      }
    }
    L3_MARK(3);
    if (!done) {
      for (int i = lane; i < NV; i += 32) s.Mgrad[i] = s.grad[i];   // the factor's fused rhs (v3g)
      __syncwarp();
      if constexpr (Obj::kOn) ob->prefactor(s, lane);   // the objects' blocks and W at the zones; rhs g_b - W y
      if (R.assemble_factor(s, lane)) flags |= kFlagRankLoss;
      ++nfact;
      lcur = true;
      L3_MARK(4);
      L3_SOLVE_BWD(s, lane);
      if constexpr (Obj::kOn) {
        ob->back(s, lane);   // the objects' part of H^-1 grad
        done = flg_gradient && UNIFORM(fmax(T(0), T(0.5) * scale * (vdot<T, NV>(s.grad, s.Mgrad, lane) + ob->dot(Obj::kGrad, Obj::kMgrad, lane))) < tol);
      } else {
        done = flg_gradient && UNIFORM(fmax(T(0), T(0.5) * scale * vdot<T, NV>(s.grad, s.Mgrad, lane)) < tol);
      }
      L3_MARK(6);
    }
    for (int i = lane; i < NV; i += 32) s.search[i] = -s.Mgrad[i];
    if constexpr (Obj::kOn) ob->neg(Obj::kSearch, Obj::kMgrad, lane);
    __syncwarp();
    bool stopped = done;
    while (!done && niter < A.iterations) {
      T ls_impr;
      bool lscap = false;
      const T alpha = line_search<T, NV, NR, Rows, Obj>(s, R, M, qsm, nefc, lane, &ls_impr, &nls, &lscap, ob);
      L3_MARK(7);
      if (lscap) flags |= kFlagLsCap;
      if (UNIFORM(alpha == T(0))) { stopped = true; flags |= kFlagStalled; break; }   // MuJoCo: no step, not an iteration
      for (int i = lane; i < NV; i += 32) { s.qacc[i] += alpha * s.search[i]; s.Ma[i] += alpha * s.Mv[i]; }
      for (int r = lane; r < nefc; r += 32) s.Jaref[r] += alpha * s.Jv[r];
      if constexpr (Obj::kOn) ob->step(alpha, lane);
      __syncwarp();
      unsigned old[RT];
#pragma unroll
      for (int t = 0; t < RT; ++t) old[t] = zw[t];
      int nchg = constraint_update<T, NV, NR>(s, nefc, zw, old, lane);
      if constexpr (Obj::kOn) nchg += ob->cones(s, zw, old, lane);   // (a contact in its cone zone refactors every iteration)
      R.jtf(s, s.Jv, s.qfrc_c, lane);   // before the refactor: the hand's assembly stages rows in s.Jv (the forces)
      for (int i = lane; i < NV; i += 32) { const T g = s.Ma[i] - __ldg(qsm + i) - s.qfrc_c[i]; s.grad[i] = g; s.Mgrad[i] = g; }
      if constexpr (Obj::kOn) ob->gradient(s.Jv, lane);
      __syncwarp();
      L3_MARK(8);
      if (UNIFORM(nchg != 0)) {   // a refactor with the forward solve fused (v3g), then the backward half
        if constexpr (Obj::kOn) ob->prefactor(s, lane);
        if (R.assemble_factor(s, lane)) flags |= kFlagRankLoss;
        ++nfact;
        L3_MARK(4);
        L3_SOLVE_BWD(s, lane);
      } else {   // the factor is reused: both halves column by column (v3j)
        if constexpr (Obj::kOn) ob->rhs(s, lane);   // the blocks and W are those of the unchanged zones
        L3_SOLVE_FWD(s, lane);
        L3_SOLVE_BWD(s, lane);
      }
      if constexpr (Obj::kOn) ob->back(s, lane);
      L3_MARK(6);
      const T improvement = scale * ls_impr;
      T gradient, decrement;
      if constexpr (Obj::kOn) {
        gradient = scale * sqrt(vdot<T, NV>(s.grad, s.grad, lane) + ob->dot(Obj::kGrad, Obj::kGrad, lane));
        decrement = fmax(T(0), T(0.5) * scale * (vdot<T, NV>(s.grad, s.Mgrad, lane) + ob->dot(Obj::kGrad, Obj::kMgrad, lane)));
      } else {
        gradient = scale * sqrt(vdot<T, NV>(s.grad, s.grad, lane));
        decrement = fmax(T(0), T(0.5) * scale * vdot<T, NV>(s.grad, s.Mgrad, lane));
      }
      ++niter;
      const bool mj = UNIFORM((improvement > T(0) && improvement < tol) || gradient < tol || decrement < tol);
      if (mj || nchg == 0) {
        if (!mj) flags |= kFlagLanded;
        stopped = true;
        break;
      }
      for (int i = lane; i < NV; i += 32) s.search[i] = -s.Mgrad[i];
      if constexpr (Obj::kOn) ob->neg(Obj::kSearch, Obj::kMgrad, lane);
      __syncwarp();
      L3_MARK(8);
    }
    L3_MARK(8);
    if (!stopped) flags |= kFlagCap;
    if (!lcur) {   // done at the zero-iteration test: the tape's factor at the final zones
      if constexpr (Obj::kOn) ob->prefactor(s, lane);
      if (R.assemble_factor(s, lane)) flags |= kFlagRankLoss;
      ++nfact;
      L3_MARK(4);
    }
  }
  // outputs of the solve and the tape's L_H
  // (the dense LH / LQ / zone / qfrc_c outputs are optional: null when a tape carries them; a_star is the next warm start)
  if (A.LH) {
    T* LH = A.LH + w * NTRI;
    for (int e = lane; e < NTRI; e += 32) LH[e] = s.L[e];
  }
  for (int i = lane; i < NV; i += 32) A.a_star[w * NV + i] = s.qacc[i];
  if (A.qfrc_c)
    for (int i = lane; i < NV; i += 32) A.qfrc_c[w * NV + i] = s.qfrc_c[i];
  if (A.zone) {
#pragma unroll
    for (int t = 0; t < RT; ++t)
      if (lane == t) A.zone[w * A.zone_words + t] = zw[t];
    for (int t = RT + lane; t < A.zone_words; t += 32) A.zone[w * A.zone_words + t] = 0u;
  }
  __syncwarp();
  R.tape_LH(A, s, w, lane);   // the tape's L_H from s.L, before implicitfast reuses it
  L3_MARK(10);
  // implicitfast (step.h): qH = M + h kd on the unclamped actuated dofs; a_adv = qH^-1 (qfrc_smooth + qfrc_constraint).
  // The Euler form (Opt::kEuler: a_adv = a*; no dense LQ output, no tape L_Q) compiles it out through constant guards at
  // this scope: an if constexpr block around it moved one instruction in four of the G1 build's functions,
  // and the G1's SASS must stay identical
  for (int e = lane; e < (Opt::kEuler ? 0 : NTRI); e += 32) s.L[e] = __ldg(M + e);
  __syncwarp();
  for (int i = lane; i < NV; i += 32) {
    const T kd = Opt::kEuler ? T(0) : A.kd[i];
#if defined(D16_NV_GT64)   // a phase B body runs Euler (asserted in solve), where no dof is clamped here; no shift past bit 31
    const bool clamped = i < 64 && ((i < 32 ? cl0 >> i : cl1 >> (i - 32)) & 1u) != 0u;
#else
    const bool clamped = ((i < 32 ? cl0 >> i : cl1 >> (i - 32)) & 1u) != 0u;
#endif
    if (kd != T(0) && !clamped) s.L[L3_TRI(i, i)] += A.h * kd;
    s.Mgrad[i] = Opt::kEuler ? s.qacc[i] : __ldg(qsm + i) + s.qfrc_c[i];
  }
  __syncwarp();
  if (!Opt::kEuler && L3_FACTOR_M(s, lane)) flags |= kFlagRankLoss;
  if (!Opt::kEuler) L3_SOLVE_BWD(s, lane);
  if (!Opt::kEuler && A.LQ) {
    T* LQ = A.LQ + w * NTRI;
    for (int e = lane; e < NTRI; e += 32) LQ[e] = s.L[e];
  }
  L3_MARK(9);
  // mj_advance: qvel += h a_adv; positions with the new qvel (the free root: mju_quatIntegrate, body-frame angular velocity)
  const T h = A.h;
  for (int i = lane; i < NV; i += 32) {
    T v1 = A.qvel[w * NV + i] + h * s.Mgrad[i];
    if constexpr (Obj::kOn) v1 = ob->body_v1(i, A.qvel[w * NV + i], h * s.Mgrad[i], v1);   // (the impact impulse on the body: objx14.cuh)
    s.Mv[i] = v1;   // (scratch: qvel')
    A.a_adv[w * NV + i] = s.Mgrad[i];
    A.qvel1[w * NV + i] = v1;
  }
  __syncwarp();
  const int nq = A.nq;
  const T* q = A.qpos + w * nq;
  T* q1 = A.qpos1 + w * nq;
  for (int i = lane; i < NV; i += 32) {
    const int qa = A.hinge_qadr[i];
    if (qa >= 0) q1[qa] = q[qa] + h * s.Mv[i];
  }
#if defined(D16_BODY_NOFREE_ROOT)   // the root is a hinge, slide or ball joint: no 7 root coordinates (a hinge or slide root is in
  // hinge_qadr above, a ball root is a ball below); lane 0 keeps the status writes, ball k is on lane k
  static_assert(!Opt::kFreeRoot, "D16_BODY_NOFREE_ROOT: the options' root is not a free joint");
#ifndef KP14_PLANT
#define KP14_PLANT 0
#endif
  // (the planted faults 4 and 98 sync before their stores, so that the CPU engine's fibers, which run one lane at a time between syncs,
  // order them after the hinges' as a warp's lockstep does)
  if (lane == 0) { A.flags[w] = flags; A.niter[w] = niter; A.nls[w] = nls; A.nfact[w] = nfact; }
  if constexpr (Opt::kNball > 0) {
    static_assert(Opt::kNball <= 31, "one lane per ball");
    if (KP14_PLANT == 98) __syncwarp();
    if (KP14_PLANT == 98 ? lane <= Opt::kNball : lane < Opt::kNball) {   // (planted 98: the free root's lane layout, qa = 3 on lane 0)
      int qa = KP14_PLANT == 98 ? 3 : 0, da = KP14_PLANT == 98 ? 3 : 0;
#pragma unroll
      for (int k = 0; k < Opt::kNball; ++k)
        if (lane == k + (KP14_PLANT == 98 ? 1 : 0)) { qa = Opt::ball_q(k); da = Opt::ball_d(k); }
      T quat[4];
      for (int k = 0; k < 4; ++k) quat[k] = q[qa + k];
      quat_integrate(quat, s.Mv + da, h);
      for (int k = 0; k < 4; ++k) q1[qa + k] = quat[k];
    }
  }
  if (KP14_PLANT == 4) {   // (planted: the free root's block run on a body without one)
    __syncwarp();
    if (lane == 0) {
      T root[7];
      for (int k = 0; k < 7; ++k) root[k] = q[k];
      for (int k = 0; k < 3; ++k) root[k] += h * s.Mv[k];
      quat_integrate(root + 3, s.Mv + 3, h);
      for (int k = 0; k < 7; ++k) q1[k] = root[k];
    }
  }
#else
  if (lane == 0) {
    T root[7];
    for (int k = 0; k < 7; ++k) root[k] = q[k];
    for (int k = 0; k < 3; ++k) root[k] += h * s.Mv[k];
    if (Opt::kNball == 0) quat_integrate(root + 3, s.Mv + 3, h);   // (with balls: below, one copy for every quaternion)
    for (int k = 0; k < 7; ++k) q1[k] = root[k];
    A.flags[w] = flags; A.niter[w] = niter; A.nls[w] = nls; A.nfact[w] = nfact;
  }
  if constexpr (Opt::kNball > 0) {   // the root's rotation on lane 0, ball b on lane 1 + b: one inline quat_integrate (a
    // second copy beside the root's raised the kernel's spills 32 -> 80 B and cost +3.9%)
    static_assert(Opt::kNball <= 31, "one lane per ball");
    if (lane <= Opt::kNball) {
      int qa = 3, da = 3;
#pragma unroll
      for (int k = 0; k < Opt::kNball; ++k)
        if (lane == k + 1) { qa = Opt::ball_q(k); da = Opt::ball_d(k); }
      T quat[4];
      for (int k = 0; k < 4; ++k) quat[k] = q[qa + k];
      quat_integrate(quat, s.Mv + da, h);
      for (int k = 0; k < 4; ++k) q1[qa + k] = quat[k];
    }
  }
#endif
  if constexpr (Obj::kOn) {
    static_assert(Opt::kEuler, "objects coupled to the body: the 14x's Euler form");
    ob->finish(lane);   // the coupled objects: warm = qacc, Euler (qvel += h qacc, the position, mju_quatIntegrate)
  }
  R.template tape_rest<!Opt::kEuler>(A, s, w, lane, niter, flags);   // the rest but POSE (L_Q s.L, a_adv s.Mgrad, a* s.qacc)
  if (lane == 0) A.cycles[w] = clock64() - t0;
  L3_MARK(10);
  if (lane == 0) {
#ifdef L3_PROFILE
    for (int k = 0; k < kNprof; ++k) A.prof[w * kNprof + k] = prof_[k];
#endif
  }
}


// ---- the constraint rows' operations: the dense rows (the tape corpus's / L2 v1's format) ----
template <class T, int NV, int NR> struct DenseRows {
  const T* J;   // [NR][NV]
  const T* M;   // packed TRI (global)
  int nefc;
  __device__ __forceinline__ int jv(Shared<T, NV, NR>&, const T* v, const T* sub, T* out, int lane) const {
    rows_dot<T, NV>(J, v, sub, out, nefc, lane);
    return 0;
  }

  __device__ __forceinline__ void jtf(Shared<T, NV, NR>&, const T* f, T* out, int lane) const {
    mul_JT<T, NV>(J, f, out, nefc, lane);
  }
  __device__ __forceinline__ int assemble_factor(Shared<T, NV, NR>& s, int lane) const {
    return l3::assemble_factor<T, NV, NR>(s, J, M, lane);
  }
  __device__ __forceinline__ void tape_LH(const Args<T>&, Shared<T, NV, NR>&, int, int) const {}
  template <bool kLQ = true>
  __device__ __forceinline__ void tape_rest(const Args<T>&, Shared<T, NV, NR>&, int, int, int, int) const {}
  __device__ __forceinline__ void tape_overflow(const Args<T>&, int, int) const {}
};

// ---- the hand's rows (core/soft/hand.h): limits +-e_dof; contacts as contact-frame rows on their support dofs ----
// v3b: each lane holds its two contacts' metadata (c = lane, lane + 32) for the whole solve (loaded once per world); the
// assembly stages each active contact's J in a shared double buffer with the next contact's loads in flight; J'f loads one
// contact ahead.
#if defined(D16_NV_GT64)
// The phase B body's contact side. KD 20 support slots in five dof words per
// contact, three dofs per lane in J'f (NV <= 96), dof masks of three words (the 2-word mask's shift past dof 63 was undefined),
// and up to four limit rows per lane (nlim <= 128; the 416 has 100 limits). Arithmetic and order as the 14x
// path in the #else branch, which stays as it was token for token.
constexpr int kConW = 5, kLimJ = 4, kPairJ = 7;   // dof words per contact, limit rows per lane, slot pairs per lane
// a support slot's dof from the contact's five packed dof words (slot s may be a runtime value)
__device__ __forceinline__ int slot_dof(unsigned w0, unsigned w1, unsigned w2, unsigned w3, unsigned w4, int s) {
  const unsigned w = s < 4 ? w0 : (s < 8 ? w1 : (s < 12 ? w2 : (s < 16 ? w3 : w4)));
  return static_cast<int>((w >> (8 * (s & 3))) & 255u);
}

template <class T> struct ConLane {   // this lane's contacts c = lane (j = 0) and lane + 32 (j = 1); nd 0 past ncon
  unsigned meta0, meta1, d00, d01, d02, d03, d04, d10, d11, d12, d13, d14;
  unsigned lim0, lim1, lim2, lim3;   // limit rows r = lane + 32 j: their rowmeta (0 past nlim)
  unsigned pr0, pr1, pr2, pr3, pr4, pr5, pr6;   // slot pairs p = lane + 32 j: a | b << 8 (a >= b); p >= 210 has a >= 20, never a slot
  T mu0, mu1;
};
__device__ __forceinline__ unsigned con_pair_word(int p) {   // slot pair p = a (a + 1) / 2 + b, a >= b
  const int a = tri_row(p);
  return static_cast<unsigned>(a) | static_cast<unsigned>(p - a * (a + 1) / 2) << 8;
}
template <class T> __device__ __forceinline__ unsigned con_lim(const ConLane<T>& c, int j) {   // limit word j (j uniform or unrolled)
  return j == 0 ? c.lim0 : (j == 1 ? c.lim1 : (j == 2 ? c.lim2 : c.lim3));
}

template <class T, int NV, int NC, int NRH, int KD>
__device__ __forceinline__ ConLane<T> con_lane(const T* rec, int ncon, int nlim, int lane) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
  static_assert(NC <= 64 && KD == 4 * kConW && NV <= 96 && (KD * (KD + 1) / 2 + 31) / 32 == kPairJ,
                "two contacts per lane; five dof words per contact; three dofs per lane; seven slot pairs per lane");
  ConLane<T> c{};
  const int c0 = lane, c1 = lane + 32;
  c.meta0 = c0 < ncon ? tape_get_u(rec, H.conmeta + c0) : 0u;
  c.meta1 = c1 < ncon ? tape_get_u(rec, H.conmeta + c1) : 0u;
  c.mu0 = c0 < ncon ? rec[H.conmu + c0] : T(0);
  c.mu1 = c1 < ncon ? rec[H.conmu + c1] : T(0);
  const int o0 = H.condof + c0 * (KD / 4), o1 = H.condof + c1 * (KD / 4);
  c.d00 = c0 < ncon ? tape_get_u(rec, o0) : ~0u; c.d01 = c0 < ncon ? tape_get_u(rec, o0 + 1) : ~0u;
  c.d02 = c0 < ncon ? tape_get_u(rec, o0 + 2) : ~0u; c.d03 = c0 < ncon ? tape_get_u(rec, o0 + 3) : ~0u;
  c.d04 = c0 < ncon ? tape_get_u(rec, o0 + 4) : ~0u;
  c.d10 = c1 < ncon ? tape_get_u(rec, o1) : ~0u; c.d11 = c1 < ncon ? tape_get_u(rec, o1 + 1) : ~0u;
  c.d12 = c1 < ncon ? tape_get_u(rec, o1 + 2) : ~0u; c.d13 = c1 < ncon ? tape_get_u(rec, o1 + 3) : ~0u;
  c.d14 = c1 < ncon ? tape_get_u(rec, o1 + 4) : ~0u;
  c.lim0 = lane < nlim ? tape_get_u(rec, H.rowmeta + lane) : 0u;
  c.lim1 = lane + 32 < nlim ? tape_get_u(rec, H.rowmeta + lane + 32) : 0u;
  c.lim2 = lane + 64 < nlim ? tape_get_u(rec, H.rowmeta + lane + 64) : 0u;
  c.lim3 = lane + 96 < nlim ? tape_get_u(rec, H.rowmeta + lane + 96) : 0u;
  c.pr0 = con_pair_word(lane); c.pr1 = con_pair_word(lane + 32); c.pr2 = con_pair_word(lane + 64);
  c.pr3 = con_pair_word(lane + 96); c.pr4 = con_pair_word(lane + 128); c.pr5 = con_pair_word(lane + 160);
  c.pr6 = con_pair_word(lane + 192);
  return c;
}

// one contact's J v on its lane: d_n, d_t1, d_t2 over its support, then its rows d_n + s mu d_t; a strict-order check
template <class T, int NV, int KD>
__device__ __forceinline__ bool contact_jv(const T* Jc, unsigned meta, T mu, unsigned w0, unsigned w1, unsigned w2,
                                           unsigned w3, unsigned w4, const T* v, const T* sub, T* out) {
  T j[3 * KD];
#pragma unroll
  for (int e = 0; e < 3 * KD; e += 4) chol::load4(Jc + e, j + e);
  const int nd = hand_con_nd(meta), row0 = hand_con_row0(meta);
  T d0 = T(0), d1 = T(0), d2 = T(0);
  int prev = -1;
  bool bad = false;
#pragma unroll
  for (int sl = 0; sl < KD; ++sl) {
    if (sl < nd) {
      const int dof = slot_dof(w0, w1, w2, w3, w4, sl);
      bad |= dof <= prev || dof >= NV;
      prev = dof;
      const T x = v[dof < NV ? dof : 0];
      d0 += j[sl] * x; d1 += j[KD + sl] * x; d2 += j[2 * KD + sl] * x;
    }
  }
  if (hand_con_condim(meta) == 1) {
    out[row0] = sub ? d0 - sub[row0] : d0;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const T val = d0 + (k % 2 == 0 ? mu : -mu) * (k < 2 ? d1 : d2);
      out[row0 + k] = sub ? val - sub[row0 + k] : val;
    }
  }
  return bad;
}

// out[r] = J_r v (- sub[r]); returns kFlagHandOrder when some contact's slots are not strictly ascending dofs
template <class T, int NV, int NC, int NRH, int KD>
__device__ __noinline__ int hand_jv(const T* rec, int ncon, int nlim, ConLane<T> cl, const T* v, const T* sub, T* out,
                                    int lane) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
#pragma unroll
  for (int j = 0; j < kLimJ; ++j) {   // limit rows r = lane + 32 j: their meta in registers
    const int r = lane + 32 * j;
    if (r < nlim) {
      const uint32_t m = con_lim(cl, j);
      const T x = v[hand_row_index(m)];
      const T val = hand_row_neg(m) ? -x : x;
      out[r] = sub ? val - sub[r] : val;
    }
  }
  bool bad = false;
  if (lane < ncon)
    bad |= contact_jv<T, NV, KD>(rec + H.conJ + lane * 3 * KD, cl.meta0, cl.mu0, cl.d00, cl.d01, cl.d02, cl.d03, cl.d04, v, sub,
                                 out);
  if (lane + 32 < ncon)
    bad |= contact_jv<T, NV, KD>(rec + H.conJ + (lane + 32) * 3 * KD, cl.meta1, cl.mu1, cl.d10, cl.d11, cl.d12, cl.d13, cl.d14,
                                 v, sub, out);
  const bool any_bad = __any_sync(kFull, bad);
  __syncwarp();
  return any_bad ? kFlagHandOrder : 0;
}

// a contact's frame forces (sum f, mu (f0 - f1), mu (f2 - f3); condim 1: f0) and its 3-word support mask, on its lane
template <class T, int NV, int KD>
__device__ __forceinline__ void contact_g(unsigned meta, T mu, unsigned w0, unsigned w1, unsigned w2, unsigned w3, unsigned w4,
                                         const T* f, T& g0, T& g1, T& g2, unsigned& m0, unsigned& m1, unsigned& m2) {
  const int nd = hand_con_nd(meta), row0 = hand_con_row0(meta);
  g0 = g1 = g2 = T(0); m0 = m1 = m2 = 0u;
  if (nd == 0) return;
  if (hand_con_condim(meta) == 1) {
    g0 = f[row0];
  } else {
    const T f0 = f[row0], f1 = f[row0 + 1], f2 = f[row0 + 2], f3 = f[row0 + 3];
    g0 = f0 + f1 + f2 + f3; g1 = mu * (f0 - f1); g2 = mu * (f2 - f3);
  }
  static_assert(NV <= 96, "the contact dof mask covers 96 dofs (three words)");
#pragma unroll
  for (int sl = 0; sl < KD; ++sl)
    if (sl < nd) {
      const int dof = slot_dof(w0, w1, w2, w3, w4, sl);
      if (dof < 32) m0 |= 1u << dof; else if (dof < 64) m1 |= 1u << (dof - 32); else if (dof < NV) m2 |= 1u << (dof - 64);
    }
}

// out = J' f over the rows with f != 0: three dofs per lane (dA = lane, dB = lane + 32, dC = lane + 64); the limits in row order,
// then the contacts in contact order, each (sum f) Jn + mu (f0 - f1) Jt1 + mu (f2 - f3) Jt2 on its support; the next contact's
// loads in flight
template <class T, int NV, int NC, int NRH, int KD>
__device__ __noinline__ void hand_jtf(const T* rec, int ncon, int nlim, ConLane<T> cl, const T* f, T* out, int lane) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
  T ga0, ga1, ga2, gb0, gb1, gb2;
  unsigned ma0, ma1, ma2, mb0, mb1, mb2;
  contact_g<T, NV, KD>(cl.meta0, cl.mu0, cl.d00, cl.d01, cl.d02, cl.d03, cl.d04, f, ga0, ga1, ga2, ma0, ma1, ma2);
  contact_g<T, NV, KD>(cl.meta1, cl.mu1, cl.d10, cl.d11, cl.d12, cl.d13, cl.d14, f, gb0, gb1, gb2, mb0, mb1, mb2);
  const int dA = lane, dB = lane + 32, dC = lane + 64;
  const bool hasB = dB < NV, hasC = dC < NV;
  T accA = T(0), accB = T(0), accC = T(0);
  for (int r = 0; r < nlim; ++r) {   // limit rows: J = +-e_dof (their meta from lane r & 31's word r >> 5)
    const uint32_t m = __shfl_sync(kFull, con_lim(cl, r >> 5), r & 31);
    const T fr = f[r];
    if (fr == T(0)) continue;   // uniform
    const int dof = hand_row_index(m);
    const T val = hand_row_neg(m) ? -fr : fr;
    if (dof == dA) accA += val;
    if (hasB && dof == dB) accB += val;
    if (hasC && dof == dC) accC += val;
  }
  const unsigned below = (1u << lane) - 1u;
  // contact c's broadcast and this lane's loads (Jn, Jt1, Jt2 at its slot), fetched one contact ahead
  struct Fetch { T c0, c1, c2, xa[3], xb[3], xc[3]; bool ina, inb, inc; };
  auto fetch = [&](int c) {
    Fetch q{};
    const bool second = c >= 32;   // uniform
    const int src = c & 31;
    q.c0 = __shfl_sync(kFull, second ? gb0 : ga0, src);
    q.c1 = __shfl_sync(kFull, second ? gb1 : ga1, src);
    q.c2 = __shfl_sync(kFull, second ? gb2 : ga2, src);
    const unsigned m0 = __shfl_sync(kFull, second ? mb0 : ma0, src), m1 = __shfl_sync(kFull, second ? mb1 : ma1, src),
                   m2 = __shfl_sync(kFull, second ? mb2 : ma2, src);
    q.ina = q.c0 != T(0) && ((m0 >> lane) & 1u);
    q.inb = q.c0 != T(0) && hasB && ((m1 >> lane) & 1u);
    q.inc = q.c0 != T(0) && hasC && ((m2 >> lane) & 1u);
    const T* Jc = rec + H.conJ + c * 3 * KD;
    if (q.ina) {
      const int k = __popc(m0 & below);
      q.xa[0] = Jc[k]; q.xa[1] = Jc[KD + k]; q.xa[2] = Jc[2 * KD + k];
    }
    if (q.inb) {
      const int k = __popc(m0) + __popc(m1 & below);
      q.xb[0] = Jc[k]; q.xb[1] = Jc[KD + k]; q.xb[2] = Jc[2 * KD + k];
    }
    if (q.inc) {
      const int k = __popc(m0) + __popc(m1) + __popc(m2 & below);
      q.xc[0] = Jc[k]; q.xc[1] = Jc[KD + k]; q.xc[2] = Jc[2 * KD + k];
    }
    return q;
  };
  if (ncon > 0) {
    Fetch cur = fetch(0);
    for (int c = 0; c < ncon; ++c) {
      Fetch nxt{};
      if (c + 1 < ncon) nxt = fetch(c + 1);
      if (cur.ina) accA += cur.c0 * cur.xa[0] + cur.c1 * cur.xa[1] + cur.c2 * cur.xa[2];
      if (cur.inb) accB += cur.c0 * cur.xb[0] + cur.c1 * cur.xb[1] + cur.c2 * cur.xb[2];
      if (cur.inc) accC += cur.c0 * cur.xc[0] + cur.c1 * cur.xc[1] + cur.c2 * cur.xc[2];
      cur = nxt;
    }
  }
  out[dA] = accA;
  if (hasB) out[dB] = accB;
  if (hasC) out[dC] = accC;
  __syncwarp();
}
#else
// a support slot's dof from the contact's four packed dof words (slot s may be a runtime value)
__device__ __forceinline__ int slot_dof(unsigned w0, unsigned w1, unsigned w2, unsigned w3, int s) {
  const unsigned w = s < 4 ? w0 : (s < 8 ? w1 : (s < 12 ? w2 : w3));
  return static_cast<int>((w >> (8 * (s & 3))) & 255u);
}

template <class T> struct ConLane {   // this lane's contacts c = lane (j = 0) and lane + 32 (j = 1); nd 0 past ncon
  unsigned meta0, meta1, d00, d01, d02, d03, d10, d11, d12, d13;
  unsigned lim0, lim1;   // limit rows r = lane, lane + 32: their rowmeta (0 past nlim)
  unsigned pr0, pr1, pr2, pr3, pr4;   // this lane's support-slot pairs p = lane + 32 j: a | b << 8 (a >= b), constant per world
  T mu0, mu1;
#if defined(D16_X14_CAP_EXT)   // the larger capacity: contacts lane + 64 (j = 2) and lane + 96 (j = 3), nd 0 past ncon
  unsigned meta2, meta3, d20, d21, d22, d23, d30, d31, d32, d33;
  T mu2, mu3;
#endif
};
__device__ __forceinline__ unsigned con_pair_word(int p) {   // slot pair p = a (a + 1) / 2 + b, a >= b
  const int a = tri_row(p);
  return static_cast<unsigned>(a) | static_cast<unsigned>(p - a * (a + 1) / 2) << 8;
}

template <class T, int NV, int NC, int NRH, int KD>
__device__ __forceinline__ ConLane<T> con_lane(const T* rec, int ncon, int nlim, int lane) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128   // contacts 0..127 on the lanes; those past them read from the hand where they are used
  static_assert(NC <= 192 && KD == 16, "four contacts per lane, the rest in two more 32-contact words; four dof words per contact");
#elif defined(D16_X14_CAP_EXT)
  static_assert(NC <= 128 && KD == 16, "four contacts per lane; four dof words per contact");
#else
  static_assert(NC <= 64 && KD == 16, "two contacts per lane; four dof words per contact");
#endif
  ConLane<T> c{};
  const int c0 = lane, c1 = lane + 32;
  c.meta0 = c0 < ncon ? tape_get_u(rec, H.conmeta + c0) : 0u;
  c.meta1 = c1 < ncon ? tape_get_u(rec, H.conmeta + c1) : 0u;
  c.mu0 = c0 < ncon ? rec[H.conmu + c0] : T(0);
  c.mu1 = c1 < ncon ? rec[H.conmu + c1] : T(0);
  const int o0 = H.condof + c0 * (KD / 4), o1 = H.condof + c1 * (KD / 4);
  c.d00 = c0 < ncon ? tape_get_u(rec, o0) : ~0u; c.d01 = c0 < ncon ? tape_get_u(rec, o0 + 1) : ~0u;
  c.d02 = c0 < ncon ? tape_get_u(rec, o0 + 2) : ~0u; c.d03 = c0 < ncon ? tape_get_u(rec, o0 + 3) : ~0u;
  c.d10 = c1 < ncon ? tape_get_u(rec, o1) : ~0u; c.d11 = c1 < ncon ? tape_get_u(rec, o1 + 1) : ~0u;
  c.d12 = c1 < ncon ? tape_get_u(rec, o1 + 2) : ~0u; c.d13 = c1 < ncon ? tape_get_u(rec, o1 + 3) : ~0u;
#if defined(D16_X14_CAP_EXT)
  const int c2 = lane + 64, c3 = lane + 96;
  c.meta2 = c2 < ncon ? tape_get_u(rec, H.conmeta + c2) : 0u;
  c.meta3 = c3 < ncon ? tape_get_u(rec, H.conmeta + c3) : 0u;
  c.mu2 = c2 < ncon ? rec[H.conmu + c2] : T(0);
  c.mu3 = c3 < ncon ? rec[H.conmu + c3] : T(0);
  const int o2 = H.condof + c2 * (KD / 4), o3 = H.condof + c3 * (KD / 4);
  c.d20 = c2 < ncon ? tape_get_u(rec, o2) : ~0u; c.d21 = c2 < ncon ? tape_get_u(rec, o2 + 1) : ~0u;
  c.d22 = c2 < ncon ? tape_get_u(rec, o2 + 2) : ~0u; c.d23 = c2 < ncon ? tape_get_u(rec, o2 + 3) : ~0u;
  c.d30 = c3 < ncon ? tape_get_u(rec, o3) : ~0u; c.d31 = c3 < ncon ? tape_get_u(rec, o3 + 1) : ~0u;
  c.d32 = c3 < ncon ? tape_get_u(rec, o3 + 2) : ~0u; c.d33 = c3 < ncon ? tape_get_u(rec, o3 + 3) : ~0u;
#endif
  c.lim0 = lane < nlim ? tape_get_u(rec, H.rowmeta + lane) : 0u;
  c.lim1 = lane + 32 < nlim ? tape_get_u(rec, H.rowmeta + lane + 32) : 0u;
  c.pr0 = con_pair_word(lane); c.pr1 = con_pair_word(lane + 32); c.pr2 = con_pair_word(lane + 64);
  c.pr3 = con_pair_word(lane + 96); c.pr4 = con_pair_word(lane + 128);
  return c;
}

// one contact's J v on its lane: d_n, d_t1, d_t2 over its support, then its rows d_n + s mu d_t; a strict-order check
template <class T, int NV, int KD>
__device__ __forceinline__ bool contact_jv(const T* Jc, unsigned meta, T mu, unsigned w0, unsigned w1, unsigned w2,
                                           unsigned w3, const T* v, const T* sub, T* out) {
  T j[3 * KD];
#pragma unroll
  for (int e = 0; e < 3 * KD; e += 4) chol::load4(Jc + e, j + e);
  const int nd = hand_con_nd(meta), row0 = hand_con_row0(meta);
  T d0 = T(0), d1 = T(0), d2 = T(0);
  int prev = -1;
  bool bad = false;
#pragma unroll
  for (int sl = 0; sl < KD; ++sl) {
    if (sl < nd) {
      const int dof = slot_dof(w0, w1, w2, w3, sl);
      bad |= dof <= prev || dof >= NV;
      prev = dof;
      const T x = v[dof < NV ? dof : 0];
      d0 += j[sl] * x; d1 += j[KD + sl] * x; d2 += j[2 * KD + sl] * x;
    }
  }
  if (hand_con_condim(meta) == 1) {
    out[row0] = sub ? d0 - sub[row0] : d0;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const T val = d0 + (k % 2 == 0 ? mu : -mu) * (k < 2 ? d1 : d2);
      out[row0 + k] = sub ? val - sub[row0 + k] : val;
    }
  }
  return bad;
}

// out[r] = J_r v (- sub[r]); returns kFlagHandOrder when some contact's slots are not strictly ascending dofs
template <class T, int NV, int NC, int NRH, int KD>
__device__ __noinline__ int hand_jv(const T* rec, int ncon, int nlim, ConLane<T> cl, const T* v, const T* sub, T* out,
                                    int lane) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
#pragma unroll
  for (int j = 0; j < 2; ++j) {   // limit rows r = lane, lane + 32: their meta in registers
    const int r = lane + 32 * j;
    if (r < nlim) {
      const uint32_t m = j ? cl.lim1 : cl.lim0;
      const T x = v[hand_row_index(m)];
      const T val = hand_row_neg(m) ? -x : x;
      out[r] = sub ? val - sub[r] : val;
    }
  }
  bool bad = false;
  if (lane < ncon)
    bad |= contact_jv<T, NV, KD>(rec + H.conJ + lane * 3 * KD, cl.meta0, cl.mu0, cl.d00, cl.d01, cl.d02, cl.d03, v, sub, out);
  if (lane + 32 < ncon)
    bad |= contact_jv<T, NV, KD>(rec + H.conJ + (lane + 32) * 3 * KD, cl.meta1, cl.mu1, cl.d10, cl.d11, cl.d12, cl.d13, v,
                                 sub, out);
#if defined(D16_X14_CAP_EXT)
  if (lane + 64 < ncon)
    bad |= contact_jv<T, NV, KD>(rec + H.conJ + (lane + 64) * 3 * KD, cl.meta2, cl.mu2, cl.d20, cl.d21, cl.d22, cl.d23, v,
                                 sub, out);
  if (lane + 96 < ncon)
    bad |= contact_jv<T, NV, KD>(rec + H.conJ + (lane + 96) * 3 * KD, cl.meta3, cl.mu3, cl.d30, cl.d31, cl.d32, cl.d33, v,
                                 sub, out);
#endif
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128   // contacts lane + 128, lane + 160: their meta, friction and dof words from the hand
#pragma unroll
  for (int j = 4; j < NC / 32; ++j) {
    const int c = lane + 32 * j;
    if (c < ncon) {
      const int o = H.condof + c * (KD / 4);
      bad |= contact_jv<T, NV, KD>(rec + H.conJ + c * 3 * KD, tape_get_u(rec, H.conmeta + c), rec[H.conmu + c], tape_get_u(rec, o),
                                   tape_get_u(rec, o + 1), tape_get_u(rec, o + 2), tape_get_u(rec, o + 3), v, sub, out);
    }
  }
#endif
  const bool any_bad = __any_sync(kFull, bad);
  __syncwarp();
  return any_bad ? kFlagHandOrder : 0;
}

// a contact's frame forces (sum f, mu (f0 - f1), mu (f2 - f3); condim 1: f0) and support mask, on its lane
template <class T, int NV, int KD>
__device__ __forceinline__ void contact_g(unsigned meta, T mu, unsigned w0, unsigned w1, unsigned w2, unsigned w3,
                                         const T* f, T& g0, T& g1, T& g2, unsigned& lo, unsigned& hi) {
  const int nd = hand_con_nd(meta), row0 = hand_con_row0(meta);
  g0 = g1 = g2 = T(0); lo = hi = 0u;
  if (nd == 0) return;
  if (hand_con_condim(meta) == 1) {
    g0 = f[row0];
  } else {
    const T f0 = f[row0], f1 = f[row0 + 1], f2 = f[row0 + 2], f3 = f[row0 + 3];
    g0 = f0 + f1 + f2 + f3; g1 = mu * (f0 - f1); g2 = mu * (f2 - f3);
  }
#pragma unroll
  for (int sl = 0; sl < KD; ++sl)
    if (sl < nd) {
      const int dof = slot_dof(w0, w1, w2, w3, sl);
      if (dof < 32) lo |= 1u << dof; else if (dof < NV) hi |= 1u << (dof - 32);
    }
}

// out = J' f over the rows with f != 0: a lane per dof (rows 32.. on lanes 0..); the limits in row order, then the contacts in
// contact order, each (sum f) Jn + mu (f0 - f1) Jt1 + mu (f2 - f3) Jt2 on its support; the next contact's loads in flight
template <class T, int NV, int NC, int NRH, int KD>
__device__ __noinline__ void hand_jtf(const T* rec, int ncon, int nlim, ConLane<T> cl, const T* f, T* out, int lane) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
  T ga0, ga1, ga2, gb0, gb1, gb2;
  unsigned la, ha, lb, hb;
  contact_g<T, NV, KD>(cl.meta0, cl.mu0, cl.d00, cl.d01, cl.d02, cl.d03, f, ga0, ga1, ga2, la, ha);
  contact_g<T, NV, KD>(cl.meta1, cl.mu1, cl.d10, cl.d11, cl.d12, cl.d13, f, gb0, gb1, gb2, lb, hb);
#if defined(D16_X14_CAP_EXT)
  T gc0, gc1, gc2, gd0, gd1, gd2;
  unsigned lc, hc, ld, hd;
  contact_g<T, NV, KD>(cl.meta2, cl.mu2, cl.d20, cl.d21, cl.d22, cl.d23, f, gc0, gc1, gc2, lc, hc);
  contact_g<T, NV, KD>(cl.meta3, cl.mu3, cl.d30, cl.d31, cl.d32, cl.d33, f, gd0, gd1, gd2, ld, hd);
#endif
  const int dA = lane, dB = lane + 32;
  const bool hasB = dB < NV;
  T accA = T(0), accB = T(0);
  for (int r = 0; r < nlim; ++r) {   // limit rows: J = +-e_dof (their meta from lane r's registers)
#if defined(D16_CPU_STANDIN)
    const uint32_t m = tape_get_u(rec, H.rowmeta + r);   // (the record these registers were loaded from: no collective)
#else
    const uint32_t m = __shfl_sync(kFull, r < 32 ? cl.lim0 : cl.lim1, r & 31);
#endif
    const T fr = f[r];
    if (fr == T(0)) continue;   // uniform
    const int dof = hand_row_index(m);
    const T val = hand_row_neg(m) ? -fr : fr;
    if (dof == dA) accA += val;
    if (hasB && dof == dB) accB += val;
  }
  const unsigned below = (1u << lane) - 1u;
  // contact c's broadcast and this lane's loads (Jn, Jt1, Jt2 at its slot), fetched one contact ahead
  struct Fetch { T c0, c1, c2, xa[3], xb[3]; bool ina, inb; };
  auto fetch = [&](int c) {
    Fetch q{};
#if defined(D16_X14_CAP_EXT)   // contact c's lane quarter (uniform): c >> 5 picks j = 0..3
    const int jq = c >> 5;
    const int src = c & 31;
    auto pk = [&](auto a, auto b, auto x, auto y) { return jq == 0 ? a : (jq == 1 ? b : (jq == 2 ? x : y)); };
    q.c0 = __shfl_sync(kFull, pk(ga0, gb0, gc0, gd0), src);
    q.c1 = __shfl_sync(kFull, pk(ga1, gb1, gc1, gd1), src);
    q.c2 = __shfl_sync(kFull, pk(ga2, gb2, gc2, gd2), src);
    const unsigned lo = __shfl_sync(kFull, pk(la, lb, lc, ld), src), hi = __shfl_sync(kFull, pk(ha, hb, hc, hd), src);
#else
    const bool second = c >= 32;   // uniform
    const int src = c & 31;
#if defined(D16_CPU_STANDIN)
    unsigned lo = second ? lb : la, hi = second ? hb : ha;
    q.c0 = second ? gb0 : ga0; q.c1 = second ? gb1 : ga1; q.c2 = second ? gb2 : ga2;
    __cpu_broadcast(src, q.c0, q.c1, q.c2, lo, hi);
#else
    q.c0 = __shfl_sync(kFull, second ? gb0 : ga0, src);
    q.c1 = __shfl_sync(kFull, second ? gb1 : ga1, src);
    q.c2 = __shfl_sync(kFull, second ? gb2 : ga2, src);
    const unsigned lo = __shfl_sync(kFull, second ? lb : la, src), hi = __shfl_sync(kFull, second ? hb : ha, src);
#endif
#endif
    q.ina = q.c0 != T(0) && ((lo >> lane) & 1u);
    q.inb = q.c0 != T(0) && hasB && ((hi >> lane) & 1u);
    const T* Jc = rec + H.conJ + c * 3 * KD;
    if (q.ina) {
      const int k = __popc(lo & below);
      q.xa[0] = Jc[k]; q.xa[1] = Jc[KD + k]; q.xa[2] = Jc[2 * KD + k];
    }
    if (q.inb) {
      const int k = __popc(lo) + __popc(hi & below);
      q.xb[0] = Jc[k]; q.xb[1] = Jc[KD + k]; q.xb[2] = Jc[2 * KD + k];
    }
    return q;
  };
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128   // contacts 0..127 from the lanes' registers as above, then each further 32 from the hand
  // (lane k loads contact q0 + k and forms its forces once; the 32 are then taken in order): every contact in contact order
  const int nlo = ncon < 128 ? ncon : 128;
  if (nlo > 0) {
    Fetch cur = fetch(0);
    for (int c = 0; c < nlo; ++c) {
      Fetch nxt{};
      if (c + 1 < nlo) nxt = fetch(c + 1);
      if (cur.ina) accA += cur.c0 * cur.xa[0] + cur.c1 * cur.xa[1] + cur.c2 * cur.xa[2];
      if (cur.inb) accB += cur.c0 * cur.xb[0] + cur.c1 * cur.xb[1] + cur.c2 * cur.xb[2];
      cur = nxt;
    }
  }
  for (int q0 = 128; q0 < ncon; q0 += 32) {   // (uniform)
    const int ch = q0 + lane;
    T h0, h1, h2;
    unsigned lh, hh;
    {
      const int oh = H.condof + ch * (KD / 4);
      const bool in = ch < ncon;
      contact_g<T, NV, KD>(in ? tape_get_u(rec, H.conmeta + ch) : 0u, in ? rec[H.conmu + ch] : T(0), in ? tape_get_u(rec, oh) : ~0u,
                           in ? tape_get_u(rec, oh + 1) : ~0u, in ? tape_get_u(rec, oh + 2) : ~0u, in ? tape_get_u(rec, oh + 3) : ~0u, f, h0, h1,
                           h2, lh, hh);
    }
    const int nq = ncon - q0 < 32 ? ncon - q0 : 32;
    for (int k = 0; k < nq; ++k) {
      const T c0 = __shfl_sync(kFull, h0, k), c1 = __shfl_sync(kFull, h1, k), c2 = __shfl_sync(kFull, h2, k);
      const unsigned lo = __shfl_sync(kFull, lh, k), hi = __shfl_sync(kFull, hh, k);
      const T* Jc = rec + H.conJ + (q0 + k) * 3 * KD;
      if (c0 != T(0) && ((lo >> lane) & 1u)) {
        const int s = __popc(lo & below);
        accA += c0 * Jc[s] + c1 * Jc[KD + s] + c2 * Jc[2 * KD + s];
      }
      if (c0 != T(0) && hasB && ((hi >> lane) & 1u)) {
        const int s = __popc(lo) + __popc(hi & below);
        accB += c0 * Jc[s] + c1 * Jc[KD + s] + c2 * Jc[2 * KD + s];
      }
    }
  }
#else
  if (ncon > 0) {
    Fetch cur = fetch(0);
    for (int c = 0; c < ncon; ++c) {
      Fetch nxt{};
      if (c + 1 < ncon) nxt = fetch(c + 1);
      if (cur.ina) accA += cur.c0 * cur.xa[0] + cur.c1 * cur.xa[1] + cur.c2 * cur.xa[2];
      if (cur.inb) accB += cur.c0 * cur.xb[0] + cur.c1 * cur.xb[1] + cur.c2 * cur.xb[2];
      cur = nxt;
    }
  }
#endif
#if defined(D16_NV_LE32)
  if (dA < NV) out[dA] = accA;   // a lane >= NV owns no dof
#else
  out[dA] = accA;
#endif
  if (hasB) out[dB] = accB;
  __syncwarp();
}
#endif   // D16_NV_GT64

// a contact's Hessian coefficients C (nn, n1, 11, n2, 22) from its rows' D at their zones (s.zw), on its lane
template <class T, int NV, int NR>
__device__ __forceinline__ void contact_C(const Shared<T, NV, NR>& s, unsigned meta, T mu, T* C) {
  auto dq = [&](int r) { return ((s.zw[r >> 5] >> (r & 31)) & 1u) ? s.D[r] : T(0); };
  C[0] = C[1] = C[2] = C[3] = C[4] = T(0);
  if (hand_con_nd(meta) == 0) return;
  const int row0 = hand_con_row0(meta);
  if (hand_con_condim(meta) == 1) { C[0] = dq(row0); return; }
  const T d0 = dq(row0), d1 = dq(row0 + 1), d2 = dq(row0 + 2), d3 = dq(row0 + 3);
  C[0] = d0 + d1 + d2 + d3;
  C[1] = mu * (d0 - d1); C[2] = mu * mu * (d0 + d1); C[3] = mu * (d2 - d3); C[4] = mu * mu * (d2 + d3);
}

// H = M + J' D J at the zones s.zw into s.L, then factored: the limits on the diagonal (row order), each contact with a
// QUADRATIC row as J_c' C J_c on its support pairs (a lane per slot pair a >= b), in contact order, then M. The contact's J
// comes from a shared double buffer in s.Jv (free here: J'f has consumed the forces), the next active contact's loads issued
// before the current one's arithmetic. pre(s, lane) runs on the assembled H just before the factor (NoPre: nothing; the objects' Schur
// update, objx14.cuh); hand_assemble_factor below is this body with NoPre, so its code is what it was.
struct NoPre {
  template <class S> __device__ __forceinline__ void operator()(S&, int) const {}
};
template <class T, int NV, int NR, int NC, int NRH, int KD, class Pre>
__device__ __forceinline__ int hand_assemble_body(Shared<T, NV, NR>& s, const T* rec, int ncon, int nlim, ConLane<T> cl, int lane,
                                                  const Pre& pre) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
#if defined(D16_NV_GT64)   // M's words in the split storage, copied as they are (L2 wrote them in kernel P's layout)
  constexpr int NTRI = ::d16::split::WORDS, NPAIR = KD * (KD + 1) / 2, PJ = (NPAIR + 31) / 32, NJ = 3 * KD;
#else
  constexpr int NTRI = NV * (NV + 1) / 2, NPAIR = KD * (KD + 1) / 2, PJ = (NPAIR + 31) / 32, NJ = 3 * KD;
#endif
  static_assert(2 * NJ <= NR, "the double buffer fits s.Jv");
  L3_SUB_START;
  for (int e = lane; e < NTRI; e += 32) s.L[e] = __ldg(rec + H.M + e);   // M first (MuJoCo adds it last: roundoff only)
  __syncwarp();
  L3_SUB(0);
  L3_SUB_COUNT(8, 1);
  L3_SUB_COUNT(10, nlim);
  for (int r = 0; r < nlim; ++r) {   // the limit rows on the diagonal, in row order (their meta from lane r's registers)
#if defined(D16_NV_GT64)
    const uint32_t m = __shfl_sync(kFull, con_lim(cl, r >> 5), r & 31);
    if (lane == 0 && ((s.zw[r >> 5] >> (r & 31)) & 1u)) s.L[L3_TRI(hand_row_index(m), hand_row_index(m))] += s.D[r];
#else
#if defined(D16_CPU_STANDIN)
    const uint32_t m = tape_get_u(rec, H.rowmeta + r);
#else
    const uint32_t m = __shfl_sync(kFull, r < 32 ? cl.lim0 : cl.lim1, r & 31);
#endif
    if (lane == 0 && ((s.zw[r >> 5] >> (r & 31)) & 1u)) s.L[L3_TRI(hand_row_index(m), hand_row_index(m))] += s.D[r];
#endif
  }
  __syncwarp();
  L3_SUB(1);
  T Ca[5], Cb[5];   // this lane's contacts' coefficients, all contacts at once
  contact_C<T, NV, NR>(s, cl.meta0, cl.mu0, Ca);
  contact_C<T, NV, NR>(s, cl.meta1, cl.mu1, Cb);
  const unsigned act0 = __ballot_sync(kFull, Ca[0] != T(0)), act1 = __ballot_sync(kFull, Cb[0] != T(0));
#if defined(D16_X14_CAP_EXT)   // contacts lane + 64, lane + 96 (none active in a world of 64 contacts or fewer)
  T Cc[5], Cd[5];
  contact_C<T, NV, NR>(s, cl.meta2, cl.mu2, Cc);
  contact_C<T, NV, NR>(s, cl.meta3, cl.mu3, Cd);
  const unsigned act2 = __ballot_sync(kFull, Cc[0] != T(0)), act3 = __ballot_sync(kFull, Cd[0] != T(0));
#endif
  __syncwarp();
  L3_SUB(2);
  L3_SUB_COUNT(9, __popc(act0) + __popc(act1));
#if defined(D16_NV_GT64)
  static_assert(PJ == kPairJ, "seven slot pairs per lane (KD 20)");
  const unsigned prw[PJ] = {cl.pr0, cl.pr1, cl.pr2, cl.pr3, cl.pr4, cl.pr5, cl.pr6};   // this lane's slot pairs, once per world
#else
  static_assert(PJ == 5, "five slot pairs per lane (KD 16)");
  const unsigned prw[PJ] = {cl.pr0, cl.pr1, cl.pr2, cl.pr3, cl.pr4};   // this lane's slot pairs, computed once per world
#endif
  int pa[PJ], pb[PJ];
#pragma unroll
  for (int jj = 0; jj < PJ; ++jj) { pa[jj] = static_cast<int>(prw[jj] & 255u); pb[jj] = static_cast<int>(prw[jj] >> 8); }
  L3_SUB(3);
  auto next_active = [&](int c) {   // the first contact > c with a QUADRATIC row (uniform), -1: none
#if defined(D16_X14_CAP_EXT)
    for (int t = (c + 1) >> 5; t < 4; ++t) {
      unsigned m = t == 0 ? act0 : (t == 1 ? act1 : (t == 2 ? act2 : act3));
#else
    for (int t = (c + 1) >> 5; t < 2; ++t) {
      unsigned m = t == 0 ? act0 : act1;
#endif
      const int b0 = c + 1 - 32 * t;
      if (b0 > 0) m &= b0 >= 32 ? 0u : ~0u << b0;
      if (m) return 32 * t + __ffs(m) - 1;
    }
    return -1;
  };
  const bool loader = lane < NJ / 4;   // lanes 0..11 move the contact's 48 entries, four each
  T pend[4];
  int c = next_active(-1), buf = 0;
  if (c >= 0) {
    if (loader) {
      chol::load4(rec + H.conJ + c * NJ + 4 * lane, pend);
#pragma unroll
      for (int m = 0; m < 4; ++m) s.Jv[4 * lane + m] = pend[m];
    }
    __syncwarp();
  }
  L3_SUB(4);
  while (c >= 0) {
    const int cn = next_active(c);
    if (cn >= 0 && loader) chol::load4(rec + H.conJ + cn * NJ + 4 * lane, pend);   // in flight during c's arithmetic
#if defined(D16_X14_CAP_EXT)   // contact c's lane quarter (uniform)
    const int jq = c >> 5;
    const int src = c & 31;
    auto pk = [&](auto a, auto b, auto x, auto y) { return jq == 0 ? a : (jq == 1 ? b : (jq == 2 ? x : y)); };
    T C[5];
#pragma unroll
    for (int k = 0; k < 5; ++k) C[k] = __shfl_sync(kFull, pk(Ca[k], Cb[k], Cc[k], Cd[k]), src);
    const unsigned meta = __shfl_sync(kFull, pk(cl.meta0, cl.meta1, cl.meta2, cl.meta3), src);
    const unsigned w0 = __shfl_sync(kFull, pk(cl.d00, cl.d10, cl.d20, cl.d30), src), w1 = __shfl_sync(kFull, pk(cl.d01, cl.d11, cl.d21, cl.d31), src),
                   w2 = __shfl_sync(kFull, pk(cl.d02, cl.d12, cl.d22, cl.d32), src), w3 = __shfl_sync(kFull, pk(cl.d03, cl.d13, cl.d23, cl.d33), src);
#else
    const bool second = c >= 32;
    const int src = c & 31;
    T C[5];
#if defined(D16_CPU_STANDIN) && !defined(D16_NV_GT64)
    for (int k = 0; k < 5; ++k) C[k] = second ? Cb[k] : Ca[k];
    unsigned meta = second ? cl.meta1 : cl.meta0, w0 = second ? cl.d10 : cl.d00, w1 = second ? cl.d11 : cl.d01, w2 = second ? cl.d12 : cl.d02,
             w3 = second ? cl.d13 : cl.d03;
    __cpu_broadcast(src, C[0], C[1], C[2], C[3], C[4], meta, w0, w1, w2, w3);
#else
#pragma unroll
    for (int k = 0; k < 5; ++k) C[k] = __shfl_sync(kFull, second ? Cb[k] : Ca[k], src);
    const unsigned meta = __shfl_sync(kFull, second ? cl.meta1 : cl.meta0, src);
#endif
#endif
#if defined(D16_X14_CAP_EXT) || (defined(D16_CPU_STANDIN) && !defined(D16_NV_GT64))
#elif defined(D16_NV_GT64)
    const unsigned w0 = __shfl_sync(kFull, second ? cl.d10 : cl.d00, src), w1 = __shfl_sync(kFull, second ? cl.d11 : cl.d01, src),
                   w2 = __shfl_sync(kFull, second ? cl.d12 : cl.d02, src), w3 = __shfl_sync(kFull, second ? cl.d13 : cl.d03, src),
                   w4 = __shfl_sync(kFull, second ? cl.d14 : cl.d04, src);
#else
    const unsigned w0 = __shfl_sync(kFull, second ? cl.d10 : cl.d00, src), w1 = __shfl_sync(kFull, second ? cl.d11 : cl.d01, src),
                   w2 = __shfl_sync(kFull, second ? cl.d12 : cl.d02, src), w3 = __shfl_sync(kFull, second ? cl.d13 : cl.d03, src);
#endif
    const int nd = hand_con_nd(meta);
    const T* Jb = s.Jv + buf * NJ;
#pragma unroll
    for (int jj = 0; jj < PJ; ++jj) {
      const int a = pa[jj], b = pb[jj];
      if (a >= nd) continue;
      const T na = Jb[a], ta = Jb[KD + a], ua = Jb[2 * KD + a], nb = Jb[b], tb = Jb[KD + b], ub = Jb[2 * KD + b];
      const T gb0 = C[0] * nb + C[1] * tb + C[3] * ub, gb1 = C[1] * nb + C[2] * tb, gb2 = C[3] * nb + C[4] * ub;
#if defined(D16_NV_GT64)
      s.L[L3_TRI(slot_dof(w0, w1, w2, w3, w4, a), slot_dof(w0, w1, w2, w3, w4, b))] += na * gb0 + ta * gb1 + ua * gb2;
#else
      s.L[L3_TRI(slot_dof(w0, w1, w2, w3, a), slot_dof(w0, w1, w2, w3, b))] += na * gb0 + ta * gb1 + ua * gb2;
#endif
    }
    __syncwarp();   // the next contact may share entries of L
    if (cn >= 0) {
      if (loader) {
#pragma unroll
        for (int m = 0; m < 4; ++m) s.Jv[(buf ^ 1) * NJ + 4 * lane + m] = pend[m];
      }
      __syncwarp();
    }
    c = cn;
    buf ^= 1;
  }
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128   // the contacts past 128, after those on the lanes (contact order): each 32 from the hand,
  // lane k's contact q0 + k with its coefficients formed once, then its active ones in order, each J staged and its pairs added as above
  for (int q0 = 128; q0 < ncon; q0 += 32) {   // (uniform)
    const int ch = q0 + lane;
    const bool in = ch < ncon;
    const int oh = H.condof + ch * (KD / 4);
    const unsigned mh = in ? tape_get_u(rec, H.conmeta + ch) : 0u;
    const unsigned e0 = in ? tape_get_u(rec, oh) : ~0u, e1 = in ? tape_get_u(rec, oh + 1) : ~0u, e2 = in ? tape_get_u(rec, oh + 2) : ~0u,
                   e3 = in ? tape_get_u(rec, oh + 3) : ~0u;
    T Ch[5];
    contact_C<T, NV, NR>(s, mh, in ? rec[H.conmu + ch] : T(0), Ch);
    unsigned act = __ballot_sync(kFull, Ch[0] != T(0));
    while (act) {   // (uniform)
      const int src = __ffs(act) - 1;
      act &= act - 1u;
      if (loader) {
        chol::load4(rec + H.conJ + (q0 + src) * NJ + 4 * lane, pend);
#pragma unroll
        for (int m = 0; m < 4; ++m) s.Jv[4 * lane + m] = pend[m];
      }
      __syncwarp();
      T C[5];
#pragma unroll
      for (int k = 0; k < 5; ++k) C[k] = __shfl_sync(kFull, Ch[k], src);
      const unsigned meta = __shfl_sync(kFull, mh, src);
      const unsigned w0 = __shfl_sync(kFull, e0, src), w1 = __shfl_sync(kFull, e1, src), w2 = __shfl_sync(kFull, e2, src),
                     w3 = __shfl_sync(kFull, e3, src);
      const int nd = hand_con_nd(meta);
      const T* Jb = s.Jv;
#pragma unroll
      for (int jj = 0; jj < PJ; ++jj) {
        const int a = pa[jj], b = pb[jj];
        if (a >= nd) continue;
        const T na = Jb[a], ta = Jb[KD + a], ua = Jb[2 * KD + a], nb = Jb[b], tb = Jb[KD + b], ub = Jb[2 * KD + b];
        const T gb0 = C[0] * nb + C[1] * tb + C[3] * ub, gb1 = C[1] * nb + C[2] * tb, gb2 = C[3] * nb + C[4] * ub;
        s.L[L3_TRI(slot_dof(w0, w1, w2, w3, a), slot_dof(w0, w1, w2, w3, b))] += na * gb0 + ta * gb1 + ua * gb2;
      }
      __syncwarp();   // the next contact may share entries of L, and its J takes the buffer
    }
  }
#endif
  L3_SUB(5);
  L3_SUB(6);
  pre(s, lane);
  const int nlow = L3_FACTOR_M(s, lane);   // rhs s.Mgrad (v3g)
  L3_SUB(7);
  return nlow;
}
template <class T, int NV, int NR, int NC, int NRH, int KD>
__device__ __noinline__ int hand_assemble_factor(Shared<T, NV, NR>& s, const T* rec, int ncon, int nlim, ConLane<T> cl,
                                                 int lane) {
  return hand_assemble_body<T, NV, NR, NC, NRH, KD>(s, rec, ncon, nlim, cl, lane, NoPre{});
}

// v3m: a packed factor (NV x NV lower, TRI order) into a tape block of nwords words: the entries by 16-byte vectors, the last
// ntri % 4 and the block's padding (zero words) by scalars. This is tape.h's tape_pack_range for a packed factor (ld 0),
// word for word (checked bitwise against the CPU writer); the block and s.L are 16-byte aligned
template <class T, int NV>
__device__ __forceinline__ void tape_copy_factor(T* dst, const T* L, int nwords, int lane) {
#if defined(D16_NV_GT64)   // the factor is the split storage's words, copied in their own order
  constexpr int NTRI = ::d16::split::WORDS, NG = NTRI / 4;
#else
  constexpr int NTRI = NV * (NV + 1) / 2, NG = NTRI / 4;
#endif
#pragma unroll 2
  for (int g = lane; g < NG; g += 32) {
    T v[4];
    chol::load4(L + 4 * g, v);
#if defined(JS_TAPE_STREAM)   // the 14x build: evict-first stores (tape.h tape_st)
    for (int m = 0; m < 4; ++m) js::soft::tape_st(dst + 4 * g + m, v[m]);
#else
    chol::store4(dst + 4 * g, v);
#endif
  }
  for (int k = 4 * NG + lane; k < nwords; k += 32) js::soft::tape_st(dst + k, k < NTRI ? L[k] : T(0));
}

template <class T, int NV, int NR, int NC, int NRH, int KD, class Opt = ImplicitFastOpts> struct HandRows {
  static constexpr int kTapeNq = Opt::kNq ? Opt::kNq : NV + 1, kTapeNp = Opt::kNpose ? Opt::kNpose : kTapeNpose;
  static constexpr int kTapeNm = OptNmus<Opt>::value;
  static constexpr bool kTapeLQ = !Opt::kEuler;
  static constexpr bool kTapeLimMask = OptLimitMask<Opt>::value;
#if defined(D16_NV_GT64)
  static constexpr int kTapeNlim = OptNlim<Opt>::value;
  static_assert(kTapeNlim >= 0, "a phase B body's options name its limit count (kNlim): the record's clamp words hold the mask");
#endif
  const T* rec;
  int nefc, ncon, nlim;
  ConLane<T> cl;
  __device__ __forceinline__ int jv(Shared<T, NV, NR>&, const T* v, const T* sub, T* out, int lane) const {
    return hand_jv<T, NV, NC, NRH, KD>(rec, ncon, nlim, cl, v, sub, out, lane);
  }
  __device__ __forceinline__ void jtf(Shared<T, NV, NR>&, const T* f, T* out, int lane) const {
    hand_jtf<T, NV, NC, NRH, KD>(rec, ncon, nlim, cl, f, out, lane);
  }
  __device__ __forceinline__ int assemble_factor(Shared<T, NV, NR>& s, int lane) const {
    return hand_assemble_factor<T, NV, NR, NC, NRH, KD>(s, rec, ncon, nlim, cl, lane);
  }
  // the tape record (tape.h, tape_pack_range: one writer per word): [LH, LQ) at the solve's end, then [0, LH) and [LQ, POSE).
  // The layout is a local constexpr in each method (a static member passed by reference would need a device definition)
  __device__ __forceinline__ void tape_LH(const Args<T>& A, Shared<T, NV, NR>& s, int w, int lane) const {
    constexpr TapeLayout TL = D16_L3_TAPE_LAYOUT(kTapeNq, NV, NC, NRH, kTapeNp, kTapeNm, kTapeLQ);
    if (!A.tape) return;
    // L_H's block ends at L_Q, or without L_Q at the next block present (its padding words are written 0, as the packer's)
    constexpr int kLHEnd = TL.LQ >= 0 ? TL.LQ : (TL.npose > 0 ? TL.pose : (TL.nmus > 0 ? TL.mus : TL.words));
#if defined(D16_NV_GT64)   // the block holds the split storage's words
    static_assert(TL.LH % 4 == 0 && kLHEnd % 4 == 0 && kLHEnd - TL.LH >= ::d16::split::WORDS, "16-byte factor blocks");
#else
    static_assert(TL.LH % 4 == 0 && kLHEnd % 4 == 0 && kLHEnd - TL.LH >= NV * (NV + 1) / 2, "16-byte factor blocks");
#endif
    tape_copy_factor<T, NV>(A.tape + static_cast<size_t>(w) * A.tape_stride + TL.LH, s.L, kLHEnd - TL.LH, lane);
    __syncwarp();
  }
  template <bool kLQ = true>   // false: the Euler form (no L_Q block written)
  __device__ __forceinline__ void tape_rest(const Args<T>& A, Shared<T, NV, NR>& s, int w, int lane, int niter,
                                            int flags) const {
    constexpr TapeLayout TL = D16_L3_TAPE_LAYOUT(kTapeNq, NV, NC, NRH, kTapeNp, kTapeNm, kTapeLQ);
    if (!A.tape) return;
    constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
    const T mn = rec[H.min_nu];   // the hand's min_nu (L2's warm min over non-plane contacts, +inf without one)
    TapeIn<T> in;
    in.ncon = ncon; in.nefc = nefc; in.nlim = nlim; in.niter = niter;
    in.flags = tape_flags((flags & kFlagOverflow) != 0, (flags & kFlagCap) != 0, (flags & kFlagWarm) != 0,
                          (flags & kFlagStalled) != 0, mn);
    in.min_nu = mn;
    in.clamp_bits = s.clw; in.zone_bits = s.zw; in.con_meta = rec + H.conmeta;
    in.q = A.qpos + static_cast<size_t>(w) * A.nq; in.v = A.qvel + static_cast<size_t>(w) * NV;
    in.a_star = s.qacc; in.a_adv = s.Mgrad; in.L_Q = s.L;
    T* out = A.tape + static_cast<size_t>(w) * A.tape_stride;
    if (!kTapeLimMask) tape_pack_range(out, TL, in, 0, TL.LH, lane, 32);
    else {   // the clamp words are k_pre14's active-limit mask (constant guard: the G1's path is the line above)
      tape_pack_range(out, TL, in, 0, TL.clamp, lane, 32);
      tape_pack_range(out, TL, in, TL.clamp + TL.n_clamp, TL.LH, lane, 32);
    }
    if constexpr (kLQ) tape_copy_factor<T, NV>(out + TL.LQ, s.L, (TL.npose > 0 ? TL.pose : TL.words) - TL.LQ, lane);   // L_Q (v3m)
    __syncwarp();
  }
  __device__ __forceinline__ void tape_overflow(const Args<T>& A, int w, int lane) const {   // the record is not valid
    constexpr TapeLayout TL = D16_L3_TAPE_LAYOUT(kTapeNq, NV, NC, NRH, kTapeNp, kTapeNm, kTapeLQ);
    if (!A.tape || lane != 0) return;
    T* out = A.tape + static_cast<size_t>(w) * A.tape_stride;
#if defined(D16_X14_CAP_EXT)   // the wide counts (tape.h tape_wide): low bits in hdr, high bits in the reserved word
    const uint32_t nc16 = static_cast<uint32_t>(ncon > 65535 ? 65535 : ncon), nr16 = static_cast<uint32_t>(nefc > 65535 ? 65535 : nefc);
    tape_put_u(out, TL.hdr, (nc16 & 255u) | (nr16 & 255u) << 8);
    tape_put_u(out, TL.reserved, nc16 >> 8 | (nr16 >> 8) << 8);
#else
    tape_put_u(out, TL.hdr, static_cast<uint32_t>(ncon > 255 ? 255 : ncon) | static_cast<uint32_t>(nefc > 255 ? 255 : nefc) << 8);
#endif
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
    constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
    const uint32_t imp_fl = (tape_get_u(rec, H.counts + 3) & 2u) ? kTapeImpactCap : 0u;
    tape_put_u(out, TL.flags, kTapeOverflow | imp_fl | (TL.npose > 0 ? kTapePose : 0u) | (TL.nmus > 0 ? kTapeMus : 0u));
#else
    tape_put_u(out, TL.flags, kTapeOverflow | (TL.npose > 0 ? kTapePose : 0u) | (TL.nmus > 0 ? kTapeMus : 0u));
#endif
  }
};

// ---- entry points: one world from the dense arrays, or from its hand record (k_post) ----
template <class T, int NV, int NR> __device__ void world_dense(const Args<T>& A, Shared<T, NV, NR>& s, int w, int lane) {
  constexpr int NTRI = NV * (NV + 1) / 2;
  const WorldIn<T> in{A.M + w * NTRI, A.qsm + w * NV, A.qa0 + w * NV, A.D + w * NR, A.aref + w * NR, A.clamp[2 * w],
                      A.clamp[2 * w + 1], A.nefc[w], false};
  const DenseRows<T, NV, NR> R{A.J + static_cast<size_t>(w) * NR * NV, in.M, in.nefc};
  solve<T, NV, NR>(A, s, in, R, w, lane);
}

// k_post: NRS rows in shared memory (the fast path 128; the big path NRH), the hand at (NC, NRH, KD). A world whose nefc
// exceeds NRS is flagged overflow (the dispatcher sends those to the NRS = NRH instantiation; counted, never silent)
template <class T, int NV, int NRS, int NC, int NRH, int KD, class Opt = ImplicitFastOpts>
__device__ void world_hand(const Args<T>& A, Shared<T, NV, NRS>& s, int w, int lane) {
  constexpr HandLayout H = D16_L3_HAND_LAYOUT(NV, NC, NRH, KD);
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128
  static_assert(NRS <= (NRH + 31) / 32 * 32 && NC <= 192, "rows in shared at most the hand's, in the solve's 32-row words");
#elif defined(D16_X14_CAP_EXT)
  static_assert(NRS <= (NRH + 31) / 32 * 32 && NC <= 128, "rows in shared at most the hand's, in the solve's 32-row words");
#else
  static_assert(NRS <= (NRH + 31) / 32 * 32 && NC <= 64, "rows in shared at most the hand's, in the solve's 32-row words");
#endif
  const T* rec = A.hand + static_cast<size_t>(w) * H.words;
  const int ncon = static_cast<int>(tape_get_u(rec, H.counts)), nefc = static_cast<int>(tape_get_u(rec, H.counts + 1)),
            nlim = static_cast<int>(tape_get_u(rec, H.counts + 2));
#if defined(D16_NV_GT64)
  const bool ovf = tape_get_u(rec, H.counts + 3) != 0u || ncon > NC || nefc > NRS || (Opt::kLimGuard && nlim > 32 * kLimJ);
#else
  const bool ovf = tape_get_u(rec, H.counts + 3) != 0u || ncon > NC || nefc > NRS || (Opt::kLimGuard && nlim > 64);
#endif
  const WorldIn<T> in{rec + H.M, rec + H.qfrc, rec + H.qacc, rec + H.efcD, rec + H.aref, tape_get_u(rec, H.clamp),
                      tape_get_u(rec, H.clamp + 1), nefc, ovf};
  const HandRows<T, NV, NRS, NC, NRH, KD, Opt> R{rec, nefc, ncon, nlim, con_lane<T, NV, NC, NRH, KD>(rec, ncon, nlim, lane)};
  solve<T, NV, NRS, HandRows<T, NV, NRS, NC, NRH, KD, Opt>, Opt>(A, s, in, R, w, lane);
}

}  // namespace js::soft::gpu::l3
