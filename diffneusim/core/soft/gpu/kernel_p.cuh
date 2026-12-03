#pragma once
// Portions of this file are translated from NablaEngine (https://github.com/sailab-ai/NablaEngine at
// 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820, src/nablaengine/g1_engine/source.py: qmul, qrot, qrot_inv, cross, dot3,
// dof_motion, body_inertia, apply_inertia and body_force), Copyright 2026 The NablaEngine Authors, licensed under the Apache
// License, Version 2.0. Changed by this project: templated on the scalar (float, double); the model values read from the
// generated model header and the value array, the root body from the model instead of body 1; body_inertia and body_force
// merged into one per-body phase (JFN) that forms the inertia frame once, moves the moment to the root origin O and writes
// the results transposed for the subtree sums; apply_inertia written inline in the mass-matrix row (m_row_sparse), reading
// the inertia from shared memory. See core/soft/NOTICE.md.
// D16 L1: kernel P without collision. The soft law's smooth dynamics of one world per 32-thread
// block, in MuJoCo's coordinates, lane-parallel.
// Templated on the scalar T: float (production) and double (the f64 build that gates correctness against core/soft/kin.h).
//
// p_world (the device function the k_pre calls). Its outputs: SharedP's live block (qvel, poses, dof axes) and, when a
// hand pointer is given, the hand's smooth block in global memory (core/soft/hand.h: M unfactored and dense, qfrc_smooth,
// qacc_smooth, clamp):
//   DOWN  (a) one root-to-leaf level pass, lane b = body b: the pose (explicitly rounded, core/soft/gpu/fk_rn.cuh: the
//         adjoint's replay calls the same functions and reproduces the bits; the hinge rotation computed before the pass)
//         and, at qacc = 0 with the base acceleration -gravity, the body's angular velocity / acceleration and origin
//         acceleration; nothing else rides the level chain
//   JFN   (b) every body at once, from its own registers: its spatial inertia about O (the root's position, read from
//         qpos), its Newton-Euler force, and its moment about O; written transposed (numbers x bodies) into shared memory
//   UP    the subtree sums, transposed: lane c holds number c of every body in registers and adds each body into its
//         parent, children before parents (the parent an immediate): a fixed order. All forces are about O (MuJoCo's cfrc
//         convention), so these are plain sums
//   ROWS  each dof's motion about O once (lane per dof, into shared); M's sparse rows (each row's <= 16 ancestors, walked by
//         mask) in registers, then packed into shared memory over the dead scratch; the hand's DENSE M written coalesced
//         from it through a per-lane packed slot table (zeros off the pattern); qfrc_bias_i = S_i . (N, F) about O
//   ACT   lane u = actuator u: f = kp ctrl - kp q - kd qvel, clipped to forcerange, clamp bit iff f <= lo || f >= hi
//         (step.h); the dof mask OR-reduced by shuffles (exact in any order)
//   SOLVE qfrc_smooth = act - bias; the tree-sparse factor M = L' D L and solve (core/soft/gpu/tree_m.cuh: 16 height levels,
//         no fill-in, ordered sums) for qacc_smooth
// The global wrapper kernel_p (L1's gate) calls p_world, then writes its extra fields after the hand's words.
// Determinism: fixed lane ownership, every sum in a fixed order by one lane, no atomics, no counters.
// Techniques: one world per warp, the level passes and the explicit roundings follow NablaEngine (its paper and source at
// 70d0c8c; the per-body functions translated from its source carry the notice at the top of this file, and the explicitly
// rounded forms the one in fk_rn.cuh); the coordinates and conventions (the free
// joint's dofs, cdof / cfrc about one point, the M = L' D L factor) are MuJoCo 3.16.0's.
// The generated model header must be included first and its namespace named by D16_MODEL_NS.
#include <cstdint>
#include <type_traits>

#include "../hand.h"   // the hand: the smooth block's offsets (hand_layout)
#include "fk_rn.cuh"   // the explicitly rounded FK both the forward and the adjoint replay call
#include "tree_m.cuh"  // the tree-sparse factor / solve of M

#ifndef D16_MODEL_NS
#error "include the generated model header and define D16_MODEL_NS before kernel_p.cuh"
#endif

namespace d16 {
namespace kp {
namespace MD = D16_MODEL_NS;
using MD::NB; using MD::NQ; using MD::NV; using MD::NU; using MD::NTRI; using MD::MAXD; using MD::ROOT; using MD::MAXA;
using MD::NNZ;
static_assert(NB == 32, "lane b = body b");
static_assert(NV > 32 && NV <= 64, "rows l and l + 32 per lane");
__host__ __device__ constexpr int TRI(int i, int j) { return i * (i + 1) / 2 + j; }

// ---- the hand's smooth block (the hand.h; the contact blocks from conJ on belong to L2) ----
constexpr js::soft::HandLayout HL = js::soft::hand_layout(NV, 0, 0);
// ---- L1's gate record: the hand's smooth block, then the gate's own fields from HL.conJ on (words of T; the clamp mask's
// two words: u32 in a float word, zero-extended u64 in a double word, as hand.h / tape.h) ----
constexpr int H_M = HL.M, H_SMOOTH = HL.qfrc, H_QACC = HL.qacc, H_MASK = HL.clamp;
constexpr int H_XPOS = HL.conJ;              // [NB][3]
constexpr int H_XQUAT = H_XPOS + 3 * NB;     // [NB][4]
constexpr int H_DOFAX = H_XQUAT + 4 * NB;    // [NV][3] world axis of each dof's motion (free translation: e_k)
constexpr int H_DOFANC = H_DOFAX + 3 * NV;   // [NV][3] the point it rotates about (its body's xpos; free: the root)
constexpr int H_BIAS = H_DOFANC + 3 * NV;    // [NV] qfrc_bias
constexpr int H_ACT = H_BIAS + NV;           // [NV] qfrc_actuator (clipped)
constexpr int H_WORDS = (H_ACT + NV + 3) / 4 * 4;

template <class T> __device__ __forceinline__ void store_mask(T* w, uint32_t m);
template <> __device__ __forceinline__ void store_mask<float>(float* w, uint32_t m) { *reinterpret_cast<uint32_t*>(w) = m; }
template <> __device__ __forceinline__ void store_mask<double>(double* w, uint32_t m) {
  *reinterpret_cast<uint64_t*>(w) = static_cast<uint64_t>(m);
}

// plain helpers for what no replay reproduces (dynamics): free to contract
template <class T> __device__ __forceinline__ void qrot(const T* q, const T* v, T* o) {
  const T tx = T(2) * (q[2] * v[2] - q[3] * v[1]), ty = T(2) * (q[3] * v[0] - q[1] * v[2]), tz = T(2) * (q[1] * v[1] - q[2] * v[0]);
  o[0] = v[0] + q[0] * tx + q[2] * tz - q[3] * ty;
  o[1] = v[1] + q[0] * ty + q[3] * tx - q[1] * tz;
  o[2] = v[2] + q[0] * tz + q[1] * ty - q[2] * tx;
}
template <class T> __device__ __forceinline__ void qrot_inv(const T* q, const T* v, T* o) {
  const T qc[4] = {q[0], -q[1], -q[2], -q[3]};
  qrot(qc, v, o);
}
template <class T> __device__ __forceinline__ void qmul(const T* a, const T* b, T* o) {
  const T w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  const T x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  const T y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  const T z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
  o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}
template <class T> __device__ __forceinline__ void cross(const T* a, const T* b, T* o) {
  o[0] = a[1] * b[2] - a[2] * b[1]; o[1] = a[2] * b[0] - a[0] * b[2]; o[2] = a[0] * b[1] - a[1] * b[0];
}
template <class T> __device__ __forceinline__ T dot3(const T* a, const T* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

constexpr int NNZP = (NNZ + 3) / 4 * 4;   // the packed sparse M, padded to 16 bytes
constexpr int NR = 16;                     // the numbers UP sums per body: J (10), F (3), N about O (3)
constexpr int NMARK = 7;                   // D16_L1_TIMERS: clock marks per world (6 phases)
constexpr int QADR_ROOT = MD::kQadr[ROOT];
__host__ __device__ constexpr int body_parent(int b) { return MD::kParent[b]; }   // constant-expression use only
// a compile-time loop: f(std::integral_constant<int, I>) for I = B .. E - 1
template <int I, int E, class F> __device__ __forceinline__ void kfor(F&& f) {
  if constexpr (I < E) {
    f(std::integral_constant<int, I>{});
    kfor<I + 1, E>(f);
  }
}

// ---- per-world shared state. LIVE: what p_world leaves for L2 / k_pre (qvel, poses, dof axes). SCRATCH: dead when
// p_world returns (L2's geometry may union with it), except that the gate wrapper reads f.bias / f.act after p_world. The
// union's members in the order of their lifetimes: t (DOWN: the parents' W / AL / A; JFN -> UP -> ROWS: the transposed body
// block R) -> m.S (ROWS; over t's velocities only, never over R) -> f (the packed M, bias, act, the reciprocal pivots; over
// m.S and R after ROWS' last read of them). ----
template <class T> struct alignas(16) SharedP {
  // live at the end of p_world
  T qvel[NV + 1];
  T xpos[NB][3], xquat[NB][4];
  T dofax[NV][3];        // world axis of each dof's motion (free translation: e_k); its anchor is xpos[d_DofBody[dof]]
  // scratch
  T qpos[NQ];
  T qacc[NV + 1];        // qfrc_smooth, then qacc_smooth (also written to the hand)
  uint32_t mask[4];      // the clamp mask in words 0, 1 (also written to the hand)
  union U {
    // R[c][b]: body b's c-th number, transposed (row stride NB + 1: conflict-free both ways). c = 0..9: J about O (xx yy zz
    // xy xz yz, m c, m); 10..12: F; 13..15: N about O. JFN writes each body's own; UP turns them into subtree sums.
    struct { T W[NB][3], AL[NB][3], A[NB][3]; T R[NR][NB + 1]; } t;
    struct { T S[NV][6]; } m;                                                             // over t.W / t.AL / t.A
    struct { T Msp[NNZP]; T bias[NV + 1], act[NV + 1], invD[NV + 1]; T invL[8]; } f;      // over m.S and t.R
  } u;
};
static_assert(6 * NV <= 9 * NB, "m.S must stay clear of t.R");
template <class T> constexpr int shared_live_bytes() {   // the live block, for the k_pre budget
  return static_cast<int>(sizeof(T) * ((NV + 1) + 3 * NB + 4 * NB + 3 * NV));
}

template <class T> __device__ __forceinline__ T val(const T* __restrict__ V, int i) { return __ldg(V + i); }
// a structure table read by a runtime index: the __device__ copy (global, L1-cached), never the constexpr one
#define LDI(t, i) __ldg(&MD::d##t[(i)])

// the motion of dof i about the point O: w (world angular), v (velocity of O); free translation: (0, e_k)
template <class T>
__device__ __forceinline__ void dof_motion(const SharedP<T>& s, const T* __restrict__ V, int i, int b, const T* O, T* w, T* v) {
  if (b == ROOT) {
    const int t = i - MD::ROOT_DADR;
    T e[3] = {T(0), T(0), T(0)};
    if (t < 3) { e[t] = T(1); w[0] = w[1] = w[2] = T(0); v[0] = e[0]; v[1] = e[1]; v[2] = e[2]; return; }
    e[t - 3] = T(1);
    qrot(s.xquat[b], e, w);   // MuJoCo's free rotation dofs: the body's local axes (O is the root origin: v = 0)
    v[0] = v[1] = v[2] = T(0);
    return;
  }
  const T ax[3] = {val(V, MD::OFF_AXIS + 3 * b), val(V, MD::OFF_AXIS + 3 * b + 1), val(V, MD::OFF_AXIS + 3 * b + 2)};
  qrot(s.xquat[b], ax, w);
  const T r[3] = {O[0] - s.xpos[b][0], O[1] - s.xpos[b][1], O[2] - s.xpos[b][2]};
  cross(w, r, v);
}

// ROWS: the sparse row i of M (its ancestor-or-self dofs ascending, the diagonal last) into registers vals[MAXA], from the
// composite inertia of dof i's body b about O (t.R) and the motions S (m.S); am: i's ancestor-or-self mask (0: no row).
// bias: qfrc_bias_i = S_i . (N, F) of b's subtree about O (MuJoCo's cdof . cfrc).
template <class T>
__device__ __forceinline__ void m_row_sparse(const SharedP<T>& s, int i, int b, unsigned long long am, T arm, T* vals,
                                             T& bias) {
  T n[3] = {T(0), T(0), T(0)}, f[3] = {T(0), T(0), T(0)};
  bias = T(0);
  if (am) {
    const T* wi = s.u.m.S[i];
    const T* vi = s.u.m.S[i] + 3;
    T J[10];
    for (int k = 0; k < 10; ++k) J[k] = s.u.t.R[k][b];
    T hv[3], hw[3];
    cross(J + 6, vi, hv);
    cross(J + 6, wi, hw);
    n[0] = J[0] * wi[0] + J[3] * wi[1] + J[4] * wi[2] + hv[0];
    n[1] = J[3] * wi[0] + J[1] * wi[1] + J[5] * wi[2] + hv[1];
    n[2] = J[4] * wi[0] + J[5] * wi[1] + J[2] * wi[2] + hv[2];
    for (int k = 0; k < 3; ++k) f[k] = J[9] * vi[k] - hw[k];
    const T Fb[3] = {s.u.t.R[10][b], s.u.t.R[11][b], s.u.t.R[12][b]};
    const T Nb[3] = {s.u.t.R[13][b], s.u.t.R[14][b], s.u.t.R[15][b]};
    bias = dot3(wi, Nb) + dot3(vi, Fb);
  }
  unsigned long long m = am;
#pragma unroll
  for (int a = 0; a < MAXA; ++a) {
    T v = T(0);
    if (m) {
      const int j = __ffsll(static_cast<long long>(m)) - 1;   // the ancestors ascending
      m &= m - 1ull;
      v = dot3(s.u.m.S[j], n) + dot3(s.u.m.S[j] + 3, f);
      if (j == i) v += arm;
    }
    vals[a] = v;
  }
}

// One world's kernel P; lane = threadIdx.x & 31. The outputs stay in s (the live block) and, when hand is not null, go to
// the hand's smooth block (the hand.h: M unfactored and dense, qfrc_smooth, qacc_smooth, clamp). tmr: NMARK clock64 marks
// (D16_L1_TIMERS builds) or null.
// An external generalized force per world (the muscle stage k_mus runs before k_pre and writes tau_mus [NV]):
// added in the PD actuators' slot, qfrc_smooth = (act + tau_ext) - bias, before the
// solve. A compile-time policy: the default NoTauExt compiles out, so the G1 build's
// SASS is unchanged function by function.
struct NoTauExt {};
template <class T> struct TauExt { const T* __restrict__ tau; };   // this world's [NV], read once at p_world's start
#ifdef D16_G1_COMDR
// COMDR (deck-only): this world's CoM offset [3] for ONE body (the G1's anchor, torso_link): that
// body's ipos += off at the lane load; mass, inertia, iquat unchanged; no external force. Compiled only under -DD16_G1_COMDR
// (soft_engine.load_ext(comdr=True)), so the default build's tokens and SASS are unchanged.
template <class T> struct ComExt { int body; const T* __restrict__ off; };
#endif

template <class T, class E = NoTauExt>
__device__ __forceinline__ void p_world(SharedP<T>& s, const T* __restrict__ V, const T* __restrict__ qpos,
                                        const T* __restrict__ qvel, const T* __restrict__ ctrl, int lane, T* __restrict__ hand,
                                        long long* tmr, const E& ext = E{}) {
#ifdef D16_G1_COMDR
  static_assert(std::is_same_v<E, NoTauExt> || std::is_same_v<E, TauExt<T>> || std::is_same_v<E, ComExt<T>>,
                "p_world: the external-force / CoM-offset policy");
#else
  static_assert(std::is_same_v<E, NoTauExt> || std::is_same_v<E, TauExt<T>>, "p_world: the external-force policy");
#endif
#ifdef D16_L1_TIMERS
#define TMARK(k) do { if (lane == 0 && tmr) tmr[k] = clock64(); } while (0)
#else
#define TMARK(k) do { (void)tmr; } while (0)
#endif
  TMARK(0);
  [[maybe_unused]] T tx0 = T(0), tx1 = T(0);   // the external force at dofs lane and lane + 32, loaded off the pose chain
#ifdef D16_G1_COMDR
  if constexpr (std::is_same_v<E, TauExt<T>>) {   // (ComExt carries no external force)
#else
  if constexpr (!std::is_same_v<E, NoTauExt>) {
#endif
    if (lane < NV) tx0 = ext.tau[lane];
    if (lane + 32 < NV) tx1 = ext.tau[lane + 32];
  }
  for (int k = lane; k < NQ; k += 32) s.qpos[k] = qpos[k];
  for (int k = lane; k < NV; k += 32) s.qvel[k] = qvel[k];
  const int b = lane, par = LDI(Parent, b), depth = LDI(Depth, b), jt = LDI(Jtype, b);
  const int qadr = LDI(Qadr, b), dadr = LDI(Dadr, b);   // read once: no table load inside the level loop
  // the lane's body constants, read once: frame, joint axis, inertial frame, mass, principal inertia
  const T pb[3] = {val(V, MD::OFF_POS + 3 * b), val(V, MD::OFF_POS + 3 * b + 1), val(V, MD::OFF_POS + 3 * b + 2)};
  const T qb[4] = {val(V, MD::OFF_QUAT + 4 * b), val(V, MD::OFF_QUAT + 4 * b + 1), val(V, MD::OFF_QUAT + 4 * b + 2),
                   val(V, MD::OFF_QUAT + 4 * b + 3)};
  const T ax[3] = {val(V, MD::OFF_AXIS + 3 * b), val(V, MD::OFF_AXIS + 3 * b + 1), val(V, MD::OFF_AXIS + 3 * b + 2)};
#ifdef D16_G1_COMDR
  T ip[3] = {val(V, MD::OFF_IPOS + 3 * b), val(V, MD::OFF_IPOS + 3 * b + 1), val(V, MD::OFF_IPOS + 3 * b + 2)};
  if constexpr (std::is_same_v<E, ComExt<T>>) {   // the anchor's CoM offset for this world (the lane's body is b)
    if (b == ext.body) { ip[0] += ext.off[0]; ip[1] += ext.off[1]; ip[2] += ext.off[2]; }
  }
#else
  const T ip[3] = {val(V, MD::OFF_IPOS + 3 * b), val(V, MD::OFF_IPOS + 3 * b + 1), val(V, MD::OFF_IPOS + 3 * b + 2)};
#endif
  const T iq[4] = {val(V, MD::OFF_IQUAT + 4 * b), val(V, MD::OFF_IQUAT + 4 * b + 1), val(V, MD::OFF_IQUAT + 4 * b + 2),
                   val(V, MD::OFF_IQUAT + 4 * b + 3)};
  const T bmass = val(V, MD::OFF_MASS + b);
  const T bI[3] = {val(V, MD::OFF_INERT + 3 * b), val(V, MD::OFF_INERT + 3 * b + 1), val(V, MD::OFF_INERT + 3 * b + 2)};
  const T g[3] = {val(V, MD::OFF_GRAV), val(V, MD::OFF_GRAV + 1), val(V, MD::OFF_GRAV + 2)};
  auto& t = s.u.t;
  if (b == 0) {   // the world: at rest, the base acceleration -gravity
    s.xpos[0][0] = s.xpos[0][1] = s.xpos[0][2] = T(0);
    s.xquat[0][0] = T(1); s.xquat[0][1] = s.xquat[0][2] = s.xquat[0][3] = T(0);
    for (int k = 0; k < 3; ++k) { t.W[0][k] = T(0); t.AL[0][k] = T(0); t.A[0][k] = -g[k]; }
  }
  __syncwarp();
  const T O[3] = {s.qpos[QADR_ROOT], s.qpos[QADR_ROOT + 1], s.qpos[QADR_ROOT + 2]};   // = xpos[ROOT], bitwise
  // the hinge's local rotation and rate, off the pose chain (hinge_quat_rn: fk_child_rn's own operations)
  T ha[4] = {T(1), T(0), T(0), T(0)}, qd = T(0);
  if (jt == 3) {
    hinge_quat_rn(s.qpos[qadr], ax, ha);
    qd = s.qvel[dadr];
  }
  // ---------------- DOWN (a): the level loop: pose and kinematics at qacc = 0, nothing else ----------------
  T Q[4] = {T(1), T(0), T(0), T(0)}, X[3] = {T(0), T(0), T(0)};
  T W[3] = {T(0), T(0), T(0)}, AL[3] = {T(0), T(0), T(0)}, A[3] = {-g[0], -g[1], -g[2]};
  for (int d = 1; d <= MAXD; ++d) {
    if (depth == d) {
      if (jt == 0) {
        fk_free_rn(s.qpos + qadr, X, Q);
      } else {
        fk_child_ha_rn(s.xpos[par], s.xquat[par], pb, qb, jt == 3, ha, X, Q);
      }
      for (int k = 0; k < 3; ++k) s.xpos[b][k] = X[k];
      for (int k = 0; k < 4; ++k) s.xquat[b][k] = Q[k];
      if (jt == 0) {
        qrot(Q, s.qvel + dadr + 3, W);
      } else if (jt == 3) {
        const T* Wp = t.W[par]; const T* ALp = t.AL[par]; const T* Ap = t.A[par];
        T r[3], u1[3], u2[3], wr[3], awd[3], aw[3];
        qrot(Q, ax, aw);
        for (int k = 0; k < 3; ++k) { r[k] = X[k] - s.xpos[par][k]; awd[k] = aw[k] * qd; W[k] = Wp[k] + awd[k]; }
        cross(Wp, awd, u2);
        for (int k = 0; k < 3; ++k) AL[k] = ALp[k] + u2[k];
        cross(ALp, r, u1);
        cross(Wp, r, wr);
        cross(Wp, wr, u2);
        for (int k = 0; k < 3; ++k) A[k] = Ap[k] + u1[k] + u2[k];
      }   // a static body (the terrain): at rest (W = AL = 0, A = -g), no mass, no children
      for (int k = 0; k < 3; ++k) { t.W[b][k] = W[k]; t.AL[b][k] = AL[k]; t.A[b][k] = A[k]; }
    }
    __syncwarp();
  }
  TMARK(1);
  // ROWS' per-lane tables, issued here: hidden behind JFN and UP
  const int i0 = lane, i1 = lane + 32;
  const bool has1 = i1 < NV;
  const int db0 = LDI(DofBody, i0), db1 = has1 ? LDI(DofBody, i1) : 0;
  const unsigned long long am0 = LDI(AncMask, i0), am1 = has1 ? LDI(AncMask, i1) : 0ull;
  const int ro0 = LDI(RowOff, i0), ro1 = has1 ? LDI(RowOff, i1) : 0;
  const T arm0 = val(V, MD::OFF_ARM + i0), arm1 = has1 ? val(V, MD::OFF_ARM + i1) : T(0);
  uint32_t d2s[MD::ND2SW];
#pragma unroll
  for (int w = 0; w < MD::ND2SW; ++w) d2s[w] = LDI(D2SP, 32 * w + lane);
  // ---------------- DOWN (b), JFN: every body at once, from its own registers: its inertia about O, its force, its moment
  // about O; written transposed into t.R ----------------
  {
    T J[10], F[3] = {T(0), T(0), T(0)}, N[3] = {T(0), T(0), T(0)};
    for (int k = 0; k < 10; ++k) J[k] = T(0);
    if (bmass > T(0) && jt != -1) {
      const T m = bmass;
      T qi[4], R[9], c[3], cvec[3];
      qmul(Q, iq, qi);
      for (int k = 0; k < 3; ++k) {
        T e[3] = {T(0), T(0), T(0)};
        e[k] = T(1);
        qrot(qi, e, R + 3 * k);   // column k of the inertia frame
      }
      J[0] = bI[0] * R[0] * R[0] + bI[1] * R[3] * R[3] + bI[2] * R[6] * R[6];
      J[1] = bI[0] * R[1] * R[1] + bI[1] * R[4] * R[4] + bI[2] * R[7] * R[7];
      J[2] = bI[0] * R[2] * R[2] + bI[1] * R[5] * R[5] + bI[2] * R[8] * R[8];
      J[3] = bI[0] * R[0] * R[1] + bI[1] * R[3] * R[4] + bI[2] * R[6] * R[7];
      J[4] = bI[0] * R[0] * R[2] + bI[1] * R[3] * R[5] + bI[2] * R[6] * R[8];
      J[5] = bI[0] * R[1] * R[2] + bI[1] * R[4] * R[5] + bI[2] * R[7] * R[8];
      qrot(Q, ip, cvec);   // the COM offset from the body origin, world frame
      for (int k = 0; k < 3; ++k) c[k] = X[k] + cvec[k] - O[k];
      const T cc = dot3(c, c);
      J[0] += m * (cc - c[0] * c[0]); J[1] += m * (cc - c[1] * c[1]); J[2] += m * (cc - c[2] * c[2]);
      J[3] -= m * c[0] * c[1]; J[4] -= m * c[0] * c[2]; J[5] -= m * c[1] * c[2];
      J[6] = m * c[0]; J[7] = m * c[1]; J[8] = m * c[2]; J[9] = m;
      // Newton-Euler at the COM, moved to the body origin: F = m a_c, N = I al + w x I w + cvec x F; then about O
      T u[3], u2[3], wc[3], l[3], Iw[3], Ia[3], cf[3], xo[3];
      cross(AL, cvec, u);
      cross(W, cvec, wc);
      cross(W, wc, u2);
      for (int k = 0; k < 3; ++k) F[k] = m * (A[k] + u[k] + u2[k]);
      qrot_inv(qi, W, l);
      for (int k = 0; k < 3; ++k) l[k] *= bI[k];
      qrot(qi, l, Iw);
      qrot_inv(qi, AL, l);
      for (int k = 0; k < 3; ++k) l[k] *= bI[k];
      qrot(qi, l, Ia);
      cross(W, Iw, u);
      cross(cvec, F, cf);
      for (int k = 0; k < 3; ++k) { N[k] = Ia[k] + u[k] + cf[k]; xo[k] = X[k] - O[k]; }
      cross(xo, F, u);
      for (int k = 0; k < 3; ++k) N[k] += u[k];
    }
    for (int k = 0; k < 10; ++k) t.R[k][b] = J[k];
    for (int k = 0; k < 3; ++k) { t.R[10 + k][b] = F[k]; t.R[13 + k][b] = N[k]; }
  }
  __syncwarp();
  TMARK(2);
  // ---------------- UP: subtree sums, transposed: lane c < NR holds number c of every body in registers and adds each body
  // into its parent, children before parents (reverse body order; the parent an immediate): a fixed order ----------------
  if (lane < NR) {
    T S[NB];
#pragma unroll
    for (int bb = 0; bb < NB; ++bb) S[bb] = t.R[lane][bb];
    kfor<0, NB - 1>([&](auto ic) {
      constexpr int bb = NB - 1 - decltype(ic)::value, pp = body_parent(bb);
      S[pp] += S[bb];
    });
#pragma unroll
    for (int bb = 0; bb < NB; ++bb) t.R[lane][bb] = S[bb];
  }
  __syncwarp();
  TMARK(3);
  // ---------------- ROWS: the dof motions (over t's velocities), M's sparse rows and qfrc_bias (packed over S / R) -------
  {
    T wi[3], vi[3];
    dof_motion(s, V, i0, db0, O, wi, vi);
    for (int k = 0; k < 3; ++k) { s.u.m.S[i0][k] = wi[k]; s.u.m.S[i0][3 + k] = vi[k]; }
    const bool trans0 = db0 == ROOT && i0 - MD::ROOT_DADR < 3;
    for (int k = 0; k < 3; ++k) s.dofax[i0][k] = trans0 ? (k == i0 - MD::ROOT_DADR ? T(1) : T(0)) : wi[k];
    if (has1) {
      dof_motion(s, V, i1, db1, O, wi, vi);
      for (int k = 0; k < 3; ++k) { s.u.m.S[i1][k] = wi[k]; s.u.m.S[i1][3 + k] = vi[k]; }
      for (int k = 0; k < 3; ++k) s.dofax[i1][k] = wi[k];   // a hinge: dof >= 32 is never the free joint's
    }
  }
  __syncwarp();
  T v0[MAXA], v1[MAXA], bias0, bias1;
  m_row_sparse(s, i0, db0, am0, arm0, v0, bias0);
  m_row_sparse(s, i1, db1, am1, arm1, v1, bias1);
  __syncwarp();   // every lane's reads of m.S and t.R are done: f overlays them
  auto& f = s.u.f;
  {
    const int na0 = __popcll(am0), na1 = __popcll(am1);
#pragma unroll
    for (int a = 0; a < MAXA; ++a) {
      if (a < na0) f.Msp[ro0 + a] = v0[a];
      if (a < na1) f.Msp[ro1 + a] = v1[a];
    }
  }
  f.bias[i0] = bias0;
  if (has1) f.bias[i1] = bias1;
  for (int k = lane; k < NV; k += 32) f.act[k] = T(0);
  __syncwarp();
  if (hand) {   // the hand's dense M, unfactored, coalesced (zeros off the tree pattern), slots from the per-lane packed table
#pragma unroll
    for (int r = 0; r < MD::ND2SR; ++r) {
      const int k = lane + 32 * r;
      if (k < NTRI) {
        const uint32_t sl = (d2s[r >> 1] >> (16 * (r & 1))) & 0xFFFFu;
        hand[H_M + k] = sl != 0xFFFFu ? f.Msp[sl] : T(0);
      }
    }
  }
  TMARK(4);
  // ---------------- ACT: actuators (MuJoCo actuator order -> dofs), the clamp mask, qfrc_smooth ----------------
  uint32_t m0 = 0u, m1 = 0u;
  if (lane < NU) {
    const int dof = LDI(ActDof, lane);
    const T kpv = val(V, MD::OFF_KP + lane), kdv = val(V, MD::OFF_KD + lane);
    const T lo = val(V, MD::OFF_FLO + lane), hi = val(V, MD::OFF_FHI + lane);
    T fa = kpv * ctrl[lane] - kpv * s.qpos[dof + 1] - kdv * s.qvel[dof];   // a hinge dof's coordinate is qpos[dof + 1]
    const bool clamped = fa <= lo || fa >= hi;
    fa = fa < lo ? lo : (fa > hi ? hi : fa);
    f.act[dof] = fa;
    if (clamped) { if (dof < 32) m0 = 1u << dof; else m1 = 1u << (dof - 32); }
  }
  for (int o = 16; o > 0; o >>= 1) {   // OR is exact: the order cannot change the bits
    m0 |= __shfl_xor_sync(0xffffffffu, m0, o);
    m1 |= __shfl_xor_sync(0xffffffffu, m1, o);
  }
  if (lane == 0) {
    s.mask[0] = m0; s.mask[1] = m1; s.mask[2] = 0u; s.mask[3] = 0u;
    if (hand) { store_mask(hand + H_MASK, m0); store_mask(hand + H_MASK + 1, m1); }
  }
  __syncwarp();
  for (int k = lane; k < NV; k += 32) {
#ifdef D16_G1_COMDR
    if constexpr (!std::is_same_v<E, TauExt<T>>) {
#else
    if constexpr (std::is_same_v<E, NoTauExt>) {
#endif
      s.qacc[k] = f.act[k] - f.bias[k];   // qfrc_smooth: the solve's right-hand side
    } else {
      s.qacc[k] = (f.act[k] + (k < 32 ? tx0 : tx1)) - f.bias[k];   // the external force in the actuators' slot
    }
    if (hand) hand[H_SMOOTH + k] = s.qacc[k];
  }
  __syncwarp();
  TMARK(5);
  // ---------------- SOLVE: the tree-sparse factor in place and qacc_smooth ----------------
  tree::factor(f.Msp, f.invD, f.invL, lane);
  tree::solve(f.Msp, f.invD, s.qacc, lane);
  if (hand)
    for (int k = lane; k < NV; k += 32) hand[H_QACC + k] = s.qacc[k];
  TMARK(6);
#undef TMARK
}

#ifndef D16_L1_MINB
#define D16_L1_MINB 16
#endif
// L1's gate wrapper: p_world (writing the hand's smooth block), then the gate's own fields from shared memory; the record's
// words the hand reserves for others (the M block's alignment tail, the counts and their padding) are zeroed, so two runs
// compare bitwise on the whole record
template <class T>
__global__ void __launch_bounds__(32, D16_L1_MINB)
kernel_p(const T* __restrict__ V, const T* __restrict__ qpos, const T* __restrict__ qvel, const T* __restrict__ ctrl,
         T* __restrict__ hand, long long* __restrict__ tmr, int n_world) {
  __shared__ SharedP<T> s;
  const int w = blockIdx.x;
  if (w >= n_world) return;
  const int lane = threadIdx.x & 31;
  T* h = hand + static_cast<long>(w) * H_WORDS;
  p_world<T>(s, V, qpos + static_cast<long>(w) * NQ, qvel + static_cast<long>(w) * NV, ctrl + static_cast<long>(w) * NU, lane,
             h, tmr ? tmr + static_cast<long>(NMARK) * w : nullptr);
  for (int k = NTRI + lane; k < H_SMOOTH; k += 32) h[k] = T(0);
  for (int k = H_MASK + 2 + lane; k < H_XPOS; k += 32) h[k] = T(0);
  for (int k = lane; k < 3 * NB; k += 32) h[H_XPOS + k] = (&s.xpos[0][0])[k];
  for (int k = lane; k < 4 * NB; k += 32) h[H_XQUAT + k] = (&s.xquat[0][0])[k];
  for (int k = lane; k < 3 * NV; k += 32) {
    h[H_DOFAX + k] = (&s.dofax[0][0])[k];
    h[H_DOFANC + k] = s.xpos[LDI(DofBody, k / 3)][k % 3];
  }
  for (int k = lane; k < NV; k += 32) { h[H_BIAS + k] = s.u.f.bias[k]; h[H_ACT + k] = s.u.f.act[k]; }
}

}  // namespace kp
}  // namespace d16
