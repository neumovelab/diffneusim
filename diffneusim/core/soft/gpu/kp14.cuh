#pragma once
// D16 14x kernel P: the 14x soft law's smooth dynamics for one world
// per 32-thread block, lane-parallel, gated against core/soft/x14/law14.h. The first build is the plain one, correct first
// (the cost levers follow the measured phases): the generated tree with 66 bodies in 34 levels of at
// most 4, coupled hinges (angle coef q_m), 2 balls and the free root, in MuJoCo's conventions.
//   DOWN   level by level (lanes over the level's bodies): pose, the expanded dofs' world axes, the angular velocity w, and at
//          qacc = 0 (gravity as the root's base acceleration) the angular acceleration al and the origin's acceleration ao
//   JFN    every body at once: its Newton-Euler force (f, n about O = the root origin) and its composite inertia about O
//   UP     subtree sums, deepest level first, a level's bodies in table order (fixed order; lanes = the 16 numbers)
//   S, F   per expanded dof its motion about O (w, v) and F = Ic(subtree) S
//   M      per packed lower entry of M_r (lanes over entries) the fixed-order sum of its expanded pair products w S_j . F_i,
//          plus the armature on the diagonal
//   BIAS   per reduced dof the fixed-order sum over its expanded dofs of coef S_e . F_sub(body_e)
//   PAS    -D qvel; then lane 0: the toe springs and the hips' ball_rom (law14.h's order); then the hinges' exponential springs
//   SOLVE  qfrc_smooth = passive + tau_ext - bias; chol_rn's dense right-looking Cholesky of M (newton.h's chol_factor rule, mindiag)
//          and the two triangular solves for qacc_smooth
// Determinism: fixed lane ownership, every sum in a fixed order, no atomics. The model header (namespace D16_X14_NS) must be
// included first.
#include <cstdint>

#include "../hand.h"
#if defined(D16_BODY_CURVE)
#include "../curve14.h"
#endif
#include "chol_rn.cuh"   // the dense broadcast factor (NV <= 37); its solves instantiated with k_pre's own Tag

#ifndef D16_X14_NS
#error "include the generated 14x model header and define D16_X14_NS before kp14.cuh"
#endif

namespace d16 {
namespace kp14 {
namespace MD = D16_X14_NS;
using MD::NB; using MD::NQ; using MD::NV; using MD::NE; using MD::NLEV; using MD::NTRI;
#if defined(D16_BODY_BALLS)
static_assert(MD::NROM >= 0 && MD::NROM <= 31, "ball_rom runs on lanes 1..NROM");
#endif
#if defined(D16_BODY_SLIDE)   // the body has slide joints (gen14.py): joint type 2, expanded-dof kind 3
// KP14_PLANT (default off; the slide gates' planted-fault builds only): 1 reads a slide as a ball (the default branch without this
// macro), 2 takes the slide's axis in the body frame without the frame's rotation, 3 builds a slide's contact column from the world
// axis EK, 91 drops the slide's Coriolis term 2 w_p x sv
#ifndef KP14_PLANT
#define KP14_PLANT 0
#endif
#if defined(D16_BODY_NOFREE_ROOT)   // the root may be a slide: down_body's world-parent branch
constexpr bool kp14_slides_ok() {   // a slide is an own joint or on a curve
  for (int b = 1; b < MD::NB; ++b)
#if defined(D16_BODY_CURVE)
    if (MD::kCurveN[b] == 0)
#endif
    if (MD::kJtype[b] == 2 && (MD::kQsrc[b] != MD::kQadr[b] || MD::kRsrc[b] != MD::kDadr[b])) return false;
  return true;
}
static_assert(kp14_slides_ok(), "kp14: a slide joint is its own coordinate's");
#else
constexpr bool kp14_slides_ok() {   // a slide is an own joint or on a curve and is never the root
  for (int b = 1; b < MD::NB; ++b)
#if defined(D16_BODY_CURVE)
    if (MD::kCurveN[b] == 0)
#endif
    if (MD::kJtype[b] == 2 && (b == 1 || MD::kQsrc[b] != MD::kQadr[b] || MD::kRsrc[b] != MD::kDadr[b])) return false;
  return true;
}
static_assert(kp14_slides_ok(), "kp14: a slide joint is its own coordinate's and is not the root");
#endif
#endif
#if defined(D16_BODY_CURVE)   // some joints follow a curve of their master's coordinate (gen14.py; core/soft/curve14.h): hinges and slides at
// the position f(q), whose rate is f'(q) v and whose motion over the master's rate is f'(q) times their axis: EAX holds that product, so
// S, F, M, BIAS and the contact columns take the joint as an own one; what is left is its acceleration at qacc = 0, axis f''(q) v^2
// KP14_PLANT (as above): 4 drops that acceleration, 5 leaves f' out of EAX
#ifndef KP14_PLANT
#define KP14_PLANT 0
#endif
constexpr bool kp14_curves_ok() {
  for (int b = 0; b < MD::NB; ++b)
    if (MD::kCurveN[b] > 0 && (b < 2 || (MD::kJtype[b] != 2 && MD::kJtype[b] != 3) || MD::kQsrc[b] == MD::kQadr[b])) return false;
  return true;
}
static_assert(kp14_curves_ok(), "kp14: a joint on a curve is a coupled hinge or slide below the root");
#endif
constexpr unsigned kFull = 0xffffffffu;
__host__ __device__ constexpr int TRI(int i, int j) { return i * (i + 1) / 2 + j; }
#if defined(D16_NV_GT64)   // phase B: M in the body's split storage, each dense entry written through gSplitWord
#define KP14_MWORDS ::d16::split::WORDS
#define KP14_MW(t) __ldg(&::d16::split::gSplitWord[t])
#else   // the 14x: M dense, and these expand to the tokens they replace
#define KP14_MWORDS NTRI
#define KP14_MW(t) t
#endif

// Shared memory by lifetime (the residency pass): f32 11,680 B, so 8 worlds per SM on the 4090.
// Body 0 (the world) has no ci / fs and no DOWN block: only the root has it as parent (the generator asserts it) and the root's
// branch reads no parent, so those arrays hold bodies 1..NB-1 behind the accessors CI / FS / W / AL / AO / QREL / SL (b >= 1).
#if defined(D16_NV_LE32)
// L2's scratch (l2x14.cuh L2S) overlays regions A and U. It scales with the geoms and the 64 contacts, not with NV, so on a small body it is
// larger than kernel P's own regions: at NV 23, 7,824 B against 4,016 B in f32 (the 14x's regions are 8,320 B). Region U grows to hold it. In
// words of T: geoms 12 each, contacts 10 each, then the 4 int arrays and 3 counts; l2s_fits is the exact byte check.
constexpr int kL2ScratchWords = MD::NG * 12 + 64 * 10 + 3 * 64 + 65 + 3 + 4;
#endif
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128   // past 128 contacts L2's narrow scratch (l2x14.cuh L2_SCRATCH_NARROW): 9 words of T and
// three 16-bit words per contact (counted here as 4-byte words), then the counts
constexpr int kL2CapWords = D16_X14_NC * 9 + (3 * D16_X14_NC + 2) / 2 + 3 + 4;
#elif defined(D16_X14_CAP_EXT)   // L2's scratch at the larger capacity's D16_X14_NC contacts (l2x14.cuh L2S: no geom poses in this build)
constexpr int kL2CapWords = D16_X14_NC * 10 + 3 * D16_X14_NC + D16_X14_NC + 1 + 3 + 4;
#endif
template <class T> struct alignas(16) Shared14 {
  // live for L2: the state, the poses, the expanded dofs' world axes
  T qpos[NQ], qvel[NV];
  T xpos[NB][3], xquat[NB][4];
  T eax[NE][3];
  // region A: DOWN's stash (the local phase -> the level chain), then ci / fs (JFN -> UP -> SF), then M (M -> the factor's
  // register load and L2's hand copy)
  union alignas(16) A {
    // the level chain's per-body inputs, gathered in the local phase so the chain makes no global load (at 8 blocks per SM the
    // shared memory leaves L1 too small for the model's values, and each level's dependent loads went to L2)
#if defined(D16_BODY_SLIDE)   // with the slides' displacements c q axis (body frame), formed in the local phase
#if defined(D16_BODY_CURVE)   // and a curve's: the acceleration axis f''(q) v^2 (body frame) and the rate f'(q) (0 and 1 elsewhere)
    struct { T pos[NB][3]; int par[NB], jt[NB], lev[NB]; T dsl[NB][3], bend[NB][3], fp[NB]; } dn;
#else
    struct { T pos[NB][3]; int par[NB], jt[NB], lev[NB]; T dsl[NB][3]; } dn;
#endif
#elif defined(D16_BODY_CURVE)
    struct { T pos[NB][3]; int par[NB], jt[NB], lev[NB]; T bend[NB][3], fp[NB]; } dn;
#else
    struct { T pos[NB][3]; int par[NB], jt[NB], lev[NB]; } dn;
#endif
    // per body one 16-number row: ci (10: composite inertia about O, I_O (xx yy zz xy xz yz), h = m (com - O), m) then fs (6:
    // spatial force about O (f, n)); then subtree sums. One row lets UP add a child into its parent on lanes 0..15 with no branch.
    T cf[NB - 1][16];
    T M[KP14_MWORDS];
  } a;
  // region U: DOWN's block (read by the expanded axes and JFN), then S / F and BIAS's terms (SF -> M, BIAS, PAS), then the
  // factor (L, rinv, the column buffers). L2's scratch overlays A and U once it has copied M into the hand.
  union alignas(16) U {
    struct {
      T w[NB - 1][3], al[NB - 1][3], ao[NB - 1][3];
      T qrel[NB - 1][4];  // the body's rotation in its parent's frame: quat_b (x) the joint's local rotation (hinge, ball)
      T sl[NB - 1][3];    // the joint's angular velocity in the body's own frame
    } d;                  // (no stored xmat: its readers recompute qmat(xquat), bitwise the value once stored)
    struct {
      T S[NE][6]; T F[NE][6];   // motion about O (w, v); Ic(subtree) S as (f, n)
      T bt[NE];                 // BIAS's per expanded dof term S_e . F_sub(body_e), formed in SF while fs is live
      T bias[NV], pas[NV];
    } m;
    struct {
      T L[KP14_MWORDS];
      alignas(16) T rinv[NV + 3];
      alignas(16) T col0[32];
      alignas(16) T col1[32];
#if defined(D16_NV_GT64)
      alignas(16) T xs[NV + 3];   // the right-hand side in the split order
#endif
    } f;
#if defined(D16_NV_LE32) && defined(D16_BODY_SCAN_SLOTS)   // from 57 bodies on, region A alone may hold it
    T l2[kL2ScratchWords - static_cast<int>(sizeof(A) / sizeof(T)) > 1 ? kL2ScratchWords - static_cast<int>(sizeof(A) / sizeof(T)) : 1];
#elif defined(D16_NV_LE32)
    T l2[kL2ScratchWords - static_cast<int>(sizeof(A) / sizeof(T))];
#endif
#if defined(D16_X14_CAP_EXT)   // regions A and U hold L2's larger scratch (l2s_fits); the default build's union is unchanged
    T l2cap[kL2CapWords - static_cast<int>(sizeof(A) / sizeof(T)) > 1 ? kL2CapWords - static_cast<int>(sizeof(A) / sizeof(T)) : 1];
#endif
  } u;
  T qf[NV], qa[NV];
  __device__ __forceinline__ T* CI(int b) { return a.cf[b - 1]; }
  __device__ __forceinline__ T* FS(int b) { return a.cf[b - 1] + 10; }
  __device__ __forceinline__ T* W(int b) { return u.d.w[b - 1]; }
  __device__ __forceinline__ T* AL(int b) { return u.d.al[b - 1]; }
  __device__ __forceinline__ T* AO(int b) { return u.d.ao[b - 1]; }
  __device__ __forceinline__ T* QREL(int b) { return u.d.qrel[b - 1]; }
  __device__ __forceinline__ T* SL(int b) { return u.d.sl[b - 1]; }
};
#if defined(D16_X14_CAP_EXT)   // the larger capacity's scratch holds no geom poses (l2x14.cuh L2S): the default's residency
static_assert(sizeof(Shared14<float>) <= 11776 && sizeof(Shared14<double>) <= 49152,
              "the larger capacity's k_pre14: 8 worlds per SM on sm_89 (8 x (shared + 1 KB reserved) <= 100 KB)");
#elif !defined(D16_NV_GT64)
static_assert(sizeof(Shared14<float>) <= 11776, "8 worlds per SM on sm_89: 8 x (shared + 1 KB reserved) <= 100 KB (residency)");
#else   // the 416 measured 19,040 B in f32: 5 worlds per SM, where the design estimated 4; a growth past this drops one
static_assert(sizeof(Shared14<float>) <= 19456, "5 worlds per SM on sm_89: 5 x (shared + 1 KB reserved) <= 100 KB (residency)");
static_assert(sizeof(Shared14<double>) <= 49152, "the f64 gate build's static shared memory: 48 KB");
#endif
constexpr int kTagKpre14 = 14;   // chol_rn's solve instantiation for this kernel only (the codegen-coupling rule)

template <class T> __device__ __forceinline__ void qmul(const T* a, const T* b, T* o) {   // mju_mulQuat
  const T w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  const T x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  const T y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  const T z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
  o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}
template <class T> __device__ __forceinline__ void qnorm(T* q) {   // mju_normalize4
  const T n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (n < T(1e-15)) { q[0] = T(1); q[1] = q[2] = q[3] = T(0); return; }
  const T d = n - T(1);
  if (d > T(1e-15) || d < -T(1e-15)) { const T inv = T(1) / n; for (int k = 0; k < 4; ++k) q[k] = q[k] * inv; }
}
template <class T> __device__ __forceinline__ void qmat(const T* q, T* R) {   // mju_quat2Mat, row-major
  const T q00 = q[0] * q[0], q01 = q[0] * q[1], q02 = q[0] * q[2], q03 = q[0] * q[3];
  const T q11 = q[1] * q[1], q12 = q[1] * q[2], q13 = q[1] * q[3], q22 = q[2] * q[2], q23 = q[2] * q[3], q33 = q[3] * q[3];
  R[0] = q00 + q11 - q22 - q33; R[4] = q00 - q11 + q22 - q33; R[8] = q00 - q11 - q22 + q33;
  R[1] = T(2) * (q12 - q03); R[2] = T(2) * (q13 + q02);
  R[3] = T(2) * (q12 + q03); R[5] = T(2) * (q23 - q01);
  R[6] = T(2) * (q13 - q02); R[7] = T(2) * (q23 + q01);
}
template <class T> __device__ __forceinline__ void mv(const T* R, const T* v, T* o) {
  for (int i = 0; i < 3; ++i) o[i] = R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2];
}
template <class T> __device__ __forceinline__ void crs(const T* a, const T* b, T* o) {
  const T x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
  o[0] = x; o[1] = y; o[2] = z;
}
// symmetric packed (xx yy zz xy xz yz) times v
template <class T> __device__ __forceinline__ void symv(const T* I, const T* v, T* o) {
  o[0] = I[0] * v[0] + I[3] * v[1] + I[4] * v[2];
  o[1] = I[3] * v[0] + I[1] * v[1] + I[5] * v[2];
  o[2] = I[4] * v[0] + I[5] * v[1] + I[2] * v[2];
}
template <class T> __device__ __forceinline__ T warp_sum(T x) {
#if defined(D16_CPU_STANDIN)
  return __cpu_sum(x);
#else
  for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(kFull, x, o);
  return x;
#endif
}
template <class T> __device__ __forceinline__ T ldv(const T* V, int i) { return __ldg(V + i); }
// the model's index tables at a lane-varying index: the global copy through the read-only path (the generated g<name>); reads at
// one index across the warp keep the __constant__ copy (a broadcast)
#define KG(name, i) __ldg(&MD::g##name[i])

#if defined(D16_BODY_CURVE)
// a joint on a curve: its displacement and rate at its master's (else as given), its bend and fp into the stash for every body
template <class T> __device__ __forceinline__ void curve_body(Shared14<T>& s, const T* V, int b, const T* ax, T& d, T& rate) {
  T bend = T(0), fp = T(1);
  const int n = KG(CurveN, b);
  if (n > 0) {
    const T v = s.qvel[KG(Rsrc, b)];
    const js::soft::Curve14<T> c = js::soft::curve14<T>(V + MD::O_CURVE + js::soft::kCurveWords * KG(CurveOff, b), n, s.qpos[KG(Qsrc, b)]);
    d = c.f; rate = c.d1 * v; bend = KP14_PLANT == 4 ? T(0) : c.d2 * v * v; fp = c.d1;
  }
  for (int k = 0; k < 3; ++k) s.a.dn.bend[b][k] = ax[k] * bend;
  s.a.dn.fp[b] = fp;
}
#endif

// phase A (every body at once, independent of the tree): the joint's local rotation composed with the body's fixed rotation,
// and the joint's angular velocity in the body's frame
template <class T> __device__ __forceinline__ void local_body(Shared14<T>& s, const T* V, int b) {
  const int jt = KG(Jtype, b);
  const T* bv = V + MD::O_BODY + 21 * b;
  s.a.dn.jt[b] = jt; s.a.dn.par[b] = KG(Parent, b);   // the chain's stash (down_body reads it)
  for (int k = 0; k < 3; ++k) s.a.dn.pos[b][k] = ldv(bv, k);
#if defined(D16_BODY_CURVE)
  if (jt < 2) { for (int k = 0; k < 3; ++k) s.a.dn.bend[b][k] = T(0); s.a.dn.fp[b] = T(1); }   // (hinges and slides: curve_body)
#endif
  if (jt == 0) {   // the free root: its frame from qpos (phase B); its local angular velocity
    const int da = KG(Dadr, b);
    for (int k = 0; k < 3; ++k) s.SL(b)[k] = s.qvel[da + 3 + k];
    return;
  }
  const T bq[4] = {ldv(bv, 3), ldv(bv, 4), ldv(bv, 5), ldv(bv, 6)};
#if defined(D16_BODY_SLIDE)
  if (jt == 2 && KP14_PLANT != 1) {   // a slide: no rotation of its own (QREL = bq); SL its rate c qdot along the axis (body frame,
    // linear: the slot a hinge's angular rate takes), dsl its displacement c q along the axis (body frame)
    const int e0 = KG(J0, b);
    const T c = ldv(V, MD::O_ECOEF + e0), ax[3] = {ldv(bv, 7), ldv(bv, 8), ldv(bv, 9)};
#if defined(D16_BODY_CURVE)
    T d = c * s.qpos[KG(Qsrc, b)], rate = c * s.qvel[KG(Rsrc, b)];
    curve_body(s, V, b, ax, d, rate);
#else
    const T d = c * s.qpos[KG(Qsrc, b)], rate = c * s.qvel[KG(Rsrc, b)];
#endif
    for (int k = 0; k < 3; ++k) { s.SL(b)[k] = ax[k] * rate; s.a.dn.dsl[b][k] = ax[k] * d; }
    for (int k = 0; k < 4; ++k) s.QREL(b)[k] = bq[k];
    return;
  }
#endif
  T ql[4];
  if (jt == 3) {
    const int e0 = KG(J0, b);
#if defined(D16_BODY_CURVE)
    const T c = ldv(V, MD::O_ECOEF + e0), ax[3] = {ldv(bv, 7), ldv(bv, 8), ldv(bv, 9)};
    T d = c * s.qpos[KG(Qsrc, b)], rate = c * s.qvel[KG(Rsrc, b)];
    curve_body(s, V, b, ax, d, rate);
    const T half = d * T(0.5), sh = sin(half), ch = cos(half);
    ql[0] = ch; ql[1] = ax[0] * sh; ql[2] = ax[1] * sh; ql[3] = ax[2] * sh;
#else
    const T c = ldv(V, MD::O_ECOEF + e0), half = c * s.qpos[KG(Qsrc, b)] * T(0.5);
    const T sh = sin(half), ch = cos(half), ax[3] = {ldv(bv, 7), ldv(bv, 8), ldv(bv, 9)};
    ql[0] = ch; ql[1] = ax[0] * sh; ql[2] = ax[1] * sh; ql[3] = ax[2] * sh;
    const T rate = c * s.qvel[KG(Rsrc, b)];
#endif
    for (int k = 0; k < 3; ++k) s.SL(b)[k] = ax[k] * rate;
  } else {
    const int qa = KG(Qadr, b), da = KG(Dadr, b);
    for (int k = 0; k < 4; ++k) ql[k] = s.qpos[qa + k];
    qnorm(ql);
    for (int k = 0; k < 3; ++k) s.SL(b)[k] = s.qvel[da + k];
  }
  qmul(bq, ql, s.QREL(b));
}

// phase B (the level chain): the pose from the parent's, then w, al, ao (qacc = 0, gravity as the root's base acceleration)
template <class T> __device__ __forceinline__ void down_body(Shared14<T>& s, const T* V, int b) {
  const int jt = s.a.dn.jt[b], p = s.a.dn.par[b];
  T q[4], R[9], sw[3];
  if (jt == 0) {
    const int qa = KG(Qadr, b);
    for (int k = 0; k < 3; ++k) s.xpos[b][k] = s.qpos[qa + k];
    for (int k = 0; k < 4; ++k) q[k] = s.qpos[qa + 3 + k];
    qnorm(q);
    qmat(q, R);
    mv(R, s.SL(b), sw);
    for (int k = 0; k < 3; ++k) { s.W(b)[k] = sw[k]; s.AL(b)[k] = T(0); s.AO(b)[k] = -ldv(V, MD::O_GRAVITY + k); }
#if defined(D16_BODY_SLIDE)
  } else if (jt == 2 && KP14_PLANT != 1) {   // a slide: the frame first, then r = R_p pos + R dsl (formed directly); w and al the parent's;
    // ao adds the Coriolis term 2 w_p x sv of the relative velocity sv = R SL
    const T pos[3] = {s.a.dn.pos[b][0], s.a.dn.pos[b][1], s.a.dn.pos[b][2]};
    T r[3], Rp[9], u[3], sv[3];
    qmat(s.xquat[p], Rp);
    mv(Rp, pos, r);
    qmul(s.xquat[p], s.QREL(b), q);
    qnorm(q);
    qmat(q, R);
    if (KP14_PLANT == 2) {   // (planted: the axis in the body frame)
      for (int k = 0; k < 3; ++k) { sv[k] = s.SL(b)[k]; u[k] = s.a.dn.dsl[b][k]; }
    } else {
      mv(R, s.SL(b), sv);
      mv(R, s.a.dn.dsl[b], u);
    }
    for (int k = 0; k < 3; ++k) r[k] = r[k] + u[k];
    T wr[3], wwr[3], alr[3], wsv[3];
#if defined(D16_BODY_NOFREE_ROOT)
    T w0[3], g0[3];   // a root slide's parent, the world at rest: w = al = 0, ao = -gravity
    for (int k = 0; k < 3; ++k) { w0[k] = T(0); g0[k] = -ldv(V, MD::O_GRAVITY + k); }
    const T *wp = p == 0 ? w0 : s.W(p), *alp = p == 0 ? w0 : s.AL(p), *aop = p == 0 ? g0 : s.AO(p);
#else
    const T *wp = s.W(p), *alp = s.AL(p), *aop = s.AO(p);   // p >= 1: a slide is never the root (kp14_slides_ok)
#endif
    crs(wp, r, wr); crs(wp, wr, wwr); crs(alp, r, alr); crs(wp, sv, wsv);
    T *wb = s.W(b), *alb = s.AL(b), *aob = s.AO(b);
    for (int k = 0; k < 3; ++k) {
      s.xpos[b][k] = s.xpos[p][k] + r[k];
      wb[k] = wp[k]; alb[k] = alp[k];
      aob[k] = aop[k] + alr[k] + wwr[k] + (KP14_PLANT == 91 ? T(0) : T(2) * wsv[k]);
    }
#if defined(D16_BODY_CURVE)
    mv(R, s.a.dn.bend[b], u);
    for (int k = 0; k < 3; ++k) aob[k] = aob[k] + u[k];
#endif
#endif
  } else {
    const T pos[3] = {s.a.dn.pos[b][0], s.a.dn.pos[b][1], s.a.dn.pos[b][2]};
    T r[3];
    T Rp[9];
    qmat(s.xquat[p], Rp);
    mv(Rp, pos, r);   // r = x_b - x_p
    qmul(s.xquat[p], s.QREL(b), q);
    qnorm(q);
    qmat(q, R);
    mv(R, s.SL(b), sw);
    T ws[3], wr[3], wwr[3], alr[3];
#if defined(D16_BODY_NOFREE_ROOT)
    T w0[3], g0[3];   // a hinge or ball root's parent, the world at rest: w = al = 0, ao = -gravity
    for (int k = 0; k < 3; ++k) { w0[k] = T(0); g0[k] = -ldv(V, MD::O_GRAVITY + k); }
    const T *wp = p == 0 ? w0 : s.W(p), *alp = p == 0 ? w0 : s.AL(p), *aop = p == 0 ? g0 : s.AO(p);
#else
    const T *wp = s.W(p), *alp = s.AL(p), *aop = s.AO(p);   // p >= 1: only the root has the world as parent
#endif
    crs(wp, sw, ws); crs(wp, r, wr); crs(wp, wr, wwr); crs(alp, r, alr);
    T *wb = s.W(b), *alb = s.AL(b), *aob = s.AO(b);
    for (int k = 0; k < 3; ++k) {
      s.xpos[b][k] = s.xpos[p][k] + r[k];
      wb[k] = wp[k] + sw[k]; alb[k] = alp[k] + ws[k]; aob[k] = aop[k] + alr[k] + wwr[k];
    }
#if defined(D16_BODY_CURVE)
    mv(R, s.a.dn.bend[b], ws);
    for (int k = 0; k < 3; ++k) alb[k] = alb[k] + ws[k];
#endif
  }
  for (int k = 0; k < 4; ++k) s.xquat[b][k] = q[k];
}

// one body's own Newton-Euler force about O and its inertia about O
template <class T> __device__ __forceinline__ void jfn_body(Shared14<T>& s, const T* V, int b) {
  const T* bv = V + MD::O_BODY + 21 * b;
  const T m = ldv(bv, 20);
  T Ri[9], iq[4] = {ldv(bv, 13), ldv(bv, 14), ldv(bv, 15), ldv(bv, 16)}, qq[4], ip[3] = {ldv(bv, 10), ldv(bv, 11), ldv(bv, 12)};
  T R[9];
  qmat(s.xquat[b], R);
  qmul(s.xquat[b], iq, qq);
  qmat(qq, Ri);
  T rc[3];
  mv(R, ip, rc);
  const T d3[3] = {ldv(bv, 17), ldv(bv, 18), ldv(bv, 19)};
  T I[6];   // Ri diag(d3) Ri'
  I[0] = Ri[0] * Ri[0] * d3[0] + Ri[1] * Ri[1] * d3[1] + Ri[2] * Ri[2] * d3[2];
  I[1] = Ri[3] * Ri[3] * d3[0] + Ri[4] * Ri[4] * d3[1] + Ri[5] * Ri[5] * d3[2];
  I[2] = Ri[6] * Ri[6] * d3[0] + Ri[7] * Ri[7] * d3[1] + Ri[8] * Ri[8] * d3[2];
  I[3] = Ri[0] * Ri[3] * d3[0] + Ri[1] * Ri[4] * d3[1] + Ri[2] * Ri[5] * d3[2];
  I[4] = Ri[0] * Ri[6] * d3[0] + Ri[1] * Ri[7] * d3[1] + Ri[2] * Ri[8] * d3[2];
  I[5] = Ri[3] * Ri[6] * d3[0] + Ri[4] * Ri[7] * d3[1] + Ri[5] * Ri[8] * d3[2];
  T wr[3], wwr[3], alr[3], a[3], f[3], Iw[3], Ia[3], wIw[3], c[3], cf[3];
  const T *wb = s.W(b), *alb = s.AL(b), *aob = s.AO(b);
  crs(wb, rc, wr); crs(wb, wr, wwr); crs(alb, rc, alr);
  for (int k = 0; k < 3; ++k) { a[k] = aob[k] + alr[k] + wwr[k]; f[k] = m * a[k]; }
  symv(I, wb, Iw); symv(I, alb, Ia); crs(wb, Iw, wIw);
  for (int k = 0; k < 3; ++k) c[k] = s.xpos[b][k] + rc[k] - s.xpos[1][k];
  crs(c, f, cf);
  T* fb = s.FS(b);
  T* cb = s.CI(b);
  for (int k = 0; k < 3; ++k) { fb[k] = f[k]; fb[3 + k] = Ia[k] + wIw[k] + cf[k]; }
  const T cc = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
  cb[0] = I[0] + m * (cc - c[0] * c[0]); cb[1] = I[1] + m * (cc - c[1] * c[1]); cb[2] = I[2] + m * (cc - c[2] * c[2]);
  cb[3] = I[3] - m * c[0] * c[1]; cb[4] = I[4] - m * c[0] * c[2]; cb[5] = I[5] - m * c[1] * c[2];
  for (int k = 0; k < 3; ++k) cb[6 + k] = m * c[k];
  cb[9] = m;
}

// the hips' ball_rom (law14.h ball_rom_force, the previous DiffNeuSim engine's ball limit)
#if defined(D16_ROM_KNEE_REFSAFE)
// X14_ROM_KNEE="refsafe" (this build's -DD16_ROM_KNEE_REFSAFE; the default "legacy" compiles the #else below, unchanged): limexp turns
// linear at the knee u = x / w = min(12, ln(w / (4 a iw h^2))), where the spring's explicit step reaches omega h = 1/2 (omega^2 =
// (a / w) exp(u) iw, iw the ball body's rotational invweight0, h the substep): MuJoCo's refsafe bound for its soft constraints (a time
// constant of at least two steps). Past u = ln(w / (a iw h^2)) + ln 4 the legacy spring's explicit step diverges (a hip 0.6 rad past
// its rotation bound reached 8e11 rad/s in one control step); below the knee the arithmetic is the legacy law's. diffneusim/rom.py's
// tolerance is the same knee in radians. law14.h and passive14_adj.h compute the same knee.
template <class T> __device__ __forceinline__ T limexp(T x, T a, T w, T knee) {
  const T u = x / w;
  if (u <= knee) return a * exp(u);
  return a * exp(knee) * (T(1) + (u - knee));
}
#if defined(D16_BODY_BALLS)
constexpr bool kp14_rom_bodies_ok() {
  if (MD::NROM < 0 || MD::NROM > 31) return false;
  for (int r = 0; r < MD::NROM; ++r) {
    const int b = MD::kRomBody[r];
    if (b <= 0 || b >= MD::NB || MD::kJtype[b] != 1 || MD::kDadr[b] != MD::kRomDadr[r] || MD::kQadr[b] != MD::kRomQadr[r]) return false;
  }
  return true;
}
static_assert(kp14_rom_bodies_ok(), "ball_rom bodies match the generated ball table");
template <class T> __device__ __forceinline__ T rom_knee(const T* V, const T* rv, int r) {
  const T iw = ldv(V, MD::O_BIW + 2 * KG(RomBody, r) + 1), h = T(D16_X14_H(MD));
  const T k = log(ldv(rv, 10) / (T(4) * ldv(rv, 9) * iw * h * h));
  return k < T(12) ? k : T(12);   // a ternary: the CPU engine's fiber shim has an int min only
}
#else
// ball r's body (the ball whose dofs start at the r-th ball_rom's dadr), from the generated tables at compile time
constexpr int rom_body(int r) {
  for (int b = 1; b < MD::NB; ++b)
    if (MD::kJtype[b] == 1 && MD::kDadr[b] == MD::kRomDadr[r]) return b;
  return -1;
}
constexpr int kRomBody0 = rom_body(0), kRomBody1 = rom_body(1);
static_assert(MD::NROM == 2 && kRomBody0 > 0 && kRomBody1 > 0, "the two hips' ball_rom bodies");
template <class T> __device__ __forceinline__ T rom_knee(const T* V, const T* rv, int r) {
  const T iw = ldv(V, MD::O_BIW + 2 * (r == 0 ? kRomBody0 : kRomBody1) + 1), h = T(D16_X14_H(MD));
  const T k = log(ldv(rv, 10) / (T(4) * ldv(rv, 9) * iw * h * h));
  return k < T(12) ? k : T(12);   // a ternary: the CPU engine's fiber shim has an int min only
}
#endif
#else
template <class T> __device__ __forceinline__ T limexp(T x, T a, T w) {
  const T u = x / w;
  if (u <= T(12)) return a * exp(u);
  return a * exp(T(12)) * (T(1) + (u - T(12)));
}
#endif
template <class T> __device__ __forceinline__ T srelu_d(T x, T b) { return T(0.5) * (T(1) + x / sqrt(x * x + b * b)); }
template <class T> __device__ void ball_rom(const Shared14<T>& s, const T* V, int r, T* tau) {
  const T* rv = V + MD::O_ROM + 12 * r;
  const int qa = MD::cRomQadr[r], da = MD::cRomDadr[r];
#if defined(D16_ROM_KNEE_REFSAFE)
  const T knee = rom_knee<T>(V, rv, r);
#endif
  T q[4] = {s.qpos[qa], s.qpos[qa + 1], s.qpos[qa + 2], s.qpos[qa + 3]};
  qnorm(q);
  const T w = q[0], x = q[1], y = q[2], z = q[3];
  const T R01 = T(2) * (x * y - w * z), R11 = T(1) - T(2) * (x * x + z * z), R20 = T(2) * (x * z - w * y);
  const T R21 = T(2) * (y * z + w * x), R22 = T(1) - T(2) * (x * x + y * y);
  const T th[3] = {atan2(-R01, R11), atan2(R21, sqrt(R01 * R01 + R11 * R11)), atan2(-R20, R22)};
  const T sa = sin(th[1]), ca = cos(th[1]), sr = sin(th[2]), cr = cos(th[2]);
  const T E[9] = {-sr / ca, T(0), cr / ca, cr, T(0), sr, sa * sr / ca, T(1), -sa * cr / ca};
  const T om[3] = {s.qvel[da], s.qvel[da + 1], s.qvel[da + 2]};
  T sk[3];
  for (int k = 0; k < 3; ++k) {
    const T thd = E[3 * k] * om[0] + E[3 * k + 1] * om[1] + E[3 * k + 2] * om[2];
    const T dlo = ldv(rv, k) - th[k], dhi = th[k] - ldv(rv, 3 + k);
#if defined(D16_ROM_KNEE_REFSAFE)
    const T spring = limexp(dlo, ldv(rv, 9), ldv(rv, 10), knee) - limexp(dhi, ldv(rv, 9), ldv(rv, 10), knee);
#else
    const T spring = limexp(dlo, ldv(rv, 9), ldv(rv, 10)) - limexp(dhi, ldv(rv, 9), ldv(rv, 10));
#endif
    const T eng = srelu_d(dlo, ldv(rv, 11)) + srelu_d(dhi, ldv(rv, 11));
    sk[k] = spring - ldv(rv, 6 + k) * thd * eng;
  }
  for (int i = 0; i < 3; ++i) tau[da + i] = tau[da + i] + E[i] * sk[0] + E[3 + i] * sk[1] + E[6 + i] * sk[2];
}
#if defined(D16_BODY_HINGE_EXP)   // the hinges' exponential springs (gen14.py: O_HEXP, HxDof, HxQadr; law14.h hinge_exp_force)
#if !defined(D16_ROM_KNEE_REFSAFE)
template <class T> __device__ __forceinline__ T limexp(T x, T a, T w, T knee) {   // the refsafe build's limexp, above
  const T u = x / w;
  if (u <= knee) return a * exp(u);
  return a * exp(knee) * (T(1) + (u - knee));
}
#endif
// a term's refsafe knee (law14.h exp_knee14; rom_knee's rule with the hinge dof's invweight0 iw). HX_PLANT (default off; the hinge
// spring gate's planted-fault build only): 1 puts every knee at 12
#ifndef HX_PLANT
#define HX_PLANT 0
#endif
template <class T> __device__ __forceinline__ T hinge_knee(T a, T w, T iw) {
#if HX_PLANT == 1
  return T(12);
#endif
  // in double, law14.h exp_knee14's expression (a float32 product 4 a iw could overflow before h^2 scales it down)
  const double h = double(D16_X14_H(MD));
  const double k = log(double(w) / (4.0 * double(a) * double(iw) * h * h));
  return T(k < 12.0 ? k : 12.0);   // a ternary: the CPU engine's fiber shim has an int min only
}
// hinge spring k: per term (sigma, a, w, theta) at 4 t, the dof's invweight0 at 8; ADDS -sigma a limexp(sigma (q - theta)) per term
template <class T> __device__ void hinge_exp(const Shared14<T>& s, const T* V, int k, T* tau) {
  const T* hv = V + MD::O_HEXP + 9 * k;
  const T q = s.qpos[KG(HxQadr, k)], iw = ldv(hv, 8);
  T f = T(0);
  for (int t = 0; t < 2; ++t) {
    const T sg = ldv(hv, 4 * t), a = ldv(hv, 4 * t + 1), w = ldv(hv, 4 * t + 2), th = ldv(hv, 4 * t + 3);
    f = f - sg * limexp(sg * (q - th), a, w, hinge_knee(a, w, iw));
  }
  const int d = KG(HxDof, k);
  tau[d] = tau[d] + f;
}
#endif

// the smooth dynamics of one world. tau_ext: this world's [NV] or null (a compile-time choice in the production build; the
// gate build passes a pointer or null). Leaves the live block and s.a.M / s.qf / s.qa in shared memory.
// TM (compile time): phase clock marks into tm[0..9] (DOWN, JFN, UP, SF, M, BIAS + damping, the springs / ball_rom, the factor,
// the solves; tm[0] the start) and DOWN's split tm[10..11] (after the local phase, after the level chain): tm [12], lane 0, for
// the cost model; off in every gated or production build.
// BP (compile time, gate builds only): bias and the passive force out to bias_out / pas_out before the factor overwrites them.
template <class T, bool TM = false, bool BP = false>
__device__ void p14_world(Shared14<T>& s, const T* __restrict__ V, const T* __restrict__ qpos, const T* __restrict__ qvel,
                          const T* __restrict__ tau_ext, int lane, long long* tm = nullptr, T* bias_out = nullptr, T* pas_out = nullptr) {
#define KP14_MARK(i) do { if constexpr (TM) { __syncwarp(); if (lane == 0) tm[i] = clock64(); } } while (0)
  KP14_MARK(0);
  for (int i = lane; i < NQ; i += 32) s.qpos[i] = qpos[i];
  for (int i = lane; i < NV; i += 32) s.qvel[i] = qvel[i];
  if (lane < 3) s.xpos[0][lane] = T(0);   // the world (its DOWN block is not stored: no body but the root reads it)
  if (lane < 4) s.xquat[0][lane] = T(lane == 0 ? 1 : 0);
  __syncwarp();
  // DOWN: phase A on every body, the level chain, then the expanded dofs' world axes
  for (int b = 1 + lane; b < NB; b += 32) local_body(s, V, b);
  for (int i = lane; i < NB - 1; i += 32) s.a.dn.lev[i] = KG(LevBody, i);   // the level table (65 bodies, levels in order)
  __syncwarp();
  KP14_MARK(10);   // DOWN's split (the cost model): tm[10] after the local phase, tm[11] after the level chain
  for (int l = 0; l < NLEV; ++l) {
    const int o0 = MD::cLevOff[l], o1 = MD::cLevOff[l + 1];
    if (lane < o1 - o0) down_body(s, V, s.a.dn.lev[o0 + lane]);
    __syncwarp();
  }
  KP14_MARK(11);
  for (int e = lane; e < NE; e += 32) {
    const int b = KG(EBody, e), kind = KG(EKind, e), k = KG(EK, e);
    T R[9];
    if (kind != 0) qmat(s.xquat[b], R);
    if (kind == 0) { for (int i = 0; i < 3; ++i) s.eax[e][i] = T(i == k ? 1 : 0); }
    else if (kind == 1) { for (int i = 0; i < 3; ++i) s.eax[e][i] = R[3 * i + k]; }
    else {
      const T* bv = V + MD::O_BODY + 21 * b;
      const T ax[3] = {ldv(bv, 7), ldv(bv, 8), ldv(bv, 9)};
      mv(R, ax, s.eax[e]);
#if defined(D16_BODY_CURVE)
      if (KP14_PLANT != 5)
        for (int i = 0; i < 3; ++i) s.eax[e][i] = s.a.dn.fp[b] * s.eax[e][i];
#endif
    }
  }
  __syncwarp();
  KP14_MARK(1);
  // JFN
  for (int b = 1 + lane; b < NB; b += 32) jfn_body(s, V, b);
  __syncwarp();
  KP14_MARK(2);
  // UP: deepest level first; a level's bodies in table order into their parents (lanes 0..15: the 16 numbers)
  for (int l = NLEV - 1; l >= 1; --l) {
    const int o0 = MD::cLevOff[l], o1 = MD::cLevOff[l + 1];
    if (lane < 16)
      for (int k = o0; k < o1; ++k) {
        const int b = MD::cLevBody[k], p = MD::cParent[b];
        s.CI(p)[lane] += s.CI(b)[lane];   // ci then fs in one row; p >= 1 at levels >= 1
      }
    __syncwarp();
  }
  KP14_MARK(3);
  // S and F per expanded dof
  for (int e = lane; e < NE; e += 32) {
    const int b = KG(EBody, e);
    T ww[3], vv[3];
#if defined(D16_BODY_SLIDE)   // kind 3 (a slide): a translation along its world axis, as the free root's kind 0
    const int kind = KG(EKind, e);
    if (kind == 0 || kind == 3) {
#else
    if (KG(EKind, e) == 0) {
#endif
      for (int k = 0; k < 3; ++k) { ww[k] = T(0); vv[k] = s.eax[e][k]; }
    } else {
      T r[3];
      for (int k = 0; k < 3; ++k) { ww[k] = s.eax[e][k]; r[k] = s.xpos[1][k] - s.xpos[b][k]; }
      crs(ww, r, vv);
    }
    for (int k = 0; k < 3; ++k) { s.u.m.S[e][k] = ww[k]; s.u.m.S[e][3 + k] = vv[k]; }
    const T* c = s.CI(b);
    T wh[3], hv[3], Iw[3];
    crs(ww, c + 6, wh); crs(c + 6, vv, hv); symv(c, ww, Iw);
    for (int k = 0; k < 3; ++k) { s.u.m.F[e][k] = c[9] * vv[k] + wh[k]; s.u.m.F[e][3 + k] = Iw[k] + hv[k]; }
    const T* f = s.FS(b);   // BIAS's term, the expression BIAS formed from S_e in shared (ci / fs are dead after SF)
    s.u.m.bt[e] = ww[0] * f[3] + ww[1] * f[4] + ww[2] * f[5] + vv[0] * f[0] + vv[1] * f[1] + vv[2] * f[2];
  }
  __syncwarp();
  KP14_MARK(4);
  // M: zero, then each lane its own entries from its contiguous records (gPairRec: i, j, entry, weight index), an entry's records
  // in table order; then the armature on the diagonal
  for (int t = lane; t < KP14_MWORDS; t += 32) s.a.M[t] = T(0);   // over ci / fs, dead after SF
  __syncwarp();
  {
    const int k0 = KG(PairOff, lane), k1 = KG(PairOff, lane + 1);
    T sum = T(0);
    int cur = -1;
    // software-pipelined, records two ahead and weights one ahead (the heaviest lane holds 66 records of one entry): a warp
    // issues in order, so a weight's load must not wait on a record loaded in the same iteration. The indices are clamped to
    // the table, so every load is unconditional (no branch splits the loop body); the same products summed in the same order
    constexpr int kLast = MD::NPAIR - 1;
    int4 r0 = __ldg(&MD::gPairRec[k0 < kLast ? k0 : kLast]), r1 = __ldg(&MD::gPairRec[k0 + 1 < kLast ? k0 + 1 : kLast]);
    T w0 = ldv(V, MD::O_PAIRW + r0.w);
    for (int k = k0; k < k1; ++k) {
      const int4 r = r0;
      const T wgt = w0;
      r0 = r1;
      r1 = __ldg(&MD::gPairRec[k + 2 < kLast ? k + 2 : kLast]);
      w0 = ldv(V, MD::O_PAIRW + r0.w);   // record k + 1, loaded an iteration ago
      if (r.z != cur) { if (cur >= 0) s.a.M[KP14_MW(cur)] = sum; cur = r.z; sum = T(0); }
      const T* Sj = s.u.m.S[r.y];
      const T* Fi = s.u.m.F[r.x];
      const T d = Sj[0] * Fi[3] + Sj[1] * Fi[4] + Sj[2] * Fi[5] + Sj[3] * Fi[0] + Sj[4] * Fi[1] + Sj[5] * Fi[2];
      sum += wgt * d;
    }
    if (cur >= 0) s.a.M[KP14_MW(cur)] = sum;
  }
  __syncwarp();
  for (int d = lane; d < NV; d += 32) s.a.M[KP14_MW(TRI(d, d))] += ldv(V, MD::O_ARM + d);
  KP14_MARK(5);
  // BIAS and the damping
  for (int d = lane; d < NV; d += 32) {
    T sum = T(0);
    for (int k = KG(BiasOff, d); k < KG(BiasOff, d + 1); ++k) {
      const int e = KG(BiasE, k);
      sum += ldv(V, MD::O_ECOEF + e) * s.u.m.bt[e];
    }
    s.u.m.bias[d] = sum;
    s.u.m.pas[d] = -ldv(V, MD::O_DAMP + d) * s.qvel[d];
  }
  __syncwarp();
  KP14_MARK(6);
  // the springs (lane 0) and the ball_roms (lane 1 + r): disjoint dofs, so concurrent is law14.h's sequential result
  if (lane == 0) {
    for (int k = 0; k < MD::NSPRING; ++k)
      s.u.m.pas[MD::cSpDof[k]] = s.u.m.pas[MD::cSpDof[k]] - ldv(V, MD::O_SPRING + 2 * k) * (s.qpos[MD::cSpQadr[k]] - ldv(V, MD::O_SPRING + 2 * k + 1));
#if defined(D16_BODY_BALLS)
  } else if constexpr (MD::NROM > 0) {
    if (lane <= MD::NROM) ball_rom(s, V, lane - 1, s.u.m.pas);
  }
#else
  } else if (lane <= MD::NROM) {
    ball_rom(s, V, lane - 1, s.u.m.pas);
  }
#endif
#if defined(D16_BODY_HINGE_EXP)
  __syncwarp();   // after the springs (a hinge may carry one too): law14.h's order per dof; one hinge spring per dof, a lane each
  for (int k = lane; k < MD::NHX; k += 32) hinge_exp(s, V, k, s.u.m.pas);
#endif
  __syncwarp();
  if constexpr (BP) {
    for (int d = lane; d < NV; d += 32) { bias_out[d] = s.u.m.bias[d]; pas_out[d] = s.u.m.pas[d]; }
  }
  for (int d = lane; d < NV; d += 32) {
    s.qf[d] = s.u.m.pas[d] + (tau_ext ? tau_ext[d] : T(0)) - s.u.m.bias[d];
    s.qa[d] = s.qf[d];
  }
  __syncwarp();
  KP14_MARK(7);
#if defined(D16_NV_GT64)
  // SOLVE on the split storage (chol_split.cuh): M copied into the factor's region (L2 copies the unfactored M into the hand), the right-hand
  // side gathered into the split order, the factor with the forward solve fused, the backward solve (k_pre's own Tag), scattered back
  {
    namespace CH = js::soft::gpu::chol;
    for (int t = lane; t < KP14_MWORDS; t += 32) s.u.f.L[t] = s.a.M[t];   // L / rinv / xs overlay S / F, bias and pas (dead: qf is formed)
    CH::split_gather<T>(s.qa, s.u.f.xs, lane);
    CH::split_factor_fwd<T>(s.u.f.L, s.u.f.rinv, s.u.f.col0, s.u.f.col1, T(1e-15), lane, s.u.f.xs);
    KP14_MARK(8);
    CH::split_solve_bwd<T, kTagKpre14>(s.u.f.L, s.u.f.rinv, s.u.f.xs, lane);
    CH::split_scatter<T>(s.u.f.xs, s.qa, lane);
  }
#else
  // SOLVE: the dense broadcast factor from row registers with the forward solve fused (chol_rn factor_regs, RHS), then the
  // backward solve (solve_bwd, k_pre's own Tag). newton.h's mindiag rule (MuJoCo's threshold; the column below a clamped pivot
  // zeroed as mju_cholFactor does: chol_rn.cuh's header); the clamped count is not read here. The result is newton.h's chol up
  // to roundoff.
  {
    namespace CH = js::soft::gpu::chol;
    constexpr int NT = CH::Dims<NV>::NT, NTB = CH::Dims<NV>::NTB;
    T a[32], tt[NT], tb[NTB];
#if defined(D16_NV_LE32)   // no tail rows, and a lane >= NV owns no row (chol_small.cuh)
    CH::load_row<T, NV>(s.a.M, a, lane);
#else
#pragma unroll
    for (int j = 0; j < 32; ++j) a[j] = j <= lane ? s.a.M[TRI(lane, j)] : T(0);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      tt[t] = s.a.M[TRI(32 + t, lane)];
#pragma unroll
      for (int u = 0; u <= t; ++u) tb[t * (t + 1) / 2 + u] = s.a.M[TRI(32 + t, 32 + u)];
    }
#endif
    __syncwarp();   // L / rinv / the columns overlay S / F, bias and pas (dead: qf is formed)
    CH::factor_regs<T, NV, true>(a, tt, tb, s.u.f.L, s.u.f.rinv, s.u.f.col0, s.u.f.col1, T(1e-15), lane, s.qa);
    KP14_MARK(8);
    CH::solve_bwd<T, NV, kTagKpre14>(s.u.f.L, s.u.f.rinv, s.qa, lane);
    __syncwarp();
  }
#endif
  KP14_MARK(9);
#undef KP14_MARK
}

}  // namespace kp14
}  // namespace d16
