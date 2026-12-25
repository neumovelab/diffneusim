#pragma once
// D16 14x adjoint, the tree: the cotangent of
//   L(q, v) = lam' (M(q) a + bias(q, v))      (RNEA at the accelerations a with gravity, the 14x's coupled tree)
// in q's tangent chart and in v, for given a (a*) and lam, as the reverse-mode transcription of kernel P's own sweeps
// (core/soft/gpu/kp14.cuh: the poses, w, al, ao by levels; each body's Newton-Euler terms), not closed-form derivative formulas.
//
// Forward (DOWN; the frames by levels on the host, from the record's POSE block on the device, and the chains as prefix sums
// (the tree scans, tree14_chains); the root's parent is the world at rest, gravity as its base acceleration):
//   pose (x_b, R_b), r_b = x_b - x_p = R_p pos_b, sw = R_b sl (the joint's angular velocity), swa = R_b sla, swl = R_b sll
//   w_b = w_p + sw;  al_b = al_p + w_p x sw + swa;  ao_b = ao_p + al_p x r + w_p x (w_p x r)
//   lw_b = lw_p + swl;  lo_b = lo_p + lw_p x r            (the twist of lam taken as joint velocities: lam's virtual power)
//   root: x = q[0:3], w = sw, al = swa, ao = a[0:3] - g, lw = swl, lo = lam[0:3]
//   a hinge, slide or ball root (D16_BODY_NOFREE_ROOT): the recursion with the world as parent (w = al = lw = lo = vo = wa = voa = 0,
//   ao = -g, R = I, x = 0), so a hinge or ball root has w = sw, al = wa = swa, lw = swl, ao = -g, and a slide root vo = sv,
//   voa = sva, lo = svl, ao = sva - g; its rbar is 0 (every parent value it multiplies is 0) and its joint point x_1 is O
// hinge: sl = axis c qdot_m (sla, sll with a_m, lam_m); ball and root rotation: the body-frame vectors themselves.
// slide (D16_BODY_SLIDE): no rotation of its own; sl, sla, sll hold its LINEAR vectors (sv = R_b axis c qdot_m, sva, svl), and
//   w, al, lw, wa take no increment; r_b = R_p pos_b + R_b axis c q_m; vo_b += sv, voa_b += sva, lo_b += svl,
//   ao_b += 2 w_p x sv + sva (the Coriolis term of the relative velocity and the joint's acceleration).
// a joint on a curve (D16_BODY_CURVE; core/soft/curve14.h): a hinge or slide at the position f(q_m), so its sl, sla, sll are axis f' qdot_m,
//   axis f' a_m, axis f' lam_m, and it adds sc = R_b axis f'' qdot_m^2 to al_b (a hinge) or ao_b (a slide). wa and voa, the twist of a* taken
//   as joint velocities, take no sc. Its f' is not in the reduction's c_e (1): the rates' and the tangent's cotangents hold it, with the
//   parts of f' , f'' and f''' q moves: vbar += f' (axis . R'swbar) + 2 f'' qdot (axis . R'bbar), qbar += f'' (qdot axis . R'swbar
//   + a axis . R'swabar + lam axis . R'swlbar) + f''' qdot^2 (axis . R'bbar) + f' (its wrench term), bbar albar (a hinge) or aobar (a slide)
// Then L = sum_b L_b + lam' (armature a), with each body's L_b = lw . N + (lo + lw x rc) . f, where rc = R_b ipos,
// acom = ao + al x rc + w x (w x rc), f = m acom, N = I al + w x (I w) (I the world inertia about the com).
//
// Reverse:
//   LOCAL, every body: L_b's cotangents of (w, al, ao, lw, lo) and its frame's rotation cotangent from rc and I.
//   UP (the transposed prefix sums, tree14_up): each body's accumulated cotangents (its own plus its children's) reversed
//   through its recursion step, which hands its parent: wbar, albar, aobar, lwbar, lobar, and the subtree's pose
//   wrench W = (force, torque about O = the root origin).
//   Every q dependence is a frame-attached quantity:
//   - r_b, attached to the parent: a couple r x rbar on the parent;
//   - the world joint vectors sw, swa, swl and rc, I, attached to the body itself: its own couple.
//   A joint's tangent then receives xbar_e = S_e . W_sub(b_e), with S_e its motion about O:
//   - kind 0 (root translation): e_k;
//   - kind 1 (body-frame rotation: root, balls): R_b e_k through x_b;
//   - kind 2 (hinge): R_b axis through x_b;
//   - kind 3 (slide): the translation R_b axis, plus the cotangent of its own offset r_b (rbar), which W_sub does not hold.
//   The reduced bars are q_tan[m] += c_e xbar_e and v[m] += c_e vbar_e, summed per reduced dof in the generated (BiasOff /
//   BiasE) order.
//   Because body-fixed axes ride with their body and the root's translation axes are world-fixed, the balls' non-commuting
//   body-frame increments, the coupling and the free root need no special case.
// Deterministic: fixed ownership (lanes over a level's bodies, over a message's words, or over the expanded dofs), fixed
// summation orders, no atomics.
#include "x14adj_common.h"
#include "scan14.h"
#if defined(D16_BODY_CURVE)
#include "../curve14.h"
#endif

// X14ADJ_PLANT (default off; the gates' planted-bug builds only): 21 drops the body's own joint-vector couple, 22 the coupling
// coefficient in the q reduction, 23 the couple of the parent's offset r
#ifndef X14ADJ_PLANT
#define X14ADJ_PLANT 0
#endif
// Under D16_BODY_SLIDE (the slide gates): 91 drops w_p-bar's Coriolis cotangent 2 sv x ao-bar, 96 a slide's own couple (sv x sv-bar
// + sva x sva-bar + svl x svl-bar), 97 the rbar term of a slide's pose cotangent
// Under D16_BODY_CURVE (the curve gates): 98 drops sc's cotangents (its couple and its parts of qbar and vbar), 99 the f'' part of qbar
// Under D16_BODY_NOFREE_ROOT (the non-free root gates): 95 drops the gravity from a non-free root's ao; 93 (rows14_adj.h)
// takes a contact geom's lever arm about the world origin instead of O = xpos[1]

// X14_HINGE_OR_SLIDE(jt): a joint of one additive coordinate (q += h v, its cotangent added to q's), a hinge, or a slide in a
// slide body. Without D16_BODY_SLIDE it is `jt == 3` with no parentheses, so a build without slides keeps its tokens where the
// bindings use it in place of their `jt == 3` (soft14_engine_ext.cu's hinge_qadr, sensor14_ext.cu's pull-back to q): alone or
// as an operand of &&.
#if defined(D16_BODY_SLIDE)
#define X14_HINGE_OR_SLIDE(jt) ((jt) == 3 || (jt) == 2)
#else
#define X14_HINGE_OR_SLIDE(jt) jt == 3
#endif

namespace d16::x14adj {

// the message / accumulator words: wbar 0, albar 3, aobar 6, lwbar 9, lobar 12, W force 15, W torque about O 18, and the rows'
// chains (rows14): vobar 21 (the origin velocity), wabar 24 and voabar 27 (the twist of a* taken as joint velocities)
constexpr int kMsg = 30;
constexpr int kMW = 0, kMAL = 3, kMAO = 6, kMLW = 9, kMLO = 12, kMF = 15, kMT = 18, kMVO = 21, kMWA = 24, kMVOA = 27;

// D16_T14_DEVLAYOUT (stage A): for a phase B body, in every nvcc pass (and the CPU stand-in), Tree14 holds
// the frames as views into the record's POSE block instead of arrays (k_adj14 reads them in place, 2,968 B less shared memory on the 416) and drops the
// host-only Lb (the launch's host-pass sizeof is then the device's layout). A view is read-only, so a frame writer (tree14_pose: the host build, rew14)
// does not compile under it. Unset for every host build (the CPU engine's included): the arrays and Lb as before.
// D16_X14_ADJ5: the same layout for the 14x's k_adj14, the lever to 5 worlds
// per SM; a compile-time macro that no paper build sets (engine14.load_ext's adj5).
// D16_X14_ADJ_LAYOUT: the same layout in k_adj14's own build for a body of nv <= 64 (adj14.cuh defines it in every nvcc pass before it
// includes these headers, so the CPU engine and every host build keep the arrays), with 16-bit row and contact indices
// (x14adj_common.h, rows14_adj.h): 5 worlds per SM on sm_86 and sm_89 at either contact capacity, where it ran 4.
#if defined(D16_X14_ADJ5) && defined(D16_NV_GT64)
#error "D16_X14_ADJ5 is the 14x's (NV <= 64) k_adj14 residency lever; a phase B body has stage A already"
#endif
#if defined(D16_X14_ADJ_LAYOUT) && (defined(D16_NV_GT64) || !defined(__CUDACC__))
#error "D16_X14_ADJ_LAYOUT is k_adj14's layout for a body of nv <= 64 in an nvcc pass (adj14.cuh defines it)"
#endif
#if (defined(D16_NV_GT64) || defined(D16_X14_ADJ5) || defined(D16_X14_ADJ_LAYOUT)) && defined(__CUDACC__)
#define D16_T14_DEVLAYOUT 1
template <class T, int W> struct T14Frames {   // body b's W words of the record's POSE block (xpos: W 3 from POSE; xquat: W 4 from POSE + 3 NB)
  const T* p;
#if defined(D16_X14_ADJ5) && X14ADJ_PLANT == 81   // (plant 81, the gates' build only: body 10 reads body 9's frame)
  DN_HOST_DEVICE const T* operator[](int b) const { return p + W * (b == 10 ? 9 : b); }
#else
  DN_HOST_DEVICE const T* operator[](int b) const { return p + W * b; }
#endif
};
#endif

template <class T> struct Tree14 {
  T q[NQ], v[NV], a[NV], lam[NV];
#if defined(D16_T14_DEVLAYOUT)
  T14Frames<T, 3> xpos;
  T14Frames<T, 4> xquat;
#else
  T xpos[NB][3], xquat[NB][4];
#endif
  T w[NB][3], al[NB][3], ao[NB][3], lw[NB][3], lo[NB][3];
  T vo[NB][3], wa[NB][3], voa[NB][3];   // the rows' chains: vo_b = vo_p + w_p x r; wa_b = wa_p + swa; voa_b = voa_p + wa_p x r
  T acc[NB][kMsg];   // each body's cotangent words (LOCAL's, the rows', then UP's stages)
  T xb[NE], vb[NE];   // the expanded dofs' tangent and rate cotangents
#if !defined(__CUDA_ARCH__) && !defined(D16_T14_DEVLAYOUT)
  T Lb[NB];           // each body's L_b (the host gates' value check; not in the device build)
#endif
};

template <class T> DN_HOST_DEVICE inline const T* bodyv(const T* V, int b) { return V + MD::O_BODY + 21 * b; }

#if defined(D16_BODY_CURVE)
// the joint of body b at its master's coordinate, on its curve (kernel P's curve_body, the same arithmetic); a line of its coefficient elsewhere
template <class T> DN_HOST_DEVICE inline js::soft::Curve14<T> t14_curve(const Tree14<T>& s, const T* V, int b) {
  const int n = X14T(CurveN)[b];
  const T q = s.q[X14T(Qsrc)[b]];
  if (n > 0) return js::soft::curve14<T>(V + MD::O_CURVE + js::soft::kCurveWords * X14T(CurveOff)[b], n, q);
  const T c = V[MD::O_ECOEF + X14T(J0)[b]];
  return {c * q, c, T(0), T(0)};
}
// sc: the acceleration a curve adds at the master's rate, in the world frame (R: the body's rotation); false for a joint on none
template <class T> DN_HOST_DEVICE inline bool t14_bend(const Tree14<T>& s, const T* V, int b, const T* R, T* sc) {
  if (X14T(CurveN)[b] == 0) return false;
  const T* bv = bodyv(V, b);
  const T v = s.v[X14T(Rsrc)[b]], x = t14_curve<T>(s, V, b).d2 * v * v, ax[3] = {bv[7] * x, bv[8] * x, bv[9] * x};
  mv(R, ax, sc);
  return true;
}
#endif

// the joint's local rotation (composed with the body's fixed rotation; root: unused) and its rates in the body frame (kernel P's
// local_body, with the accelerations and lam beside the velocities), recomputed where needed (DOWN and UP) instead of stored
template <class T>
DN_HOST_DEVICE inline void t14_joint(const Tree14<T>& s, const T* V, int b, T* qrel, T* sl, T* sla, T* sll) {
  using std::sin; using std::cos;
  const int jt = X14T(Jtype)[b];
  const T* bv = bodyv(V, b);
  const int da = X14T(Dadr)[b];
  if (jt == 0) {   // the free root: its frame from qpos in DOWN
    for (int k = 0; k < 3; ++k) { sl[k] = s.v[da + 3 + k]; sla[k] = s.a[da + 3 + k]; sll[k] = s.lam[da + 3 + k]; }
    return;
  }
#if defined(D16_BODY_SLIDE)
  if (jt == 2) {   // a slide: its linear vectors in the same slots (kernel P's SL); no rotation of its own (qrel = bq)
#if defined(D16_BODY_CURVE)
    const int m = X14T(Rsrc)[b];
    const T c = t14_curve<T>(s, V, b).d1, ax[3] = {bv[7], bv[8], bv[9]};
#else
    const int e0 = X14T(J0)[b], m = X14T(Rsrc)[b];
    const T c = V[MD::O_ECOEF + e0], ax[3] = {bv[7], bv[8], bv[9]};
#endif
    for (int k = 0; k < 3; ++k) { sl[k] = ax[k] * (c * s.v[m]); sla[k] = ax[k] * (c * s.a[m]); sll[k] = ax[k] * (c * s.lam[m]); }
    if (qrel)
      for (int k = 0; k < 4; ++k) qrel[k] = bv[3 + k];
    return;
  }
#endif
  if (jt == 3) {
#if defined(D16_BODY_CURVE)
    const int m = X14T(Rsrc)[b];
    const js::soft::Curve14<T> cv = t14_curve<T>(s, V, b);
    const T c = cv.d1, ax[3] = {bv[7], bv[8], bv[9]};
#else
    const int e0 = X14T(J0)[b], m = X14T(Rsrc)[b];
    const T c = V[MD::O_ECOEF + e0], ax[3] = {bv[7], bv[8], bv[9]};
#endif
    for (int k = 0; k < 3; ++k) { sl[k] = ax[k] * (c * s.v[m]); sla[k] = ax[k] * (c * s.a[m]); sll[k] = ax[k] * (c * s.lam[m]); }
    if (qrel) {
#if defined(D16_BODY_CURVE)
      const T half = cv.f * T(0.5), sh = sin(half), ch = cos(half);
#else
      const T half = c * s.q[X14T(Qsrc)[b]] * T(0.5), sh = sin(half), ch = cos(half);
#endif
      const T bq[4] = {bv[3], bv[4], bv[5], bv[6]}, ql[4] = {ch, ax[0] * sh, ax[1] * sh, ax[2] * sh};
      qmul(bq, ql, qrel);
    }
  } else {   // ball
    for (int k = 0; k < 3; ++k) { sl[k] = s.v[da + k]; sla[k] = s.a[da + k]; sll[k] = s.lam[da + k]; }
    if (qrel) {
      const int qa = X14T(Qadr)[b];
      T ql[4] = {s.q[qa], s.q[qa + 1], s.q[qa + 2], s.q[qa + 3]};
      qnorm(ql);
      const T bq[4] = {bv[3], bv[4], bv[5], bv[6]};
      qmul(bq, ql, qrel);
    }
  }
}

#if defined(D16_BODY_SLIDE)
// a slide's displacement c q_m axis in its body frame (kernel P's dsl, the same arithmetic); R_b dl is its part of r_b
template <class T> DN_HOST_DEVICE inline void t14_slide_dl(const Tree14<T>& s, const T* V, int b, T* dl) {
  const T* bv = bodyv(V, b);
#if defined(D16_BODY_CURVE)
  const T d = t14_curve<T>(s, V, b).f;
#else
  const T d = V[MD::O_ECOEF + X14T(J0)[b]] * s.q[X14T(Qsrc)[b]];
#endif
  for (int k = 0; k < 3; ++k) dl[k] = bv[7 + k] * d;
}
#endif

// LOCAL for one body: L_b and its cotangents into acc[b] (initialized here; the children's messages are added in UP)
template <class T> DN_HOST_DEVICE inline void t14_local_bar(Tree14<T>& s, const T* V, int b, bool ne = true) {
  const T* bv = bodyv(V, b);
  const T m = bv[20];
  T R[9], Ri[9], qq[4];
  const T iq[4] = {bv[13], bv[14], bv[15], bv[16]}, ip[3] = {bv[10], bv[11], bv[12]}, d3[3] = {bv[17], bv[18], bv[19]};
  qmat(s.xquat[b], R);
  qmul(s.xquat[b], iq, qq);
  qmat(qq, Ri);
  T rc[3];
  mv(R, ip, rc);
  T I[6];   // Ri diag(d3) Ri' (kernel P's jfn_body)
  I[0] = Ri[0] * Ri[0] * d3[0] + Ri[1] * Ri[1] * d3[1] + Ri[2] * Ri[2] * d3[2];
  I[1] = Ri[3] * Ri[3] * d3[0] + Ri[4] * Ri[4] * d3[1] + Ri[5] * Ri[5] * d3[2];
  I[2] = Ri[6] * Ri[6] * d3[0] + Ri[7] * Ri[7] * d3[1] + Ri[8] * Ri[8] * d3[2];
  I[3] = Ri[0] * Ri[3] * d3[0] + Ri[1] * Ri[4] * d3[1] + Ri[2] * Ri[5] * d3[2];
  I[4] = Ri[0] * Ri[6] * d3[0] + Ri[1] * Ri[7] * d3[1] + Ri[2] * Ri[8] * d3[2];
  I[5] = Ri[3] * Ri[6] * d3[0] + Ri[4] * Ri[7] * d3[1] + Ri[5] * Ri[8] * d3[2];
  const T *w = s.w[b], *al = s.al[b], *ao = s.ao[b], *lw = s.lw[b], *lo = s.lo[b];
  T wr[3], wwr[3], alr[3], acom[3], f[3], Iw[3], Ia[3], wIw[3], N[3], u[3], lr[3];
  crs(w, rc, wr); crs(w, wr, wwr); crs(al, rc, alr);
  for (int k = 0; k < 3; ++k) { acom[k] = ao[k] + alr[k] + wwr[k]; f[k] = m * acom[k]; }
  symv(I, w, Iw); symv(I, al, Ia); crs(w, Iw, wIw);
  for (int k = 0; k < 3; ++k) N[k] = Ia[k] + wIw[k];
  crs(lw, rc, lr);
  for (int k = 0; k < 3; ++k) u[k] = lo[k] + lr[k];
#if !defined(__CUDA_ARCH__) && !defined(D16_T14_DEVLAYOUT)
  s.Lb[b] = dot3(lw, N) + dot3(u, f);
#endif
  // cotangents: fbar = u, Nbar = lw
  T* g = s.acc[b];
  for (int k = 0; k < kMsg; ++k) g[k] = T(0);
  if (!ne) return;   // (the rows' gate: the tree's Newton-Euler term off)
  T rcb[3] = {T(0), T(0), T(0)};
  // u = lo + lw x rc  (ubar = f)
  for (int k = 0; k < 3; ++k) g[kMLO + k] = f[k];
  add_crs(g + kMLW, rc, f);      // lwbar += rc x f
  add_crs(rcb, f, lw);           // rcbar += f x lw
  add3(g + kMLW, N);             // lwbar += N (from lw . N)
  // f = m acom: acombar = m u
  T ab[3] = {m * u[0], m * u[1], m * u[2]};
  add3(g + kMAO, ab);            // aobar += acombar
  add_crs(g + kMAL, rc, ab);     // albar += rc x acombar
  add_crs(rcb, ab, al);          // rcbar += acombar x al
  wwr_bar(w, rc, ab, g + kMW, rcb);
  // N = I al + w x (I w), Nbar = lw
  T t[3];
  symv(I, lw, t); add3(g + kMAL, t);          // albar += I lw
  add_crs(g + kMW, Iw, lw);                   // wbar += (I w) x lw
  T lxw[3]; crs(lw, w, lxw); symv(I, lxw, t); add3(g + kMW, t);   // wbar += I (lw x w)
  // the frame's rotation cotangent (a couple): rc x rcbar, plus I's: Ibar = lw al' + (lw x w) w', A = I Ibar' - Ibar' I,
  // rho += (A23 - A32, A31 - A13, A12 - A21)
  T* tq = g + kMT;
  add_crs(tq, rc, rcb);
  {
    T Ib[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) Ib[3 * i + j] = lw[i] * al[j] + lxw[i] * w[j];
    const T Im[9] = {I[0], I[3], I[4], I[3], I[1], I[5], I[4], I[5], I[2]};
    T A[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        T x = T(0);
        for (int k = 0; k < 3; ++k) x = x + Im[3 * i + k] * Ib[3 * j + k] - Ib[3 * k + i] * Im[3 * k + j];
        A[3 * i + j] = x;
      }
    tq[0] = tq[0] + (A[5] - A[7]); tq[1] = tq[1] + (A[6] - A[2]); tq[2] = tq[2] + (A[1] - A[3]);
  }
}

// The sweep for one world in three phases (the rows' reverse, rows14_vjp, goes between LOCAL and UP), given s.q, s.v, s.a,
// s.lam: DOWN (the poses and every chain), LOCAL (the tree's L_b cotangents into s.acc; ne false: zero, the rows' gate), UP
// (the reverse sweep and the reduction: ADDS the cotangents into qbar (tangent chart) and vbar; s.Lb holds the bodies' L_b)
// DOWN as prefix sums. Given the frames (the device reads the record's POSE block, k_pre14's; the
// host builds compute them by levels below, the same arithmetic as before), every chain is a sum along the root path of a
// per-body increment, in three dependency stages:
//   B: w, lw, wa;
//   C: al (w_p x sw + swa), lo (lw_p x r), vo (w_p x r), voa (wa_p x r);
//   D: ao (al_p x r + w_p x (w_p x r)).
// Each stage runs as kNR in-place Hillis-Steele rounds over the bodies 2..65 (the root, body 1, is the base): read the 2^r-th
// ancestor's partial (all slots first), sync, add, sync. The device holds 2 slots per lane (b = 2 + lane + 32 s), the host 64 in
// order, with the same per-element arithmetic, so the host and device builds agree bitwise. The ancestor table is per lane in
// registers, from the coalesced global gAnc14 [kNR][2][32] the launcher fills (a lane-divergent __constant__ table serializes).
// the frames by levels (the arithmetic of the previous DOWN's pose part): the host builds' frames for the adjoint, and the
// fused env side's frames at q1 on the device (lanes over a level's bodies, a sync per level)
template <class T> DN_HOST_DEVICE inline void tree14_pose(Tree14<T>& s, const T* V, int lane = 0) {
  (void)lane;
#if defined(__CUDA_ARCH__)
  if (lane < 3) s.xpos[0][lane] = T(0);
  if (lane < 4) s.xquat[0][lane] = T(lane == 0 ? 1 : 0);
  __syncwarp();
#else
  s.xpos[0][0] = s.xpos[0][1] = s.xpos[0][2] = T(0); s.xquat[0][0] = T(1); s.xquat[0][1] = s.xquat[0][2] = s.xquat[0][3] = T(0);
#endif
  for (int l = 0; l < NLEV; ++l) {
    const int o0 = X14T(LevOff)[l], o1 = X14T(LevOff)[l + 1];
    X14_FOR(ii, o1 - o0) {
      const int i = o0 + ii;
      const int b = X14T(LevBody)[i], jt = X14T(Jtype)[b], p = X14T(Parent)[b];
      T qb[4];
      if (jt == 0) {
        const int qa = X14T(Qadr)[b];
        for (int k = 0; k < 3; ++k) s.xpos[b][k] = s.q[qa + k];
        for (int k = 0; k < 4; ++k) qb[k] = s.q[qa + 3 + k];
        qnorm(qb);
      } else {
        T qrel[4], sl[3], sla[3], sll[3], Rp[9], r[3];
        t14_joint<T>(s, V, b, qrel, sl, sla, sll);
        const T* bv = bodyv(V, b);
        const T pos[3] = {bv[0], bv[1], bv[2]};
        qmat(s.xquat[p], Rp);
        mv(Rp, pos, r);
#if defined(D16_BODY_SLIDE)
        if (jt == 2) {   // a slide: the frame first, then r = R_p pos + R_b dl (kernel P's down_body)
          T R[9], dl[3], u[3];
          qmul(s.xquat[p], qrel, qb);
          qnorm(qb);
          qmat(qb, R);
          t14_slide_dl<T>(s, V, b, dl);
          mv(R, dl, u);
          for (int k = 0; k < 3; ++k) r[k] = r[k] + u[k];
          for (int k = 0; k < 3; ++k) s.xpos[b][k] = s.xpos[p][k] + r[k];
        } else {
#endif
        for (int k = 0; k < 3; ++k) s.xpos[b][k] = s.xpos[p][k] + r[k];
        qmul(s.xquat[p], qrel, qb);
        qnorm(qb);
#if defined(D16_BODY_SLIDE)
        }
#endif
      }
      for (int k = 0; k < 4; ++k) s.xquat[b][k] = qb[k];
    }
    X14_SYNC();
  }
}
// the chains from the frames: the root's base values on one lane, the increments, the three scan stages
template <class T> DN_HOST_DEVICE inline void tree14_chains(Tree14<T>& s, const T* V, int lane) {
  (void)lane;
  int A[kNR][kNS];
  t14_anc_load<T>(A, lane);
#if defined(__CUDA_ARCH__)
  if (lane == 0)
#endif
  {
#if defined(D16_BODY_NOFREE_ROOT)   // a hinge or ball root: its angular vectors; a slide root: its linear ones (sv, sva, svl)
    const int b = 1;
    T sl[3], sla[3], sll[3], R[9], sw[3], swa[3], swl[3];
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    mv(R, sl, sw); mv(R, sla, swa); mv(R, sll, swl);
    const bool lin = X14T(Jtype)[b] == 2;
    for (int k = 0; k < 3; ++k) {
      const T g = X14ADJ_PLANT == 95 ? T(0) : V[MD::O_GRAVITY + k];
      s.w[b][k] = lin ? T(0) : sw[k]; s.al[b][k] = lin ? T(0) : swa[k]; s.ao[b][k] = lin ? swa[k] - g : -g;
      s.lw[b][k] = lin ? T(0) : swl[k]; s.lo[b][k] = lin ? swl[k] : T(0);
      s.vo[b][k] = lin ? sw[k] : T(0); s.wa[b][k] = lin ? T(0) : swa[k]; s.voa[b][k] = lin ? swa[k] : T(0);
    }
#else
    const int b = 1, da = X14T(Dadr)[b];
    T sl[3], sla[3], sll[3], R[9], sw[3], swa[3], swl[3];
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    mv(R, sl, sw); mv(R, sla, swa); mv(R, sll, swl);
    for (int k = 0; k < 3; ++k) {
      s.w[b][k] = sw[k]; s.al[b][k] = swa[k]; s.ao[b][k] = s.a[da + k] - V[MD::O_GRAVITY + k];
      s.lw[b][k] = swl[k]; s.lo[b][k] = s.lam[da + k];
      s.vo[b][k] = s.v[da + k]; s.wa[b][k] = swa[k]; s.voa[b][k] = s.a[da + k];
    }
#endif
  }
  T rr[kNS][3], sw[kNS][3], swa[kNS][3];
  X14_SLOTS(i, b) {
    const T* bv = bodyv(V, b);
    const T pos[3] = {bv[0], bv[1], bv[2]};
    T sl[3], sla[3], sll[3], R[9], Rp[9], swl[3];
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    qmat(s.xquat[A[0][i]], Rp);   // A[0]: the parent (>= 1 for bodies 2..65)
    mv(Rp, pos, rr[i]);
    mv(R, sl, sw[i]); mv(R, sla, swa[i]); mv(R, sll, swl);
#if defined(D16_BODY_SLIDE)
    if (X14T(Jtype)[b] == 2) {   // a slide: r = R_p pos + R_b dl, formed directly; no angular increment; svl waits in lo for stage C
      T dl[3], u[3];
      t14_slide_dl<T>(s, V, b, dl);
      mv(R, dl, u);
      for (int k = 0; k < 3; ++k) { rr[i][k] = rr[i][k] + u[k]; s.w[b][k] = T(0); s.lw[b][k] = T(0); s.wa[b][k] = T(0); s.lo[b][k] = swl[k]; }
    } else
#endif
    for (int k = 0; k < 3; ++k) { s.w[b][k] = sw[i][k]; s.lw[b][k] = swl[k]; s.wa[b][k] = swa[i][k]; }
  }
  X14_SYNC();
  { T (*const xb[3])[3] = {s.w, s.lw, s.wa}; t14_scan<T, 3>(xb, A, lane); }
  X14_SLOTS(i, b) {
    const int p = A[0][i];
    T ws[3], lr[3], wr[3], war[3];
    crs(s.w[p], sw[i], ws); crs(s.lw[p], rr[i], lr); crs(s.w[p], rr[i], wr); crs(s.wa[p], rr[i], war);
#if defined(D16_BODY_SLIDE)
    if (X14T(Jtype)[b] == 2) {   // a slide: al takes no increment; its linear vectors join lo (svl), vo (sv) and voa (sva)
      for (int k = 0; k < 3; ++k) {
        s.al[b][k] = T(0); s.lo[b][k] = lr[k] + s.lo[b][k]; s.vo[b][k] = wr[k] + sw[i][k]; s.voa[b][k] = war[k] + swa[i][k];
      }
    } else
#endif
    for (int k = 0; k < 3; ++k) { s.al[b][k] = ws[k] + swa[i][k]; s.lo[b][k] = lr[k]; s.vo[b][k] = wr[k]; s.voa[b][k] = war[k]; }
#if defined(D16_BODY_CURVE)
    if (X14T(Jtype)[b] == 3) {   // a hinge on a curve: sc joins al
      T R[9], sc[3];
      qmat(s.xquat[b], R);
      if (t14_bend<T>(s, V, b, R, sc)) add3(s.al[b], sc);
    }
#endif
  }
  X14_SYNC();
  { T (*const xc[4])[3] = {s.al, s.lo, s.vo, s.voa}; t14_scan<T, 4>(xc, A, lane); }
  X14_SLOTS(i, b) {
    const int p = A[0][i];
    T alr[3], wr[3], wwr[3];
    crs(s.al[p], rr[i], alr); crs(s.w[p], rr[i], wr); crs(s.w[p], wr, wwr);
#if defined(D16_BODY_SLIDE)
    if (X14T(Jtype)[b] == 2) {   // a slide: ao adds 2 w_p x sv and sva
      T wsv[3];
      crs(s.w[p], sw[i], wsv);
      for (int k = 0; k < 3; ++k) s.ao[b][k] = alr[k] + wwr[k] + T(2) * wsv[k] + swa[i][k];
    } else
#endif
    for (int k = 0; k < 3; ++k) s.ao[b][k] = alr[k] + wwr[k];
#if defined(D16_BODY_CURVE)
    if (X14T(Jtype)[b] == 2) {   // a slide on a curve: sc joins ao
      T R[9], sc[3];
      qmat(s.xquat[b], R);
      if (t14_bend<T>(s, V, b, R, sc)) add3(s.ao[b], sc);
    }
#endif
  }
  X14_SYNC();
  { T (*const xd[1])[3] = {s.ao}; t14_scan<T, 1>(xd, A, lane); }
}
template <class T> DN_HOST_DEVICE inline void tree14_down(Tree14<T>& s, const T* V, int lane) {
#if !defined(__CUDA_ARCH__) && !defined(D16_T14_DEVLAYOUT)
  tree14_pose(s, V);   // the device reads the record's POSE block instead (k_adj14)
#endif
  tree14_chains(s, V, lane);
}
template <class T> DN_HOST_DEVICE inline void tree14_local(Tree14<T>& s, const T* V, bool ne, int lane) {
  (void)lane;
  X14_FOR(i, NB - 1) t14_local_bar(s, V, i + 1, ne);
  X14_SYNC();
}
#if defined(D16_BODY_UP_SWEEP)   // a phase B body's UP as one fused level sweep
}  // namespace d16::x14adj
#include "sweep14.h"
namespace d16::x14adj {
#endif
// UP as the transpose of DOWN's prefix sums. Each chain's cotangent at b is the subtree sum of the local
// cotangents (LOCAL's, the rows', and the children's increment reverses), by kNR transposed rounds over the bodies 2..65 (gather
// from the 2^r-th descendants, fan-in <= 2 (<= 4 under D16_BODY_FAN4, 8 under D16_BODY_FAN8), rounds kNR - 1 .. 0; the root's totals are its own plus its 3 children's subtree
// sums, on one lane). Stages in reverse order, each: the gather, then each body's increment reverse (its parent's local
// cotangents into a free chain array: ao / lo / vo / voa are dead in UP; its own rbar in registers), then the children gather of
// those into the parents' accumulators:
//   ao  -> the parent's al (r x aobar), w (wwr_bar); rbar += aobar x al_p + wwr's
//   al / lo / vo / voa -> the parent's w (r x vobar + sw x albar), wa (r x voabar), lw (r x lobar); rbar += the three couples
//   w / lw / wa -> the joint vectors' cotangents, the own couple into the own wrench, the rates' cotangents; the couple r x rbar
//   into the parent's wrench
//   the wrench (force, torque about O) -> the joints' tangent projections
template <class T>
DN_HOST_DEVICE inline void tree14_up(Tree14<T>& s, const T* V, T* qbar, T* vbar, int lane, long long* prof = nullptr) {
  (void)lane; (void)prof;
#if defined(D16_BODY_UP_SWEEP)
  t14_up_sweep<T>(s, V, lane);
  X14_MARK(prof, 9);   // (the sweep in mark 9; marks 8, 10, 11, 12 read 0)
#else
#if defined(D16_BODY_FAN8)
  int A[kNR][kNS];
  X14_DW D[kNR][kNS];
#else
  int A[kNR][kNS], D[kNR][kNS];
#endif
  t14_anc_load<T>(A, lane);
  t14_desc_load<T>(D, lane);
  T rr[kNS][3], sw[kNS][3], swa[kNS][3], swl[kNS][3], rbar[kNS][3];
  X14_SLOTS(i, b) {
    // UPSEG setup
    const T* bv = bodyv(V, b);
    const T pos[3] = {bv[0], bv[1], bv[2]};
    T sl[3], sla[3], sll[3], R[9], Rp[9];
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    qmat(s.xquat[A[0][i]], Rp);
    mv(Rp, pos, rr[i]);
    mv(R, sl, sw[i]); mv(R, sla, swa[i]); mv(R, sll, swl[i]);
    for (int k = 0; k < 3; ++k) rbar[i][k] = T(0);
#if defined(D16_BODY_SLIDE)
    if (X14T(Jtype)[b] == 2) {   // a slide: r = R_p pos + R_b dl (tree14_chains); sw, swa, swl hold sv, sva, svl
      T dl[3], u[3];
      t14_slide_dl<T>(s, V, b, dl);
      mv(R, dl, u);
      for (int k = 0; k < 3; ++k) rr[i][k] = rr[i][k] + u[k];
    }
#endif
    // UPSEG end
  }
  X14_MARK(prof, 8);   // (the marks: 8 setup, 9 ao, 10 al / lo / vo / voa, 11 w / lw / wa + the root, 12 the wrench, 13 the reduction)
  // ao
  { const int o[1] = {kMAO}; t14_gather<T, 1, kMsg>(s.acc, o, D, lane); }
  X14_SLOTS(i, b) {
    const int p = A[0][i];
    // UPSEG ao
    const T* ab = s.acc[b] + kMAO;
    T cal[3] = {T(0), T(0), T(0)}, cw[3] = {T(0), T(0), T(0)};
    add_crs(cal, rr[i], ab);           // alpbar += r x aobar
    add_crs(rbar[i], ab, s.al[p]);     // rbar += aobar x alp
    wwr_bar(s.w[p], rr[i], ab, cw, rbar[i]);
#if defined(D16_BODY_SLIDE)
    if (X14T(Jtype)[b] == 2 && X14ADJ_PLANT != 91) {   // a slide's Coriolis term 2 w_p x sv: wpbar += 2 sv x aobar
      T t[3];
      crs(sw[i], ab, t);
      for (int k = 0; k < 3; ++k) cw[k] = cw[k] + T(2) * t[k];
    }
#endif
    for (int k = 0; k < 3; ++k) { s.ao[b][k] = cal[k]; s.lo[b][k] = cw[k]; }
    // UPSEG end
  }
  X14_SYNC();
  t14_kids_add<T, kMsg>(s.acc, kMAL, s.ao, D, lane);
  t14_kids_add<T, kMsg>(s.acc, kMW, s.lo, D, lane);
  X14_SYNC();
  X14_MARK(prof, 9);
  // al, lo, vo, voa
  { const int o[4] = {kMAL, kMLO, kMVO, kMVOA}; t14_gather<T, 4, kMsg>(s.acc, o, D, lane); }
  X14_SLOTS(i, b) {
    const int p = A[0][i];
    const T* g = s.acc[b];
    // UPSEG al
    T cw[3] = {T(0), T(0), T(0)}, cwa[3] = {T(0), T(0), T(0)}, clw[3] = {T(0), T(0), T(0)};
    add_crs(cw, rr[i], g + kMVO);          // wpbar += r x vobar
    add_crs(rbar[i], g + kMVO, s.w[p]);    // rbar += vobar x wp
    add_crs(cwa, rr[i], g + kMVOA);        // wapbar += r x voabar
    add_crs(rbar[i], g + kMVOA, s.wa[p]);  // rbar += voabar x wap
#if defined(D16_BODY_SLIDE)
    if (X14T(Jtype)[b] != 2)   // (a slide adds no w_p x sw to al)
#endif
    add_crs(cw, sw[i], g + kMAL);          // wpbar += sw x albar
    add_crs(clw, rr[i], g + kMLO);         // lwpbar += r x lobar
    add_crs(rbar[i], g + kMLO, s.lw[p]);   // rbar += lobar x lwp
    for (int k = 0; k < 3; ++k) { s.ao[b][k] = cw[k]; s.vo[b][k] = cwa[k]; s.voa[b][k] = clw[k]; }
    // UPSEG end
  }
  X14_SYNC();
  t14_kids_add<T, kMsg>(s.acc, kMW, s.ao, D, lane);
  t14_kids_add<T, kMsg>(s.acc, kMWA, s.vo, D, lane);
  t14_kids_add<T, kMsg>(s.acc, kMLW, s.voa, D, lane);
  X14_SYNC();
  X14_MARK(prof, 10);
  // w, lw, wa: the joint vectors' cotangents, the own couple, the rates; the couple of r into the parent's wrench
  { const int o[3] = {kMW, kMLW, kMWA}; t14_gather<T, 3, kMsg>(s.acc, o, D, lane); }
  X14_SLOTS(i, b) {
    const int p = A[0][i], jt = X14T(Jtype)[b], e0 = X14T(J0)[b];
    T* g = s.acc[b];
    // UPSEG w
    T swb[3], swab[3], swlb[3], Wt[3] = {T(0), T(0), T(0)}, R[9], rv[3], cr[3] = {T(0), T(0), T(0)};
#if defined(D16_BODY_SLIDE)
    if (jt == 2) {   // a slide's linear vectors: svbar = vobar + 2 aobar x wp, svabar = voabar + aobar, svlbar = lobar (the subtree sums)
      T c2[3];
      crs(g + kMAO, s.w[p], c2);
      for (int k = 0; k < 3; ++k) { swb[k] = g[kMVO + k] + T(2) * c2[k]; swab[k] = g[kMVOA + k] + g[kMAO + k]; swlb[k] = g[kMLO + k]; }
    } else {
#endif
    for (int k = 0; k < 3; ++k) { swb[k] = g[kMW + k]; swab[k] = g[kMAL + k] + g[kMWA + k]; swlb[k] = g[kMLW + k]; }
    add_crs(swb, g + kMAL, s.w[p]);   // swbar += albar x wp
#if defined(D16_BODY_SLIDE)
    }
    if (!(jt == 2 && X14ADJ_PLANT == 96))   // the body-attached vectors' own couple (a slide's linear ones as a hinge's angular)
#endif
    if (X14ADJ_PLANT != 21) { add_crs(Wt, sw[i], swb); add_crs(Wt, swa[i], swab); add_crs(Wt, swl[i], swlb); }
    qmat(s.xquat[b], R);
    mtv(R, swb, rv);
#if defined(D16_BODY_SLIDE)
    if (jt == 3 || jt == 2) {   // a hinge's or a slide's rate: along its axis (c at the reduction)
#else
    if (jt == 3) {
#endif
      const T* bv = bodyv(V, b);
      const T ax[3] = {bv[7], bv[8], bv[9]};
      s.vb[e0] = dot3(ax, rv);
#if defined(D16_BODY_CURVE)
      if (X14T(CurveN)[b] > 0) {   // on a curve: f' in the rate's, sc's part of both, the tangent's part of f' (its wrench part below)
        const js::soft::Curve14<T> cv = t14_curve<T>(s, V, b);
        const int m = X14T(Rsrc)[b];
        const T *bb = g + (jt == 2 ? kMAO : kMAL), v = s.v[m], pw = s.vb[e0], on = X14ADJ_PLANT == 98 ? T(0) : T(1);
        T u[3], sc[3];
        mtv(R, bb, u);
        const T pb = on * dot3(ax, u);
        mtv(R, swab, u);
        const T pa = dot3(ax, u);
        mtv(R, swlb, u);
        const T pl = dot3(ax, u);
        s.vb[e0] = cv.d1 * pw + T(2) * cv.d2 * v * pb;
        s.xb[e0] = (X14ADJ_PLANT == 99 ? T(0) : cv.d2 * (v * pw + s.a[m] * pa + s.lam[m] * pl)) + cv.d3 * v * v * pb;
        if (X14ADJ_PLANT != 98 && t14_bend<T>(s, V, b, R, sc)) add_crs(Wt, sc, bb);
      }
#endif
    } else {
      for (int k = 0; k < 3; ++k) s.vb[e0 + k] = rv[k];
    }
    for (int k = 0; k < 3; ++k) g[kMT + k] = g[kMT + k] + Wt[k];
    if (X14ADJ_PLANT != 23) add_crs(cr, rr[i], rbar[i]);   // r is attached to the parent's frame: its couple
    for (int k = 0; k < 3; ++k) s.lo[b][k] = cr[k];
    // UPSEG end
  }
#if defined(__CUDA_ARCH__)
  if (lane == 0)
#endif
  {   // the root: its own and its children's subtree totals (no parent term in al)
    // UPSEG root_w
#if defined(D16_BODY_NOFREE_ROOT)   // a hinge, slide or ball root: the free root's block with the world's zero chains as parent
    const int b = 1, e0 = X14T(J0)[b], jt = X14T(Jtype)[b];
    T sl[3], sla[3], sll[3], R[9], rsw[3], rswa[3], rswl[3], swb[3], swab[3], swlb[3], t1[3], t2[3], Wt[3] = {T(0), T(0), T(0)};
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    mv(R, sl, rsw); mv(R, sla, rswa); mv(R, sll, rswl);
    if (jt == 2) {   // a slide root: svbar = vobar, svabar = voabar + aobar, svlbar = lobar (the totals; w_p = 0, no Coriolis term)
      t14_root_tot<T, kMsg>(s.acc, kMVO, swb);
      t14_root_tot<T, kMsg>(s.acc, kMVOA, t1); t14_root_tot<T, kMsg>(s.acc, kMAO, t2);
      t14_root_tot<T, kMsg>(s.acc, kMLO, swlb);
    } else {   // a hinge or ball root: as the free root's rotation
      t14_root_tot<T, kMsg>(s.acc, kMW, swb);
      t14_root_tot<T, kMsg>(s.acc, kMAL, t1); t14_root_tot<T, kMsg>(s.acc, kMWA, t2);
      t14_root_tot<T, kMsg>(s.acc, kMLW, swlb);
    }
    for (int k = 0; k < 3; ++k) swab[k] = t1[k] + t2[k];
    if (X14ADJ_PLANT != 21) { add_crs(Wt, rsw, swb); add_crs(Wt, rswa, swab); add_crs(Wt, rswl, swlb); }
    T rv[3];
    mtv(R, swb, rv);
    if (jt == 3 || jt == 2) {   // a hinge's or a slide's rate: along its axis (c at the reduction)
      const T* bv = bodyv(V, b);
      const T ax[3] = {bv[7], bv[8], bv[9]};
      s.vb[e0] = dot3(ax, rv);
    } else {
      for (int k = 0; k < 3; ++k) s.vb[e0 + k] = rv[k];
    }
    for (int k = 0; k < 3; ++k) s.acc[b][kMT + k] = s.acc[b][kMT + k] + Wt[k];
#else
    const int b = 1, e0 = X14T(J0)[b];
    T sl[3], sla[3], sll[3], R[9], rsw[3], rswa[3], rswl[3], swb[3], swab[3], swlb[3], t1[3], t2[3], Wt[3] = {T(0), T(0), T(0)};
    t14_joint<T>(s, V, b, nullptr, sl, sla, sll);
    qmat(s.xquat[b], R);
    mv(R, sl, rsw); mv(R, sla, rswa); mv(R, sll, rswl);
    t14_root_tot<T, kMsg>(s.acc, kMW, swb);
    t14_root_tot<T, kMsg>(s.acc, kMAL, t1); t14_root_tot<T, kMsg>(s.acc, kMWA, t2);
    for (int k = 0; k < 3; ++k) swab[k] = t1[k] + t2[k];
    t14_root_tot<T, kMsg>(s.acc, kMLW, swlb);
    if (X14ADJ_PLANT != 21) { add_crs(Wt, rsw, swb); add_crs(Wt, rswa, swab); add_crs(Wt, rswl, swlb); }
    T rv[3], vo[3];
    mtv(R, swb, rv);
    t14_root_tot<T, kMsg>(s.acc, kMVO, vo);
    for (int k = 0; k < 3; ++k) { s.vb[e0 + k] = vo[k]; s.vb[e0 + 3 + k] = rv[k]; s.acc[b][kMT + k] = s.acc[b][kMT + k] + Wt[k]; }
#endif
    // UPSEG end
  }
  X14_SYNC();
  t14_kids_add<T, kMsg>(s.acc, kMT, s.lo, D, lane);
  X14_SYNC();
  X14_MARK(prof, 11);
  // the wrench: the joints' tangent projections
  { const int o[2] = {kMF, kMT}; t14_gather<T, 2, kMsg>(s.acc, o, D, lane); }
  X14_SLOTS(i, b) {
    (void)i;
    const int jt = X14T(Jtype)[b], e0 = X14T(J0)[b];
    const T* g = s.acc[b];
    // UPSEG wrench
    T R[9], xo[3], tb[3];
    qmat(s.xquat[b], R);
    for (int k = 0; k < 3; ++k) xo[k] = s.xpos[b][k] - s.xpos[1][k];
    crs(xo, g + kMF, tb);   // the torque about the joint point x_b: Wt - (x_b - O) x Wf
    for (int k = 0; k < 3; ++k) tb[k] = g[kMT + k] - tb[k];
#if defined(D16_BODY_SLIDE)
    if (jt == 2) {   // a slide: its world axis aw . (the subtree force + rbar, the cotangent of its own offset r = ... + c q aw); rbar
      // stays out of acc[b][kMF], which the ancestors gather (they get the parent's rotation of r through the couple r x rbar)
      const T* bv = bodyv(V, b);
      const T ax[3] = {bv[7], bv[8], bv[9]};
      T aw[3];
      mv(R, ax, aw);
#if defined(D16_BODY_CURVE)
      const T xw = dot3(aw, g + kMF) + (X14ADJ_PLANT == 97 ? T(0) : dot3(aw, rbar[i]));
      s.xb[e0] = X14T(CurveN)[b] > 0 ? s.xb[e0] + t14_curve<T>(s, V, b).d1 * xw : xw;
#else
      s.xb[e0] = dot3(aw, g + kMF) + (X14ADJ_PLANT == 97 ? T(0) : dot3(aw, rbar[i]));
#endif
    } else
#endif
    if (jt == 3) {
      const T* bv = bodyv(V, b);
      const T ax[3] = {bv[7], bv[8], bv[9]};
      T aw[3];
      mv(R, ax, aw);
#if defined(D16_BODY_CURVE)
      const T xw = dot3(aw, tb);
      s.xb[e0] = X14T(CurveN)[b] > 0 ? s.xb[e0] + t14_curve<T>(s, V, b).d1 * xw : xw;
#else
      s.xb[e0] = dot3(aw, tb);
#endif
    } else {
      for (int k = 0; k < 3; ++k) s.xb[e0 + k] = R[k] * tb[0] + R[3 + k] * tb[1] + R[6 + k] * tb[2];
    }
    // UPSEG end
  }
#if defined(__CUDA_ARCH__)
  if (lane == 0)
#endif
  {
    // UPSEG root_wrench
#if defined(D16_BODY_NOFREE_ROOT)   // a slide root: aw . the force (its rbar is 0); a hinge or ball root: its axes . the torque about
    // its joint point x_1 = O
    const int e0 = X14T(J0)[1], jt = X14T(Jtype)[1];
    T R[9], Wf[3], Wt[3];
    qmat(s.xquat[1], R);
    t14_root_tot<T, kMsg>(s.acc, kMF, Wf); t14_root_tot<T, kMsg>(s.acc, kMT, Wt);
    if (jt == 2 || jt == 3) {
      const T* bv = bodyv(V, 1);
      const T ax[3] = {bv[7], bv[8], bv[9]};
      T aw[3];
      mv(R, ax, aw);
      s.xb[e0] = dot3(aw, jt == 2 ? Wf : Wt);
    } else {
      for (int k = 0; k < 3; ++k) s.xb[e0 + k] = R[k] * Wt[0] + R[3 + k] * Wt[1] + R[6 + k] * Wt[2];
    }
#else
    const int e0 = X14T(J0)[1];
    T R[9], Wf[3], Wt[3];
    qmat(s.xquat[1], R);
    t14_root_tot<T, kMsg>(s.acc, kMF, Wf); t14_root_tot<T, kMsg>(s.acc, kMT, Wt);
    for (int k = 0; k < 3; ++k) {
      s.xb[e0 + k] = Wf[k];   // translation: the force
      s.xb[e0 + 3 + k] = R[k] * Wt[0] + R[3 + k] * Wt[1] + R[6 + k] * Wt[2];   // (R e_k) . torque (about O = x_root)
    }
#endif
    // UPSEG end
  }
  X14_SYNC();
  X14_MARK(prof, 12);
#endif
  X14_FOR(d, NV) {   // per reduced dof, its expanded dofs in the generated order
    T sq = T(0), sv = T(0);
    for (int k = X14T(BiasOff)[d]; k < X14T(BiasOff)[d + 1]; ++k) {
      const int e = X14T(BiasE)[k];
      const T c = V[MD::O_ECOEF + e];
      sq = sq + (X14ADJ_PLANT == 22 ? T(1) : c) * s.xb[e];
      sv = sv + c * s.vb[e];
    }
    qbar[d] = qbar[d] + sq;
    vbar[d] = vbar[d] + sv;
  }
  X14_SYNC();
  X14_MARK(prof, 13);
}
// the tree alone (tree14's gate)
template <class T> DN_HOST_DEVICE inline void tree14_vjp(Tree14<T>& s, const T* V, T* qbar, T* vbar, int lane) {
  tree14_down(s, V, lane);
  tree14_local(s, V, true, lane);
  tree14_up(s, V, qbar, vbar, lane);
}

}  // namespace d16::x14adj
