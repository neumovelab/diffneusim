#pragma once
// D16 14x adjoint, one substep's reverse:
// Euler with explicit damping (MuscleMimic's integrator): v' = v + h a*, q' = integrate(q, v', h) (the root's translation and every
// hinge q' = q + h v'; the root's rotation and each ball's by mju_quatIntegrate, quat' = quat (x) Exp(h w'), body frame), with a*
// at the soft law's optimality condition R(q, v, tau; a*) = M a* + bias - passive - tau + sum_QUADRATIC J' D (J a* - aref) = 0.
// Given the cotangents of (q' in its tangent chart, v', a* as an output), returns those of (q in its tangent chart, v, tau):
//   1. positions: the rotations' q_bar <- Exp(phi) q'_bar and v'_bar += h Jr(phi)' q'_bar (the G1 shell's root step at each of the three
//      quaternion charts), the rest v'_bar += h q'_bar;
//   2. velocities: v_bar = v'_bar, a*_bar = h v'_bar (+ the a* output's own cotangent);
//   3. the IFT: lam = H^-1 a*_bar with H = L_H L_H' (the record's factor at a*'s zones);
//   4. theta: (q, v)_bar -= d/d(q, v) [lam' (M a* + bias) + F_rows(lam)] (tree14 and rows14 run with -lam: both are linear in
//      lam), (q, v)_bar += d/d(q, v) [lam' passive] (passive14), tau_bar = lam.
// The host build solves with L_H by substitution; the device build will use chol_rn's solve_fwd / solve_bwd (own Tag).
#include "x14adj_common.h"
#include "tree14_adj.h"
#include "rows14_adj.h"
#include "passive14_adj.h"

namespace d16::x14adj {


template <class T> struct Shell14 {
  Tree14<T> t;
  Rows14<T> r;
  T y[NV], lam[NV];
  int flags;
};

#if defined(D16_BODY_NOFREE_ROOT)   // a hinge, slide or ball root: the rotation charts are the balls' (a ball root among them)
static_assert(MD::NBALL >= 0 && MD::NBALL <= 31, "one lane per ball");
constexpr int kS14Charts = MD::NBALL;
// the rotation charts: dof address of each ball
template <class T> DN_HOST_DEVICE inline void s14_chart(int k, int* da) {
  *da = X14T(BallD)[k];
}
DN_HOST_DEVICE inline bool s14_rot_dof(int d) {
  for (int b = 0; b < MD::NBALL; ++b) {
    const int da = X14T(BallD)[b];
    if (d >= da && d < da + 3) return true;
  }
  return false;
}
#elif defined(D16_BODY_BALLS)
static_assert(MD::NBALL >= 0 && MD::NBALL <= 31, "one lane per ball plus the root");
// the rotation charts: dof address of the free root's rotation and of each ball
template <class T> DN_HOST_DEVICE inline void s14_chart(int k, int* da) {
  *da = k == 0 ? 3 : X14T(BallD)[k - 1];
}
DN_HOST_DEVICE inline bool s14_rot_dof(int d) {
  if (d >= 3 && d < 6) return true;
  for (int b = 0; b < MD::NBALL; ++b) {
    const int da = X14T(BallD)[b];
    if (d >= da && d < da + 3) return true;
  }
  return false;
}
#else
// the rotation charts: (qpos address, dof address) of the free root's rotation and of each ball
template <class T> DN_HOST_DEVICE inline void s14_chart(int k, int* da) {
  *da = k == 0 ? 3 : X14T(RomDadr)[k - 1];
}
#endif

// 1. and 2.: qb (in: q'_bar, out: q_bar's chart part), vb (in: v'_bar, out: v_bar), ab (out: a*_bar = h v'_bar + ab_in)
template <class T>
DN_HOST_DEVICE inline void shell14_kinematics(const T* v, const T* a, T h, T* qb, T* vb, T* ab, const T* ab_in, int lane) {
  (void)lane;
  using std::sqrt; using std::sin; using std::cos;
  // the hinges and the root's translation: q' = q + h v'  (the rotation charts' dofs are handled below)
  X14_FOR(d, NV) {
#if defined(D16_BODY_BALLS)
    const bool rot = s14_rot_dof(d);
#else
    const bool rot = (d >= 3 && d < 6) || (d >= X14T(RomDadr)[0] && d < X14T(RomDadr)[0] + 3) ||
                     (d >= X14T(RomDadr)[1] && d < X14T(RomDadr)[1] + 3);
#endif
    if (!rot) vb[d] = vb[d] + h * qb[d];
  }
#if defined(D16_BODY_NOFREE_ROOT)
  X14_FOR(k, kS14Charts) {   // a lane per rotation chart: q' = q (x) Exp(phi), phi = h w', w' = v + h a* (body frame)
#elif defined(D16_BODY_BALLS)
  X14_FOR(k, 1 + MD::NBALL) {   // a lane per rotation chart: q' = q (x) Exp(phi), phi = h w', w' = v + h a* (body frame)
#else
  X14_FOR(k, 1 + MD::NROM) {   // a lane per rotation chart: q' = q (x) Exp(phi), phi = h w', w' = v + h a* (body frame)
#endif
    int da;
    s14_chart<T>(k, &da);
    T phi[3], t2 = T(0);
    for (int i = 0; i < 3; ++i) { phi[i] = h * (v[da + i] + h * a[da + i]); t2 = t2 + phi[i] * phi[i]; }
    const T th = sqrt(t2);
    T c1, c2, d1, d2;   // Exp = I + c1 K + c2 K^2 ; Jr = I - d1 K + d2 K^2 (K = [phi]x)
    if (th < T(1e-8)) { c1 = T(1); c2 = T(0.5); d1 = T(0.5); d2 = T(1) / T(6); }
    else {
      const T sn = sin(th), cs = cos(th);
      c1 = sn / th; c2 = (T(1) - cs) / t2; d1 = (T(1) - cs) / t2; d2 = (th - sn) / (t2 * th);
    }
    const T g[3] = {qb[da], qb[da + 1], qb[da + 2]};
    T Kg[3], KKg[3];
    crs(phi, g, Kg); crs(phi, Kg, KKg);
    for (int i = 0; i < 3; ++i) {
      qb[da + i] = (X14ADJ_PLANT == 41 && k > 0) ? g[i] : g[i] + c1 * Kg[i] + c2 * KKg[i];   // (41: planted, the balls' transport)
      vb[da + i] = vb[da + i] + h * (g[i] + d1 * Kg[i] + d2 * KKg[i]);
    }
  }
  X14_SYNC();
  X14_FOR(d, NV) ab[d] = h * vb[d] + (ab_in ? ab_in[d] : T(0));
  X14_SYNC();
}

// 3. on the host: lam = (L L')^-1 ab with L packed lower (TRI, true diagonal)
template <class T> inline void shell14_solve_host(const T* L, const T* ab, T* y, T* lam) {
  for (int i = 0; i < NV; ++i) {
    T s = ab[i];
    for (int j = 0; j < i; ++j) s = s - L[i * (i + 1) / 2 + j] * y[j];
    y[i] = s / L[i * (i + 1) / 2 + i];
  }
  for (int i = NV - 1; i >= 0; --i) {
    T s = y[i];
    for (int j = i + 1; j < NV; ++j) s = s - L[j * (j + 1) / 2 + i] * lam[j];
    lam[i] = s / L[i * (i + 1) / 2 + i];
  }
}

// 4. theta, given lam in s.lam: the tree, the rows and the passive terms into qb / vb; tau_bar = lam. The state (q, v, a*) and the
// decisions (the contacts, nlim from the record, the zones) are the substep's.
template <class T>
DN_HOST_DEVICE inline void shell14_theta(Shell14<T>& s, const T* V, const T* q, const T* v, const T* a, int ncon,
                                               const D16_IDX_T* con_pair, const D16_IDX_T* con_slot, int nlim, const unsigned* zone, T* qb, T* vb,
                                               T* taub, int lane, long long* prof = nullptr, const unsigned* limmask = nullptr
#if defined(D16_X14_OBJ)   // the objects build: the objects' context (obj14_adj.h), their contacts routed through the rows' reverse, whose
                           // scratch is ocol (rows14_vjp)
                                               , ObjAdj<T>* oc = nullptr, const double* opk = nullptr, double* ocol = nullptr
#endif
                                               ) {
  (void)lane; (void)prof;
  X14_FOR(i, NQ) s.t.q[i] = q[i];
  X14_FOR(i, NV) { s.t.v[i] = v[i]; s.t.a[i] = a[i]; s.t.lam[i] = -s.lam[i]; }
  X14_SYNC();
  X14_MARK(prof, 0);
  tree14_down(s.t, V, lane);
  X14_MARK(prof, 1);
  tree14_local(s.t, V, true, lane);
  X14_MARK(prof, 2);
#if defined(D16_X14_OBJ)
  rows14_vjp(s.t, s.r, V, ncon, con_pair, con_slot, nlim, zone, qb, vb, lane, limmask, oc, opk, ocol);
#else
  rows14_vjp(s.t, s.r, V, ncon, con_pair, con_slot, nlim, zone, qb, vb, lane, limmask);
#endif
  X14_MARK(prof, 3);
  tree14_up(s.t, V, qb, vb, lane, prof);
  X14_MARK(prof, 4);
  // passive14_vjp across lanes: the damping per dof, then the springs and the ball_roms on one lane each (disjoint
  // dofs); per element the same operations in the same order as passive14_vjp's serial loops
  X14_FOR(d, NV) vb[d] = vb[d] - V[MD::O_DAMP + d] * s.lam[d];
  X14_SYNC();
  X14_FOR(k, MD::NSPRING + MD::NROM) {
    if (k < MD::NSPRING) {
      const int d = X14T(SpDof)[k];
      qb[d] = qb[d] - V[MD::O_SPRING + 2 * k] * s.lam[d];
    } else {
      ball_rom14_vjp<T>(V, k - MD::NSPRING, q, v, s.lam, qb, vb);
    }
  }
  X14_SYNC();
#if defined(D16_BODY_HINGE_EXP)   // after the springs (a hinge may carry one too), one hinge spring per dof: passive14_vjp's order
  X14_FOR(k, MD::NHX) hinge_exp14_vjp<T>(V, k, q, s.lam, qb);
  X14_SYNC();
#endif
  X14_MARK(prof, 5);
  X14_FOR(d, NV) taub[d] = s.lam[d];
  X14_SYNC();
  s.flags = s.r.flags;
}

}  // namespace d16::x14adj
