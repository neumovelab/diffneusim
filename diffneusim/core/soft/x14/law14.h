#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++, generalized from the G1's law (core/soft/kin.h, rows.h, step.h) to the 14x tree. See core/soft/NOTICE.md.
// D16 14x: the 14x soft law's CPU f64 reference.
// The tree: the dnmodel fused (66 bodies), a free root, 2 balls, independent hinges and COUPLED hinges whose angle is
// coef * q[master] (linear: the coupling Jacobian is constant). A dof's motion is its (body, coef) list: the dof's own joint
// and every joint it drives. MuJoCo's conventions: qpos [root pos, root quat wxyz, coordinates]; qvel [root v (world, of the
// root origin), root w (body), ...]; a ball's qvel is its child frame's angular velocity.
//   fk          mj_kinematics on the tree (every joint at its body origin)
//   jac         the point Jacobian (3 x nv) and the rotational one of a body, from the dof lists
//   mass        M = sum_b Jp(com)' m Jp + Jr' I_w Jr + diag(armature)  (the world-frame form of kin.h)
//   bias        qfrc_bias = C qvel + g: Newton-Euler at qacc = 0 (gravity as the root's base acceleration)
//   passive     the earlier engine's passive terms the 14x keeps: -D qvel, the toe springs, the hips' ball_rom
//   rows        MuJoCo's limits (every limited hinge, coupled ones on their master: J = +-coef e_m) then contacts
//   substep     the solve (core/soft/newton.h), then Euler with explicit damping (MuscleMimic's integrator)
#include <cassert>
#if defined(D16_ROM_KNEE_REFSAFE)
#include <cstdlib>   // rom_knee14's std::abort
#endif
#include <cmath>
#include <vector>

#include "../step.h"   // newton.h, rows.h (Rows, SoftGeom / SoftPair, geom_pose), kin.h helpers, quat_integrate
#include "collide14.h"   // MuJoCo 3.16's plane-ellipsoid, dispatched beside collide.h's colliders

namespace js::soft::x14 {

constexpr int kWorld = -1, kFree = 0, kBall = 1, kHinge = 3;

struct Body14 {
  int parent, jtype, qadr, dadr;          // a coupled hinge: qadr = dadr = -1, master_* its master's
  int master_qadr, master_dadr;           // -1 unless coupled
  double coef;                            // the coupling's linear coefficient (1 for an own joint)
  double axis[3], pos[3], quat[4], ipos[3], iquat[4], inertia[3], mass, invweight0[2];
};
struct DofEnt { int body; double coef; };
struct Limit14 { int dof, qadr; double coef, range[2], solref[2], solimp[5], margin, diagA; };
struct Spring14 { int dof, qadr; double k, rest; };
#if defined(D16_ROM_KNEE_REFSAFE)   // X14_ROM_KNEE="refsafe": the spring's knee (rom_knee14, set when the law is read)
struct BallRom14 { int qadr, dadr; double lo[3], hi[3], d_lim[3], exp_a, exp_w, beta, knee; };
#else
struct BallRom14 { int qadr, dadr; double lo[3], hi[3], d_lim[3], exp_a, exp_w, beta; };
#endif

struct Model14 {
  int nq = 0, nv = 0;
  std::vector<Body14> bodies;
  std::vector<std::vector<DofEnt>> dofs;  // per dof: the joints it moves, with their coefficients
  std::vector<double> armature, damping;  // per dof
  std::vector<SoftGeom> geoms;
  std::vector<SoftPair> pairs;
  std::vector<Limit14> limits;
  std::vector<Spring14> springs;
  std::vector<BallRom14> roms;
  double gravity[3] = {0, 0, -9.81};
  double timestep = 0.002, impratio = 1, tolerance = 1e-8, ls_tolerance = 0.01;
  int iterations = 4, ls_iterations = 8, nsub = 5;
  std::vector<std::vector<char>> anc;     // anc[b][j]: body j is body b or an ancestor of it (built by finalize)
  void finalize() {
    const int nb = static_cast<int>(bodies.size());
    anc.assign(nb, std::vector<char>(nb, 0));
    for (int b = 0; b < nb; ++b)
      for (int j = b; j >= 0; j = j ? bodies[j].parent : -1) { anc[b][j] = 1; if (j == 0) break; }
  }
};

// a hinge's angle: its own coordinate, or coef * its master's
template <class S> inline S hinge_angle(const Body14& b, const S* qpos) {
  return b.master_qadr >= 0 ? S(b.coef) * qpos[b.master_qadr] : qpos[b.qadr];
}

template <class S> void fk(const Model14& m, const S* qpos, std::vector<BodyState<S>>& X) {
  const int nb = static_cast<int>(m.bodies.size());
  X.assign(nb, BodyState<S>{});
  for (int k = 0; k < 3; ++k) { X[0].xpos[k] = S(0); X[0].xipos[k] = S(0); }
  X[0].xquat[0] = S(1); X[0].xquat[1] = X[0].xquat[2] = X[0].xquat[3] = S(0);
  quat_to_mat(X[0].xquat, X[0].xmat);
  for (int k = 0; k < 9; ++k) X[0].ximat[k] = X[0].xmat[k];
  for (int b = 1; b < nb; ++b) {
    const Body14& bd = m.bodies[b];
    BodyState<S>& x = X[b];
    if (bd.jtype == kFree) {
      for (int k = 0; k < 3; ++k) x.xpos[k] = qpos[bd.qadr + k];
      for (int k = 0; k < 4; ++k) x.xquat[k] = qpos[bd.qadr + 3 + k];
      quat_normalize(x.xquat);
    } else {
      const BodyState<S>& p = X[bd.parent];
      S t[3];
      mat_vec(p.xmat, bd.pos, t);
      for (int k = 0; k < 3; ++k) x.xpos[k] = p.xpos[k] + t[k];
      S bq[4] = {S(bd.quat[0]), S(bd.quat[1]), S(bd.quat[2]), S(bd.quat[3])};
      quat_mul(p.xquat, bq, x.xquat);
      S ql[4], tmp[4];
      if (bd.jtype == kHinge) {
        using std::sin; using std::cos;
        const S half = hinge_angle(bd, qpos) * S(0.5), sh = sin(half);
        ql[0] = cos(half); ql[1] = S(bd.axis[0]) * sh; ql[2] = S(bd.axis[1]) * sh; ql[3] = S(bd.axis[2]) * sh;
      } else {
        assert(bd.jtype == kBall && "fk: free, ball or hinge");
        for (int k = 0; k < 4; ++k) ql[k] = qpos[bd.qadr + k];
        quat_normalize(ql);
      }
      quat_mul(x.xquat, ql, tmp);
      for (int k = 0; k < 4; ++k) x.xquat[k] = tmp[k];
      quat_normalize(x.xquat);
    }
    quat_to_mat(x.xquat, x.xmat);
    S t[3];
    mat_vec(x.xmat, bd.ipos, t);
    for (int k = 0; k < 3; ++k) x.xipos[k] = x.xpos[k] + t[k];
    S iq[4] = {S(bd.iquat[0]), S(bd.iquat[1]), S(bd.iquat[2]), S(bd.iquat[3])}, q2[4];
    quat_mul(x.xquat, iq, q2);
    quat_to_mat(q2, x.ximat);
  }
}

// rows.h's collide_all with the 14x's dispatch (collide14: plane-ellipsoid beside collide.h's colliders); otherwise the same
// (pair order, then collider slot order; kept iff dist < margin; mjMINMU on the friction)
template <class S>
void collide_all14(const SoftGeom* geoms, int ng, const SoftPair* pairs, int np, const BodyState<S>* X, double foot_friction,
                   std::vector<SoftContact<S>>& out) {
  std::vector<GeomPose<S>> gp(ng);
  for (int g = 0; g < ng; ++g) gp[g] = geom_pose(X[geoms[g].body], geoms[g]);
  out.clear();
  for (int i = 0; i < np; ++i) {
    const SoftPair& pr = pairs[i];
    const SoftGeom &a = geoms[pr.g1], &b = geoms[pr.g2];
    PreContact<S> pc[4];
    const int n = collide14(pc, pr.margin + pr.gap, a.type, gp[pr.g1], a.size, b.type, gp[pr.g2], b.size);
    for (int k = 0; k < n; ++k) {
      if (!(pc[k].dist < pr.margin)) continue;
      SoftContact<S> c;
      c.pair = i; c.slot = pc[k].slot; c.condim = pr.condim; c.dist = pc[k].dist; c.pos = pc[k].pos;
      make_frame(pc[k].normal, pc[k].tangent, c.frame);
      const double f0 = (pr.foot >= 0 && foot_friction >= 0) ? foot_friction : pr.friction[0];
      c.mu = smax(1e-5, f0);
      for (int j = 0; j < 2; ++j) c.solref[j] = pr.solref[j];
      for (int j = 0; j < 5; ++j) c.solimp[j] = pr.solimp[j];
      c.includemargin = pr.margin;
      out.push_back(c);
    }
  }
}

// one joint's world motion for dof entry e of dof d: angular w (3) and, when translational, the unit translation
template <class S> inline void dof_motion(const Model14& m, const std::vector<BodyState<S>>& X, int d, const DofEnt& e, S* w,
                                          bool* trans) {
  const Body14& bd = m.bodies[e.body];
  const BodyState<S>& x = X[e.body];
  *trans = false;
  if (bd.jtype == kFree) {
    const int k = d - bd.dadr;
    if (k < 3) { *trans = true; for (int i = 0; i < 3; ++i) w[i] = S(i == k ? 1.0 : 0.0); return; }   // world axis k
    for (int i = 0; i < 3; ++i) w[i] = x.xmat[3 * i + (k - 3)];                                       // body axis k - 3
  } else if (bd.jtype == kBall) {
    const int k = d - bd.dadr;
    for (int i = 0; i < 3; ++i) w[i] = x.xmat[3 * i + k];
  } else {
    S a[3];
    mat_vec(x.xmat, bd.axis, a);
    for (int i = 0; i < 3; ++i) w[i] = S(e.coef) * a[i];
  }
}

// jp (3 x nv) of point p on body b, jr (3 x nv) of body b (null to skip)
template <class S> void jac(const Model14& m, const std::vector<BodyState<S>>& X, int b, const S* p, S* jp, S* jr) {
  const int nv = m.nv;
  for (int k = 0; k < 3 * nv; ++k) { jp[k] = S(0); if (jr) jr[k] = S(0); }
  if (b <= 0) return;
  for (int d = 0; d < nv; ++d)
    for (const DofEnt& e : m.dofs[d]) {
      if (!m.anc[b][e.body]) continue;
      S w[3];
      bool tr;
      dof_motion(m, X, d, e, w, &tr);
      if (tr) { for (int i = 0; i < 3; ++i) jp[i * nv + d] = jp[i * nv + d] + w[i]; continue; }
      const S* o = X[e.body].xpos;   // every joint sits at its body's origin
      const S r[3] = {p[0] - o[0], p[1] - o[1], p[2] - o[2]};
      S c[3];
      cross3(w, r, c);
      for (int i = 0; i < 3; ++i) {
        jp[i * nv + d] = jp[i * nv + d] + c[i];
        if (jr) jr[i * nv + d] = jr[i * nv + d] + w[i];
      }
    }
}

// the world inertia about the COM: ximat diag(inertia) ximat'
template <class S> inline void inertia_world(const Body14& bd, const BodyState<S>& x, S* I) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      S s = S(0);
      for (int k = 0; k < 3; ++k) s = s + x.ximat[3 * i + k] * S(bd.inertia[k]) * x.ximat[3 * j + k];
      I[3 * i + j] = s;
    }
}

template <class S> void mass(const Model14& m, const std::vector<BodyState<S>>& X, std::vector<S>& M) {
  const int nb = static_cast<int>(m.bodies.size()), nv = m.nv;
  M.assign(static_cast<size_t>(nv) * nv, S(0));
  std::vector<S> jp(3 * nv), jr(3 * nv);
  for (int b = 1; b < nb; ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.mass == 0) continue;
    jac(m, X, b, X[b].xipos, jp.data(), jr.data());
    S I[9];
    inertia_world(bd, X[b], I);
    for (int i = 0; i < nv; ++i)
      for (int j = 0; j < nv; ++j) {
        S s = S(0);
        for (int k = 0; k < 3; ++k) s = s + S(bd.mass) * jp[k * nv + i] * jp[k * nv + j];
        for (int k = 0; k < 3; ++k)
          for (int l = 0; l < 3; ++l) s = s + jr[k * nv + i] * I[3 * k + l] * jr[l * nv + j];
        M[static_cast<size_t>(i) * nv + j] = M[static_cast<size_t>(i) * nv + j] + s;
      }
  }
  for (int i = 0; i < nv; ++i) M[static_cast<size_t>(i) * nv + i] = M[static_cast<size_t>(i) * nv + i] + S(m.armature[i]);
}

// qfrc_bias: per body the angular velocity w, the origin's velocity, and at qacc = 0 the angular acceleration al and the origin's
// acceleration ao (the root's base acceleration -gravity), then f = m a_com, n = I al + w x I w, mapped by Jp(com)' f + Jr' n
template <class S> void bias(const Model14& m, const std::vector<BodyState<S>>& X, const S* qvel, std::vector<S>& out) {
  const int nb = static_cast<int>(m.bodies.size()), nv = m.nv;
  std::vector<S> w(3 * nb, S(0)), vo(3 * nb, S(0)), al(3 * nb, S(0)), ao(3 * nb, S(0));
  for (int k = 0; k < 3; ++k) ao[k] = S(-m.gravity[k]);
  for (int b = 1; b < nb; ++b) {
    const Body14& bd = m.bodies[b];
    const int p = bd.parent;
    S s[3] = {S(0), S(0), S(0)};   // the joint's own angular velocity (world)
    if (bd.jtype == kFree) {
      S wl[3] = {qvel[bd.dadr + 3], qvel[bd.dadr + 4], qvel[bd.dadr + 5]};
      mat_vec(X[b].xmat, wl, s);
    } else if (bd.jtype == kBall) {
      S wl[3] = {qvel[bd.dadr], qvel[bd.dadr + 1], qvel[bd.dadr + 2]};
      mat_vec(X[b].xmat, wl, s);
    } else {
      S a[3];
      mat_vec(X[b].xmat, bd.axis, a);
      const S rate = bd.master_dadr >= 0 ? S(bd.coef) * qvel[bd.master_dadr] : qvel[bd.dadr];
      for (int i = 0; i < 3; ++i) s[i] = a[i] * rate;
    }
    const S* wp = &w[3 * p];
    S ws[3];
    cross3(wp, s, ws);
    for (int i = 0; i < 3; ++i) { w[3 * b + i] = wp[i] + s[i]; al[3 * b + i] = al[3 * p + i] + ws[i]; }
    if (bd.jtype == kFree) {
      for (int i = 0; i < 3; ++i) { vo[3 * b + i] = qvel[bd.dadr + i]; ao[3 * b + i] = ao[3 * p + i]; }
    } else {
      const S r[3] = {X[b].xpos[0] - X[p].xpos[0], X[b].xpos[1] - X[p].xpos[1], X[b].xpos[2] - X[p].xpos[2]};
      S wr[3], wwr[3], alr[3];
      cross3(wp, r, wr);
      cross3(wp, wr, wwr);
      cross3(&al[3 * p], r, alr);
      for (int i = 0; i < 3; ++i) { vo[3 * b + i] = vo[3 * p + i] + wr[i]; ao[3 * b + i] = ao[3 * p + i] + alr[i] + wwr[i]; }
    }
  }
  out.assign(nv, S(0));
  std::vector<S> jp(3 * nv), jr(3 * nv);
  for (int b = 1; b < nb; ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.mass == 0) continue;
    const S rc[3] = {X[b].xipos[0] - X[b].xpos[0], X[b].xipos[1] - X[b].xpos[1], X[b].xipos[2] - X[b].xpos[2]};
    S wr[3], wwr[3], alr[3];
    cross3(&w[3 * b], rc, wr);
    cross3(&w[3 * b], wr, wwr);
    cross3(&al[3 * b], rc, alr);
    S f[3], I[9], Iw[3], Ia[3], wIw[3];
    for (int i = 0; i < 3; ++i) f[i] = S(bd.mass) * (ao[3 * b + i] + alr[i] + wwr[i]);
    inertia_world(bd, X[b], I);
    mat_vec(I, &w[3 * b], Iw);
    mat_vec(I, &al[3 * b], Ia);
    cross3(&w[3 * b], Iw, wIw);
    jac(m, X, b, X[b].xipos, jp.data(), jr.data());
    for (int d = 0; d < nv; ++d) {
      S s = S(0);
      for (int i = 0; i < 3; ++i) s = s + jp[i * nv + d] * f[i] + jr[i * nv + d] * (Ia[i] + wIw[i]);
      out[d] = out[d] + s;
    }
  }
}

// the previous DiffNeuSim engine's ball_rom (its ball limit and passive force): intrinsic Z-X'-Y'' angles of the
// ball's local rotation, an exponential spring past each bound, a damper gated by srelu', mapped back by E' (theta_dot = E w)
#if defined(D16_ROM_KNEE_REFSAFE)
// X14_ROM_KNEE="refsafe" (kp14.cuh's limexp and rom_knee): linear past the knee x / w = min(12, ln(w / (4 a iw h^2))) in place of 12,
// iw the ball body's rotational invweight0, h the timestep: the spring's explicit step at omega h = 1/2 (MuJoCo's refsafe bound)
inline double rom_knee14(const Model14& m, const BallRom14& r) {
  int body = -1;
  for (size_t b = 1; b < m.bodies.size(); ++b)
    if (m.bodies[b].jtype == kBall && m.bodies[b].dadr == r.dadr) body = static_cast<int>(b);
  if (body <= 0) std::abort();   // a ball_rom without its ball body: the law file is broken
  const double k = std::log(r.exp_w / (4.0 * r.exp_a * m.bodies[body].invweight0[1] * m.timestep * m.timestep));
  return k < 12.0 ? k : 12.0;
}
template <class S> inline S limexp(S x, double a, double w, double xc) {
  const S u = x / S(w);
  using std::exp;
  if (u <= S(xc)) return S(a) * exp(u);
  return S(a) * S(std::exp(xc)) * (S(1) + (u - S(xc)));
}
#else
template <class S> inline S limexp(S x, double a, double w) {
  const double xc = 12;
  const S u = x / S(w);
  using std::exp;
  if (u <= S(xc)) return S(a) * exp(u);
  return S(a) * S(std::exp(xc)) * (S(1) + (u - S(xc)));
}
#endif
template <class S> inline S srelu_d(S x, double b) { using std::sqrt; return S(0.5) * (S(1) + x / sqrt(x * x + S(b * b))); }

template <class S> void ball_rom_force(const BallRom14& r, const S* qpos, const S* qvel, S* tau) {
  using std::atan2; using std::sqrt; using std::sin; using std::cos;
  S q[4] = {qpos[r.qadr], qpos[r.qadr + 1], qpos[r.qadr + 2], qpos[r.qadr + 3]};
  quat_normalize(q);
  const S w = q[0], x = q[1], y = q[2], z = q[3];
  const S R01 = S(2) * (x * y - w * z), R11 = S(1) - S(2) * (x * x + z * z), R20 = S(2) * (x * z - w * y);
  const S R21 = S(2) * (y * z + w * x), R22 = S(1) - S(2) * (x * x + y * y);
  const S th[3] = {atan2(-R01, R11), atan2(R21, sqrt(R01 * R01 + R11 * R11)), atan2(-R20, R22)};   // flexion, adduction, rotation
  const S sa = sin(th[1]), ca = cos(th[1]), sr = sin(th[2]), cr = cos(th[2]);
  const S E[9] = {-sr / ca, S(0), cr / ca, cr, S(0), sr, sa * sr / ca, S(1), -sa * cr / ca};
  const S om[3] = {qvel[r.dadr], qvel[r.dadr + 1], qvel[r.dadr + 2]};
  S sk[3];
  for (int k = 0; k < 3; ++k) {
    const S thd = E[3 * k] * om[0] + E[3 * k + 1] * om[1] + E[3 * k + 2] * om[2];
    const S dlo = S(r.lo[k]) - th[k], dhi = th[k] - S(r.hi[k]);
#if defined(D16_ROM_KNEE_REFSAFE)
    const S spring = limexp(dlo, r.exp_a, r.exp_w, r.knee) - limexp(dhi, r.exp_a, r.exp_w, r.knee);
#else
    const S spring = limexp(dlo, r.exp_a, r.exp_w) - limexp(dhi, r.exp_a, r.exp_w);
#endif
    const S eng = srelu_d(dlo, r.beta) + srelu_d(dhi, r.beta);
    sk[k] = spring - S(r.d_lim[k]) * thd * eng;
  }
  for (int i = 0; i < 3; ++i) tau[r.dadr + i] = tau[r.dadr + i] + E[i] * sk[0] + E[3 + i] * sk[1] + E[6 + i] * sk[2];
}

// qfrc_passive: -D qvel (explicit), the toe springs -k (q - rest), the hips' ball_rom
template <class S> void passive(const Model14& m, const S* qpos, const S* qvel, std::vector<S>& out) {
  out.assign(m.nv, S(0));
  for (int i = 0; i < m.nv; ++i) out[i] = -S(m.damping[i]) * qvel[i];
  for (const Spring14& s : m.springs) out[s.dof] = out[s.dof] - S(s.k) * (qpos[s.qadr] - S(s.rest));
  for (const BallRom14& r : m.roms) ball_rom_force(r, qpos, qvel, out.data());
}

// the rows (rows.h's make_rows with the 14x's limits and Jacobians; the same impedance, R, D and aref passes)
template <class S>
void make_rows(const Model14& m, const std::vector<BodyState<S>>& X, const std::vector<SoftContact<S>>& con, const S* qpos,
               const S* qvel, Rows<S>& rows) {
  const int nv = m.nv;
  rows.clear(nv);
  for (int j = 0; j < static_cast<int>(m.limits.size()); ++j) {   // limits in joint order, the lower side then the upper
    const Limit14& L = m.limits[j];
    for (int side = -1; side <= 1; side += 2) {
      const S q = S(L.coef) * qpos[L.qadr];
      const S dist = side < 0 ? q - S(L.range[0]) : S(L.range[1]) - q;
      if (!(dist < L.margin)) continue;
      S* J = rows.add(kRowLimit, j, dist, L.margin, L.diagA);
      J[L.dof] = S(side < 0 ? L.coef : -L.coef);
      const SolParam sp = sol_param(L.solref, L.solimp, m.timestep);
      const KB kb = stiffness_damping(sp, false);
      rows.K[rows.n - 1] = kb.K; rows.B[rows.n - 1] = kb.B;
    }
  }
  std::vector<S> jp1(3 * nv), jp2(3 * nv), jc(3 * nv);
  for (size_t c = 0; c < con.size(); ++c) {
    const SoftContact<S>& ct = con[c];
    const SoftPair& pr = m.pairs[ct.pair];
    const int b1 = m.geoms[pr.g1].body, b2 = m.geoms[pr.g2].body;
    const S p[3] = {ct.pos.x, ct.pos.y, ct.pos.z};
    jac(m, X, b2, p, jp2.data(), static_cast<S*>(nullptr));
    jac(m, X, b1, p, jp1.data(), static_cast<S*>(nullptr));
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < nv; ++i) {
        const S dx = jp2[i] - jp1[i], dy = jp2[nv + i] - jp1[nv + i], dz = jp2[2 * nv + i] - jp1[2 * nv + i];
        jc[d * nv + i] = ct.frame[d].x * dx + ct.frame[d].y * dy + ct.frame[d].z * dz;
      }
    const double tran = m.bodies[b1].invweight0[0] + m.bodies[b2].invweight0[0];
    const SolParam sp = sol_param(ct.solref, ct.solimp, m.timestep);
    const KB kb = stiffness_damping(sp, false);
    if (ct.condim == 1) {
      S* J = rows.add(kRowFrictionless, static_cast<int>(c), ct.dist, ct.includemargin, tran);
      for (int i = 0; i < nv; ++i) J[i] = jc[i];
      rows.K[rows.n - 1] = kb.K; rows.B[rows.n - 1] = kb.B;
    } else {
      assert(ct.condim == 3 && "the 14x law: condim 1 or 3");
      for (int k = 1; k < 3; ++k)
        for (int s = 0; s < 2; ++s) {
          S* J = rows.add(kRowPyramidal, static_cast<int>(c), ct.dist, ct.includemargin, tran + ct.mu * ct.mu * tran);
          const S sg = S(s == 0 ? ct.mu : -ct.mu);
          for (int i = 0; i < nv; ++i) J[i] = jc[i] + sg * jc[k * nv + i];
          rows.K[rows.n - 1] = kb.K; rows.B[rows.n - 1] = kb.B;
        }
    }
  }
  for (int r = 0; r < rows.n; ++r) {
    const bool lim = rows.type[r] == kRowLimit;
    const SolParam sp = lim ? sol_param(m.limits[rows.id[r]].solref, m.limits[rows.id[r]].solimp, m.timestep)
                            : sol_param(con[rows.id[r]].solref, con[rows.id[r]].solimp, m.timestep);
    rows.imp[r] = impedance(sp.imp, rows.pos[r], rows.margin[r]);
    rows.R[r] = regularizer(rows.imp[r], rows.diagA[r]);
  }
  for (int r = 0; r < rows.n;) {
    if (rows.type[r] == kRowPyramidal) {
      const S Rpy = pyramid_regularizer(rows.R[r], con[rows.id[r]].mu, m.impratio);
      for (int j = 0; j < 4; ++j) rows.R[r + j] = Rpy;
      r += 4;
    } else {
      ++r;
    }
  }
  for (int r = 0; r < rows.n; ++r) {
    rows.D[r] = S(1) / rows.R[r];
    S vel = S(0);
    const S* J = rows.J.data() + static_cast<size_t>(r) * nv;
    for (int i = 0; i < nv; ++i) vel = vel + J[i] * qvel[i];
    rows.aref[r] = reference_accel(KB{rows.K[r], rows.B[r]}, rows.imp[r], vel, rows.pos[r], rows.margin[r]);
  }
}

// the smooth half of a substep: frames, M, qfrc_bias, qfrc_passive, qfrc_smooth = passive + tau_ext - bias, qacc_smooth
struct Smooth14 {
  std::vector<BodyState<double>> X;
  std::vector<double> M, bias, passive, qfrc_smooth, qacc_smooth;
};
inline void smooth(const Model14& m, const double* qpos, const double* qvel, const double* tau_ext, Smooth14& o) {
  fk(m, qpos, o.X);
  mass(m, o.X, o.M);
  bias(m, o.X, qvel, o.bias);
  passive(m, qpos, qvel, o.passive);
  const int nv = m.nv;
  o.qfrc_smooth.assign(nv, 0.0);
  for (int i = 0; i < nv; ++i) o.qfrc_smooth[i] = o.passive[i] + (tau_ext ? tau_ext[i] : 0.0) - o.bias[i];
  std::vector<double> L(o.M);
  o.qacc_smooth.assign(nv, 0.0);
  newton::chol_factor(L.data(), nv, kMinVal);
  newton::chol_solve(L.data(), o.qacc_smooth.data(), o.qfrc_smooth.data(), nv);
}

struct Stats14 { int ncon = 0, nefc = 0, nlim = 0, niter = 0; bool warm_used = false, ran_out = false; };

// one substep in place on (qpos, qvel, warm) with the external generalized force tau_ext [nv] (the muscle stage's; null: 0).
// foot_friction < 0: the exported values. Euler with explicit damping (mjDSBL_EULERDAMP): qvel += h qacc; positions from the
// new qvel (the root and the balls by mju_quatIntegrate in their local frames); warm = qacc.
inline Stats14 substep(const Model14& m, double* qpos, double* qvel, double* warm, const double* tau_ext, double foot_friction,
                       Smooth14* keep = nullptr, Rows<double>* keep_rows = nullptr) {
  Smooth14 sm;
  smooth(m, qpos, qvel, tau_ext, sm);
  std::vector<SoftContact<double>> con;
  collide_all14(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()), sm.X.data(),
                foot_friction, con);
  Rows<double> rows;
  make_rows(m, sm.X, con, qpos, qvel, rows);
  newton::Problem pr;
  pr.nv = m.nv; pr.nefc = rows.n; pr.M = sm.M.data(); pr.qfrc_smooth = sm.qfrc_smooth.data();
  pr.qacc_smooth = sm.qacc_smooth.data(); pr.J = rows.J.data(); pr.aref = rows.aref.data(); pr.D = rows.D.data();
  pr.iterations = m.iterations; pr.ls_iterations = m.ls_iterations; pr.tolerance = m.tolerance; pr.ls_tolerance = m.ls_tolerance;
  const newton::Result res = newton::solve(pr, warm);
  Stats14 st;
  st.ncon = static_cast<int>(con.size()); st.nefc = rows.n; st.niter = res.niter; st.warm_used = res.warm_used;
  st.ran_out = res.ran_out;
  for (int r = 0; r < rows.n; ++r) st.nlim += rows.type[r] == kRowLimit;
  const double h = m.timestep;
  for (int i = 0; i < m.nv; ++i) qvel[i] += h * res.qacc[i];
  for (size_t b = 1; b < m.bodies.size(); ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.jtype == kFree) {
      for (int k = 0; k < 3; ++k) qpos[bd.qadr + k] += h * qvel[bd.dadr + k];
      quat_integrate(qpos + bd.qadr + 3, qvel + bd.dadr + 3, h);
    } else if (bd.jtype == kBall) {
      quat_integrate(qpos + bd.qadr, qvel + bd.dadr, h);
    } else if (bd.master_dadr < 0) {
      qpos[bd.qadr] += h * qvel[bd.dadr];
    }
  }
  for (int i = 0; i < m.nv; ++i) warm[i] = res.qacc[i];
  if (keep) *keep = std::move(sm);
  if (keep_rows) *keep_rows = std::move(rows);
  return st;
}

}  // namespace js::soft::x14
