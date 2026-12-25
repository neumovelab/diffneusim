#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++, generalized from the G1's law (core/soft/kin.h, rows.h, step.h) to the 14x tree. See core/soft/NOTICE.md.
// D16 14x: the 14x soft law's CPU f64 reference.
// The tree: the dnmodel fused (66 bodies), a free root, 2 balls, independent hinges and COUPLED hinges whose angle is
// coef * q[master] (linear: the coupling Jacobian is constant), and slides (a translation of the body along its axis, MuJoCo's
// slide joint: the body keeps its parent's rotation composed with its fixed one). A coupled hinge or slide may follow a curve f of its
// master's coordinate instead of a line (curve14.h): it is at f(q), moves at f'(q) v and has the extra acceleration f''(q) v^2. A dof's
// motion is its (body, coef) list: the dof's own joint and every joint it drives. MuJoCo's conventions: qpos [root pos, root quat wxyz, coordinates]; qvel [root v (world, of
// the root origin), root w (body), ...]; a ball's qvel is its child frame's angular velocity.
//   fk          mj_kinematics on the tree (every joint at its body origin)
//   jac         the point Jacobian (3 x nv) and the rotational one of a body, from the dof lists
//   mass        M = sum_b Jp(com)' m Jp + Jr' I_w Jr + diag(armature)  (the world-frame form of kin.h)
//   bias        qfrc_bias = C qvel + g: Newton-Euler at qacc = 0 (gravity as the root's base acceleration)
//   passive     the earlier engine's passive terms the 14x keeps: -D qvel, the toe springs, the hips' ball_rom
//   rows        MuJoCo's limits (every limited hinge, coupled ones on their master: J = +-coef e_m) then contacts
//   substep     the solve (core/soft/newton.h), then Euler with explicit damping (MuscleMimic's integrator)
#include <algorithm>
#include <cassert>
#if defined(D16_ROM_KNEE_REFSAFE)
#include <cstdlib>   // rom_knee14's std::abort
#endif
#include <cmath>
#include <vector>

#include "../curve14.h"   // a coupled joint's curve
#include "../step.h"   // newton.h, rows.h (Rows, SoftGeom / SoftPair, geom_pose), kin.h helpers, quat_integrate
#include "collide14.h"   // MuJoCo 3.16's plane-ellipsoid, dispatched beside collide.h's colliders
#include "touch14.h"     // the impact phase's first touch (impact_phase)
#include "impact_merge14.h"   // the impact phase drops dependent contacts of a round (impact_phase)

namespace js::soft::x14 {

constexpr int kWorld = -1, kFree = 0, kBall = 1, kSlide = 2, kHinge = 3;   // MuJoCo's mjtJoint values

struct Body14 {
  int parent, jtype, qadr, dadr;          // a coupled joint: qadr = dadr = -1, master_* its master's
  int master_qadr, master_dadr;           // -1 unless coupled
  double coef;                            // the coupling's linear coefficient (1 for an own joint)
  double axis[3], pos[3], quat[4], ipos[3], iquat[4], inertia[3], mass, invweight0[2];
  std::vector<double> curve;              // a coupled joint's curve of its master's coordinate (curve14.h's rows; coef 1); empty: the line
  int curve_rows() const { return static_cast<int>(curve.size()) / kCurveWords; }
};
struct DofEnt { int body; double coef; };
struct Limit14 { int dof, qadr; double coef, range[2], solref[2], solimp[5], margin, diagA; };
struct Spring14 { int dof, qadr; double k, rest; };
#if defined(D16_ROM_KNEE_REFSAFE)   // X14_ROM_KNEE="refsafe": the spring's knee (rom_knee14, set when the law is read)
struct BallRom14 { int qadr, dadr; double lo[3], hi[3], d_lim[3], exp_a, exp_w, beta, knee; };
#else
struct BallRom14 { int qadr, dadr; double lo[3], hi[3], d_lim[3], exp_a, exp_w, beta; };
#endif
// a hinge's exponential spring (the law's passive.hinge_exp): two terms -sg a limexp(sg (q - th), a, w, knee), knee set when the law is
// read (exp_knee14, from the dof's invweight0 iw and the timestep)
struct HingeExp14 { int dof, qadr; double sg[2], a[2], w[2], th[2], iw, knee[2]; };

// A free object (docs/free-objects.md): a free body beside the tree, its frame at its centre of mass on its principal axes, so
// its mass matrix is diag(m, m, m, I) and constant. Its 7 coordinates and 6 dofs follow the body's (qadr >= nq, dadr >= nv): the
// position, the quaternion wxyz; the origin's linear velocity (world), the angular velocity (its own frame), MuJoCo's free joint.
constexpr int kObjSphere = 2, kObjBox = 6;   // mjGEOM_SPHERE, mjGEOM_BOX: the object's one geom
// An object pair's parameters (diffneusim.objects: the model file's object_pairs entry): MuJoCo's pair fields (condim 1 or 3,
// friction[0] for both tangents, solref, solimp, margin, gap; the elliptic cone's solreffriction) and its law: soft (MuJoCo's soft
// contact) or impact (an impact phase first: a contact closing faster than impact[0] gets one exact Coulomb impulse with restitution
// impact[1] and friction impact[2] and leaves that substep's soft solve; then the soft law on the elliptic cone).
constexpr int kLawSoft = 0, kLawImpact = 1, kConePyramidal = 0, kConeElliptic = 1;
struct ObjPair14 {
  int law = kLawSoft, cone = kConePyramidal, condim = 3;
  double friction = 1.0, solref[2] = {0.02, 1.0}, solreffriction[2] = {0.0, 0.0}, solimp[5] = {0.9, 0.95, 0.001, 0.5, 2.0};
  double margin = 0.0, gap = 0.0;
  double impact[3] = {0.0, 0.0, 0.0};   // the impact law: the approach speed above which a contact gets the impulse, restitution, friction
  // a floor pair's rolling resistance (0: none): -decel v_h / sqrt(|v_h|^2 + eps^2) and the spin's n x a / R, the centre at most height up
  int roll_on = 0;
  double roll_decel = 0.0, roll_height = 0.0, roll_eps = 0.0;
};
struct Object14 {
  int qadr, dadr, gtype;
  double mass, inertia[3], size[3];
  int floor = -1;                // its floor pair (Model14::obj_pairs), -1: none
  std::vector<int> body_geoms;   // the body geoms it may touch (its object-body pairs)
  std::vector<int> body_pair;    // each one's pair (Model14::obj_pairs)
  // its air forces (the model's fluid block; the medium's density Model14::density): drag -1/2 rho cd A |v| v while |v| > vmin; the
  // spin's lift 1/2 rho A c |v|^2 (w x v) / |w x v|, c = min(r |w| / |v|, cmax), the centre above hmin; the angular acceleration -k w
  int drag_on = 0, lift_on = 0;
  double drag_cd = 0.0, drag_area = 0.0, drag_vmin = 0.0, lift_area = 0.0, lift_radius = 0.0, lift_cmax = 0.0, lift_hmin = 0.0;
  double ang_damp = 0.0;
};
struct ObjObj14 { int a, b, pair; };   // a pair of objects (a < b; the contact's normal from a to b)

struct Model14 {
  int nq = 0, nv = 0;                     // the body's; the objects' coordinates and dofs follow (nq_all, nv_all)
  std::vector<Object14> objects;
  std::vector<ObjPair14> obj_pairs;       // the objects' pair parameter sets
  std::vector<ObjObj14> obj_obj;          // the pairs of objects
  int floor_geom = -1;                    // the plane the objects stand on (s14_objects sets it: the law's first plane geom)
  double density = 0.0;                   // the medium's (the model's option block): the objects' air forces
  double touch_gap = kTouchGap;           // the impact phase's first-touch group tolerance (touch14.h; s14_set_touch_gap moves it for a sensitivity check)
  double impact_merge_tol = kImpactMergeTol;   // the impact law: the Schur fraction below which a dependent contact of a round is dropped (impact_merge14.h; 0: none;
                                               // s14_set_impact_merge_tol sets it at run time)
  bool impact_reposition = true;          // the impact law: the positions moved onto the event-driven path after the impacts (s14_set_reposition: off for a test)
  int nq_all() const { return nq + 7 * static_cast<int>(objects.size()); }
  int nv_all() const { return nv + 6 * static_cast<int>(objects.size()); }
  std::vector<Body14> bodies;
  std::vector<std::vector<DofEnt>> dofs;  // per dof: the joints it moves, with their coefficients
  std::vector<double> armature, damping;  // per dof
  std::vector<SoftGeom> geoms;
  std::vector<SoftPair> pairs;
  std::vector<Limit14> limits;
  std::vector<Spring14> springs;
  std::vector<BallRom14> roms;
  std::vector<HingeExp14> hinges;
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

// a body's pose, and its joint's rate and curvature over the coordinate it follows: f' and f'' of a curve, 1 and 0 for every other joint
// (a coupling's constant coef is the DofEnt's and Body14's)
template <class S> struct Pose14 : BodyState<S> { S rate, bend; };

// a hinge's angle (a slide's displacement) without a curve: its own coordinate, or coef * its master's
template <class S> inline S hinge_angle(const Body14& b, const S* qpos) {
  return b.master_qadr >= 0 ? S(b.coef) * qpos[b.master_qadr] : qpos[b.qadr];
}

template <class S> void fk(const Model14& m, const S* qpos, std::vector<Pose14<S>>& X) {
  const int nb = static_cast<int>(m.bodies.size());
  X.assign(nb, Pose14<S>{});
  for (int b = 0; b < nb; ++b) { X[b].rate = S(1); X[b].bend = S(0); }
  for (int k = 0; k < 3; ++k) { X[0].xpos[k] = S(0); X[0].xipos[k] = S(0); }
  X[0].xquat[0] = S(1); X[0].xquat[1] = X[0].xquat[2] = X[0].xquat[3] = S(0);
  quat_to_mat(X[0].xquat, X[0].xmat);
  for (int k = 0; k < 9; ++k) X[0].ximat[k] = X[0].xmat[k];
  for (int b = 1; b < nb; ++b) {
    const Body14& bd = m.bodies[b];
    Pose14<S>& x = X[b];
    S at = S(0);   // a hinge's angle, a slide's displacement
    if (bd.curve_rows() > 0) {
      const Curve14<S> c = curve14(bd.curve.data(), bd.curve_rows(), qpos[bd.master_qadr]);
      at = c.f; x.rate = c.d1; x.bend = c.d2;
    } else if (bd.jtype == kHinge || bd.jtype == kSlide) {
      at = hinge_angle(bd, qpos);
    }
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
      if (bd.jtype == kSlide) {   // no rotation of its own: the frame first, then the origin moved by c q along the world axis R axis
        quat_normalize(x.xquat);
        quat_to_mat(x.xquat, x.xmat);
        S u[3];
        mat_vec(x.xmat, bd.axis, u);
        for (int k = 0; k < 3; ++k) x.xpos[k] = x.xpos[k] + at * u[k];
      } else {
        S ql[4], tmp[4];
        if (bd.jtype == kHinge) {
          using std::sin; using std::cos;
          const S half = at * S(0.5), sh = sin(half);
          ql[0] = cos(half); ql[1] = S(bd.axis[0]) * sh; ql[2] = S(bd.axis[1]) * sh; ql[3] = S(bd.axis[2]) * sh;
        } else {
          assert(bd.jtype == kBall && "fk: free, ball, slide or hinge");
          for (int k = 0; k < 4; ++k) ql[k] = qpos[bd.qadr + k];
          quat_normalize(ql);
        }
        quat_mul(x.xquat, ql, tmp);
        for (int k = 0; k < 4; ++k) x.xquat[k] = tmp[k];
        quat_normalize(x.xquat);
      }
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
void collide_all14(const SoftGeom* geoms, int ng, const SoftPair* pairs, int np, const Pose14<S>* X, double foot_friction,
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

// one joint's world motion for dof entry e of dof d: angular w (3) and, when translational, the unit translation (a curve's: f' times it)
template <class S> inline void dof_motion(const Model14& m, const std::vector<Pose14<S>>& X, int d, const DofEnt& e, S* w,
                                          bool* trans) {
  const Body14& bd = m.bodies[e.body];
  const Pose14<S>& x = X[e.body];
  *trans = false;
  if (bd.jtype == kFree) {
    const int k = d - bd.dadr;
    if (k < 3) { *trans = true; for (int i = 0; i < 3; ++i) w[i] = S(i == k ? 1.0 : 0.0); return; }   // world axis k
    for (int i = 0; i < 3; ++i) w[i] = x.xmat[3 * i + (k - 3)];                                       // body axis k - 3
  } else if (bd.jtype == kBall) {
    const int k = d - bd.dadr;
    for (int i = 0; i < 3; ++i) w[i] = x.xmat[3 * i + k];
  } else if (bd.jtype == kSlide) {   // a translation along the world axis R axis (coef c: the body moves c per unit of the dof)
    S a[3];
    mat_vec(x.xmat, bd.axis, a);
    *trans = true;
    for (int i = 0; i < 3; ++i) w[i] = S(e.coef) * x.rate * a[i];
  } else {
    assert(bd.jtype == kHinge && "dof_motion: free, ball, slide or hinge");
    S a[3];
    mat_vec(x.xmat, bd.axis, a);
    for (int i = 0; i < 3; ++i) w[i] = S(e.coef) * x.rate * a[i];
  }
}

// jp (3 x nv) of point p on body b, jr (3 x nv) of body b (null to skip)
template <class S> void jac(const Model14& m, const std::vector<Pose14<S>>& X, int b, const S* p, S* jp, S* jr) {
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

template <class S> void mass(const Model14& m, const std::vector<Pose14<S>>& X, std::vector<S>& M) {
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
// acceleration ao (the root's base acceleration -gravity), then f = m a_com, n = I al + w x I w, mapped by Jp(com)' f + Jr' n.
// A slide adds no rotation; its origin moves at sv = c qdot R axis relative to the parent's frame, which adds sv to the origin's
// velocity and the Coriolis term 2 w_p x sv to its acceleration (r, the offset from the parent's origin, includes the displacement).
// A joint on a curve also has the acceleration f'' qdot^2 along its axis: a hinge's in al, a slide's in ao
template <class S> void bias(const Model14& m, const std::vector<Pose14<S>>& X, const S* qvel, std::vector<S>& out) {
  const int nb = static_cast<int>(m.bodies.size()), nv = m.nv;
  std::vector<S> w(3 * nb, S(0)), vo(3 * nb, S(0)), al(3 * nb, S(0)), ao(3 * nb, S(0));
  for (int k = 0; k < 3; ++k) ao[k] = S(-m.gravity[k]);
  for (int b = 1; b < nb; ++b) {
    const Body14& bd = m.bodies[b];
    const int p = bd.parent;
    S s[3] = {S(0), S(0), S(0)};   // the joint's own angular velocity (world)
    S sv[3] = {S(0), S(0), S(0)};  // a slide's own linear velocity (world)
    S sc[3] = {S(0), S(0), S(0)};  // a curve's own acceleration at qacc = 0 (world)
    if (bd.jtype == kFree) {
      S wl[3] = {qvel[bd.dadr + 3], qvel[bd.dadr + 4], qvel[bd.dadr + 5]};
      mat_vec(X[b].xmat, wl, s);
    } else if (bd.jtype == kBall) {
      S wl[3] = {qvel[bd.dadr], qvel[bd.dadr + 1], qvel[bd.dadr + 2]};
      mat_vec(X[b].xmat, wl, s);
    } else if (bd.jtype == kSlide) {
      S a[3];
      mat_vec(X[b].xmat, bd.axis, a);
      const S rate = bd.master_dadr >= 0 ? S(bd.coef) * X[b].rate * qvel[bd.master_dadr] : qvel[bd.dadr];
      for (int i = 0; i < 3; ++i) sv[i] = a[i] * rate;
      if (bd.curve_rows() > 0)
        for (int i = 0; i < 3; ++i) sc[i] = a[i] * (X[b].bend * qvel[bd.master_dadr] * qvel[bd.master_dadr]);
    } else {
      assert(bd.jtype == kHinge && "bias: free, ball, slide or hinge");
      S a[3];
      mat_vec(X[b].xmat, bd.axis, a);
      const S rate = bd.master_dadr >= 0 ? S(bd.coef) * X[b].rate * qvel[bd.master_dadr] : qvel[bd.dadr];
      for (int i = 0; i < 3; ++i) s[i] = a[i] * rate;
      if (bd.curve_rows() > 0)
        for (int i = 0; i < 3; ++i) sc[i] = a[i] * (X[b].bend * qvel[bd.master_dadr] * qvel[bd.master_dadr]);
    }
    const S* wp = &w[3 * p];
    S ws[3];
    cross3(wp, s, ws);
    for (int i = 0; i < 3; ++i) { w[3 * b + i] = wp[i] + s[i]; al[3 * b + i] = al[3 * p + i] + ws[i]; }
    if (bd.jtype == kHinge && bd.curve_rows() > 0)
      for (int i = 0; i < 3; ++i) al[3 * b + i] = al[3 * b + i] + sc[i];
    if (bd.jtype == kFree) {
      for (int i = 0; i < 3; ++i) { vo[3 * b + i] = qvel[bd.dadr + i]; ao[3 * b + i] = ao[3 * p + i]; }
    } else if (bd.jtype == kSlide) {
      const S r[3] = {X[b].xpos[0] - X[p].xpos[0], X[b].xpos[1] - X[p].xpos[1], X[b].xpos[2] - X[p].xpos[2]};
      S wr[3], wwr[3], alr[3], wsv[3];
      cross3(wp, r, wr);
      cross3(wp, wr, wwr);
      cross3(&al[3 * p], r, alr);
      cross3(wp, sv, wsv);
      for (int i = 0; i < 3; ++i) {
        vo[3 * b + i] = vo[3 * p + i] + wr[i] + sv[i];
        ao[3 * b + i] = ao[3 * p + i] + alr[i] + wwr[i] + S(2) * wsv[i];
      }
      if (bd.curve_rows() > 0)
        for (int i = 0; i < 3; ++i) ao[3 * b + i] = ao[3 * b + i] + sc[i];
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
// the refsafe knee of a spring a exp(x / w) on a dof of inverse inertia iw at timestep h: linear past x / w = min(12, ln(w / (4 a iw
// h^2))), where the spring's explicit step reaches omega h = 1/2 (MuJoCo's refsafe bound). The hinges' exponential springs always
// take it; a ball_rom under X14_ROM_KNEE="refsafe", with iw its ball body's rotational invweight0
inline double exp_knee14(double a, double w, double iw, double h) {
  const double k = std::log(w / (4.0 * a * iw * h * h));
  return k < 12.0 ? k : 12.0;
}
template <class S> inline S limexp(S x, double a, double w, double xc) {
  const S u = x / S(w);
  using std::exp;
  if (u <= S(xc)) return S(a) * exp(u);
  return S(a) * S(std::exp(xc)) * (S(1) + (u - S(xc)));
}
#if defined(D16_ROM_KNEE_REFSAFE)
inline double rom_knee14(const Model14& m, const BallRom14& r) {
  int body = -1;
  for (size_t b = 1; b < m.bodies.size(); ++b)
    if (m.bodies[b].jtype == kBall && m.bodies[b].dadr == r.dadr) body = static_cast<int>(b);
  if (body <= 0) std::abort();   // a ball_rom without its ball body: the law file is broken
  return exp_knee14(r.exp_a, r.exp_w, m.bodies[body].invweight0[1], m.timestep);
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

// a hinge's exponential spring: the ball_rom's spring per angle (limexp, a restoring exponential per side) with each term's own a, w
// and bound on the hinge's angle; -sg a limexp(sg (q - th)): sg = +1 pushes q down past th, sg = -1 up
template <class S> S hinge_exp_force(const HingeExp14& x, const S* qpos) {
  const S q = qpos[x.qadr];
  S f = S(0);
  for (int t = 0; t < 2; ++t) f = f - S(x.sg[t]) * limexp(S(x.sg[t]) * (q - S(x.th[t])), x.a[t], x.w[t], x.knee[t]);
  return f;
}

// qfrc_passive: -D qvel (explicit), the toe springs -k (q - rest), the hips' ball_rom, the hinges' exponential springs
template <class S> void passive(const Model14& m, const S* qpos, const S* qvel, std::vector<S>& out) {
  out.assign(m.nv, S(0));
  for (int i = 0; i < m.nv; ++i) out[i] = -S(m.damping[i]) * qvel[i];
  for (const Spring14& s : m.springs) out[s.dof] = out[s.dof] - S(s.k) * (qpos[s.qadr] - S(s.rest));
  for (const BallRom14& r : m.roms) ball_rom_force(r, qpos, qvel, out.data());
  for (const HingeExp14& x : m.hinges) out[x.dof] = out[x.dof] + hinge_exp_force(x, qpos);
}

// the rows (rows.h's make_rows with the 14x's limits and Jacobians; the same impedance, R, D and aref passes)
template <class S>
void make_rows(const Model14& m, const std::vector<Pose14<S>>& X, const std::vector<SoftContact<S>>& con, const S* qpos,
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
  std::vector<Pose14<double>> X;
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
// dv (optional, [nv]): a velocity change that enters at the integration (qvel += dv + h qacc), after every force and row of the
// substep took the substep's start velocity: the impact impulse on the body (impact_phase). Null: the substep as it always was
inline Stats14 substep(const Model14& m, double* qpos, double* qvel, double* warm, const double* tau_ext, double foot_friction,
                       Smooth14* keep = nullptr, Rows<double>* keep_rows = nullptr, const double* dv = nullptr) {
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
  if (dv) for (int i = 0; i < m.nv; ++i) qvel[i] = (qvel[i] + dv[i]) + h * res.qacc[i];
  else for (int i = 0; i < m.nv; ++i) qvel[i] += h * res.qacc[i];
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

// One object's floor rows (docs/free-objects.md): a sphere against the floor plane (collide.h plane_sphere, MuJoCo's
// mjraw_PlaneSphere, the plane geom 1), then make_rows' formulas for the pair: condim 1 or 3 (four pyramid edges), diagA = the
// object's invweight0 (1 / m: a free body whose frame is its centre of mass) plus the world's 0, impedance, R, the pyramidal pass,
// D, aref. The Jacobian of a point p of the object, in its 6 dofs: d p / d (v, w) = [I, (R e_k) x (p - x)] (w in its own frame).
// Returns the contacts found (0 or 1).
// KB of an elliptic contact's friction rows (mj_makeImpedance :1935-1943): K = 0, B from solreffriction if it is set, else solref's
inline KB friction_kb(const ObjPair14& pr, const double* solimp, double timestep) {
  const double* ref = (pr.solreffriction[0] != 0.0 || pr.solreffriction[1] != 0.0) ? pr.solreffriction : pr.solref;
  return stiffness_damping(sol_param(ref, solimp, timestep), true);
}

// an elliptic contact's R (mj_makeImpedance :2002-2026): R[1] = R[0] / impratio, R[2] = R[1] f0^2 / f1^2 (f0 = f1 here); returns
// the regularized cone's mu, friction[0] sqrt(R[1] / R[0]). R holds the three rows' (1 - imp) diagA / imp on entry.
inline double elliptic_R(double* R, double fric, double impratio) {
  R[1] = R[0] / std::max(kMinVal, impratio);
  const double mu = fric * std::sqrt(R[1] / R[0]);
  R[2] = R[1] * fric * fric / (fric * fric);
  return mu;
}

inline int object_floor_rows(const Model14& m, const Object14& o, const double* q, const double* v, Rows<double>& rows,
                             std::vector<SoftContact<double>>& con, std::vector<double>* cone_mu = nullptr) {
  rows.clear(6);
  con.clear();
  if (cone_mu) cone_mu->clear();
  if (o.floor < 0 || m.floor_geom < 0 || o.gtype != kObjSphere) return 0;   // no floor pair, or a box, whose contacts are not implemented
  const ObjPair14& pr = m.obj_pairs[o.floor];
  const SoftGeom& g = m.geoms[m.floor_geom];
  double Rp[9];
  const double gq[4] = {g.quat[0], g.quat[1], g.quat[2], g.quat[3]};
  quat_to_mat(gq, Rp);
  const V3<double> pos1{g.pos[0], g.pos[1], g.pos[2]}, z1{Rp[2], Rp[5], Rp[8]}, c{q[0], q[1], q[2]};
  PreContact<double> pc[1];
  if (!plane_sphere<double, double>(pc, pr.margin, pos1, z1, c, o.size[0], 0) || !(pc[0].dist < pr.margin)) return 0;   // kept iff dist < margin (collide_all14)
  SoftContact<double> ct{};
  ct.pair = -1; ct.slot = 0; ct.condim = pr.condim; ct.dist = pc[0].dist; ct.pos = pc[0].pos;
  make_frame(pc[0].normal, pc[0].tangent, ct.frame);
  ct.mu = std::max(pr.friction, 1e-5);   // mjMINMU
  for (int k = 0; k < 2; ++k) ct.solref[k] = pr.solref[k];
  for (int k = 0; k < 5; ++k) ct.solimp[k] = pr.solimp[k];
  ct.includemargin = pr.margin - pr.gap;
  con.push_back(ct);
  double Ro[9];
  const double oq[4] = {q[3], q[4], q[5], q[6]};
  double qn[4] = {oq[0], oq[1], oq[2], oq[3]};
  quat_normalize(qn);
  quat_to_mat(qn, Ro);
  const double r[3] = {ct.pos.x - q[0], ct.pos.y - q[1], ct.pos.z - q[2]};
  double Jp[3][6] = {};   // the point's world velocity per dof
  for (int a = 0; a < 3; ++a) Jp[a][a] = 1.0;
  for (int k = 0; k < 3; ++k) {
    const double e[3] = {Ro[k], Ro[3 + k], Ro[6 + k]};   // the object's k-th axis in the world
    const double cr[3] = {e[1] * r[2] - e[2] * r[1], e[2] * r[0] - e[0] * r[2], e[0] * r[1] - e[1] * r[0]};
    for (int a = 0; a < 3; ++a) Jp[a][3 + k] = cr[a];
  }
  double jc[3][6];
  for (int d = 0; d < 3; ++d)
    for (int i = 0; i < 6; ++i) jc[d][i] = ct.frame[d].x * Jp[0][i] + ct.frame[d].y * Jp[1][i] + ct.frame[d].z * Jp[2][i];
  const double tran = 1.0 / o.mass;
  const SolParam sp = sol_param(ct.solref, ct.solimp, m.timestep);
  const KB kb = stiffness_damping(sp, false);
  const bool ell = ct.condim == 3 && pr.cone == kConeElliptic;
  if (ct.condim == 1) {
    double* J = rows.add(kRowFrictionless, 0, ct.dist, ct.includemargin, tran);
    for (int i = 0; i < 6; ++i) J[i] = jc[0][i];
    rows.K[rows.n - 1] = kb.K; rows.B[rows.n - 1] = kb.B;
  } else if (ell) {   // the elliptic cone: the normal row and the two tangents, diagA tran each (mj_diagApprox)
    const KB kf = friction_kb(pr, ct.solimp, m.timestep);
    for (int k = 0; k < 3; ++k) {
      double* J = rows.add(kRowElliptic, 0, ct.dist, ct.includemargin, tran);
      for (int i = 0; i < 6; ++i) J[i] = jc[k][i];
      rows.K[rows.n - 1] = k == 0 ? kb.K : kf.K; rows.B[rows.n - 1] = k == 0 ? kb.B : kf.B;
    }
  } else {
    assert(ct.condim == 3 && "an object's floor pair: condim 1 or 3");
    for (int k = 1; k < 3; ++k)
      for (int s = 0; s < 2; ++s) {
        double* J = rows.add(kRowPyramidal, 0, ct.dist, ct.includemargin, tran + ct.mu * ct.mu * tran);
        const double sg = s == 0 ? ct.mu : -ct.mu;
        for (int i = 0; i < 6; ++i) J[i] = jc[0][i] + sg * jc[k][i];
        rows.K[rows.n - 1] = kb.K; rows.B[rows.n - 1] = kb.B;
      }
  }
  for (int rr = 0; rr < rows.n; ++rr) {
    rows.imp[rr] = impedance(sp.imp, rows.pos[rr], rows.margin[rr]);
    rows.R[rr] = regularizer(rows.imp[rr], rows.diagA[rr]);
  }
  if (ell) {
    const double mu = elliptic_R(rows.R.data(), ct.mu, m.impratio);
    if (cone_mu) cone_mu->push_back(mu);
  } else if (ct.condim == 3) {
    const double Rpy = pyramid_regularizer(rows.R[0], ct.mu, m.impratio);
    for (int j = 0; j < 4; ++j) rows.R[j] = Rpy;
  }
  for (int rr = 0; rr < rows.n; ++rr) {
    rows.D[rr] = 1.0 / rows.R[rr];
    double vel = 0.0;
    const double* J = rows.J.data() + static_cast<size_t>(rr) * 6;
    for (int i = 0; i < 6; ++i) vel += J[i] * v[i];
    rows.aref[rr] = reference_accel(KB{rows.K[rr], rows.B[rr]}, rows.imp[rr], vel, rows.pos[rr], rows.margin[rr]);
  }
  return 1;
}

// an object's air forces and its floor pair's rolling resistance at (q, v) (the model's coefficients; the format's forms,
// diffneusim/objects.py and docs/free-objects.md): f6 = the force on its centre (world, [0, 3)) and the torque
// in its own frame ([3, 6)), I times the angular acceleration (-k w for the damping, R' (n x a / R) for the rolling spin). Zero
// without the terms
inline void object_air(const Model14& m, const Object14& o, const double* q, const double* v, double* f6) {
  for (int k = 0; k < 6; ++k) f6[k] = 0.0;
  const ObjPair14* fp = o.floor >= 0 ? &m.obj_pairs[o.floor] : nullptr;
  const bool roll = fp && fp->roll_on;
  if (!o.drag_on && !o.lift_on && !roll && !(o.ang_damp > 0.0)) return;
  double qn[4] = {q[3], q[4], q[5], q[6]}, R[9];
  quat_normalize(qn);
  quat_to_mat(qn, R);
  const double* w = v + 3;
  double W[3];   // the world angular velocity
  for (int i = 0; i < 3; ++i) W[i] = R[3 * i] * w[0] + R[3 * i + 1] * w[1] + R[3 * i + 2] * w[2];
  double n[3] = {0.0, 0.0, 1.0}, hgt = q[2];   // the floor plane's normal and the centre's height above it
  if (m.floor_geom >= 0) {
    const SoftGeom& g = m.geoms[m.floor_geom];
    double Rp[9];
    const double gq[4] = {g.quat[0], g.quat[1], g.quat[2], g.quat[3]};
    quat_to_mat(gq, Rp);
    n[0] = Rp[2]; n[1] = Rp[5]; n[2] = Rp[8];
    hgt = (q[0] - g.pos[0]) * n[0] + (q[1] - g.pos[1]) * n[1] + (q[2] - g.pos[2]) * n[2];
  }
  const double sp = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  double al[3] = {0.0, 0.0, 0.0};
  if (o.drag_on && sp > o.drag_vmin)
    for (int k = 0; k < 3; ++k) f6[k] -= 0.5 * m.density * o.drag_area * o.drag_cd * sp * v[k];
  if (o.lift_on && hgt > o.lift_hmin) {
    const double c3[3] = {W[1] * v[2] - W[2] * v[1], W[2] * v[0] - W[0] * v[2], W[0] * v[1] - W[1] * v[0]};
    const double nc = std::sqrt(c3[0] * c3[0] + c3[1] * c3[1] + c3[2] * c3[2]);
    if (nc > 1e-9) {   // (the format's guard, docs/free-objects.md)
      const double cl = std::min(o.lift_radius * std::sqrt(W[0] * W[0] + W[1] * W[1] + W[2] * W[2]) / sp, o.lift_cmax);
      for (int k = 0; k < 3; ++k) f6[k] += 0.5 * m.density * o.lift_area * cl * sp * sp * c3[k] / nc;
    }
  }
  for (int k = 0; k < 3; ++k) al[k] = -o.ang_damp * w[k];
  if (roll && hgt <= fp->roll_height) {
    const double vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
    const double vh[3] = {v[0] - vn * n[0], v[1] - vn * n[1], v[2] - vn * n[2]};
    const double den = std::sqrt(vh[0] * vh[0] + vh[1] * vh[1] + vh[2] * vh[2] + fp->roll_eps * fp->roll_eps);
    double a[3];
    for (int k = 0; k < 3; ++k) { a[k] = -fp->roll_decel * vh[k] / den; f6[k] += o.mass * a[k]; }
    const double r = o.size[0];
    const double aw[3] = {(n[1] * a[2] - n[2] * a[1]) / r, (n[2] * a[0] - n[0] * a[2]) / r, (n[0] * a[1] - n[1] * a[0]) / r};
    for (int k = 0; k < 3; ++k) al[k] += R[k] * aw[0] + R[3 + k] * aw[1] + R[6 + k] * aw[2];
  }
  for (int k = 0; k < 3; ++k) f6[3 + k] = o.inertia[k] * al[k];
}

// the objects' substep (docs/free-objects.md): MuJoCo's free body with its frame at its centre of mass, qacc_smooth =
// (g, I^-1 (-w x I w)) (qfrc_bias = (-m g, w x I w)); with floor rows the object's own Newton solve (core/soft/newton.h)
// on M = diag(m, m, m, I), its rows and its warm start: an object touching only the floor is its own island, which MuJoCo 3.16.0's
// Newton solver also solves on its own (scale 1 / trace M of the island), so the body's solve and bits are untouched. Without rows
// qacc = qacc_smooth (free flight). Then Euler as the body's: qvel += h qacc, the position by the new linear velocity, the
// quaternion by mju_quatIntegrate with the new angular velocity; warm = qacc. An object whose active flag is 0 (a per-world mask;
// null: all active) keeps its state and gets warm 0. ncon (optional, [nobj]): each object's floor contacts this substep.
// fired (optional): per object, its floor contact fired the impact law's impact this substep (no floor rows); dv (optional, [nv + 6 nobj], the body's
// dofs first): the impact's velocity change, which enters the object's rows and its integration while its smooth terms take its
// substep-start velocity (impact_phase)
inline void objects_substep(const Model14& m, double* qpos, double* qvel, double* warm, const unsigned char* active,
                            int* ncon = nullptr, const std::vector<unsigned char>* fired = nullptr, const double* dv = nullptr) {
  const double h = m.timestep;
  Rows<double> rows;
  std::vector<SoftContact<double>> con;
  for (size_t i = 0; i < m.objects.size(); ++i) {
    const Object14& o = m.objects[i];
    double* q = qpos + o.qadr;
    double* v = qvel + o.dadr;
    double* a = warm + o.dadr;
    if (ncon) ncon[i] = 0;
    if (active && !active[i]) {
      for (int k = 0; k < 6; ++k) a[k] = 0.0;
      continue;
    }
    const double* I = o.inertia;
    const double w[3] = {v[3], v[4], v[5]};
    const double Iw[3] = {I[0] * w[0], I[1] * w[1], I[2] * w[2]};
    const double wxIw[3] = {w[1] * Iw[2] - w[2] * Iw[1], w[2] * Iw[0] - w[0] * Iw[2], w[0] * Iw[1] - w[1] * Iw[0]};
    double acc_s[6], f6[6];
    object_air(m, o, q, v, f6);   // its air forces and rolling resistance at the substep's start (q, v)
    for (int k = 0; k < 3; ++k) { acc_s[k] = m.gravity[k] + f6[k] / o.mass; acc_s[3 + k] = (-wxIw[k] + f6[3 + k]) / I[k]; }
    std::vector<double> cmu;
    double vp[6];   // the velocity the rows and the integration take: after the impact's change
    for (int k = 0; k < 6; ++k) vp[k] = dv ? v[k] + dv[m.nv + 6 * static_cast<int>(i) + k] : v[k];
    const int nc = (fired && (*fired)[i]) ? 0 : object_floor_rows(m, o, q, vp, rows, con, &cmu);   // (a fired floor contact: no rows)
    if (fired && (*fired)[i]) rows.clear(6);
    if (ncon) ncon[i] = nc;
    if (rows.n == 0) {
      for (int k = 0; k < 6; ++k) a[k] = acc_s[k];
    } else {
      double M[36] = {}, qfrc[6];
      for (int k = 0; k < 3; ++k) { M[7 * k] = o.mass; M[7 * (3 + k)] = I[k]; }
      for (int k = 0; k < 3; ++k) { qfrc[k] = o.mass * m.gravity[k] + f6[k]; qfrc[3 + k] = -wxIw[k] + f6[3 + k]; }   // -qfrc_bias + air
      newton::Problem pr;
      pr.nv = 6; pr.nefc = rows.n; pr.M = M; pr.qfrc_smooth = qfrc; pr.qacc_smooth = acc_s; pr.J = rows.J.data();
      pr.aref = rows.aref.data(); pr.D = rows.D.data();
      pr.iterations = m.iterations; pr.ls_iterations = m.ls_iterations; pr.tolerance = m.tolerance; pr.ls_tolerance = m.ls_tolerance;
      const int row0 = 0;
      const double fric = std::max(m.obj_pairs[o.floor].friction, 1e-5);
      if (!cmu.empty()) { pr.ncone = 1; pr.cone_row0 = &row0; pr.cone_mu = cmu.data(); pr.cone_fric = &fric; }
      const newton::Result res = newton::solve(pr, a);   // a: the object's warm start, the previous qacc
      for (int k = 0; k < 6; ++k) a[k] = res.qacc[k];
    }
    if (dv) for (int k = 0; k < 6; ++k) v[k] = vp[k] + h * a[k];
    else for (int k = 0; k < 6; ++k) v[k] += h * a[k];
    for (int k = 0; k < 3; ++k) q[k] += h * v[k];
    quat_integrate(q + 3, v + 3, h);
  }
}

// The body with its objects (docs/free-objects.md, section 3). Each active object's object-body pairs are collided first (the sphere
// geom 1, the body geom 2, collide14's dispatch: sphere-capsule, sphere-sphere, sphere-ellipsoid; kept iff dist < margin). With no
// object-body contact the body and every object are their own islands: substep() then objects_substep(), the stage-2 path,
// unchanged. Otherwise the body and the objects touching it are one island, solved together as MuJoCo 3.16.0 solves an island:
// dofs [body nv | 6 per coupled object], M = blockdiag(M_body, diag(m, m, m, I) ...), the body's rows, each coupled object's floor rows
// and its object-body rows (make_rows' formulas, diagA = the body's invweight0 + 1 / m; J = J(body, p) - J(object, p), the normal from
// the object to the body geom), one Newton solve (newton.h) from the joint warm start; then Euler as each part's own. The objects
// that touch only the floor stay their own islands.

// an object contact that couples: with a body geom (kind kConBody, other = the geom) or with another object (kConObj, other = the
// object b; listed under the pair's first object a), its pair (Model14::obj_pairs) and its contact (the normal from a to the other)
constexpr int kConBody = 1, kConObj = 2;
struct ObjCon14 {
  int kind = kConBody, other = -1, pair = -1;
  SoftContact<double> c{};
};

inline SoftContact<double> obj_contact(const PreContact<double>& pc, int pair_field, const ObjPair14& pr) {
  SoftContact<double> c{};
  c.pair = pair_field; c.slot = pc.slot; c.condim = pr.condim; c.dist = pc.dist; c.pos = pc.pos;
  make_frame(pc.normal, pc.tangent, c.frame);
  c.mu = std::max(pr.friction, 1e-5);   // mjMINMU
  for (int j = 0; j < 2; ++j) c.solref[j] = pr.solref[j];
  for (int j = 0; j < 5; ++j) c.solimp[j] = pr.solimp[j];
  c.includemargin = pr.margin - pr.gap;
  return c;
}

inline GeomPose<double> sphere_pose(const double* q) {   // a sphere object's geom (its frame's orientation does not enter)
  GeomPose<double> g;
  g.p = V3<double>{q[0], q[1], q[2]};
  for (int k = 0; k < 9; ++k) g.R[k] = (k % 4 == 0) ? 1.0 : 0.0;
  return g;
}

// the coupling contacts of the active objects at (qpos): per object its body contacts (body geom order, then collider slot order)
// and the object-object contacts it is the first of (Model14::obj_obj order); returns their count. Kept iff dist < the pair's margin.
inline int object_body_contacts(const Model14& m, const double* qpos, const unsigned char* active,
                                std::vector<std::vector<ObjCon14>>& obc) {
  const int nob = static_cast<int>(m.objects.size());
  obc.assign(nob, {});
  bool any_pairs = !m.obj_obj.empty();
  for (const Object14& o : m.objects) any_pairs = any_pairs || !o.body_geoms.empty();
  if (!any_pairs) return 0;
  std::vector<Pose14<double>> X;
  fk(m, qpos, X);
  int nc = 0;
  for (int i = 0; i < nob; ++i) {
    const Object14& o = m.objects[i];
    if ((active && !active[i]) || o.body_geoms.empty()) continue;
    assert(o.gtype == kObjSphere && "object-body pairs: a sphere");
    const GeomPose<double> g1 = sphere_pose(qpos + o.qadr);
    const double s1[3] = {o.size[0], 0.0, 0.0};
    for (size_t gk = 0; gk < o.body_geoms.size(); ++gk) {
      const int gi = o.body_geoms[gk];
      const ObjPair14& pr = m.obj_pairs[o.body_pair[gk]];
      const SoftGeom& g = m.geoms[gi];
      const GeomPose<double> g2 = geom_pose(X[g.body], g);
      PreContact<double> pc[4];
      const int n = collide14<double, double>(pc, pr.margin, kObjSphere, g1, s1, g.type, g2, g.size);
      for (int k = 0; k < n; ++k) {
        if (!(pc[k].dist < pr.margin)) continue;
        obc[i].push_back(ObjCon14{kConBody, gi, o.body_pair[gk], obj_contact(pc[k], gi, pr)});
        ++nc;
      }
    }
  }
  for (const ObjObj14& oo : m.obj_obj) {   // pairs of objects: sphere-sphere (collide14's dispatch, geom 1 = a, geom 2 = b)
    if (active && (!active[oo.a] || !active[oo.b])) continue;
    const Object14 &a = m.objects[oo.a], &b = m.objects[oo.b];
    assert(a.gtype == kObjSphere && b.gtype == kObjSphere && "object-object pairs: spheres");
    const ObjPair14& pr = m.obj_pairs[oo.pair];
    const double sa[3] = {a.size[0], 0.0, 0.0}, sb[3] = {b.size[0], 0.0, 0.0};
    PreContact<double> pc[4];
    const int n = collide14<double, double>(pc, pr.margin, kObjSphere, sphere_pose(qpos + a.qadr), sa, kObjSphere, sphere_pose(qpos + b.qadr), sb);
    for (int k = 0; k < n; ++k) {
      if (!(pc[k].dist < pr.margin)) continue;
      obc[oo.a].push_back(ObjCon14{kConObj, oo.b, oo.pair, obj_contact(pc[k], -1, pr)});
      ++nc;
    }
  }
  return nc;
}

// the joint island's problem (the body and the objects with object-body contacts in obc): rows in MuJoCo's order for a model whose
// pairs list the body's, then per object its floor pair and its object-body pairs (the body's limits, the body's contacts, then per
// coupled object its floor rows and its object-body rows)
struct Island14 {
  int n = 0;                     // dofs: the body's nv, then 6 per coupled object
  std::vector<int> cpl;          // the coupled objects, in object order
  Smooth14 sm;                   // the body's smooth stage
  std::vector<SoftContact<double>> con;
  Rows<double> rb;               // the body's rows
  int nefc_body = 0;
  std::vector<double> M, qfrc, qacc_s, w0, vel, J, aref, D;
  std::vector<int> cone_row0;              // the elliptic contacts (newton::Problem's cones)
  std::vector<double> cone_mu, cone_fric;
};

// the islands of a substep (MuJoCo 3.16.0's: the connected parts through the coupling contacts): the body's (every object joined
// to the body through body contacts and chains of object-object contacts, in object order) and the objects' own (each further
// group of objects joined only by object-object contacts, in the order of its first object, its members in object order). An object
// in neither touches nothing but the floor and is its own island (objects_substep).
struct Islands14 {
  std::vector<int> body;
  std::vector<std::vector<int>> objs;
};
inline Islands14 islands(const Model14& m, const std::vector<std::vector<ObjCon14>>& obc) {
  const int nob = static_cast<int>(m.objects.size());
  std::vector<int> root(nob);
  for (int i = 0; i < nob; ++i) root[i] = i;
  auto find = [&](int i) { while (root[i] != i) i = root[i] = root[root[i]]; return i; };
  std::vector<unsigned char> touches(nob, 0), body(nob, 0);
  for (int i = 0; i < nob; ++i)
    for (const ObjCon14& oc : obc[i]) {
      touches[i] = 1;
      if (oc.kind == kConBody) body[i] = 1;
      else { touches[oc.other] = 1; const int a = find(i), b = find(oc.other); root[std::max(a, b)] = std::min(a, b); }
    }
  std::vector<unsigned char> body_root(nob, 0);
  for (int i = 0; i < nob; ++i) if (body[i]) body_root[find(i)] = 1;
  Islands14 is;
  std::vector<int> slot(nob, -1);
  for (int i = 0; i < nob; ++i) {
    if (!touches[i]) continue;
    const int r = find(i);
    if (body_root[r]) { is.body.push_back(i); continue; }
    if (slot[r] < 0) { slot[r] = static_cast<int>(is.objs.size()); is.objs.emplace_back(); }
    is.objs[slot[r]].push_back(i);
  }
  return is;
}

// the rows of one coupling contact (make_rows' formulas, the pair's law) from the frame's rows of its relative-velocity Jacobian
// jc [3][n], appended through add_row; an elliptic contact registers its cone (its first row, mu, friction) in the island
template <class AddRow>
inline void coupling_rows(const Model14& m, Island14& is, const SoftContact<double>& ct, const ObjPair14& pr, double tran, const double* jc,
                          int n, std::vector<double>& rowbuf, AddRow add_row) {
  const SolParam sp = sol_param(ct.solref, ct.solimp, m.timestep);
  const KB kb = stiffness_damping(sp, false);
  const double imp = impedance(sp.imp, ct.dist, ct.includemargin);
  auto vel_of = [&](const double* row) { double s = 0.0; for (int i = 0; i < n; ++i) s += row[i] * is.vel[i]; return s; };
  if (ct.condim == 1) {
    add_row(jc, reference_accel(kb, imp, vel_of(jc), ct.dist, ct.includemargin), 1.0 / regularizer(imp, tran));
  } else if (pr.cone == kConeElliptic) {
    const KB kf = friction_kb(pr, ct.solimp, m.timestep);
    double R[3];
    for (int k = 0; k < 3; ++k) R[k] = regularizer(imp, tran);
    const double mu = elliptic_R(R, ct.mu, m.impratio);
    is.cone_row0.push_back(static_cast<int>(is.aref.size()));
    is.cone_mu.push_back(mu);
    is.cone_fric.push_back(ct.mu);
    for (int k = 0; k < 3; ++k)
      add_row(jc + static_cast<size_t>(k) * n, reference_accel(k == 0 ? kb : kf, imp, vel_of(jc + static_cast<size_t>(k) * n), ct.dist,
                                                               ct.includemargin), 1.0 / R[k]);
  } else {
    assert(ct.condim == 3 && "an object pair: condim 1 or 3");
    const double R0 = regularizer(imp, tran + ct.mu * ct.mu * tran);
    const double Dpy = 1.0 / pyramid_regularizer(R0, ct.mu, m.impratio);
    for (int k = 1; k < 3; ++k)
      for (int s = 0; s < 2; ++s) {
        const double sg = s == 0 ? ct.mu : -ct.mu;
        for (int i = 0; i < n; ++i) rowbuf[i] = jc[i] + sg * jc[static_cast<size_t>(k) * n + i];
        add_row(rowbuf.data(), reference_accel(kb, imp, vel_of(rowbuf.data()), ct.dist, ct.includemargin), Dpy);
      }
  }
}

// d p / d (v, w) of an object's point p: [I, (R e_k) x (p - x)] (w in its own frame)
inline void object_point_jac(const double* q, const double* p, double (*Jo)[6]) {
  double Ro[9], qn[4] = {q[3], q[4], q[5], q[6]};
  quat_normalize(qn);
  quat_to_mat(qn, Ro);
  const double r[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
  for (int a = 0; a < 3; ++a)
    for (int k = 0; k < 6; ++k) Jo[a][k] = a == k ? 1.0 : 0.0;
  for (int k = 0; k < 3; ++k) {
    const double e[3] = {Ro[k], Ro[3 + k], Ro[6 + k]};
    Jo[0][3 + k] = e[1] * r[2] - e[2] * r[1];
    Jo[1][3 + k] = e[2] * r[0] - e[0] * r[2];
    Jo[2][3 + k] = e[0] * r[1] - e[1] * r[0];
  }
}

// an island's problem: with_body, the body's island (the body's dofs and rows, then 6 dofs per member, members its objects); else an
// island of objects alone (6 dofs per member). Every member's coupling contacts are inside the island (islands() closes them).
inline void build_island(const Model14& m, const double* qpos, const double* qvel, const double* warm, const double* tau_ext,
                         double foot_friction, const std::vector<std::vector<ObjCon14>>& obc, Island14& is,
                         const std::vector<unsigned char>* floor_fired, const std::vector<int>& members, bool with_body,
                         const double* dv = nullptr) {
  const int nv = with_body ? m.nv : 0, nob = static_cast<int>(m.objects.size());
  is.cpl = members;
  is.cone_row0.clear(); is.cone_mu.clear(); is.cone_fric.clear();
  std::vector<int> base_of(nob, -1);
  for (size_t ci = 0; ci < is.cpl.size(); ++ci) base_of[is.cpl[ci]] = nv + 6 * static_cast<int>(ci);
  const int n = is.n = nv + 6 * static_cast<int>(is.cpl.size());
  is.con.clear();
  is.rb.clear(nv);
  if (with_body) {
    smooth(m, qpos, qvel, tau_ext, is.sm);
    collide_all14(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()), is.sm.X.data(),
                  foot_friction, is.con);
    make_rows(m, is.sm.X, is.con, qpos, qvel, is.rb);
  }
  is.nefc_body = is.rb.n;
  is.M.assign(static_cast<size_t>(n) * n, 0.0);
  is.qfrc.assign(n, 0.0); is.qacc_s.assign(n, 0.0); is.w0.assign(n, 0.0); is.vel.assign(n, 0.0);
  is.J.clear(); is.aref.clear(); is.D.clear();
  for (int i = 0; i < nv; ++i) {
    for (int j = 0; j < nv; ++j) is.M[static_cast<size_t>(i) * n + j] = is.sm.M[static_cast<size_t>(i) * nv + j];
    is.qfrc[i] = is.sm.qfrc_smooth[i]; is.qacc_s[i] = is.sm.qacc_smooth[i]; is.w0[i] = warm[i]; is.vel[i] = qvel[i];
  }
  auto add_row = [&](const double* Jrow, double a, double d) {
    is.J.insert(is.J.end(), Jrow, Jrow + n);
    is.aref.push_back(a); is.D.push_back(d);
  };
  std::vector<double> rowbuf(n);
  for (int r = 0; r < is.rb.n; ++r) {   // the body's rows
    std::fill(rowbuf.begin(), rowbuf.end(), 0.0);
    for (int i = 0; i < nv; ++i) rowbuf[i] = is.rb.J[static_cast<size_t>(r) * nv + i];
    add_row(rowbuf.data(), is.rb.aref[r], is.rb.D[r]);
  }
  for (size_t ci = 0; ci < is.cpl.size(); ++ci) {   // every coupled object's block first (an object-object row reads both velocities)
    const Object14& o = m.objects[is.cpl[ci]];
    const int base = nv + 6 * static_cast<int>(ci);
    const double* v = qvel + o.dadr;
    const double* I = o.inertia;
    const double w[3] = {v[3], v[4], v[5]};
    const double Iw[3] = {I[0] * w[0], I[1] * w[1], I[2] * w[2]};
    const double wxIw[3] = {w[1] * Iw[2] - w[2] * Iw[1], w[2] * Iw[0] - w[0] * Iw[2], w[0] * Iw[1] - w[1] * Iw[0]};
    double f6[6];
    object_air(m, o, qpos + o.qadr, v, f6);   // its air forces and rolling resistance at the substep's start
    for (int k = 0; k < 3; ++k) {
      is.M[static_cast<size_t>(base + k) * n + base + k] = o.mass;
      is.M[static_cast<size_t>(base + 3 + k) * n + base + 3 + k] = I[k];
      is.qfrc[base + k] = o.mass * m.gravity[k] + f6[k]; is.qfrc[base + 3 + k] = -wxIw[k] + f6[3 + k];   // -qfrc_bias + air
      is.qacc_s[base + k] = m.gravity[k] + f6[k] / o.mass; is.qacc_s[base + 3 + k] = (-wxIw[k] + f6[3 + k]) / I[k];
    }
    const int oi = is.cpl[ci];   // its rows' velocity: after the impact's change (dv), its smooth terms' the substep's start (above)
    for (int k = 0; k < 6; ++k) { is.w0[base + k] = warm[o.dadr + k]; is.vel[base + k] = dv ? v[k] + dv[m.nv + 6 * oi + k] : v[k]; }
  }
  Rows<double> rf;
  std::vector<SoftContact<double>> cf;
  std::vector<double> cmu;
  std::vector<double> jb(3 * static_cast<size_t>(nv)), jc(3 * static_cast<size_t>(n));
  for (size_t ci = 0; ci < is.cpl.size(); ++ci) {
    const int oi = is.cpl[ci];
    const Object14& o = m.objects[oi];
    const int base = nv + 6 * static_cast<int>(ci);
    const double* q = qpos + o.qadr;
    if (!(floor_fired && (*floor_fired)[oi])) {   // its floor rows, in its own 6 columns (a fired floor contact: none this substep)
      object_floor_rows(m, o, q, is.vel.data() + base, rf, cf, &cmu);
      if (!cmu.empty()) {
        is.cone_row0.push_back(static_cast<int>(is.aref.size()));
        is.cone_mu.push_back(cmu[0]);
        is.cone_fric.push_back(cf[0].mu);
      }
      for (int r = 0; r < rf.n; ++r) {
        std::fill(rowbuf.begin(), rowbuf.end(), 0.0);
        for (int k = 0; k < 6; ++k) rowbuf[base + k] = rf.J[static_cast<size_t>(r) * 6 + k];
        add_row(rowbuf.data(), rf.aref[r], rf.D[r]);
      }
    }
    for (const ObjCon14& oc : obc[oi]) {   // its coupling rows: frame . (J(other, p) - J(object, p))
      const SoftContact<double>& ct = oc.c;
      const double p[3] = {ct.pos.x, ct.pos.y, ct.pos.z};
      double Jo[3][6];
      object_point_jac(q, p, Jo);
      std::fill(jc.begin(), jc.end(), 0.0);
      double tran;
      if (oc.kind == kConBody) {
        const int b2 = m.geoms[oc.other].body;
        jac(m, is.sm.X, b2, p, jb.data(), static_cast<double*>(nullptr));
        for (int d = 0; d < 3; ++d) {
          for (int i = 0; i < nv; ++i)
            jc[d * n + i] = ct.frame[d].x * jb[i] + ct.frame[d].y * jb[nv + i] + ct.frame[d].z * jb[2 * nv + i];
          for (int k = 0; k < 6; ++k)
            jc[d * n + base + k] = -(ct.frame[d].x * Jo[0][k] + ct.frame[d].y * Jo[1][k] + ct.frame[d].z * Jo[2][k]);
        }
        tran = m.bodies[b2].invweight0[0] + 1.0 / o.mass;
      } else {   // the other object b: its own point jacobian at p, in its block
        const Object14& ob = m.objects[oc.other];
        const int bb = base_of[oc.other];
        double Jb[3][6];
        object_point_jac(qpos + ob.qadr, p, Jb);
        for (int d = 0; d < 3; ++d)
          for (int k = 0; k < 6; ++k) {
            jc[d * n + bb + k] = ct.frame[d].x * Jb[0][k] + ct.frame[d].y * Jb[1][k] + ct.frame[d].z * Jb[2][k];
            jc[d * n + base + k] = -(ct.frame[d].x * Jo[0][k] + ct.frame[d].y * Jo[1][k] + ct.frame[d].z * Jo[2][k]);
          }
        tran = 1.0 / ob.mass + 1.0 / o.mass;   // mj_diagApprox: the two bodies' invweight0 (1 / m: frames at the centres of mass)
      }
      coupling_rows(m, is, ct, m.obj_pairs[oc.pair], tran, jc.data(), n, rowbuf, add_row);
    }
  }
}

// The impact phase (docs/free-objects.md section 3.4), at the substep's start (qpos, qvel), in rounds in the order of the touches on
// one timeline shared by every object (touch14.h). Every staged impact-law contact (an active object's floor contact, its body contacts, its
// object-object contacts) has a touch on the shared path: the round's event is the earliest touch over all closing contacts, and its
// group every closing contact in contact at it, each at its touch's geometry. The fired contacts get one impulse p together: the exact
// Coulomb impact, by projected Gauss-Seidel to convergence: per contact, Signorini on the normal with the target post-impact normal
// speed -e v_n (e the pair's restitution), the tangential impulse in the disk |p_t| <= mu p_n (mu the pair's impact friction) opposing
// the slip; A = J_F M^-1 J_F' over the body's dofs (M its mass matrix at qpos) and every object's, b = J_F v_round - (-e v_n, 0, 0),
// dv = M^-1 J_F' p. The rounds stop when nothing closes faster than its impact speed, or before a round that would take the fired
// contacts past kImpactFire (the record's slots): the contacts still closing then are counted (ncapped) and stay in the soft solve. A
// contact may fire in several rounds (a wedge). Each fired contact's impulse acted at its event, tau before the substep's start, so the
// positions move by dq = sum tau Z_c p_c (displace). The substep then takes the rounds' summed dv in this order: every smooth force
// (muscles, bias, passive, an object's own) and the body's own rows take the substep's start velocity; the objects' rows and every
// integration take the velocity after the impacts (substep's and objects_substep's dv, build_island's); a contact that fired and no
// longer closes leaves the substep's soft solve.
struct Impact14 {
  int nfired = 0, sweeps = 0, rounds = 0, ncapped = 0;
  bool converged = true;
  std::vector<unsigned char> floor_fired;            // per object: fired, and no longer closing after the last round (no floor rows)
  std::vector<std::vector<unsigned char>> con_fired;  // per object, per coupling contact (object_body_contacts' order): likewise
  std::vector<int> round;                             // per fired contact (the impulses' order) its round
  std::vector<int> who;                               // per fired contact its other side: a body geom (>= 0), the floor (-1), object b (-2 - b)
  std::vector<double> tau;                            // per fired contact its event's time before the substep's start (0: the event at it)
  std::vector<unsigned char> lead;                    // per fired contact: 1 if its touch set its round's event (a crossing: the first round's
                                                      // largest touch time, a later round's smallest delay; none when the event is the last
                                                      // event or the substep's start because a closing contact is in contact there)
  std::vector<double> p;                              // the impulses [3 nfired], round by round (normal, the frame's two tangents)
  std::vector<double> JF;                             // the fired contacts' frame rows [3 nfired][nv + 6 nobj] (the dofs: the body's, then the objects')
  std::vector<double> A;                              // [3 nfired][3 nfired], block diagonal: each round's J M^-1 J'
  std::vector<double> dv;                             // the rounds' M^-1 J' p summed [nv + 6 nobj] (empty: nothing fired)
  std::vector<double> dq;                             // sum over the fired contacts of M^-1 J_c' p_c tau_c [nv + 6 nobj]: the displacement the
                                                      // impulses made since their events (law14.h displace)
  bool moved = false;                                 // an event before the substep's start fired (tau != 0)
};

// the exact Coulomb impulse: A [n3 x n3], b [n3], mu [nf]; p out; returns 1 once a sweep's largest
// change is at most tol max(1, max |p|), 0 after max_sweeps
inline int coulomb_impulse(const std::vector<double>& A, const std::vector<double>& b, const std::vector<double>& mu, std::vector<double>& p,
                           double tol, int max_sweeps, int* sweeps) {
  const int nf = static_cast<int>(mu.size()), n3 = 3 * nf;
  p.assign(n3, 0.0);
  auto r_of = [&](int row) { double s = 0.0; for (int j = 0; j < n3; ++j) s += A[static_cast<size_t>(row) * n3 + j] * p[j]; return s + b[row]; };
  for (int it = 0; it < max_sweeps; ++it) {
    double dmax = 0.0;
    for (int i = 0; i < nf; ++i) {
      const int s = 3 * i;
      const double old[3] = {p[s], p[s + 1], p[s + 2]};
      const double pn = std::max(0.0, p[s] - r_of(s) / A[static_cast<size_t>(s) * n3 + s]);
      p[s] = pn;
      const double r1 = r_of(s + 1), r2 = r_of(s + 2);
      const double a = A[static_cast<size_t>(s + 1) * n3 + s + 1], bb = A[static_cast<size_t>(s + 1) * n3 + s + 2];
      const double c = A[static_cast<size_t>(s + 2) * n3 + s + 1], d = A[static_cast<size_t>(s + 2) * n3 + s + 2];
      const double det = a * d - bb * c;
      double t1 = p[s + 1] - (d * r1 - bb * r2) / det, t2 = p[s + 2] - (a * r2 - c * r1) / det;
      const double nt = std::sqrt(t1 * t1 + t2 * t2);
      if (nt > mu[i] * pn) { const double sc = mu[i] * pn / nt; t1 *= sc; t2 *= sc; }
      p[s + 1] = t1; p[s + 2] = t2;
      for (int k = 0; k < 3; ++k) dmax = std::max(dmax, std::fabs(p[s + k] - old[k]));
    }
    double pmax = 0.0;
    for (const double x : p) pmax = std::max(pmax, std::fabs(x));
    if (dmax <= tol * std::max(1.0, pmax)) { *sweeps = it + 1; return 1; }
  }
  *sweeps = max_sweeps;
  return 0;
}

// jc [3][nv + 6 nobj] <- the frame's rows of J(body, pb) - J(object i, po) for a body contact with geom gi (pb on the body, po on the
// ball; the dofs: the body's, then 6 per object); jb [3 nv] scratch
inline void obj_body_rows(const Model14& m, const std::vector<Pose14<double>>& X, const double* qpos, int i, int gi, const V3<double>* fr,
                          const double* pb, const double* po, double* jc, double* jb) {
  const int nv = m.nv, n = nv + 6 * static_cast<int>(m.objects.size()), ob = nv + 6 * i;
  double Jo[3][6];
  object_point_jac(qpos + m.objects[i].qadr, po, Jo);
  std::fill(jc, jc + 3 * static_cast<size_t>(n), 0.0);
  jac(m, X, m.geoms[gi].body, pb, jb, static_cast<double*>(nullptr));
  for (int d = 0; d < 3; ++d)
    for (int k = 0; k < nv; ++k) jc[d * n + k] = fr[d].x * jb[k] + fr[d].y * jb[nv + k] + fr[d].z * jb[2 * nv + k];
  for (int d = 0; d < 3; ++d)
    for (int k = 0; k < 6; ++k) jc[d * n + ob + k] -= fr[d].x * Jo[0][k] + fr[d].y * Jo[1][k] + fr[d].z * Jo[2][k];
}

inline void impact_phase(const Model14& m, const double* qpos, const double* qvel, const unsigned char* active,
                         const std::vector<std::vector<ObjCon14>>& obc, Impact14& out, double tol = 1e-13, int max_sweeps = 20000) {
  const int nv = m.nv, nob = static_cast<int>(m.objects.size()), n = nv + 6 * nob;   // every dof: the body's, then 6 per object
  out = Impact14{};
  out.floor_fired.assign(nob, 0);
  out.con_fired.resize(nob);
  for (int i = 0; i < nob; ++i) out.con_fired[i].assign(obc[i].size(), 0);
  bool any_impact = false;
  for (const ObjPair14& pr : m.obj_pairs) any_impact = any_impact || pr.law == kLawImpact;
  if (!any_impact) return;
  std::vector<Pose14<double>> X;
  fk(m, qpos, X);
  auto obase = [&](int k) { return nv + 6 * k; };
  std::vector<double> vel(n);   // the round's velocity: the substep's start, then each round's dv added
  for (int k = 0; k < n; ++k) vel[k] = k < nv ? qvel[k] : qvel[m.objects[(k - nv) / 6].dadr + (k - nv) % 6];
  std::vector<double> jb(3 * static_cast<size_t>(nv)), jr(3 * static_cast<size_t>(nv));
  // the staged impact-law contacts, per object its floor contact then its coupling contacts in staged order: kind 0 the floor's, 1 a body
  // contact (other: its geom), 2 an object pair (listed under its first object; other: the second); the staged distance and normal
  struct Con { int kind, obj, con, other; const ObjPair14* pr; double dist; V3<double> normal; };
  std::vector<Con> cons;
  Rows<double> rf;
  std::vector<SoftContact<double>> cf;
  for (int i = 0; i < nob; ++i) {
    const Object14& o = m.objects[i];
    if ((active && !active[i])) continue;
    const double* q = qpos + o.qadr;
    if (o.floor >= 0 && m.obj_pairs[o.floor].law == kLawImpact && object_floor_rows(m, o, q, qvel + o.dadr, rf, cf) > 0)
      cons.push_back(Con{0, i, -1, -1, &m.obj_pairs[o.floor], cf[0].dist, cf[0].frame[0]});
    for (size_t c = 0; c < obc[i].size(); ++c) {
      const ObjCon14& oc = obc[i][c];
      const ObjPair14& pr = m.obj_pairs[oc.pair];
      if (pr.law != kLawImpact) continue;
      cons.push_back(Con{oc.kind == kConBody ? 1 : 2, i, static_cast<int>(c), oc.other, &pr, oc.c.dist, oc.c.frame[0]});
    }
  }
  const int ncon = static_cast<int>(cons.size());
  if (ncon == 0) return;
  // the twist of body b at velocity v: its origin's velocity vx and its angular velocity w (world frame)
  auto twist = [&](int b, const std::vector<double>& v, double* vx, double* w) {
    jac(m, X, b, X[b].xpos, jb.data(), jr.data());
    for (int a = 0; a < 3; ++a) {
      vx[a] = 0.0; w[a] = 0.0;
      for (int k = 0; k < nv; ++k) { vx[a] += jb[a * nv + k] * v[k]; w[a] += jr[a * nv + k] * v[k]; }
    }
  };
  // the shared path (touch14.h): segments from the substep's start, back to the first event (s > 0) and then forward (s < 0), each at
  // the velocity of the round it precedes; the last event's time
  struct Seg { std::vector<double> vel; double s; };
  std::vector<Seg> path;
  double tlast = 0.0;
  const double lim = kTouchBound * m.timestep;
  auto centre = [&](int i, double* cw) {   // object i's centre at the path's last event (world frame)
    const double* q = qpos + m.objects[i].qadr;
    for (int a = 0; a < 3; ++a) cw[a] = q[a];
    for (const Seg& sj : path)
      for (int a = 0; a < 3; ++a) cw[a] -= sj.vel[obase(i) + a] * sj.s;
  };
  // contact k's touch on the path's last segment at the round's velocity, searched over [0, far] (touch14.h): how it was found, *s, its
  // normal speed there *vt, and its frame rows at the touch's geometry rows [3][n] (the frame from the touch's normal, the other side's
  // point there, the ball's lever from its current centre); a body contact's depth (the distance between the two points at the current
  // centre, 0 for the others) goes to dep[k], which orders the contacts of a round for dropping the dependent ones (impact_merge14.h)
  std::vector<double> dep(ncon, 0.0);
  auto touch_of = [&](int k, double far, double* s, double* vt, double* rows) {
    const Con& ck = cons[k];
    const int i = ck.obj;
    const Object14& o = m.objects[i];
    const double* q = qpos + o.qadr;
    if (ck.kind == 1) {
      const SoftGeom& g = m.geoms[ck.other];
      const double* xo = X[g.body].xpos;
      double cb[3] = {q[0], q[1], q[2]}, nxt[3], vx[3], w[3];
      for (const Seg& sj : path) {
        twist(g.body, sj.vel, vx, w);
        touch_centre(cb, sj.vel.data() + obase(i), xo, vx, w, sj.s, nxt);
        for (int a = 0; a < 3; ++a) cb[a] = nxt[a];
      }
      twist(g.body, vel, vx, w);
      PreContact<double> pc;
      const int r = touch_find<double, double>(cb, vel.data() + obase(i), o.size[0], g.type, geom_pose(X[g.body], g), g.size, xo, vx, w,
                                               far, &pc, s);
      assert(r != kTouchRefused && "the impact phase's touch: the ball's centre inside the geom where its touch's geometry is needed");
      if (r == kTouchNone) return r;
      *vt = touch_vn(pc, vel.data() + obase(i), xo, vx, w);
      const SoftContact<double> ct = obj_contact(pc, ck.other, *ck.pr);
      const double pb[3] = {pc.pos.x, pc.pos.y, pc.pos.z};   // the body's point at the touch (dist about 0: on its surface)
      const double po[3] = {q[0] + pc.normal.x * o.size[0], q[1] + pc.normal.y * o.size[0], q[2] + pc.normal.z * o.size[0]};
      dep[k] = std::sqrt((pb[0] - po[0]) * (pb[0] - po[0]) + (pb[1] - po[1]) * (pb[1] - po[1]) + (pb[2] - po[2]) * (pb[2] - po[2]));
      obj_body_rows(m, X, qpos, i, ck.other, ct.frame, pb, po, rows, jb.data());
      return r;
    }
    double ca[3];
    centre(i, ca);
    std::fill(rows, rows + 3 * static_cast<size_t>(n), 0.0);
    V3<double> fr[3];
    double Jo[3][6];
    if (ck.kind == 0) {   // the floor: the plane's normal, the ball's lowest point under its current centre
      const double nn[3] = {ck.normal.x, ck.normal.y, ck.normal.z};
      double d_end = ck.dist, vn = 0.0;
      for (int a = 0; a < 3; ++a) { d_end += nn[a] * (ca[a] - q[a]); vn += nn[a] * vel[obase(i) + a]; }
      const int r = touch_floor<double, double>(d_end, vn, far, s);
      if (r == kTouchNone) return r;
      *vt = vn;
      make_frame(ck.normal, V3<double>{0.0, 0.0, 0.0}, fr);   // as staged (plane_sphere: no tangent)
      const double pt[3] = {q[0] - nn[0] * o.size[0], q[1] - nn[1] * o.size[0], q[2] - nn[2] * o.size[0]};
      object_point_jac(q, pt, Jo);
      for (int d = 0; d < 3; ++d)
        for (int c = 0; c < 6; ++c) rows[d * n + obase(i) + c] = fr[d].x * Jo[0][c] + fr[d].y * Jo[1][c] + fr[d].z * Jo[2][c];
      return r;
    }
    // an object pair: i first, other second (the normal from i to other); each sphere's point on its surface from its current centre
    const Object14& ob = m.objects[ck.other];
    const double* qb = qpos + ob.qadr;
    double cw[3], dc[3], dvv[3], nt[3], Jx[3][6];
    centre(ck.other, cw);
    for (int a = 0; a < 3; ++a) { dc[a] = cw[a] - ca[a]; dvv[a] = vel[obase(ck.other) + a] - vel[obase(i) + a]; }
    const int r = touch_pair<double, double>(dc, dvv, o.size[0] + ob.size[0], far, s, nt);
    if (r == kTouchNone) return r;
    *vt = nt[0] * dvv[0] + nt[1] * dvv[1] + nt[2] * dvv[2];
    make_frame(V3<double>{nt[0], nt[1], nt[2]}, V3<double>{0.0, 0.0, 0.0}, fr);   // as staged (sphere_sphere: no tangent)
    const double pa[3] = {q[0] + nt[0] * o.size[0], q[1] + nt[1] * o.size[0], q[2] + nt[2] * o.size[0]};
    const double pbb[3] = {qb[0] - nt[0] * ob.size[0], qb[1] - nt[1] * ob.size[0], qb[2] - nt[2] * ob.size[0]};
    object_point_jac(q, pa, Jo);
    object_point_jac(qb, pbb, Jx);
    for (int d = 0; d < 3; ++d)
      for (int c = 0; c < 6; ++c) {
        rows[d * n + obase(ck.other) + c] = fr[d].x * Jx[0][c] + fr[d].y * Jx[1][c] + fr[d].z * Jx[2][c];
        rows[d * n + obase(i) + c] -= fr[d].x * Jo[0][c] + fr[d].y * Jo[1][c] + fr[d].z * Jo[2][c];
      }
    return r;
  };
  // M^-1 J': the body's block by its Cholesky factor (mju_cholFactor), the objects' diagonal; M at qpos, factored once
  std::vector<double> LM;
  std::vector<double> dvsum(n, 0.0), dqsum(n, 0.0), Ablocks, trows(static_cast<size_t>(ncon) * 3 * n);
  std::vector<int> bsize;
  std::vector<char> fired_ever(ncon, 0);
  std::vector<char> stay(ncon, 0);   // the last round's approaching contacts (v_n < 0 at a touch): slower than the impact speed, or at the cap
  for (int round = 0;; ++round) {
    const bool first = path.empty();
    // a first round searches a substep back from the start; a later one forward from the last event up to the substep's start only:
    // a touch after it is the next substep's, and once the positions move onto the event-driven path (displace) that contact is not
    // penetrating now
    const double far = first ? lim : std::max(-lim, tlast);
    std::vector<int> how(ncon, kTouchNone);
    std::vector<double> sref(ncon, 0.0), vt(ncon, 0.0);
    std::vector<char> closing(ncon, 0);
    int nclosing = 0;
    for (int k = 0; k < ncon; ++k) {
      how[k] = touch_of(k, far, &sref[k], &vt[k], trows.data() + static_cast<size_t>(k) * 3 * n);
      stay[k] = how[k] != kTouchNone && vt[k] < 0.0;
      if (!stay[k] || !(vt[k] < -cons[k].pr->impact[0])) continue;
      closing[k] = 1;
      ++nclosing;
    }
    if (nclosing == 0) break;
    // the event: a first round's the largest touch time of the closing crossings (0 when each closing contact is in contact over the
    // whole search); a later round's the smallest delay after the last event (0 when a closing contact is in contact there)
    double ev = first ? 0.0 : 1e300;
    int lead = -1;   // the closing crossing whose touch sets the event (the first in the staged order on a tie)
    for (int k = 0; k < ncon; ++k) {
      if (!closing[k]) continue;
      if (first) {
        if (how[k] == kTouchFound && (lead < 0 || sref[k] > ev)) { ev = sref[k]; lead = k; }
      } else if (how[k] == kTouchAt) {
        ev = 0.0;
      } else if (-sref[k] < ev) {
        ev = -sref[k];
        lead = k;
      }
    }
    if (!first && ev == 0.0) lead = -1;   // a closing contact in contact at the last event: the event is that one
    // the group: the closing contacts in contact at the event (a crossing's lag behind it times its speed within touch_gap; a first
    // round's contact in contact over the whole search is in contact at any event in it), in the staged order: per object its floor
    // contact, then its coupling contacts
    std::vector<int> fk;
    for (int k = 0; k < ncon; ++k) {
      if (!closing[k]) continue;
      const double lag = first ? ev - sref[k] : -sref[k] - ev;
      if ((first && how[k] == kTouchAt) || -vt[k] * lag <= m.touch_gap) fk.push_back(k);
    }
    int nf = static_cast<int>(fk.size());
    const int rem = kImpactFire - out.nfired;
    if (rem == 0) {   // past the record's slots: what still closes stays in the soft solve, counted
      out.ncapped = nclosing;
      break;
    }
    if (nf > rem) {   // more in the group than free slots: fire the rem fastest-closing, ties by staged index, kept in staged order
      std::nth_element(fk.begin(), fk.begin() + rem, fk.end(), [&](int a, int b) {
        return vt[a] != vt[b] ? vt[a] < vt[b] : a < b;
      });
      fk.resize(rem);
      std::sort(fk.begin(), fk.end());
      nf = rem;
      if (lead >= 0 && std::find(fk.begin(), fk.end(), lead) == fk.end()) {
        ev = first ? 0.0 : 1e300;
        lead = -1;
        for (const int k : fk) {
          if (how[k] != kTouchFound) continue;
          if (first) {
            if (lead < 0 || sref[k] > ev) { ev = sref[k]; lead = k; }
          } else if (-sref[k] < ev) {
            ev = -sref[k];
            lead = k;
          }
        }
        if (!first && (lead < 0 || ev == 0.0)) { ev = 0.0; lead = -1; }
      }
    }
    int n3 = 3 * nf;   // (set again by assemble when dependent contacts are dropped)
    const double tau_ev = first ? ev : -(tlast + ev);   // the event's time before the substep's start
    if (LM.empty()) {
      Smooth14 sm;
      smooth(m, qpos, qvel, nullptr, sm);
      LM.assign(sm.M.begin(), sm.M.begin() + static_cast<size_t>(nv) * nv);
      newton::chol_factor(LM.data(), nv, kMinVal);
    }
    std::vector<double> frows, Xc, A, b, emu, col(nv);   // Xc row r = M^-1 (row r of J_F)
    auto assemble = [&]() {   // the fired contacts' rows, M^-1 J', A, b and friction for the group fk
      n3 = 3 * nf;
      frows.clear();
      for (const int k : fk) frows.insert(frows.end(), trows.begin() + static_cast<long>(k) * 3 * n, trows.begin() + static_cast<long>(k + 1) * 3 * n);
      Xc.assign(static_cast<size_t>(n3) * n, 0.0);
      for (int r = 0; r < n3; ++r) {
        const double* Jr = frows.data() + static_cast<size_t>(r) * n;
        double* xr = Xc.data() + static_cast<size_t>(r) * n;
        newton::chol_solve(LM.data(), col.data(), Jr, nv);
        for (int k = 0; k < nv; ++k) xr[k] = col[k];
        for (int i = 0; i < nob; ++i) {
          const Object14& o = m.objects[i];
          for (int k = 0; k < 6; ++k) xr[obase(i) + k] = Jr[obase(i) + k] / (k < 3 ? o.mass : o.inertia[k - 3]);
        }
      }
      A.assign(static_cast<size_t>(n3) * n3, 0.0);
      b.assign(n3, 0.0);
      emu.assign(nf, 0.0);
      for (int r = 0; r < n3; ++r) {
        for (int c = 0; c < n3; ++c) A[static_cast<size_t>(r) * n3 + c] = newton::dot(frows.data() + static_cast<size_t>(r) * n, Xc.data() + static_cast<size_t>(c) * n, n);
        b[r] = newton::dot(frows.data() + static_cast<size_t>(r) * n, vel.data(), n);
      }
      for (int f = 0; f < nf; ++f) {
        b[3 * f] += cons[fk[f]].pr->impact[1] * b[3 * f];   // J v - target: v_n (1 + e)
        emu[f] = cons[fk[f]].pr->impact[2];
      }
    };
    assemble();
    if (m.impact_merge_tol > 0.0 && nf > 1) {   // drop the contacts whose rows the kept ones span (impact_merge14.h)
      std::vector<double> W = A, dpt(nf);
      int slot = -1;
      for (int f = 0; f < nf; ++f) { dpt[f] = dep[fk[f]]; if (fk[f] == lead) slot = f; }
      const unsigned kept = impact_merge_keep<double>(W.data(), nf, dpt.data(), slot, m.impact_merge_tol);
      if (kept != (1u << nf) - 1u) {
        std::vector<int> fk2;
        for (int f = 0; f < nf; ++f) {
          if ((kept >> f) & 1u) fk2.push_back(fk[f]);
          else fired_ever[fk[f]] = 1;   // a dropped contact leaves the soft solve with its twin once it separates (it is not fired)
        }
        fk = fk2;
        nf = static_cast<int>(fk.size());
        assemble();
      }
    }
    std::vector<double> p;
    int sweeps = 0;
    out.converged = (coulomb_impulse(A, b, emu, p, tol, max_sweeps, &sweeps) != 0) && out.converged;
    out.sweeps += sweeps;
    path.push_back(Seg{vel, first ? ev : -ev});   // this round's segment, at its velocity
    tlast = -tau_ev;
    std::vector<double> dv(n, 0.0);
    for (int k = 0; k < n; ++k)   // dv = M^-1 J_F' p
      for (int r = 0; r < n3; ++r) dv[k] += Xc[static_cast<size_t>(r) * n + k] * p[r];
    for (int k = 0; k < n; ++k) { vel[k] += dv[k]; dvsum[k] += dv[k]; }
    if (tau_ev != 0.0) {   // the displacement the impulses made since their event: dv times tau
      out.moved = true;
      for (int k = 0; k < n; ++k) dqsum[k] += tau_ev * dv[k];
    }
    out.JF.insert(out.JF.end(), frows.begin(), frows.end());
    out.p.insert(out.p.end(), p.begin(), p.end());
    for (int f = 0; f < nf; ++f) {
      out.tau.push_back(tau_ev);
      out.lead.push_back(fk[f] == lead ? 1 : 0);
      out.round.push_back(round);
      fired_ever[fk[f]] = 1;
      const Con& cf = cons[fk[f]];
      out.who.push_back(cf.kind == 0 ? -1 : cf.kind == 1 ? cf.other : -2 - cf.other);
    }
    Ablocks.insert(Ablocks.end(), A.begin(), A.end());
    bsize.push_back(nf);
    out.nfired += nf;
    ++out.rounds;
  }
  if (out.nfired == 0) return;
  // a contact that fired and separates at the end leaves the substep's soft solve; one still approaching stays in it (slower than its
  // impact speed, the soft law's: the soft solve holds it, which taking it out would let it sink for the substep; or closing at the cap)
  for (int k = 0; k < ncon; ++k) {
    if (!fired_ever[k] || stay[k]) continue;
    if (cons[k].kind == 0) out.floor_fired[cons[k].obj] = 1;
    else out.con_fired[cons[k].obj][cons[k].con] = 1;
  }
  const int N3 = 3 * out.nfired;   // the rounds' J M^-1 J' blocks on the diagonal
  out.A.assign(static_cast<size_t>(N3) * N3, 0.0);
  for (size_t bk = 0, at = 0, off = 0; bk < bsize.size(); ++bk) {
    const int m3 = 3 * bsize[bk];
    for (int r = 0; r < m3; ++r)
      for (int c = 0; c < m3; ++c) out.A[(off + r) * N3 + off + c] = Ablocks[at + static_cast<size_t>(r) * m3 + c];
    at += static_cast<size_t>(m3) * m3;
    off += m3;
  }
  out.dv = dvsum;
  out.dq = dqsum;
}

// qpos moved by a displacement dq [nv + 6 nobj] as the integrator moves it by h qvel (h = 1): a free joint's position and its
// quaternion, a ball joint's quaternion, an uncoupled hinge's angle; each object's position and quaternion
inline void displace(const Model14& m, double* qpos, const double* dq) {
  for (size_t b = 1; b < m.bodies.size(); ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.jtype == kFree) {
      for (int k = 0; k < 3; ++k) qpos[bd.qadr + k] += dq[bd.dadr + k];
      quat_integrate(qpos + bd.qadr + 3, dq + bd.dadr + 3, 1.0);
    } else if (bd.jtype == kBall) {
      quat_integrate(qpos + bd.qadr, dq + bd.dadr, 1.0);
    } else if (bd.master_dadr < 0) {
      qpos[bd.qadr] += dq[bd.dadr];
    }
  }
  for (size_t i = 0; i < m.objects.size(); ++i) {
    double* q = qpos + m.objects[i].qadr;
    const double* d = dq + m.nv + 6 * i;
    for (int k = 0; k < 3; ++k) q[k] += d[k];
    quat_integrate(q + 3, d + 3, 1.0);
  }
}

// one substep of the body with its objects (above). ncoupled (optional): the objects solved with the body this substep. With the impact law
// pairs, the impact phase first (impact: its record, optional); when an impact touched before or after the substep's start, the
// positions then move onto the event-driven path (the impulses' displacement since their touches, Impact14::dq) and the coupling
// contacts are staged again there, the fired ones (no longer closing) matched by object, kind, the other geom or object, and slot
inline Stats14 substep_with_objects(const Model14& m, double* qpos, double* qvel, double* warm, const double* tau_ext, double foot_friction,
                                    const unsigned char* active, int* ncoupled = nullptr, Impact14* impact = nullptr) {
  const int nv = m.nv, nob = static_cast<int>(m.objects.size());
  std::vector<std::vector<ObjCon14>> obc_all;
  object_body_contacts(m, qpos, active, obc_all);
  Impact14 imp;
  impact_phase(m, qpos, qvel, active, obc_all, imp);
  assert(imp.converged && "the impact impulse: its sweeps ran out before it converged");
  if (imp.moved && m.impact_reposition) {
    displace(m, qpos, imp.dq.data());
    std::vector<std::vector<ObjCon14>> again;
    object_body_contacts(m, qpos, active, again);
    auto same = [](const ObjCon14& a, const ObjCon14& b) { return a.kind == b.kind && a.other == b.other && a.c.slot == b.c.slot; };
    std::vector<std::vector<unsigned char>> fired(nob);
    for (int i = 0; i < nob; ++i) {
      fired[i].assign(again[i].size(), 0);
      for (size_t c = 0; c < again[i].size(); ++c)
        for (size_t c0 = 0; c0 < obc_all[i].size(); ++c0)
          if (imp.con_fired[i][c0] && same(again[i][c], obc_all[i][c0])) fired[i][c] = 1;
    }
    obc_all = std::move(again);
    imp.con_fired = std::move(fired);
  }
  if (impact) *impact = imp;
  std::vector<std::vector<ObjCon14>> obc(nob);   // the coupling contacts of the soft solve: the fired ones (no longer closing) left out
  int nc = 0;
  for (int i = 0; i < nob; ++i)
    for (size_t c = 0; c < obc_all[i].size(); ++c)
      if (!imp.con_fired[i][c]) { obc[i].push_back(obc_all[i][c]); ++nc; }
  if (ncoupled) *ncoupled = 0;
  const std::vector<unsigned char>* ff = imp.nfired ? &imp.floor_fired : nullptr;
  const double* dv = imp.nfired ? imp.dv.data() : nullptr;   // the impact's velocity change (impact_phase: the ordering)
  if (nc == 0) {   // every part its own island: the stage-2 path
    const Stats14 st = substep(m, qpos, qvel, warm, tau_ext, foot_friction, nullptr, nullptr, dv);
    if (!m.objects.empty()) objects_substep(m, qpos, qvel, warm, active, nullptr, ff, dv);
    return st;
  }
  const Islands14 isl = islands(m, obc);
  if (ncoupled) *ncoupled = static_cast<int>(isl.body.size());
  const double h = m.timestep;
  auto solve_island = [&](Island14& is) {
    newton::Problem pr;
    pr.nv = is.n; pr.nefc = static_cast<int>(is.aref.size()); pr.M = is.M.data(); pr.qfrc_smooth = is.qfrc.data();
    pr.qacc_smooth = is.qacc_s.data(); pr.J = is.J.data(); pr.aref = is.aref.data(); pr.D = is.D.data();
    pr.iterations = m.iterations; pr.ls_iterations = m.ls_iterations; pr.tolerance = m.tolerance; pr.ls_tolerance = m.ls_tolerance;
    pr.ncone = static_cast<int>(is.cone_row0.size());
    if (pr.ncone) { pr.cone_row0 = is.cone_row0.data(); pr.cone_mu = is.cone_mu.data(); pr.cone_fric = is.cone_fric.data(); }
    return newton::solve(pr, is.w0.data());
  };
  auto integrate_members = [&](const Island14& is, const newton::Result& res, int nv0) {   // as objects_substep's
    for (size_t ci = 0; ci < is.cpl.size(); ++ci) {
      const Object14& o = m.objects[is.cpl[ci]];
      const int base = nv0 + 6 * static_cast<int>(ci);
      double* q = qpos + o.qadr;
      double* v = qvel + o.dadr;
      for (int k = 0; k < 6; ++k) {
        v[k] = (dv ? v[k] + dv[m.nv + 6 * is.cpl[ci] + k] : v[k]) + h * res.qacc[base + k];
        warm[o.dadr + k] = res.qacc[base + k];
      }
      for (int k = 0; k < 3; ++k) q[k] += h * v[k];
      quat_integrate(q + 3, v + 3, h);
    }
  };
  // the objects in no island take their own substep (copies of the state before any island's integration)
  std::vector<unsigned char> rest(nob, 0), inisl(nob, 0);
  for (const int i : isl.body) inisl[i] = 1;
  for (const auto& g : isl.objs) for (const int i : g) inisl[i] = 1;
  for (int i = 0; i < nob; ++i) rest[i] = (active ? active[i] : 1) && !inisl[i];
  std::vector<double> qs(qpos, qpos + m.nq_all()), vs(qvel, qvel + m.nv_all()), ws(warm, warm + m.nv_all());
  Stats14 st;
  if (isl.body.empty()) {
    st = substep(m, qpos, qvel, warm, tau_ext, foot_friction, nullptr, nullptr, dv);
  } else {
    Island14 is;
    build_island(m, qpos, qvel, warm, tau_ext, foot_friction, obc, is, ff, isl.body, true, dv);
    const newton::Result res = solve_island(is);
    st.ncon = static_cast<int>(is.con.size()); st.nefc = is.rb.n; st.niter = res.niter; st.warm_used = res.warm_used; st.ran_out = res.ran_out;
    for (int r = 0; r < is.rb.n; ++r) st.nlim += is.rb.type[r] == kRowLimit;
    for (int i = 0; i < nv; ++i) qvel[i] = (dv ? qvel[i] + dv[i] : qvel[i]) + h * res.qacc[i];   // the body's integration, as substep()'s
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
    for (int i = 0; i < nv; ++i) warm[i] = res.qacc[i];
    integrate_members(is, res, nv);
  }
  for (const auto& g : isl.objs) {   // the islands of objects alone
    Island14 is;
    build_island(m, qpos, qvel, warm, nullptr, foot_friction, obc, is, ff, g, false, dv);
    integrate_members(is, solve_island(is), 0);
  }
  {   // the rest, masked to themselves (an inactive object keeps its state and gets warm 0, as objects_substep does)
    objects_substep(m, qs.data(), vs.data(), ws.data(), rest.data(), nullptr, ff, dv);
    for (int i = 0; i < nob; ++i) {
      if (!rest[i] && (active && !active[i])) {   // inactive: warm 0
        for (int k = 0; k < 6; ++k) warm[m.objects[i].dadr + k] = 0.0;
        continue;
      }
      if (!rest[i]) continue;
      const Object14& o = m.objects[i];
      for (int k = 0; k < 7; ++k) qpos[o.qadr + k] = qs[o.qadr + k];
      for (int k = 0; k < 6; ++k) { qvel[o.dadr + k] = vs[o.dadr + k]; warm[o.dadr + k] = ws[o.dadr + k]; }
    }
  }
  return st;
}

}  // namespace js::soft::x14
