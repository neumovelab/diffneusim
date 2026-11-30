#pragma once
// D16 C1 (2026-11-02): the soft law's own kinematics and smooth dynamics, in MuJoCo's coordinates (qpos = [root
// pos, root quat wxyz, hinges in MuJoCo's joint order]; qvel = [v_world of the root origin, w_body, hinges]), from the model
// data tools/d16/export_soft_law.py exports. The CPU f64 reference of the law and of its derivative (C2, S = Dual); the
// GPU path (L1) computes the same quantities lane-parallel and is gated against this.
//   fk            mj_kinematics for a free root and hinges at body origins (jnt_pos 0): xpos, xquat, xmat, xipos, ximat
//   point_jacobian the translational Jacobian of a point on a body: the free dofs [I | (R e_k) x (p - x_root)], a hinge
//                 a_world x (p - x_anchor) for every hinge on the body's chain, 0 elsewhere (mj_jac's columns)
//   mass_matrix   M = sum_b Jp_b(com)' m_b Jp_b(com) + Jr_b' I_b Jr_b, plus the dof armature on the diagonal (MuJoCo's qM)
//   bias          qfrc_bias = C(q, qvel) qvel + g(q): Newton-Euler at qacc = 0 in the world frame, gravity as the root's
//                 base acceleration, mapped to dofs by the same Jacobians (sum_b Jp_b' f_b + Jr_b' n_b)
// The formulation is the plain world-frame one, not MuJoCo's com-based cdof / cinert; the two agree to roundoff, which the
// reference corpus gates (M and qfrc_bias per state).
#include <cassert>

#include "diffneusim/macros.h"
#include "../math/so3.h"
#include "impedance.h"

namespace js::soft {

constexpr int kJntFree = 0, kJntHinge = 3;   // mjtJoint

struct SoftBody {
  int parent, jnt_type, qadr, dadr;          // jnt_type -1: no joint (world, static bodies)
  double pos[3], quat[4], ipos[3], iquat[4], mass, inertia[3], axis[3], invweight0[2];
};

template <class S> struct BodyState {
  S xpos[3], xquat[4], xmat[9], xipos[3], ximat[9];
};

// --- small fixed-size helpers (MuJoCo's mju_* order of operations where it matters to roundoff only) ---
template <class S> DN_HOST_DEVICE void quat_mul(const S* a, const S* b, S* r) {   // mju_mulQuat
  const S r0 = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  const S r1 = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  const S r2 = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  const S r3 = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
  r[0] = r0; r[1] = r1; r[2] = r2; r[3] = r3;
}
template <class S> DN_HOST_DEVICE void quat_normalize(S* q) {   // mju_normalize4: rescale only if |norm - 1| > MINVAL
  using so3::js_sqrt;
  using L = lit_t<S>;   // float on the f32 path (no FP64 compare there, the 2026-11-02 count in k_post); double otherwise, unchanged
  const S n = js_sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (n < L(kMinVal)) { q[0] = S(1); q[1] = q[2] = q[3] = S(0); return; }
  const S d = n - S(1);
  if (d > L(kMinVal) || d < -L(kMinVal)) { const S inv = S(1) / n; for (int k = 0; k < 4; ++k) q[k] = q[k] * inv; }
}
template <class S> DN_HOST_DEVICE void quat_to_mat(const S* q, S* R) {   // mju_quat2Mat, row-major
  const S q00 = q[0] * q[0], q01 = q[0] * q[1], q02 = q[0] * q[2], q03 = q[0] * q[3];
  const S q11 = q[1] * q[1], q12 = q[1] * q[2], q13 = q[1] * q[3], q22 = q[2] * q[2], q23 = q[2] * q[3], q33 = q[3] * q[3];
  R[0] = q00 + q11 - q22 - q33; R[4] = q00 - q11 + q22 - q33; R[8] = q00 - q11 - q22 + q33;
  R[1] = S(2) * (q12 - q03); R[2] = S(2) * (q13 + q02);
  R[3] = S(2) * (q12 + q03); R[5] = S(2) * (q23 - q01);
  R[6] = S(2) * (q13 - q02); R[7] = S(2) * (q23 + q01);
}
template <class S, class T> DN_HOST_DEVICE void mat_vec(const S* R, const T* v, S* r) {   // r = R v
  for (int i = 0; i < 3; ++i) r[i] = R[3 * i] * S(v[0]) + R[3 * i + 1] * S(v[1]) + R[3 * i + 2] * S(v[2]);
}
// x == 0 on the value (our Dual has no ==; it compares on the value, dual.h)
template <class S> DN_HOST_DEVICE bool is_zero(S x) { return !(x < 0.0) && !(x > 0.0); }
template <class S> DN_HOST_DEVICE void cross3(const S* a, const S* b, S* r) {
  const S r0 = a[1] * b[2] - a[2] * b[1], r1 = a[2] * b[0] - a[0] * b[2], r2 = a[0] * b[1] - a[1] * b[0];
  r[0] = r0; r[1] = r1; r[2] = r2;
}

// mj_kinematics for the law's tree: bodies in topological order (parent < body), body 0 the world
template <class S>
DN_HOST_DEVICE void fk(const SoftBody* B, int nb, const S* qpos, BodyState<S>* X) {
  for (int k = 0; k < 3; ++k) { X[0].xpos[k] = S(0); X[0].xipos[k] = S(0); }
  X[0].xquat[0] = S(1); X[0].xquat[1] = X[0].xquat[2] = X[0].xquat[3] = S(0);
  quat_to_mat(X[0].xquat, X[0].xmat);
  for (int k = 0; k < 9; ++k) X[0].ximat[k] = X[0].xmat[k];
  for (int b = 1; b < nb; ++b) {
    const SoftBody& bd = B[b];
    BodyState<S>& x = X[b];
    if (bd.jnt_type == kJntFree) {   // the free joint sets the frame from qpos (the body's pos / quat are ignored)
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
      if (bd.jnt_type == kJntHinge) {   // quat = quat * axisangle(axis, q): the hinge at the body origin
        using so3::js_sin; using so3::js_cos;
        const S half = qpos[bd.qadr] * S(0.5);
        const S sh = js_sin(half);
        S ql[4] = {js_cos(half), S(bd.axis[0]) * sh, S(bd.axis[1]) * sh, S(bd.axis[2]) * sh};
        S tmp[4];
        quat_mul(x.xquat, ql, tmp);
        for (int k = 0; k < 4; ++k) x.xquat[k] = tmp[k];
      } else {
        assert(bd.jnt_type == -1 && "fk: free, hinge or no joint");
      }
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

// the world axis of dof d's motion and the anchor it rotates about: hinge (axis_world, xpos of its body); the free root's
// rotation dofs (R_root e_k, xpos root); the free root's translation dofs return translational = true
template <class S> struct DofMotion { bool translational; S w[3]; const S* anchor; };

// the dofs on body b's chain to the root, nearest first, written to chain[] (n returned)
DN_HOST_DEVICE inline int body_chain_dofs(const SoftBody* B, int b, int* chain) {
  int n = 0;
  for (; b > 0; b = B[b].parent) {
    if (B[b].jnt_type == kJntHinge) chain[n++] = B[b].dadr;
    else if (B[b].jnt_type == kJntFree)
      for (int k = 5; k >= 0; --k) chain[n++] = B[b].dadr + k;
  }
  return n;
}

// translational (jp, 3 x nv row-major) and rotational (jr) Jacobians of point p on body b, zeroed then filled on b's chain
template <class S>
DN_HOST_DEVICE void point_jacobian(const SoftBody* B, const BodyState<S>* X, int nv, int b, const S* p, S* jp,
                                         S* jr) {
  for (int k = 0; k < 3 * nv; ++k) { jp[k] = S(0); if (jr) jr[k] = S(0); }
  for (; b > 0; b = B[b].parent) {
    const SoftBody& bd = B[b];
    const BodyState<S>& x = X[b];
    if (bd.jnt_type == kJntHinge) {
      S a[3], r[3], c[3];
      mat_vec(x.xmat, bd.axis, a);   // the hinge's world axis (the joint sits at the body origin)
      for (int k = 0; k < 3; ++k) r[k] = p[k] - x.xpos[k];
      cross3(a, r, c);
      for (int k = 0; k < 3; ++k) { jp[k * nv + bd.dadr] = c[k]; if (jr) jr[k * nv + bd.dadr] = a[k]; }
    } else if (bd.jnt_type == kJntFree) {
      S r[3];
      for (int k = 0; k < 3; ++k) r[k] = p[k] - x.xpos[k];
      for (int k = 0; k < 3; ++k) jp[k * nv + bd.dadr + k] = S(1);          // v_world
      for (int e = 0; e < 3; ++e) {                                            // w_body: the world axis R e_e
        S a[3] = {x.xmat[e], x.xmat[3 + e], x.xmat[6 + e]}, c[3];
        cross3(a, r, c);
        for (int k = 0; k < 3; ++k) { jp[k * nv + bd.dadr + 3 + e] = c[k]; if (jr) jr[k * nv + bd.dadr + 3 + e] = a[k]; }
      }
    }
  }
}

// MuJoCo's qM (dense, nv x nv row-major): sum over bodies of the COM Jacobians against mass and world inertia, + armature
template <class S>
DN_HOST_DEVICE void mass_matrix(const SoftBody* B, int nb, const BodyState<S>* X, int nv, const double* armature,
                                      S* M, S* jp, S* jr) {
  for (int k = 0; k < nv * nv; ++k) M[k] = S(0);
  for (int b = 1; b < nb; ++b) {
    if (B[b].mass == 0 && B[b].inertia[0] == 0 && B[b].inertia[1] == 0 && B[b].inertia[2] == 0) continue;
    point_jacobian(B, X, nv, b, X[b].xipos, jp, jr);
    // world inertia I = ximat diag(inertia) ximat'
    S I[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        S s = S(0);
        for (int k = 0; k < 3; ++k) s = s + X[b].ximat[3 * i + k] * S(B[b].inertia[k]) * X[b].ximat[3 * j + k];
        I[3 * i + j] = s;
      }
    for (int i = 0; i < nv; ++i) {
      S ji[3] = {jp[i], jp[nv + i], jp[2 * nv + i]}, ri[3] = {jr[i], jr[nv + i], jr[2 * nv + i]};
      if (is_zero(ji[0]) && is_zero(ji[1]) && is_zero(ji[2]) && is_zero(ri[0]) && is_zero(ri[1]) && is_zero(ri[2])) continue;
      S Iri[3];
      mat_vec(I, ri, Iri);
      for (int j = 0; j < nv; ++j) {
        const S lin = S(B[b].mass) * (ji[0] * jp[j] + ji[1] * jp[nv + j] + ji[2] * jp[2 * nv + j]);
        const S rot = Iri[0] * jr[j] + Iri[1] * jr[nv + j] + Iri[2] * jr[2 * nv + j];
        M[i * nv + j] = M[i * nv + j] + lin + rot;
      }
    }
  }
  for (int i = 0; i < nv; ++i) M[i * nv + i] = M[i * nv + i] + S(armature[i]);
}

// qfrc_bias = C(q, qvel) qvel + g(q) (MuJoCo's sign: M qacc + qfrc_bias = applied forces). Newton-Euler at qacc = 0, world
// frame: per body its angular velocity w, angular acceleration al, origin velocity / acceleration, COM acceleration with
// the base acceleration -gravity; then f_b = m a_com, n_b = I al + w x (I w), mapped by the COM Jacobians.
template <class S>
DN_HOST_DEVICE void bias(const SoftBody* B, int nb, const BodyState<S>* X, int nv, const S* qvel,
                               const double* gravity, S* qfrc_bias, S* jp, S* jr, S* w, S* al, S* vo, S* ao) {
  // w, al, vo, ao: 3 nb each (scratch); body 0 at rest with the base acceleration -gravity
  for (int k = 0; k < 3; ++k) { w[k] = S(0); al[k] = S(0); vo[k] = S(0); ao[k] = S(0) - S(gravity[k]); }
  for (int i = 0; i < nv; ++i) qfrc_bias[i] = S(0);
  for (int b = 1; b < nb; ++b) {
    const SoftBody& bd = B[b];
    const BodyState<S>& x = X[b];
    const int p = bd.parent;
    S* wb = w + 3 * b; S* alb = al + 3 * b; S* vb = vo + 3 * b; S* ab = ao + 3 * b;
    const S* wp = w + 3 * p; const S* alp = al + 3 * p; const S* vp = vo + 3 * p; const S* ap = ao + 3 * p;
    if (bd.jnt_type == kJntFree) {   // root: w = R w_body, v_origin = v_world, accelerations 0 at qacc = 0 (+ base)
      S wbody[3] = {qvel[bd.dadr + 3], qvel[bd.dadr + 4], qvel[bd.dadr + 5]};
      mat_vec(x.xmat, wbody, wb);
      for (int k = 0; k < 3; ++k) { alb[k] = alp[k]; vb[k] = qvel[bd.dadr + k]; ab[k] = ap[k]; }
    } else {
      // the origin moves with the parent: r = x_b - x_p
      S r[3], t1[3], t2[3], t3[3];
      for (int k = 0; k < 3; ++k) r[k] = x.xpos[k] - X[p].xpos[k];
      cross3(wp, r, t1);
      for (int k = 0; k < 3; ++k) vb[k] = vp[k] + t1[k];
      cross3(alp, r, t2);
      cross3(wp, t1, t3);
      for (int k = 0; k < 3; ++k) ab[k] = ap[k] + t2[k] + t3[k];
      if (bd.jnt_type == kJntHinge) {
        S a[3], sq[3], c[3];
        mat_vec(x.xmat, bd.axis, a);
        for (int k = 0; k < 3; ++k) sq[k] = a[k] * qvel[bd.dadr];
        cross3(wp, sq, c);
        for (int k = 0; k < 3; ++k) { wb[k] = wp[k] + sq[k]; alb[k] = alp[k] + c[k]; }
      } else {
        for (int k = 0; k < 3; ++k) { wb[k] = wp[k]; alb[k] = alp[k]; }
      }
    }
    if (bd.mass == 0 && bd.inertia[0] == 0 && bd.inertia[1] == 0 && bd.inertia[2] == 0) continue;
    // COM acceleration a_c = a_o + al x rc + w x (w x rc), rc = xipos - xpos
    S rc[3], u1[3], u2[3], u3[3], ac[3];
    for (int k = 0; k < 3; ++k) rc[k] = x.xipos[k] - x.xpos[k];
    cross3(alb, rc, u1);
    cross3(wb, rc, u2);
    cross3(wb, u2, u3);
    for (int k = 0; k < 3; ++k) ac[k] = ab[k] + u1[k] + u3[k];
    S I[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        S s = S(0);
        for (int k = 0; k < 3; ++k) s = s + x.ximat[3 * i + k] * S(bd.inertia[k]) * x.ximat[3 * j + k];
        I[3 * i + j] = s;
      }
    S f[3], n[3], Iw[3], Ial[3], wIw[3];
    for (int k = 0; k < 3; ++k) f[k] = S(bd.mass) * ac[k];
    mat_vec(I, wb, Iw);
    mat_vec(I, alb, Ial);
    cross3(wb, Iw, wIw);
    for (int k = 0; k < 3; ++k) n[k] = Ial[k] + wIw[k];
    point_jacobian(B, X, nv, b, x.xipos, jp, jr);
    for (int i = 0; i < nv; ++i)
      qfrc_bias[i] = qfrc_bias[i] + jp[i] * f[0] + jp[nv + i] * f[1] + jp[2 * nv + i] * f[2] + jr[i] * n[0] +
                     jr[nv + i] * n[1] + jr[2 * nv + i] * n[2];
  }
}

}  // namespace js::soft
