#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, Dual, float), restructured for the G1 soft law and the GPU path. See core/soft/NOTICE.md.
// D16 C1 (2026-11-02): the soft law's constraint rows for one state, MuJoCo 3.16.0's mj_makeConstraint for the
// G1 scene (LAW_SPEC_MUJOCO316.md: row order, joint limits, contacts, diagApprox, impedance, reference): geom poses, the
// colliders over the exported candidate pairs, then the rows in MuJoCo's order (limits by joint, lower side first; then the
// contacts in contact order: condim 1 one frictionless row, condim 3 four pyramid edges), each with J (dense, nv), pos,
// margin, diagA, imp, R, D, K, B and aref. Templated on the scalar (C2's Dual evaluates the rows at a fixed contact set:
// `fixed` replays a recorded contact list instead of colliding).
#include <vector>

#include "collide.h"
#include "kin.h"

namespace js::soft {

struct SoftGeom { int body, type; double size[3], pos[3], quat[4]; };
struct SoftPair {
  int g1, g2, condim, foot;    // foot: a foot geom whose per-world friction overrides the pair's (-1: none)
  double friction[3], solref[2], solimp[5], margin, gap;
};
struct SoftJoint { int dof, qadr; bool limited; double range[2], solref[2], solimp[5], margin; };

enum RowType { kRowLimit = 3, kRowFrictionless = 5, kRowPyramidal = 6 };   // mjtConstraint (mjtype.h:538-548, 3.16.0)

// one contact (the rows' source), MuJoCo's mjContact fields the law reads
template <class S> struct SoftContact {
  int pair, slot, condim;
  S dist;
  V3<S> pos, frame[3];
  double mu;                   // friction[0] after the foot override and mjMINMU (pyramid edges use it for both tangents)
  double solref[2], solimp[5], includemargin;
};

template <class S> struct Rows {
  int nv = 0, n = 0;
  std::vector<int> type, id;              // id: joint index (limit) or contact index
  std::vector<S> J, pos, aref, R, D, imp; // J row-major n x nv
  std::vector<double> margin, diagA, K, B;
  void clear(int nv_) { nv = nv_; n = 0; type.clear(); id.clear(); J.clear(); pos.clear(); aref.clear(); R.clear(); D.clear();
                        imp.clear(); margin.clear(); diagA.clear(); K.clear(); B.clear(); }
  S* add(int t, int i, S p, double mg, double dA) {
    type.push_back(t); id.push_back(i); pos.push_back(p); margin.push_back(mg); diagA.push_back(dA);
    aref.push_back(S(0)); R.push_back(S(0)); D.push_back(S(0)); imp.push_back(S(0)); K.push_back(0); B.push_back(0);
    J.resize(static_cast<size_t>(n + 1) * nv, S(0));
    return J.data() + static_cast<size_t>(n++) * nv;
  }
};

// the geom's world pose: xpos = xpos_b + xmat_b pos; R = quat2mat(xquat_b * quat) (mj_kinematics' geom loop)
template <class S> DN_HOST_DEVICE GeomPose<S> geom_pose(const BodyState<S>& x, const SoftGeom& g) {
  GeomPose<S> gp;
  S t[3];
  mat_vec(x.xmat, g.pos, t);
  gp.p = V3<S>{x.xpos[0] + t[0], x.xpos[1] + t[1], x.xpos[2] + t[2]};
  S gq[4] = {S(g.quat[0]), S(g.quat[1]), S(g.quat[2]), S(g.quat[3])}, q[4];
  quat_mul(x.xquat, gq, q);
  quat_to_mat(q, gp.R);
  return gp;
}

// the contacts of one state over every candidate pair, in pair order then collider order; a contact is kept (and makes
// rows) iff dist < includemargin (mj_collision's exclude test, :1865). foot_friction < 0: the exported value.
template <class S>
void collide_all(const SoftGeom* geoms, int ng, const SoftPair* pairs, int np, const BodyState<S>* X, double foot_friction,
                 std::vector<SoftContact<S>>& out) {
  std::vector<GeomPose<S>> gp(ng);
  for (int g = 0; g < ng; ++g) gp[g] = geom_pose(X[geoms[g].body], geoms[g]);
  out.clear();
  for (int i = 0; i < np; ++i) {
    const SoftPair& pr = pairs[i];
    const SoftGeom &a = geoms[pr.g1], &b = geoms[pr.g2];
    PreContact<S> pc[4];
    const int n = collide(pc, pr.margin + pr.gap, a.type, gp[pr.g1], a.size, b.type, gp[pr.g2], b.size);
    for (int k = 0; k < n; ++k) {
      if (!(pc[k].dist < pr.margin)) continue;
      SoftContact<S> c;
      c.pair = i; c.slot = pc[k].slot; c.condim = pr.condim; c.dist = pc[k].dist; c.pos = pc[k].pos;
      make_frame(pc[k].normal, pc[k].tangent, c.frame);
      const double f0 = (pr.foot >= 0 && foot_friction >= 0) ? foot_friction : pr.friction[0];
      c.mu = smax(1e-5, f0);   // mj_assignFriction's mjMINMU
      for (int j = 0; j < 2; ++j) c.solref[j] = pr.solref[j];
      for (int j = 0; j < 5; ++j) c.solimp[j] = pr.solimp[j];
      c.includemargin = pr.margin;
      out.push_back(c);
    }
  }
}

// geom index -> its row in the geom table, for the bodies: the contact's two bodies are the pair's geoms' bodies
// the rows of one state (mj_instantiateLimit, mj_instantiateContact, mj_diagApprox, mj_makeImpedance,
// mj_referenceConstraint). ref: the scene's timestep (refsafe) and impratio.
template <class S>
void make_rows(const SoftBody* B, const BodyState<S>* X, int nv, const double* dof_invweight0, const SoftJoint* joints,
               int nj, const SoftGeom* geoms, const SoftPair* pairs, const std::vector<SoftContact<S>>& con,
               const S* qpos, const S* qvel, double timestep, double impratio, Rows<S>& rows) {
  assert(nv <= 64 && "make_rows: the contact Jacobian scratch holds 64 dofs");
  rows.clear(nv);
  // limits: joints in order, the lower side then the upper; a row iff dist < margin (strict)
  for (int j = 0; j < nj; ++j) {
    const SoftJoint& jt = joints[j];
    if (!jt.limited) continue;
    for (int side = -1; side <= 1; side += 2) {
      const S q = qpos[jt.qadr];
      const S dist = side < 0 ? q - S(jt.range[0]) : S(jt.range[1]) - q;
      if (!(dist < jt.margin)) continue;
      S* J = rows.add(kRowLimit, j, dist, jt.margin, dof_invweight0[jt.dof]);
      J[jt.dof] = S(side < 0 ? 1.0 : -1.0);
      const int r = rows.n - 1;
      const SolParam sp = sol_param(jt.solref, jt.solimp, timestep);
      const KB kb = stiffness_damping(sp, false);
      rows.K[r] = kb.K; rows.B[r] = kb.B;
    }
  }
  // contacts
  std::vector<S> jp1(3 * nv), jp2(3 * nv);
  for (size_t c = 0; c < con.size(); ++c) {
    const SoftContact<S>& ct = con[c];
    const SoftPair& pr = pairs[ct.pair];
    const int b1 = geoms[pr.g1].body, b2 = geoms[pr.g2].body;
    const S p[3] = {ct.pos.x, ct.pos.y, ct.pos.z};
    point_jacobian(B, X, nv, b2, p, jp2.data(), static_cast<S*>(nullptr));
    point_jacobian(B, X, nv, b1, p, jp1.data(), static_cast<S*>(nullptr));
    // frame rows of (J2 - J1): normal, t1, t2
    S jc[3][64];
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < nv; ++i) {
        const S dx = jp2[i] - jp1[i], dy = jp2[nv + i] - jp1[nv + i], dz = jp2[2 * nv + i] - jp1[2 * nv + i];
        jc[d][i] = ct.frame[d].x * dx + ct.frame[d].y * dy + ct.frame[d].z * dz;
      }
    const double tran = B[b1].invweight0[0] + B[b2].invweight0[0];
    const SolParam sp = sol_param(ct.solref, ct.solimp, timestep);
    const KB kb = stiffness_damping(sp, false);
    if (ct.condim == 1) {
      S* J = rows.add(kRowFrictionless, static_cast<int>(c), ct.dist, ct.includemargin, tran);
      for (int i = 0; i < nv; ++i) J[i] = jc[0][i];
      rows.K[rows.n - 1] = kb.K; rows.B[rows.n - 1] = kb.B;
    } else {
      assert(ct.condim == 3 && "the G1 law: condim 1 or 3");
      for (int k = 1; k < 3; ++k)
        for (int s = 0; s < 2; ++s) {   // J_n + mu J_tk, then J_n - mu J_tk; diagA = tran + mu^2 tran
          S* J = rows.add(kRowPyramidal, static_cast<int>(c), ct.dist, ct.includemargin, tran + ct.mu * ct.mu * tran);
          const S sg = S(s == 0 ? ct.mu : -ct.mu);
          for (int i = 0; i < nv; ++i) J[i] = jc[0][i] + sg * jc[k][i];
          rows.K[rows.n - 1] = kb.K; rows.B[rows.n - 1] = kb.B;
        }
    }
  }
  // impedance, R (the pyramid pass), D, aref
  for (int r = 0; r < rows.n; ++r) {
    const double* solimp = rows.type[r] == kRowLimit ? joints[rows.id[r]].solimp : con[rows.id[r]].solimp;
    const SolParam sp = rows.type[r] == kRowLimit ? sol_param(joints[rows.id[r]].solref, solimp, timestep)
                                                  : sol_param(con[rows.id[r]].solref, solimp, timestep);
    rows.imp[r] = impedance(sp.imp, rows.pos[r], rows.margin[r]);
    rows.R[r] = regularizer(rows.imp[r], rows.diagA[r]);
  }
  for (int r = 0; r < rows.n;) {
    if (rows.type[r] == kRowPyramidal) {   // the four rows of one contact share Rpy = 2 mu^2 R[first]
      const S Rpy = pyramid_regularizer(rows.R[r], con[rows.id[r]].mu, impratio);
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

}  // namespace js::soft
