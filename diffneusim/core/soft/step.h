#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, Dual, float), restructured for the G1 soft law and the GPU path. See core/soft/NOTICE.md.
// D16 C1 (2026-11-02): one substep of the soft law, MuJoCo 3.16.0's mj_step for the G1 scene (implicitfast;
// LAW_SPEC_MUJOCO316.md "The implicitfast step", "Position servos and forcerange"), f64, and the control step (decimation
// substeps with ctrl held). Order: mj_kinematics, M, collision, rows (with the reference), qfrc_bias, actuator force
// (clamped to forcerange before qacc_smooth), qacc_smooth = M^-1 (qfrc_actuator - qfrc_bias), the Newton solve, then
// implicitfast: (M + h kd on the unclamped actuated dofs) qacc_imp = qfrc_smooth + qfrc_constraint, qvel += h qacc_imp,
// qpos integrated with the new qvel (mju_quatIntegrate for the free root, body-frame angular velocity), and
// qacc_warmstart = the solver's qacc.
#include <algorithm>
#include <cmath>
#include <vector>

#include "kin.h"
#include "newton.h"
#include "rows.h"

namespace js::soft {

struct SoftActuator { int dof, qadr; double kp, kd, lo, hi; bool forcelimited; };

struct SoftModel {
  std::vector<SoftBody> bodies;
  std::vector<SoftGeom> geoms;
  std::vector<SoftPair> pairs;
  std::vector<SoftJoint> joints;
  std::vector<SoftActuator> actuators;   // MuJoCo actuator order (ctrl index)
  std::vector<double> armature, dof_invweight0;
  double gravity[3] = {0, 0, -9.81};
  double timestep = 0.005, impratio = 1, tolerance = 1e-8, ls_tolerance = 0.01;
  int iterations = 10, ls_iterations = 20, nq = 0, nv = 0;
};

// dec_hash: a fingerprint of the substep's discrete decisions (the contact list's (pair, slot), the solver's active set, the
// actuator clamps), so a finite-difference stencil can tell whether it crossed a decision boundary (C2's positive control)
// One substep's tape record (the format agreed with engine B, 2026-11-02 09:4x: NablaEngine's record + min_nu), f64 on the CPU
// reference: the substep's input state, the solver's a*, a_adv = qH^-1 (qfrc_smooth + qfrc_constraint) (qvel' = qvel + h a_adv),
// the decisions (contact table in row order, the rows' quadratic zone, the actuator clamps) and the two factors the adjoint
// needs: L_H (H = M + sum_active D J'J at the final zones) and L_Q (qH = M + h kd on the unclamped actuated dofs), lower
// triangles, full nv x nv storage here (the GPU record packs them). min_nu: the smallest core distance of a sphere / capsule
// self contact (+inf without one), for the frozen-normal rule.
struct SubstepTape {
  std::vector<double> q, v, a_star, a_adv, L_H, L_Q;
  std::vector<double> M, qfrc_smooth, qacc_smooth;   // the solve's inputs besides the rows (for L3, the parallelization 1)
  std::vector<int> zone, clamp, con_pair, con_slot;
  int ncon = 0, nefc = 0, nlim = 0, niter = 0;
  bool warm_used = false, ran_out = false, stalled = false;   // the solver's exits (newton::Result), the record's flags
  double min_nu = 1e300;
};

struct SubstepStats { int ncon = 0, nefc = 0, niter = 0, nclamped = 0; bool warm_used = false; unsigned long long dec_hash = 0; };
inline void hash_mix(unsigned long long& h, unsigned long long v) { h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2); }

// mju_quatIntegrate (engine_util_spatial.c:233-242): quat <- normalize4(quat) * axisangle(vel / |vel|, h |vel|)
inline void quat_integrate(double* quat, const double* vel, double h) {
  double axis[3] = {vel[0], vel[1], vel[2]};
  V3<double> a{axis[0], axis[1], axis[2]};
  const double n = normalize3(a);
  const double angle = h * n;
  double qrot[4] = {1, 0, 0, 0};
  if (angle != 0) {
    const double s = std::sin(0.5 * angle);
    qrot[0] = std::cos(0.5 * angle); qrot[1] = a.x * s; qrot[2] = a.y * s; qrot[3] = a.z * s;
  }
  quat_normalize(quat);
  double r[4];
  quat_mul(quat, qrot, r);
  for (int k = 0; k < 4; ++k) quat[k] = r[k];
}

// the smooth dynamics of one state, the first half of a substep (and of the hand's CPU reference): the frames X, qM with
// armature (full nv x nv), the actuator clamps, qfrc_smooth = qfrc_actuator - qfrc_bias, qacc_smooth = M^-1 qfrc_smooth
struct SmoothTerms {
  std::vector<BodyState<double>> X;
  std::vector<double> M, qfrc_smooth, qacc_smooth;
  std::vector<char> clamped;
  int nclamped = 0;
};

inline void smooth_terms(const SoftModel& m, const double* qpos, const double* qvel, const double* ctrl, SmoothTerms& o) {
  const int nb = static_cast<int>(m.bodies.size()), nv = m.nv;
  o.X.assign(nb, BodyState<double>{});
  fk(m.bodies.data(), nb, qpos, o.X.data());
  o.M.assign(static_cast<size_t>(nv) * nv, 0.0);
  std::vector<double> bias_(nv), jp(3 * nv), jr(3 * nv), w(3 * nb), al(3 * nb), vo(3 * nb), ao(3 * nb);
  mass_matrix(m.bodies.data(), nb, o.X.data(), nv, m.armature.data(), o.M.data(), jp.data(), jr.data());
  bias(m.bodies.data(), nb, o.X.data(), nv, qvel, m.gravity, bias_.data(), jp.data(), jr.data(), w.data(), al.data(),
       vo.data(), ao.data());
  // actuators: force = kp ctrl - kp q - kd qvel, clipped to forcerange (mju_clip); clamped iff force <= lo || >= hi
  std::vector<double> qfrc_act(nv, 0.0);
  o.clamped.assign(nv, 0);
  o.nclamped = 0;
  for (size_t u = 0; u < m.actuators.size(); ++u) {
    const SoftActuator& a = m.actuators[u];
    double f = a.kp * ctrl[u] + (0 + (-a.kp) * qpos[a.qadr] + (-a.kd) * qvel[a.dof]);
    if (a.forcelimited) {
      f = f < a.lo ? a.lo : (f > a.hi ? a.hi : f);
      if (f <= a.lo || f >= a.hi) { o.clamped[a.dof] = 1; ++o.nclamped; }
    }
    qfrc_act[a.dof] += f;
  }
  o.qfrc_smooth.assign(nv, 0.0);
  o.qacc_smooth.assign(nv, 0.0);
  std::vector<double> LM(o.M);
  for (int i = 0; i < nv; ++i) o.qfrc_smooth[i] = qfrc_act[i] - bias_[i];
  newton::chol_factor(LM.data(), nv, kMinVal);
  newton::chol_solve(LM.data(), o.qacc_smooth.data(), o.qfrc_smooth.data(), nv);
}

// one substep in place on (qpos, qvel, warm); ctrl [nu]; foot_friction < 0: the exported value
inline SubstepStats substep(const SoftModel& m, double* qpos, double* qvel, double* warm, const double* ctrl,
                            double foot_friction, SubstepTape* tape = nullptr) {
  const int nb = static_cast<int>(m.bodies.size()), nv = m.nv;
  SubstepStats st;
  SmoothTerms sm_;
  smooth_terms(m, qpos, qvel, ctrl, sm_);
  const std::vector<BodyState<double>>& X = sm_.X;
  const std::vector<double>& M = sm_.M;
  const std::vector<double>& qfrc_smooth = sm_.qfrc_smooth;
  const std::vector<double>& qacc_smooth = sm_.qacc_smooth;
  const std::vector<char>& clamped = sm_.clamped;
  st.nclamped = sm_.nclamped;
  // contacts, rows, solve
  std::vector<SoftContact<double>> con;
  collide_all(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()), X.data(),
              foot_friction, con);
  Rows<double> rows;
  make_rows(m.bodies.data(), X.data(), nv, m.dof_invweight0.data(), m.joints.data(), static_cast<int>(m.joints.size()),
            m.geoms.data(), m.pairs.data(), con, qpos, qvel, m.timestep, m.impratio, rows);
  newton::Problem pr;
  pr.nv = nv; pr.nefc = rows.n; pr.M = M.data(); pr.qfrc_smooth = qfrc_smooth.data(); pr.qacc_smooth = qacc_smooth.data();
  pr.J = rows.J.data(); pr.aref = rows.aref.data(); pr.D = rows.D.data();
  pr.iterations = m.iterations; pr.ls_iterations = m.ls_iterations; pr.tolerance = m.tolerance;
  pr.ls_tolerance = m.ls_tolerance;
  const newton::Result res = newton::solve(pr, warm);
  st.ncon = static_cast<int>(con.size()); st.nefc = rows.n; st.niter = res.niter; st.warm_used = res.warm_used;
  for (const SoftContact<double>& c : con) hash_mix(st.dec_hash, static_cast<unsigned long long>(c.pair) * 4 + c.slot);
  hash_mix(st.dec_hash, 0xA11CEULL);
  for (int r = 0; r < rows.n; ++r) hash_mix(st.dec_hash, static_cast<unsigned long long>(r) * 2 + (res.state[r] == newton::kQuadratic));
  hash_mix(st.dec_hash, 0xC1A3ULL);
  for (int i = 0; i < nv; ++i) if (clamped[i]) hash_mix(st.dec_hash, static_cast<unsigned long long>(i));
  // implicitfast: qH = M + h kd (unclamped actuated dofs); qacc_imp = qH^-1 (qfrc_smooth + qfrc_constraint)
  const double h = m.timestep;
  std::vector<double> qH(M), rhs(nv), qacc_imp(nv);
  for (const SoftActuator& a : m.actuators)
    if (!clamped[a.dof]) qH[static_cast<size_t>(a.dof) * nv + a.dof] += h * a.kd;
  for (int i = 0; i < nv; ++i) rhs[i] = qfrc_smooth[i] + res.qfrc_constraint[i];
  newton::chol_factor(qH.data(), nv, kMinVal);
  newton::chol_solve(qH.data(), qacc_imp.data(), rhs.data(), nv);
  if (tape) {   // the record, before the state advances
    tape->q.assign(qpos, qpos + m.nq); tape->v.assign(qvel, qvel + nv);
    tape->a_star = res.qacc; tape->a_adv = qacc_imp; tape->L_H = res.L; tape->L_Q = qH;
    tape->M = M; tape->qfrc_smooth = qfrc_smooth; tape->qacc_smooth = qacc_smooth;
    tape->zone.assign(rows.n, 0);
    for (int r = 0; r < rows.n; ++r) tape->zone[r] = res.state[r] == newton::kQuadratic;
    tape->clamp.assign(clamped.begin(), clamped.end());
    tape->con_pair.clear(); tape->con_slot.clear();
    tape->min_nu = 1e300;
    for (const SoftContact<double>& c : con) {
      tape->con_pair.push_back(c.pair); tape->con_slot.push_back(c.slot);
      const SoftPair& pr = m.pairs[c.pair];
      const SoftGeom &g1 = m.geoms[pr.g1], &g2 = m.geoms[pr.g2];
      if (g1.type != 0 && g2.type != 0)   // a self contact of two sphere / capsule cores: dist + both radii
        tape->min_nu = std::min(tape->min_nu, c.dist + g1.size[0] + g2.size[0]);
    }
    tape->ncon = static_cast<int>(con.size()); tape->nefc = rows.n; tape->niter = res.niter;
    tape->warm_used = res.warm_used; tape->ran_out = res.ran_out; tape->stalled = res.stalled;
    tape->nlim = 0;
    for (int r = 0; r < rows.n; ++r) tape->nlim += rows.type[r] == kRowLimit;
  }
  // mj_advance: qvel += h qacc_imp; positions with the new qvel; warm start = the solver's qacc
  for (int i = 0; i < nv; ++i) qvel[i] += h * qacc_imp[i];
  for (int b = 1; b < nb; ++b) {
    const SoftBody& bd = m.bodies[b];
    if (bd.jnt_type == kJntFree) {
      for (int k = 0; k < 3; ++k) qpos[bd.qadr + k] += h * qvel[bd.dadr + k];
      quat_integrate(qpos + bd.qadr + 3, qvel + bd.dadr + 3, h);
    } else if (bd.jnt_type == kJntHinge) {
      qpos[bd.qadr] += h * qvel[bd.dadr];
    }
  }
  for (int i = 0; i < nv; ++i) warm[i] = res.qacc[i];
  return st;
}

}  // namespace js::soft
