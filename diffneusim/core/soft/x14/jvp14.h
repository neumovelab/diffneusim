#pragma once
// D16 14x C2 (2026-11-03; the request for the 14x adjoint): the 14x soft law's derivative, forward mode, in the
// design of core/soft/jvp.h (the G1's C2) on core/soft/x14/law14.h. One substep in Dual<double, K> (K input directions), the
// decisions held from the primal (double) substep: the contact list (pair, slot), the rows, the Newton solve's QUADRATIC set
// at the returned iterate a*.
//   Smooth parts are evaluated in Dual: fk, M, qfrc_bias, qfrc_passive (damping, toe springs, the hips' ball_rom), the
//   contacts (collide14: plane-ellipsoid and collide.h's colliders) and their rows (J, D, aref through the impedance), the
//   limits in law14's form (J = +-coef e_master).
//   The solve is differentiated through its optimality conditions at a* (the implicit function theorem):
//     F(a, theta) = M a - qfrc_smooth + sum_QUADRATIC J' D (J a - aref) = 0,  da* = -H^-1 dF/dtheta,  H = M + sum D J'J,
//   with H's factor from the primal solve (no rows: a* = M^-1 qfrc_smooth as a linear solve).
//   Then law14's Euler (MuscleMimic's integrator): qvel' = qvel + h a*, positions from qvel' (the root and the balls by
//   mju_quatIntegrate in their local frames). The warm start receives no derivative.
// The values of the outputs are the primal substep's (law14 substep), bitwise: the Dual carries only new tangents.
//
// Tangent coordinates (nv = 37 for the 14x), MuJoCo's: the free root's world translation then its body-frame rotation, each
// ball's body-frame rotation (quat <- quat (x) exp(delta / 2), mj_integratePos), each independent hinge or coupling master.
// qvel and tau_ext are in qvel's coordinates.
#include <cassert>
#include <cmath>
#include <vector>

#include "../../diff/dual.h"
#include "../jvp.h"    // DualK, dual_solve, quat_integrate_t (the G1's C2 helpers)
#include "law14.h"

namespace js::diff {
// ADL entry points for law14.h's templates, which call these unqualified after `using std::...` (dual.h names them js_*)
template <class S, int N> Dual<S, N> sin(Dual<S, N> a) { return js_sin(a); }
template <class S, int N> Dual<S, N> cos(Dual<S, N> a) { return js_cos(a); }
template <class S, int N> Dual<S, N> exp(Dual<S, N> a) { return js_exp(a); }
template <class S, int N> Dual<S, N> sqrt(Dual<S, N> a) { return js_sqrt(a); }
template <class S, int N> Dual<S, N> atan2(Dual<S, N> y, Dual<S, N> x) { return js_atan2(y, x); }
// limexp compares two Duals with <= (dual.h has Dual <= S only); the branch is the value's, as every Dual comparison
template <class S, int N> bool operator<=(Dual<S, N> a, Dual<S, N> b) { return a.v <= b.v; }
}  // namespace js::diff

namespace js::soft::x14 {

template <int K> using D14 = js::diff::Dual<double, K>;

struct JvpFlags14 { int contact_set_changed = 0, nquadratic = 0, ncon = 0, nefc = 0, niter = 0, nlim = 0; };

// q's Dual from the tangent t [nv] of direction k (in place on qd, whose values are q)
template <int K> void seed_q14(const Model14& m, const double* q, const double* t, int k, std::vector<D14<K>>& qd) {
  for (size_t b = 1; b < m.bodies.size(); ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.jtype == kFree || bd.jtype == kBall) {
      const int qo = bd.jtype == kFree ? bd.qadr + 3 : bd.qadr, vo = bd.jtype == kFree ? bd.dadr + 3 : bd.dadr;
      if (bd.jtype == kFree)
        for (int j = 0; j < 3; ++j) qd[bd.qadr + j].d[k] = t[bd.dadr + j];
      // d quat = 0.5 quat (x) (0, delta): the derivative of quat (x) exp(eps delta / 2) at eps = 0
      const double qq[4] = {q[qo], q[qo + 1], q[qo + 2], q[qo + 3]}, dl[4] = {0, t[vo], t[vo + 1], t[vo + 2]};
      double r[4];
      quat_mul(qq, dl, r);
      for (int j = 0; j < 4; ++j) qd[qo + j].d[k] = 0.5 * r[j];
    } else if (bd.jtype == kHinge && bd.master_dadr < 0) {
      qd[bd.qadr].d[k] = t[bd.dadr];
    }
  }
}

// the tangent [nv] of direction k from q's Dual (a unit quaternion's: delta = 2 Im(conj(quat) (x) d quat))
template <int K> void tangent_q14(const Model14& m, const std::vector<D14<K>>& qd, int k, double* t) {
  for (size_t b = 1; b < m.bodies.size(); ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.jtype == kFree || bd.jtype == kBall) {
      const int qo = bd.jtype == kFree ? bd.qadr + 3 : bd.qadr, vo = bd.jtype == kFree ? bd.dadr + 3 : bd.dadr;
      if (bd.jtype == kFree)
        for (int j = 0; j < 3; ++j) t[bd.dadr + j] = qd[bd.qadr + j].d[k];
      const double cq[4] = {qd[qo].v, -qd[qo + 1].v, -qd[qo + 2].v, -qd[qo + 3].v};
      const double dq[4] = {qd[qo].d[k], qd[qo + 1].d[k], qd[qo + 2].d[k], qd[qo + 3].d[k]};
      double r[4];
      quat_mul(cq, dq, r);
      for (int j = 0; j < 3; ++j) t[vo + j] = 2.0 * r[1 + j];
    } else if (bd.jtype == kHinge && bd.master_dadr < 0) {
      t[bd.dadr] = qd[bd.qadr].d[k];
    }
  }
}

// One substep: qpos, qvel (Dual, in / out), warm (double, in / out: a*), tau_ext (Dual), astar (out: a* with its tangent).
// foot_friction < 0: the exported values (law14's convention).
template <int K>
JvpFlags14 substep_jvp14(const Model14& m, std::vector<D14<K>>& qpos, std::vector<D14<K>>& qvel, double* warm,
                         const std::vector<D14<K>>& tau_ext, double foot_friction, std::vector<D14<K>>& astar) {
  using D = D14<K>;
  const int nv = m.nv, nq = m.nq;
  JvpFlags14 fl;
  // --- the primal substep (double): its decisions, and its outputs as the values
  std::vector<double> q0(nq), v0(nv), t0(nv), q1(nq), v1(nv), w1(warm, warm + nv);
  for (int i = 0; i < nq; ++i) q0[i] = qpos[i].v;
  for (int i = 0; i < nv; ++i) { v0[i] = qvel[i].v; t0[i] = tau_ext[i].v; }
  q1 = q0; v1 = v0;
  Smooth14 sm;
  Rows<double> rows0;
  const Stats14 st = substep(m, q1.data(), v1.data(), w1.data(), t0.data(), foot_friction, &sm, &rows0);
  std::vector<SoftContact<double>> con0;
  collide_all14(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()), sm.X.data(),
                foot_friction, con0);
  // the solve again from the same warm start (substep() keeps no Result): the same inputs, so the same iterate, factor, zones
  newton::Problem pr;
  pr.nv = nv; pr.nefc = rows0.n; pr.M = sm.M.data(); pr.qfrc_smooth = sm.qfrc_smooth.data(); pr.qacc_smooth = sm.qacc_smooth.data();
  pr.J = rows0.J.data(); pr.aref = rows0.aref.data(); pr.D = rows0.D.data();
  pr.iterations = m.iterations; pr.ls_iterations = m.ls_iterations; pr.tolerance = m.tolerance; pr.ls_tolerance = m.ls_tolerance;
  std::vector<double> wcopy(warm, warm + nv);
  const newton::Result res = newton::solve(pr, wcopy.data());
  for (int i = 0; i < nv; ++i) assert(res.qacc[i] == w1[i] && "substep_jvp14: the re-solve reproduces the substep's a*");
  fl.ncon = st.ncon; fl.nefc = st.nefc; fl.niter = st.niter; fl.nlim = st.nlim;
  // --- Dual: kinematics, M, bias, passive, contacts, rows
  std::vector<BodyState<D>> X;
  fk(m, qpos.data(), X);
  std::vector<D> M, bD, pD;
  mass(m, X, M);
  bias(m, X, qvel.data(), bD);
  passive(m, qpos.data(), qvel.data(), pD);
  std::vector<D> fs(nv, D(0.0));
  for (int i = 0; i < nv; ++i) fs[i] = pD[i] + tau_ext[i] - bD[i];
  std::vector<SoftContact<D>> con;
  collide_all14(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()), X.data(),
                foot_friction, con);
  if (con.size() != con0.size()) fl.contact_set_changed = 1;
  else
    for (size_t c = 0; c < con.size(); ++c)
      if (con[c].pair != con0[c].pair || con[c].slot != con0[c].slot) fl.contact_set_changed = 1;
  assert(!fl.contact_set_changed && "substep_jvp14: the Dual collision found another contact set (value branches differ)");
  Rows<D> rows;
  make_rows(m, X, con, qpos.data(), qvel.data(), rows);
  assert(rows.n == rows0.n && "substep_jvp14: the Dual rows differ in number");
  for (int r = 0; r < rows.n; ++r) assert(rows.type[r] == rows0.type[r] && rows.id[r] == rows0.id[r]);
  // --- IFT: F(a*, theta) and da* = -H^-1 dF
  std::vector<D> F(nv, D(0.0));
  for (int i = 0; i < nv; ++i) {
    D s = D(0.0);
    for (int j = 0; j < nv; ++j) s = s + M[static_cast<size_t>(i) * nv + j] * D(res.qacc[j]);
    F[i] = s - fs[i];
  }
  for (int r = 0; r < rows.n; ++r) {
    if (res.state[r] != newton::kQuadratic) continue;
    ++fl.nquadratic;
    const D* Jr = rows.J.data() + static_cast<size_t>(r) * nv;
    D ja = D(0.0);
    for (int j = 0; j < nv; ++j) ja = ja + Jr[j] * D(res.qacc[j]);
    const D g = rows.D[r] * (ja - rows.aref[r]);
    for (int i = 0; i < nv; ++i) F[i] = F[i] + Jr[i] * g;
  }
  astar.assign(nv, D(0.0));
  for (int i = 0; i < nv; ++i) astar[i].v = res.qacc[i];
  if (rows.n > 0) {
    std::vector<double> rhs(nv), da(nv);
    for (int k = 0; k < K; ++k) {
      for (int i = 0; i < nv; ++i) rhs[i] = -F[i].d[k];
      newton::chol_solve(res.L.data(), da.data(), rhs.data(), nv);
      for (int i = 0; i < nv; ++i) astar[i].d[k] = da[i];
    }
  } else {   // no rows: a* = qacc_smooth = M^-1 qfrc_smooth, a linear solve
    std::vector<D> x;
    dual_solve<K>(M, fs, x, nv);
    for (int i = 0; i < nv; ++i) for (int k = 0; k < K; ++k) astar[i].d[k] = x[i].d[k];
  }
  // --- law14's Euler in Dual
  const double h = m.timestep;
  for (int i = 0; i < nv; ++i) qvel[i] = qvel[i] + D(h) * astar[i];
  for (size_t b = 1; b < m.bodies.size(); ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.jtype == kFree) {
      for (int k = 0; k < 3; ++k) qpos[bd.qadr + k] = qpos[bd.qadr + k] + D(h) * qvel[bd.dadr + k];
      quat_integrate_t(qpos.data() + bd.qadr + 3, qvel.data() + bd.dadr + 3, h);
    } else if (bd.jtype == kBall) {
      quat_integrate_t(qpos.data() + bd.qadr, qvel.data() + bd.dadr, h);
    } else if (bd.master_dadr < 0) {
      qpos[bd.qadr] = qpos[bd.qadr] + D(h) * qvel[bd.dadr];
    }
  }
  // the values: the primal substep's, bitwise
  for (int i = 0; i < nq; ++i) qpos[i].v = q1[i];
  for (int i = 0; i < nv; ++i) qvel[i].v = v1[i];
  for (int i = 0; i < nv; ++i) warm[i] = w1[i];
  return fl;
}

}  // namespace js::soft::x14
