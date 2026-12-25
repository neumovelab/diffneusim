#pragma once
// D16 C2: the soft law's derivative, forward mode, the design's FD-gated condition. One substep
// in Dual<double, K> (K input directions), the decisions held from the primal (double) substep:
//   the contact list (pair, slot), the rows, the solver's active (QUADRATIC) set, the actuator clamps.
// Smooth parts are differentiated by evaluating them in Dual: kinematics, M, qfrc_bias, the unclamped PD forces, the contacts
// and their rows (J, D, aref through the impedance and the reference). The Newton solve is differentiated through its
// optimality conditions at the returned iterate a* (the implicit function theorem, ∇Mimic App. B eq. 8-9):
//   F(a, theta) = M a - qfrc_smooth + sum_active J' D (J a - aref) = 0,  da* = -H^-1 dF/dtheta, H = M + sum_active D J' J,
// with H's factor from the primal solve. Then implicitfast's linear solve and the position integration in Dual. The warm
// start receives no derivative (it selects the iterate, not the converged solution).
#include <vector>

#include "../diff/dual.h"
#include "step.h"

namespace js::soft {

template <int K> using DualK = js::diff::Dual<double, K>;

// x = A^-1 b for Dual A (n x n, full) and b: x.v from the double factor of A.v; x.d[k] = A.v^-1 (b.d[k] - A.d[k] x.v)
template <int K>
void dual_solve(const std::vector<DualK<K>>& A, const std::vector<DualK<K>>& b, std::vector<DualK<K>>& x, int n,
                const double* Lfactor = nullptr) {
  std::vector<double> L, v(n), r(n), xv(n);
  if (Lfactor) {
    L.assign(Lfactor, Lfactor + static_cast<size_t>(n) * n);
  } else {
    L.resize(static_cast<size_t>(n) * n);
    for (int i = 0; i < n * n; ++i) L[i] = A[i].v;
    newton::chol_factor(L.data(), n, kMinVal);
  }
  for (int i = 0; i < n; ++i) v[i] = b[i].v;
  newton::chol_solve(L.data(), xv.data(), v.data(), n);
  x.assign(n, DualK<K>(0.0));
  for (int i = 0; i < n; ++i) x[i].v = xv[i];
  for (int k = 0; k < K; ++k) {
    for (int i = 0; i < n; ++i) {
      double s = b[i].d[k];
      for (int j = 0; j < n; ++j) s -= A[static_cast<size_t>(i) * n + j].d[k] * xv[j];
      v[i] = s;
    }
    newton::chol_solve(L.data(), r.data(), v.data(), n);
    for (int i = 0; i < n; ++i) x[i].d[k] = r[i];
  }
}

// mju_quatIntegrate in Dual (the same steps as step.h quat_integrate)
template <class S> void quat_integrate_t(S* quat, const S* vel, double h) {
  V3<S> a{vel[0], vel[1], vel[2]};
  const S n = normalize3(a);
  const S angle = S(h) * n;
  S qrot[4] = {S(1), S(0), S(0), S(0)};
  if (angle < 0.0 || angle > 0.0) {
    using so3::js_sin; using so3::js_cos;
    const S s = js_sin(S(0.5) * angle);
    qrot[0] = js_cos(S(0.5) * angle); qrot[1] = a.x * s; qrot[2] = a.y * s; qrot[3] = a.z * s;
  }
  if (n < kMinVal)   // normalize3's axis is fixed there: the tangent of exp(h w / 2) = (1, h w / 2), as x14/obj14.h's quat_integrate_s
    for (int k = 0; k < 3; ++k) { S t = S(0.5 * h) * vel[k]; t.v = qrot[1 + k].v; qrot[1 + k] = t; }
  quat_normalize(quat);
  S r[4];
  quat_mul(quat, qrot, r);
  for (int k = 0; k < 4; ++k) quat[k] = r[k];
}

struct JvpFlags { int contact_set_changed = 0, nquadratic = 0, nclamped = 0, niter = 0, ncon = 0; };

// one substep: (qpos, qvel) Dual in / out, warm double in / out, ctrl Dual; iterations / tolerance of the primal solve
template <int K>
JvpFlags substep_jvp(const SoftModel& m, std::vector<DualK<K>>& qpos, std::vector<DualK<K>>& qvel, double* warm,
                     const std::vector<DualK<K>>& ctrl, double foot_friction) {
  using D = DualK<K>;
  const int nb = static_cast<int>(m.bodies.size()), nv = m.nv, nq = m.nq;
  JvpFlags fl;
  // --- the primal substep's decisions (double): rerun its pieces up to the solve
  std::vector<double> q0(nq), v0(nv), c0(ctrl.size());
  for (int i = 0; i < nq; ++i) q0[i] = qpos[i].v;
  for (int i = 0; i < nv; ++i) v0[i] = qvel[i].v;
  for (size_t u = 0; u < ctrl.size(); ++u) c0[u] = ctrl[u].v;
  std::vector<BodyState<double>> X0(nb);
  fk(m.bodies.data(), nb, q0.data(), X0.data());
  std::vector<double> M0(static_cast<size_t>(nv) * nv), b0(nv), jp(3 * nv), jr(3 * nv), w(3 * nb), al(3 * nb), vo(3 * nb),
      ao(3 * nb);
  mass_matrix(m.bodies.data(), nb, X0.data(), nv, m.armature.data(), M0.data(), jp.data(), jr.data());
  bias(m.bodies.data(), nb, X0.data(), nv, v0.data(), m.gravity, b0.data(), jp.data(), jr.data(), w.data(), al.data(),
       vo.data(), ao.data());
  std::vector<double> fact(nv, 0.0);
  std::vector<char> clamped(nv, 0);
  std::vector<double> fclamp(m.actuators.size(), 0.0);
  for (size_t u = 0; u < m.actuators.size(); ++u) {
    const SoftActuator& a = m.actuators[u];
    double f = a.kp * c0[u] + (0 + (-a.kp) * q0[a.qadr] + (-a.kd) * v0[a.dof]);
    if (a.forcelimited) {
      f = f < a.lo ? a.lo : (f > a.hi ? a.hi : f);
      if (f <= a.lo || f >= a.hi) { clamped[a.dof] = 1; ++fl.nclamped; }
    }
    fclamp[u] = f;
    fact[a.dof] += f;
  }
  std::vector<double> fs0(nv), as0(nv), LM(M0);
  for (int i = 0; i < nv; ++i) fs0[i] = fact[i] - b0[i];
  newton::chol_factor(LM.data(), nv, kMinVal);
  newton::chol_solve(LM.data(), as0.data(), fs0.data(), nv);
  std::vector<SoftContact<double>> con0;
  collide_all(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()),
              X0.data(), foot_friction, con0);
  Rows<double> rows0;
  make_rows(m.bodies.data(), X0.data(), nv, m.dof_invweight0.data(), m.joints.data(), static_cast<int>(m.joints.size()),
            m.geoms.data(), m.pairs.data(), con0, q0.data(), v0.data(), m.timestep, m.impratio, rows0);
  newton::Problem pr;
  pr.nv = nv; pr.nefc = rows0.n; pr.M = M0.data(); pr.qfrc_smooth = fs0.data(); pr.qacc_smooth = as0.data();
  pr.J = rows0.J.data(); pr.aref = rows0.aref.data(); pr.D = rows0.D.data();
  pr.iterations = m.iterations; pr.ls_iterations = m.ls_iterations; pr.tolerance = m.tolerance;
  pr.ls_tolerance = m.ls_tolerance;
  const newton::Result res = newton::solve(pr, warm);
  fl.niter = res.niter; fl.ncon = static_cast<int>(con0.size());
  // --- Dual: kinematics, M, bias, actuators, contacts, rows
  std::vector<BodyState<D>> X(nb);
  fk(m.bodies.data(), nb, qpos.data(), X.data());
  std::vector<D> M(static_cast<size_t>(nv) * nv), bD(nv), jpD(3 * nv), jrD(3 * nv), wD(3 * nb), alD(3 * nb), voD(3 * nb),
      aoD(3 * nb);
  mass_matrix(m.bodies.data(), nb, X.data(), nv, m.armature.data(), M.data(), jpD.data(), jrD.data());
  bias(m.bodies.data(), nb, X.data(), nv, qvel.data(), m.gravity, bD.data(), jpD.data(), jrD.data(), wD.data(), alD.data(),
       voD.data(), aoD.data());
  std::vector<D> fs(nv, D(0.0));
  for (size_t u = 0; u < m.actuators.size(); ++u) {
    const SoftActuator& a = m.actuators[u];
    const D f = clamped[a.dof] ? D(fclamp[u])   // a clamped force is the bound (exact derivative: 0, MuJoCo's clamp_kv 1)
                               : D(a.kp) * ctrl[u] + (D(0.0) + D(-a.kp) * qpos[a.qadr] + D(-a.kd) * qvel[a.dof]);
    fs[a.dof] = fs[a.dof] + f;
  }
  for (int i = 0; i < nv; ++i) fs[i] = fs[i] - bD[i];
  std::vector<SoftContact<D>> con;
  collide_all(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()), X.data(),
              foot_friction, con);
  if (con.size() != con0.size()) fl.contact_set_changed = 1;
  else
    for (size_t c = 0; c < con.size(); ++c)
      if (con[c].pair != con0[c].pair || con[c].slot != con0[c].slot) fl.contact_set_changed = 1;
  assert(!fl.contact_set_changed && "substep_jvp: the Dual collision found another contact set (value branches differ)");
  Rows<D> rows;
  make_rows(m.bodies.data(), X.data(), nv, m.dof_invweight0.data(), m.joints.data(), static_cast<int>(m.joints.size()),
            m.geoms.data(), m.pairs.data(), con, qpos.data(), qvel.data(), m.timestep, m.impratio, rows);
  assert(rows.n == rows0.n && "substep_jvp: the Dual rows differ in number");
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
  std::vector<D> astar(nv, D(0.0));
  for (int i = 0; i < nv; ++i) astar[i].v = res.qacc[i];
  if (rows.n > 0) {
    std::vector<double> rhs(nv), da(nv);
    for (int k = 0; k < K; ++k) {
      for (int i = 0; i < nv; ++i) rhs[i] = -F[i].d[k];
      newton::chol_solve(res.L.data(), da.data(), rhs.data(), nv);
      for (int i = 0; i < nv; ++i) astar[i].d[k] = da[i];
    }
  } else {   // no rows: a* = qacc_smooth = M^-1 qfrc_smooth, differentiated as a linear solve
    dual_solve<K>(M, fs, astar, nv);
  }
  // qfrc_constraint = sum_active J' (-D (J a* - aref)), in Dual with a*'s derivative
  std::vector<D> qc(nv, D(0.0));
  for (int r = 0; r < rows.n; ++r) {
    if (res.state[r] != newton::kQuadratic) continue;
    const D* Jr = rows.J.data() + static_cast<size_t>(r) * nv;
    D ja = D(0.0);
    for (int j = 0; j < nv; ++j) ja = ja + Jr[j] * astar[j];
    const D force = D(0.0) - rows.D[r] * (ja - rows.aref[r]);
    for (int i = 0; i < nv; ++i) qc[i] = qc[i] + Jr[i] * force;
  }
  // --- implicitfast and the integration, in Dual
  const double h = m.timestep;
  std::vector<D> qH(M), rhsD(nv), qacc_imp;
  for (const SoftActuator& a : m.actuators)
    if (!clamped[a.dof]) qH[static_cast<size_t>(a.dof) * nv + a.dof] = qH[static_cast<size_t>(a.dof) * nv + a.dof] + D(h * a.kd);
  for (int i = 0; i < nv; ++i) rhsD[i] = fs[i] + qc[i];
  dual_solve<K>(qH, rhsD, qacc_imp, nv);
  for (int i = 0; i < nv; ++i) qvel[i] = qvel[i] + D(h) * qacc_imp[i];
  for (int b = 1; b < nb; ++b) {
    const SoftBody& bd = m.bodies[b];
    if (bd.jnt_type == kJntFree) {
      for (int k = 0; k < 3; ++k) qpos[bd.qadr + k] = qpos[bd.qadr + k] + D(h) * qvel[bd.dadr + k];
      quat_integrate_t(qpos.data() + bd.qadr + 3, qvel.data() + bd.dadr + 3, h);
    } else if (bd.jnt_type == kJntHinge) {
      qpos[bd.qadr] = qpos[bd.qadr] + D(h) * qvel[bd.dadr];
    }
  }
  for (int i = 0; i < nv; ++i) warm[i] = res.qacc[i];
  return fl;
}

}  // namespace js::soft
