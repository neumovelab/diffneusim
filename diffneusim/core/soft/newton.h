#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, Dual, float), restructured for the G1 soft law and the GPU path. See core/soft/NOTICE.md.
// D16 C1 (2026-11-02): MuJoCo 3.16.0's primal Newton solver for the soft constraints, dense, as the G1 scene runs
// it (one island holding every dof and row; pyramidal cone; no friction rows; not metric). Transcribed from engine_forward.c
// (fwdConstraint, warmstart) and engine_solver.c (mj_solPrimal, PrimalUpdateConstraint, MakeHessian, FactorizeHessian,
// HessianIncremental, PrimalPrepare, PrimalEval, PrimalSearch, updateBracket) at tag 3.16.0; the line search was read
// against the C directly (LAW_SPEC_MUJOCO316.md, "The Newton solve"). double only: C2 differentiates the converged solution
// through the optimality conditions (IFT), never the iterations.
#include <cmath>
#include <vector>

#include "impedance.h"

namespace js::soft::newton {

constexpr int kQuadratic = 1, kSatisfied = 0;   // mjCNSTRSTATE_QUADRATIC / _SATISFIED (only the two the G1's rows reach)

// mju_dot (engine_util_blas.c:477-510): four accumulators over blocks of 4, (r0 + r2) + (r1 + r3), then the 1-3 remaining
inline double dot(const double* a, const double* b, int n) {
  double r0 = 0, r1 = 0, r2 = 0, r3 = 0;
  int i = 0;
  for (; i + 4 <= n; i += 4) { r0 += a[i] * b[i]; r1 += a[i + 1] * b[i + 1]; r2 += a[i + 2] * b[i + 2]; r3 += a[i + 3] * b[i + 3]; }
  double res = (r0 + r2) + (r1 + r3);
  const int rem = n - i;
  if (rem == 1) res += a[i] * b[i];
  else if (rem == 2) res += a[i] * b[i] + a[i + 1] * b[i + 1];
  else if (rem == 3) res += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2];
  return res;
}
inline double norm(const double* a, int n) { return std::sqrt(dot(a, a, n)); }

// res = M v, M dense symmetric (full storage)
inline void mul_sym(const double* M, const double* v, double* res, int n) {
  for (int i = 0; i < n; ++i) res[i] = dot(M + static_cast<size_t>(i) * n, v, n);
}

// mju_cholFactor (engine_util_solve.c:33-70) on the lower triangle of L (n x n row-major), mindiag mjMINVAL; returns rank.
// One difference: at a pivot under mindiag the pivot becomes mindiag as in MuJoCo, but its column below is zeroed, where
// mju_cholFactor keeps it scaled by 1 / sqrt(mindiag) (MuJoCo 3.10.0, engine_util_solve.c:33-62). The device factor
// (gpu/chol_rn.cuh) does the same as this. Equal to MuJoCo's while the returned rank is n.
inline int chol_factor(double* L, int n, double mindiag) {
  int rank = n;
  for (int j = 0; j < n; ++j) {
    double tmp = L[j * n + j] - dot(L + j * n, L + j * n, j);
    if (tmp < mindiag) {
      tmp = mindiag;
      --rank;
      for (int i = j + 1; i < n; ++i) L[i * n + j] = 0;
      L[j * n + j] = std::sqrt(tmp);
      continue;
    }
    L[j * n + j] = std::sqrt(tmp);
    const double inv = 1 / L[j * n + j];
    for (int i = j + 1; i < n; ++i) L[i * n + j] = (L[i * n + j] - dot(L + i * n, L + j * n, j)) * inv;
  }
  return rank;
}

// mju_cholSolve (:74-100): res = (L L')^-1 vec
inline void chol_solve(const double* L, double* res, const double* vec, int n) {
  if (res != vec) for (int i = 0; i < n; ++i) res[i] = vec[i];
  for (int i = 0; i < n; ++i) res[i] = (res[i] - dot(L + i * n, res, i)) / L[i * n + i];
  for (int i = n - 1; i >= 0; --i) {
    for (int j = i + 1; j < n; ++j) res[i] -= L[j * n + i] * res[j];
    res[i] /= L[i * n + i];
  }
}

// mju_cholUpdate (:104-144): L L' +- x x', x overwritten; returns rank
inline int chol_update(double* L, double* x, int n, bool plus) {
  int rank = n;
  for (int k = 0; k < n; ++k) {
    if (x[k] == 0) continue;
    const double Lkk = L[k * n + k];
    double tmp = plus ? Lkk * Lkk + x[k] * x[k] : Lkk * Lkk - x[k] * x[k];
    if (tmp < kMinVal) { tmp = kMinVal; --rank; }
    const double r = std::sqrt(tmp), c = r / Lkk, cinv = 1 / c, s = x[k] / Lkk;
    L[k * n + k] = r;
    for (int i = k + 1; i < n; ++i) {
      L[i * n + k] = plus ? (L[i * n + k] + s * x[i]) * cinv : (L[i * n + k] - s * x[i]) * cinv;
      x[i] = c * x[i] - s * L[i * n + k];
    }
  }
  return rank;
}

struct Problem {   // one substep's solve, MuJoCo's arrays (dense)
  int nv = 0, nefc = 0;
  const double* M = nullptr;            // nv x nv, full symmetric
  const double* qfrc_smooth = nullptr;  // nv
  const double* qacc_smooth = nullptr;  // nv
  const double* J = nullptr;            // nefc x nv
  const double* aref = nullptr;         // nefc
  const double* D = nullptr;            // nefc
  int iterations = 10, ls_iterations = 20;
  double tolerance = 1e-8, ls_tolerance = 0.01;
};
struct Result {
  std::vector<double> qacc, force, qfrc_constraint, L;   // L: H's Cholesky factor at the last state (lower), for the tape
  std::vector<int> state;
  int niter = 0;
  bool warm_used = false;
  bool ran_out = false;   // the iterations ran out before a stopping test held (the tape's NONCONV flag)
  bool stalled = false;   // the line search returned alpha 0 (the loop's other exit; MuJoCo's too)
};

namespace detail {

struct Ctx {
  const Problem* p;
  int nv, nefc;
  double scale;
  std::vector<double> qacc, Ma, Jaref, force, qfrc_c, grad, Mgrad, search, Mv, Jv, L, quad, quadGauss;
  std::vector<int> state;
  double cost = 0;
  int LSiter = 0;
};

// mj_constraintUpdate_impl for limit / contact rows: force = -D jar where jar < 0 (QUADRATIC), else 0 (SATISFIED; jar == 0
// is SATISFIED); cost = sum 0.5 D jar^2 over the quadratic rows
inline double constraint_update(const Problem& p, const double* jar, double* force, int* state) {
  double cost = 0;
  for (int i = 0; i < p.nefc; ++i) {
    force[i] = -p.D[i] * jar[i];
    if (jar[i] >= 0) { force[i] = 0; state[i] = kSatisfied; }
    else { state[i] = kQuadratic; cost += 0.5 * p.D[i] * jar[i] * jar[i]; }
  }
  return cost;
}

// res = J' f over the rows with f != 0 (mju_mulMatTVec: zero res, add each row's J[r,:] f[r])
inline void mul_JT(const Problem& p, const double* f, double* res) {
  for (int i = 0; i < p.nv; ++i) res[i] = 0;
  for (int r = 0; r < p.nefc; ++r) {
    if (f[r] == 0) continue;
    const double* Jr = p.J + static_cast<size_t>(r) * p.nv;
    for (int i = 0; i < p.nv; ++i) res[i] += Jr[i] * f[r];
  }
}

// PrimalUpdateConstraint (:1536-1569): states, forces, qfrc_constraint, cost = constraint cost + Gauss
inline void update_constraint(Ctx& c) {
  const Problem& p = *c.p;
  c.cost = constraint_update(p, c.Jaref.data(), c.force.data(), c.state.data());
  mul_JT(p, c.force.data(), c.qfrc_c.data());
  double gauss = 0;
  for (int i = 0; i < c.nv; ++i) gauss += 0.5 * (c.Ma[i] - p.qfrc_smooth[i]) * (c.qacc[i] - p.qacc_smooth[i]);
  c.cost += gauss;
}

inline void update_grad(Ctx& c) {   // grad = Ma - qfrc_smooth - qfrc_constraint
  for (int i = 0; i < c.nv; ++i) c.grad[i] = c.Ma[i] - c.p->qfrc_smooth[i] - c.qfrc_c[i];
}

// MakeHessian + FactorizeHessian: L = chol(M + J' D_active J) (lower), rows entering only when QUADRATIC
inline void factorize_hessian(Ctx& c) {
  const Problem& p = *c.p;
  const int n = c.nv;
  for (int k = 0; k < n * n; ++k) c.L[k] = 0;
  for (int r = 0; r < p.nefc; ++r) {   // mju_sqrMatTD_impl, lower: L[i, 0..i] += J[r, 0..i] (J[r,i] D)
    if (c.state[r] != kQuadratic) continue;
    const double* Jr = p.J + static_cast<size_t>(r) * n;
    for (int i = 0; i < n; ++i) {
      if (Jr[i] == 0) continue;
      const double s = Jr[i] * p.D[r];
      for (int j = 0; j <= i; ++j) c.L[i * n + j] += Jr[j] * s;
    }
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) c.L[i * n + j] += p.M[i * n + j];
  chol_factor(c.L.data(), n, kMinVal);
}

// HessianIncremental (:2789-2849): a rank-1 update / downdate per row whose QUADRATIC status changed; a rank-deficient
// update triggers the full refactorization at the current states
inline void hessian_incremental(Ctx& c, const std::vector<int>& oldstate) {
  const Problem& p = *c.p;
  std::vector<double> x(c.nv);
  for (int r = 0; r < p.nefc; ++r) {
    const bool was = oldstate[r] == kQuadratic, is = c.state[r] == kQuadratic;
    if (was == is) continue;
    const double sq = std::sqrt(p.D[r]);
    const double* Jr = p.J + static_cast<size_t>(r) * c.nv;
    for (int i = 0; i < c.nv; ++i) x[i] = Jr[i] * sq;
    if (chol_update(c.L.data(), x.data(), c.nv, is) < c.nv) { factorize_hessian(c); return; }
  }
}

struct Pnt { double alpha = 0, cost = 0, d0 = 0, d1 = 0; };

// PrimalPrepare (:1628-1700)
inline void prepare(Ctx& c) {
  const Problem& p = *c.p;
  c.quadGauss.assign(3, 0);
  c.quadGauss[1] = dot(c.search.data(), c.Ma.data(), c.nv) - dot(p.qfrc_smooth, c.search.data(), c.nv);
  c.quadGauss[2] = 0.5 * dot(c.search.data(), c.Mv.data(), c.nv);
  c.quad.assign(3 * static_cast<size_t>(p.nefc), 0);
  for (int r = 0; r < p.nefc; ++r) {
    const double DJ0 = p.D[r] * c.Jaref[r];
    c.quad[3 * r] = c.Jaref[r] * DJ0;
    c.quad[3 * r + 1] = c.Jv[r] * DJ0;
    c.quad[3 * r + 2] = c.Jv[r] * p.D[r] * c.Jv[r];
    c.quad[3 * r] *= 0.5;
    c.quad[3 * r + 2] *= 0.5;
  }
}

// PrimalEval (:1852-1999): cost(alpha) - cost(0) and its first two alpha derivatives
inline void eval(Ctx& c, Pnt& pt) {
  double Q0 = 0, Q1 = c.quadGauss[1], Q2 = c.quadGauss[2], cost = 0;
  for (int r = 0; r < c.nefc; ++r) {
    const double x = c.Jaref[r] + pt.alpha * c.Jv[r];
    const double cost0 = c.Jaref[r] < 0 ? c.quad[3 * r] : 0.0;
    if (x < 0) { Q0 += c.quad[3 * r] - cost0; Q1 += c.quad[3 * r + 1]; Q2 += c.quad[3 * r + 2]; }
    else cost -= cost0;
  }
  cost += pt.alpha * pt.alpha * Q2 + pt.alpha * Q1 + Q0;
  pt.cost = cost;
  pt.d0 = 2 * pt.alpha * Q2 + Q1;
  pt.d1 = 2 * Q2;
  if (pt.d1 <= 0) pt.d1 = kMinVal;
  ++c.LSiter;
}

inline bool update_bracket(Ctx& c, Pnt& p, const Pnt cand[3], Pnt& pnext) {
  int flag = 0;
  for (int i = 0; i < 3; ++i) {
    if (p.d0 < 0 && cand[i].d0 < 0 && p.d0 < cand[i].d0) { p = cand[i]; flag = 1; }
    else if (p.d0 > 0 && cand[i].d0 > 0 && p.d0 > cand[i].d0) { p = cand[i]; flag = 2; }
  }
  if (flag) { pnext.alpha = p.alpha - p.d0 / p.d1; eval(c, pnext); }
  return flag != 0;
}

// PrimalSearch (:2033-2233), read against the C
inline double search(Ctx& c, double tolerance, double ls_iterations, double* improvement) {
  const Problem& p = *c.p;
  c.LSiter = 0;
  *improvement = 0;
  const double snorm = norm(c.search.data(), c.nv);
  if (snorm < kMinVal) return 0;
  const double gtol = tolerance * snorm / c.scale;
  mul_sym(p.M, c.search.data(), c.Mv.data(), c.nv);
  for (int r = 0; r < c.nefc; ++r) c.Jv[r] = dot(p.J + static_cast<size_t>(r) * c.nv, c.search.data(), c.nv);
  prepare(c);
  Pnt p0, p1, p2, pmid, p1next, p2next;
  p0.alpha = 0;
  eval(c, p0);
  p1.alpha = p0.alpha - p0.d0 / p0.d1;
  eval(c, p1);
  if (std::fabs(p1.d0) < gtol && (p1.alpha == 0 || p1.cost < 0)) { *improvement = -p1.cost; return p1.alpha; }
  const int dir = p1.d0 < 0 ? +1 : -1;
  p2 = p0;
  while (p1.d0 * dir <= -gtol && c.LSiter < ls_iterations) {
    p2 = p1;
    p1.alpha -= p1.d0 / p1.d1;
    eval(c, p1);
    if (std::fabs(p1.d0) < gtol && p1.cost < 0) { *improvement = -p1.cost; return p1.alpha; }
  }
  if (c.LSiter >= ls_iterations) { *improvement = -p1.cost; return p1.alpha; }
  p2next = p1;
  p1next.alpha = p1.alpha - p1.d0 / p1.d1;
  eval(c, p1next);
  while (c.LSiter < ls_iterations) {
    pmid.alpha = 0.5 * (p1.alpha + p2.alpha);
    eval(c, pmid);
    const Pnt cand[3] = {p1next, p2next, pmid};
    double bestcost = 0;
    int best = -1;
    for (int i = 0; i < 3; ++i)
      if (std::fabs(cand[i].d0) < gtol && (best == -1 || cand[i].cost < bestcost)) { bestcost = cand[i].cost; best = i; }
    if (best >= 0) { *improvement = -cand[best].cost; return cand[best].alpha; }
    const bool b1 = update_bracket(c, p1, cand, p1next);
    const bool b2 = update_bracket(c, p2, cand, p2next);
    if (!b1 && !b2) { *improvement = -pmid.cost; return pmid.alpha; }
  }
  if (p1.cost <= p2.cost && p1.cost < 0) { *improvement = -p1.cost; return p1.alpha; }
  if (p2.cost <= p1.cost && p2.cost < 0) { *improvement = -p2.cost; return p2.alpha; }
  return 0;
}

}  // namespace detail

// The solve (fwdConstraint's island Newton with its warm start): returns qacc and the rows' forces / states.
// warm: qacc_warmstart (nullptr: DSBL_WARMSTART, start at qacc_smooth). Island scale: 1 / trace M (the G1's one island).
inline Result solve(const Problem& p, const double* warm) {
  using namespace detail;
  const int nv = p.nv, ne = p.nefc;
  Result res;
  res.qacc.assign(p.qacc_smooth, p.qacc_smooth + nv);
  res.force.assign(ne, 0);
  res.state.assign(ne, kSatisfied);
  res.qfrc_constraint.assign(nv, 0);
  if (ne == 0) {   // qacc = qacc_smooth, niter 0; H = M, so the tape's L_H is chol(M) (it was left empty: a zero factor)
    res.L.assign(p.M, p.M + static_cast<size_t>(nv) * nv);
    chol_factor(res.L.data(), nv, kMinVal);
    return res;
  }
  // warm start (engine_forward.c:1071-1150): keep the warm start unless its total cost exceeds qacc_smooth's
  std::vector<double> jar(ne), f(ne), Mv(nv), da(nv);
  std::vector<int> st(ne);
  if (warm) {
    for (int r = 0; r < ne; ++r) jar[r] = dot(p.J + static_cast<size_t>(r) * nv, warm, nv) - p.aref[r];
    double cost_warm = constraint_update(p, jar.data(), f.data(), st.data());
    for (int i = 0; i < nv; ++i) da[i] = warm[i] - p.qacc_smooth[i];
    mul_sym(p.M, da.data(), Mv.data(), nv);
    cost_warm += 0.5 * dot(da.data(), Mv.data(), nv);
    for (int r = 0; r < ne; ++r) jar[r] = dot(p.J + static_cast<size_t>(r) * nv, p.qacc_smooth, nv) - p.aref[r];
    const double cost_smooth = constraint_update(p, jar.data(), f.data(), st.data());
    if (!(cost_warm > cost_smooth)) { res.qacc.assign(warm, warm + nv); res.warm_used = true; }
  }
  Ctx c;
  c.p = &p; c.nv = nv; c.nefc = ne;
  double tr = 0;
  for (int i = 0; i < nv; ++i) tr += p.M[i * nv + i];
  c.scale = 1 / tr;
  c.qacc = res.qacc;
  c.Ma.assign(nv, 0); c.Jaref.assign(ne, 0); c.force.assign(ne, 0); c.qfrc_c.assign(nv, 0); c.grad.assign(nv, 0);
  c.Mgrad.assign(nv, 0); c.search.assign(nv, 0); c.Mv.assign(nv, 0); c.Jv.assign(ne, 0); c.L.assign(nv * nv, 0);
  c.state.assign(ne, kSatisfied);
  mul_sym(p.M, c.qacc.data(), c.Ma.data(), nv);
  for (int r = 0; r < ne; ++r) c.Jaref[r] = dot(p.J + static_cast<size_t>(r) * nv, c.qacc.data(), nv) - p.aref[r];
  update_constraint(c);
  update_grad(c);
  // zero-iteration exits (:2914-2945): Mgrad = M^-1 grad (MuJoCo: qLD; here a dense Cholesky of M, roundoff only)
  std::vector<double> LM(p.M, p.M + static_cast<size_t>(nv) * nv);
  chol_factor(LM.data(), nv, kMinVal);
  chol_solve(LM.data(), c.Mgrad.data(), c.grad.data(), nv);
  const bool flg_gap = std::max(0.0, 0.5 * c.scale * dot(c.grad.data(), c.Mgrad.data(), nv)) < p.tolerance;
  const bool flg_gradient = c.scale * norm(c.grad.data(), nv) < p.tolerance;
  bool done = flg_gap && flg_gradient;
  if (!done) {
    factorize_hessian(c);
    chol_solve(c.L.data(), c.Mgrad.data(), c.grad.data(), nv);
    done = flg_gradient && std::max(0.0, 0.5 * c.scale * dot(c.grad.data(), c.Mgrad.data(), nv)) < p.tolerance;
  }
  for (int i = 0; i < nv; ++i) c.search[i] = -c.Mgrad[i];
  int iter = 0;
  while (!done && iter < p.iterations) {
    double ls_improvement = 0;
    const double alpha = search(c, p.tolerance * p.ls_tolerance, p.ls_iterations, &ls_improvement);
    if (alpha == 0) { res.stalled = true; break; }
    for (int i = 0; i < nv; ++i) { c.qacc[i] += alpha * c.search[i]; c.Ma[i] += alpha * c.Mv[i]; }
    for (int r = 0; r < ne; ++r) c.Jaref[r] += alpha * c.Jv[r];
    const std::vector<int> oldstate = c.state;
    update_constraint(c);
    hessian_incremental(c, oldstate);
    update_grad(c);
    chol_solve(c.L.data(), c.Mgrad.data(), c.grad.data(), nv);
    const double improvement = c.scale * ls_improvement;
    const double gradient = c.scale * norm(c.grad.data(), nv);
    const double decrement = std::max(0.0, 0.5 * c.scale * dot(c.grad.data(), c.Mgrad.data(), nv));
    ++iter;
    if ((improvement > 0 && improvement < p.tolerance) || gradient < p.tolerance || decrement < p.tolerance) { done = true; break; }
    for (int i = 0; i < nv; ++i) c.search[i] = -c.Mgrad[i];
  }
  res.ran_out = !done && !res.stalled;
  // the factor at the final states (the tape's L_H): refactorize if the last incremental update left it stale
  res.qacc = c.qacc;
  res.force = c.force;
  res.state = c.state;
  res.qfrc_constraint = c.qfrc_c;
  res.niter = iter;
  factorize_hessian(c);
  res.L = c.L;
  return res;
}

}  // namespace js::soft::newton
