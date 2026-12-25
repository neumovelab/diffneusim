#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: newton.h's transcription of
// the primal Newton solver restated for one free object (6 dofs, at most 4 rows) in fixed-size arrays, templated on the scalar, for
// the device. See core/soft/NOTICE.md.
// A free object's substep on the GPU (docs/free-objects.md), the same arithmetic as law14.h objects_substep (the CPU
// reference) in fixed-size, host-and-device form:
//   smooth    qacc_smooth = (g, I^-1 (-w x I w)), qfrc_smooth = (m g, -w x I w), M = diag(m, m, m, I)
//   rows      the floor pair: plane_sphere (kept iff dist < margin), make_rows' formulas (condim 1 or 3, pyramidal)
//   solve     newton.h's solve (MuJoCo 3.16.0's primal Newton, exact line search, warm start), nv 6, the island scale 1 / trace M
//   integrate Euler: qvel += h qacc, the position by the new velocity, the quaternion by mju_quatIntegrate; warm = qacc
// and the substep's tangent map (12 x 12) for the adjoint: the inputs (q's tangent: the position, the rotation right-trivialized,
// quat <- quat (x) exp(delta / 2); v) in Dual<T, 12>, the converged acceleration differentiated by the implicit function theorem
// (one Newton step from the converged qacc as a constant, with H at its final rows: a = a* - H^-1 grad(a*; Dual inputs)), the warm
// start without a tangent (it moves the iterations, not the converged solution), as the body's adjoint.
#include "../../diff/dual.h"
#include "../collide.h"
#include "../impedance.h"
#include "../kin.h"
#include "touch14.h"   // the impact phase's floor touch (floor_impact)
#include "impact_merge14.h"   // the build's dropping of dependent contacts in an impact round (kImpactMergeTol; its readback)

namespace js::soft::obj14 {

constexpr int kNv = 6, kMaxRows = 4, kNdir = 12;
constexpr int kQuadratic = 1, kSatisfied = 0, kCone = 4;   // (newton.h's states; kCone: an elliptic contact in the cone zone)
constexpr int kPk = 80;                                     // the packing's width (diffneusim.engine.objects14_gpu.pack)

// one object's constants (double: they enter as P, as the body's law values do)
struct Params {
  double mass, inertia[3], radius;
  int condim;                       // 0: no floor pair; 1 or 3
  double mu, solref[2], solimp[5], margin, gap;
  double floor_pos[3], floor_z[3];  // the floor plane's point and normal; has_floor 0: no floor
  int has_floor;
  double gravity[3], h, impratio, tolerance, ls_tolerance;
  int iterations, ls_iterations;
  int law, cone;                    // the floor pair's law (0 soft, 1 impact) and cone (0 pyramidal, 1 elliptic; law14.h ObjPair14)
  double solreffriction[2];         // the elliptic cone's friction rows' solref ((0, 0): solref's)
  double impact[3];                 // the impact law: the approach speed above which the contact gets the impulse, restitution, friction
  // its body pairs' parameters (one set for every body geom it is paired with; condim 0: no body pair), body_params' fields
  int b_law, b_cone, b_condim;
  double b_mu, b_solref[2], b_solimp[5], b_margin, b_gap, b_solreffriction[2], b_impact[3];
  // its air forces (the model's "fluid" block; rho the medium's density, the model's option) and its floor pair's rolling resistance,
  // each off when its flag is 0 (smooth's terms)
  double rho;
  int drag_on, lift_on, roll_on;
  double drag_cd, drag_area, drag_vmin;                      // -1/2 rho cd A |v| v while |v| > vmin
  double lift_area, lift_radius, lift_cmax, lift_hmin;       // 1/2 rho A c |v|^2 (w x v) / |w x v|, c = min(r |w| / |v|, cmax), above hmin
  double ang_damp;                                           // the angular acceleration -k w
  double roll_decel, roll_height, roll_eps;                  // -d v_h / sqrt(|v_h|^2 + eps^2) and n x a / R, the centre at most height up
};

// Params from objects14_gpu.pack's packing (kPk doubles: the object's and its floor pair's constants, the law's options, iterations
// and line-search iterations in the first 32, then the floor pair's law, cone, solreffriction and impact [32, 39), then its body pairs'
// law, cone, condim, friction, solref, solimp, margin, gap, solreffriction and impact [40, 58), then the medium's density, the air
// forces' and the rolling resistance's flags and coefficients [58, 73)), as bindings/objects14_ext.cu and core/soft/gpu/objx14.cuh
// read it
DN_HOST_DEVICE inline Params unpack(const double* pk) {
  Params o{};
  o.mass = pk[0];
  for (int k = 0; k < 3; ++k) o.inertia[k] = pk[1 + k];
  o.radius = pk[4]; o.condim = static_cast<int>(pk[5]); o.mu = pk[6];
  o.solref[0] = pk[7]; o.solref[1] = pk[8];
  for (int k = 0; k < 5; ++k) o.solimp[k] = pk[9 + k];
  o.margin = pk[14]; o.gap = pk[15];
  for (int k = 0; k < 3; ++k) { o.floor_pos[k] = pk[16 + k]; o.floor_z[k] = pk[19 + k]; o.gravity[k] = pk[23 + k]; }
  o.has_floor = static_cast<int>(pk[22]);
  o.h = pk[26]; o.impratio = pk[27]; o.tolerance = pk[28]; o.ls_tolerance = pk[29];
  o.iterations = static_cast<int>(pk[30]); o.ls_iterations = static_cast<int>(pk[31]);
  o.law = static_cast<int>(pk[32]); o.cone = static_cast<int>(pk[33]);
  o.solreffriction[0] = pk[34]; o.solreffriction[1] = pk[35];
  for (int k = 0; k < 3; ++k) o.impact[k] = pk[36 + k];
  o.b_law = static_cast<int>(pk[40]); o.b_cone = static_cast<int>(pk[41]); o.b_condim = static_cast<int>(pk[42]);
  o.b_mu = pk[43]; o.b_solref[0] = pk[44]; o.b_solref[1] = pk[45];
  for (int k = 0; k < 5; ++k) o.b_solimp[k] = pk[46 + k];
  o.b_margin = pk[51]; o.b_gap = pk[52]; o.b_solreffriction[0] = pk[53]; o.b_solreffriction[1] = pk[54];
  for (int k = 0; k < 3; ++k) o.b_impact[k] = pk[55 + k];
  o.rho = pk[58];
  o.drag_on = static_cast<int>(pk[59]); o.drag_cd = pk[60]; o.drag_area = pk[61]; o.drag_vmin = pk[62];
  o.lift_on = static_cast<int>(pk[63]); o.lift_area = pk[64]; o.lift_radius = pk[65]; o.lift_cmax = pk[66]; o.lift_hmin = pk[67];
  o.ang_damp = pk[68];
  o.roll_on = static_cast<int>(pk[69]); o.roll_decel = pk[70]; o.roll_height = pk[71]; o.roll_eps = pk[72];
  return o;
}

// the object's params for its body contacts: its body pairs' parameters in the pair fields (law, cone, condim, friction, solref,
// solimp, margin, gap, solreffriction, impact); every other field the object's
DN_HOST_DEVICE inline Params body_params(const Params& o) {
  Params b = o;
  b.law = o.b_law; b.cone = o.b_cone; b.condim = o.b_condim; b.mu = o.b_mu;
  for (int k = 0; k < 2; ++k) { b.solref[k] = o.b_solref[k]; b.solreffriction[k] = o.b_solreffriction[k]; }
  for (int k = 0; k < 5; ++k) b.solimp[k] = o.b_solimp[k];
  b.margin = o.b_margin; b.gap = o.b_gap;
  for (int k = 0; k < 3; ++k) b.impact[k] = o.b_impact[k];
  return b;
}

template <class T> DN_HOST_DEVICE T sdot(const T* a, const T* b, int n) {   // newton.h dot (mju_dot's accumulation order)
  T r0 = T(0), r1 = T(0), r2 = T(0), r3 = T(0);
  int i = 0;
  for (; i + 4 <= n; i += 4) { r0 = r0 + a[i] * b[i]; r1 = r1 + a[i + 1] * b[i + 1]; r2 = r2 + a[i + 2] * b[i + 2]; r3 = r3 + a[i + 3] * b[i + 3]; }
  T res = (r0 + r2) + (r1 + r3);
  const int rem = n - i;
  if (rem == 1) res = res + a[i] * b[i];
  else if (rem == 2) res = res + (a[i] * b[i] + a[i + 1] * b[i + 1]);
  else if (rem == 3) res = res + (a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2]);
  return res;
}

// the floor rows of one object at (q, v): J (nr x 6), aref, D, and the rows' count (0 without contact); an elliptic floor pair: its
// three rows (normal, two tangents), cone 1 and the regularized cone's mu (cmu) and friction (cfric) for newton.h's cone
template <class S> struct Rows {
  int n = 0, cone = 0;
  S J[kMaxRows][kNv], aref[kMaxRows], D[kMaxRows];
  S cmu = S(0), cfric = S(0);
};

// the floor contact of one object at q: its distance and the frame's rows of the contact point's velocity Jacobian jc [3][6] (the
// floor is the contact's first side: J v is the point's velocity in the frame); false without a contact (dist >= margin). The point:
// the staged contact's (mid-overlap), or with surface the ball's lowest point (the impact phase's rows at the touch, law14.h impact_phase)
template <class S> DN_HOST_DEVICE bool floor_contact(const Params& o, const S* q, S (*jc)[kNv], S* dist, bool surface = false) {
  if (o.condim == 0 || !o.has_floor) return false;
  const V3<S> pos1{S(o.floor_pos[0]), S(o.floor_pos[1]), S(o.floor_pos[2])}, z1{S(o.floor_z[0]), S(o.floor_z[1]), S(o.floor_z[2])};
  const V3<S> c{q[0], q[1], q[2]};
  PreContact<S> pc[1];
  if (!plane_sphere<S, double>(pc, o.margin, pos1, z1, c, o.radius, 0) || !(pc[0].dist < o.margin)) return false;
  V3<S> fr[3];
  make_frame(pc[0].normal, pc[0].tangent, fr);
  S qn[4] = {q[3], q[4], q[5], q[6]}, Ro[9];
  quat_normalize(qn);
  quat_to_mat(qn, Ro);
  const S r[3] = {surface ? S(0) - S(o.radius) * pc[0].normal.x : pc[0].pos.x - q[0],
                  surface ? S(0) - S(o.radius) * pc[0].normal.y : pc[0].pos.y - q[1],
                  surface ? S(0) - S(o.radius) * pc[0].normal.z : pc[0].pos.z - q[2]};
  S Jp[3][kNv];
  for (int a = 0; a < 3; ++a)
    for (int i = 0; i < kNv; ++i) Jp[a][i] = S(a == i ? 1.0 : 0.0);
  for (int k = 0; k < 3; ++k) {
    const S e[3] = {Ro[k], Ro[3 + k], Ro[6 + k]};
    Jp[0][3 + k] = e[1] * r[2] - e[2] * r[1];
    Jp[1][3 + k] = e[2] * r[0] - e[0] * r[2];
    Jp[2][3 + k] = e[0] * r[1] - e[1] * r[0];
  }
  for (int d = 0; d < 3; ++d)
    for (int i = 0; i < kNv; ++i) jc[d][i] = fr[d].x * Jp[0][i] + fr[d].y * Jp[1][i] + fr[d].z * Jp[2][i];
  *dist = pc[0].dist;
  return true;
}

template <class S> DN_HOST_DEVICE void floor_rows(const Params& o, const S* q, const S* v, Rows<S>& rows) {
  using so3::js_sqrt;
  rows.n = 0;
  S jc[3][kNv], dist0;
  if (!floor_contact(o, q, jc, &dist0)) return;
  const double mu = o.mu > 1e-5 ? o.mu : 1e-5;   // mjMINMU
  const double tran = 1.0 / o.mass;
  const SolParam sp = sol_param(o.solref, o.solimp, o.h);
  const KB kb = stiffness_damping(sp, false);
  const double margin = o.margin - o.gap;   // includemargin
  const S dist = dist0;
  const S imp = impedance(sp.imp, dist, margin);
  rows.cone = 0;
  if (o.condim == 1) {
    rows.n = 1;
    for (int i = 0; i < kNv; ++i) rows.J[0][i] = jc[0][i];
    rows.D[0] = S(1) / regularizer(imp, tran);
  } else if (o.cone == 1) {   // the elliptic cone (law14.h object_floor_rows): the normal and two tangents, diagA tran each, MuJoCo's R
    rows.n = 3;
    rows.cone = 1;
    S R[3];
    for (int k = 0; k < 3; ++k) {
      for (int i = 0; i < kNv; ++i) rows.J[k][i] = jc[k][i];
      R[k] = regularizer(imp, tran);
    }
    R[1] = R[0] / S(o.impratio > kMinVal ? o.impratio : kMinVal);   // elliptic_R
    rows.cmu = S(mu) * js_sqrt(R[1] / R[0]);
    rows.cfric = S(mu);
    R[2] = R[1] * S(mu) * S(mu) / (S(mu) * S(mu));
    for (int k = 0; k < 3; ++k) rows.D[k] = S(1) / R[k];
    const double* ref = (o.solreffriction[0] != 0.0 || o.solreffriction[1] != 0.0) ? o.solreffriction : o.solref;   // friction_kb
    const KB kf = stiffness_damping(sol_param(ref, o.solimp, o.h), true);
    for (int rr = 0; rr < 3; ++rr) {
      S vel = S(0);
      for (int i = 0; i < kNv; ++i) vel = vel + rows.J[rr][i] * v[i];
      rows.aref[rr] = reference_accel(rr == 0 ? kb : kf, imp, vel, dist, margin);
    }
    return;
  } else {
    rows.n = 4;
    int rr = 0;
    for (int k = 1; k < 3; ++k)
      for (int s = 0; s < 2; ++s, ++rr) {
        const S sg = S(s == 0 ? mu : -mu);
        for (int i = 0; i < kNv; ++i) rows.J[rr][i] = jc[0][i] + sg * jc[k][i];
      }
    const S R0 = regularizer(imp, tran + mu * mu * tran);
    const S Dpy = S(1) / pyramid_regularizer(R0, mu, o.impratio);
    for (int j = 0; j < 4; ++j) rows.D[j] = Dpy;
  }
  for (int rr = 0; rr < rows.n; ++rr) {
    S vel = S(0);
    for (int i = 0; i < kNv; ++i) vel = vel + rows.J[rr][i] * v[i];
    rows.aref[rr] = reference_accel(kb, imp, vel, dist, margin);
  }
}

// ---- newton.h's solve, nv 6, rows <= 4, M diagonal (stored full, as newton.h reads it) ----
template <class T> DN_HOST_DEVICE int chol_factor(T* L, int n, T mindiag) {
  using so3::js_sqrt;
  int rank = n;
  for (int j = 0; j < n; ++j) {
    T tmp = L[j * n + j] - sdot(L + j * n, L + j * n, j);
    if (tmp < mindiag) {
      tmp = mindiag;
      --rank;
      for (int i = j + 1; i < n; ++i) L[i * n + j] = T(0);
      L[j * n + j] = js_sqrt(tmp);
      continue;
    }
    L[j * n + j] = js_sqrt(tmp);
    const T inv = T(1) / L[j * n + j];
    for (int i = j + 1; i < n; ++i) L[i * n + j] = (L[i * n + j] - sdot(L + i * n, L + j * n, j)) * inv;
  }
  return rank;
}
template <class T> DN_HOST_DEVICE void chol_solve(const T* L, T* res, const T* vec, int n) {
  if (res != vec) for (int i = 0; i < n; ++i) res[i] = vec[i];
  for (int i = 0; i < n; ++i) res[i] = (res[i] - sdot(L + i * n, res, i)) / L[i * n + i];
  for (int i = n - 1; i >= 0; --i) {
    T x = res[i];   // (in a register: through memory every term waits for the store before it)
    for (int j = i + 1; j < n; ++j) x = x - L[j * n + i] * res[j];
    res[i] = x / L[i * n + i];
  }
}
template <class T> DN_HOST_DEVICE int chol_update(T* L, T* x, int n, bool plus) {
  using so3::js_sqrt;
  int rank = n;
  for (int k = 0; k < n; ++k) {
    if (x[k] == T(0)) continue;
    const T Lkk = L[k * n + k];
    T tmp = plus ? Lkk * Lkk + x[k] * x[k] : Lkk * Lkk - x[k] * x[k];
    if (tmp < T(kMinVal)) { tmp = T(kMinVal); --rank; }
    const T r = js_sqrt(tmp), c = r / Lkk, cinv = T(1) / c, s = x[k] / Lkk;
    L[k * n + k] = r;
    for (int i = k + 1; i < n; ++i) {
      L[i * n + k] = plus ? (L[i * n + k] + s * x[i]) * cinv : (L[i * n + k] - s * x[i]) * cinv;
      x[i] = c * x[i] - s * L[i * n + k];
    }
  }
  return rank;
}

template <class T> struct Solve {
  const T *M, *qfrc_smooth, *qacc_smooth;
  const Rows<T>* rows;
  int iterations, ls_iterations;
  T tolerance, ls_tolerance;
};

template <class T> struct Ctx {
  T scale, cost;
  T qacc[kNv], Ma[kNv], qfrc_c[kNv], grad[kNv], Mgrad[kNv], search[kNv], Mv[kNv], L[kNv * kNv];
  T Jaref[kMaxRows], force[kMaxRows], Jv[kMaxRows], quad[3 * kMaxRows], quadGauss[3];
  T Hc[9], Lcone[kNv * kNv];   // an elliptic floor contact's cone Hessian, and the factor with it (newton.h)
  int state[kMaxRows];
  int LSiter, ncone;           // ncone: the elliptic contact is in the cone zone
};

template <class T> DN_HOST_DEVICE void mul_sym(const T* M, const T* v, T* res) {
  for (int i = 0; i < kNv; ++i) res[i] = sdot(M + i * kNv, v, kNv);
}
// newton.h constraint_update: rows 0..2 of an elliptic floor pair (R.cone) as MuJoCo's elliptic contact, else row by row; Hc
// (non-null): the cone zone's Hessian. Any scalar (the tangent map evaluates the forces in Dual)
template <class T> DN_HOST_DEVICE T constraint_update(const Rows<T>& R, const T* jar, T* force, int* state, T* Hc = nullptr) {
  using so3::js_sqrt;
  T cost = T(0);
  for (int i = 0; i < R.n; ++i) force[i] = T(0) - R.D[i] * jar[i];
  int i0 = 0;
  if (R.cone) {
    i0 = 3;
    const T mu = R.cmu, fr = R.cfric;
    const T U[3] = {jar[0] * mu, jar[1] * fr, jar[2] * fr};
    const T N = U[0], T2 = U[1] * U[1] + U[2] * U[2];
    const T Tn = js_sqrt(T2);
    if (N >= mu * Tn || (Tn <= T(0) && N >= T(0))) {
      force[0] = force[1] = force[2] = T(0);
      state[0] = kSatisfied;
    } else if (mu * N + Tn <= T(0) || (Tn <= T(0) && N < T(0))) {
      for (int j = 0; j < 3; ++j) cost = cost + T(0.5) * R.D[j] * jar[j] * jar[j];
      state[0] = kQuadratic;
    } else {
      const T Dm = R.D[0] / (mu * mu * (T(1) + mu * mu));
      const T NmT = N - mu * Tn;
      cost = cost + T(0.5) * Dm * NmT * NmT;
      force[0] = T(0) - Dm * NmT * mu;
      for (int j = 1; j < 3; ++j) force[j] = (T(0) - force[0]) / Tn * U[j] * fr;
      state[0] = kCone;
      if (Hc) {
        T scl = (T(0) - mu) / Tn;
        Hc[0] = T(1);
        for (int j = 1; j < 3; ++j) Hc[j] = scl * U[j];
        scl = mu * N / (Tn * Tn * Tn);
        for (int a = 1; a < 3; ++a)
          for (int j = a; j < 3; ++j) Hc[a * 3 + j] = scl * U[j] * U[a];
        scl = mu * mu - mu * N / Tn;
        for (int j = 1; j < 3; ++j) Hc[j * 4] = Hc[j * 4] + scl;
        for (int a = 0; a < 3; ++a) {
          scl = Dm * (a == 0 ? mu : fr);
          for (int j = a; j < 3; ++j) Hc[a * 3 + j] = Hc[a * 3 + j] * (scl * (j == 0 ? mu : fr));
        }
        for (int a = 0; a < 3; ++a)
          for (int j = a + 1; j < 3; ++j) Hc[j * 3 + a] = Hc[a * 3 + j];
      }
    }
    state[1] = state[2] = state[0];
  }
  for (int i = i0; i < R.n; ++i) {
    if (jar[i] >= T(0)) { force[i] = T(0); state[i] = kSatisfied; }
    else { state[i] = kQuadratic; cost = cost + T(0.5) * R.D[i] * jar[i] * jar[i]; }
  }
  return cost;
}
template <class T> DN_HOST_DEVICE void mul_JT(const Rows<T>& R, const T* f, T* res) {
  for (int i = 0; i < kNv; ++i) res[i] = T(0);
  for (int r = 0; r < R.n; ++r) {
    if (f[r] == T(0)) continue;
    for (int i = 0; i < kNv; ++i) res[i] = res[i] + R.J[r][i] * f[r];
  }
}
template <class T> DN_HOST_DEVICE void update_constraint(const Solve<T>& p, Ctx<T>& c) {
  c.cost = constraint_update(*p.rows, c.Jaref, c.force, c.state, c.Hc);
  c.ncone = p.rows->cone && c.state[0] == kCone;
  mul_JT(*p.rows, c.force, c.qfrc_c);
  T gauss = T(0);
  for (int i = 0; i < kNv; ++i) gauss = gauss + T(0.5) * (c.Ma[i] - p.qfrc_smooth[i]) * (c.qacc[i] - p.qacc_smooth[i]);
  c.cost = c.cost + gauss;
}
template <class T> DN_HOST_DEVICE void update_grad(const Solve<T>& p, Ctx<T>& c) {
  for (int i = 0; i < kNv; ++i) c.grad[i] = c.Ma[i] - p.qfrc_smooth[i] - c.qfrc_c[i];
}
template <class T> DN_HOST_DEVICE void hessian_cone(const Solve<T>& p, Ctx<T>& c);
template <class T> DN_HOST_DEVICE void factorize_hessian(const Solve<T>& p, Ctx<T>& c) {
  const Rows<T>& R = *p.rows;
  for (int k = 0; k < kNv * kNv; ++k) c.L[k] = T(0);
  for (int r = 0; r < R.n; ++r) {
    if (c.state[r] != kQuadratic) continue;
    for (int i = 0; i < kNv; ++i) {
      if (R.J[r][i] == T(0)) continue;
      const T s = R.J[r][i] * R.D[r];
      for (int j = 0; j <= i; ++j) c.L[i * kNv + j] = c.L[i * kNv + j] + R.J[r][j] * s;
    }
  }
  for (int i = 0; i < kNv; ++i)
    for (int j = 0; j <= i; ++j) c.L[i * kNv + j] = c.L[i * kNv + j] + p.M[i * kNv + j];
  chol_factor(c.L, kNv, T(kMinVal));
  if (c.ncone) hessian_cone(p, c);
}
// newton.h hessian_cone: Lcone = L, then the rank-1 updates by the rows of L_c' J (L_c = chol(Hc))
template <class T> DN_HOST_DEVICE void hessian_cone(const Solve<T>& p, Ctx<T>& c) {
  const Rows<T>& R = *p.rows;
  for (int k = 0; k < kNv * kNv; ++k) c.Lcone[k] = c.L[k];
  T local[9], LTJ[3][kNv];
  for (int a = 0; a < 9; ++a) local[a] = c.Hc[a];
  chol_factor(local, 3, T(kMinVal));
  for (int a = 0; a < 3; ++a)
    for (int j = 0; j < kNv; ++j) LTJ[a][j] = T(0);
  for (int r = 0; r < 3; ++r)
    for (int cc = 0; cc <= r; ++cc)
      for (int j = 0; j < kNv; ++j) LTJ[cc][j] = LTJ[cc][j] + R.J[r][j] * local[r * 3 + cc];
  for (int r = 0; r < 3; ++r) chol_update(c.Lcone, LTJ[r], kNv, true);
}
template <class T> DN_HOST_DEVICE const T* hfactor(const Ctx<T>& c) { return c.ncone ? c.Lcone : c.L; }
template <class T> DN_HOST_DEVICE void hessian_incremental(const Solve<T>& p, Ctx<T>& c, const int* oldstate) {
  using so3::js_sqrt;
  const Rows<T>& R = *p.rows;
  T x[kNv];
  for (int r = 0; r < R.n; ++r) {
    const bool was = oldstate[r] == kQuadratic, is = c.state[r] == kQuadratic;
    if (was == is) continue;
    const T sq = js_sqrt(R.D[r]);
    for (int i = 0; i < kNv; ++i) x[i] = R.J[r][i] * sq;
    if (chol_update(c.L, x, kNv, is) < kNv) { factorize_hessian(p, c); return; }
  }
  if (c.ncone) hessian_cone(p, c);
}

template <class T> struct Pnt { T alpha, cost, d0, d1; };

template <class T> DN_HOST_DEVICE void prepare(const Solve<T>& p, Ctx<T>& c) {
  const Rows<T>& R = *p.rows;
  c.quadGauss[0] = T(0);
  c.quadGauss[1] = sdot(c.search, c.Ma, kNv) - sdot(p.qfrc_smooth, c.search, kNv);
  c.quadGauss[2] = T(0.5) * sdot(c.search, c.Mv, kNv);
  for (int r = 0; r < R.n; ++r) {
    T* quad = c.quad + 3 * r;
    const T DJ0 = R.D[r] * c.Jaref[r];
    quad[0] = c.Jaref[r] * DJ0;
    quad[1] = c.Jv[r] * DJ0;
    quad[2] = c.Jv[r] * R.D[r] * c.Jv[r];
    if (R.cone && r == 0) {   // the elliptic contact (newton.h prepare): the vector quadratic, U0, V0, UU, UV, VV, Dm in quad[3..8]
      const T mu = R.cmu, fr = R.cfric;
      for (int j = 1; j < 3; ++j) {
        const T DJj = R.D[j] * c.Jaref[j];
        quad[0] = quad[0] + c.Jaref[j] * DJj;
        quad[1] = quad[1] + c.Jv[j] * DJj;
        quad[2] = quad[2] + c.Jv[j] * R.D[j] * c.Jv[j];
      }
      T UU = T(0), UV = T(0), VV = T(0);
      for (int j = 1; j < 3; ++j) {
        const T U = c.Jaref[j] * fr, V = c.Jv[j] * fr;
        UU = UU + U * U; UV = UV + U * V; VV = VV + V * V;
      }
      quad[3] = c.Jaref[0] * mu; quad[4] = c.Jv[0] * mu; quad[5] = UU; quad[6] = UV; quad[7] = VV;
      quad[8] = R.D[0] / ((mu * mu) * (T(1) + (mu * mu)));
      r += 2;
    }
    quad[0] = quad[0] * T(0.5);
    quad[2] = quad[2] * T(0.5);
  }
}
// newton.h elliptic_cost_dif
template <class T> DN_HOST_DEVICE T elliptic_cost_dif(const T* quad, T alpha, T mu, T Dm) {
  using so3::js_sqrt;
  const T U0 = quad[3], V0 = quad[4], UU = quad[5], UV = quad[6], VV = quad[7];
  int zone0 = 0;
  T T0 = T(0);
  if (UU <= T(0)) {
    zone0 = U0 < T(0) ? 2 : 1;
  } else {
    T0 = js_sqrt(UU);
    zone0 = U0 >= mu * T0 ? 1 : (mu * U0 + T0 <= T(0) ? 2 : 3);
  }
  const T N = U0 + alpha * V0, Tsqr = UU + alpha * (T(2) * UV + alpha * VV);
  int za = 0;
  T Tn = T(0);
  if (Tsqr <= T(0)) {
    za = N < T(0) ? 2 : 1;
  } else {
    Tn = js_sqrt(Tsqr);
    za = N >= mu * Tn ? 1 : (mu * N + Tn <= T(0) ? 2 : 3);
  }
  if (zone0 == 1 && za == 1) return T(0);
  if (zone0 == 2 && za == 2) return alpha * alpha * quad[2] + alpha * quad[1];
  if (zone0 == 3 && za == 3) {
    const T Tsqr_delta = alpha * (T(2) * UV + alpha * VV), T_delta = Tsqr_delta / (Tn + T0);
    const T r_delta = alpha * V0 - mu * T_delta, r0 = U0 - mu * T0;
    return T(0.5) * Dm * r_delta * (T(2) * r0 + r_delta);
  }
  if (zone0 == 3 && za == 2) {
    const T dq = alpha * (alpha * quad[2] + quad[1]), b0 = mu * U0 + T0;
    return dq + T(0.5) * Dm * b0 * b0;
  }
  if (zone0 == 2 && za == 3) {
    const T dq = alpha * (alpha * quad[2] + quad[1]), b = mu * N + Tn;
    return dq - T(0.5) * Dm * b * b;
  }
  if (zone0 == 1 && za == 2) return alpha * alpha * quad[2] + alpha * quad[1] + quad[0];
  if (zone0 == 1 && za == 3) { const T r = N - mu * Tn; return T(0.5) * Dm * r * r; }
  if (zone0 == 3 && za == 1) { const T r0 = U0 - mu * T0; return T(0) - T(0.5) * Dm * r0 * r0; }
  if (zone0 == 2 && za == 1) return T(0) - quad[0];
  return T(0);
}
template <class T> DN_HOST_DEVICE void eval(const Solve<T>& p, Ctx<T>& c, Pnt<T>& pt) {
  using so3::js_sqrt;
  const Rows<T>& R = *p.rows;
  T Q0 = T(0), Q1 = c.quadGauss[1], Q2 = c.quadGauss[2], cost = T(0), e0 = T(0), e1 = T(0);
  for (int r = 0; r < R.n; ++r) {
    if (R.cone && r == 0) {   // newton.h eval's elliptic branch
      const T* quad = c.quad;
      const T mu = R.cmu, alpha = pt.alpha;
      const T U0 = quad[3], V0 = quad[4], UU = quad[5], UV = quad[6], VV = quad[7], Dm = quad[8];
      cost = cost + elliptic_cost_dif(quad, alpha, mu, Dm);
      const T N = U0 + alpha * V0, Tsqr = UU + alpha * (T(2) * UV + alpha * VV);
      if (Tsqr <= T(0)) {
        if (N < T(0)) { e0 = e0 + (T(2) * alpha * quad[2] + quad[1]); e1 = e1 + T(2) * quad[2]; }
      } else {
        const T Tn = js_sqrt(Tsqr);
        if (N >= mu * Tn) {
        } else if (mu * N + Tn <= T(0)) {
          e0 = e0 + (T(2) * alpha * quad[2] + quad[1]); e1 = e1 + T(2) * quad[2];
        } else {
          const T N1 = V0, T1 = (UV + alpha * VV) / Tn, T2 = VV / Tn - (UV + alpha * VV) * T1 / (Tn * Tn);
          e0 = e0 + Dm * (N - mu * Tn) * (N1 - mu * T1);
          e1 = e1 + Dm * ((N1 - mu * T1) * (N1 - mu * T1) + (N - mu * Tn) * (T(0) - mu * T2));
        }
      }
      r += 2;
      continue;
    }
    const T x = c.Jaref[r] + pt.alpha * c.Jv[r];
    const T cost0 = c.Jaref[r] < T(0) ? c.quad[3 * r] : T(0);
    if (x < T(0)) { Q0 = Q0 + (c.quad[3 * r] - cost0); Q1 = Q1 + c.quad[3 * r + 1]; Q2 = Q2 + c.quad[3 * r + 2]; }
    else cost = cost - cost0;
  }
  cost = cost + (pt.alpha * pt.alpha * Q2 + pt.alpha * Q1 + Q0);
  pt.cost = cost;
  if (R.cone) {   // the elliptic contact's derivatives, then the quadratic total's (MuJoCo's order)
    pt.d0 = e0 + (T(2) * pt.alpha * Q2 + Q1);
    pt.d1 = e1 + T(2) * Q2;
  } else {
    pt.d0 = T(2) * pt.alpha * Q2 + Q1;
    pt.d1 = T(2) * Q2;
  }
  if (pt.d1 <= T(0)) pt.d1 = T(kMinVal);
  ++c.LSiter;
}
template <class T> DN_HOST_DEVICE bool update_bracket(const Solve<T>& p, Ctx<T>& c, Pnt<T>& pt, const Pnt<T>* cand, Pnt<T>& pnext) {
  int flag = 0;
  for (int i = 0; i < 3; ++i) {
    if (pt.d0 < T(0) && cand[i].d0 < T(0) && pt.d0 < cand[i].d0) { pt = cand[i]; flag = 1; }
    else if (pt.d0 > T(0) && cand[i].d0 > T(0) && pt.d0 > cand[i].d0) { pt = cand[i]; flag = 2; }
  }
  if (flag) { pnext.alpha = pt.alpha - pt.d0 / pt.d1; eval(p, c, pnext); }
  return flag != 0;
}
template <class T> DN_HOST_DEVICE T tabs(T x) { return x < T(0) ? T(0) - x : x; }
template <class T> DN_HOST_DEVICE T search(const Solve<T>& p, Ctx<T>& c, T tolerance, int ls_iterations, T* improvement) {
  using so3::js_sqrt;
  const Rows<T>& R = *p.rows;
  c.LSiter = 0;
  *improvement = T(0);
  const T snorm = js_sqrt(sdot(c.search, c.search, kNv));
  if (snorm < T(kMinVal)) return T(0);
  const T gtol = tolerance * snorm / c.scale;
  mul_sym(p.M, c.search, c.Mv);
  for (int r = 0; r < R.n; ++r) c.Jv[r] = sdot(R.J[r], c.search, kNv);
  prepare(p, c);
  Pnt<T> p0{}, p1{}, p2{}, pmid{}, p1next{}, p2next{};
  p0.alpha = T(0);
  eval(p, c, p0);
  p1.alpha = p0.alpha - p0.d0 / p0.d1;
  eval(p, c, p1);
  if (tabs(p1.d0) < gtol && (p1.alpha == T(0) || p1.cost < T(0))) { *improvement = T(0) - p1.cost; return p1.alpha; }
  const int dir = p1.d0 < T(0) ? +1 : -1;
  p2 = p0;
  while (p1.d0 * T(dir) <= T(0) - gtol && c.LSiter < ls_iterations) {
    p2 = p1;
    p1.alpha = p1.alpha - p1.d0 / p1.d1;
    eval(p, c, p1);
    if (tabs(p1.d0) < gtol && p1.cost < T(0)) { *improvement = T(0) - p1.cost; return p1.alpha; }
  }
  if (c.LSiter >= ls_iterations) { *improvement = T(0) - p1.cost; return p1.alpha; }
  p2next = p1;
  p1next.alpha = p1.alpha - p1.d0 / p1.d1;
  eval(p, c, p1next);
  while (c.LSiter < ls_iterations) {
    pmid.alpha = T(0.5) * (p1.alpha + p2.alpha);
    eval(p, c, pmid);
    const Pnt<T> cand[3] = {p1next, p2next, pmid};
    T bestcost = T(0);
    int best = -1;
    for (int i = 0; i < 3; ++i)
      if (tabs(cand[i].d0) < gtol && (best == -1 || cand[i].cost < bestcost)) { bestcost = cand[i].cost; best = i; }
    if (best >= 0) { *improvement = T(0) - cand[best].cost; return cand[best].alpha; }
    const bool b1 = update_bracket(p, c, p1, cand, p1next);
    const bool b2 = update_bracket(p, c, p2, cand, p2next);
    if (!b1 && !b2) { *improvement = T(0) - pmid.cost; return pmid.alpha; }
  }
  if (p1.cost <= p2.cost && p1.cost < T(0)) { *improvement = T(0) - p1.cost; return p1.alpha; }
  if (p2.cost <= p1.cost && p2.cost < T(0)) { *improvement = T(0) - p2.cost; return p2.alpha; }
  return T(0);
}

// newton.h solve: qacc (in place, from the warm start), the final rows' states and H's factor at them; returns 1 if a stopping test
// held (0: the iterations ran out or the line search stalled)
template <class T> DN_HOST_DEVICE int newton_solve(const Solve<T>& p, const T* warm, T* qacc, int* state_out, T* L_out) {
  using so3::js_sqrt;
  const Rows<T>& R = *p.rows;
  Ctx<T> c;
  c.ncone = 0;
  for (int i = 0; i < kNv; ++i) qacc[i] = p.qacc_smooth[i];
  {   // warm start: kept unless its total cost exceeds qacc_smooth's
    T jar[kMaxRows], f[kMaxRows], Mv[kNv], da[kNv];
    int st[kMaxRows];
    for (int r = 0; r < R.n; ++r) jar[r] = sdot(R.J[r], warm, kNv) - R.aref[r];
    T cost_warm = constraint_update(R, jar, f, st);
    for (int i = 0; i < kNv; ++i) da[i] = warm[i] - p.qacc_smooth[i];
    mul_sym(p.M, da, Mv);
    cost_warm = cost_warm + T(0.5) * sdot(da, Mv, kNv);
    for (int r = 0; r < R.n; ++r) jar[r] = sdot(R.J[r], p.qacc_smooth, kNv) - R.aref[r];
    const T cost_smooth = constraint_update(R, jar, f, st);
    if (!(cost_warm > cost_smooth)) for (int i = 0; i < kNv; ++i) qacc[i] = warm[i];
  }
  T tr = T(0);
  for (int i = 0; i < kNv; ++i) tr = tr + p.M[i * kNv + i];
  c.scale = T(1) / tr;
  for (int i = 0; i < kNv; ++i) c.qacc[i] = qacc[i];
  mul_sym(p.M, c.qacc, c.Ma);
  for (int r = 0; r < R.n; ++r) c.Jaref[r] = sdot(R.J[r], c.qacc, kNv) - R.aref[r];
  update_constraint(p, c);
  update_grad(p, c);
  T LM[kNv * kNv];
  for (int k = 0; k < kNv * kNv; ++k) LM[k] = p.M[k];
  chol_factor(LM, kNv, T(kMinVal));
  chol_solve(LM, c.Mgrad, c.grad, kNv);
  const T gap0 = T(0.5) * c.scale * sdot(c.grad, c.Mgrad, kNv);
  const bool flg_gap = (gap0 > T(0) ? gap0 : T(0)) < p.tolerance;
  const bool flg_gradient = c.scale * js_sqrt(sdot(c.grad, c.grad, kNv)) < p.tolerance;
  bool done = flg_gap && flg_gradient;
  if (!done) {
    factorize_hessian(p, c);
    chol_solve(hfactor(c), c.Mgrad, c.grad, kNv);
    const T g1 = T(0.5) * c.scale * sdot(c.grad, c.Mgrad, kNv);
    done = flg_gradient && (g1 > T(0) ? g1 : T(0)) < p.tolerance;
  }
  for (int i = 0; i < kNv; ++i) c.search[i] = T(0) - c.Mgrad[i];
  int iter = 0;
  bool stalled = false;
  while (!done && iter < p.iterations) {
    T ls_improvement = T(0);
    const T alpha = search(p, c, p.tolerance * p.ls_tolerance, p.ls_iterations, &ls_improvement);
    if (alpha == T(0)) { stalled = true; break; }
    for (int i = 0; i < kNv; ++i) { c.qacc[i] = c.qacc[i] + alpha * c.search[i]; c.Ma[i] = c.Ma[i] + alpha * c.Mv[i]; }
    for (int r = 0; r < R.n; ++r) c.Jaref[r] = c.Jaref[r] + alpha * c.Jv[r];
    int oldstate[kMaxRows];
    for (int r = 0; r < R.n; ++r) oldstate[r] = c.state[r];
    update_constraint(p, c);
    hessian_incremental(p, c, oldstate);
    update_grad(p, c);
    chol_solve(hfactor(c), c.Mgrad, c.grad, kNv);
    const T improvement = c.scale * ls_improvement;
    const T gradient = c.scale * js_sqrt(sdot(c.grad, c.grad, kNv));
    const T dec = T(0.5) * c.scale * sdot(c.grad, c.Mgrad, kNv);
    const T decrement = dec > T(0) ? dec : T(0);
    ++iter;
    if ((improvement > T(0) && improvement < p.tolerance) || gradient < p.tolerance || decrement < p.tolerance) { done = true; break; }
    for (int i = 0; i < kNv; ++i) c.search[i] = T(0) - c.Mgrad[i];
  }
  for (int i = 0; i < kNv; ++i) qacc[i] = c.qacc[i];
  for (int r = 0; r < R.n; ++r) state_out[r] = c.state[r];
  factorize_hessian(p, c);
  const T* Lf = hfactor(c);   // with the elliptic contact in the cone zone, the factor of H with its cone Hessian (newton.h)
  for (int k = 0; k < kNv * kNv; ++k) L_out[k] = Lf[k];
  (void)stalled;
  return done ? 1 : 0;
}

// the smooth terms (any scalar)
template <class S> DN_HOST_DEVICE void smooth(const Params& o, const S* q, const S* v, S* acc_s, S* qfrc) {
  using so3::js_sqrt;
  const S w[3] = {v[3], v[4], v[5]};
  const S Iw[3] = {S(o.inertia[0]) * w[0], S(o.inertia[1]) * w[1], S(o.inertia[2]) * w[2]};
  const S wxIw[3] = {w[1] * Iw[2] - w[2] * Iw[1], w[2] * Iw[0] - w[0] * Iw[2], w[0] * Iw[1] - w[1] * Iw[0]};
  for (int k = 0; k < 3; ++k) {
    acc_s[k] = S(o.gravity[k]);
    acc_s[3 + k] = (S(0) - wxIw[k]) / S(o.inertia[k]);
    qfrc[k] = S(o.mass * o.gravity[k]);
    qfrc[3 + k] = S(0) - wxIw[k];
  }
  if (!o.drag_on && !o.lift_on && !o.roll_on && !(o.ang_damp > 0.0)) return;
  // the air forces and the rolling resistance (the model's coefficients, the format's forms: diffneusim/objects.py): a force F on
  // the centre and an angular acceleration (in the object's frame), at the substep's start (q, v)
  S F[3] = {S(0), S(0), S(0)}, al[3] = {S(0), S(0), S(0)};
  S qn[4] = {q[3], q[4], q[5], q[6]}, R[9];
  quat_normalize(qn);
  quat_to_mat(qn, R);
  const S vx[3] = {v[0], v[1], v[2]};
  const S Wd[3] = {R[0] * w[0] + R[1] * w[1] + R[2] * w[2], R[3] * w[0] + R[4] * w[1] + R[5] * w[2],
                   R[6] * w[0] + R[7] * w[1] + R[8] * w[2]};   // the world angular velocity
  const S nz[3] = {S(o.floor_z[0]), S(o.floor_z[1]), S(o.floor_z[2])};
  const S hgt = (q[0] - S(o.floor_pos[0])) * nz[0] + (q[1] - S(o.floor_pos[1])) * nz[1] + (q[2] - S(o.floor_pos[2])) * nz[2];
  const S v2 = vx[0] * vx[0] + vx[1] * vx[1] + vx[2] * vx[2];
  if (o.drag_on && v2 > S(o.drag_vmin * o.drag_vmin)) {   // |v| > vmin
    const S sp = js_sqrt(v2), c = S(0) - S(0.5 * o.rho * o.drag_area * o.drag_cd) * sp;
    for (int k = 0; k < 3; ++k) F[k] = F[k] + c * vx[k];
  }
  if (o.lift_on && hgt > S(o.lift_hmin)) {   // in the air: the spin's lift (Magnus)
    const S wxv[3] = {Wd[1] * vx[2] - Wd[2] * vx[1], Wd[2] * vx[0] - Wd[0] * vx[2], Wd[0] * vx[1] - Wd[1] * vx[0]};
    const S n2 = wxv[0] * wxv[0] + wxv[1] * wxv[1] + wxv[2] * wxv[2];
    if (n2 > S(1e-18)) {   // |w x v| > 1e-9 (the format's guard, docs/free-objects.md)
      const S nwv = js_sqrt(n2), sp = js_sqrt(v2);
      const S wn = js_sqrt(Wd[0] * Wd[0] + Wd[1] * Wd[1] + Wd[2] * Wd[2]);
      S cl = S(o.lift_radius) * wn / sp;
      if (cl > S(o.lift_cmax)) cl = S(o.lift_cmax);
      const S c = S(0.5 * o.rho * o.lift_area) * cl * v2 / nwv;
      for (int k = 0; k < 3; ++k) F[k] = F[k] + c * wxv[k];
    }
  }
  if (o.ang_damp > 0.0)
    for (int k = 0; k < 3; ++k) al[k] = al[k] - S(o.ang_damp) * w[k];
  if (o.roll_on && !(hgt > S(o.roll_height))) {   // on the floor (at most height up): the rolling resistance, the spin's deceleration
    const S vn = vx[0] * nz[0] + vx[1] * nz[1] + vx[2] * nz[2];
    const S vh[3] = {vx[0] - vn * nz[0], vx[1] - vn * nz[1], vx[2] - vn * nz[2]};
    const S den = js_sqrt(vh[0] * vh[0] + vh[1] * vh[1] + vh[2] * vh[2] + S(o.roll_eps * o.roll_eps));
    S a[3];
    for (int k = 0; k < 3; ++k) { a[k] = (S(0) - S(o.roll_decel)) * vh[k] / den; F[k] = F[k] + S(o.mass) * a[k]; }
    const S aw[3] = {(nz[1] * a[2] - nz[2] * a[1]) / S(o.radius), (nz[2] * a[0] - nz[0] * a[2]) / S(o.radius),
                     (nz[0] * a[1] - nz[1] * a[0]) / S(o.radius)};   // n x a / R, in the world
    for (int k = 0; k < 3; ++k) al[k] = al[k] + R[k] * aw[0] + R[3 + k] * aw[1] + R[6 + k] * aw[2];   // R' (n x a / R)
  }
  for (int k = 0; k < 3; ++k) {
    qfrc[k] = qfrc[k] + F[k];
    acc_s[k] = acc_s[k] + F[k] / S(o.mass);
    qfrc[3 + k] = qfrc[3 + k] + S(o.inertia[k]) * al[k];
    acc_s[3 + k] = acc_s[3 + k] + al[k];
  }
}

// mju_quatIntegrate (step.h quat_integrate's operations, any scalar)
template <class S> struct IsDual { static constexpr bool value = false; };
template <class S, int N> struct IsDual<diff::Dual<S, N>> { static constexpr bool value = true; };

template <class S> DN_HOST_DEVICE void quat_integrate_s(S* quat, const S* vel, double h) {
  using so3::js_sin; using so3::js_cos;
  V3<S> a{vel[0], vel[1], vel[2]};
  const S n = normalize3(a);
  const S angle = S(h) * n;
  S qrot[4] = {S(1), S(0), S(0), S(0)};
  if (angle < 0.0 || angle > 0.0) {
    const S s = js_sin(S(0.5) * angle);
    qrot[0] = js_cos(S(0.5) * angle); qrot[1] = a.x * s; qrot[2] = a.y * s; qrot[3] = a.z * s;
  }
  if constexpr (IsDual<S>::value) {
    // below kMinVal normalize3 gives a fixed axis, so the axis-angle form loses its derivative. The tangent there is that of
    // exp(h w / 2) = (1, h w / 2), exact to first order; the values stay as above. A sphere at rest gets there: its angular velocity
    // is 0, or what rounding leaves of it (tests/test_obj14.py)
    if (n < lit_t<S>(kMinVal))
      for (int k = 0; k < 3; ++k) { S t = S(0.5 * h) * vel[k]; t.v = qrot[1 + k].v; qrot[1 + k] = t; }
  }
  quat_normalize(quat);
  S r[4];
  quat_mul(quat, qrot, r);
  for (int k = 0; k < 4; ++k) quat[k] = r[k];
}

template <class S> DN_HOST_DEVICE inline double sval(const S& x) { return static_cast<double>(x); }
template <class S> struct BaseScalar { using type = S; };   // a Dual's underlying scalar (the impulse's tolerance follows it)
template <class S, int N> struct BaseScalar<diff::Dual<S, N>> { using type = S; };
template <class S, int N> DN_HOST_DEVICE inline double sval(const diff::Dual<S, N>& x) { return static_cast<double>(x.v); }

// The impact phase on one object's floor contact (law14.h impact_phase with one contact against the fixed floor): the contact's touch
// on the path (touch14.h touch_floor: a substep back from the substep's start; 0 when it penetrates over that whole search), and an impact-law
// floor pair whose contact closes faster than impact[0] there (J_n v < -impact[0]) fires, at the touch's rows (the ball's lowest
// point: floor_contact's surface); the impulse is the exact Coulomb impulse (projected Gauss-Seidel: Signorini with the target -e v_n
// on the normal, the tangential impulse projected radially onto the disk mu p_n) on A = J M^-1 J' (3 x 3), b = J v - (-e v_n, 0, 0);
// then v += M^-1 J' p. Returns 1 if it fired (its contact separates after it, so it leaves the substep's soft solve), with *tau its
// touch's time before the substep's start (the event's: the positions then move by tau dv, displace), and *conv 0 if the sweeps ran
// out. Any scalar: against the floor A_nt = 0 and A_tt is isotropic (a free object's point opposite its centre), so the first sweep
// reaches the fixed point exactly, and in Dual the derivative with it.
// the impulse's sweep cap and stopping tolerance (law14.h impact_phase's max_sweeps and tol): X14_IMPACT_ITERS (-DD16_X14_IMPACT_ITERS=N)
// and X14_IMPACT_TOL (-DD16_X14_IMPACT_TOL=tol), independent and each optional; unset keeps 20,000 sweeps and 1e-13 double / 1e-6 float
#if defined(D16_X14_IMPACT_ITERS)
constexpr int kImpactSweeps = D16_X14_IMPACT_ITERS;
static_assert(kImpactSweeps > 0, "D16_X14_IMPACT_ITERS must be positive");
#else
constexpr int kImpactSweeps = 20000;
#endif
#if defined(D16_X14_IMPACT_TOL)
constexpr double kImpactTol = static_cast<double>(D16_X14_IMPACT_TOL);
static_assert(kImpactTol > 0.0, "D16_X14_IMPACT_TOL must be positive");
#else
constexpr double kImpactTol = 0.0;   // 0: the precision default (1e-13 double, 1e-6 float)
#endif
template <class S> DN_HOST_DEVICE int floor_impact(const Params& o, const S* q, S* v, int* conv, S* tau) {
  using so3::js_sqrt;
  *conv = 1;
  *tau = S(0);
  if (o.law != 1) return 0;
  S jc[3][kNv], dist;
  if (!floor_contact(o, q, jc, &dist, true)) return 0;
  S b[3];
  for (int r = 0; r < 3; ++r) {
    b[r] = S(0);
    for (int i = 0; i < kNv; ++i) b[r] = b[r] + jc[r][i] * v[i];
  }
  S s;
  if (x14::touch_floor<S, double>(dist, b[0], x14::kTouchBound * o.h, &s) == x14::kTouchNone || !(b[0] < S(-o.impact[0]))) return 0;
  *tau = s;
  const double minv[kNv] = {1.0 / o.mass, 1.0 / o.mass, 1.0 / o.mass, 1.0 / o.inertia[0], 1.0 / o.inertia[1], 1.0 / o.inertia[2]};
  S A[3][3];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      A[r][c] = S(0);
      for (int i = 0; i < kNv; ++i) A[r][c] = A[r][c] + jc[r][i] * jc[c][i] * S(minv[i]);
    }
  b[0] = b[0] + S(o.impact[1]) * b[0];   // J v - target: v_n (1 + e)
  // the sweeps stop when one changes p by at most tol max(1, max |p|): law14.h's 1e-13 in double, 1e-6 in float (float's rounding)
#if defined(D16_X14_IMPACT_TOL)
  const double mu = o.impact[2], tol = kImpactTol;
#else
  const double mu = o.impact[2], tol = sizeof(typename BaseScalar<S>::type) >= sizeof(double) ? 1e-13 : 1e-6;
#endif
  S p[3] = {S(0), S(0), S(0)};
  int done = 0;
  for (int it = 0; it < kImpactSweeps && !done; ++it) {
    const double old[3] = {sval(p[0]), sval(p[1]), sval(p[2])};
    S r0 = S(0);
    for (int j = 0; j < 3; ++j) r0 = r0 + A[0][j] * p[j];
    const S pn0 = p[0] - (r0 + b[0]) / A[0][0];
    const S pn = pn0 > S(0) ? pn0 : S(0);
    p[0] = pn;
    S r1 = S(0), r2 = S(0);
    for (int j = 0; j < 3; ++j) { r1 = r1 + A[1][j] * p[j]; r2 = r2 + A[2][j] * p[j]; }
    r1 = r1 + b[1]; r2 = r2 + b[2];
    const S det = A[1][1] * A[2][2] - A[1][2] * A[2][1];
    S t1 = p[1] - (A[2][2] * r1 - A[1][2] * r2) / det, t2 = p[2] - (A[1][1] * r2 - A[2][1] * r1) / det;
    const S nt = js_sqrt(t1 * t1 + t2 * t2);
    if (nt > S(mu) * pn) { const S sc = S(mu) * pn / nt; t1 = t1 * sc; t2 = t2 * sc; }
    p[1] = t1; p[2] = t2;
    double dmax = 0.0, pmax = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double d = sval(p[k]) - old[k], a = sval(p[k]);
      dmax = dmax > (d < 0 ? -d : d) ? dmax : (d < 0 ? -d : d);
      pmax = pmax > (a < 0 ? -a : a) ? pmax : (a < 0 ? -a : a);
    }
    done = dmax <= tol * (pmax > 1.0 ? pmax : 1.0);
  }
  *conv = done;
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
  if (done)
    for (int i = 0; i < kNv; ++i) v[i] = v[i] + (jc[0][i] * p[0] + jc[1][i] * p[1] + jc[2][i] * p[2]) * S(minv[i]);
#else
  for (int i = 0; i < kNv; ++i) v[i] = v[i] + (jc[0][i] * p[0] + jc[1][i] * p[1] + jc[2][i] * p[2]) * S(minv[i]);
#endif
  return 1;
}

// the rows' forces at given states (the solve's final ones), any scalar: f = -D jar on QUADRATIC rows, 0 on SATISFIED, and an
// elliptic contact in the cone zone by its cone formula (constraint_update's); the tangent map differentiates them at fixed zones
template <class S> DN_HOST_DEVICE void zone_forces(const Rows<S>& R, const S* jar, const int* state, S* f) {
  using so3::js_sqrt;
  for (int i = 0; i < R.n; ++i) f[i] = state[i] == kQuadratic ? S(0) - R.D[i] * jar[i] : S(0);
  if (R.cone && state[0] == kCone) {
    const S mu = R.cmu, fr = R.cfric;
    const S U1 = jar[1] * fr, U2 = jar[2] * fr, N = jar[0] * mu;
    const S Tn = js_sqrt(U1 * U1 + U2 * U2);
    const S Dm = R.D[0] / (mu * mu * (S(1) + mu * mu));
    f[0] = S(0) - Dm * (N - mu * Tn) * mu;
    f[1] = (S(0) - f[0]) / Tn * U1 * fr;
    f[2] = (S(0) - f[0]) / Tn * U2 * fr;
  }
}

// one substep in place on (q [7], v [6], warm [6]): the impact phase's floor impact first (floor_impact) and the positions moved by its tau dv
// (displace), then the smooth terms from the substep's start velocity and the floor rows (none if the impact fired) and Euler from the
// post-impact one (law14.h's ordering: impact_phase, displace, objects_substep's dv). Returns 1 unless the Newton solve ended without a
// stopping test or the impact's sweeps ran out
template <class S> DN_HOST_DEVICE void displace(S* q, const S* v0, const S* v, S tau) {   // law14.h displace: q moved by tau (v - v0)
  S dq[kNv];
  for (int k = 0; k < kNv; ++k) dq[k] = tau * (v[k] - v0[k]);
  for (int k = 0; k < 3; ++k) q[k] = q[k] + dq[k];
  quat_integrate_s(q + 3, dq + 3, 1.0);
}

template <class T> DN_HOST_DEVICE int substep(const Params& o, T* q, T* v, T* warm) {
  T acc_s[kNv], qfrc[kNv], a[kNv], v0[kNv], tau;
  int conv = 1;
  for (int k = 0; k < kNv; ++k) v0[k] = v[k];
  const int fired = floor_impact(o, q, v, &conv, &tau);
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
  if (!conv) return 0;   // impact sweeps ran out: hold state (q, v, warm)
#endif
  if (fired && tau != T(0)) displace(q, v0, v, tau);   // the positions onto the event-driven path (law14.h substep_with_objects)
  smooth(o, q, v0, acc_s, qfrc);
  Rows<T> rows;
  if (fired) rows.n = 0;
  else floor_rows(o, q, v, rows);
  int ok = conv;
  if (rows.n == 0) {
    for (int k = 0; k < kNv; ++k) a[k] = acc_s[k];
  } else {
    T M[kNv * kNv];
    for (int k = 0; k < kNv * kNv; ++k) M[k] = T(0);
    for (int k = 0; k < 3; ++k) { M[7 * k] = T(o.mass); M[7 * (3 + k)] = T(o.inertia[k]); }
    Solve<T> p{M, qfrc, acc_s, &rows, o.iterations, o.ls_iterations, T(o.tolerance), T(o.ls_tolerance)};
    int state[kMaxRows];
    T L[kNv * kNv];
    ok = ok && newton_solve(p, warm, a, state, L);
  }
  const T h = T(o.h);
  for (int k = 0; k < kNv; ++k) v[k] = v[k] + h * a[k];
  for (int k = 0; k < 3; ++k) q[k] = q[k] + h * v[k];
  quat_integrate_s(q + 3, v + 3, o.h);
  for (int k = 0; k < kNv; ++k) warm[k] = a[k];
  return ok;
}

// substep behind a call boundary, for the GPU paths that must step an object bit for bit alike (bindings/objects14_ext.cu, an object on
// its own; core/soft/gpu/objx14.cuh k_objstep, an object not coupled in the objects build): inlined, its multiply-adds were contracted
// to FMAs by each kernel's context (k_objstep inlines substep_pre beside it), and the two parted by an ulp in float
template <class T> DN_HOST_DEVICE DN_NOINLINE int substep_call(const Params& o, T* q, T* v, T* warm) {
  return substep<T>(o, q, v, warm);
}

// one substep with the impact phase already taken (core/soft/gpu/objx14.cuh obj_impact: the world's one impulse over every fired
// contact, law14.h impact_phase): ffired, the object's floor contact fired (no floor rows); dv, its velocity change. The smooth terms at
// v, the floor rows and Euler at v + dv (law14.h objects_substep's dv). Returns as substep
template <class T> DN_HOST_DEVICE int substep_pre(const Params& o, T* q, T* v, T* warm, int ffired, const T* dv) {
  T acc_s[kNv], qfrc[kNv], a[kNv], vp[kNv];
  smooth(o, q, v, acc_s, qfrc);
  for (int k = 0; k < kNv; ++k) vp[k] = v[k] + dv[k];
  Rows<T> rows;
  if (ffired) rows.n = 0;
  else floor_rows(o, q, vp, rows);
  int ok = 1;
  if (rows.n == 0) {
    for (int k = 0; k < kNv; ++k) a[k] = acc_s[k];
  } else {
    T M[kNv * kNv];
    for (int k = 0; k < kNv * kNv; ++k) M[k] = T(0);
    for (int k = 0; k < 3; ++k) { M[7 * k] = T(o.mass); M[7 * (3 + k)] = T(o.inertia[k]); }
    Solve<T> p{M, qfrc, acc_s, &rows, o.iterations, o.ls_iterations, T(o.tolerance), T(o.ls_tolerance)};
    int state[kMaxRows];
    T L[kNv * kNv];
    ok = newton_solve(p, warm, a, state, L);
  }
  const T h = T(o.h);
  for (int k = 0; k < kNv; ++k) v[k] = vp[k] + h * a[k];
  for (int k = 0; k < 3; ++k) q[k] = q[k] + h * v[k];
  quat_integrate_s(q + 3, v + 3, o.h);
  for (int k = 0; k < kNv; ++k) warm[k] = a[k];
  return ok;
}

// ---- the substep's tangent map, by forward mode (Dual<T, 12>) with the implicit function theorem at the converged qacc ----
// Jt [12 x 12], row-major: d (q1's tangent, v1) / d (q's tangent, v). The tangent of a quaternion is right-trivialized:
// q(delta) = q (x) exp(delta / 2), so d q / d delta_k = q (x) (0, e_k / 2), and delta1 = 2 Im(conj(q1) (x) d q1). A fired floor
// impact runs in Dual too (floor_impact: exact at its fixed point); the rows' forces are taken at the solve's final zones
// (zone_forces; an elliptic contact in the cone zone by its cone formula, whose Hessian is in the factor L).
template <class T> DN_HOST_DEVICE void tangent_map(const Params& o, const T* q, const T* v, const T* warm, T* Jt) {
  using D = diff::Dual<T, kNdir>;
  // the forward in T: the impact, the converged qacc, its rows' states and H's factor
  T acc_s[kNv], qfrc[kNv], a[kNv], L[kNv * kNv], vv[kNv], qc[7], tau;
  int state[kMaxRows], conv;
  for (int k = 0; k < kNv; ++k) vv[k] = v[k];
  for (int k = 0; k < 7; ++k) qc[k] = q[k];
  const int fired = floor_impact(o, q, vv, &conv, &tau);
  if (fired && tau != T(0)) displace(qc, v, vv, tau);
  smooth(o, qc, v, acc_s, qfrc);   // (the smooth terms at the start velocity; the rows and Euler at the post-impact vv)
  Rows<T> rows;
  if (fired) rows.n = 0;
  else floor_rows(o, qc, vv, rows);
  if (rows.n > 0) {
    T M[kNv * kNv];
    for (int k = 0; k < kNv * kNv; ++k) M[k] = T(0);
    for (int k = 0; k < 3; ++k) { M[7 * k] = T(o.mass); M[7 * (3 + k)] = T(o.inertia[k]); }
    Solve<T> p{M, qfrc, acc_s, &rows, o.iterations, o.ls_iterations, T(o.tolerance), T(o.ls_tolerance)};
    newton_solve(p, warm, a, state, L);
  }
  // the inputs in Dual
  D qd[7], vd[kNv];
  for (int k = 0; k < 7; ++k) qd[k] = D(q[k]);
  for (int k = 0; k < kNv; ++k) vd[k] = D(v[k]);
  for (int k = 0; k < 3; ++k) qd[k].d[k] = T(1);
  for (int k = 0; k < 3; ++k) {   // q (x) (0, e_k / 2)
    T e[4] = {T(0), T(0), T(0), T(0)}, r[4];
    e[1 + k] = T(0.5);
    const T qq[4] = {q[3], q[4], q[5], q[6]};
    quat_mul(qq, e, r);
    for (int c = 0; c < 4; ++c) qd[3 + c].d[3 + k] = r[c];
  }
  for (int k = 0; k < kNv; ++k) vd[k].d[6 + k] = T(1);
  D v0d[kNv];
  for (int k = 0; k < kNv; ++k) v0d[k] = vd[k];
  if (fired) {
    int cd;
    D taud;
    floor_impact(o, qd, vd, &cd, &taud);
    if (tau != T(0)) displace(qd, v0d, vd, taud);
  }
  // the acceleration's tangent
  D accd[kNv], qfrcd[kNv], ad[kNv];
  smooth(o, qd, v0d, accd, qfrcd);
  if (rows.n == 0) {
    for (int k = 0; k < kNv; ++k) ad[k] = accd[k];
  } else {
    Rows<D> rd;
    floor_rows(o, qd, vd, rd);
    // grad(a*; inputs) = M a* - qfrc_smooth - J' f(J a* - aref), the forces at the final zones
    D g[kNv], jar[kMaxRows], f[kMaxRows];
    for (int i = 0; i < kNv; ++i) g[i] = D(T(0)) - qfrcd[i];
    for (int k = 0; k < 3; ++k) { g[k] = g[k] + D(T(o.mass) * a[k]); g[3 + k] = g[3 + k] + D(T(o.inertia[k]) * a[3 + k]); }
    for (int r = 0; r < rd.n; ++r) {
      jar[r] = D(T(0)) - rd.aref[r];
      for (int i = 0; i < kNv; ++i) jar[r] = jar[r] + rd.J[r][i] * D(a[i]);
    }
    zone_forces(rd, jar, state, f);
    for (int r = 0; r < rd.n; ++r)
      for (int i = 0; i < kNv; ++i) g[i] = g[i] - rd.J[r][i] * f[r];
    // a = a* - H^-1 grad: the value stays a* (grad's value is ~0 at the solution), the tangent is -H^-1 d grad
    for (int dir = 0; dir < kNdir; ++dir) {
      T gd[kNv], x[kNv];
      for (int i = 0; i < kNv; ++i) gd[i] = g[i].d[dir];
      chol_solve(L, x, gd, kNv);
      for (int i = 0; i < kNv; ++i) { if (dir == 0) ad[i] = D(a[i]); ad[i].d[dir] = T(0) - x[i]; }
    }
  }
  // the integration in Dual
  const D h = D(T(o.h));
  for (int k = 0; k < kNv; ++k) vd[k] = vd[k] + h * ad[k];
  for (int k = 0; k < 3; ++k) qd[k] = qd[k] + h * vd[k];
  quat_integrate_s(qd + 3, vd + 3, o.h);
  // the outputs' tangents: delta1 = 2 Im(conj(q1) (x) d q1)
  const T q1c[4] = {qd[3].v, T(0) - qd[4].v, T(0) - qd[5].v, T(0) - qd[6].v};
  for (int dir = 0; dir < kNdir; ++dir) {
    for (int k = 0; k < 3; ++k) Jt[k * kNdir + dir] = qd[k].d[dir];
    const T dq[4] = {qd[3].d[dir], qd[4].d[dir], qd[5].d[dir], qd[6].d[dir]};
    T r[4];
    quat_mul(q1c, dq, r);
    for (int k = 0; k < 3; ++k) Jt[(3 + k) * kNdir + dir] = T(2) * r[1 + k];
    for (int k = 0; k < kNv; ++k) Jt[(6 + k) * kNdir + dir] = vd[k].d[dir];
  }
}

// substep_pre's tangent map (the world's impulse taken: ffired and dv as substep_pre's), by forward mode (Dual<T, 18>) with the implicit
// function theorem at the converged qacc: Jt [12 x 18], row-major, d (q1's tangent, v1) / d (q's tangent, v, dv); tangent_map's charts.
// dv's columns carry the impulse's cotangent to the world's impact reverse (its own derivative is the world's, not this object's)
constexpr int kNdirPre = kNdir + kNv;
template <class T> DN_HOST_DEVICE void tangent_map_pre(const Params& o, const T* q, const T* v, const T* warm, int ffired, const T* dv,
                                                       T* Jt) {
  using D = diff::Dual<T, kNdirPre>;
  T acc_s[kNv], qfrc[kNv], a[kNv], L[kNv * kNv], vp[kNv];
  int state[kMaxRows];
  smooth(o, q, v, acc_s, qfrc);
  for (int k = 0; k < kNv; ++k) vp[k] = v[k] + dv[k];
  Rows<T> rows;
  if (ffired) rows.n = 0;
  else floor_rows(o, q, vp, rows);
  if (rows.n > 0) {
    T M[kNv * kNv];
    for (int k = 0; k < kNv * kNv; ++k) M[k] = T(0);
    for (int k = 0; k < 3; ++k) { M[7 * k] = T(o.mass); M[7 * (3 + k)] = T(o.inertia[k]); }
    Solve<T> p{M, qfrc, acc_s, &rows, o.iterations, o.ls_iterations, T(o.tolerance), T(o.ls_tolerance)};
    newton_solve(p, warm, a, state, L);
  }
  D qd[7], vd[kNv], vpd[kNv];
  for (int k = 0; k < 7; ++k) qd[k] = D(q[k]);
  for (int k = 0; k < 3; ++k) qd[k].d[k] = T(1);
  for (int k = 0; k < 3; ++k) {   // q (x) (0, e_k / 2)
    T e[4] = {T(0), T(0), T(0), T(0)}, r[4];
    e[1 + k] = T(0.5);
    const T qq[4] = {q[3], q[4], q[5], q[6]};
    quat_mul(qq, e, r);
    for (int c = 0; c < 4; ++c) qd[3 + c].d[3 + k] = r[c];
  }
  for (int k = 0; k < kNv; ++k) {
    vd[k] = D(v[k]);
    vd[k].d[6 + k] = T(1);
    D dvd = D(dv[k]);
    dvd.d[12 + k] = T(1);
    vpd[k] = vd[k] + dvd;
  }
  D accd[kNv], qfrcd[kNv], ad[kNv];
  smooth(o, qd, vd, accd, qfrcd);
  if (rows.n == 0) {
    for (int k = 0; k < kNv; ++k) ad[k] = accd[k];
  } else {
    Rows<D> rd;
    floor_rows(o, qd, vpd, rd);
    D g[kNv], jar[kMaxRows], f[kMaxRows];
    for (int i = 0; i < kNv; ++i) g[i] = D(T(0)) - qfrcd[i];
    for (int k = 0; k < 3; ++k) { g[k] = g[k] + D(T(o.mass) * a[k]); g[3 + k] = g[3 + k] + D(T(o.inertia[k]) * a[3 + k]); }
    for (int r = 0; r < rd.n; ++r) {
      jar[r] = D(T(0)) - rd.aref[r];
      for (int i = 0; i < kNv; ++i) jar[r] = jar[r] + rd.J[r][i] * D(a[i]);
    }
    zone_forces(rd, jar, state, f);
    for (int r = 0; r < rd.n; ++r)
      for (int i = 0; i < kNv; ++i) g[i] = g[i] - rd.J[r][i] * f[r];
    for (int dir = 0; dir < kNdirPre; ++dir) {
      T gd[kNv], x[kNv];
      for (int i = 0; i < kNv; ++i) gd[i] = g[i].d[dir];
      chol_solve(L, x, gd, kNv);
      for (int i = 0; i < kNv; ++i) { if (dir == 0) ad[i] = D(a[i]); ad[i].d[dir] = T(0) - x[i]; }
    }
  }
  const D h = D(T(o.h));
  for (int k = 0; k < kNv; ++k) vpd[k] = vpd[k] + h * ad[k];
  for (int k = 0; k < 3; ++k) qd[k] = qd[k] + h * vpd[k];
  quat_integrate_s(qd + 3, vpd + 3, o.h);
  const T q1c[4] = {qd[3].v, T(0) - qd[4].v, T(0) - qd[5].v, T(0) - qd[6].v};
  for (int dir = 0; dir < kNdirPre; ++dir) {
    for (int k = 0; k < 3; ++k) Jt[k * kNdirPre + dir] = qd[k].d[dir];
    const T dq[4] = {qd[3].d[dir], qd[4].d[dir], qd[5].d[dir], qd[6].d[dir]};
    T r[4];
    quat_mul(q1c, dq, r);
    for (int k = 0; k < 3; ++k) Jt[(3 + k) * kNdirPre + dir] = T(2) * r[1 + k];
    for (int k = 0; k < kNv; ++k) Jt[(6 + k) * kNdirPre + dir] = vpd[k].d[dir];
  }
}

// Primal state shared across tangent directions of one substep (tangent_primal -> tangent_col, one Dual<T, 1> direction per lane).
template <class T> struct TangentPrimal {
  T a[kNv], L[kNv * kNv], tau;
  int state[kMaxRows];
  int fired, nr;
};

// Primal solve for both tangent_map (pre = false) and tangent_map_pre (pre = true), storing converged qacc, active row states, and H's
// Cholesky factor in pr so each tangent direction can run forward mode in Dual<T, 1> independently.
template <class T>
DN_HOST_DEVICE void tangent_primal(const Params& o, const T* q, const T* v, const T* warm, bool pre, int ffired, const T* dv,
                                   TangentPrimal<T>& pr) {
  T acc_s[kNv], qfrc[kNv], vp[kNv], qc[7];
  for (int k = 0; k < 7; ++k) qc[k] = q[k];
  if (pre) {
    smooth(o, q, v, acc_s, qfrc);
    for (int k = 0; k < kNv; ++k) vp[k] = v[k] + dv[k];
    pr.fired = 0;
    pr.tau = T(0);
  } else {
    int conv;
    for (int k = 0; k < kNv; ++k) vp[k] = v[k];
    pr.fired = floor_impact(o, q, vp, &conv, &pr.tau);
    if (pr.fired && pr.tau != T(0)) displace(qc, v, vp, pr.tau);
    smooth(o, qc, v, acc_s, qfrc);
  }
  Rows<T> rows;
  if (pre ? ffired : pr.fired) rows.n = 0;
  else floor_rows(o, qc, vp, rows);
  pr.nr = rows.n;
  if (rows.n > 0) {
    T M[kNv * kNv];
    for (int k = 0; k < kNv * kNv; ++k) M[k] = T(0);
    for (int k = 0; k < 3; ++k) { M[7 * k] = T(o.mass); M[7 * (3 + k)] = T(o.inertia[k]); }
    Solve<T> p{M, qfrc, acc_s, &rows, o.iterations, o.ls_iterations, T(o.tolerance), T(o.ls_tolerance)};
    newton_solve(p, warm, pr.a, pr.state, pr.L);
  }
}

// One column (dir in [0, 12) for !pre, [0, 18) for pre) of the substep's tangent map in Dual<T, 1>, written to Jt[row * stride + dir].
// Matches tangent_map and tangent_map_pre's arithmetic and charts with a single directional derivative per call.
template <class T>
DN_HOST_DEVICE void tangent_col(const Params& o, const T* q, const T* v, bool pre, const T* dv, const TangentPrimal<T>& pr, int dir,
                                T* Jt, int stride) {
  using D = diff::Dual<T, 1>;
  D qd[7], vd[kNv], vpd[kNv];
  for (int k = 0; k < 7; ++k) qd[k] = D(q[k]);
  if (dir < 3) {
    qd[dir].d[0] = T(1);
  } else if (dir < 6) {
    T e[4] = {T(0), T(0), T(0), T(0)}, r[4];
    e[1 + (dir - 3)] = T(0.5);
    const T qq[4] = {q[3], q[4], q[5], q[6]};
    quat_mul(qq, e, r);
    for (int c = 0; c < 4; ++c) qd[3 + c].d[0] = r[c];
  }
  for (int k = 0; k < kNv; ++k) {
    vd[k] = D(v[k]);
    if (dir == 6 + k) vd[k].d[0] = T(1);
  }
  if (pre) {
    for (int k = 0; k < kNv; ++k) {
      D dvd = D(dv[k]);
      if (dir == 12 + k) dvd.d[0] = T(1);
      vpd[k] = vd[k] + dvd;
    }
  } else {
    for (int k = 0; k < kNv; ++k) vpd[k] = vd[k];
    if (pr.fired) {
      int cd;
      D taud;
      floor_impact(o, qd, vpd, &cd, &taud);
      if (pr.tau != T(0)) displace(qd, vd, vpd, taud);
    }
  }
  D accd[kNv], qfrcd[kNv], ad[kNv];
  smooth(o, qd, vd, accd, qfrcd);
  if (pr.nr == 0) {
    for (int k = 0; k < kNv; ++k) ad[k] = accd[k];
  } else {
    Rows<D> rd;
    floor_rows(o, qd, vpd, rd);
    D g[kNv], jar[kMaxRows], f[kMaxRows];
    for (int i = 0; i < kNv; ++i) g[i] = D(T(0)) - qfrcd[i];
    for (int k = 0; k < 3; ++k) {
      g[k] = g[k] + D(T(o.mass) * pr.a[k]);
      g[3 + k] = g[3 + k] + D(T(o.inertia[k]) * pr.a[3 + k]);
    }
    for (int r = 0; r < rd.n; ++r) {
      jar[r] = D(T(0)) - rd.aref[r];
      for (int i = 0; i < kNv; ++i) jar[r] = jar[r] + rd.J[r][i] * D(pr.a[i]);
    }
    zone_forces(rd, jar, pr.state, f);
    for (int r = 0; r < rd.n; ++r)
      for (int i = 0; i < kNv; ++i) g[i] = g[i] - rd.J[r][i] * f[r];
    T gd[kNv], x[kNv];
    for (int i = 0; i < kNv; ++i) gd[i] = g[i].d[0];
    chol_solve(pr.L, x, gd, kNv);
    for (int i = 0; i < kNv; ++i) { ad[i] = D(pr.a[i]); ad[i].d[0] = T(0) - x[i]; }
  }
  const D h = D(T(o.h));
  for (int k = 0; k < kNv; ++k) vpd[k] = vpd[k] + h * ad[k];
  for (int k = 0; k < 3; ++k) qd[k] = qd[k] + h * vpd[k];
  quat_integrate_s(qd + 3, vpd + 3, o.h);
  const T q1c[4] = {qd[3].v, T(0) - qd[4].v, T(0) - qd[5].v, T(0) - qd[6].v};
  for (int k = 0; k < 3; ++k) Jt[k * stride + dir] = qd[k].d[0];
  const T dq[4] = {qd[3].d[0], qd[4].d[0], qd[5].d[0], qd[6].d[0]};
  T r[4];
  quat_mul(q1c, dq, r);
  for (int k = 0; k < 3; ++k) Jt[(3 + k) * stride + dir] = T(2) * r[1 + k];
  for (int k = 0; k < kNv; ++k) Jt[(6 + k) * stride + dir] = vpd[k].d[0];
}

}  // namespace js::soft::obj14
