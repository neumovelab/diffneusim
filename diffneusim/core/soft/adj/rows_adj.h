#pragma once
// D16 adjoint (engine B, 2026-11-02): the closed-form reverse of the constraint-row term of one substep,
//   G_rows = - sum_{quadratic rows r} D_r (J_r lambda) (J_r a* - aref_r),
// and of the PD actuator term G_act = lambda^T act (unclamped actuators), with lambda, a* held and the decisions held.
// The primal is the core/soft (rows.h, collide.h, impedance.h, kin.h point_jacobian) and is recomputed here from the
// body states; the outputs are the world-frame body pose cotangents (xpos_bar, xrot_bar: rotation-vector cotangent of
// delta R = [dtheta]x R) for d5's adj_tree pull-back, plus the direct q_bar (limit rows, PD), v_bar (aref's J v, PD) and
// u_bar (PD). Templated on S; this CPU serial form is the reference the lane-parallel device code is gated against.
// Derivation: tools/d16_adj/INTERFACE.md "Revision of the slot"; collision: the capsule-capsule closest points are
// differentiated through their stationarity conditions on the coordinates free in the primal's branch.
#include "diffneusim/macros.h"   // JS_DEVICE_ASSERT
#include <cassert>
#include <type_traits>
#include <vector>

#include "../rows.h"
#include "../step.h"   // SoftModel, SoftActuator

namespace js::soft::adj {

#ifdef DN_ADJ_TEST_HOOKS
inline int g_test_flip = 0;   // positive controls (tests only): 1 drops the impedance path, 2 flips the frame cotangent, 3 drops the
                              // capsule stationarity correction
#endif

template <class S> using V = V3<S>;
template <class S> DN_HOST_DEVICE V<S> vadd(V<S> a, V<S> b) { return so3::add(a, b); }
template <class S> DN_HOST_DEVICE V<S> vsub(V<S> a, V<S> b) { return so3::sub(a, b); }
template <class S> DN_HOST_DEVICE V<S> vsc(V<S> a, S s) { return so3::scale(a, s); }
template <class S> DN_HOST_DEVICE S vdot(V<S> a, V<S> b) { return so3::dot(a, b); }
template <class S> DN_HOST_DEVICE V<S> vcr(V<S> a, V<S> b) { return so3::cross(a, b); }
template <class S> DN_HOST_DEVICE V<S> vz() { return V<S>{S(0), S(0), S(0)}; }
template <class S> DN_HOST_DEVICE V<S> va(const S* p) { return V<S>{p[0], p[1], p[2]}; }
template <class S> DN_HOST_DEVICE void vacc(S* p, V<S> a) { p[0] = p[0] + a.x; p[1] = p[1] + a.y; p[2] = p[2] + a.z; }

// a body with no dof on its chain to the world (the world, the terrain): its pose is constant
DN_HOST_DEVICE inline bool body_static(const SoftBody* B, int b) {
  for (; b > 0; b = B[b].parent) if (B[b].jnt_type != -1) return false;
  return true;
}

// the pose cotangents of the bodies (world frame), nb x 3 each
template <class S> struct PoseBar {
  std::vector<S> xpos, xrot;
  void reset(int nb) { xpos.assign(3 * nb, S(0)); xrot.assign(3 * nb, S(0)); }
};

// d imp / d pos of getimpedance (impedance.h), 0 in the saturated and constant branches; P: the parameters' type (double, or float
// on the f32 device path: the P-templated law)
template <class S, class P = double> DN_HOST_DEVICE S impedance_dpos(const P* solimp, S pos, P margin) {
  if (solimp[0] == solimp[1] || solimp[2] <= P(kMinVal)) return S(0);
  using L = lit_t<S>;
  S x = (pos - S(margin)) / S(solimp[2]);
  S sg = S(1);
  if (x < L(0)) { x = S(0) - x; sg = S(-1); }
  if (x >= L(1) || x <= L(0)) return S(0);
  S dy;
  if (solimp[4] == 1) {
    dy = S(1);
  } else if (x <= solimp[3]) {
    const P a = P(1) / power_(solimp[3], solimp[4] - P(1));
    dy = S(a * solimp[4]) * power_(x, solimp[4] - P(1));
  } else {
    const P b = P(1) / power_(P(1) - solimp[3], solimp[4] - P(1));
    dy = S(b * solimp[4]) * power_(S(1) - x, solimp[4] - P(1));
  }
  return dy * S(solimp[1] - solimp[0]) * sg / S(solimp[2]);
}

// mju_makeFrame's reverse (collide.h make_frame): frame_bar[3] -> normal_bar, tangent_bar (only if the tangent hint was used)
template <class S>
DN_HOST_DEVICE void make_frame_reverse(V<S> normal, V<S> tangent, const V<S>* fbar, V<S>& normal_bar, V<S>& tangent_bar,
                                             bool& tangent_used) {
  V<S> x = normal;
  const S nx = normalize3(x);
  using L = lit_t<S>;
  V<S> y0 = tangent;
  tangent_used = !(vdot(y0, y0) < L(0.25));
  if (!tangent_used) y0 = (x.y > L(-0.5) && x.y < L(0.5)) ? V<S>{S(0), S(1), S(0)} : V<S>{S(0), S(0), S(1)};
  const V<S> y1 = vsub(y0, vsc(x, vdot(x, y0)));
  V<S> y = y1;
  const S ny = normalize3(y);
  // z = x cross y
  V<S> xb = vadd(fbar[0], vcr(y, fbar[2]));
  V<S> yb = vadd(fbar[1], vcr(fbar[2], x));
  // y = y1 / |y1|
  const V<S> y1b = vsc(vsub(yb, vsc(y, vdot(y, yb))), S(1) / ny);
  // y1 = y0 - x (x . y0)
  const S xy0 = vdot(x, y0), xy1b = vdot(x, y1b);
  xb = vsub(xb, vadd(vsc(y1b, xy0), vsc(y0, xy1b)));
  tangent_bar = vsub(y1b, vsc(x, xy1b));
  // x = normal / |normal|
  normal_bar = vsc(vsub(xb, vsc(x, vdot(x, xb))), S(1) / nx);
}

// sphere_sphere's reverse: (dist_bar, pos_bar, normal_bar) -> centre cotangents c1_bar, c2_bar (radii constant)
template <class S, class P>
DN_HOST_DEVICE void sphere_sphere_reverse(V<S> c1, P r1, V<S> c2, S dist_bar, V<S> pos_bar, V<S> normal_bar,
                                                V<S>& c1_bar, V<S>& c2_bar) {
  V<S> u = vsub(c2, c1);
  V<S> n = u;
  const S len = normalize3(n);
  JS_DEVICE_ASSERT(!(len < lit_t<S>(kMinVal)) && "sphere_sphere_reverse: coincident centres (the cross-product normal is not differentiated)");   // data: gate builds
  using so3::js_sqrt;
  const S dist = len - S(r1);   // only dist / 2 + r1 enters below, with dist = |u| - r1 - r2: r1 + dist / 2 = (len + r1 - r2) / 2
  (void)dist;
  c1_bar = vadd(c1_bar, pos_bar);
  // pos = c1 + n (r1 + dist / 2), dist = len - r1 - r2  ->  r1 + dist / 2 = (len + r1 - r2) / 2 is computed by the caller
  // (it knows r2); here the caller passes normal_bar already including (r1 + dist / 2) pos_bar and dist_bar including
  // (n . pos_bar) / 2. len_bar = dist_bar.
  const V<S> ub = vadd(vsc(vsub(normal_bar, vsc(n, vdot(n, normal_bar))), S(1) / len), vsc(n, dist_bar));
  c2_bar = vadd(c2_bar, ub);
  c1_bar = vsub(c1_bar, ub);
}

// one contact's geometry cotangents -> the two geoms' pose cotangents (p_bar, z axis bar); the primal is recomputed from the
// geom poses and must reproduce the contact (asserted by the caller through dist / pos)
template <class S> struct GeomBar { V<S> p, z; };

template <class S, class G>
DN_HOST_DEVICE void collide_reverse(bool a_static, const G& ga, const GeomPose<S>& pa, const G& gb, const GeomPose<S>& pb,
                                          int slot, S dist_bar, V<S> pos_bar, V<S> normal_bar, V<S> tangent_bar, GeomBar<S>& ba,
                                          GeomBar<S>& bb) {
  const int t1 = ga.type, t2 = gb.type;
  using L = lit_t<S>;
  using P = typename std::remove_cv<typename std::remove_reference<decltype(ga.size[0])>::type>::type;
  auto ss = [&](V<S> c1, P r1, V<S> c2, P r2, V<S>& c1b, V<S>& c2b) {
    V<S> n = vsub(c2, c1);
    const S len = normalize3(n);
    const S d = len - S(r1) - S(r2);
    const V<S> nb = vadd(normal_bar, vsc(pos_bar, S(r1) + d / S(2)));
    const S db = dist_bar + vdot(n, pos_bar) / S(2);
    c1b = vz<S>(); c2b = vz<S>();
    sphere_sphere_reverse(c1, r1, c2, db, pos_bar, nb, c1b, c2b);
  };
  if (t1 == 0) {   // plane (geom a): the world floor, static
    JS_DEVICE_ASSERT(a_static && "collide_reverse: a moving plane is not differentiated");   // structural: the binding checks it at init
    const V<S> n = zaxis(pa.R);
    V<S> c = pb.p;
    const P r = gb.size[0];
    const V<S> axis = zaxis(pb.R);
    if (t2 == 3) c = slot == 0 ? vadd(pb.p, vsc(axis, S(gb.size[1]))) : vsub(pb.p, vsc(axis, S(gb.size[1])));
    // pos = c - n (dist / 2 + r): c_bar += pos_bar; dist_bar_total = dist_bar - (n . pos_bar) / 2; c_bar += dist_bar_total n
    const S dtot = dist_bar - vdot(n, pos_bar) / S(2);
    const V<S> cb = vadd(pos_bar, vsc(n, dtot));
    bb.p = vadd(bb.p, cb);
    if (t2 == 3) {
      bb.z = vadd(bb.z, vsc(cb, S(slot == 0 ? gb.size[1] : -gb.size[1])));
      bb.z = vadd(bb.z, tangent_bar);   // the contact's tangent hint is the capsule axis
    }
    (void)r;
    return;
  }
  if (t1 == 2 && t2 == 2) {
    V<S> c1b, c2b;
    ss(pa.p, ga.size[0], pb.p, gb.size[0], c1b, c2b);
    ba.p = vadd(ba.p, c1b); bb.p = vadd(bb.p, c2b);
    return;
  }
  if (t1 == 2 && t2 == 3) {
    const V<S> axis = zaxis(pb.R), w = vsub(pa.p, pb.p);
    const P L = gb.size[1];
    const S x0 = vdot(axis, w);
    const bool clipped = x0 < -L || x0 > L;
    const S x = clip(x0, -L, L);
    const V<S> c2 = vadd(pb.p, vsc(axis, x));
    V<S> c1b, c2b;
    ss(pa.p, ga.size[0], c2, gb.size[0], c1b, c2b);
    ba.p = vadd(ba.p, c1b);
    bb.p = vadd(bb.p, c2b);
    bb.z = vadd(bb.z, vsc(c2b, x));
    if (!clipped) {
      const S xb = vdot(axis, c2b);
      bb.z = vadd(bb.z, vsc(w, xb));
      ba.p = vadd(ba.p, vsc(axis, xb));
      bb.p = vsub(bb.p, vsc(axis, xb));
    }
    return;
  }
  JS_DEVICE_ASSERT(t1 == 3 && t2 == 3 && "collide_reverse: a geom-type pair the G1 law does not handle");   // structural: collide_handles at init
  const P L1 = ga.size[1], L2 = gb.size[1];
  const V<S> z1 = zaxis(pa.R), z2 = zaxis(pb.R);
  const V<S> a1 = vsc(z1, S(L1)), a2 = vsc(z2, S(L2));
  const V<S> dif = vsub(pa.p, pb.p);
  const S ma = vdot(a1, a1), mb = S(0) - vdot(a1, a2), mc = vdot(a2, a2);
  const S u = S(0) - vdot(a1, dif), v = vdot(a2, dif);
  const V<S> cr = vcr(a1, a2);
  const S det = vdot(cr, cr);
  S x1, x2;
  bool f1, f2;   // x1 / x2 free (an interior stationary coordinate) in the primal's branch
  if (det > S(1e-8) * ma * mc) {
    JS_DEVICE_ASSERT(slot == 0);   // data (the collider: one contact when not parallel): gate builds
    const S x1r = vdot(cr, vcr(a2, dif)) / det;
    x1 = clip(x1r, L(-1), L(1));
    f1 = !(x1r < L(-1) || x1r > L(1));
    x2 = (v - mb * x1) / mc;
    f2 = true;
    if (x2 > L(1) || x2 < L(-1)) {
      x2 = clip(x2, L(-1), L(1));
      f2 = false;
      const S x1s = (u - mb * x2) / ma;
      x1 = clip(x1s, L(-1), L(1));
      f1 = !(x1s < L(-1) || x1s > L(1));
    }
  } else {   // the parallel branch: slot 0 / 1: x1 = +-1, x2 = clip(stationary); slot 2 / 3: x2 = +-1, x1 = clip(stationary)
    if (slot <= 1) {
      x1 = S(slot == 0 ? 1.0 : -1.0); f1 = false;
      const S x2s = (v - mb * x1) / mc;
      x2 = clip(x2s, L(-1), L(1)); f2 = !(x2s < L(-1) || x2s > L(1));
    } else {
      x2 = S(slot == 2 ? 1.0 : -1.0); f2 = false;
      const S x1s = (u - mb * x2) / ma;
      x1 = clip(x1s, L(-1), L(1)); f1 = !(x1s < L(-1) || x1s > L(1));
    }
  }
  const V<S> P1 = vadd(pa.p, vsc(a1, x1)), P2 = vadd(pb.p, vsc(a2, x2));
  V<S> P1b, P2b;
  ss(P1, ga.size[0], P2, gb.size[0], P1b, P2b);
  V<S> a1b = vsc(P1b, x1), a2b = vsc(P2b, x2), difb = vz<S>();
  ba.p = vadd(ba.p, P1b);
  bb.p = vadd(bb.p, P2b);
  const S x1b = vdot(a1, P1b), x2b = vdot(a2, P2b);
#ifndef DN_ADJ_FREEZE_PARALLEL_SOFT
  const bool freeze = false;
#else
  const bool freeze = f1 && f2 && det < S(L(1.2e-3)) * ma * mc;   // NablaEngine's near-parallel rule: x_bar held at 0
#endif
#ifdef DN_ADJ_TEST_HOOKS
  if (g_test_flip == 3) f1 = f2 = false;
#endif
  if ((f1 || f2) && !freeze) {
    // stationarity e1 = a1 . d = 0 (x1 free), e2 = a2 . d = 0 (x2 free), d = dif + a1 x1 - a2 x2
    const V<S> d = vsub(vadd(dif, vsc(a1, x1)), vsc(a2, x2));
    const S A11 = ma, A12 = mb, A21 = S(0) - mb, A22 = S(0) - mc;   // de1/dx = (a1.a1, -a1.a2), de2/dx = (a1.a2, -a2.a2)
    S mu1 = S(0), mu2 = S(0);
    if (f1 && f2) {   // A^T mu = -x_bar
      const S dt = A11 * A22 - A12 * A21;
      mu1 = (S(0) - x1b * A22 + x2b * A21) / dt;
      mu2 = (S(0) - x2b * A11 + x1b * A12) / dt;
    } else if (f1) {
      mu1 = (S(0) - x1b) / A11;
    } else {
      mu2 = (S(0) - x2b) / A22;
    }
    if (f1) {
      a1b = vadd(a1b, vsc(vadd(d, vsc(a1, x1)), mu1));
      a2b = vadd(a2b, vsc(a1, S(0) - x2 * mu1));
      difb = vadd(difb, vsc(a1, mu1));
    }
    if (f2) {
      a1b = vadd(a1b, vsc(a2, x1 * mu2));
      a2b = vadd(a2b, vsc(vsub(d, vsc(a2, x2)), mu2));
      difb = vadd(difb, vsc(a2, mu2));
    }
  }
  ba.p = vadd(ba.p, difb);
  bb.p = vsub(bb.p, difb);
  ba.z = vadd(ba.z, vsc(a1b, S(L1)));
  bb.z = vadd(bb.z, vsc(a2b, S(L2)));
}

// the reverse of G_rows + G_act for one substep. X: the body states at q (double primal recomputed by the caller, or the tape's
// POSE block); con / rows: the primal contacts and rows at X (double); zone: the quadratic rows; clamp: the actuator clamps.
// ADDS into q_bar / v_bar / u_bar and pose (xpos / xrot).
template <class S>
void rows_act_reverse(const SoftModel& m, const BodyState<S>* X, const std::vector<SoftContact<S>>& con, const Rows<S>& rows,
                      const int* zone, const int* clamp, const S* qvel, const S* lambda, const S* a_star, S* q_bar,
                      S* v_bar, S* u_bar, PoseBar<S>& pose) {
  const int nv = m.nv, nb = static_cast<int>(m.bodies.size());
  const SoftBody* B = m.bodies.data();
  const int n = rows.n;
  // 1. per row: the scalar cotangents
  std::vector<S> cs(n, S(0)), ct(n, S(0)), cv(n, S(0)), Db(n, S(0)), impb(n, S(0)), posb(n, S(0));
  for (int r = 0; r < n; ++r) {
    if (!zone[r]) continue;
    const S* J = rows.J.data() + static_cast<size_t>(r) * nv;
    S s(0), t(0);
    for (int i = 0; i < nv; ++i) { s = s + J[i] * lambda[i]; t = t + J[i] * a_star[i]; }
    const S e = t - rows.aref[r];
    Db[r] = S(0) - s * e;
    cs[r] = S(0) - rows.D[r] * e;
    ct[r] = S(0) - rows.D[r] * s;
    const S arb = rows.D[r] * s;
    cv[r] = S(0) - S(rows.B[r]) * arb;
    impb[r] = S(0) - S(rows.K[r]) * (rows.pos[r] - S(rows.margin[r])) * arb;
    posb[r] = S(0) - S(rows.K[r]) * rows.imp[r] * arb;
    for (int i = 0; i < nv; ++i) v_bar[i] = v_bar[i] + cv[r] * J[i];
  }
  // 2. D -> imp (pyramid: the four rows share D = 1 / (c R0)); 3. imp -> pos
  for (int r = 0; r < n;) {
    const bool pyr = rows.type[r] == kRowPyramidal;
    const int k = pyr ? 4 : 1;
    S dbs(0), ibs(0), pbs(0);
    for (int j = 0; j < k; ++j) { dbs = dbs + Db[r + j]; ibs = ibs + impb[r + j]; pbs = pbs + posb[r + j]; }
    const S imp = rows.imp[r];
    const double dA = rows.diagA[r];
    double c = 1;
    if (pyr) c = 2 * con[rows.id[r]].mu * con[rows.id[r]].mu / smax(kMinVal, m.impratio);
    const S R0 = (S(1) - imp) * S(dA) / imp;
    assert(R0 > kMinVal && "rows_act_reverse: the regularizer sits at mjMINVAL (its derivative is 0, not handled)");
    const S D = rows.D[r];
    ibs = ibs + dbs * D * D * S(c * dA) / (imp * imp);
    const double* solimp = rows.type[r] == kRowLimit ? m.joints[rows.id[r]].solimp : con[rows.id[r]].solimp;
    const SolParam sp = rows.type[r] == kRowLimit ? sol_param(m.joints[rows.id[r]].solref, solimp, m.timestep)
                                                  : sol_param(con[rows.id[r]].solref, solimp, m.timestep);
    S dimp = impedance_dpos(sp.imp, rows.pos[r], rows.margin[r]);
#ifdef DN_ADJ_TEST_HOOKS
    if (g_test_flip == 1) dimp = S(0);
#endif
    pbs = pbs + ibs * dimp;
    for (int j = 0; j < k; ++j) posb[r + j] = S(0);
    posb[r] = pbs;   // the group's total pos cotangent sits on its first row
    r += k;
  }
  // limit rows: pos = +-(q - range), J = +-1 at the dof: q_bar += pos_bar J
  for (int r = 0; r < n; ++r)
    if (rows.type[r] == kRowLimit) {
      const int d = m.joints[rows.id[r]].dof;
      q_bar[d] = q_bar[d] + posb[r] * rows.J[static_cast<size_t>(r) * nv + d];
    }
  // 4. contacts: J_r x = d_r . (Vp2(x) - Vp1(x)), d_r = frame0 + sg mu frame_k
  const int ng = static_cast<int>(m.geoms.size());
  std::vector<GeomPose<S>> gp(ng);
  for (int g = 0; g < ng; ++g) gp[g] = geom_pose(X[m.geoms[g].body], m.geoms[g]);
  const S* xs[3] = {lambda, a_star, qvel};
  int r = 0;
  while (r < n && rows.type[r] == kRowLimit) ++r;
  for (size_t ci = 0; ci < con.size(); ++ci) {
    const SoftContact<S>& c = con[ci];
    const SoftPair& pr = m.pairs[c.pair];
    const int b1 = m.geoms[pr.g1].body, b2 = m.geoms[pr.g2].body;
    const int k = c.condim == 1 ? 1 : 4;
    assert(rows.id[r] == static_cast<int>(ci));
    // row directions and coefficients
    V<S> dr[4];
    S co[4][3];
    for (int j = 0; j < k; ++j) {
      if (c.condim == 1) dr[j] = c.frame[0];
      else {
        const int kk = 1 + j / 2;
        const S sg = S(j % 2 == 0 ? c.mu : -c.mu);
        dr[j] = vadd(c.frame[0], vsc(c.frame[kk], sg));
      }
      co[j][0] = cs[r + j]; co[j][1] = ct[r + j]; co[j][2] = cv[r + j];
    }
    V<S> W[3];
    for (int x = 0; x < 3; ++x) {
      W[x] = vz<S>();
      for (int j = 0; j < k; ++j) W[x] = vadd(W[x], vsc(dr[j], co[j][x]));
    }
    const V<S> p = c.pos;
    V<S> pbar = vz<S>(), fbar[3] = {vz<S>(), vz<S>(), vz<S>()};
    // the chains of b2 (+) and b1 (-)
    for (int side = 0; side < 2; ++side) {
      const int bs = side == 0 ? b2 : b1;
      const S sgn = S(side == 0 ? 1.0 : -1.0);
      V<S> dV[3] = {vz<S>(), vz<S>(), vz<S>()};   // this body's point velocity per x (for the frame cotangent)
      for (int b = bs; b > 0; b = B[b].parent) {
        const SoftBody& bd = B[b];
        const V<S> anc = va(X[b].xpos);
        if (bd.jnt_type == kJntHinge) {
          S aw[3];
          mat_vec(X[b].xmat, bd.axis, aw);
          const V<S> a = va(aw), rr = vsub(p, anc);
          V<S> ab = vz<S>(), anb = vz<S>();
          for (int x = 0; x < 3; ++x) {
            const S xi = xs[x][bd.dadr];
            dV[x] = vadd(dV[x], vsc(vcr(a, rr), xi));
            ab = vadd(ab, vsc(vcr(rr, W[x]), sgn * xi));
            anb = vsub(anb, vsc(vcr(W[x], a), sgn * xi));
            pbar = vadd(pbar, vsc(vcr(W[x], a), sgn * xi));
          }
          vacc(&pose.xrot[3 * b], vcr(a, ab));
          vacc(&pose.xpos[3 * b], anb);
        } else if (bd.jnt_type == kJntFree) {
          const V<S> rr = vsub(p, anc);
          for (int x = 0; x < 3; ++x)
            dV[x] = vadd(dV[x], V<S>{xs[x][bd.dadr], xs[x][bd.dadr + 1], xs[x][bd.dadr + 2]});
          for (int e = 0; e < 3; ++e) {
            const V<S> a{X[b].xmat[e], X[b].xmat[3 + e], X[b].xmat[6 + e]};
            V<S> ab = vz<S>(), anb = vz<S>();
            for (int x = 0; x < 3; ++x) {
              const S xi = xs[x][bd.dadr + 3 + e];
              dV[x] = vadd(dV[x], vsc(vcr(a, rr), xi));
              ab = vadd(ab, vsc(vcr(rr, W[x]), sgn * xi));
              anb = vsub(anb, vsc(vcr(W[x], a), sgn * xi));
              pbar = vadd(pbar, vsc(vcr(W[x], a), sgn * xi));
            }
            vacc(&pose.xrot[3 * b], vcr(a, ab));
            vacc(&pose.xpos[3 * b], anb);
          }
        }
      }
      for (int j = 0; j < k; ++j) {
        V<S> g = vz<S>();
        for (int x = 0; x < 3; ++x) g = vadd(g, vsc(dV[x], co[j][x] * sgn));
        fbar[0] = vadd(fbar[0], g);
        if (c.condim != 1) fbar[1 + j / 2] = vadd(fbar[1 + j / 2], vsc(g, S(j % 2 == 0 ? c.mu : -c.mu)));
      }
    }
    // 5. the frame -> normal / tangent; 6. the collider -> geom poses; 7. geom -> body
    PreContact<S> pc[4];
    const SoftGeom &ga = m.geoms[pr.g1], &gb = m.geoms[pr.g2];
    const int nc = collide(pc, pr.margin + pr.gap, ga.type, gp[pr.g1], ga.size, gb.type, gp[pr.g2], gb.size);
    int hit = -1;
    for (int q = 0; q < nc; ++q) if (pc[q].slot == c.slot) hit = q;
    assert(hit >= 0 && "rows_act_reverse: the contact does not reproduce");
    V<S> nb_, tb_;
    bool tused;
#ifdef DN_ADJ_TEST_HOOKS
    if (g_test_flip == 2) for (V<S>& f : fbar) f = vsc(f, S(-1));
#endif
    make_frame_reverse(pc[hit].normal, pc[hit].tangent, fbar, nb_, tb_, tused);
    if (!tused) tb_ = vz<S>();
    GeomBar<S> bA{vz<S>(), vz<S>()}, bB{vz<S>(), vz<S>()};
    collide_reverse(body_static(B, ga.body), ga, gp[pr.g1], gb, gp[pr.g2], c.slot, posb[r], pbar, nb_, tb_, bA, bB);
    for (int side = 0; side < 2; ++side) {
      const SoftGeom& g = side == 0 ? ga : gb;
      const GeomBar<S>& gbar = side == 0 ? bA : bB;
      const GeomPose<S>& P = side == 0 ? gp[pr.g1] : gp[pr.g2];
      if (body_static(B, g.body)) continue;
      const V<S> off = vsub(P.p, va(X[g.body].xpos));   // R_b g.pos
      vacc(&pose.xpos[3 * g.body], gbar.p);
      vacc(&pose.xrot[3 * g.body], vadd(vcr(off, gbar.p), vcr(zaxis(P.R), gbar.z)));
    }
    r += k;
  }
  // PD: act = kp u - kp q - kd v on unclamped actuators; G_act = lambda^T act
  for (size_t a = 0; a < m.actuators.size(); ++a) {
    const SoftActuator& A = m.actuators[a];
    if (clamp[A.dof]) continue;
    u_bar[a] = u_bar[a] + lambda[A.dof] * S(A.kp);
    q_bar[A.dof] = q_bar[A.dof] - lambda[A.dof] * S(A.kp);
    v_bar[A.dof] = v_bar[A.dof] - lambda[A.dof] * S(A.kd);
  }
  (void)nb;
}

}  // namespace js::soft::adj
