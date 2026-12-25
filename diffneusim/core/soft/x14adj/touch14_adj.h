#pragma once
// The impact phase's touches in reverse (x14/touch14.h): a touch's derivative by the implicit function theorem on its distance, d(s) = 0, never
// through the search (its samples, bracket and Newton steps are piecewise in the inputs): ds = -dd / d'(s), with d' the exact derivative
// of the composed path (the search's Newton step uses -v_n, which drops the path's Rot(w s): harmless there, since the bracket keeps
// the root exact, but an O(|w| s) error in a derivative), and the touch's contact (its point and normal) carried to first order through
// both its own inputs and s. Host and device, double, one Dual<double, 1> direction per evaluation (no wide Dual collider frame on the
// device stack; warp callers run the directions across lanes).
//   body contact (touch_find)   theta [kTouchTheta]: c [3] the ball's centre at the segment's end, vc [3] its velocity, x [3], vx [3],
//                               w [3] the geom body's origin, its velocity and angular velocity over the segment (world frame), gp [3]
//                               the geom's centre and gr [3] a rotation of the geom's frame (R -> Rot(gr) R, world frame) at 0;
//                               out [kTouchOut]: s, pos [3], normal [3] (the contact at the touch)
//   floor (touch_floor)         theta (d_end, v_n): s
//   object pair (touch_pair)    theta (dc [3], dv [3]): s, n [3]
// A touch without a crossing (kTouchAt) or at the segment's end (s = 0) is piecewise constant in s: its ds is 0, and its contact's
// derivative is the collider's at s = 0. With them, the round chain's own pieces: touch_centre_jac (a path segment, for a later
// round's body contact through the earlier segments) and frame_vjp (the rows' frame from the touch's normal).
#include "../x14/touch14.h"
#include "../../diff/dual.h"

namespace js::soft::x14 {

constexpr int kTouchTheta = 21;   // a body contact's inputs (above)
constexpr int kTouchOut = 7;      // its outputs: s, pos [3], normal [3]

// One direction dir in [0, kTouchTheta] (0..20: theta, 21: s) of touch_find's recollision in Dual<double, 1>.
template <class P>
DN_HOST_DEVICE bool touch_find_dir(const double* c, const double* vc, P r1, int gtype, const GeomPose<double>& g, const P* gsize,
                                   const double* x, const double* vx, const double* w, double s, int dir,
                                   PreContact<diff::Dual<double, 1>>* pc) {
  using D1 = diff::Dual<double, 1>;
  auto sd = [&](double v, int idx) {
    D1 r(v);
    r.d[0] = (dir == idx) ? 1.0 : 0.0;
    return r;
  };
  D1 cD[3], vcD[3], xD[3], vxD[3], wD[3], gr[3];
  for (int a = 0; a < 3; ++a) {
    cD[a] = sd(c[a], a);
    vcD[a] = sd(vc[a], 3 + a);
    xD[a] = sd(x[a], 6 + a);
    vxD[a] = sd(vx[a], 9 + a);
    wD[a] = sd(w[a], 12 + a);
    gr[a] = sd(0.0, 18 + a);
  }
  const D1 sD = sd(s, kTouchTheta);
  GeomPose<D1> gD;
  gD.p = V3<D1>{sd(g.p.x, 15), sd(g.p.y, 16), sd(g.p.z, 17)};
  for (int j = 0; j < 3; ++j) {   // each axis of the geom's frame (R's column j, R row-major) rotated by Rot(gr)
    const D1 col[3] = {D1(g.R[j]), D1(g.R[3 + j]), D1(g.R[6 + j])};
    D1 out[3];
    touch_rotate(gr, col, out);
    gD.R[j] = out[0]; gD.R[3 + j] = out[1]; gD.R[6 + j] = out[2];
  }
  D1 ct[3];
  touch_centre(cD, vcD, xD, vxD, wD, sD, ct);
  return touch_collide(ct, r1, gtype, gD, gsize, pc);
}

// J [kTouchOut][kTouchTheta]: d (s, pos, normal) / d theta at a body contact's touch (touch_find's s and its kind `how`). False when the
// collider refuses the ball at the touch (the forward's kTouchRefused) or when d'(s) = 0 at a crossing (a graze, not a closing touch)
template <class P> DN_HOST_DEVICE bool touch_find_jac(const double* c, const double* vc, P r1, int gtype, const GeomPose<double>& g,
                                                     const P* gsize, const double* x, const double* vx, const double* w, double s,
                                                     int how, double* J) {
  using D1 = diff::Dual<double, 1>;
  const bool cross = how == kTouchFound && s != 0.0;
  double dS = 0.0, rs[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (cross) {
    PreContact<D1> ps;
    if (!touch_find_dir(c, vc, r1, gtype, g, gsize, x, vx, w, s, kTouchTheta, &ps)) return false;
    dS = ps.dist.d[0];   // d'(s): the composed path's, exact
    if (!(dS != 0.0)) return false;
    rs[0] = ps.pos.x.d[0]; rs[1] = ps.pos.y.d[0]; rs[2] = ps.pos.z.d[0];
    rs[3] = ps.normal.x.d[0]; rs[4] = ps.normal.y.d[0]; rs[5] = ps.normal.z.d[0];
  }
  for (int i = 0; i < kTouchTheta; ++i) {
    PreContact<D1> pi;
    if (!touch_find_dir(c, vc, r1, gtype, g, gsize, x, vx, w, s, i, &pi)) return false;
    const double dsdt = cross ? -pi.dist.d[0] / dS : 0.0;
    const double ri[6] = {pi.pos.x.d[0], pi.pos.y.d[0], pi.pos.z.d[0], pi.normal.x.d[0], pi.normal.y.d[0], pi.normal.z.d[0]};
    J[i] = dsdt;
    for (int r = 0; r < 6; ++r) J[(1 + r) * kTouchTheta + i] = ri[r] + rs[r] * dsdt;
  }
  return true;
}

constexpr int kCentreTheta = 16;   // touch_centre's inputs: c [3], vc [3], x [3], vx [3], w [3], s

// One direction dir in [0, kCentreTheta) of touch_centre in Dual<double, 1>.
DN_HOST_DEVICE inline void touch_centre_dir(const double* c, const double* vc, const double* x, const double* vx, const double* w,
                                            double s, int dir, double* dout) {
  using D1 = diff::Dual<double, 1>;
  auto sd = [&](double v, int idx) {
    D1 r(v);
    r.d[0] = (dir == idx) ? 1.0 : 0.0;
    return r;
  };
  D1 cD[3], vcD[3], xD[3], vxD[3], wD[3], out[3];
  for (int a = 0; a < 3; ++a) {
    cD[a] = sd(c[a], a);
    vcD[a] = sd(vc[a], 3 + a);
    xD[a] = sd(x[a], 6 + a);
    vxD[a] = sd(vx[a], 9 + a);
    wD[a] = sd(w[a], 12 + a);
  }
  touch_centre(cD, vcD, xD, vxD, wD, sd(s, 15), out);
  for (int a = 0; a < 3; ++a) dout[a] = out[a].d[0];
}

// J [3][kCentreTheta]: d touch_centre / d (c, vc, x, vx, w, s), a path segment's map of the ball's centre (the earlier segments of a
// later round's body contact, each at its own velocity and its leader's s)
DN_HOST_DEVICE inline void touch_centre_jac(const double* c, const double* vc, const double* x, const double* vx, const double* w,
                                            double s, double* J) {
  for (int i = 0; i < kCentreTheta; ++i) {
    double dout[3];
    touch_centre_dir(c, vc, x, vx, w, s, i, dout);
    for (int a = 0; a < 3; ++a) J[a * kCentreTheta + i] = dout[a];
  }
}

// One direction dir in [0, 3) of make_frame(n, 0)'s normal cotangent in Dual<double, 1>.
DN_HOST_DEVICE inline double frame_vjp_dir(const double* n, const double (*fbar)[3], int dir) {
  using D1 = diff::Dual<double, 1>;
  auto sd = [&](double v, int idx) {
    D1 r(v);
    r.d[0] = (dir == idx) ? 1.0 : 0.0;
    return r;
  };
  V3<D1> fr[3];
  make_frame(V3<D1>{sd(n[0], 0), sd(n[1], 1), sd(n[2], 2)}, V3<D1>{D1(0.0), D1(0.0), D1(0.0)}, fr);
  double s = 0.0;
  for (int d = 0; d < 3; ++d) s += fbar[d][0] * fr[d].x.d[0] + fbar[d][1] * fr[d].y.d[0] + fbar[d][2] * fr[d].z.d[0];
  return s;
}

// nbar [3] += the normal's cotangent from the cotangent fbar [3][3] of make_frame(n, 0)'s rows (the frame of a touch's contact: every
// ball contact's collider leaves the tangent 0)
DN_HOST_DEVICE inline void frame_vjp(const double* n, const double (*fbar)[3], double* nbar) {
  for (int k = 0; k < 3; ++k) nbar[k] += frame_vjp_dir(n, fbar, k);
}

// J [2]: ds / d (d_end, v_n) at a floor touch (touch_floor's s and kind): s = d_end / v_n at a crossing, else constant
DN_HOST_DEVICE inline void touch_floor_jac(double d_end, double vn, double s, int how, double* J) {
  (void)d_end;
  if (how == kTouchFound && s != 0.0) {
    J[0] = 1.0 / vn;
    J[1] = -s / vn;
  } else {
    J[0] = 0.0;
    J[1] = 0.0;
  }
}

// J [4][6]: d (s, n) / d (dc, dv) at an object pair's touch (touch_pair's s and kind). u = dc - dv s with |u| = rs at a crossing:
// ds = (u . ddc - s u . ddv) / (u . dv); n = u / |u|, dn = (I - n n') du / |u|, du = ddc - dv ds - s ddv. A constant touch (kTouchAt,
// s = 0): ds = 0 and n at s = 0
DN_HOST_DEVICE inline void touch_pair_jac(const double* dc, const double* dv, double s, int how, double* J) {
  using so3::js_sqrt;
  const bool cross = how == kTouchFound && s != 0.0;
  const double u[3] = {dc[0] - dv[0] * s, dc[1] - dv[1] * s, dc[2] - dv[2] * s};
  const double l = js_sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
  const double ud = u[0] * dv[0] + u[1] * dv[1] + u[2] * dv[2];
  double ds[6];
  for (int k = 0; k < 3; ++k) {
    ds[k] = cross ? u[k] / ud : 0.0;            // d s / d dc_k
    ds[3 + k] = cross ? -s * u[k] / ud : 0.0;   // d s / d dv_k
  }
  const double n[3] = {u[0] / l, u[1] / l, u[2] / l};
  for (int i = 0; i < 6; ++i) {
    J[i] = ds[i];
    double du[3];   // d u / d theta_i
    for (int k = 0; k < 3; ++k) du[k] = (i == k ? 1.0 : 0.0) - dv[k] * ds[i] - (i == 3 + k ? s : 0.0);
    const double nd = n[0] * du[0] + n[1] * du[1] + n[2] * du[2];
    for (int k = 0; k < 3; ++k) J[(1 + k) * 6 + i] = (du[k] - n[k] * nd) / l;
  }
}

}  // namespace js::soft::x14
