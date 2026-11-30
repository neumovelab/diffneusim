#pragma once
// D16 14x adjoint (engine C, 2026-11-03; tools/d16_x14adj/PLAN.md "rows14", contacts): the reverse of the 14x's plane-ellipsoid
// contact (core/soft/x14/collide14.h plane_ellipsoid, MuJoCo 3.16's mjc_PlaneConvex with mjc_ellipsoidSupport), and the map of a
// geom's pose cotangent to its body's.
// The forward (collide14.h's operations in its order): dir = -n (n the plane's normal), ld = R' dir, w = S ld (S = diag(size)),
// the local support point u = S w / |w| (|w|^2 < mjMINVAL^2: u = size0 e0), v = R u + xg, dist = n . (v - p1), pos = v - n dist / 2.
// The contact's frame is make_frame(n, 0): the static plane's normal only, so its cotangent does not reach the geom's pose and is
// not an input here; nor is the plane's pose (the static world floor). With S, R, n held:
//   v_bar = pos_bar + n (dist_bar - (n . pos_bar) / 2)
//   xg_bar += v_bar
//   rg_bar += (R u) x v_bar + g x dir,  g = R Jf R' v_bar,  Jf = S (I - w^ w^') S / |w|  (w^ = w / |w|; du = Jf d ld)
// for the geom's pose in the world left-increment chart about its centre: xg <- xg + dx, R <- exp([dphi]x) R, so
// delta L = xg_bar . dx + rg_bar . dphi. The second rotation term is the support point sliding on the surface as the geom turns;
// Jf R' dir = 0 (the support's stationarity), so it is invisible to dist_bar alone and only pos_bar's tangential part sees it.
// geom_to_body_wrench maps a rigidly attached geom's (xg_bar, rg_bar) to its body's pose cotangent in the same chart about the
// body's origin xb: xb_bar += xg_bar, rb_bar += rg_bar + (xg - xb) x xg_bar (rows_adj.h's geom -> body rule).
// The model is read only from the value array V (gen14.py's O_GEOM: per geom size 3, pos 3, R 9 row-major) and the generated
// tables (X14T: PG1, PG2, GType, GBody). Outputs ACCUMULATE. The generated model header must be included and D16_X14_NS defined
// first. Test hook (gate builds only): -DX14ADJ_PLANT=2 drops the support point's rotation dependence (the g x dir term).
#include <cassert>   // JS_DEVICE_ASSERT is assert() outside the device pass
#include "diffneusim/macros.h"
#include "../../math/so3.h"

#ifndef D16_X14_NS
#error "include the generated 14x model header and define D16_X14_NS before collide14_adj.h"
#endif
#ifndef X14ADJ_PLANT
#define X14ADJ_PLANT 0
#endif

namespace d16 {
namespace x14adj {
namespace MD = D16_X14_NS;

#ifndef X14T
#ifdef __CUDA_ARCH__
#define X14T(name) MD::c##name
#else
#define X14T(name) MD::k##name
#endif
#endif

template <class T> DN_HOST_DEVICE inline void x14_cross(const T* a, const T* b, T* o) {
  const T x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
  o[0] = x; o[1] = y; o[2] = z;
}

// the ellipsoid's support point along dir = -n (mjc_ellipsoidSupport as collide14.h computes it): the local point u, w = S R' dir and
// 1 / |w|; returns false in the degenerate branch (|w|^2 < mjMINVAL^2: u = size0 e0, w and inv unset)
template <class T>
DN_HOST_DEVICE inline bool plane_ellipsoid_support(const T* n, const T* R, const T* size, T* u, T* w, T* inv) {
  using js::so3::js_sqrt;
  const T dir[3] = {T(0) - n[0], T(0) - n[1], T(0) - n[2]};
  const T ld[3] = {R[0] * dir[0] + R[3] * dir[1] + R[6] * dir[2], R[1] * dir[0] + R[4] * dir[1] + R[7] * dir[2],
                   R[2] * dir[0] + R[5] * dir[1] + R[8] * dir[2]};
  for (int k = 0; k < 3; ++k) w[k] = ld[k] * size[k];
  const T norm2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  if (norm2 < T(1e-15) * T(1e-15)) { u[0] = size[0]; u[1] = T(0); u[2] = T(0); return false; }
  *inv = T(1) / js_sqrt(norm2);
  for (int k = 0; k < 3; ++k) u[k] = w[k] * *inv * size[k];
  return true;
}

// the forward: dist and pos of the contact (no margin test: the caller's contact exists). n, p1: the plane's normal and position
template <class T>
DN_HOST_DEVICE void plane_ellipsoid_fwd(const T* n, const T* p1, const T* xg, const T* R, const T* size, T* dist, T* pos) {
  T u[3], w[3], inv;
  plane_ellipsoid_support(n, R, size, u, w, &inv);
  T v[3];
  for (int i = 0; i < 3; ++i) v[i] = R[3 * i] * u[0] + R[3 * i + 1] * u[1] + R[3 * i + 2] * u[2] + xg[i];
  const T d = n[0] * (v[0] - p1[0]) + n[1] * (v[1] - p1[1]) + n[2] * (v[2] - p1[2]);
  const T h = T(-0.5) * d;
  *dist = d;
  for (int i = 0; i < 3; ++i) pos[i] = v[i] + n[i] * h;
}

// the reverse: (dist_bar, pos_bar) -> the ellipsoid's world pose cotangent, xg_bar [3] and rg_bar [3] (+=)
template <class T>
DN_HOST_DEVICE void plane_ellipsoid_vjp(const T* n, const T* R, const T* size, T dist_bar, const T* pos_bar, T* xg_bar,
                                              T* rg_bar) {
  T u[3], w[3], inv;
  const bool regular = plane_ellipsoid_support(n, R, size, u, w, &inv);
  const T np = n[0] * pos_bar[0] + n[1] * pos_bar[1] + n[2] * pos_bar[2];
  const T c = dist_bar - T(0.5) * np;
  T vb[3];
  for (int i = 0; i < 3; ++i) { vb[i] = pos_bar[i] + n[i] * c; xg_bar[i] = xg_bar[i] + vb[i]; }
  // the rigid term: v - xg = R u turns with the geom
  T ru[3], t[3];
  for (int i = 0; i < 3; ++i) ru[i] = R[3 * i] * u[0] + R[3 * i + 1] * u[1] + R[3 * i + 2] * u[2];
  x14_cross(ru, vb, t);
  for (int i = 0; i < 3; ++i) rg_bar[i] = rg_bar[i] + t[i];
  if (!regular || X14ADJ_PLANT == 2) return;   // the degenerate branch's u is constant
  // the support's term: d ld = R' (dir x dphi), du = Jf d ld
  T b[3], cs[3], gl[3], g[3];
  for (int k = 0; k < 3; ++k) b[k] = R[k] * vb[0] + R[3 + k] * vb[1] + R[6 + k] * vb[2];   // R' v_bar
  for (int k = 0; k < 3; ++k) cs[k] = size[k] * b[k];
  const T wc = (w[0] * cs[0] + w[1] * cs[1] + w[2] * cs[2]) * inv * inv;   // (w^ . S b) / |w|
  for (int k = 0; k < 3; ++k) gl[k] = size[k] * (cs[k] - w[k] * wc) * inv;
  for (int i = 0; i < 3; ++i) g[i] = R[3 * i] * gl[0] + R[3 * i + 1] * gl[1] + R[3 * i + 2] * gl[2];
  const T dir[3] = {T(0) - n[0], T(0) - n[1], T(0) - n[2]};
  x14_cross(g, dir, t);
  for (int i = 0; i < 3; ++i) rg_bar[i] = rg_bar[i] + t[i];
}

// the model's pair pr (plane g1 = PG1[pr], the world floor; ellipsoid g2 = PG2[pr]); xg, R: the ellipsoid's world pose
template <class T>
DN_HOST_DEVICE void collide14_plane_ellipsoid(const T* V, int pr, const T* xg, const T* R, T* dist, T* pos) {
  const int g1 = X14T(PG1)[pr], g2 = X14T(PG2)[pr];
  JS_DEVICE_ASSERT(X14T(GType)[g1] == 0 && X14T(GBody)[g1] == 0 && X14T(GType)[g2] == 4 && "a floor-ellipsoid pair");
  const T* pg = V + MD::O_GEOM + 15 * g1;   // the floor's world pose is its local pose (body 0)
  const T n[3] = {pg[6 + 2], pg[6 + 5], pg[6 + 8]};
  plane_ellipsoid_fwd(n, pg + 3, xg, R, V + MD::O_GEOM + 15 * g2, dist, pos);
}
template <class T>
DN_HOST_DEVICE void collide14_plane_ellipsoid_vjp(const T* V, int pr, const T* R, T dist_bar, const T* pos_bar, T* xg_bar,
                                                        T* rg_bar) {
  const int g1 = X14T(PG1)[pr], g2 = X14T(PG2)[pr];
  JS_DEVICE_ASSERT(X14T(GType)[g1] == 0 && X14T(GBody)[g1] == 0 && X14T(GType)[g2] == 4 && "a floor-ellipsoid pair");
  const T* pg = V + MD::O_GEOM + 15 * g1;
  const T n[3] = {pg[6 + 2], pg[6 + 5], pg[6 + 8]};
  plane_ellipsoid_vjp(n, R, V + MD::O_GEOM + 15 * g2, dist_bar, pos_bar, xg_bar, rg_bar);
}

// a geom rigidly attached to body b (geom centre xg, body origin xb): its pose cotangent (xg_bar, rg_bar) to the body's (+=)
template <class T>
DN_HOST_DEVICE void geom_to_body_wrench(const T* xg, const T* xb, const T* xg_bar, const T* rg_bar, T* xb_bar, T* rb_bar) {
  const T r[3] = {xg[0] - xb[0], xg[1] - xb[1], xg[2] - xb[2]};
  T t[3];
  x14_cross(r, xg_bar, t);
  for (int i = 0; i < 3; ++i) { xb_bar[i] = xb_bar[i] + xg_bar[i]; rb_bar[i] = rb_bar[i] + rg_bar[i] + t[i]; }
}

}  // namespace x14adj
}  // namespace d16
