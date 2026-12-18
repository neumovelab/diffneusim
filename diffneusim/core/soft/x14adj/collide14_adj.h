#pragma once
// D16 14x adjoint: the reverse of the 14x's plane-ellipsoid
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
// The model is read only from the value array V (the generated O_GEOM: per geom size 3, pos 3, R 9 row-major) and the generated
// tables (X14T: PG1, PG2, GType, GBody). Outputs ACCUMULATE. The generated model header must be included and D16_X14_NS defined
// first. Test hook (gate builds only): -DX14ADJ_PLANT=2 drops the support point's rotation dependence (the g x dir term).
#include <cassert>   // JS_DEVICE_ASSERT is assert() outside the device pass
#include "diffneusim/macros.h"
#include "../../math/so3.h"
#include "../x14/collide14.h"   // the static boxes' forward pieces (face choice, the capsule's witness search)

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

// ---- the static boxes' contacts (core/soft/x14/collide14.h sphere_box / capsule_box / ellipsoid_box; added by this project).
// The box is static: only geom 2's pose gets a cotangent. The forward's decisions are held: the clamp pattern (or the inside face),
// the capsule's witness coordinate x (ends: +-L; interior: the edge witness, whose own
// motion is added in closed form), the ellipsoid's face.

// sphere-box: (dist_bar, pos_bar, normal_bar) -> the sphere centre's cotangent c_bar (+=). Outside: with n = e / |e|, e = l - q,
//   pos_l = q + n dist / 2, dist = |e| - r:  nbt = R' normal_bar + (dist / 2) R' pos_bar,  lenb = dist_bar + n . R' pos_bar / 2,
//   e_bar = (nbt - n (n . nbt)) / |e| + n lenb,  q_bar = R' pos_bar,  l_bar_k = clamped_k ? e_bar_k : q_bar_k.
// Inside (face n = s e_k, depth sb = h_k - s l_k): dist = -(sb + r), pos_l = l + n (sb - r) / 2:  l_bar = n dist_bar + pb - n (n . pb) / 2.
template <class T, class G>
DN_HOST_DEVICE void sphere_box_vjp(const G& gb, const T* h, const T* c, T r, T dist_bar, const T* pos_bar, const T* normal_bar,
                                   T* c_bar) {
  using js::so3::js_sqrt;
  const T d[3] = {c[0] - gb.p.x, c[1] - gb.p.y, c[2] - gb.p.z};
  T l[3], q[3], e[3], pb[3], nb[3];
  for (int k = 0; k < 3; ++k) {
    l[k] = gb.R[k] * d[0] + gb.R[3 + k] * d[1] + gb.R[6 + k] * d[2];
    pb[k] = gb.R[k] * pos_bar[0] + gb.R[3 + k] * pos_bar[1] + gb.R[6 + k] * pos_bar[2];
    nb[k] = gb.R[k] * normal_bar[0] + gb.R[3 + k] * normal_bar[1] + gb.R[6 + k] * normal_bar[2];
  }
  T d2 = T(0);
  bool clamped[3];
  for (int k = 0; k < 3; ++k) {
    clamped[k] = l[k] > h[k] || l[k] < T(0) - h[k];
    q[k] = l[k] > h[k] ? h[k] : (l[k] < T(0) - h[k] ? T(0) - h[k] : l[k]);
    e[k] = l[k] - q[k];
    d2 = d2 + e[k] * e[k];
  }
  T lb[3];
  if (d2 > T(1e-15) * T(1e-15)) {
    const T len = js_sqrt(d2), inv = T(1) / len, dist = len - r;
    T n[3];
    for (int k = 0; k < 3; ++k) n[k] = e[k] * inv;
    T nbt[3];
    for (int k = 0; k < 3; ++k) nbt[k] = nb[k] + pb[k] * dist * T(0.5);
    const T lenb = dist_bar + (n[0] * pb[0] + n[1] * pb[1] + n[2] * pb[2]) * T(0.5);
    const T nn = n[0] * nbt[0] + n[1] * nbt[1] + n[2] * nbt[2];
    for (int k = 0; k < 3; ++k) {
      const T eb = (nbt[k] - n[k] * nn) * inv + n[k] * lenb;
      lb[k] = clamped[k] ? eb : pb[k];
    }
  } else {
    int kb = 0; T sb = T(0), sg = T(1);
    for (int k = 0; k < 3; ++k) {
      const T sp = h[k] - l[k], sm = h[k] + l[k];
      if (k == 0 || sp < sb) { sb = sp; kb = k; sg = T(1); }
      if (sm < sb) { sb = sm; kb = k; sg = T(-1); }
    }
    T n[3] = {T(0), T(0), T(0)};
    n[kb] = sg;
    const T np = n[0] * pb[0] + n[1] * pb[1] + n[2] * pb[2];
    for (int k = 0; k < 3; ++k) lb[k] = n[k] * dist_bar + pb[k] - n[k] * np * T(0.5);
  }
  for (int i = 0; i < 3; ++i) c_bar[i] = c_bar[i] + gb.R[3 * i] * lb[0] + gb.R[3 * i + 1] * lb[1] + gb.R[3 * i + 2] * lb[2];
}

// the contact (box g1, geom 2 of type t2, slot) -> geom 2's world pose cotangent xg_bar, rg_bar (+=). G1, G2: GeomPose<T>.
template <class T, class GP>
DN_HOST_DEVICE void box_contact_vjp(const GP& G1, const T* sz1, int t2, const GP& G2, const T* sz2, int slot, T dist_bar,
                                    const T* pos_bar, const T* normal_bar, T* xg_bar, T* rg_bar) {
  namespace x14 = js::soft::x14;
  if (t2 == 4) {   // the ellipsoid on its face's plane (the face's normal is static: normal_bar does not reach the pose)
    T sgn;
    const int k = x14::box_face_of<T, T>(G1, sz1, G2.p, &sgn);
    js::so3::Vec3<T> n, p1;
    x14::box_face_plane<T, T>(G1, sz1, k, sgn, n, p1);
    const T nn[3] = {n.x, n.y, n.z};
    plane_ellipsoid_vjp(nn, G2.R, sz2, dist_bar, pos_bar, xg_bar, rg_bar);
    return;
  }
  const T z[3] = {G2.R[2], G2.R[5], G2.R[8]};
  T x = T(0);
  if (t2 == 3) {
    const T L = sz2[1];
    if (slot == 0) x = L;
    else if (slot == 1) x = T(0) - L;
    else   // the same held witness as the reverse's recompute (collide14 hold)
      x14::capsule_box_witness_held<T, T>(G1, sz1, G2.p, js::so3::Vec3<T>{z[0], z[1], z[2]}, L, &x);
  }
  const T c[3] = {G2.p.x + z[0] * x, G2.p.y + z[1] * x, G2.p.z + z[2] * x};
  T cb[3] = {T(0), T(0), T(0)};
  sphere_box_vjp<T>(G1, sz1, c, sz2[0], dist_bar, pos_bar, normal_bar, cb);
  for (int i = 0; i < 3; ++i) xg_bar[i] = xg_bar[i] + cb[i];
  if (t2 == 3) {   // c = p + z x: z_bar = x c_bar, and z turns with the geom: rg_bar += z x z_bar
    T zb[3] = {cb[0] * x, cb[1] * x, cb[2] * x};
    if (slot == 2) {
      // the interior witness moves with the pose: at the minimizer of f(x) = |e(l(x))| (outside the box, forward's fx > 0),
      // f_x = n . P al = 0 (al = R' z, P the clamped axes, n = e / |e|), so dx = -(df_x) / f_xx with f_xx = |P al|^2 / |e|,
      // df_x = (P al / |e|) . dl + n . d al, dl = R' (dp + x dz), d al = R' dz. x_bar = z . c_bar.
      const T d[3] = {c[0] - G1.p.x, c[1] - G1.p.y, c[2] - G1.p.z};
      T l[3], al[3], e[3], pal[3];
      for (int k = 0; k < 3; ++k) {
        l[k] = G1.R[k] * d[0] + G1.R[3 + k] * d[1] + G1.R[6 + k] * d[2];
        al[k] = G1.R[k] * z[0] + G1.R[3 + k] * z[1] + G1.R[6 + k] * z[2];
      }
      T e2 = T(0), pa2 = T(0);
      for (int k = 0; k < 3; ++k) {
        const bool cl = l[k] > sz1[k] || l[k] < T(0) - sz1[k];
        const T q = l[k] > sz1[k] ? sz1[k] : (l[k] < T(0) - sz1[k] ? T(0) - sz1[k] : l[k]);
        e[k] = l[k] - q;
        pal[k] = cl ? al[k] : T(0);
        e2 = e2 + e[k] * e[k];
        pa2 = pa2 + pal[k] * pal[k];
      }
      using js::so3::js_sqrt;
      const T len = js_sqrt(e2);
      const T fxx = len > T(0) ? pa2 / len : T(0);
      if (fxx > T(1e-12)) {
        const T xb = z[0] * cb[0] + z[1] * cb[1] + z[2] * cb[2];
        const T s = (T(0) - xb) / fxx;
        T gw[3], nw[3];
        for (int i = 0; i < 3; ++i) {
          gw[i] = (G1.R[3 * i] * pal[0] + G1.R[3 * i + 1] * pal[1] + G1.R[3 * i + 2] * pal[2]) / len;
          nw[i] = (G1.R[3 * i] * e[0] + G1.R[3 * i + 1] * e[1] + G1.R[3 * i + 2] * e[2]) / len;
          xg_bar[i] = xg_bar[i] + s * gw[i];
          zb[i] = zb[i] + s * (x * gw[i] + nw[i]);
        }
      }
    }
    T t[3];
    x14_cross(z, zb, t);
    for (int i = 0; i < 3; ++i) rg_bar[i] = rg_bar[i] + t[i];
  }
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
