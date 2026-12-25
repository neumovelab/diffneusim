#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, float), restricted to an ellipsoid against a plane. The terrain boxes' sphere-box collider follows
// MuJoCo Warp (https://github.com/google-deepmind/mujoco_warp), Copyright 2025 The Newton Developers, licensed under the Apache
// License, Version 2.0: its sphere_box, transcribed to templated C++ on this project's contact record. See core/soft/NOTICE.md.
// D16 14x: MuJoCo's plane-ellipsoid collision, for
// MuscleMimic's 19 floor-contact ellipsoids. MuJoCo 3.16.0 collides a plane with an ellipsoid through mjc_PlaneConvex
// (engine_collision_driver.c:50's table; engine_collision_convex.c:1091-1120): the ellipsoid's support point v along the plane's
// -normal (mjc_ellipsoidSupport :262-294), dist = normal . (v - plane pos), one contact (a geom without mesh data) at
// v - dist / 2 normal with the plane's normal and a zero tangent. The CCD object is initialized with margin 0 there.
// collide14 dispatches it and leaves every other type pair to collide.h's collide (the G1's colliders, unchanged), so the G1
// build does not see this file.
#include "../collide.h"
#include "../../diff/dual.h"

namespace js::soft::x14 {

constexpr int kGeomEllipsoid = 4;   // mjGEOM_ELLIPSOID

// ellipsoid g2 (world position pos2, row-major rotation R2, semi-axes size2) against plane g1 (position pos1, normal z1)
template <class S, class P = double>
DN_HOST_DEVICE int plane_ellipsoid(PreContact<S>* con, P margin, V3<S> pos1, V3<S> z1, V3<S> pos2, const S* R2, const P* size2) {
  using so3::js_sqrt;
  using L = lit_t<S>;
  const S dir[3] = {S(0) - z1.x, S(0) - z1.y, S(0) - z1.z};
  // mjc_ellipsoidSupport: dir to the geom's frame (matT dir), scaled by the sizes, normalized, scaled again, back to the world
  S ld[3];
  ld[0] = R2[0] * dir[0] + R2[3] * dir[1] + R2[6] * dir[2];
  ld[1] = R2[1] * dir[0] + R2[4] * dir[1] + R2[7] * dir[2];
  ld[2] = R2[2] * dir[0] + R2[5] * dir[1] + R2[8] * dir[2];
  S ls[3] = {ld[0] * S(size2[0]), ld[1] * S(size2[1]), ld[2] * S(size2[2])};
  const S norm2 = ls[0] * ls[0] + ls[1] * ls[1] + ls[2] * ls[2];
  S v[3];
  if (norm2 < L(kMinVal * kMinVal)) {   // mjMINVAL2: too small to normalize
    v[0] = R2[0] * S(size2[0]) + pos2.x;
    v[1] = R2[3] * S(size2[0]) + pos2.y;
    v[2] = R2[6] * S(size2[0]) + pos2.z;
  } else {
    const S inv = S(1) / js_sqrt(norm2);
    ls[0] = ls[0] * inv * S(size2[0]);
    ls[1] = ls[1] * inv * S(size2[1]);
    ls[2] = ls[2] * inv * S(size2[2]);
    v[0] = R2[0] * ls[0] + R2[1] * ls[1] + R2[2] * ls[2];
    v[1] = R2[3] * ls[0] + R2[4] * ls[1] + R2[5] * ls[2];
    v[2] = R2[6] * ls[0] + R2[7] * ls[1] + R2[8] * ls[2];
    v[0] = v[0] + pos2.x; v[1] = v[1] + pos2.y; v[2] = v[2] + pos2.z;
  }
  // mjc_PlaneConvex: the normal distance, the first (only) contact
  const S dist = z1.x * (v[0] - pos1.x) + z1.y * (v[1] - pos1.y) + z1.z * (v[2] - pos1.z);
  if (dist > S(margin)) return 0;
  con[0].dist = dist;
  const S h = S(-0.5) * dist;
  con[0].pos = V3<S>{v[0] + z1.x * h, v[1] + z1.y * h, v[2] + z1.z * h};
  con[0].normal = z1;
  con[0].tangent = V3<S>{S(0), S(0), S(0)};
  con[0].slot = 0;
  return 1;
}

// the value of a scalar without its derivative: the scalar itself, a Dual's value as a constant; and the value's type
template <class S> DN_HOST_DEVICE S detach(S x) { return x; }
template <class S, int N> DN_HOST_DEVICE diff::Dual<S, N> detach(diff::Dual<S, N> x) { return diff::Dual<S, N>(x.v); }
template <class S> struct ValueType { using type = S; };
template <class S, int N> struct ValueType<diff::Dual<S, N>> { using type = S; };

constexpr int kGeomSphere = 2;   // mjGEOM_SPHERE

// sphere g1 (centre pos1, radius r1) against ellipsoid g2 (position pos2, row-major rotation R2, semi-axes size2). Not one of
// MuJoCo's primitives: MuJoCo 3.16.0 collides this pair through its convex path; this is the exact geometry that path
// approximates (on 400 random sphere-foot placements it agrees with MuJoCo 3.16.0 within 1.1e-10 m in dist, 3.5e-4 degrees in the
// normal and 0.6 um in pos; tests/test_sphere_ellipsoid.py). The ellipsoid point nearest the sphere's centre p (in the
// ellipsoid's frame) is y_i = a_i^2 p_i / (a_i^2 + t), t the root of F(t) = sum (a_i p_i / (a_i^2 + t))^2 - 1 (decreasing and
// convex for t > -min a_i^2; Newton from t = 0, where F > 0 for a centre outside, rises monotonically to the root). A final
// Newton step from the converged value as a constant gives t's derivative by the implicit function theorem, dt = -F_p dp / F_t,
// for any scalar (Dual included). MuJoCo's conventions: one contact, dist = |p - y| - r1, the normal from the sphere to the
// ellipsoid, pos the midpoint between the surfaces, a zero tangent. A centre inside the ellipsoid (a penetration past the
// sphere's radius) is refused: on the host by the assert below; on the device, where asserts compile out, by returning -1, which
// the objects' COLLIDE (gpu/objx14.cuh l2obj_world) turns into the world's overflow (held and flagged as a capacity overflow is).
template <class S, class P = double>
DN_HOST_DEVICE int sphere_ellipsoid(PreContact<S>* con, P margin, V3<S> pos1, P r1, V3<S> pos2, const S* R2, const P* size2) {
  using so3::js_sqrt;
  using V = typename ValueType<S>::type;
  const V tol2 = sizeof(V) == 4 ? V(1e-12) : V(1e-28);   // Newton stops at |step| < 1e-6 (float) or 1e-14 (double) x (1 + |t|)
  const S d[3] = {pos1.x - pos2.x, pos1.y - pos2.y, pos1.z - pos2.z};
  S p[3];   // the centre in the ellipsoid's frame: R2^T d
  for (int i = 0; i < 3; ++i) p[i] = R2[i] * d[0] + R2[3 + i] * d[1] + R2[6 + i] * d[2];
  const S a2[3] = {S(size2[0] * size2[0]), S(size2[1] * size2[1]), S(size2[2] * size2[2])};
  const S ap[3] = {S(size2[0]) * p[0], S(size2[1]) * p[1], S(size2[2]) * p[2]};
  // F and F' at t
  auto F = [&](S t, S* dF) {
    S f = S(-1), g = S(0);
    for (int i = 0; i < 3; ++i) {
      const S q = ap[i] / (a2[i] + t);
      f = f + q * q;
      g = g - S(2) * q * q / (a2[i] + t);
    }
    *dF = g;
    return f;
  };
  S dF;
#if defined(__CUDA_ARCH__)
  if (F(S(0), &dF) <= V(0)) return -1;   // the centre inside (a non-number goes on as before)
#else
  JS_DEVICE_ASSERT(F(S(0), &dF) > V(0) && "sphere_ellipsoid: the sphere's centre is inside the ellipsoid");
#endif
  S t = S(0);
  bool done = false;
  for (int it = 0; it < 64 && !done; ++it) {
    const S f = F(t, &dF);
    const S step = f / dF;
    t = t - step;
    done = step * step < (V(1) + t * t) * tol2;   // false for a non-number: refused below
  }
  JS_DEVICE_ASSERT(done && "sphere_ellipsoid: Newton did not converge in 64 steps");
  const S t0 = detach(t);
  t = t0 - F(t0, &dF) / dF;   // the converged value, its derivative by the implicit function theorem
  S y[3], v[3];
  for (int i = 0; i < 3; ++i) y[i] = a2[i] * p[i] / (a2[i] + t);
  for (int i = 0; i < 3; ++i) v[i] = y[i] - p[i];   // from the centre to the ellipsoid, ellipsoid frame
  const S len = js_sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
  const S dist = len - S(r1);
  if (dist > S(margin)) return 0;
  const S inv = S(1) / len;
  const V3<S> n{(R2[0] * v[0] + R2[1] * v[1] + R2[2] * v[2]) * inv, (R2[3] * v[0] + R2[4] * v[1] + R2[5] * v[2]) * inv,
                (R2[6] * v[0] + R2[7] * v[1] + R2[8] * v[2]) * inv};
  con[0].dist = dist;
  const S h = S(r1) + S(0.5) * dist;
  con[0].pos = V3<S>{pos1.x + n.x * h, pos1.y + n.y * h, pos1.z + n.z * h};
  con[0].normal = n;
  con[0].tangent = V3<S>{S(0), S(0), S(0)};
  con[0].slot = 0;
  return 1;
}

// ---- static world boxes (terrain: stairs and other box terrain), after MJWarp's primitive colliders
// (google-deepmind/mujoco_warp, _src/collision_primitive_core.py sphere_box / capsule_box; Apache-2.0). A box is geom 1 of its
// pair (the static world geom, as the floor is), the moving geom is geom 2, and the normal points from the box to geom 2, so the
// rows' J = d . (P(b2) - P(b1)) is unchanged. The box's pose is static (body 0); size = its half extents.
constexpr int kGeomBox = 6;   // mjGEOM_BOX
// A GPU build compiles the box branch only for a terrain body (its generated x14 header defines D16_BODY_BOXES; see
// diffneusim.model.terrain), so every other body's kernels are the original code (no extra branch, registers or stack); the CPU
// law (soft14_capi, a host compiler) always has it.
#if !defined(__CUDACC__) || defined(D16_BODY_BOXES)
#define D16_X14_BOXES 1
#else
#define D16_X14_BOXES 0
#endif

// the point c in the box's frame: l = R' (c - pb)
template <class S>
DN_HOST_DEVICE inline void box_local(const GeomPose<S>& gb, V3<S> c, S* l) {
  const S d[3] = {c.x - gb.p.x, c.y - gb.p.y, c.z - gb.p.z};
  for (int k = 0; k < 3; ++k) l[k] = gb.R[k] * d[0] + gb.R[3 + k] * d[1] + gb.R[6 + k] * d[2];
}
template <class S>
DN_HOST_DEVICE inline V3<S> box_world_dir(const GeomPose<S>& gb, const S* v) {
  return V3<S>{gb.R[0] * v[0] + gb.R[1] * v[1] + gb.R[2] * v[2], gb.R[3] * v[0] + gb.R[4] * v[1] + gb.R[5] * v[2],
               gb.R[6] * v[0] + gb.R[7] * v[1] + gb.R[8] * v[2]};
}

// the signed distance of a local point to the box surface (outside: the clamp's distance; inside: minus the nearest face's)
template <class S, class P>
DN_HOST_DEVICE inline S box_sdf_local(const S* l, const P* h) {
  using so3::js_sqrt;
  S d2 = S(0), inner = S(0);
  for (int k = 0; k < 3; ++k) {
    const S q = clip(l[k], -h[k], h[k]), e = l[k] - q;
    d2 = d2 + e * e;
  }
  if (d2 > lit_t<S>(0)) return js_sqrt(d2);
  for (int k = 0; k < 3; ++k) {
    const S sp = S(h[k]) - l[k], sm = S(h[k]) + l[k], s = sp < sm ? sp : sm;
    if (k == 0 || s < inner) inner = s;
  }
  return S(0) - inner;
}

// sphere (centre c, radius r) against the box gb (half sizes h): one contact. Outside: the clamp point q, n = (l - q) / |l - q|,
// dist = |l - q| - r, pos = q + n dist / 2 (the midpoint between the two surfaces). Inside: the nearest face, n its outward normal,
// s the centre's depth below it, dist = -(s + r), pos = l + n (s - r) / 2.
template <class S, class P>
DN_HOST_DEVICE int sphere_box(PreContact<S>* con, P margin, const GeomPose<S>& gb, const P* h, V3<S> c, P r, int slot) {
  using so3::js_sqrt;
  using L = lit_t<S>;
  S l[3], q[3], e[3];
  box_local(gb, c, l);
  S d2 = S(0);
  for (int k = 0; k < 3; ++k) { q[k] = clip(l[k], -h[k], h[k]); e[k] = l[k] - q[k]; d2 = d2 + e[k] * e[k]; }
  S nl[3], pl[3], dist;
  if (d2 > L(kMinVal * kMinVal)) {
    const S len = js_sqrt(d2), inv = S(1) / len;
    dist = len - S(r);
    if (dist > S(margin)) return 0;
    for (int k = 0; k < 3; ++k) { nl[k] = e[k] * inv; pl[k] = q[k] + nl[k] * dist * S(0.5); }
  } else {
    int kb = 0; S sb = S(0), sg = S(1);
    for (int k = 0; k < 3; ++k) {
      const S sp = S(h[k]) - l[k], sm = S(h[k]) + l[k];
      if (k == 0 || sp < sb) { sb = sp; kb = k; sg = S(1); }
      if (sm < sb) { sb = sm; kb = k; sg = S(-1); }
    }
    for (int k = 0; k < 3; ++k) nl[k] = S(0);
    nl[kb] = sg;
    dist = S(0) - (sb + S(r));
    if (dist > S(margin)) return 0;
    for (int k = 0; k < 3; ++k) pl[k] = l[k] + nl[k] * (sb - S(r)) * S(0.5);
  }
  const V3<S> pw = box_world_dir(gb, pl);
  con[0].dist = dist;
  con[0].pos = V3<S>{gb.p.x + pw.x, gb.p.y + pw.y, gb.p.z + pw.z};
  con[0].normal = box_world_dir(gb, nl);
  con[0].tangent = V3<S>{S(0), S(0), S(0)};
  con[0].slot = slot;
  return 1;
}

// the capsule's interior witness against the box. Along a segment outside a box, the box distance f(x) is convex, linear over a
// face and smooth near an edge, so an interior minimum (strictly inside (-L, L), below both ends) sits where the closest box
// feature is an EDGE: the witness is the segment's closest point to one of the box's 12 edge lines (closed form, as collide.h's
// capsule-capsule), kept when that point's clamp pattern is that edge's (its two other axes clamped, its own axis inside) and the
// point is outside the box. Returns false without such a point (flat or parallel cases: the end spheres carry the contact).
// The reverse holds the forward's edge and adds the witness's own motion (collide14_adj.h box_contact_vjp, slot 2).
template <class S, class P>
DN_HOST_DEVICE inline bool capsule_box_witness(const GeomPose<S>& gb, const P* h, V3<S> p, V3<S> a, P L, S* xout) {
  using Lt = lit_t<S>;
  bool found = false;
  S best = S(0), xb = S(0);
  for (int k = 0; k < 3; ++k) {
    const int i = (k + 1) % 3, j = (k + 2) % 3;
    S bl[3] = {S(0), S(0), S(0)};
    bl[k] = S(1);
    const V3<S> bw = box_world_dir(gb, bl);
    for (int sc = 0; sc < 4; ++sc) {
      S el[3];
      el[k] = S(0);
      el[i] = (sc & 1) ? S(h[i]) : S(0) - S(h[i]);
      el[j] = (sc & 2) ? S(h[j]) : S(0) - S(h[j]);
      const V3<S> ew = box_world_dir(gb, el);
      const S w[3] = {p.x - (gb.p.x + ew.x), p.y - (gb.p.y + ew.y), p.z - (gb.p.z + ew.z)};
      const S B = a.x * bw.x + a.y * bw.y + a.z * bw.z;
      const S D = a.x * w[0] + a.y * w[1] + a.z * w[2], E = bw.x * w[0] + bw.y * w[1] + bw.z * w[2];
      const S den = S(1) - B * B;
      if (!(den > Lt(1e-10))) continue;   // parallel to this edge
      const S x = (B * E - D) / den;
      if (!(x > S(0) - S(L) && x < S(L))) continue;
      S lx[3];
      box_local(gb, V3<S>{p.x + a.x * x, p.y + a.y * x, p.z + a.z * x}, lx);
      const bool on_edge = (lx[i] > S(h[i]) || lx[i] < S(0) - S(h[i])) && (lx[j] > S(h[j]) || lx[j] < S(0) - S(h[j])) &&
                           !(lx[k] > S(h[k]) || lx[k] < S(0) - S(h[k]));
      if (!on_edge) continue;
      const S f = box_sdf_local(lx, h);
      if (!found || f < best) { found = true; best = f; xb = x; }
    }
  }
  *xout = xb;
  return found;
}

// the reverse's witness (the forward's decision held): the forward's search first; when a rounding difference at one of its gates
// (an edge's clamp pattern, the segment's ends; f32 kernels contract FMAs differently) loses that point, the nearest edge point
// over all 12 edges with x clamped to the segment, the forward's point up to that flip
template <class S, class P>
DN_HOST_DEVICE inline void capsule_box_witness_held(const GeomPose<S>& gb, const P* h, V3<S> p, V3<S> a, P L, S* xout) {
  using Lt = lit_t<S>;
  if (capsule_box_witness(gb, h, p, a, L, xout)) return;
  bool found = false;
  S best = S(0), xb = S(0);
  for (int k = 0; k < 3; ++k) {
    const int i = (k + 1) % 3, j = (k + 2) % 3;
    S bl[3] = {S(0), S(0), S(0)};
    bl[k] = S(1);
    const V3<S> bw = box_world_dir(gb, bl);
    for (int sc = 0; sc < 4; ++sc) {
      S el[3];
      el[k] = S(0);
      el[i] = (sc & 1) ? S(h[i]) : S(0) - S(h[i]);
      el[j] = (sc & 2) ? S(h[j]) : S(0) - S(h[j]);
      const V3<S> ew = box_world_dir(gb, el);
      const S w[3] = {p.x - (gb.p.x + ew.x), p.y - (gb.p.y + ew.y), p.z - (gb.p.z + ew.z)};
      const S B = a.x * bw.x + a.y * bw.y + a.z * bw.z;
      const S D = a.x * w[0] + a.y * w[1] + a.z * w[2], E = bw.x * w[0] + bw.y * w[1] + bw.z * w[2];
      const S den = S(1) - B * B;
      if (!(den > Lt(1e-10))) continue;
      const S x = clip((B * E - D) / den, S(0) - S(L), S(L));
      S lx[3];
      box_local(gb, V3<S>{p.x + a.x * x, p.y + a.y * x, p.z + a.z * x}, lx);
      const S f = box_sdf_local(lx, h);
      if (!found || f < best) { found = true; best = f; xb = x; }
    }
  }
  *xout = xb;
}

// the reverse recomputes a recorded contact by its slot (rows14_adj.h). hold >= 0 names that slot: the box colliders then compute
// it whatever their gates (margin, the witness's existence and its margin over the ends, the ellipsoid's on-face test) would decide,
// so a rounding flip between the forward's and the reverse's kernels cannot lose it. The forward (hold < 0) is unchanged.
constexpr double kHoldMargin = 1e6;   // m: no margin gate when held

// capsule (centre p, axis a, radius r, half length L) against the box: the two end spheres (slots 0: p + a L, 1: p - a L, as
// collide.h's plane-capsule), and the interior witness sphere (slot 2) when the segment's closest point to the box lies on an
// edge, strictly inside the segment, and is nearer than both ends (a capsule across a nosing). At most 3 contacts.
constexpr double kCapBoxInteriorTol = 1e-6;   // m: the interior witness must beat both ends by this
template <class S, class P>
DN_HOST_DEVICE int capsule_box(PreContact<S>* con, P margin, const GeomPose<S>& gb, const P* h, V3<S> p, V3<S> a, P r, P L,
                               int hold = -1) {
  using Lt = lit_t<S>;
  int n = 0;
  const V3<S> ea{p.x + a.x * S(L), p.y + a.y * S(L), p.z + a.z * S(L)}, eb{p.x - a.x * S(L), p.y - a.y * S(L), p.z - a.z * S(L)};
  if (hold >= 0) {   // the reverse: the recorded slot only, its gates held
    const P big = P(kHoldMargin);
    if (hold == 0) return sphere_box(con, big, gb, h, ea, r, 0);
    if (hold == 1) return sphere_box(con, big, gb, h, eb, r, 1);
    S xh;
    capsule_box_witness_held(gb, h, p, a, L, &xh);
    return sphere_box(con, big, gb, h, V3<S>{p.x + a.x * xh, p.y + a.y * xh, p.z + a.z * xh}, r, 2);
  }
  n += sphere_box(con + n, margin, gb, h, ea, r, 0);
  n += sphere_box(con + n, margin, gb, h, eb, r, 1);
  S x;
  if (capsule_box_witness(gb, h, p, a, L, &x)) {
    S la[3], lb[3], lx[3];
    const V3<S> cx{p.x + a.x * x, p.y + a.y * x, p.z + a.z * x};
    box_local(gb, ea, la); box_local(gb, eb, lb); box_local(gb, cx, lx);
    const S fa = box_sdf_local(la, h), fb = box_sdf_local(lb, h), fx = box_sdf_local(lx, h);
    const S fe = fa < fb ? fa : fb;
    if (fx < fe - Lt(kCapBoxInteriorTol)) n += sphere_box(con + n, margin, gb, h, cx, r, 2);
  }
  return n;
}

// the ellipsoid's face against the box: the face whose outward normal has the largest signed separation of the ellipsoid's
// centre (l_k - h_k or -l_k - h_k), then MuJoCo's plane-ellipsoid against that face's plane, kept only when the support point
// lies on the face (within kEllBoxFaceTol of its edges). Edges and corners are left to the foot's capsules (a documented
// simplification: MJWarp routes ellipsoid-box to its convex GJK path).
constexpr double kEllBoxFaceTol = 0.005;   // m
template <class S, class P>
DN_HOST_DEVICE inline int box_face_of(const GeomPose<S>& gb, const P* h, V3<S> c, S* sgn) {
  S l[3];
  box_local(gb, c, l);
  int kb = 0; S best = S(0);
  *sgn = S(1);
  for (int k = 0; k < 3; ++k) {
    const S sp = l[k] - S(h[k]), sm = S(0) - l[k] - S(h[k]);
    if (k == 0 || sp > best) { best = sp; kb = k; *sgn = S(1); }
    if (sm > best) { best = sm; kb = k; *sgn = S(-1); }
  }
  return kb;
}
template <class S, class P>
DN_HOST_DEVICE inline void box_face_plane(const GeomPose<S>& gb, const P* h, int k, S sgn, V3<S>& n, V3<S>& p1) {
  S nl[3] = {S(0), S(0), S(0)};
  nl[k] = sgn;
  n = box_world_dir(gb, nl);
  const S hk = S(h[k]);
  p1 = V3<S>{gb.p.x + n.x * hk, gb.p.y + n.y * hk, gb.p.z + n.z * hk};
}
template <class S, class P>
DN_HOST_DEVICE int ellipsoid_box(PreContact<S>* con, P margin, const GeomPose<S>& gb, const P* h, V3<S> pos2, const S* R2,
                                 const P* size2, int hold = -1) {
  using Lt = lit_t<S>;
  S sgn;
  const int k = box_face_of(gb, h, pos2, &sgn);
  V3<S> n, p1;
  box_face_plane(gb, h, k, sgn, n, p1);
  if (hold >= 0) return plane_ellipsoid<S, P>(con, P(kHoldMargin), p1, n, pos2, R2, size2);   // the reverse: no gates
  if (plane_ellipsoid<S, P>(con, margin, p1, n, pos2, R2, size2) == 0) return 0;
  // the support point v = pos + n dist / 2, on the face?
  const S hd = con[0].dist * S(0.5);
  S lv[3];
  box_local(gb, V3<S>{con[0].pos.x + n.x * hd, con[0].pos.y + n.y * hd, con[0].pos.z + n.z * hd}, lv);
  for (int j = 0; j < 3; ++j) {
    if (j == k) continue;
    if (lv[j] > S(h[j]) + Lt(kEllBoxFaceTol) || lv[j] < S(0) - S(h[j]) - Lt(kEllBoxFaceTol)) return 0;
  }
  return 1;
}

// the forward's box broad phase: every point of geom 2 lies within its bounding radius rb of its centre (sphere r, capsule L + r,
// ellipsoid its largest semi-axis), so a centre farther than margin + rb outside the box excludes any contact (exact and
// conservative; kBoxCullSlack covers rounding). A box pair is then skipped before the narrow phase: the feet are near at most one
// or two of the boxes, and the capsule's witness search is the colliders' most expensive step.
constexpr double kBoxCullSlack = 1e-4;   // m
template <class S, class P>
DN_HOST_DEVICE inline bool box_pair_far(const GeomPose<S>& gb, const P* h, int t2, V3<S> c, const P* size2, P margin) {
  S l[3];
  box_local(gb, c, l);
  S d2 = S(0);
  for (int k = 0; k < 3; ++k) {
    const S e = l[k] - clip(l[k], -h[k], h[k]);
    d2 = d2 + e * e;
  }
  P rb = size2[0];
  if (t2 == 3) rb = size2[0] + size2[1];
  else if (t2 == kGeomEllipsoid) rb = size2[0] > size2[1] ? (size2[0] > size2[2] ? size2[0] : size2[2]) : (size2[1] > size2[2] ? size2[1] : size2[2]);
  const S thr = S(margin) + S(rb) + lit_t<S>(kBoxCullSlack);
  return d2 > thr * thr;
}

// the reverse's held recompute of a floor or self pair (collide.h's colliders): the recorded slot with no margin gate. A margin-0 self
// pair (capsule-capsule) on the stairs' leg-on-leg contacts lost its slot to a rounding difference between the forward's and the
// reverse's f32 kernels at dist ~ 0. The parallel capsule-capsule branch returns at most two of its four candidates, so the held
// slot's candidate is computed directly (MuJoCo's order); a general / parallel flip of the det test falls to the candidate.
template <class S, class P>
DN_HOST_DEVICE int collide_held(PreContact<S>* con, int t1, const GeomPose<S>& g1, const P* size1, int t2, const GeomPose<S>& g2,
                                const P* size2, int slot) {
  const P big = P(kHoldMargin);
  const V3<S> z1 = zaxis(g1.R), z2 = zaxis(g2.R);
  if (t1 == 0 && t2 == 3) {   // plane-capsule: the slot's end (0: pos2 + L axis, 1: pos2 - L axis), tangent = the axis
    const V3<S> ax = so3::scale(z2, S(size2[1]));
    const int n = plane_sphere(con, big, g1.p, z1, slot == 0 ? so3::add(g2.p, ax) : so3::sub(g2.p, ax), size2[0], slot);
    con[0].tangent = z2;
    return n;
  }
  if (t1 == 3 && t2 == 3) {
    const P r1 = size1[0], r2 = size2[0];
    const V3<S> a1 = so3::scale(z1, S(size1[1])), a2 = so3::scale(z2, S(size2[1]));
    const V3<S> dif = so3::sub(g1.p, g2.p);
    const S ma = so3::dot(a1, a1), mb = S(0) - so3::dot(a1, a2), mc = so3::dot(a2, a2);
    const S u = S(0) - so3::dot(a1, dif), v = so3::dot(a2, dif);
    const V3<S> cr = so3::cross(a1, a2);
    if (slot == 0 && so3::dot(cr, cr) > S(1e-8) * ma * mc) return capsule_capsule(con, big, g1.p, z1, r1, size1[1], g2.p, z2, r2, size2[1]);
    if (slot == 0) return sphere_sphere(con, big, so3::add(g1.p, a1), z1, r1, so3::add(g2.p, so3::scale(a2, clip((v - mb) / mc, P(-1), P(1)))), z2, r2, 0);
    if (slot == 1) return sphere_sphere(con, big, so3::sub(g1.p, a1), z1, r1, so3::add(g2.p, so3::scale(a2, clip((v + mb) / mc, P(-1), P(1)))), z2, r2, 1);
    if (slot == 2) return sphere_sphere(con, big, so3::add(g1.p, so3::scale(a1, clip((u - mb) / ma, P(-1), P(1)))), z1, r1, so3::add(g2.p, a2), z2, r2, 2);
    return sphere_sphere(con, big, so3::add(g1.p, so3::scale(a1, clip((u + mb) / ma, P(-1), P(1)))), z1, r1, so3::sub(g2.p, a2), z2, r2, 3);
  }
  if (t2 == kGeomEllipsoid) return plane_ellipsoid<S, P>(con, big, g1.p, z1, g2.p, g2.R, size2);
  return collide<S, P>(con, big, t1, g1, size1, t2, g2, size2);   // one candidate (slot 0): plane-sphere, sphere-sphere, sphere-capsule
}

// the 14x's collider dispatch: plane-ellipsoid, sphere-ellipsoid and the static boxes here, every other pair collide.h's (t1 <= t2:
// the plane or the sphere is geom 1; a box is geom 1 of its pair whatever geom 2's type); the contacts' count, or -1 on the device for
// sphere_ellipsoid's refusal. hold: the reverse's recorded slot (see kHoldMargin). The sphere-ellipsoid case is an
// object's pair (a shipped body has no sphere against an ellipsoid), so device code compiles it only in the objects build: in a
// build without objects its never-taken branch still changed how nvcc compiled the kernels that inline this dispatch (k_pre14,
// k_adj14), and under -fmad=true one float32 dot product of collide.h's capsule_capsule became a fused multiply-add, which moved
// float32 results off the previous release's bits. Host code keeps it: the CPU reference collides objects at run time, and its
// builds (-O2, no FMA) are not affected.
template <class S, class P = double>
DN_HOST_DEVICE int collide14(PreContact<S>* con, P margin, int t1, const GeomPose<S>& g1, const P* size1, int t2,
                                   const GeomPose<S>& g2, const P* size2, int hold = -1) {
#if defined(D16_X14_OBJ) || !defined(__CUDA_ARCH__)
  if (t2 == kGeomEllipsoid && t1 == kGeomSphere) return sphere_ellipsoid<S, P>(con, margin, g1.p, size1[0], g2.p, g2.R, size2);
#endif
#if D16_X14_BOXES
  if (t1 == kGeomBox) {
    if (hold < 0 && box_pair_far<S, P>(g1, size1, t2, g2.p, size2, margin)) return 0;   // (the forward's broad phase)
    if (t2 == 2) return sphere_box<S, P>(con, hold >= 0 ? P(kHoldMargin) : margin, g1, size1, g2.p, size2[0], 0);
    if (t2 == 3) return capsule_box<S, P>(con, margin, g1, size1, g2.p, zaxis(g2.R), size2[0], size2[1], hold);
    JS_DEVICE_ASSERT(t2 == kGeomEllipsoid && "collide14: a box pairs with a sphere, capsule or ellipsoid");
    return ellipsoid_box<S, P>(con, margin, g1, size1, g2.p, g2.R, size2, hold);
  }
  if (hold >= 0) return collide_held<S, P>(con, t1, g1, size1, t2, g2, size2, hold);   // the reverse: the floor / self pairs too
#else
  (void)hold;
#endif
  if (t2 == kGeomEllipsoid) {
    JS_DEVICE_ASSERT(t1 == 0 && "the 14x's ellipsoids collide with the floor or a box only (FLOOR_CONTACT_TABLE.md)");
    return plane_ellipsoid<S, P>(con, margin, g1.p, zaxis(g1.R), g2.p, g2.R, size2);
  }
  return collide<S, P>(con, margin, t1, g1, size1, t2, g2, size2);
}

}  // namespace js::soft::x14
