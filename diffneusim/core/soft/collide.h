#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, Dual, float), restructured for the G1 soft law and the GPU path. See core/soft/NOTICE.md.
// D16 C1 (2026-11-02): MuJoCo 3.16.0's primitive colliders for the G1's geoms (plane, sphere, capsule) and
// mju_makeFrame, transcribed from engine_collision_primitive.c and engine_util_spatial.c at tag 3.16.0
// (docs-dev/engine-model/20261102_d16_engine_redesign/LAW_SPEC_MUJOCO316.md, "Primitive colliders"). Templated on the
// scalar S (double, or js::diff::Dual for C2's IFT JVP: the branches and clips dispatch on the value, as MuJoCo's).
// Conventions (MuJoCo's): dist < 0 is penetration; the normal points from geom 1 to geom 2; pos is the midpoint between the
// two surfaces along the normal; a geom's rotation is row-major R (world = R local), its local z axis (R[2], R[5], R[8]).
#include "diffneusim/macros.h"
#include "../math/so3.h"
#include "impedance.h"

namespace js::soft {

template <class S> using V3 = so3::Vec3<S>;

// a geom's world placement: position and row-major rotation
template <class S> struct GeomPose {
  V3<S> p;
  S R[9];
};

// one contact before its frame: MuJoCo's mjPreContact (dist, pos, normal, tangent), plus the collider's slot (which of the
// pair's contacts: plane-capsule end 0 / 1, the parallel capsule-capsule candidate 0-3)
template <class S> struct PreContact {
  S dist;
  V3<S> pos, normal, tangent;
  int slot;
};

template <class S> DN_HOST_DEVICE V3<S> zaxis(const S* R) { return V3<S>{R[2], R[5], R[8]}; }
template <class S, class P = double> DN_HOST_DEVICE S clip(S x, P lo, P hi) { return x < lo ? S(lo) : (x > hi ? S(hi) : x); }

// mju_normalize3 (engine_util_blas.c:113-128): v / |v|, or (1, 0, 0) when |v| < mjMINVAL; returns |v|
template <class S> DN_HOST_DEVICE S normalize3(V3<S>& v) {
  using so3::js_sqrt;
  const S n = js_sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
  if (n < lit_t<S>(kMinVal)) {
    v = V3<S>{S(1), S(0), S(0)};
  } else {
    const S inv = S(1) / n;
    v = V3<S>{v.x * inv, v.y * inv, v.z * inv};
  }
  return n;
}

// mjraw_SphereSphere (:262-295)
template <class S, class P = double>
DN_HOST_DEVICE int sphere_sphere(PreContact<S>* con, P margin, V3<S> pos1, V3<S> z1, P r1, V3<S> pos2,
                                       V3<S> z2, P r2, int slot) {
  const V3<S> dif = so3::sub(pos1, pos2);
  const S cdist_sqr = so3::dot(dif, dif);
  const P min_dist = margin + r1 + r2;
  if (cdist_sqr > min_dist * min_dist) return 0;
  using so3::js_sqrt;
  con->dist = js_sqrt(cdist_sqr) - S(r1) - S(r2);
  V3<S> n = so3::sub(pos2, pos1);
  const S len = normalize3(n);
  if (len < P(kMinVal)) {   // the same centres: the normal from the cross product of the z axes, (1, 0, 0) when parallel
    n = so3::cross(z1, z2);
    normalize3(n);
  }
  con->normal = n;
  con->pos = so3::add(pos1, so3::scale(n, S(r1) + con->dist / S(2)));
  con->tangent = V3<S>{S(0), S(0), S(0)};
  con->slot = slot;
  return 1;
}

// mjraw_PlaneSphere (:28-49): plane (pos1, z1), sphere (pos2, r)
template <class S, class P = double>
DN_HOST_DEVICE int plane_sphere(PreContact<S>* con, P margin, V3<S> pos1, V3<S> z1, V3<S> pos2, P r, int slot) {
  const V3<S> n = z1;
  const S cdist = so3::dot(so3::sub(pos2, pos1), n);
  if (cdist > margin + r) return 0;
  con->dist = cdist - S(r);
  con->normal = n;
  con->pos = so3::add(pos2, so3::scale(n, S(0) - con->dist / S(2) - S(r)));
  con->tangent = V3<S>{S(0), S(0), S(0)};
  con->slot = slot;
  return 1;
}

// plane-capsule (:66-97): each end as plane-sphere, A = pos2 + L axis first, then B = pos2 - L axis; tangent = the axis
template <class S, class P = double>
DN_HOST_DEVICE int plane_capsule(PreContact<S>* con, P margin, V3<S> pos1, V3<S> z1, V3<S> pos2, V3<S> z2, P r,
                                       P L) {
  const V3<S> axis = z2;
  int n = plane_sphere(con, margin, pos1, z1, so3::add(pos2, so3::scale(axis, S(L))), r, 0);
  if (n) con[0].tangent = axis;
  const int m = plane_sphere(con + n, margin, pos1, z1, so3::sub(pos2, so3::scale(axis, S(L))), r, 1);
  if (m) con[n].tangent = axis;
  return n + m;
}

// mjraw_SphereCapsule (:313-328): sphere (pos1, z1, r1), capsule (pos2, z2, r2, L2)
template <class S, class P = double>
DN_HOST_DEVICE int sphere_capsule(PreContact<S>* con, P margin, V3<S> pos1, V3<S> z1, P r1, V3<S> pos2, V3<S> z2,
                                        P r2, P L2) {
  const V3<S> axis = z2;
  const S x = clip(so3::dot(axis, so3::sub(pos1, pos2)), -L2, L2);
  return sphere_sphere(con, margin, pos1, z1, r1, so3::add(pos2, so3::scale(axis, x)), z2, r2, 0);
}

// mjraw_CapsuleCapsule (:425-514)
template <class S, class P = double>
DN_HOST_DEVICE int capsule_capsule(PreContact<S>* con, P margin, V3<S> pos1, V3<S> z1, P r1, P L1, V3<S> pos2,
                                         V3<S> z2, P r2, P L2) {
  const V3<S> a1 = so3::scale(z1, S(L1)), a2 = so3::scale(z2, S(L2));
  const V3<S> dif = so3::sub(pos1, pos2);
  const S ma = so3::dot(a1, a1), mb = S(0) - so3::dot(a1, a2), mc = so3::dot(a2, a2);
  const S u = S(0) - so3::dot(a1, dif), v = so3::dot(a2, dif);
  const V3<S> cr = so3::cross(a1, a2);
  const S det = so3::dot(cr, cr);
  if (det > S(1e-8) * ma * mc) {   // general (sin^2 > 1e-8)
    const V3<S> cross_dif = so3::cross(a2, dif);
    S x1 = clip(so3::dot(cr, cross_dif) / det, P(-1), P(1));
    S x2 = (v - mb * x1) / mc;
    if (x2 > P(1) || x2 < P(-1)) {
      x2 = clip(x2, P(-1), P(1));
      x1 = clip((u - mb * x2) / ma, P(-1), P(1));
    }
    return sphere_sphere(con, margin, so3::add(pos1, so3::scale(a1, x1)), z1, r1, so3::add(pos2, so3::scale(a2, x2)), z2,
                         r2, 0);
  }
  // parallel axes: the four end candidates in MuJoCo's order, at most two contacts
  int n1 = sphere_sphere(con, margin, so3::add(pos1, a1), z1, r1,
                         so3::add(pos2, so3::scale(a2, clip((v - mb) / mc, P(-1), P(1)))), z2, r2, 0);
  int n2 = sphere_sphere(con + n1, margin, so3::sub(pos1, a1), z1, r1,
                         so3::add(pos2, so3::scale(a2, clip((v + mb) / mc, P(-1), P(1)))), z2, r2, 1);
  if (n1 + n2 >= 2) return n1 + n2;
  int n3 = sphere_sphere(con + n1 + n2, margin, so3::add(pos1, so3::scale(a1, clip((u - mb) / ma, P(-1), P(1)))), z1, r1,
                         so3::add(pos2, a2), z2, r2, 2);
  if (n1 + n2 + n3 >= 2) return n1 + n2 + n3;
  int n4 = sphere_sphere(con + n1 + n2 + n3, margin, so3::add(pos1, so3::scale(a1, clip((u + mb) / ma, P(-1), P(1)))), z1,
                         r1, so3::sub(pos2, a2), z2, r2, 3);
  return n1 + n2 + n3 + n4;
}

// mju_makeFrame (engine_util_spatial.c:511-537): rows (normal, t1, t2) from the normal and an optional tangent hint
template <class S> DN_HOST_DEVICE void make_frame(V3<S> normal, V3<S> tangent, V3<S>* frame) {
  using L = lit_t<S>;
  V3<S> x = normal;
  const S nx = normalize3(x);
  JS_DEVICE_ASSERT(!(nx < L(0.5)) && "mju_makeFrame: the normal is not a unit-ish vector");   // data-dependent: gate builds
  V3<S> y = tangent;
  if (so3::dot(y, y) < L(0.25)) y = (x.y > L(-0.5) && x.y < L(0.5)) ? V3<S>{S(0), S(1), S(0)} : V3<S>{S(0), S(0), S(1)};
  y = so3::sub(y, so3::scale(x, so3::dot(x, y)));
  normalize3(y);
  frame[0] = x;
  frame[1] = y;
  frame[2] = so3::cross(x, y);
}

// the collider for a pair of geom types (t1 <= t2 after pushGeomGeom): 0 plane, 2 sphere, 3 capsule. size = MuJoCo's
// geom_size (radius, half length). Returns the number of PreContacts written (at most 2). The G1 law's colliders read a
// geom's rotation only through its local z axis (the plane's normal, the capsule's axis, the coincident-centre fallback), so
// they take (position, z axis); a collider that needs the whole rotation (a box) changes this signature, and with it L2's
// shared geom poses (core/soft/gpu/l2v2.cuh keeps the z axis only: the k_pre residency step, 2026-11-02).
// the geom-type pairs collide() handles; the GPU table builders require it of every pair on the host (no device assert)
DN_HOST_DEVICE constexpr bool collide_handles(int t1, int t2) {
  return (t1 == 0 && (t2 == 2 || t2 == 3)) || (t1 == 2 && (t2 == 2 || t2 == 3)) || (t1 == 3 && t2 == 3);
}
template <class S, class P = double>
DN_HOST_DEVICE int collide(PreContact<S>* con, P margin, int t1, V3<S> p1, V3<S> z1, const P* size1, int t2, V3<S> p2,
                                 V3<S> z2, const P* size2) {
  if (t1 == 0 && t2 == 2) return plane_sphere(con, margin, p1, z1, p2, size2[0], 0);
  if (t1 == 0 && t2 == 3) return plane_capsule(con, margin, p1, z1, p2, z2, size2[0], size2[1]);
  if (t1 == 2 && t2 == 2) return sphere_sphere(con, margin, p1, z1, size1[0], p2, z2, size2[0], 0);
  if (t1 == 2 && t2 == 3) return sphere_capsule(con, margin, p1, z1, size1[0], p2, z2, size2[0], size2[1]);
  if (t1 == 3 && t2 == 3) return capsule_capsule(con, margin, p1, z1, size1[0], size1[1], p2, z2, size2[0], size2[1]);
  JS_DEVICE_ASSERT(false && "collide: a geom-type pair the G1 law does not handle");   // the host builders check collide_handles
  return 0;
}
template <class S, class P = double>
DN_HOST_DEVICE int collide(PreContact<S>* con, P margin, int t1, const GeomPose<S>& g1, const P* size1, int t2,
                                 const GeomPose<S>& g2, const P* size2) {
  return collide(con, margin, t1, g1.p, zaxis(g1.R), size1, t2, g2.p, zaxis(g2.R), size2);
}

}  // namespace js::soft
