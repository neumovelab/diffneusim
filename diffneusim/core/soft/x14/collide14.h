#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, float), restricted to an ellipsoid against a plane. See core/soft/NOTICE.md.
// D16 14x (2026-11-03; tools/d16_14x/FLOOR_CONTACT_TABLE.md decision C): MuJoCo's plane-ellipsoid collision, for
// MuscleMimic's 19 floor-contact ellipsoids. MuJoCo 3.16.0 collides a plane with an ellipsoid through mjc_PlaneConvex
// (engine_collision_driver.c:50's table; engine_collision_convex.c:1091-1120): the ellipsoid's support point v along the plane's
// -normal (mjc_ellipsoidSupport :262-294), dist = normal . (v - plane pos), one contact (a geom without mesh data) at
// v - dist / 2 normal with the plane's normal and a zero tangent. The CCD object is initialized with margin 0 there.
// collide14 dispatches it and leaves every other type pair to collide.h's collide (the G1's colliders, unchanged), so the G1
// build does not see this file.
#include "../collide.h"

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

// the 14x's collider dispatch: plane-ellipsoid here, every other pair collide.h's (t1 <= t2: the plane is geom 1)
template <class S, class P = double>
DN_HOST_DEVICE int collide14(PreContact<S>* con, P margin, int t1, const GeomPose<S>& g1, const P* size1, int t2,
                                   const GeomPose<S>& g2, const P* size2) {
  if (t2 == kGeomEllipsoid) {
    JS_DEVICE_ASSERT(t1 == 0 && "the 14x's ellipsoids collide with the floor only (FLOOR_CONTACT_TABLE.md)");
    return plane_ellipsoid<S, P>(con, margin, g1.p, zaxis(g1.R), g2.p, g2.R, size2);
  }
  return collide<S, P>(con, margin, t1, g1, size1, t2, g2, size2);
}

}  // namespace js::soft::x14
