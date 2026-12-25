#pragma once
// The impact phase's touches, shared by the CPU reference (law14.h impact_phase) and the objects build (gpu/objx14.cuh obj_impact); host and
// device, any scalar (double, float, Dual), so the adjoint can differentiate the same arithmetic.
//
// The impact phase runs at a substep's start on the contacts staged there, each already penetrating (dist < 0, the pair's margin 0).
// Firing every approaching contact together at its penetrated geometry makes the outcome depend on where the substep boundary fell
// inside the approach: a contact the ball would reach later fires as if simultaneous, and a curved surface's normal is taken at the
// penetrated depth. So the impacts fire in rounds, in the order of their touches on one timeline shared by every object:
//   path          the state from the substep's start back to the first event along the first round's velocity, then forward
//                 through each later round's velocity: segments of constant velocity. A body contact's ball moves in the geom
//                 body's current frame, each segment undoing or replaying the body's motion as a constant twist (its origin's velocity
//                 v_x, its angular velocity w, world frame): touch_centre(c, v_c, x, v_x, w, s) = x + Rot(w s) (c - x - (v_c - v_x) s),
//                 s > 0 backward, s < 0 forward; the floor's and an object pair's spheres move with their centres' velocities
//   touch         where the contact's distance along the path's last segment crosses 0: a body contact's recollided with the ball
//                 moved there (touch_find), the floor's and a pair's in closed form (touch_floor, touch_pair); a first round searches
//                 back from the substep's start up to kTouchBound substeps, a later round forward from the last event up to the
//                 substep's start (a touch after it is the next substep's). A contact penetrating over a first round's whole search
//                 touched before it, so it is in contact at every event inside it; a later round's contact touching at the last
//                 event is in contact there (kTouchAt)
//   closing       a touch where the normal speed v_n (n from the ball to the other side) is below -impact speed
//   event         a first round's: the largest touch time tau_max of the closing contacts' crossings (0 if each closing contact is
//                 in contact over the whole search); a later round's: the smallest delay after the last event (0 if a closing
//                 contact is in contact there); one for every object
//   group         the closing contacts in contact at the event (a crossing whose lag behind it, |v_n| times the time between, is at
//                 most kTouchGap): they fire together, each at its touch's geometry (its frame, the other side's point and the
//                 ball's lever come from it: the staged geometry belongs to the pre-impulse path, and its speed at the penetrated
//                 depth is not the speed at the touch); after a round's impulse the velocity is v + dv and the next round searches on;
//                 a contact may fire again in a later round (a wedge)
//   displacement  each fired contact's impulse acted at its event, tau before the substep's start, so by then it moved the state by
//                 its share of dv times tau (law14.h impact_phase's dq)
// A contact touching at the substep's start (dist = 0, so tau = 0) gets exactly the staged geometry.
#include "collide14.h"

namespace js::soft::x14 {

// the group's tolerance on the gap at the first touch, from the staged distance's float32 error: its largest |dist_f32 - dist_f64|
// over 200,000 placements at a body's scale (a 0.11 m ball 0-25 mm into a head-sized ellipsoid 1.6 m up, and into a toe-sized
// capsule) is 9.7e-8 m (tests/touch_gap_err.cpp), and kTouchGap is ten times it; at the slowest firing speed (0.5 m/s) that is 2 us,
// far below a substep
constexpr double kTouchGap = 1.0e-6;
// a path segment's bound in substeps: a contact staged now was not staged a substep ago (it would have fired then, or been held by
// the soft solve while slower than the impact speed), and a later round's touch lies between its last event and the substep's start
constexpr double kTouchBound = 1.0;
// The impact phase's fired contacts over all of a substep's rounds: the cap (law14.h impact_phase), the objects build's record slots (gpu/objx14.cuh NFIRE)
constexpr int kImpactFire = 20;

// v rotated by the rotation vector a (Rodrigues; the series near 0 keeps it smooth for a Dual)
template <class S> DN_HOST_DEVICE void touch_rotate(const S* a, const S* v, S* out) {
  using so3::js_sqrt;
  using so3::js_sin;
  using so3::js_cos;
  const S t2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  S s, k;   // sin(t) / t, (1 - cos(t)) / t^2
  if (t2 < S(1e-8)) {   // (the next series terms are below 1e-17)
    s = S(1) - t2 / S(6);
    k = S(0.5) - t2 / S(24);
  } else {
    const S t = js_sqrt(t2);
    s = js_sin(t) / t;
    k = (S(1) - js_cos(t)) / t2;
  }
  const S c1[3] = {a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0]};
  const S c2[3] = {a[1] * c1[2] - a[2] * c1[1], a[2] * c1[0] - a[0] * c1[2], a[0] * c1[1] - a[1] * c1[0]};
  for (int i = 0; i < 3; ++i) out[i] = v[i] + s * c1[i] + k * c2[i];
}

// one path segment of the ball's centre, in the geom body's current frame: from c (its centre at the segment's end) back by tau of
// the relative motion (tau < 0: forward), vc its velocity and x, vx, w the body's origin, its velocity and angular velocity (world
// frame) over the segment
template <class S> DN_HOST_DEVICE void touch_centre(const S* c, const S* vc, const S* x, const S* vx, const S* w, S tau, S* out) {
  const S d[3] = {c[0] - x[0] - (vc[0] - vx[0]) * tau, c[1] - x[1] - (vc[1] - vx[1]) * tau, c[2] - x[2] - (vc[2] - vx[2]) * tau};
  const S a[3] = {w[0] * tau, w[1] * tau, w[2] * tau};
  S r[3];
  touch_rotate(a, d, r);
  for (int i = 0; i < 3; ++i) out[i] = x[i] + r[i];
}

// the normal approach speed at a contact (pos, normal from the ball to the body geom) of the ball (centre velocity vc) and the body
// (origin x, its velocity vx, angular velocity w): n . (v_body(pos) - vc); a sphere's spin does not move its point along n
template <class S> DN_HOST_DEVICE S touch_vn(const PreContact<S>& pc, const S* vc, const S* x, const S* vx, const S* w) {
  const S r[3] = {pc.pos.x - x[0], pc.pos.y - x[1], pc.pos.z - x[2]};
  const S vb[3] = {vx[0] + w[1] * r[2] - w[2] * r[1], vx[1] + w[2] * r[0] - w[0] * r[2], vx[2] + w[0] * r[1] - w[1] * r[0]};
  return pc.normal.x * (vb[0] - vc[0]) + pc.normal.y * (vb[1] - vc[1]) + pc.normal.z * (vb[2] - vc[2]);
}

// the ball (radius r1) against body geom (type gtype, size gsize, current pose g) with its centre at c_touch: the one contact
// (sphere-sphere, sphere-capsule, sphere-ellipsoid give one), whatever its distance; false when the ball's centre is inside an
// ellipsoid (a penetration past the radius, which sphere_ellipsoid refuses: tested first here with its own arithmetic, F(0) <= 0)
template <class S, class P> DN_HOST_DEVICE bool touch_collide(const S* c_touch, P r1, int gtype, const GeomPose<S>& g, const P* gsize,
                                                             PreContact<S>* pc) {
  if (gtype == kGeomEllipsoid) {
    const S d[3] = {c_touch[0] - g.p.x, c_touch[1] - g.p.y, c_touch[2] - g.p.z};
    S f = S(-1);
    for (int i = 0; i < 3; ++i) {
      const S q = S(gsize[i]) * (g.R[i] * d[0] + g.R[3 + i] * d[1] + g.R[6 + i] * d[2]) / S(gsize[i] * gsize[i]);
      f = f + q * q;
    }
    if (f <= S(0)) return false;
  }
  GeomPose<S> g1;
  g1.p = V3<S>{c_touch[0], c_touch[1], c_touch[2]};
  for (int k = 0; k < 9; ++k) g1.R[k] = (k % 4 == 0) ? S(1) : S(0);
  const P s1[3] = {r1, P(0), P(0)};
  PreContact<S> all[4];
  const int n = collide14<S, P>(all, P(1), kGeomSphere, g1, s1, gtype, g, gsize);   // margin 1 m: the contact even when apart
  JS_DEVICE_ASSERT(n <= 1 && "touch_collide: a ball against a body geom has one contact");
  if (n != 1) return false;
  *pc = all[0];
  return true;
}

// how a contact's touch on the path's last segment was found (touch_find, touch_floor, touch_pair). The segment runs from s = 0 (its
// end: the substep's start in a first round, the last event in a later one) to `far` (a first round: +h back; a later one: forward up to
// the substep's start, max(-h, the last event's time))
constexpr int kTouchNone = 0;      // no touch: a later round's contact not reached by the substep's start, or a touch that does not
                                   // close (v_n >= 0 there: the ball grazes it)
constexpr int kTouchFound = 1;     // the crossing at *s (s = 0: touching at the segment's end, dist 0)
constexpr int kTouchAt = 2;        // in contact at the segment's end without a crossing, *s = 0: a first round's contact penetrating
                                   // over the whole search, or a later round's contact touching at the last event
constexpr int kTouchRefused = -1;  // touch_find: the ball's centre inside the geom where the touch's geometry is needed (the segment's
                                   // end: the host asserts, the device holds the world)
constexpr int kTouchIters = 8;     // the touch search's fixed steps (bisection alone would halve a substep's bracket to 8 us)
constexpr int kTouchSamples = 4;   // the samples along the segment before the bracket, the far end the last: a chord of the ball's
                                   // path through the geom that lies between two samples, with both outside, is missed; it lasts under
                                   // a quarter of the segment, so its depth is under (|v| far / 4)^2 / (8 rho), rho the surface's
                                   // smallest radius of curvature (30 um for 10 m/s over a substep and rho 0.1 m)

// a body contact's touch: c is the ball's centre at the segment's end, vc, x, vx, w the segment's velocities. The recollided distance
// d(s) is sampled from the end outward; the first sample on the other side of 0 from the end brackets the touch nearest the end, found
// by kTouchIters steps of Newton on d (slope -v_n, which drops the path's Rot(w s): the bracket keeps the root exact, but the reverse
// takes the composed path's exact d') kept inside the bracket (bisection when Newton leaves it), from the secant's guess. Where the
// collider refuses the moved ball (sphere-ellipsoid with the ball's centre inside the ellipsoid) the point counts as penetrating:
// exact, since a centre inside the ellipsoid is a penetration deeper than the radius. pc is the contact at the touch (its normal, pos,
// dist about 0), *s the segment's s there
template <class S, class P> DN_HOST_DEVICE int touch_find(const S* c, const S* vc, P r1, int gtype, const GeomPose<S>& g, const P* gsize,
                                                         const S* x, const S* vx, const S* w, P far, PreContact<S>* pc, S* s) {
  S ct[3];
  auto at = [&](S t, PreContact<S>* p) {   // false: the collider refused the moved ball
    touch_centre(c, vc, x, vx, w, t, ct);
    return touch_collide(ct, r1, gtype, g, gsize, p);
  };
  PreContact<S> p0;
  const bool ok0 = at(S(0), &p0), back = far > P(0);
  const bool pen0 = !ok0 || p0.dist < S(0);
  *s = S(0);
  if (back && !pen0) {   // a first round's contact touching at the substep's start
    *pc = p0;
    return touch_vn(p0, vc, x, vx, w) < S(0) ? kTouchFound : kTouchNone;
  }
  if (!back && (!ok0 || !(p0.dist > S(0)))) {   // a later round's contact touching at the last event
    if (!ok0) return kTouchRefused;
    *pc = p0;
    return kTouchAt;
  }
  S lo = S(0), hi = S(0), dlo = ok0 ? p0.dist : S(0), dhi = S(0);
  bool vlo = ok0, vhi = false, found = false;
  for (int k = 1; k <= kTouchSamples && !found && far != P(0); ++k) {
    const S t = S(far) * (S(k) / S(kTouchSamples));
    PreContact<S> pk;
    const bool okk = at(t, &pk);
    if ((!okk || pk.dist < S(0)) != pen0) {
      hi = t; dhi = okk ? pk.dist : S(0); vhi = okk; found = true;
    } else {
      lo = t; dlo = okk ? pk.dist : S(0); vlo = okk;
    }
  }
  if (!found) {
    if (!back) return kTouchNone;   // a later round's contact not reached by the substep's start
    if (!ok0) return kTouchRefused;
    *pc = p0;                       // a first round's contact penetrating over the whole search
    return kTouchAt;
  }
  S t = vlo && vhi ? lo + (hi - lo) * (dlo / (dlo - dhi)) : S(0.5) * (lo + hi);   // the secant's guess
  for (int it = 0; it < kTouchIters; ++it) {
    PreContact<S> pt;
    const bool okt = at(t, &pt);
    if ((!okt || pt.dist < S(0)) == pen0) lo = t; else hi = t;
    S tn = S(0.5) * (lo + hi);
    if (okt) {
      const S vn = touch_vn(pt, vc, x, vx, w);
      if (vn < S(0)) tn = t + pt.dist / vn;                      // Newton on d (d' = -v_n)
    }
    t = (tn - lo) * (tn - hi) <= S(0) ? tn : S(0.5) * (lo + hi);   // kept inside the bracket (its edge: converged to rounding)
  }
  if (!at(t, pc)) return kTouchRefused;
  if (!(touch_vn(*pc, vc, x, vx, w) < S(0))) return kTouchNone;
  *s = t;
  return kTouchFound;
}

// the floor's touch: a sphere against the plane, its distance along the segment d(s) = d_end - v_n s (d_end its distance at the
// segment's end, v_n = n . v_c its centre's normal speed, n the plane's normal), the cases of touch_find in closed form
template <class S, class P> DN_HOST_DEVICE int touch_floor(S d_end, S vn, P far, S* s) {
  *s = S(0);
  if (far > P(0)) {
    if (!(d_end < S(0))) return vn < S(0) ? kTouchFound : kTouchNone;   // touching at the substep's start
    if (vn < S(0)) {
      const S t = d_end / vn;
      if (!(t > S(far))) { *s = t; return kTouchFound; }
    }
    return kTouchAt;
  }
  if (!(d_end > S(0))) return kTouchAt;
  if (vn < S(0) && far != P(0)) {
    const S t = d_end / vn;
    if (!(t < S(far))) { *s = t; return kTouchFound; }
  }
  return kTouchNone;
}

// an object pair's touch: two spheres, radii summing to rs, their centres' difference dc = c_b - c_a at the segment's end and its
// velocity dv = v_b - v_a, d(s) = |dc - dv s| - rs: the root of |dc - dv s|^2 = rs^2 nearest the end on the searched side (the stable
// quadratic), the cases of touch_find in closed form. n: the normal at the touch (or at the end), from a to b
template <class S, class P> DN_HOST_DEVICE int touch_pair(const S* dc, const S* dv, P rs, P far, S* s, S* n) {
  using so3::js_sqrt;
  auto normal_at = [&](S t) {
    S u[3] = {dc[0] - dv[0] * t, dc[1] - dv[1] * t, dc[2] - dv[2] * t};
    const S l = js_sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    for (int k = 0; k < 3; ++k) n[k] = u[k] / l;
  };
  const S a = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2], b = dc[0] * dv[0] + dc[1] * dv[1] + dc[2] * dv[2];
  const S c0 = dc[0] * dc[0] + dc[1] * dc[1] + dc[2] * dc[2] - S(rs) * S(rs);
  *s = S(0);
  if (far > P(0)) {
    if (!(c0 < S(0))) {   // touching at the substep's start
      normal_at(S(0));
      return n[0] * dv[0] + n[1] * dv[1] + n[2] * dv[2] < S(0) ? kTouchFound : kTouchNone;
    }
    if (a > S(0)) {
      const S sq = js_sqrt(b * b - a * c0);
      const S t = b > S(0) ? (b + sq) / a : c0 / (b - sq);   // the positive root
      if (!(t > S(far))) { *s = t; normal_at(t); return kTouchFound; }
    }
    normal_at(S(0));
    return kTouchAt;
  }
  if (!(c0 > S(0))) { normal_at(S(0)); return kTouchAt; }
  if (far != P(0) && b < S(0) && a > S(0)) {
    const S disc = b * b - a * c0;
    if (!(disc < S(0))) {
      const S t = c0 / (b - js_sqrt(disc));   // the root nearest the last event (both negative)
      if (!(t < S(far))) { *s = t; normal_at(t); return kTouchFound; }
    }
  }
  return kTouchNone;
}

}  // namespace js::soft::x14
