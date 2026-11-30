#pragma once
// SO(3) / unit-quaternion tangent algebra (Phase 1).
//
// Conventions (pinned; everything downstream — FK, free-body integration, the
// IFT adjoint — builds on these, and they match the mujoco-son f64 oracle so
// parity is well-defined):
//   * Quaternion: Hamilton convention, scalar-first layout [w, x, y, z], unit
//     norm = rotation. (MuJoCo/mujoco-son use scalar-first Hamilton.)
//   * Tangent: rotation-vector phi in R^3 (axis * angle). exp: R^3 -> quat,
//     log: quat -> R^3.
//   * Right Jacobian J_r(phi): exp(phi + d) ~= exp(phi) (x) exp(J_r(phi) d)
//     for small d. Used by the adjoint (Phase 3) to map tangent perturbations.
//
// Pure precision-agnostic primitives templated on the scalar S: a component
// instantiates them at its PrecisionTraits<C>::Scalar (the precision *policy*
// stays in component_scalars.h; these are just math). Same source compiles for
// the CPU f64 oracle and CUDA (DN_HOST_DEVICE).
//
// Small-angle error budget (dev-rules §3): below kSmallAngle the 1/theta and
// 1/theta^2 forms are replaced by their leading Taylor terms. The threshold is
// set so the dropped O(theta^2) correction is below f32 round-off; truncation
// error at the switch is O(theta^2) ~ 1e-12 (f32) / negligible (f64).
#include <cmath>

#include "diffneusim/macros.h"

namespace js::so3 {

template <class S> struct Vec3 { S x, y, z; };
template <class S> struct Quat { S w, x, y, z; };  // scalar-first Hamilton
template <class S> struct Mat3 { S m[9]; };        // row-major

// theta below which small-angle Taylor forms are used (rotation-vector norm).
template <class S> DN_HOST_DEVICE constexpr S kSmallAngle() { return S(1e-7); }  // default (f64-grade; e.g. Dual)
template <> DN_HOST_DEVICE constexpr float  kSmallAngle<float>()  { return 1e-4f; }
template <> DN_HOST_DEVICE constexpr double kSmallAngle<double>() { return 1e-7; }

// sqrt/sin/cos/atan2 that resolve to the right precision on host and device.
// Declared before the vec3/quat templates that use them (built-in scalar args
// give no ADL, so they must be visible at template definition).
DN_HOST_DEVICE inline float  js_sqrt(float x)  { return sqrtf(x); }
DN_HOST_DEVICE inline double js_sqrt(double x) { return sqrt(x); }
DN_HOST_DEVICE inline float  js_sin(float x)   { return sinf(x); }
DN_HOST_DEVICE inline double js_sin(double x)  { return sin(x); }
DN_HOST_DEVICE inline float  js_cos(float x)   { return cosf(x); }
DN_HOST_DEVICE inline double js_cos(double x)  { return cos(x); }
DN_HOST_DEVICE inline float  js_atan2(float y, float x)   { return atan2f(y, x); }
DN_HOST_DEVICE inline double js_atan2(double y, double x) { return atan2(y, x); }
DN_HOST_DEVICE inline float  js_acos(float x)  { return acosf(x); }
DN_HOST_DEVICE inline double js_acos(double x) { return acos(x); }
DN_HOST_DEVICE inline float  js_exp(float x)   { return expf(x); }
DN_HOST_DEVICE inline double js_exp(double x)  { return exp(x); }
DN_HOST_DEVICE inline float  js_log(float x)   { return logf(x); }
DN_HOST_DEVICE inline double js_log(double x)  { return log(x); }

// --- vec3 ---------------------------------------------------------------
template <class S> DN_HOST_DEVICE Vec3<S> add(Vec3<S> a, Vec3<S> b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
template <class S> DN_HOST_DEVICE Vec3<S> sub(Vec3<S> a, Vec3<S> b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
template <class S> DN_HOST_DEVICE Vec3<S> scale(Vec3<S> a, S s)     { return {a.x*s, a.y*s, a.z*s}; }
template <class S> DN_HOST_DEVICE S       dot(Vec3<S> a, Vec3<S> b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
template <class S> DN_HOST_DEVICE Vec3<S> cross(Vec3<S> a, Vec3<S> b) {
  return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
template <class S> DN_HOST_DEVICE S norm(Vec3<S> a) { return js_sqrt(dot(a, a)); }

// --- quaternion ---------------------------------------------------------
template <class S> DN_HOST_DEVICE Quat<S> quat_mul(Quat<S> a, Quat<S> b) {
  return {a.w*b.w - a.x*b.x - a.y*b.y - a.z*b.z,
          a.w*b.x + a.x*b.w + a.y*b.z - a.z*b.y,
          a.w*b.y - a.x*b.z + a.y*b.w + a.z*b.x,
          a.w*b.z + a.x*b.y - a.y*b.x + a.z*b.w};
}
template <class S> DN_HOST_DEVICE Quat<S> quat_conj(Quat<S> q) { return {q.w, -q.x, -q.y, -q.z}; }

template <class S> DN_HOST_DEVICE Quat<S> quat_normalize(Quat<S> q) {
  S n = js_sqrt(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z);
  S inv = S(1) / n;
  return {q.w*inv, q.x*inv, q.y*inv, q.z*inv};
}

// Rotate v by q: v' = q (x) [0,v] (x) q*  (Rodrigues form, no matrix).
template <class S> DN_HOST_DEVICE Vec3<S> quat_rotate(Quat<S> q, Vec3<S> v) {
  Vec3<S> u{q.x, q.y, q.z};
  Vec3<S> t = scale(cross(u, v), S(2));
  return add(add(v, scale(t, q.w)), cross(u, t));
}

// --- exp / log ----------------------------------------------------------
// exp: rotation vector phi (axis*angle) -> unit quaternion.
template <class S> DN_HOST_DEVICE Quat<S> exp_map(Vec3<S> phi) {
  S theta = norm(phi);
  S half = theta * S(0.5);
  S w = js_cos(half);
  // sin(theta/2)/theta = (1/2) * sinc(theta/2); smooth at 0.
  S k;
  if (theta < kSmallAngle<S>()) {
    // (1/2)(1 - (theta/2)^2/6 + ...) ; leading term dominates below threshold.
    k = S(0.5) - theta*theta * S(1.0/48.0);
  } else {
    k = js_sin(half) / theta;
  }
  return {w, phi.x*k, phi.y*k, phi.z*k};
}

// log: unit quaternion -> rotation vector phi. Returns the shortest rotation
// (canonicalizes to w >= 0).
template <class S> DN_HOST_DEVICE Vec3<S> log_map(Quat<S> q) {
  if (q.w < S(0)) { q.w = -q.w; q.x = -q.x; q.y = -q.y; q.z = -q.z; }
  Vec3<S> v{q.x, q.y, q.z};
  S nv = norm(v);
  S theta = S(2) * js_atan2(nv, q.w);
  S k;  // phi = k * v, where k = theta / nv
  if (nv < kSmallAngle<S>()) {
    // theta/nv -> 2/w as nv->0 (atan2(nv,w) ~ nv/w); w ~ 1 here.
    k = S(2) / q.w;
  } else {
    k = theta / nv;
  }
  return {v.x*k, v.y*k, v.z*k};
}

// --- right Jacobian -----------------------------------------------------
// J_r(phi) = I - a [phi]x + b [phi]x^2,  a=(1-cos t)/t^2, b=(t-sin t)/t^3.
// Satisfies exp(phi + d) ~= exp(phi) (x) exp(J_r(phi) d) for small d.
template <class S> DN_HOST_DEVICE Mat3<S> right_jacobian(Vec3<S> phi) {
  S t2 = dot(phi, phi);
  S t = js_sqrt(t2);
  S a, b;
  if (t < kSmallAngle<S>()) {
    a = S(0.5) - t2 * S(1.0/24.0);          // (1-cos t)/t^2
    b = S(1.0/6.0) - t2 * S(1.0/120.0);     // (t-sin t)/t^3
  } else {
    a = (S(1) - js_cos(t)) / t2;
    b = (t - js_sin(t)) / (t2 * t);
  }
  // [phi]x
  const S x = phi.x, y = phi.y, z = phi.z;
  // [phi]x^2 = phi phi^T - t2 I
  Mat3<S> J;
  // I
  J.m[0]=1; J.m[1]=0; J.m[2]=0;
  J.m[3]=0; J.m[4]=1; J.m[5]=0;
  J.m[6]=0; J.m[7]=0; J.m[8]=1;
  // - a [phi]x   ([phi]x = [[0,-z,y],[z,0,-x],[-y,x,0]])
  J.m[1] -= a*(-z); J.m[2] -= a*( y);
  J.m[3] -= a*( z); J.m[5] -= a*(-x);
  J.m[6] -= a*(-y); J.m[7] -= a*( x);
  // + b [phi]x^2 = b (phi phi^T - t2 I)
  J.m[0] += b*(x*x - t2); J.m[1] += b*(x*y);      J.m[2] += b*(x*z);
  J.m[3] += b*(y*x);      J.m[4] += b*(y*y - t2); J.m[5] += b*(y*z);
  J.m[6] += b*(z*x);      J.m[7] += b*(z*y);      J.m[8] += b*(z*z - t2);
  return J;
}

// --- Mat3 (row-major) ops ----------------------------------------------
template <class S> DN_HOST_DEVICE Mat3<S> identity3() {
  return {{S(1),0,0, 0,S(1),0, 0,0,S(1)}};
}
template <class S> DN_HOST_DEVICE Vec3<S> mat_vec(const Mat3<S>& A, Vec3<S> v) {
  return {A.m[0]*v.x + A.m[1]*v.y + A.m[2]*v.z,
          A.m[3]*v.x + A.m[4]*v.y + A.m[5]*v.z,
          A.m[6]*v.x + A.m[7]*v.y + A.m[8]*v.z};
}
template <class S> DN_HOST_DEVICE Mat3<S> transpose(const Mat3<S>& A) {
  return {{A.m[0],A.m[3],A.m[6], A.m[1],A.m[4],A.m[7], A.m[2],A.m[5],A.m[8]}};
}
template <class S> DN_HOST_DEVICE Mat3<S> mat_mul(const Mat3<S>& A, const Mat3<S>& B) {
  Mat3<S> C;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      C.m[3*i+j] = A.m[3*i]*B.m[j] + A.m[3*i+1]*B.m[3+j] + A.m[3*i+2]*B.m[6+j];
  return C;
}
// Rotation matrix from a unit quaternion (body->world).
template <class S> DN_HOST_DEVICE Mat3<S> quat_to_mat(Quat<S> q) {
  S w=q.w,x=q.x,y=q.y,z=q.z;
  return {{ S(1)-2*(y*y+z*z), 2*(x*y-z*w),     2*(x*z+y*w),
            2*(x*y+z*w),      S(1)-2*(x*x+z*z), 2*(y*z-x*w),
            2*(x*z-y*w),      2*(y*z+x*w),      S(1)-2*(x*x+y*y) }};
}

}  // namespace js::so3
