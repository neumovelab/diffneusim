#pragma once
// D16: the explicitly rounded forward kinematics of one body, shared by kernel P (L1) and the adjoint's replay
// (adj_fk_pullback): both call THESE functions, so the replay reproduces the forward's poses bit for bit. Every
// operation is an IEEE intrinsic that is never contracted (__fmul_rn / __dmul_rn, __fadd_rn / __dadd_rn, __fmaf_rn / __fma_rn),
// so the bits do not depend on the calling kernel, its register pressure or -fmad; sincos and the IEEE sqrt / division are
// the architecture's and deterministic on one GPU (NablaEngine source.py's note on its _rn forms, which these follow).
// Templated on the scalar (float: production; double: the f64 build that gates correctness against core/soft/kin.h).
// Model-independent.
//
// Portions translated from NablaEngine (https://github.com/sailab-ai/NablaEngine at 70d0c8c6c5b6a8d8978d542c4c76f755cca0b820,
// src/nablaengine/g1_engine/source.py): the RMUL / RADD / RSUB / RFMA / RFMS forms and the expressions of qmul_rn and qrot_rn,
// and the hinge rotation split off the pose chain (its fwd_hinge_rot). Copyright 2026 The NablaEngine Authors, Licensed under
// the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// The frame update and the normalization restate MuJoCo 3.16.0's mj_kinematics and mju_normalize4. Copyright 2021 DeepMind
// Technologies Limited, Licensed under the Apache License, Version 2.0.
// Changes by this project: templated on the scalar (float and double overloads), rn_rsqrt, and the G1 frame update as
// fk_free_rn / fk_child_rn / fk_child_ha_rn / hinge_quat_rn. See core/soft/NOTICE.md.

namespace d16 {

__device__ __forceinline__ float rn_mul(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ double rn_mul(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ float rn_add(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double rn_add(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ float rn_sub(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ double rn_sub(double a, double b) { return __dsub_rn(a, b); }
__device__ __forceinline__ float rn_fma(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ double rn_fma(double a, double b, double c) { return __fma_rn(a, b, c); }
__device__ __forceinline__ float rn_sqrt(float a) { return __fsqrt_rn(a); }
__device__ __forceinline__ double rn_sqrt(double a) { return __dsqrt_rn(a); }
__device__ __forceinline__ float rn_div(float a, float b) { return __fdiv_rn(a, b); }
__device__ __forceinline__ double rn_div(double a, double b) { return __ddiv_rn(a, b); }
// 1 / sqrt(x) for x > 0. f32: the hardware rsqrt (MUFU, deterministic on one GPU) and one Newton step with explicit
// roundings, about full float precision (NablaEngine's pivot form); f64: IEEE sqrt and division (the f64 build gates
// correctness, not speed)
__device__ __forceinline__ float rn_rsqrt(float x) {
  const float r = rsqrtf(x);
  return __fmul_rn(r, __fmaf_rn(-__fmul_rn(__fmul_rn(0.5f, x), r), r, 1.5f));
}
__device__ __forceinline__ double rn_rsqrt(double x) { return __ddiv_rn(1.0, __dsqrt_rn(x)); }
__device__ __forceinline__ void rn_sincos(float x, float* s, float* c) { sincosf(x, s, c); }
__device__ __forceinline__ void rn_sincos(double x, double* s, double* c) { sincos(x, s, c); }

#define RMUL(a, b) ::d16::rn_mul((a), (b))
#define RADD(a, b) ::d16::rn_add((a), (b))
#define RSUB(a, b) ::d16::rn_sub((a), (b))
#define RFMA(a, b, c) ::d16::rn_fma((a), (b), (c))     // a b + c, one rounding
#define RFMS(a, b, c) ::d16::rn_fma(-(a), (b), (c))    // c - a b, one rounding

template <class T> __device__ __forceinline__ void qmul_rn(const T* a, const T* b, T* o) {   // mju_mulQuat
  const T w = RFMS(a[3], b[3], RFMS(a[2], b[2], RFMA(a[0], b[0], -RMUL(a[1], b[1]))));
  const T x = RFMS(a[3], b[2], RFMA(a[2], b[3], RFMA(a[0], b[1], RMUL(a[1], b[0]))));
  const T y = RFMA(a[3], b[1], RFMA(a[2], b[0], RFMA(a[0], b[2], -RMUL(a[1], b[3]))));
  const T z = RFMA(a[3], b[0], RFMS(a[2], b[1], RFMA(a[0], b[3], RMUL(a[1], b[2]))));
  o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}
template <class T> __device__ __forceinline__ void qrot_rn(const T* q, const T* v, T* o) {   // q v q^-1
  const T tx = RMUL(T(2), RFMA(q[2], v[2], -RMUL(q[3], v[1])));
  const T ty = RMUL(T(2), RFMA(q[3], v[0], -RMUL(q[1], v[2])));
  const T tz = RMUL(T(2), RFMA(q[1], v[1], -RMUL(q[2], v[0])));
  o[0] = RFMS(q[3], ty, RFMA(q[2], tz, RFMA(q[0], tx, v[0])));
  o[1] = RFMS(q[1], tz, RFMA(q[3], tx, RFMA(q[0], ty, v[1])));
  o[2] = RFMS(q[2], tx, RFMA(q[1], ty, RFMA(q[0], tz, v[2])));
}
template <class T> __device__ __forceinline__ void normalize4_rn(T* q) {   // mju_normalize4 (|n - 1| > MINVAL whenever n != 1)
  const T n2 = RFMA(q[3], q[3], RFMA(q[2], q[2], RFMA(q[0], q[0], RMUL(q[1], q[1]))));
  if (n2 == T(1)) return;
  const T inv = rn_rsqrt(n2);
  for (int k = 0; k < 4; ++k) q[k] = RMUL(q[k], inv);
}
// the free root: frame from qpos[0..6] (position, then the quaternion wxyz, normalized as mju_normalize4)
template <class T> __device__ __forceinline__ void fk_free_rn(const T* qpos7, T* X, T* Q) {
  for (int k = 0; k < 3; ++k) X[k] = qpos7[k];
  for (int k = 0; k < 4; ++k) Q[k] = qpos7[3 + k];
  normalize4_rn(Q);
}
// a hinge's local rotation: axisangle(ax, ang) as the quaternion (cos(ang / 2), sin(ang / 2) ax)
template <class T> __device__ __forceinline__ void hinge_quat_rn(T ang, const T* ax, T* ha) {
  T sh, ch;
  rn_sincos(RMUL(T(0.5), ang), &sh, &ch);
  ha[0] = ch; ha[1] = RMUL(sh, ax[0]); ha[2] = RMUL(sh, ax[1]); ha[3] = RMUL(sh, ax[2]);
}
// a child of a body with pose (Xp, Qp), its hinge quaternion ha precomputed (hinge_quat_rn; ignored when hinge is false):
// X = Xp + Qp pb; Q = normalize(Qp qb [ha if hinge]). Kernel P computes ha before its level loop, off the pose chain.
template <class T>
__device__ __forceinline__ void fk_child_ha_rn(const T* Xp, const T* Qp, const T* pb, const T* qb, bool hinge, const T* ha,
                                               T* X, T* Q) {
  T t[3], q0[4];
  qrot_rn(Qp, pb, t);
  for (int k = 0; k < 3; ++k) X[k] = RADD(Xp[k], t[k]);
  qmul_rn(Qp, qb, q0);
  if (hinge) {
    qmul_rn(q0, ha, Q);
  } else {
    for (int k = 0; k < 4; ++k) Q[k] = q0[k];
  }
  normalize4_rn(Q);
}
// a child of a body with pose (Xp, Qp): X = Xp + Qp pb; Q = normalize(Qp qb [axisangle(ax, ang) if hinge]); a hinge sits at
// the body origin (mj_kinematics with jnt_pos 0); a body without a joint takes hinge = false. The same operations as
// hinge_quat_rn then fk_child_ha_rn (bit-identical: the replay calls this form)
template <class T>
__device__ __forceinline__ void fk_child_rn(const T* Xp, const T* Qp, const T* pb, const T* qb, bool hinge, T ang, const T* ax,
                                            T* X, T* Q) {
  T ha[4] = {T(1), T(0), T(0), T(0)};
  if (hinge) hinge_quat_rn(ang, ax, ha);
  fk_child_ha_rn(Xp, Qp, pb, qb, hinge, ha, X, Q);
}
}  // namespace d16
