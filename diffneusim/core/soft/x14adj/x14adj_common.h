#pragma once
// D16 14x adjoint (engine C, 2026-11-03; tools/d16_x14adj/PLAN.md): shared helpers for the host and the device builds of the
// same code. The model header (namespace D16_X14_NS, tools/d16_14x/gen14.py) must be included first: its tables are read as
// k* on the host and c* on the device (X14T), the values from the value pointer V (kValues' layout, the O_* offsets).
// Lanes: X14_FOR(i, n) runs i = lane, lane + 32, ... on the device and every i in order on the host; X14_SYNC() separates two
// phases (a __syncwarp on the device). Every phase writes only what its own i owns, so the host's serial order and the
// device's lanes give the same values.
#include <cassert>   // JS_DEVICE_ASSERT is assert() outside the device pass
#include <cmath>

#include "diffneusim/macros.h"

#ifndef D16_X14_NS
#error "include the generated 14x model header and define D16_X14_NS before the x14adj headers"
#endif

// D16_IDX_T (11-08; up/PREREG_X14ADJ5.md): the contact indices' element type, int by default; short under D16_X14_ADJ5 (the 14x's k_adj14 at 5 per SM)
#if defined(D16_X14_ADJ5)
#define D16_IDX_T short
#else
#define D16_IDX_T int
#endif
namespace d16::x14adj {
namespace MD = D16_X14_NS;
using MD::NB; using MD::NQ; using MD::NV; using MD::NE; using MD::NLEV;

#if defined(__CUDA_ARCH__)
#define X14T(name) MD::c##name
#define X14_FOR(i, n) for (int i = lane; i < (n); i += 32)
#define X14_SYNC() __syncwarp()
#else
#define X14T(name) MD::k##name
#define X14_FOR(i, n) for (int i = 0; i < (n); ++i)
#define X14_SYNC() do { } while (0)
#endif

// X14ADJ_PROF (default off; a separately named build): lane 0 adds clock64 deltas per phase into prof[k] (k: 0 kinematics + the
// solve, 1 DOWN, 2 LOCAL, 3 rows, 4 UP's tail, 5 passive; UP's stages 8..13, tree14_up), a __syncwarp at every mark
#if defined(X14ADJ_PROF) && defined(__CUDA_ARCH__)
#define X14_MARK(prof, k) do { __syncwarp(); if (lane == 0 && (prof)) { const long long t_ = clock64(); (prof)[k] += t_ - (prof)[7]; (prof)[7] = t_; } } while (0)
#else
#define X14_MARK(prof, k) do { } while (0)
#endif

template <class T> DN_HOST_DEVICE inline void qmul(const T* a, const T* b, T* o) {   // mju_mulQuat
  const T w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  const T x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  const T y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  const T z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
  o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}
template <class T> DN_HOST_DEVICE inline void qnorm(T* q) {   // mju_normalize4, as kernel P
  using std::sqrt;
  const T n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (n < T(1e-15)) { q[0] = T(1); q[1] = q[2] = q[3] = T(0); return; }
  const T d = n - T(1);
  if (d > T(1e-15) || d < -T(1e-15)) { const T inv = T(1) / n; for (int k = 0; k < 4; ++k) q[k] = q[k] * inv; }
}
template <class T> DN_HOST_DEVICE inline void qmat(const T* q, T* R) {   // mju_quat2Mat, row-major
  const T q00 = q[0] * q[0], q01 = q[0] * q[1], q02 = q[0] * q[2], q03 = q[0] * q[3];
  const T q11 = q[1] * q[1], q12 = q[1] * q[2], q13 = q[1] * q[3], q22 = q[2] * q[2], q23 = q[2] * q[3], q33 = q[3] * q[3];
  R[0] = q00 + q11 - q22 - q33; R[4] = q00 - q11 + q22 - q33; R[8] = q00 - q11 - q22 + q33;
  R[1] = T(2) * (q12 - q03); R[2] = T(2) * (q13 + q02);
  R[3] = T(2) * (q12 + q03); R[5] = T(2) * (q23 - q01);
  R[6] = T(2) * (q13 - q02); R[7] = T(2) * (q23 + q01);
}
template <class T> DN_HOST_DEVICE inline void mv(const T* R, const T* v, T* o) {
  for (int i = 0; i < 3; ++i) o[i] = R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2];
}
template <class T> DN_HOST_DEVICE inline void mtv(const T* R, const T* v, T* o) {   // R' v
  for (int i = 0; i < 3; ++i) o[i] = R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2];
}
template <class T> DN_HOST_DEVICE inline void crs(const T* a, const T* b, T* o) {
  const T x = a[1] * b[2] - a[2] * b[1], y = a[2] * b[0] - a[0] * b[2], z = a[0] * b[1] - a[1] * b[0];
  o[0] = x; o[1] = y; o[2] = z;
}
template <class T> DN_HOST_DEVICE inline T dot3(const T* a, const T* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
template <class T> DN_HOST_DEVICE inline void add3(T* acc, const T* x) { for (int k = 0; k < 3; ++k) acc[k] = acc[k] + x[k]; }
// acc += a x b
template <class T> DN_HOST_DEVICE inline void add_crs(T* acc, const T* a, const T* b) { T t[3]; crs(a, b, t); add3(acc, t); }
// symmetric packed (xx yy zz xy xz yz) times v
template <class T> DN_HOST_DEVICE inline void symv(const T* I, const T* v, T* o) {
  o[0] = I[0] * v[0] + I[3] * v[1] + I[4] * v[2];
  o[1] = I[3] * v[0] + I[1] * v[1] + I[5] * v[2];
  o[2] = I[4] * v[0] + I[5] * v[1] + I[2] * v[2];
}
// the cotangent of w x (w x r) (= w (w . r) - r |w|^2) against abar: added into wbar and rbar
template <class T> DN_HOST_DEVICE inline void wwr_bar(const T* w, const T* r, const T* abar, T* wbar, T* rbar) {
  const T wr = dot3(w, r), aw = dot3(abar, w), ar = dot3(abar, r), ww = dot3(w, w);
  for (int k = 0; k < 3; ++k) {
    wbar[k] = wbar[k] + abar[k] * wr + aw * r[k] - T(2) * ar * w[k];
    rbar[k] = rbar[k] + aw * w[k] - ww * abar[k];
  }
}

}  // namespace d16::x14adj
