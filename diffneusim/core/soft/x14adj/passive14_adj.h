#pragma once
// D16 14x adjoint: the passive force of the 14x soft law and its
// reverse, d/d(q, v) [lam' passive(q, v)], for the reverse of one substep (the IFT's theta = (q, v) term).
// passive is law14.h's passive() and kp14.cuh's PAS phase, in the same order of operations:
//   -D v (explicit damping); the two toe springs -k (q - rest); the two hips' ball_rom (intrinsic Z-X'-Y'' angles of the ball's
//   local rotation by atan2, the map E (theta_dot = E w), an exponential spring past each bound (limexp) and a damper gated by
//   srelu', mapped back by E').
// The reverse: the damping and the springs in closed form; each ball_rom by a 6-direction forward-mode Dual (core/diff/dual.h)
// on (the ball's 3 tangent rotations, its 3 body-frame angular velocity components). Exact to roundoff, no hand derivation.
// Tangent coordinates (jvp14.h seed_q14): a ball's q tangent is its body-frame rotation, quat <- quat (x) exp(delta / 2), at the
// ball's dadr; an independent hinge's is additive at its dadr. The springs act on independent hinges (spring dof = the hinge's
// dadr, checked on the host by the gate).
// The model is read only from the value array V (the generated kValues layout: O_DAMP, O_SPRING (k, rest), O_ROM (lo 3, hi 3,
// d_lim 3, exp_a, exp_w, beta)) and the generated tables (k* on the host, c* on the device, through X14T). Outputs ACCUMULATE.
// The generated model header must be included and D16_X14_NS defined first (as for kp14.cuh).
// Test hooks (gate builds only): -DX14ADJ_PLANT=1 drops the ball_rom's velocity (srelu damping) term from the VJP's Dual; 43 drops the
// hinges' exponential springs from the VJP.
#include "diffneusim/macros.h"
#include "../../diff/dual.h"
#include "../../math/so3.h"

#ifndef D16_X14_NS
#error "include the generated 14x model header and define D16_X14_NS before passive14_adj.h"
#endif
#ifndef X14ADJ_PLANT
#define X14ADJ_PLANT 0
#endif

namespace d16 {
namespace x14adj {
namespace MD = D16_X14_NS;
#if defined(D16_BODY_BALLS)
static_assert(MD::NROM >= 0 && MD::NROM <= 31, "ball_rom count is in 0..31");
#endif

// a generated table: the __constant__ copy on the device, the constexpr one on the host
#ifndef X14T
#ifdef __CUDA_ARCH__
#define X14T(name) MD::c##name
#else
#define X14T(name) MD::k##name
#endif
#endif

// the value of a scalar or a Dual (branches dispatch on the value, as every Dual comparison in dual.h)
template <class T> DN_HOST_DEVICE inline T x14val(T x) { return x; }
template <class T, int N> DN_HOST_DEVICE inline T x14val(const js::diff::Dual<T, N>& x) { return x.v; }

// mju_mulQuat (kin.h quat_mul, kp14 qmul)
template <class S> DN_HOST_DEVICE inline void x14_qmul(const S* a, const S* b, S* o) {
  const S w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
  const S x = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
  const S y = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
  const S z = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
  o[0] = w; o[1] = x; o[2] = y; o[3] = z;
}
// mju_normalize4 (kin.h quat_normalize, kp14 qnorm): rescale only if |norm - 1| > mjMINVAL
template <class T, class S> DN_HOST_DEVICE inline void x14_qnorm(S* q) {
  using js::so3::js_sqrt;
  const S n = js_sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
  if (x14val(n) < T(1e-15)) { q[0] = S(T(1)); q[1] = q[2] = q[3] = S(T(0)); return; }
  const T d = x14val(n) - T(1);
  if (d > T(1e-15) || d < -T(1e-15)) { const S inv = T(1) / n; for (int k = 0; k < 4; ++k) q[k] = q[k] * inv; }
}

// law14.h limexp / srelu_d (kp14's): a exp(x / w) up to x / w = 12, linear past it; srelu' = (1 + x / sqrt(x^2 + b^2)) / 2
#if defined(D16_ROM_KNEE_REFSAFE)
// X14_ROM_KNEE="refsafe" (kp14.cuh's limexp and rom_knee): linear past the knee u = min(12, ln(w / (4 a iw h^2))) in place of 12
template <class T, class S> DN_HOST_DEVICE inline S x14_limexp(S x, T a, T w, T knee) {
  using js::so3::js_exp;
  const S u = x / w;
  if (x14val(u) <= knee) return a * js_exp(u);
  return a * js_exp(knee) * (T(1) + (u - knee));
}
#if defined(D16_BODY_BALLS)
constexpr bool x14_rom_bodies_ok() {
  if (MD::NROM < 0 || MD::NROM > 31) return false;
  for (int r = 0; r < MD::NROM; ++r) {
    const int b = MD::kRomBody[r];
    if (b <= 0 || b >= MD::NB || MD::kJtype[b] != 1 || MD::kDadr[b] != MD::kRomDadr[r] || MD::kQadr[b] != MD::kRomQadr[r]) return false;
  }
  return true;
}
static_assert(x14_rom_bodies_ok(), "ball_rom bodies match the generated ball table");
template <class T> DN_HOST_DEVICE inline T x14_rom_knee(const T* V, int r) {
  using std::log;
  const T* rv = V + MD::O_ROM + 12 * r;
  const T iw = V[MD::O_BIW + 2 * X14T(RomBody)[r] + 1], h = T(D16_X14_H(MD));
  const T k = log(rv[10] / (T(4) * rv[9] * iw * h * h));
  return k < T(12) ? k : T(12);
}
#else
constexpr int x14_rom_body(int r) {
  for (int b = 1; b < MD::NB; ++b)
    if (MD::kJtype[b] == 1 && MD::kDadr[b] == MD::kRomDadr[r]) return b;
  return -1;
}
constexpr int kX14RomBody0 = x14_rom_body(0), kX14RomBody1 = x14_rom_body(1);
static_assert(MD::NROM == 2 && kX14RomBody0 > 0 && kX14RomBody1 > 0, "the two hips' ball_rom bodies");
template <class T> DN_HOST_DEVICE inline T x14_rom_knee(const T* V, int r) {
  const T* rv = V + MD::O_ROM + 12 * r;
  const T iw = V[MD::O_BIW + 2 * (r == 0 ? kX14RomBody0 : kX14RomBody1) + 1], h = T(D16_X14_H(MD));
  const T k = log(rv[10] / (T(4) * rv[9] * iw * h * h));
  return k < T(12) ? k : T(12);
}
#endif
#else
template <class T, class S> DN_HOST_DEVICE inline S x14_limexp(S x, T a, T w) {
  using js::so3::js_exp;
  const S u = x / w;
  if (x14val(u) <= T(12)) return a * js_exp(u);
  return a * js_exp(T(12)) * (T(1) + (u - T(12)));
}
#endif
template <class T, class S> DN_HOST_DEVICE inline S x14_srelu_d(S x, T b) {
  using js::so3::js_sqrt;
  return T(0.5) * (T(1) + x / js_sqrt(x * x + b * b));
}

// one ball_rom's generalized force, ADDED into tau[3] (the ball's dofs): rv = V + O_ROM + 12 r, quat (wxyz, not necessarily
// unit: normalized here), om the ball's body-frame angular velocity. S = T (the forward) or Dual<T, N> (the VJP).
// kDamp = false drops the velocity term (the planted-bug control only).
#if defined(D16_ROM_KNEE_REFSAFE)
template <class T, class S, bool kDamp = true>
DN_HOST_DEVICE inline void x14_ball_rom_eval(const T* rv, const S* quat, const S* om, S* tau, T knee) {
#else
template <class T, class S, bool kDamp = true>
DN_HOST_DEVICE inline void x14_ball_rom_eval(const T* rv, const S* quat, const S* om, S* tau) {
#endif
  using js::so3::js_atan2; using js::so3::js_sqrt; using js::so3::js_sin; using js::so3::js_cos;
  S q[4] = {quat[0], quat[1], quat[2], quat[3]};
  x14_qnorm<T>(q);
  const S w = q[0], x = q[1], y = q[2], z = q[3];
  const S R01 = T(2) * (x * y - w * z), R11 = T(1) - T(2) * (x * x + z * z), R20 = T(2) * (x * z - w * y);
  const S R21 = T(2) * (y * z + w * x), R22 = T(1) - T(2) * (x * x + y * y);
  const S th[3] = {js_atan2(-R01, R11), js_atan2(R21, js_sqrt(R01 * R01 + R11 * R11)), js_atan2(-R20, R22)};   // flexion, adduction, rotation
  const S sa = js_sin(th[1]), ca = js_cos(th[1]), sr = js_sin(th[2]), cr = js_cos(th[2]);
  const S zero = S(T(0)), one = S(T(1));
  const S E[9] = {-sr / ca, zero, cr / ca, cr, zero, sr, sa * sr / ca, one, -sa * cr / ca};
  S sk[3];
  for (int k = 0; k < 3; ++k) {
    const S dlo = rv[k] - th[k], dhi = th[k] - rv[3 + k];
#if defined(D16_ROM_KNEE_REFSAFE)
    const S spring = x14_limexp(dlo, rv[9], rv[10], knee) - x14_limexp(dhi, rv[9], rv[10], knee);
#else
    const S spring = x14_limexp(dlo, rv[9], rv[10]) - x14_limexp(dhi, rv[9], rv[10]);
#endif
    if (kDamp) {
      const S thd = E[3 * k] * om[0] + E[3 * k + 1] * om[1] + E[3 * k + 2] * om[2];
      const S eng = x14_srelu_d(dlo, rv[11]) + x14_srelu_d(dhi, rv[11]);
      sk[k] = spring - rv[6 + k] * thd * eng;
    } else {
      sk[k] = spring;
    }
  }
  for (int i = 0; i < 3; ++i) tau[i] = tau[i] + E[i] * sk[0] + E[3 + i] * sk[1] + E[6 + i] * sk[2];
}

#if defined(D16_BODY_HINGE_EXP)   // the hinges' exponential springs (kp14 hinge_exp, law14.h hinge_exp_force): V + O_HEXP + 9 k
#if !defined(D16_ROM_KNEE_REFSAFE)
template <class T, class S> DN_HOST_DEVICE inline S x14_limexp(S x, T a, T w, T knee) {   // the refsafe build's x14_limexp, above
  using js::so3::js_exp;
  const S u = x / w;
  if (x14val(u) <= knee) return a * js_exp(u);
  return a * js_exp(knee) * (T(1) + (u - knee));
}
#endif
template <class T> DN_HOST_DEVICE inline T x14_hinge_knee(T a, T w, T iw) {
  using std::log;
  const double h = double(D16_X14_H(MD));   // in double, as kp14.cuh hinge_knee and law14.h exp_knee14
  const double k = log(double(w) / (4.0 * double(a) * double(iw) * h * h));
  return T(k < 12.0 ? k : 12.0);
}
// the spring's moment at angle q: per term (sigma, a, w, theta) at hv[4 t], the dof's invweight0 at hv[8]. S = T or Dual<T, 1>
template <class T, class S> DN_HOST_DEVICE inline S x14_hinge_exp_eval(const T* hv, S q) {
  S f = S(T(0));
  for (int t = 0; t < 2; ++t) {
    const T sg = hv[4 * t], a = hv[4 * t + 1], w = hv[4 * t + 2], th = hv[4 * t + 3];
    f = f - sg * x14_limexp(sg * (q - th), a, w, x14_hinge_knee(a, w, hv[8]));
  }
  return f;
}
template <class T> DN_HOST_DEVICE void hinge_exp14(const T* V, int k, const T* q, T* out) {
  const int d = X14T(HxDof)[k];
  out[d] = out[d] + x14_hinge_exp_eval<T, T>(V + MD::O_HEXP + 9 * k, q[X14T(HxQadr)[k]]);
}
// the reverse: q_bar_tan at the hinge's dof (an independent hinge's tangent is additive at its dadr) += lam d f / d q
template <class T> DN_HOST_DEVICE void hinge_exp14_vjp(const T* V, int k, const T* q, const T* lam, T* q_bar_tan) {
#if X14ADJ_PLANT == 43   // the planted-fault control: the spring's term dropped
  return;
#endif
  using D = js::diff::Dual<T, 1>;
  const int d = X14T(HxDof)[k];
  D qd(q[X14T(HxQadr)[k]]);
  qd.d[0] = T(1);
  const D f = x14_hinge_exp_eval<T, D>(V + MD::O_HEXP + 9 * k, qd);
  q_bar_tan[d] = q_bar_tan[d] + lam[d] * f.d[0];
}
#endif

// --- the forward (gates: law14.h passive(), kp14's PAS). out [NV] += passive(q, v)
template <class T> DN_HOST_DEVICE void passive14_damp_spring(const T* V, const T* q, const T* v, T* out) {
  for (int i = 0; i < MD::NV; ++i) out[i] = out[i] + (-V[MD::O_DAMP + i] * v[i]);
  for (int k = 0; k < MD::NSPRING; ++k) {
    const int d = X14T(SpDof)[k];
    out[d] = out[d] - V[MD::O_SPRING + 2 * k] * (q[X14T(SpQadr)[k]] - V[MD::O_SPRING + 2 * k + 1]);
  }
}
template <class T> DN_HOST_DEVICE void ball_rom14(const T* V, int r, const T* q, const T* v, T* out) {
  const int qa = X14T(RomQadr)[r], da = X14T(RomDadr)[r];
#if defined(D16_ROM_KNEE_REFSAFE)
  x14_ball_rom_eval<T, T>(V + MD::O_ROM + 12 * r, q + qa, v + da, out + da, x14_rom_knee(V, r));
#else
  x14_ball_rom_eval<T, T>(V + MD::O_ROM + 12 * r, q + qa, v + da, out + da);
#endif
}
template <class T> DN_HOST_DEVICE void passive14(const T* V, const T* q, const T* v, T* out) {
  passive14_damp_spring(V, q, v, out);
  for (int r = 0; r < MD::NROM; ++r) ball_rom14(V, r, q, v, out);
#if defined(D16_BODY_HINGE_EXP)
  for (int k = 0; k < MD::NHX; ++k) hinge_exp14(V, k, q, out);
#endif
}

// --- the reverse. q_bar_tan [NV] (the tangent chart), v_bar [NV] += d/d(q_tan, v) [lam' passive(q, v)]
// the damping and the springs (closed form)
template <class T>
DN_HOST_DEVICE void passive14_damp_spring_vjp(const T* V, const T* lam, T* q_bar_tan, T* v_bar) {
  for (int i = 0; i < MD::NV; ++i) v_bar[i] = v_bar[i] - V[MD::O_DAMP + i] * lam[i];
  for (int k = 0; k < MD::NSPRING; ++k) {
    const int d = X14T(SpDof)[k];   // = the spring's hinge's tangent index (an independent hinge: its dadr)
    q_bar_tan[d] = q_bar_tan[d] - V[MD::O_SPRING + 2 * k] * lam[d];
  }
}
// ball_rom r: a Dual over (the ball's tangent rotations 0..2, its omega 3..5); quat's tangent d quat = quat (x) (0, e_k) / 2
// (seed_q14's), then normalized inside as the forward does
template <class T>
DN_HOST_DEVICE void ball_rom14_vjp(const T* V, int r, const T* q, const T* v, const T* lam, T* q_bar_tan, T* v_bar) {
  using D = js::diff::Dual<T, 6>;
  const int qa = X14T(RomQadr)[r], da = X14T(RomDadr)[r];
  const T q0[4] = {q[qa], q[qa + 1], q[qa + 2], q[qa + 3]};
  D qd[4], om[3], tau[3];
  for (int j = 0; j < 4; ++j) qd[j] = D(q0[j]);
  for (int k = 0; k < 3; ++k) {
    T dl[4] = {T(0), T(0), T(0), T(0)}, rr[4];
    dl[1 + k] = T(1);
    x14_qmul(q0, dl, rr);
    for (int j = 0; j < 4; ++j) qd[j].d[k] = T(0.5) * rr[j];
  }
  for (int k = 0; k < 3; ++k) { om[k] = D(v[da + k]); om[k].d[3 + k] = T(1); tau[k] = D(T(0)); }
#if defined(D16_ROM_KNEE_REFSAFE)
  x14_ball_rom_eval<T, D, X14ADJ_PLANT != 1>(V + MD::O_ROM + 12 * r, qd, om, tau, x14_rom_knee(V, r));
#else
  x14_ball_rom_eval<T, D, X14ADJ_PLANT != 1>(V + MD::O_ROM + 12 * r, qd, om, tau);
#endif
  for (int k = 0; k < 3; ++k) {
    T gq = T(0), gv = T(0);
    for (int i = 0; i < 3; ++i) { gq = gq + lam[da + i] * tau[i].d[k]; gv = gv + lam[da + i] * tau[i].d[3 + k]; }
    q_bar_tan[da + k] = q_bar_tan[da + k] + gq;
    v_bar[da + k] = v_bar[da + k] + gv;
  }
}
template <class T>
DN_HOST_DEVICE void passive14_vjp(const T* V, const T* q, const T* v, const T* lam, T* q_bar_tan, T* v_bar) {
  passive14_damp_spring_vjp(V, lam, q_bar_tan, v_bar);
  for (int r = 0; r < MD::NROM; ++r) ball_rom14_vjp(V, r, q, v, lam, q_bar_tan, v_bar);
#if defined(D16_BODY_HINGE_EXP)
  for (int k = 0; k < MD::NHX; ++k) hinge_exp14_vjp(V, k, q, lam, q_bar_tan);
#endif
}

}  // namespace x14adj
}  // namespace d16
