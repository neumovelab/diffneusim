#pragma once
// Forward-mode AD dual number: value + N partials. Correctness-first oracle for
// the contact adjoint (codex discuss_20260621_1328): differentiate the templated
// engine by instantiating S = Dual<double,N>; J^T seed gives the VJP. Also an
// independent cross-check for the reverse-mode adjoints (vs central-FD).
// NOTE: production train path stays reverse-mode VJP (Dual register pressure
// ~x(N+1); fine for tiny nv, prohibitive at torso_leg scale) -- now REALIZED for
// the contact WRENCH VJP in core/diff/contact_vjp_reverse.h (REG 255->119); this Dual = f64
// oracle + A/B (the q-only contact-point helpers stay production for the IMEX/stick path).
// Branch comparisons dispatch on the VALUE (valid where the function is smooth).
//
// js_* math overloads live in js::diff and are found by ADL for Dual args
// (alongside js::so3's float/double overloads called by the templated engine).
#include "diffneusim/macros.h"
#include "../math/so3.h"

namespace js::diff {

template <class S, int N> struct Dual {
  S v;
  S d[N];
  // DELIBERATELY UNINITIALIZED. Every operator below fully overwrites `v` and all N slots of `d`, so
  // zeroing here would be pure waste in the hot device path (this is instantiated at N up to nv and runs
  // per element). It does mean `Dual<...> x;` and `std::vector<Dual<...>> v(n)` hold GARBAGE, not zeros:
  // use `Dual(S(0))` when you want a zero. Reading the garbage is invisible on a fresh zero page and only
  // shows up under a sanitizer -- which is exactly how test_mtu_hvp came to depend on it.
  DN_HOST_DEVICE Dual() {}
  DN_HOST_DEVICE Dual(S c) : v(c) { for (int i = 0; i < N; ++i) d[i] = S(0); }  // constant (zeroes d)
};

template <class S, int N> DN_HOST_DEVICE Dual<S, N> dual_seed(S v, int k) {
  Dual<S, N> r; r.v = v; for (int i = 0; i < N; ++i) r.d[i] = (i == k) ? S(1) : S(0); return r;
}

// --- arithmetic (Dual-Dual) ---
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator+(Dual<S, N> a, Dual<S, N> b) {
  Dual<S, N> r; r.v = a.v + b.v; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i]; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator-(Dual<S, N> a, Dual<S, N> b) {
  Dual<S, N> r; r.v = a.v - b.v; for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i]; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator*(Dual<S, N> a, Dual<S, N> b) {
  Dual<S, N> r; r.v = a.v * b.v;
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator/(Dual<S, N> a, Dual<S, N> b) {
  Dual<S, N> r; S inv = S(1) / b.v; r.v = a.v * inv;
  for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
  return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator-(Dual<S, N> a) {
  Dual<S, N> r; r.v = -a.v; for (int i = 0; i < N; ++i) r.d[i] = -a.d[i]; return r;
}
// --- arithmetic (Dual-scalar, both sides) ---
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator+(Dual<S, N> a, S b) { a.v = a.v + b; return a; }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator+(S b, Dual<S, N> a) { a.v = a.v + b; return a; }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator-(Dual<S, N> a, S b) { a.v = a.v - b; return a; }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator-(S b, Dual<S, N> a) { return (-a) + b; }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator*(Dual<S, N> a, S b) {
  for (int i = 0; i < N; ++i) a.d[i] = a.d[i] * b; a.v = a.v * b; return a;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator*(S b, Dual<S, N> a) { return a * b; }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator/(Dual<S, N> a, S b) { return a * (S(1) / b); }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator/(S b, Dual<S, N> a) { return Dual<S, N>(b) / a; }
// int-literal mixed arithmetic (engine uses bare int literals, e.g. quat_to_mat's 2*(...)).
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator*(int b, Dual<S, N> a) { return a * S(b); }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator*(Dual<S, N> a, int b) { return a * S(b); }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator+(int b, Dual<S, N> a) { return a + S(b); }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator+(Dual<S, N> a, int b) { return a + S(b); }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator-(Dual<S, N> a, int b) { return a - S(b); }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator-(int b, Dual<S, N> a) { return S(b) - a; }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator/(Dual<S, N> a, int b) { return a / S(b); }
template <class S, int N> DN_HOST_DEVICE Dual<S, N> operator/(int b, Dual<S, N> a) { return S(b) / a; }

// --- comparisons (dispatch on value) ---
template <class S, int N> DN_HOST_DEVICE bool operator<(Dual<S, N> a, Dual<S, N> b) { return a.v < b.v; }
template <class S, int N> DN_HOST_DEVICE bool operator<(Dual<S, N> a, S b) { return a.v < b; }
template <class S, int N> DN_HOST_DEVICE bool operator>(Dual<S, N> a, Dual<S, N> b) { return a.v > b.v; }
template <class S, int N> DN_HOST_DEVICE bool operator>(Dual<S, N> a, S b) { return a.v > b; }
template <class S, int N> DN_HOST_DEVICE bool operator>=(Dual<S, N> a, Dual<S, N> b) { return a.v >= b.v; }
template <class S, int N> DN_HOST_DEVICE bool operator>=(Dual<S, N> a, S b) { return a.v >= b; }
template <class S, int N> DN_HOST_DEVICE bool operator<=(Dual<S, N> a, S b) { return a.v <= b; }

// --- math (chain rule). In js::diff so ADL on a Dual arg finds them; the engine
// calls these unqualified (so3.h is inside js::so3; force.h via `using namespace
// js::so3`) -> ADL adds these for Dual args. The inner value math is called
// UNQUALIFIED (with using-declarations of the so3 scalar overloads) so that nested
// Dual<Dual<S,1>,N> resolves the inner scalar=Dual<S,1> via these templates (the
// Dual-of-Dual Hvp oracle); a qualified so3::js_* would bypass ADL and break nesting.
using so3::js_sqrt; using so3::js_exp; using so3::js_log;
using so3::js_sin; using so3::js_cos; using so3::js_atan2; using so3::js_acos;
// sqrt's slope 0.5 / sqrt(x) is infinite at x = 0, so a tangent through it there was 0 x inf = NaN (tools/d16_bodies/RESULTS.md, B3e's finding: so3::exp_map's
// theta = sqrt(phi . phi) at a hinge exactly at 0). At exactly 0 the slope is taken as 0, a valid subgradient of the norm there, which makes exp_map's tangent its exact
// limit at 0. Every x > 0 is unchanged; only the derivative channel at exactly 0 changes (the review GO 11-08, fix/js-sqrt-dual).
template <class S, int N> DN_HOST_DEVICE Dual<S, N> js_sqrt(Dual<S, N> a) {
  S s = js_sqrt(a.v); S c = s > S(0) ? S(0.5) / s : S(0); Dual<S, N> r; r.v = s;
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * c; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> js_exp(Dual<S, N> a) {
  S e = js_exp(a.v); Dual<S, N> r; r.v = e;
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * e; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> js_log(Dual<S, N> a) {
  S inv = S(1) / a.v; Dual<S, N> r; r.v = js_log(a.v);
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * inv; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> js_sin(Dual<S, N> a) {
  S c = js_cos(a.v); Dual<S, N> r; r.v = js_sin(a.v);
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * c; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> js_cos(Dual<S, N> a) {
  S s = S(0) - js_sin(a.v); Dual<S, N> r; r.v = js_cos(a.v);
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * s; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> js_atan2(Dual<S, N> y, Dual<S, N> x) {
  S den = S(1) / (x.v * x.v + y.v * y.v); Dual<S, N> r; r.v = js_atan2(y.v, x.v);
  for (int i = 0; i < N; ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) * den; return r;
}
template <class S, int N> DN_HOST_DEVICE Dual<S, N> js_acos(Dual<S, N> a) {
  S g = (S(0) - S(1)) / js_sqrt(S(1) - a.v * a.v);   // d/dx acos = -1/sqrt(1-x^2)
  Dual<S, N> r; r.v = js_acos(a.v);
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * g; return r;
}

}  // namespace js::diff
