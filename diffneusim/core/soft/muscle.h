#pragma once
// D16 muscle stage: the CPU reference of the muscle stage in the new
// layout, written as host / device templates so the GPU stage reuses it (the core/soft/*.h pattern). Lane = muscle.
//
// Per muscle m, in the order the previous DiffNeuSim engine runs a substep (activation, then the step):
//   1. a = activation_step(u, a_prev, dt)                   a copy of the previous engine's activation (gmath below)
//   2. the via polyline p_j (fixed sites and moving sites, whose offset is a quartic in one joint angle) and l_MTU
//   3. the moment-arm row r_m = dl_m/dq on the muscle's own dofs D_m (below)
//   4. the fibre: Geyer 2010 backward-Euler equilibrium by Newton from the warm start (mtu_solve's Song branch,
//      operation for operation, so a niter-40 run is bitwise today's), or the rigid-tendon closed form
//   5. tau -= F_m r_m, summed over muscles in model order by the caller (fixed order, no atomics)
//
// The row. With g_j = dl/dp_j = u_{j-1} - u_j (u_s the unit vector of segment s, u_{-1} = u_{n-1} = 0), a joint J moves
// the sites below it rigidly, so its entry is a . sum_{j below J} (p_j - c) x g_j for a hinge (world axis a, anchor c),
// a . sum g_j for a slide, and the body-frame components of sum (p_j - c) x g_j for a ball. A coupled joint adds its
// entry times theta'(q_master) to its master's slot. A moving site adds g_j . R_b off'(theta) to its cdof's slot.
// A joint that moves EVERY site of the muscle contributes exactly zero (sum_j g_j = 0 and sum_j p_j x g_j = 0 for a
// polyline), so the generator leaves it out: the free root always, and the common chain above the muscle. D_m is
// therefore model-sized and small (myoLeg26 mean 2.3, max 4; 14x mean 2.9, max 5).
//
// Model values are read through the hook-2 accessor mv.at(field, p) with p written exactly as the load;
// the view is the ModelView<Policy> (host and device; MVShared by default).
//
// Scope (fail fast at the generator): Geyer 2010 or Millard 2013 muscles, one law per model; via polylines only (today's
// engine has no wrapping), no compound joints.
//
// The law: Geyer 2010 is today's code, unchanged. Millard 2013's damped
// equilibrium (Millard et al. 2013 Eq. 8, with Eq. 7's fibre lower bound, and Eqs. 14-15 for a rigid tendon) is the section
// "4m" below, ported operation for operation from the previous engine's Millard solve (millard_eval, mtu_solve's l_ce Newton and rigid branch,
// mtu_solve_vjp), which stays its oracle. Its fields in MuscleTables exist under JS_MUS_MILLARD: always on the host (the CPU
// references read either law and dispatch on t.law), and on the device only in a build with -DD16_X14_MILLARD (engine14
// compiles a Millard case's extension with it). A Geyer device build therefore preprocesses to today's source.
#if !defined(__CUDACC__) || defined(D16_X14_MILLARD)
#define JS_MUS_MILLARD 1
#endif
#include <cassert>
#include "diffneusim/macros.h"
#include "../math/so3.h"
#include "../kin/kinematic_tree.h"
#include "gpu/model_view.cuh"
#if defined(D16_BODY_PATH_PIECES)
#include "curve14.h"
#endif

// rigid = 2: a third value of the
// per-muscle rigid table, the rigid closed form with the old engine's fix (DN_GEYER_RIGID_FIX): the fibre damping
// beta v0 and the force floored at 0 (no clamp: lce_min is 0 for Geyer, and gate (a) never reached it). Values 0 and 1 keep
// today's expressions. On the device the branch is compiled only with -DD16_RIGID2, which no build of this release sets, so the
// builds carry no new code; the host refuses a case with rigid = 2 (engine14.init_model).
#if !defined(__CUDA_ARCH__) || defined(D16_RIGID2)
#define D16_RIGID2_ON 1
#endif

namespace js::soft {

// Loops over a muscle's sites (j < NS) and row slots (k < KD) run to the compile-time bound with a guard (j < n), so that
// on the GPU every index into p[], g[] and r[] is a constant after unrolling and the arrays live in registers, not in
// local memory. The same operations run in the same order as a runtime-bounded loop.
#if defined(__CUDA_ARCH__)
#define JS_MUS_UNROLL _Pragma("unroll")
#else
#define JS_MUS_UNROLL
#endif

// r[slot] = r[slot] + a * b and r[slot] = r[slot] + v at a runtime slot, written as a select over the compile-time slots
template <int KD, class S> DN_HOST_DEVICE void row_axpy(S* r, int slot, S a, S b) {
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k)
    if (k == slot) r[k] = r[k] + a * b;
}
template <int KD, class S> DN_HOST_DEVICE void row_add(S* r, int slot, S v) {
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k)
    if (k == slot) r[k] = r[k] + v;
}
template <int KD, class S> DN_HOST_DEVICE S row_get(const S* r, int slot) {
  S v = r[0];
  JS_MUS_UNROLL
  for (int k = 1; k < KD; ++k)
    if (k == slot) v = r[k];
  return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// The Geyer 2010 curves and MuJoCo's activation dynamics, copied operation for operation from the previous
// DiffNeuSim engine's curves and activation (a gate checks the copies bitwise against those originals). Two changes, value-neutral for double:
// the math calls are unqualified (so a forward-mode Dual finds its overloads by ADL; the original curves call so3::js_exp
// qualified, which a Dual cannot use), and `x <= y` is written `y >= x` (the Dual type defines >= on two Duals, not <=).
namespace gmath {
using so3::js_exp;

// The fast intrinsics (adopted after the 2e-4 force check passed on both models): on the device in f32 the fibre's variable
// divisions, 1 / |d| and the force-length exp use the fast intrinsics (-DF_MUS_EXACT turns them off); on the host and in
// f64 they are the plain expressions, so the CPU references and the f64 gate build are unchanged.
template <class S> DN_HOST_DEVICE inline S fdiv(S a, S b) { return a / b; }
template <class S> DN_HOST_DEVICE inline S fexp(S x) { return js_exp(x); }
#if defined(__CUDA_ARCH__) && !defined(F_MUS_EXACT)
__device__ inline float fdiv(float a, float b) { return __fdividef(a, b); }
__device__ inline float fexp(float x) { return __expf(x); }
#endif

template <class S> DN_HOST_DEVICE S f_lce0(S l0, S C, S W, S* dval = nullptr) {
  S u = (l0 - S(1)) / W;
  S au = u < S(0) ? -u : u;
  S v = js_exp(C * au * au * au);
  if (dval) *dval = v * (S(3) * C) * (u * au) / W;
  return v;
}
template <class S> DN_HOST_DEVICE S f_p0(S x, S e, S* dval = nullptr) {
  if (x > S(1)) {
    S t = (x - S(1)) / e;
    if (dval) *dval = S(2) * t / e;
    return t * t;
  }
  if (dval) *dval = S(0);
  return S(0);
}
template <class S> DN_HOST_DEVICE S f_pe0(S x, S rest, S e, S* dval = nullptr) {
  if (x > rest) {
    S t = (x - rest) / e;
    if (dval) *dval = S(2) * t / e;
    return t * t;
  }
  if (dval) *dval = S(0);
  return S(0);
}
template <class S> DN_HOST_DEVICE S f_p0_ext(S x, S e, S e2, S* dval = nullptr) {
  if (x < e2) {
    S t = (x - e2) / e;
    if (dval) *dval = S(2) * t / e;
    return t * t;
  }
  if (dval) *dval = S(0);
  return S(0);
}
template <class S> DN_HOST_DEVICE S f_vce0(S v0, S K, S N, S* dval = nullptr) {
  if (S(0) >= v0) {
    S den = S(1) - K * v0;
    if (dval) *dval = fdiv(S(1) + K, den * den);
    return fdiv(S(1) + v0, den);
  }
  const S c = S(1) - S(7.56) * K;
  const S b = c * v0 - S(2);
  if (dval) *dval = fdiv(S(2) - c, b * b);
  return N - fdiv(v0 - S(1), b);
}
// The same curves with the constant denominator's reciprocal passed in (ie = 1 / e): a / e becomes a * ie.
template <class S> DN_HOST_DEVICE S f_lce0_i(S l0, S C, S iW, S* dval = nullptr) {
  S u = (l0 - S(1)) * iW;
  S au = u < S(0) ? -u : u;
  S v = fexp(C * au * au * au);
  if (dval) *dval = v * (S(3) * C) * (u * au) * iW;
  return v;
}
template <class S> DN_HOST_DEVICE S f_p0_i(S x, S ie, S* dval = nullptr) {
  if (x > S(1)) {
    S t = (x - S(1)) * ie;
    if (dval) *dval = S(2) * t * ie;
    return t * t;
  }
  if (dval) *dval = S(0);
  return S(0);
}
template <class S> DN_HOST_DEVICE S f_pe0_i(S x, S rest, S ie, S* dval = nullptr) {
  if (x > rest) {
    S t = (x - rest) * ie;
    if (dval) *dval = S(2) * t * ie;
    return t * t;
  }
  if (dval) *dval = S(0);
  return S(0);
}
template <class S> DN_HOST_DEVICE S f_p0_ext_i(S x, S ie, S e2, S* dval = nullptr) {
  if (x < e2) {
    S t = (x - e2) * ie;
    if (dval) *dval = S(2) * t * ie;
    return t * t;
  }
  if (dval) *dval = S(0);
  return S(0);
}
template <class S> DN_HOST_DEVICE S act_clip01(S x) {
  return x < S(0) ? S(0) : (x > S(1) ? S(1) : x);
}
template <class S> DN_HOST_DEVICE S act_sigmoid(S x) {
  if (S(0) >= x) return S(0);
  if (x >= S(1)) return S(1);
  return x * x * x * (S(3) * x * (S(2) * x - S(5)) + S(10));
}
#if defined(D16_X14_ACT_SMOOTHING)
// The model's activation option (its option block's activation_smoothing b; engine14.py, Model.load): -DD16_X14_ACT_SMOOTHING=<b>
// replaces the activation rate below with the smooth one of OpenSim's DeGrooteFregly2016Muscle (computeStateVariableDerivatives,
// OpenSim 4.6), for every muscle of the build:
//   f = 0.5 tanh(b (u - a)),  z = 0.5 + 1.5 a,  da/dt = [(f + 0.5) / (tau_act z) + (0.5 - f) z / tau_deact] (u - a)
// with u and z's a clipped to [0, 1] as below. tausmooth is not read. The step around it (explicit Euler, the result clipped to
// [0, 1]) and its clip gates are the default law's. MuJoCo has no such law: its muscle activation (mju_muscleDynamics) is the default
// below, whose dynprm[2] (tausmooth) smooths the same switch with a quintic over a window instead of averaging the two rates.
// Without the option this block is not compiled and the default law's source is unchanged.
static_assert(D16_X14_ACT_SMOOTHING >= 1.1754943508222875e-38 && D16_X14_ACT_SMOOTHING <= 3.4028234663852886e+38,
              "D16_X14_ACT_SMOOTHING: the tanh steepness b, a positive number in float32's normal range (the float kernels narrow it)");
DN_HOST_DEVICE inline float act_tanh(float x) { return tanhf(x); }
DN_HOST_DEVICE inline double act_tanh(double x) { return tanh(x); }
template <class S> DN_HOST_DEVICE S muscle_dynamics(S u, S a, S tau_act, S tau_deact, S /*tausmooth*/) {
  S uc = act_clip01(u), ac = act_clip01(a);
  S z = S(0.5) + S(1.5) * ac;
  S dctrl = uc - a;
  S f = S(0.5) * act_tanh(S(D16_X14_ACT_SMOOTHING) * dctrl);
  S rate = (f + S(0.5)) / (tau_act * z) + (S(0.5) - f) * z / tau_deact;
  return rate * dctrl;
}
#else
template <class S> DN_HOST_DEVICE S muscle_dynamics(S u, S a, S tau_act, S tau_deact, S tausmooth) {
  S uc = act_clip01(u), ac = act_clip01(a);
  S ta = tau_act * (S(0.5) + S(1.5) * ac);
  S td = tau_deact / (S(0.5) + S(1.5) * ac);
  S dctrl = uc - a;
  S tau = (tausmooth < S(1e-12)) ? (dctrl > S(0) ? ta : td)
                                 : td + (ta - td) * act_sigmoid(dctrl / tausmooth + S(0.5));
  return dctrl / (tau > S(1e-12) ? tau : S(1e-12));
}
#endif
#if !defined(D16_X14_ACT_INTEGRATOR)   // the explicit Euler step (with the option: the implicit step below)
template <class S> DN_HOST_DEVICE S activation_step(S u, S a_prev, S dt, S tau_act, S tau_deact, S tausmooth) {
  return act_clip01(a_prev + dt * muscle_dynamics(u, a_prev, tau_act, tau_deact, tausmooth));
}
#endif
// activation_step's VJP, from the previous engine's activation_step_vjp operation for operation, with ONE deliberate change:
// the clip gates are CLOSED intervals, u in [0, 1] (and a_prev, a_pre), the branch the forward's act_clip01 takes at an exact
// boundary (x < 0 ? 0 : (x > 1 ? 1 : x) is the identity at 0 and 1). Today's adjoint uses open intervals, so at an exact
// boundary it drops a derivative its own forward has (a VJP test found it on the constructed u = 0 / 1 states). Equal to
// today's everywhere else. ACCUMULATES into u_bar and a_prev_bar.
template <class S> DN_HOST_DEVICE S act_sigmoid_d(S x) {
  return (x > S(0) && x < S(1)) ? S(30) * x * x * (x - S(1)) * (x - S(1)) : S(0);
}
#if defined(D16_X14_ACT_INTEGRATOR)
// The model's activation integrator option (its option block's activation_integrator; engine14.py, Model.load):
// -DD16_X14_ACT_INTEGRATOR=1 replaces the explicit Euler step above with the implicit exponential midpoint step, for every muscle
// of the build, with either activation law. Both laws are da/dt = lam(u, a) (uc - a) with lam > 0 (the default law's
// 1 / max(tau, 1e-12); the smooth law's rate), so with uc held over the step
//   a_new = uc + (a_prev - uc) exp(-dt lam(u, (a_prev + a_new) / 2))
// a second-order step whose result lies between a_prev and uc for every dt > 0 (no overshoot, no sign change of a_new - uc).
// a_new is the root of R(a1) = a1 - uc - (a_prev - uc) exp(-dt lam(u, (a_prev + a1) / 2)), started from the explicit exponential
// midpoint (lam at the half step's state) and refined by kActNewton Newton steps, each kept in the bracket [a_prev, uc] that
// holds the root. Four steps bring |R| to float64's rounding from dt / tau_act = 0.005 to 20 (three leave up to 6e-9 at
// dt >= tau_act). The result is clipped to [0, 1] as the Euler step's is. Its VJP is the implicit function's derivative of the
// converged root (one rate evaluation at the root's midpoint; the Newton steps are not differentiated). Without the option this
// block is not compiled and the Euler step's source is unchanged.
static_assert(D16_X14_ACT_INTEGRATOR == 1, "D16_X14_ACT_INTEGRATOR: 1, the implicit exponential midpoint step (unset: explicit Euler)");
constexpr int kActNewton = 4;
DN_HOST_DEVICE inline float act_exp(float x) { return expf(x); }
DN_HOST_DEVICE inline double act_exp(double x) { return exp(x); }
#if defined(D16_X14_ACT_SMOOTHING)
// the smooth law's rate lam(u, a) (muscle_dynamics above, da/dt = lam (uc - a)) and its derivatives in u and a
template <class S>
DN_HOST_DEVICE S act_rate(S u, S a, S tau_act, S tau_deact, S /*tausmooth*/, S& dl_du, S& dl_da) {
  S cu = (u >= S(0) && S(1) >= u) ? S(1) : S(0);
  S ac = act_clip01(a), ca = (a >= S(0) && S(1) >= a) ? S(1) : S(0);
  S z = S(0.5) + S(1.5) * ac;
  S th = act_tanh(S(D16_X14_ACT_SMOOTHING) * (act_clip01(u) - a));
  S f = S(0.5) * th;
  S df_dd = S(0.5) * S(D16_X14_ACT_SMOOTHING) * (S(1) - th * th);
  S dr_df = S(1) / (tau_act * z) - z / tau_deact;
  S dr_dz = -(f + S(0.5)) / (tau_act * z * z) + (S(0.5) - f) / tau_deact;
  dl_du = cu * dr_df * df_dd;
  dl_da = -dr_df * df_dd + dr_dz * S(1.5) * ca;
  return (f + S(0.5)) / (tau_act * z) + (S(0.5) - f) * z / tau_deact;
}
#else
// the default law's rate lam(u, a) = 1 / max(tau, 1e-12) (muscle_dynamics above) and its derivatives in u and a (0 where floored)
template <class S>
DN_HOST_DEVICE S act_rate(S u, S a, S tau_act, S tau_deact, S tausmooth, S& dl_du, S& dl_da) {
  S cu = (u >= S(0) && S(1) >= u) ? S(1) : S(0);
  S ac = act_clip01(a), ca = (a >= S(0) && S(1) >= a) ? S(1) : S(0);
  S denom = S(0.5) + S(1.5) * ac;
  S ta = tau_act * denom,            dta_da = tau_act * S(1.5) * ca;
  S td = tau_deact / denom,          dtd_da = -tau_deact * S(1.5) * ca / (denom * denom);
  S dctrl = act_clip01(u) - a;
  S tau, dtau_du, dtau_da;
  if (tausmooth < S(1e-12)) {
    bool activating = dctrl > S(0);
    tau = activating ? ta : td;
    dtau_du = S(0);
    dtau_da = activating ? dta_da : dtd_da;
  } else {
    S z = dctrl / tausmooth + S(0.5);
    S sig = act_sigmoid(z), sigp = act_sigmoid_d(z);
    tau = td + (ta - td) * sig;
    dtau_du = (ta - td) * sigp * (cu / tausmooth);
    dtau_da = dtd_da + (dta_da - dtd_da) * sig - (ta - td) * sigp / tausmooth;
  }
  if (tau > S(1e-12)) {
    S r = S(1) / tau;
    dl_du = -dtau_du * r * r;
    dl_da = -dtau_da * r * r;
    return r;
  }
  dl_du = S(0);
  dl_da = S(0);
  return S(1) / S(1e-12);
}
#endif
// the root a_new of R (above), before the clip to [0, 1]; a_prev = uc returns uc (the rate's derivatives are not read there)
template <class S> DN_HOST_DEVICE S act_root(S u, S a_prev, S dt, S tau_act, S tau_deact, S tausmooth) {
  S uc = act_clip01(u);
  S d0 = a_prev - uc;
  if (d0 == S(0)) return uc;
  S du, da;
  S ah = uc + d0 * act_exp(S(-0.5) * dt * act_rate(u, a_prev, tau_act, tau_deact, tausmooth, du, da));
  S a1 = uc + d0 * act_exp(-dt * act_rate(u, ah, tau_act, tau_deact, tausmooth, du, da));
  S lo = d0 < S(0) ? a_prev : uc, hi = d0 < S(0) ? uc : a_prev;
  for (int k = 0; k < kActNewton; ++k) {
    S e = act_exp(-dt * act_rate(u, S(0.5) * (a_prev + a1), tau_act, tau_deact, tausmooth, du, da));
    S r = a1 - uc - d0 * e;
    S dr = S(1) + S(0.5) * dt * d0 * e * da;
    a1 = a1 - r / dr;
    a1 = a1 < lo ? lo : (a1 > hi ? hi : a1);
  }
  return a1;
}
template <class S> DN_HOST_DEVICE S activation_step(S u, S a_prev, S dt, S tau_act, S tau_deact, S tausmooth) {
  return act_clip01(act_root(u, a_prev, dt, tau_act, tau_deact, tausmooth));
}
// the step's VJP at the converged root a1 (recomputed): with e = exp(-dt lam(u, am)), am = (a_prev + a1) / 2, d0 = a_prev - uc,
//   dR/da1 = 1 + dt d0 e lam_a / 2,  dR/da_prev = -e + dt d0 e lam_a / 2,  dR/du = -cu (1 - e) + dt d0 e lam_u
// and da1/dx = -(dR/dx) / (dR/da1); at d0 = 0 the d0 terms are 0 (not d0 times a rate derivative that may overflow at a large b).
// The clip gate on a1 is closed, as the Euler step's. ACCUMULATES into u_bar and a_prev_bar.
template <class S>
DN_HOST_DEVICE void activation_step_vjp(S u, S a_prev, S dt, S tau_act, S tau_deact, S tausmooth, S a_new_bar,
                                              S& u_bar, S& a_prev_bar) {
  S cu = (u >= S(0) && S(1) >= u) ? S(1) : S(0);
  S d0 = a_prev - act_clip01(u);
  S a1 = act_root(u, a_prev, dt, tau_act, tau_deact, tausmooth);
  S du, da;
  S e = act_exp(-dt * act_rate(u, S(0.5) * (a_prev + a1), tau_act, tau_deact, tausmooth, du, da));
  S ka = d0 == S(0) ? S(0) : S(0.5) * dt * d0 * e * da;
  S ku = d0 == S(0) ? S(0) : dt * d0 * e * du;
  S r_a1 = S(1) + ka, r_a0 = ka - e, r_u = ku - cu * (S(1) - e);
  S c = (a1 >= S(0) && S(1) >= a1) ? S(1) : S(0);
  u_bar      = u_bar + a_new_bar * c * (-r_u / r_a1);
  a_prev_bar = a_prev_bar + a_new_bar * c * (-r_a0 / r_a1);
}
#elif defined(D16_X14_ACT_SMOOTHING)
// the activation option's VJP (muscle_dynamics above): g = rate (uc - a) with rate(f, z), f = 0.5 tanh(b (uc - a)), z = 0.5 + 1.5 ac;
// the clip gates and the step's gate are the default law's (closed intervals). ACCUMULATES into u_bar and a_prev_bar.
template <class S>
DN_HOST_DEVICE void activation_step_vjp(S u, S a_prev, S dt, S tau_act, S tau_deact, S /*tausmooth*/, S a_new_bar,
                                              S& u_bar, S& a_prev_bar) {
  S uc = act_clip01(u),  cu = (u >= S(0) && S(1) >= u) ? S(1) : S(0);
  S ac = act_clip01(a_prev), ca = (a_prev >= S(0) && S(1) >= a_prev) ? S(1) : S(0);
  S z = S(0.5) + S(1.5) * ac;
  S dctrl = uc - a_prev;
  S th = act_tanh(S(D16_X14_ACT_SMOOTHING) * dctrl);
  S f = S(0.5) * th;
  S rate = (f + S(0.5)) / (tau_act * z) + (S(0.5) - f) * z / tau_deact;
  S df_dd = S(0.5) * S(D16_X14_ACT_SMOOTHING) * (S(1) - th * th);      // df / d(uc - a)
  S dr_df = S(1) / (tau_act * z) - z / tau_deact;                      // drate / df
  S dr_dz = -(f + S(0.5)) / (tau_act * z * z) + (S(0.5) - f) / tau_deact;
  S g = rate * dctrl;
  S dg_dd = dr_df * (df_dd * dctrl) + rate;                            // dg / d(uc - a) at fixed z (df_dd dctrl first: 0 at u = a)
  S dg_du = cu * dg_dd;
  S dg_da = -dg_dd + dr_dz * S(1.5) * ca * dctrl;
  S a_pre = a_prev + dt * g;
  S c = (a_pre >= S(0) && S(1) >= a_pre) ? S(1) : S(0);
  u_bar      = u_bar + a_new_bar * c * dt * dg_du;
  a_prev_bar = a_prev_bar + a_new_bar * c * (S(1) + dt * dg_da);
}
#else
template <class S>
DN_HOST_DEVICE void activation_step_vjp(S u, S a_prev, S dt, S tau_act, S tau_deact, S tausmooth, S a_new_bar,
                                              S& u_bar, S& a_prev_bar) {
  S uc = act_clip01(u),  cu = (u >= S(0) && S(1) >= u) ? S(1) : S(0);
  S ac = act_clip01(a_prev), ca = (a_prev >= S(0) && S(1) >= a_prev) ? S(1) : S(0);
  S denom = S(0.5) + S(1.5) * ac;
  S ta = tau_act * denom,            dta_da = tau_act * S(1.5) * ca;
  S td = tau_deact / denom,          dtd_da = -tau_deact * S(1.5) * ca / (denom * denom);
  S dctrl = uc - a_prev;
  S tau, dtau_du, dtau_da;
  if (tausmooth < S(1e-12)) {
    bool activating = dctrl > S(0);
    tau = activating ? ta : td;
    dtau_du = S(0);
    dtau_da = activating ? dta_da : dtd_da;
  } else {
    S z = dctrl / tausmooth + S(0.5);
    S sig = act_sigmoid(z), sigp = act_sigmoid_d(z);
    tau = td + (ta - td) * sig;
    dtau_du = (ta - td) * sigp * (cu / tausmooth);
    dtau_da = dtd_da + (dta_da - dtd_da) * sig - (ta - td) * sigp / tausmooth;
  }
  S taum = tau > S(1e-12) ? tau : S(1e-12);
  S g = dctrl / taum;
  S dg_du = cu / taum - dctrl / (taum * taum) * dtau_du;
  S dg_da = S(-1) / taum - dctrl / (taum * taum) * dtau_da;
  S a_pre = a_prev + dt * g;
  S c = (a_pre >= S(0) && S(1) >= a_pre) ? S(1) : S(0);
  u_bar      = u_bar + a_new_bar * c * dt * dg_du;
  a_prev_bar = a_prev_bar + a_new_bar * c * (S(1) + dt * dg_da);
}
#endif
}  // namespace gmath

// hook-2 field ids of the muscle stage (the ModelField, core/soft/gpu/model_view.cuh); the view is ModelView<Policy>
using gpu::kFieldMuscleFmax; using gpu::kFieldMuscleLopt; using gpu::kFieldMuscleLslack; using gpu::kFieldMuscleVmax;
using gpu::kFieldMuscleCurve; using gpu::kFieldMuscleAct; using gpu::kFieldMuscleSite;

enum MuscleJointType : int { kMJFixed = 0, kMJHinge = 1, kMJSlide = 2, kMJBall = 3, kMJFree = 4 };

// The generated model tables (structure + values). P is the value type (double for the reference, float for f32).
template <class P> struct MuscleTables {
  int nm = 0, nsite = 0, nbody = 0, nv = 0, nq = 0;
  // per muscle [nm]: Geyer 2010 parameters (MtuParams' fields; pe_rest / pe_eps already resolved from pe_own)
  const P *fmax, *lopt, *lslack, *vmax, *W, *C, *N, *K, *eref, *pe_rest, *pe_eps, *beta;
  const P *tau_act, *tau_deact, *tausmooth;
  const int* rigid;      // 1: rigid-tendon routing (mtu_rigid: the source's flag or l_slack < 0.05 l_opt)
  const P* mus_rec = nullptr;   // [16 nm] the GPU kernels' per-muscle record, four 16-byte loads (k_mus_host.cuh mus_muscle_recs): tau_act,
                                // tau_deact, tausmooth, 0; and a Millard build's fmax, lopt, lslack, vmax; beta, pen_h, lce_min, pfl_a;
                                // pfl_b, sin(phi_max) of the set, then the words rigid and set | passive curve << 12 (their bits in a P)
  const int* site_off;   // [nm + 1]
  const int* row_off;    // [nm + 1] into row_dof: the muscle's dof list D_m, ascending
  const int* row_dof;
  const int* jent_off;   // [nm + 1] into the joint entries, ascending body index
  const int* jent_body;  // the joint's body
  const int* jent_mask;  // bit j: the muscle's site j moves with this joint
  const int* jent_slot;  // the row slot of the joint's first dof (a ball's three are consecutive)
  // per site [nsite]
  const int* site_body;
  const P* site_off3;    // [3 nsite] fixed offset in the body frame
  const int* site_moving;
  const int* site_cdof_q;  // moving: theta = q[cdof_q]
  const int* site_slot;    // moving: the row slot of its cdof; -1 for a fixed site
  const P* site_coef;      // [15 nsite] moving: off(theta) = sum_k coef[k] theta^k, coef[k][axis] at 3 k + axis
  const P* site_rec = nullptr;    // [4 nsite] the GPU kernels' site record: the fixed offset (zeros for a moving site) and the word
                                  // body | moving << 16 (its bits in a P), one 16-byte load (k_mus_host.cuh mus_site_recs)
  const int* site_mmask = nullptr;   // [nm] bit j: the muscle's site j moves (the GPU kernels' row; k_mus_host.cuh mus_site_mmask)
  // per body [nbody]
  const int* body_jtype;          // MuscleJointType
  const P* body_jaxis;            // [3 nbody] hinge / slide axis in the body frame
  const int* body_cpl_qadr;       // coupled joint: the master's q index; -1 uncoupled
  const P* body_cpl_coef;         // [5 nbody] theta = sum_k c_k q_master^k
#if defined(D16_BODY_PATH_POLY)
  // the polynomial paths (section 2p; engine/case_tables.py POLY): per muscle [nm + 1] offsets into the terms and the variables; per
  // variable its kind (-1 a hinge's angle, 0..2 an angle of its ball's Z-X'-Y'' chart), its coordinate's q index (a ball's quaternion),
  // its row slot (a ball's first) and its box [2]; per term kPolyNV exponents and its coefficient (m)
  const int *pp_off = nullptr, *pp_var = nullptr, *pv_kind = nullptr, *pv_q = nullptr, *pv_slot = nullptr, *pp_exp = nullptr;
  const P *pv_box = nullptr, *pp_coef = nullptr;
#endif
#if defined(D16_BODY_PATH_PIECES)
  // the paths in pieces (section 2v; engine/case_tables.py PIECES): per muscle [nm + 1] offsets into its switches and the place of its
  // path number 1 in site_off, jent_off and site_mmask, which hold [npath] paths; per switch the coordinate's q index, the value it is
  // passed from and what passing it adds to the path's number; per slot [nbody + 1] offsets into its joint's curve rows (curve14.h)
  const int *sw_off = nullptr, *sw_q = nullptr, *sw_add = nullptr, *sw_path = nullptr, *crv_off = nullptr;
  const P *sw_at = nullptr, *crv = nullptr;
#endif
#ifdef JS_MUS_MILLARD
  // Millard 2013 (law == kLawMillard; section 4m). The model's curve sets (core/io/dnmodel.h bake_millard_block: the "millard"
  // block and each "millard_sets" entry) are baked tables, four curves per set in the loader's order (kMCurve*); a muscle reads
  // the set mset[m]. The Geyer fields above stay present and unread (fmax, lopt, lslack, vmax, beta, the activation's and
  // rigid are shared by both laws).
  int law = 0, nmset = 0;         // MuscleLaw; the number of curve sets
  const int* mset = nullptr;      // [nm] the muscle's curve set
  const P* pen_h = nullptr;       // [nm] fixed-width pennation height l_opt sin(alpha_opt) (0: unpennated)
  const P* lce_min = nullptr;     // [nm] Eq. 7's fibre lower bound
  const P* pfl_a = nullptr;       // [nm] the passive curve's per-muscle affine abscissa map u = a l0 + b
  const P* pfl_b = nullptr;
  int ncurve = 0;                 // the curves: 4 per set (index 4 k + c), then the muscles' own passive curves
  const int* pfl_curve = nullptr; // [nm] the curve the muscle's passive force reads: its set's (4 k + kMCurvePFL) or its own
                                  // (exact per-muscle tables where the loader's affine map is not the identity)
  const int* mc_i = nullptr;      // [2 ncurve]: curve i starts at knot mc_i[2 i] and has mc_i[2 i + 1] knots
  const P* mc_f = nullptr;        // [8 ncurve]: x0, x1, dx, inv_dx, a_y0, a_d0, a_y1, a_d1 (the previous engine's curve-table view)
  const P* mc_knot = nullptr;     // [3 knots]: per knot y, dy/dx, d2y/dx2 (interleaved, so a cell's two knots are 6 consecutive values)
  const P* mc_sinmax = nullptr;   // [nmset] sin(phi_max) of the set's maximum_pennation_angle
  const P* mc_cell = nullptr;     // [knots][8]: cell k's two knots k, k + 1 (y, dy/dx, d2y/dx2 each, then two zero words), one 32-byte
                                  // record per cell, the GPU kernels' knot reads (k_mus_host.cuh mus_millard_cells builds it from mc_knot)
#if defined(D16_BODY_ACT_LAW) && defined(D16_X14_MILLARD)
#define JS_MUS_ACT_LAW
  // The activation's two numbers of a body that has them (its header defines D16_BODY_ACT_LAW; engine/case_tables.py ACT); every other
  // build is unchanged. act_min: a muscle's smallest activation, which its excitation, its activation and each step's result are held
  // at or above. act_vrest: the share r of v_max its fibre keeps at no activation, the speed limit being v_max (r + (1 - r) A) (r = 1:
  // v_max at every activation); Thelen 2003's muscle has r = 1/4.
  const P* act_min = nullptr;     // [nm] in [0, 1)
  const P* act_vrest = nullptr;   // [nm] in (0, 1]
#endif
#endif
};
#ifdef JS_MUS_MILLARD
enum MuscleLaw : int { kLawGeyer = 0, kLawMillard = 1 };
#endif

template <class S> struct GeyerPar {
  S fmax, lopt, lslack, vmax, W, C, N, K, eref, pe_rest, pe_eps, beta;
  int rigid;
};

template <class S, class P, class MV>
DN_HOST_DEVICE GeyerPar<S> muscle_par(const MuscleTables<P>& t, const MV& mv, int m) {
  GeyerPar<S> p;
  p.fmax = S(mv.at(kFieldMuscleFmax, t.fmax + m));
  p.lopt = S(mv.at(kFieldMuscleLopt, t.lopt + m));
  p.lslack = S(mv.at(kFieldMuscleLslack, t.lslack + m));
  p.vmax = S(mv.at(kFieldMuscleVmax, t.vmax + m));
  p.W = S(mv.at(kFieldMuscleCurve, t.W + m));
  p.C = S(mv.at(kFieldMuscleCurve, t.C + m));
  p.N = S(mv.at(kFieldMuscleCurve, t.N + m));
  p.K = S(mv.at(kFieldMuscleCurve, t.K + m));
  p.eref = S(mv.at(kFieldMuscleCurve, t.eref + m));
  p.pe_rest = S(mv.at(kFieldMuscleCurve, t.pe_rest + m));
  p.pe_eps = S(mv.at(kFieldMuscleCurve, t.pe_eps + m));
  p.beta = S(mv.at(kFieldMuscleCurve, t.beta + m));
  p.rigid = t.rigid[m];
  return p;
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. activation (the same function as today's mtu_activation_step_kernel)
#if defined(JS_MUS_ACT_LAW)   // the smallest activation: the step below takes u and a_prev held at it, and its result is held there too
#define JS_MUS_ACT_STEP muscle_activation_step
#define JS_MUS_ACT_STEP_VJP muscle_activation_step_vjp
template <class S> DN_HOST_DEVICE S act_at_least(S x, S lo) { return x < lo ? lo : x; }
template <class S, class P, class MV> DN_HOST_DEVICE S muscle_act_min(const MuscleTables<P>& t, const MV& mv, int m) {
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(P) == 4) return S(__ldg(reinterpret_cast<const float4*>(mv.row(kFieldMuscleAct, t.mus_rec)) + 4 * m).w);
#endif
  return S(mv.at(kFieldMuscleAct, t.act_min + m));
}
#else
#define JS_MUS_ACT_STEP muscle_activation
#define JS_MUS_ACT_STEP_VJP muscle_activation_vjp
#endif
template <class S, class P, class MV>
DN_HOST_DEVICE S JS_MUS_ACT_STEP(const MuscleTables<P>& t, const MV& mv, int m, S u, S a_prev, S dt) {
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(P) == 4) {   // the record's first 16 bytes (mv.row: the field's run)
    const float4 r = __ldg(reinterpret_cast<const float4*>(mv.row(kFieldMuscleAct, t.mus_rec)) + 4 * m);
    return gmath::activation_step<S>(u, a_prev, dt, S(r.x), S(r.y), S(r.z));
  }
#endif
  return gmath::activation_step<S>(u, a_prev, dt, S(mv.at(kFieldMuscleAct, t.tau_act + m)),
                                 S(mv.at(kFieldMuscleAct, t.tau_deact + m)),
                                 S(mv.at(kFieldMuscleAct, t.tausmooth + m)));
}
#if defined(JS_MUS_ACT_LAW)
template <class S, class P, class MV>
DN_HOST_DEVICE S muscle_activation(const MuscleTables<P>& t, const MV& mv, int m, S u, S a_prev, S dt) {
  const S lo = muscle_act_min<S>(t, mv, m);
  return act_at_least(muscle_activation_step<S>(t, mv, m, act_at_least(u, lo), act_at_least(a_prev, lo), dt), lo);
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// 2. the path: site world positions p[0..n) and l_MTU. The same operations as pvia_world / poly_lmtu.
#if defined(D16_BODY_MSITE_RANGE)
// A moving site with its fitted interval (site_moving 2): the quartic is the source's geometry on [lo, hi] of its driving
// coordinate only, held in the site's otherwise unused fixed offset (site_off3 = lo, hi, 0). Outside it the angle is held at the
// nearer end: the offset is the end's and its derivatives are zero. msite_hold clamps th and returns false outside; at an end
// exactly, or for a site without an interval (site_moving 1), th is kept and it returns true. th = S(end) carries no tangent, so
// the adjoint's Dual walk takes no gradient through the clamp. The body header defines the macro only for a case with such a site.
// MSITE_PLANT (tests only): 1 drops the path's clamp, 2 drops the rows' zero derivative outside the interval, 3 keeps the angle's
// tangent through the clamp in the Dual walk only (the adjoint's path; the forward's plain values are unchanged).
#if !defined(MSITE_PLANT)
#define MSITE_PLANT 0
#endif
template <class S> DN_HOST_DEVICE void msite_set(S& th, const S& e, long) { th = e; }
#if MSITE_PLANT == 3
template <class S> DN_HOST_DEVICE auto msite_set(S& th, const S& e, int) -> decltype(th.d, void()) { th.v = e.v; }   // a Dual: value only
#endif
template <class S, class P, class MV>
DN_HOST_DEVICE bool msite_hold(const MuscleTables<P>& t, const MV& mv, int s, S& th) {
  if (t.site_moving[s] != 2) return true;
  const P* f = t.site_off3 + 3 * s;
  const S lo = S(mv.at(kFieldMuscleSite, f)), hi = S(mv.at(kFieldMuscleSite, f + 1));
  if (th < lo) { msite_set(th, lo, 0); return false; }
  if (th > hi) { msite_set(th, hi, 0); return false; }
  return true;
}
#endif
template <class S, class P, class MV>
DN_HOST_DEVICE so3::Vec3<S> muscle_site_world(const MuscleTables<P>& t, const MV& mv, const kin::Pose<S>* pose,
                                                    const S* q, int s) {
  so3::Vec3<S> o;
  int body, moving;
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(P) == 4) {   // the site's record: body, moving and the fixed offset in one load (mv.row: the field's run)
    const float4 r = __ldg(reinterpret_cast<const float4*>(mv.row(kFieldMuscleSite, t.site_rec)) + s);
    const int w = __float_as_int(r.w);
    body = w & 0xffff; moving = (w >> 16) & 1;
    if (!moving) o = {S(r.x), S(r.y), S(r.z)};
  } else
#endif
  {
    body = t.site_body[s]; moving = t.site_moving[s];
    if (!moving) {
      const P* f = t.site_off3 + 3 * s;
      o = {S(mv.at(kFieldMuscleSite, f)), S(mv.at(kFieldMuscleSite, f + 1)), S(mv.at(kFieldMuscleSite, f + 2))};
    }
  }
  if (moving) {
    const P* c = t.site_coef + 15 * s;
    S th = q[t.site_cdof_q[s]];
#if defined(D16_BODY_MSITE_RANGE)
    if (MSITE_PLANT != 1) (void)msite_hold<S>(t, mv, s, th);
#endif
    S cx = S(mv.at(kFieldMuscleSite, c + 12)), cy = S(mv.at(kFieldMuscleSite, c + 13)),
      cz = S(mv.at(kFieldMuscleSite, c + 14));
    for (int k = 3; k >= 0; --k) {
      cx = cx * th + S(mv.at(kFieldMuscleSite, c + 3 * k));
      cy = cy * th + S(mv.at(kFieldMuscleSite, c + 3 * k + 1));
      cz = cz * th + S(mv.at(kFieldMuscleSite, c + 3 * k + 2));
    }
    o = {cx, cy, cz};
  }
  const kin::Pose<S>& pb = pose[body];
  return so3::add(pb.p, so3::quat_rotate(pb.q, o));
}

// D16_PE_ARG(last, extra): the polynomial builds' extra argument or parameter (a PolyEval the path fills and the row reads) after a call's
// or a declaration's last one, which the macro wraps so that every other build prints that last one alone, with no space left before the
// closing parenthesis (the token check compares the text); D16_PE_VAR(S, name) is the declaration of the PolyEval, nothing elsewhere
#if defined(D16_BODY_PATH_POLY)
#define D16_PE_ARG(last, ...) last, __VA_ARGS__
#define D16_PE_VAR(S, name) js::soft::PolyEval<S> name;
#else
#define D16_PE_ARG(last, ...) last
#define D16_PE_VAR(S, name)
#endif
#if defined(D16_BODY_PATH_POLY)
// 2p. a polynomial path (the body header's D16_BODY_PATH_POLY: a case with POLY's arrays, from an extension table's [path_poly]; model/
// mjcf.py). A muscle with terms (pp_off[m + 1] > pp_off[m]) has the length L = sum_t coef[t] prod_i P_e(u_i) of its variables x_i, a
// hinge's angle or one angle of its ball's intrinsic Z-X'-Y'' chart (law14.h ball_rom_force's, the range springs'), with
// u_i = (2 x_i - lo_i - hi_i) / (hi_i - lo_i) and P_e Legendre's polynomial ((k + 1) P_k+1 = (2 k + 1) u P_k - k P_k-1). A coordinate
// outside its box [lo, hi] is held at the nearer end: L is the end's, and its derivative along that coordinate is zero (x = S(end)
// carries no tangent, so the adjoint's Dual walk takes none through the hold either), as msite_hold holds a moving site; at an end
// exactly the derivative is kept. The row is dL/dq on the muscle's slots: a hinge's slot takes dL/dx, a ball's three take
// sum_k dL/dth_k E[k][i], th_dot = E w with w the ball's dofs (its local angular velocity), E ball_rom_force's, taken at the pose's
// middle angle, so the row is dL/dq inside the boxes and past them (the adjoint rests on that: its length term is the row and its
// Dual walk's J_r' tau_bar is the row's tangent, a Hessian's product). E grows as 1 / cos(th_1) towards the chart's pole at +-pi/2,
// so th_1 is held there to +-(pi/2 - 0.1) (kPolyPoleCap), which bounds the row by 1 / sin(0.1) = 10.0 times the angles'
// derivatives. A ball's outer angles need its middle angle as a variable,
// whose box (at least 0.1 rad inside the pole) says where the fit's outer angles were defined. The muscle's sites
// keep their tables (they set its row's dofs and are drawn), but its length and row are the polynomial's; muscle_path does not walk
// them (n = 0). MuJoCo's analogue is the fixed tendon (<tendon><fixed>), the degree-1 case: a length linear in the joint
// coordinates.
// Near the pole the chart's outer angles th_0 and th_2 are atan2 of two numbers of size cos(th_1): their derivative grows as
// 1 / cos(th_1) and is 0 / 0 at the pole itself, where only th_0 + th_2 or th_0 - th_2 is defined (the values there are atan2's,
// finite and arbitrary). Their tangent's denominator cos^2(th_1) is floored at sin^2(0.1) (poly_atan2): exact wherever th_1 is
// within +-(pi/2 - 0.1), the widest box a ball's middle angle may have, and bounded beyond (0 at the pole).
// So within 0.1 rad of the pole (past every box) the three are, with c = +-(pi/2 - 0.1) of th_1's sign:
//   the length  P with th_1 at its box's end and th_0, th_2 the pose's held to their boxes;
//   the row     E(c, th_2)' dP/dth, finite and within 1 / cos(c) times the angles' derivatives, not dL/dq (which grows without bound);
//   the VJP     the adjoint's formulas applied to that row (length term l_bar r, moment term -F (J_r tau_bar + tau_bar x r), J_r the
//               row's tangent with th_0's and th_2's atan2 tangents scaled by cos^2(th_1) / sin^2(0.1) and none from th_1): finite
//               and bounded, and not the derivative of the forward.
#if !defined(D16_BODY_PATH_POLY_NV) || !defined(D16_BODY_PATH_POLY_DEG)
#error "D16_BODY_PATH_POLY needs D16_BODY_PATH_POLY_NV and D16_BODY_PATH_POLY_DEG (the body header writes the three together)"
#endif
static_assert(D16_BODY_PATH_POLY_NV >= 1 && D16_BODY_PATH_POLY_NV <= 8 && D16_BODY_PATH_POLY_DEG >= 0 && D16_BODY_PATH_POLY_DEG <= 8,
              "a polynomial path has 1 to 8 variables and total degree 0 to 8 (engine/case_tables.py PATH_POLY_NV, PATH_POLY_DEG)");
constexpr int kPolyNV = 8;   // a term's exponents' stride (engine/case_tables.py PATH_POLY_NV)
using gpu::kFieldMusclePoly;   // the boxes' and coefficients' field (core/soft/gpu/model_view.cuh)
constexpr double kPolyPoleFloor = 0.009966711079379185;   // sin^2(0.1): model/mjcf.py POLY_POLE_MARGIN
constexpr double kPolyPoleCap = 1.4707963267948966;       // pi/2 - 0.1, the widest box of a ball's middle angle
// atan2 for the chart's outer angles: the second form, a Dual's, floors the derivative's denominator x^2 + y^2 at kPolyPoleFloor
template <class S> DN_HOST_DEVICE S poly_atan2(const S& y, const S& x, long) {
  using so3::js_atan2;
  return js_atan2(y, x);
}
template <class S> DN_HOST_DEVICE auto poly_atan2(const S& y, const S& x, int) -> decltype(y.d, S()) {
  using so3::js_atan2;
  S r;
  r.v = js_atan2(y.v, x.v);
  const auto r2 = x.v * x.v + y.v * y.v, floor = decltype(y.v)(kPolyPoleFloor);
  const auto den = decltype(y.v)(1) / (r2 > floor ? r2 : floor);
  for (int i = 0; i < static_cast<int>(sizeof(y.d) / sizeof(y.d[0])); ++i) r.d[i] = (x.v * y.d[i] - y.v * x.d[i]) * den;
  return r;
}
// the ball's chart: its quaternion qb (w, x, y, z; normalized here) -> the angles th (Z, X', Y'')
template <class S> DN_HOST_DEVICE void poly_ball_chart(const S* qb, S* th) {
  using so3::js_sqrt; using so3::js_atan2; using so3::js_sin; using so3::js_cos;
  const S n = js_sqrt(qb[0] * qb[0] + qb[1] * qb[1] + qb[2] * qb[2] + qb[3] * qb[3]);
  const S w = qb[0] / n, x = qb[1] / n, y = qb[2] / n, z = qb[3] / n;
  const S m01 = S(2) * (x * y - w * z), m11 = S(1) - S(2) * (x * x + z * z), m20 = S(2) * (x * z - w * y);
  const S m21 = S(2) * (y * z + w * x), m22 = S(1) - S(2) * (x * x + y * y);
  th[0] = poly_atan2<S>(-m01, m11, 0);
  th[1] = js_atan2(m21, js_sqrt(m01 * m01 + m11 * m11));
  th[2] = poly_atan2<S>(-m20, m22, 0);
}
// the chart's map E (th_dot = E w) at the middle angle a1 and the last a2
template <class S> DN_HOST_DEVICE void poly_ball_map(const S& a1, const S& a2, S* E) {
  using so3::js_sin; using so3::js_cos;
  const S sa = js_sin(a1), ca = js_cos(a1), sr = js_sin(a2), cr = js_cos(a2);
  E[0] = -sr / ca; E[1] = S(0); E[2] = cr / ca;
  E[3] = cr;       E[4] = S(0); E[5] = sr;
  E[6] = sa * sr / ca; E[7] = S(1); E[8] = -sa * cr / ca;
}
template <class S> DN_HOST_DEVICE bool poly_hold(S& x, const S& lo, const S& hi) {
  if (x < lo) { x = lo; return false; }
  if (x > hi) { x = hi; return false; }
  return true;
}
#if defined(__CUDACC__)
#define POLY_UNROLL _Pragma("unroll")
#else
#define POLY_UNROLL
#endif
// a[e] with every index compile-time after unrolling, so a table of a thread's registers stays in registers on the device (a runtime
// index would put it in local memory)
template <int N, class S> DN_HOST_DEVICE S poly_pick(const S (&a)[N], int e) {
  S r = a[0];
  POLY_UNROLL
  for (int k = 1; k < N; ++k)
    if (k == e) r = a[k];
  return r;
}
// one evaluation of muscle m's polynomial: the length, dL/dx per variable (zero for a held one), and per ball variable the ball's last
// chart angle and its middle angle held to the pole's cap (the row's map E); each ball's chart computed once
template <class S> struct PolyEval {
  S L, d[D16_BODY_PATH_POLY_NV], a1[D16_BODY_PATH_POLY_NV], a2[D16_BODY_PATH_POLY_NV];
};
template <class S, class P, class MV>
DN_HOST_DEVICE void path_poly_eval(const MuscleTables<P>& t, const MV& mv, const S* q, int m, bool grad, PolyEval<S>& o) {
  constexpr int NV = D16_BODY_PATH_POLY_NV, DG = D16_BODY_PATH_POLY_DEG;
  const int v0 = t.pp_var[m], nv = t.pp_var[m + 1] - v0;
  assert(nv >= 1 && nv <= NV);
  S Pv[NV][DG + 1], Pd[NV][DG + 1], ds[NV], g[NV], th[NV][3], x[NV];
  bool in[NV];
  int qi[NV], kd[NV];
  POLY_UNROLL
  for (int i = 0; i < NV; ++i) {
    g[i] = S(0);
    o.d[i] = o.a1[i] = o.a2[i] = S(0);
    qi[i] = -1;
    kd[i] = -2;
    if (i >= nv) continue;
    const int v = v0 + i, kind = t.pv_kind[v];
    qi[i] = t.pv_q[v];
    kd[i] = kind;
    if (kind < 0) {
      x[i] = q[qi[i]];
    } else {
      bool have = false;   // the same ball's chart from an earlier variable
      POLY_UNROLL
      for (int j = 0; j < i; ++j)
        if (!have && kd[j] >= 0 && qi[j] == qi[i]) {
          th[i][0] = th[j][0]; th[i][1] = th[j][1]; th[i][2] = th[j][2];
          have = true;
        }
      if (!have) poly_ball_chart<S>(q + qi[i], th[i]);
      x[i] = poly_pick(th[i], kind);
    }
    const S lo = S(mv.at(kFieldMusclePoly, t.pv_box + 2 * v)), hi = S(mv.at(kFieldMusclePoly, t.pv_box + 2 * v + 1));
    in[i] = poly_hold<S>(x[i], lo, hi);
    ds[i] = S(2) / (hi - lo);
    const S u = (S(2) * x[i] - lo - hi) / (hi - lo);
    Pv[i][0] = S(1);
    Pd[i][0] = S(0);
    if (DG >= 1) { Pv[i][DG >= 1 ? 1 : 0] = u; Pd[i][DG >= 1 ? 1 : 0] = S(1); }
    POLY_UNROLL
    for (int k = 1; k < DG; ++k) {
      Pv[i][k + 1] = (S(2 * k + 1) * u * Pv[i][k] - S(k) * Pv[i][k - 1]) / S(k + 1);
      Pd[i][k + 1] = Pd[i][k - 1] + S(2 * k + 1) * Pv[i][k];
    }
  }
  S L = S(0);
  for (int tt = t.pp_off[m]; tt < t.pp_off[m + 1]; ++tt) {
    const int* e = t.pp_exp + kPolyNV * tt;
    const S c = S(mv.at(kFieldMusclePoly, t.pp_coef + tt));
    S pv[NV], pre[NV + 1];
    pre[0] = S(1);
    POLY_UNROLL
    for (int i = 0; i < NV; ++i) {
      pv[i] = i < nv ? poly_pick(Pv[i], e[i]) : S(1);
      pre[i + 1] = pre[i] * pv[i];
    }
    L = L + c * pre[NV];
    if (!grad) continue;
    S suf = S(1);
    POLY_UNROLL
    for (int i = NV - 1; i >= 0; --i) {
      if (i >= nv) continue;
      g[i] = g[i] + c * pre[i] * poly_pick(Pd[i], e[i]) * suf;
      suf = suf * pv[i];
    }
  }
  o.L = L;
  if (!grad) return;
  POLY_UNROLL
  for (int i = 0; i < NV; ++i) {
    if (i >= nv) continue;
    o.d[i] = in[i] ? g[i] * ds[i] : S(0);
    if (kd[i] < 0) continue;
    o.a2[i] = th[i][2];
    o.a1[i] = th[i][1];   // the pose's middle angle, not the one held to its box, so the row stays dL/dq past the box
    (void)poly_hold<S>(o.a1[i], S(-kPolyPoleCap), S(kPolyPoleCap));
  }
}
// muscle m's polynomial length (muscle_path)
template <class S, class P, class MV>
DN_HOST_DEVICE S path_poly(const MuscleTables<P>& t, const MV& mv, const S* q, int m) {
  PolyEval<S> o;
  path_poly_eval<S>(t, mv, q, m, false, o);
  return o.L;
}
// muscle m's row from its polynomial (r is zeroed by the caller): dL/dq on its slots. pe: muscle_path's evaluation at the same q, or
// null and it is made here; a ball's map E is formed once for its variables that follow one another
template <int KD, class S, class P, class MV>
DN_HOST_DEVICE void path_poly_row(const MuscleTables<P>& t, const MV& mv, const S* q, int m, S* r, const PolyEval<S>* pe) {
  constexpr int NV = D16_BODY_PATH_POLY_NV;
  PolyEval<S> own;
  if (!pe) {
    path_poly_eval<S>(t, mv, q, m, true, own);
    pe = &own;
  }
  const int v0 = t.pp_var[m], nv = t.pp_var[m + 1] - v0;
  S E[9];
  int qe = -1;   // the ball whose map E holds
  POLY_UNROLL
  for (int i = 0; i < NV; ++i) {
    if (i >= nv) continue;
    const int v = v0 + i, kind = t.pv_kind[v], slot = t.pv_slot[v];
    if (kind < 0) {
      row_add<KD>(r, slot, pe->d[i]);
      continue;
    }
    if (t.pv_q[v] != qe) {
      poly_ball_map<S>(pe->a1[i], pe->a2[i], E);
      qe = t.pv_q[v];
    }
    for (int j = 0; j < 3; ++j) row_add<KD>(r, slot + j, pe->d[i] * E[3 * kind + j]);
  }
}
#undef POLY_UNROLL
#endif
// D16_PP_ELSE(a, b): a in a build with D16_BODY_PATH_PIECES, b in every other; D16_PP(code): that build's code, nothing elsewhere;
// D16_PP_ARG(last, extra): its extra argument or parameter, as D16_PE_ARG's; D16_PM: the index in site_off, jent_off and site_mmask of the
// path muscle m has at q (m_p, which D16_PP_AT(t, q, m) declares), m elsewhere
#if defined(D16_BODY_PATH_PIECES)
#define D16_PP_ELSE(a, b) a
#define D16_PP(...) __VA_ARGS__
#define D16_PP_ARG(last, ...) last, __VA_ARGS__
#define D16_PP_AT(t, q, m) const int m_p = js::soft::path_at(t, q, m);
#define D16_PM m_p
// 2v. a path in pieces (the body header's D16_BODY_PATH_PIECES: a case with PIECES' arrays). A point that is on its muscle's path over
// part of a coordinate only, and a point whose place is a curve of several polynomials, make a muscle's path another one on each side of a
// value of that coordinate. The case holds each such path whole, as a list of fixed and moving sites with its own joint entries, all over
// the muscle's one row of dofs: number 0 at the muscle's own index, the others from sw_path[m] on. A switch adds its step to the number
// from its value on, so the number is found from q alone and the length, the row and their derivatives are the plain path's. At a
// switch the length is continuous where the point's own curve is; where a point leaves the path it is as continuous as the source's.
template <class S, class P> DN_HOST_DEVICE int path_at(const MuscleTables<P>& t, const S* q, int m) {
  int k = 0;
  for (int i = t.sw_off[m]; i < t.sw_off[m + 1]; ++i)
    if (q[t.sw_q[i]] >= t.sw_at[i]) k += t.sw_add[i];
  return k == 0 ? m : t.sw_path[m] + k - 1;
}
// the rate of slot b's joint over its master's coordinate qm, where the joint is on a curve (body_cpl_coef holds every other coupling)
template <class S, class P> DN_HOST_DEVICE void curve_rate(const int* off, const P* rows, int b, const S& qm, S& rate) {
  const int n = off[b + 1] - off[b];
  if (n > 0) rate = curve14<S>(rows + kCurveWords * off[b], n, qm).d1;
}
#else
#define D16_PP_ELSE(a, b) b
#define D16_PP(...)
#define D16_PP_ARG(last, ...) last
#define D16_PP_AT(t, q, m)
#define D16_PM m
#endif
template <int NS, class S, class P, class MV>
DN_HOST_DEVICE S muscle_path(const MuscleTables<P>& t, const MV& mv, const kin::Pose<S>* pose, const S* q, int m,
                                   so3::Vec3<S>* p, D16_PE_ARG(int& n, PolyEval<S>* pe = nullptr)) {
  D16_PP_AT(t, q, m) const int s0 = t.site_off[D16_PM];
  n = t.site_off[D16_PM + 1] - s0;
  assert(n >= 2 && n <= NS);
#if defined(D16_BODY_PATH_POLY)
  if (t.pp_off[m + 1] > t.pp_off[m]) {   // section 2p: the polynomial's length, no polyline; pe: its derivatives too, for the row
    n = 0;
    if (!pe) return path_poly<S>(t, mv, q, m);
    path_poly_eval<S>(t, mv, q, m, true, *pe);
    return pe->L;
  }
#endif
  p[0] = muscle_site_world<S>(t, mv, pose, q, s0);
  S L = S(0);
  JS_MUS_UNROLL
  for (int j = 1; j < NS; ++j) {
    if (j < n) {
      p[j] = muscle_site_world<S>(t, mv, pose, q, s0 + j);
      L = L + so3::norm(so3::sub(p[j], p[j - 1]));
    }
  }
  return L;
}

// g_j = dl/dp_j for the polyline p[0..n)
template <int NS, class S>
DN_HOST_DEVICE void muscle_path_grad(const so3::Vec3<S>* p, int n, so3::Vec3<S>* g) {
  JS_MUS_UNROLL
  for (int j = 0; j < NS; ++j)
    if (j < n) g[j] = so3::Vec3<S>{S(0), S(0), S(0)};
  JS_MUS_UNROLL
  for (int s = 0; s < NS - 1; ++s) {
    if (s < n - 1) {
      so3::Vec3<S> d = so3::sub(p[s + 1], p[s]);
      so3::Vec3<S> u = so3::scale(d, gmath::fdiv(S(1), so3::norm(d)));
      g[s] = so3::sub(g[s], u);
      g[s + 1] = so3::add(g[s + 1], u);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. the moment-arm row r[0..nd) on the muscle's dofs row_dof[row_off[m] ..]. Slot order: joint entries in ascending
// body order, then moving sites in site order.
template <int NS, int KD, class S, class P, class MV>
DN_HOST_DEVICE int muscle_row(const MuscleTables<P>& t, const MV& mv, const kin::Pose<S>* pose, const S* q, int m,
                                    const so3::Vec3<S>* p, const so3::Vec3<S>* g, int n, D16_PE_ARG(S* r, const PolyEval<S>* pe = nullptr)) {
  using V = so3::Vec3<S>;
  D16_PP_AT(t, q, m) const int nd = t.row_off[m + 1] - t.row_off[m];
  assert(nd <= KD);
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k)
    if (k < nd) r[k] = S(0);
#if defined(D16_BODY_PATH_POLY)
  if (t.pp_off[m + 1] > t.pp_off[m]) { path_poly_row<KD, S>(t, mv, q, m, r, pe); return nd; }   // section 2p: the polynomial's row
#endif
  for (int e = t.jent_off[D16_PM]; e < t.jent_off[D16_PM + 1]; ++e) {
    const int b = t.jent_body[e], mask = t.jent_mask[e], slot = t.jent_slot[e];
    const kin::Pose<S>& pb = pose[b];
    const int jt = t.body_jtype[b];
    S scale = S(1);
    if (t.body_cpl_qadr[b] >= 0) {   // coupled: theta = poly(q_master), d theta / d q_master
      const P* c = t.body_cpl_coef + 5 * b;
      const S qm = q[t.body_cpl_qadr[b]];
      scale = S(c[1]) + qm * (S(2) * S(c[2]) + qm * (S(3) * S(c[3]) + qm * S(4) * S(c[4]))); D16_PP(curve_rate<S>(t.crv_off, t.crv, b, qm, scale);)
    }
    if (jt == kMJSlide) {
      V f{S(0), S(0), S(0)};
      JS_MUS_UNROLL
      for (int j = 0; j < NS; ++j)
        if (j < n && ((mask >> j) & 1)) f = so3::add(f, g[j]);
      const P* ax = t.body_jaxis + 3 * b;
      const V a = so3::quat_rotate(pb.q, V{S(ax[0]), S(ax[1]), S(ax[2])});
      row_axpy<KD>(r, slot, scale, so3::dot(a, f));
      continue;
    }
    V mom{S(0), S(0), S(0)};
    JS_MUS_UNROLL
    for (int j = 0; j < NS; ++j)
      if (j < n && ((mask >> j) & 1)) mom = so3::add(mom, so3::cross(so3::sub(p[j], pb.p), g[j]));
    if (jt == kMJHinge) {
      const P* ax = t.body_jaxis + 3 * b;
      const V a = so3::quat_rotate(pb.q, V{S(ax[0]), S(ax[1]), S(ax[2])});
      row_axpy<KD>(r, slot, scale, so3::dot(a, mom));
    } else {
      assert(jt == kMJBall);   // the free root is always a common joint, never an entry
      const V ml = so3::quat_rotate(so3::quat_conj(pb.q), mom);
      row_add<KD>(r, slot, ml.x);
      row_add<KD>(r, slot + 1, ml.y);
      row_add<KD>(r, slot + 2, ml.z);
    }
  }
  const int s0 = t.site_off[D16_PM];
  JS_MUS_UNROLL
  for (int j = 0; j < NS; ++j) {
    if (j >= n) continue;
    const int s = s0 + j;
    if (!t.site_moving[s]) continue;
    const P* c = t.site_coef + 15 * s;
    const S th = q[t.site_cdof_q[s]];
#if defined(D16_BODY_MSITE_RANGE)
    { S th_h = th; if (!msite_hold<S>(t, mv, s, th_h) && MSITE_PLANT != 2) continue; }   // outside the interval: off' = 0
#endif
    S dx = S(4) * S(mv.at(kFieldMuscleSite, c + 12)), dy = S(4) * S(mv.at(kFieldMuscleSite, c + 13)),
      dz = S(4) * S(mv.at(kFieldMuscleSite, c + 14));
    for (int k = 3; k >= 1; --k) {
      dx = dx * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k));
      dy = dy * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 1));
      dz = dz * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 2));
    }
    const V slide = so3::quat_rotate(pose[t.site_body[s]].q, V{dx, dy, dz});
    row_add<KD>(r, t.site_slot[s], so3::dot(g[j], slide));
  }
  return nd;
}

// muscle_row with one cross product per joint entry: an entry's moment
// sum_{j in M} (p_j - c) x g_j is formed as P(M) - c x G(M), with P(M) = sum_{j in M} p_j x g_j and G(M) = sum_{j in M} g_j.
// P and G are formed once per run of equal masks along the entry order (p_j x g_j inside the sum: no per-site array,
// which cost residency in an earlier form). The same math as
// muscle_row with different rounding (the parity path keeps muscle_row); the slide branch's sum G(M) is muscle_row's, bitwise.
template <int NS, int KD, class S, class P, class MV>
DN_HOST_DEVICE int muscle_row_ms(const MuscleTables<P>& t, const MV& mv, const kin::Pose<S>* pose, const S* q, int m,
                                       const so3::Vec3<S>* p, const so3::Vec3<S>* g, int n, D16_PE_ARG(S* r, const PolyEval<S>* pe = nullptr)) {
  using V = so3::Vec3<S>;
  D16_PP_AT(t, q, m) const int nd = t.row_off[m + 1] - t.row_off[m];
  assert(nd <= KD);
  JS_MUS_UNROLL
  for (int k = 0; k < KD; ++k)
    if (k < nd) r[k] = S(0);
#if defined(D16_BODY_PATH_POLY)
  if (t.pp_off[m + 1] > t.pp_off[m]) { path_poly_row<KD, S>(t, mv, q, m, r, pe); return nd; }   // section 2p: the polynomial's row
#endif
  int last = -1;
  V Pm{S(0), S(0), S(0)}, Gm{S(0), S(0), S(0)};
  for (int e = t.jent_off[D16_PM]; e < t.jent_off[D16_PM + 1]; ++e) {
    const int b = t.jent_body[e], mask = t.jent_mask[e], slot = t.jent_slot[e];
    if (mask != last) {
      Pm = V{S(0), S(0), S(0)}; Gm = V{S(0), S(0), S(0)};
      JS_MUS_UNROLL
      for (int j = 0; j < NS; ++j)
        if (j < n && ((mask >> j) & 1)) { Pm = so3::add(Pm, so3::cross(p[j], g[j])); Gm = so3::add(Gm, g[j]); }
      last = mask;
    }
    const kin::Pose<S>& pb = pose[b];
    const int jt = t.body_jtype[b];
    S scale = S(1);
    if (t.body_cpl_qadr[b] >= 0) {   // coupled: theta = poly(q_master), d theta / d q_master
      const P* c = t.body_cpl_coef + 5 * b;
      const S qm = q[t.body_cpl_qadr[b]];
      scale = S(c[1]) + qm * (S(2) * S(c[2]) + qm * (S(3) * S(c[3]) + qm * S(4) * S(c[4]))); D16_PP(curve_rate<S>(t.crv_off, t.crv, b, qm, scale);)
    }
    if (jt == kMJSlide) {
      const P* ax = t.body_jaxis + 3 * b;
      const V a = so3::quat_rotate(pb.q, V{S(ax[0]), S(ax[1]), S(ax[2])});
      row_axpy<KD>(r, slot, scale, so3::dot(a, Gm));
      continue;
    }
    const V mom = so3::sub(Pm, so3::cross(pb.p, Gm));
    if (jt == kMJHinge) {
      const P* ax = t.body_jaxis + 3 * b;
      const V a = so3::quat_rotate(pb.q, V{S(ax[0]), S(ax[1]), S(ax[2])});
      row_axpy<KD>(r, slot, scale, so3::dot(a, mom));
    } else {
      assert(jt == kMJBall);
      const V ml = so3::quat_rotate(so3::quat_conj(pb.q), mom);
      row_add<KD>(r, slot, ml.x);
      row_add<KD>(r, slot + 1, ml.y);
      row_add<KD>(r, slot + 2, ml.z);
    }
  }
  const int s0 = t.site_off[D16_PM];
  JS_MUS_UNROLL
  for (int j = 0; j < NS; ++j) {
    if (j >= n) continue;
    const int s = s0 + j;
    if (!t.site_moving[s]) continue;
    const P* c = t.site_coef + 15 * s;
    const S th = q[t.site_cdof_q[s]];
#if defined(D16_BODY_MSITE_RANGE)
    { S th_h = th; if (!msite_hold<S>(t, mv, s, th_h) && MSITE_PLANT != 2) continue; }   // outside the interval: off' = 0
#endif
    S dx = S(4) * S(mv.at(kFieldMuscleSite, c + 12)), dy = S(4) * S(mv.at(kFieldMuscleSite, c + 13)),
      dz = S(4) * S(mv.at(kFieldMuscleSite, c + 14));
    for (int k = 3; k >= 1; --k) {
      dx = dx * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k));
      dy = dy * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 1));
      dz = dz * th + S(k) * S(mv.at(kFieldMuscleSite, c + 3 * k + 2));
    }
    const V slide = so3::quat_rotate(pose[t.site_body[s]].q, V{dx, dy, dz});
    row_add<KD>(r, t.site_slot[s], so3::dot(g[j], slide));
  }
  return nd;
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. the fibre. geyer_residual is the previous engine's mtu_residual Song branch, operation for operation, so the
// niter-40 solve below is bitwise today's mtu_solve<double> on a Geyer 2010 muscle.
// f_v multiplies the parallel elastic force as in the primary source: Geyer & Herr 2010 (IEEE TNSRE 18(3)), Appendix II, p. 8:
// "Fm = Fse = Fce + Fpe - Fbe", "Fpe = Fmax((lce - lopt)/(lopt eps_pe))^2 fv(vce) with the PE reference strain eps_pe = w", which "allows
// to rewrite fv(vce) = (Fse + Fbe)/(A Fmax fl(lce) + F*pe)" (checked against the paper's PDF). The beta * v0 fibre damping term
// is this law's addition (the muscle's beta_damp), not the paper's.
template <class S>
DN_HOST_DEVICE S geyer_residual(S l_ce, S l_mtu, S l_ce_prev, S A, S dt, const GeyerPar<S>& p, S* dR) {
  S l_se0 = (l_mtu - l_ce) / p.lslack;
  S l0 = l_ce / p.lopt;
  S v0 = (l_ce - l_ce_prev) / (dt * (p.vmax * p.lopt));
  S dse, dpe, dbe, dfl, dfv;
  S f_se = gmath::f_p0(l_se0, p.eref, &dse);
  S f_pe = gmath::f_pe0(l0, p.pe_rest, p.pe_eps, &dpe);
  S f_be = gmath::f_p0_ext(l0, S(0.5) * p.W, S(1) - p.W, &dbe);
  S f_l = gmath::f_lce0(l0, p.C, p.W, &dfl);
  S f_v = gmath::f_vce0(v0, p.K, p.N, &dfv);
  if (dR) {
    S d_se = dse * (S(-1) / p.lslack) + dbe * (S(1) / p.lopt);
    S d_fib = f_v * (dpe + A * dfl) * (S(1) / p.lopt)
            + dfv * (S(1) / (dt * (p.vmax * p.lopt))) * (f_pe + A * f_l)
            + p.beta * (S(1) / (dt * (p.vmax * p.lopt)));
    *dR = d_se - d_fib;
  }
  return (f_se + f_be) - (f_v * (f_pe + A * f_l) + p.beta * v0);
}

// mtu_solve's Song rigid-tendon closed form: l_ce = l_mtu - l_slack, nothing to solve (and, as today, no beta term).
// rigid = 2 (D16_RIGID2_ON): the same with the old engine's fix, f + beta v0 and F floored at 0, in its order.
template <class S>
DN_HOST_DEVICE S geyer_rigid(S l_mtu, S l_ce_prev, S A, S dt, const GeyerPar<S>& p, S* F) {
  S l_ce = l_mtu - p.lslack;
  S l0 = l_ce / p.lopt, v0 = (l_ce - l_ce_prev) / (dt * (p.vmax * p.lopt));
  S f = gmath::f_vce0(v0, p.K, p.N) * (gmath::f_pe0(l0, p.pe_rest, p.pe_eps) + A * gmath::f_lce0(l0, p.C, p.W))
      - gmath::f_p0_ext(l0, S(0.5) * p.W, S(1) - p.W);
#ifdef D16_RIGID2_ON
  if (p.rigid == 2) {
    f = f + p.beta * v0;
    const S F2 = p.fmax * f;
    *F = F2 > S(0) ? F2 : S(0);
    return l_ce;
  }
#endif
  *F = p.fmax * f;
  return l_ce;
}

// The Newton from the warm start; tol 0 runs niter iterations (today's production), tol > 0 stops at |R| < tol.
// Returns l_ce; F and the iteration count out.
template <class S>
DN_HOST_DEVICE S muscle_fiber(S l_mtu, S l_ce_prev, S A, S dt, const GeyerPar<S>& p, int niter, S tol, S* F,
                                    int* iters = nullptr) {
  if (p.rigid) {
    if (iters) *iters = 0;
    return geyer_rigid<S>(l_mtu, l_ce_prev, A, dt, p, F);
  }
  S l_ce = l_ce_prev, dR = S(1);
  int it = 0;
  for (; it < niter; ++it) {
    S R = geyer_residual(l_ce, l_mtu, l_ce_prev, A, dt, p, &dR);
    if (R == S(0)) break;
    if (tol > S(0) && R < tol && R > -tol) break;
    l_ce = l_ce - R / dR;
  }
  if (iters) *iters = it;
  *F = p.fmax * gmath::f_p0((l_mtu - l_ce) / p.lslack, p.eref);
  return l_ce;
}

// The fibre's tangent by the IFT at a converged primal root lce (a plain scalar): the derivative the adjoint computes.
// SD is a forward-mode Dual; the branches are the primal's (the Dual compares its value).
template <class SD, class S>
DN_HOST_DEVICE SD muscle_fiber_ift(S lce, SD l_mtu, SD l_ce_prev, SD A, S dt, const GeyerPar<SD>& p, SD* F) {
  if (p.rigid) return geyer_rigid<SD>(l_mtu, l_ce_prev, A, SD(dt), p, F);
  SD dR;
  SD R = geyer_residual<SD>(SD(lce), l_mtu, l_ce_prev, A, SD(dt), p, &dR);
  SD l_ce = SD(lce);
  for (int i = 0; i < int(sizeof(l_ce.d) / sizeof(l_ce.d[0])); ++i) l_ce.d[i] = -R.d[i] / dR.v;
  *F = p.fmax * gmath::f_p0((l_mtu - l_ce) / p.lslack, p.eref);
  return l_ce;
}

// The f32 path: Newton in the normalized velocity x = (l_ce - l_ce_prev) / (dt v_max l_opt) (mtu_residual_x's Song
// branch, fiber_reparam), which keeps the update resolvable in f32.
template <class S>
DN_HOST_DEVICE S geyer_residual_x(S x, S l_mtu, S l_ce_prev, S A, S dt, const GeyerPar<S>& p, S* dR_dx) {
  S dtv = dt * (p.vmax * p.lopt);
  S l_ce = l_ce_prev + x * dtv;
  S l_se0 = (l_mtu - l_ce) / p.lslack;
  S l0 = l_ce / p.lopt;
  S dse, dpe, dbe, dfl, dfv;
  S f_se = gmath::f_p0(l_se0, p.eref, &dse);
  S f_pe = gmath::f_pe0(l0, p.pe_rest, p.pe_eps, &dpe);
  S f_be = gmath::f_p0_ext(l0, S(0.5) * p.W, S(1) - p.W, &dbe);
  S f_l = gmath::f_lce0(l0, p.C, p.W, &dfl);
  S f_v = gmath::f_vce0(x, p.K, p.N, &dfv);
  if (dR_dx) {
    S d_se = dse * (-dtv / p.lslack) + dbe * (dtv / p.lopt);
    S d_fib = f_v * (dpe + A * dfl) * (dtv / p.lopt) + dfv * (f_pe + A * f_l) + p.beta;
    *dR_dx = d_se - d_fib;
  }
  return (f_se + f_be) - (f_v * (f_pe + A * f_l) + p.beta * x);
}

template <class S>
DN_HOST_DEVICE S muscle_fiber_x(S l_mtu, S l_ce_prev, S A, S dt, const GeyerPar<S>& p, int niter, S tol, S* F,
                                      int* iters = nullptr) {
  if (p.rigid) return muscle_fiber<S>(l_mtu, l_ce_prev, A, dt, p, 0, S(0), F, iters);
  S dtv = dt * (p.vmax * p.lopt);
  S x = S(0), dR_dx = S(1);
  int it = 0;
  for (; it < niter; ++it) {
    S R = geyer_residual_x(x, l_mtu, l_ce_prev, A, dt, p, &dR_dx);
    if (R == S(0)) break;
    if (tol > S(0) && R < tol && R > -tol) break;
    x = x - R / dR_dx;
  }
  if (iters) *iters = it;
  S l_ce = l_ce_prev + x * dtv;
  *F = p.fmax * gmath::f_p0((l_mtu - l_ce) / p.lslack, p.eref);
  return l_ce;
}

#ifdef JS_MUS_MILLARD
// ---------------------------------------------------------------------------------------------------------------------
// 4m. The Millard 2013 fibre (Millard, Uchida, Seth, Delp 2013, J Biomech Eng 135:021005), backward Euler in l_ce:
//   R(l_ce) = f_T(l_T / l_s) - cos(phi) [A f_L(l0) f_V(v0) + f_PE(a_m l0 + b_m) + beta v0],  F = F_max f_T(l_T / l_s)
// with fixed-width pennation (sin(phi) = h / l_ce, clamped at sin(phi_max)) and l_T = l_mtu - l_ce cos(phi): the previous engine's
// millard_eval, mtu_solve and mtu_solve_vjp, operation for operation, so a niter-N solve here is bitwise mtu_solve<double>'s
// on the same muscle. The curves are the loader's baked quintic-Hermite tables (the previous engine's curve-table evaluator,
// the same arithmetic on the tables' interleaved layout). S is the arithmetic type (T, or a forward-mode Dual for the IFT);
// P the tables'.
enum MCurve : int { kMCurveAFL = 0, kMCurvePFL = 1, kMCurveTFL = 2, kMCurveFV = 3 };   // dnmodel.h's push order

// the primal value of a scalar or a Dual (whose .v is the value)
DN_HOST_DEVICE inline double mus_prim(double x) { return x; }
DN_HOST_DEVICE inline float mus_prim(float x) { return x; }
template <class S> DN_HOST_DEVICE auto mus_prim(const S& x) -> decltype(mus_prim(x.v)) { return mus_prim(x.v); }

// a model-level table value (shared by every world): read-only cached on the device
template <class P> DN_HOST_DEVICE inline P mus_ldg(const P* p) {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

template <class S> struct MillardPar {
  S fmax, lopt, lslack, vmax, beta, pen_h, lce_min, pfl_a, pfl_b, sinmax;
  int rigid, set, pfl;   // pfl: the passive curve's index (MuscleTables::pfl_curve)
#if defined(JS_MUS_ACT_LAW)
  S vrest;               // MuscleTables::act_vrest
#endif
};

template <class S, class P, class MV>
DN_HOST_DEVICE MillardPar<S> millard_par(const MuscleTables<P>& t, const MV& mv, int m) {
  MillardPar<S> p;
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(P) == 4) {   // the record's last 48 bytes (mv.row: the fields' run)
    const float4* r = reinterpret_cast<const float4*>(mv.row(kFieldMuscleCurve, t.mus_rec)) + 4 * m;
    const float4 a = __ldg(r + 1), b = __ldg(r + 2), c = __ldg(r + 3);
    p.fmax = S(a.x); p.lopt = S(a.y); p.lslack = S(a.z); p.vmax = S(a.w);
    p.beta = S(b.x); p.pen_h = S(b.y); p.lce_min = S(b.z); p.pfl_a = S(b.w);
    p.pfl_b = S(c.x); p.sinmax = S(c.y);
    const int w = __float_as_int(c.w);
#if defined(JS_MUS_ACT_LAW)   // the word holds act_vrest (positive), its sign the rigid flag
    p.rigid = c.z < 0.0f; p.vrest = S(p.rigid ? -c.z : c.z); p.set = w & 0xfff; p.pfl = w >> 12;
#else
    p.rigid = __float_as_int(c.z); p.set = w & 0xfff; p.pfl = w >> 12;
#endif
    return p;
  }
#endif
  p.fmax = S(mv.at(kFieldMuscleFmax, t.fmax + m));
  p.lopt = S(mv.at(kFieldMuscleLopt, t.lopt + m));
  p.lslack = S(mv.at(kFieldMuscleLslack, t.lslack + m));
  p.vmax = S(mv.at(kFieldMuscleVmax, t.vmax + m));
  p.beta = S(mv.at(kFieldMuscleCurve, t.beta + m));
  p.pen_h = S(mv.at(kFieldMuscleCurve, t.pen_h + m));
  p.lce_min = S(mv.at(kFieldMuscleCurve, t.lce_min + m));
  p.pfl_a = S(mv.at(kFieldMuscleCurve, t.pfl_a + m));
  p.pfl_b = S(mv.at(kFieldMuscleCurve, t.pfl_b + m));
  p.rigid = t.rigid[m];
  p.set = t.mset[m];
  p.pfl = t.pfl_curve[m];
  p.sinmax = S(mus_ldg(t.mc_sinmax + p.set));
#if defined(JS_MUS_ACT_LAW)
  p.vrest = S(mv.at(kFieldMuscleCurve, t.act_vrest + m));
#endif
  return p;
}

// A curve's header: mc_f's eight values (x0, x1, dx, 1 / dx, the value and slope of the linear extrapolation below x0 and above x1)
// and mc_i's (first knot, knot count). On the device curve ci's header is two 16-byte loads and one 8-byte load (mc_f holds eight
// values per curve, mc_i two, from 256-byte aligned allocations).
template <class P> struct MCurveH { P x0, x1, h, inv_dx, a_y0, a_d0, a_y1, a_d1; int k0, n; };
template <class P> DN_HOST_DEVICE MCurveH<P> millard_curve_hdr(const MuscleTables<P>& t, int ci) {
  MCurveH<P> c;
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(P) == 4) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(t.mc_f) + 2 * ci), b = __ldg(reinterpret_cast<const float4*>(t.mc_f) + 2 * ci + 1);
    const int2 k = __ldg(reinterpret_cast<const int2*>(t.mc_i) + ci);
    c.x0 = a.x; c.x1 = a.y; c.h = a.z; c.inv_dx = a.w; c.a_y0 = b.x; c.a_d0 = b.y; c.a_y1 = b.z; c.a_d1 = b.w; c.k0 = k.x; c.n = k.y;
    return c;
  }
#endif
  const P* f = t.mc_f + 8 * ci;
  c.x0 = mus_ldg(f); c.x1 = mus_ldg(f + 1); c.h = mus_ldg(f + 2); c.inv_dx = mus_ldg(f + 3);
  c.a_y0 = mus_ldg(f + 4); c.a_d0 = mus_ldg(f + 5); c.a_y1 = mus_ldg(f + 6); c.a_d1 = mus_ldg(f + 7);
  c.k0 = mus_ldg(t.mc_i + 2 * ci); c.n = mus_ldg(t.mc_i + 2 * ci + 1);
  return c;
}
// a cell's two knots (k and k + 1): from the knot table (MKnotTab) or from the cell records (MKnotCell, on the device two 16-byte loads)
template <class P> struct MKnots { P y_i, d_i, e_i, y_j, d_j, e_j; };
template <class P> struct MKnotTab {
  const P* knot;
  DN_HOST_DEVICE MKnots<P> operator()(int k) const {
    const P* kn = knot + 3 * k;
    return {mus_ldg(kn), mus_ldg(kn + 1), mus_ldg(kn + 2), mus_ldg(kn + 3), mus_ldg(kn + 4), mus_ldg(kn + 5)};
  }
};
template <class P> struct MKnotCell {
  const P* cell;
  DN_HOST_DEVICE MKnots<P> operator()(int k) const {
#if defined(__CUDA_ARCH__)
    if constexpr (sizeof(P) == 4) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(cell) + 2 * k), b = __ldg(reinterpret_cast<const float4*>(cell) + 2 * k + 1);
      return {a.x, a.y, a.z, a.w, b.x, b.y};
    }
#endif
    const P* c = cell + 8 * k;
    return {mus_ldg(c), mus_ldg(c + 1), mus_ldg(c + 2), mus_ldg(c + 3), mus_ldg(c + 4), mus_ldg(c + 5)};
  }
};

// the curve at x from its header and knots: value and slope (curve_table_eval's arithmetic, operation for operation; either output
// may be null)
template <class S, class P, class KN>
DN_HOST_DEVICE void millard_curve_eval(const MCurveH<P>& c, const KN& knots, S x, S* y, S* dydx) {
  if (mus_prim(x) <= c.x0) {                        // linear extrapolation, exact (the branches compare the primal)
    const S a_y0 = S(c.a_y0), a_d0 = S(c.a_d0);
    if (y) *y = a_y0 + a_d0 * (x - S(c.x0));
    if (dydx) *dydx = a_d0;
    return;
  }
  if (mus_prim(x) >= c.x1) {
    const S a_y1 = S(c.a_y1), a_d1 = S(c.a_d1);
    if (y) *y = a_y1 + a_d1 * (x - S(c.x1));
    if (dydx) *dydx = a_d1;
    return;
  }
  const S inv_dx = S(c.inv_dx);
  const S s = (x - S(c.x0)) * inv_dx;
  int i = static_cast<int>(mus_prim(s));            // floor for s >= 0, which holds here
  if (i < 0) i = 0;
  if (i > c.n - 2) i = c.n - 2;
  const S u = s - S(static_cast<P>(i));
  const S u2 = u * u, u3 = u2 * u, u4 = u3 * u, u5 = u4 * u;
  const S h = S(c.h);
  const MKnots<P> kn = knots(c.k0 + i);
  const S y_i = S(kn.y_i), y_j = S(kn.y_j);
  const S d_i = S(kn.d_i), d_j = S(kn.d_j);
  const S e_i = S(kn.e_i), e_j = S(kn.e_j);
  if (y) {
    const S H0 = S(1) - S(10) * u3 + S(15) * u4 - S(6) * u5;
    const S H1 = u - S(6) * u3 + S(8) * u4 - S(3) * u5;
    const S H2 = S(0.5) * u2 - S(1.5) * u3 + S(1.5) * u4 - S(0.5) * u5;
    const S G0 = S(10) * u3 - S(15) * u4 + S(6) * u5;
    const S G1 = -S(4) * u3 + S(7) * u4 - S(3) * u5;
    const S G2 = S(0.5) * u3 - u4 + S(0.5) * u5;
    *y = H0 * y_i + H1 * h * d_i + H2 * h * h * e_i + G0 * y_j + G1 * h * d_j + G2 * h * h * e_j;
  }
  if (dydx) {
    const S P0 = -S(30) * u2 + S(60) * u3 - S(30) * u4;
    const S P1 = S(1) - S(18) * u2 + S(32) * u3 - S(15) * u4;
    const S P2 = u - S(4.5) * u2 + S(6) * u3 - S(2.5) * u4;
    const S Q0 = S(30) * u2 - S(60) * u3 + S(30) * u4;
    const S Q1 = -S(12) * u2 + S(28) * u3 - S(15) * u4;
    const S Q2 = S(1.5) * u2 - S(4) * u3 + S(2.5) * u4;
    *dydx = (P0 * y_i + Q0 * y_j) * inv_dx + P1 * d_i + Q1 * d_j + (P2 * e_i + Q2 * e_j) * h;
  }
}
// curve ci at x from the tables
template <class S, class P>
DN_HOST_DEVICE void millard_curve_i(const MuscleTables<P>& t, int ci, S x, S* y, S* dydx) {
  millard_curve_eval<S>(millard_curve_hdr(t, ci), MKnotTab<P>{t.mc_knot}, x, y, dydx);
}
// curve c of set k
template <class S, class P>
DN_HOST_DEVICE void millard_curve(const MuscleTables<P>& t, int k, int c, S x, S* y, S* dydx) {
  millard_curve_i<S>(t, 4 * k + c, x, y, dydx);
}

// The four curves a muscle reads (its set's tendon, active force-length and force-velocity curves, and its passive curve), cv(c, x,
// y, dydx) for c a kMCurve*. MCurvesTab reads each lookup's header and knots from the tables (the CPU references). MCurvesRec holds
// the four headers, read once per muscle, and reads the knots from the cell records (the GPU kernels: a Newton iteration then loads
// only its cells). The same values reach the same arithmetic (millard_curve_eval).
template <class P> struct MCurvesTab {
  const MuscleTables<P>& t;
  int set, pfl;
  template <class S> DN_HOST_DEVICE void operator()(int c, S x, S* y, S* dydx) const {
    millard_curve_i<S>(t, c == kMCurvePFL ? pfl : 4 * set + c, x, y, dydx);
  }
};
template <class P> struct MCurvesRec {
  MCurveH<P> h[4];   // kMCurve* order
  const P* cell;
  template <class S> DN_HOST_DEVICE void operator()(int c, S x, S* y, S* dydx) const {
    millard_curve_eval<S>(h[c], MKnotCell<P>{cell}, x, y, dydx);
  }
};
template <class P, class S> DN_HOST_DEVICE MCurvesRec<P> millard_curves(const MuscleTables<P>& t, const MillardPar<S>& p) {
  MCurvesRec<P> r;
  JS_MUS_UNROLL
  for (int c = 0; c < 4; ++c) r.h[c] = millard_curve_hdr(t, c == kMCurvePFL ? p.pfl : 4 * p.set + c);
  r.cell = t.mc_cell;
  return r;
}
// MCurvesLook: the forward kernel's view, which reads a lookup's header at the lookup (its two 16-byte and one 8-byte loads issued
// together, and on the device kept there: held across the fibre Newton, the four headers cost the kernel 40 registers and a quarter of
// its worlds per SM). The same values and arithmetic as MCurvesRec.
#if defined(__CUDA_ARCH__)
__device__ __forceinline__ float4 mus_ld4_here(const float4* p) {   // ld.global.nc, not moved out of its loop (asm volatile)
  float4 r;
  asm volatile("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ int2 mus_ld2i_here(const int2* p) {
  int2 r;
  asm volatile("ld.global.nc.v2.s32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
#endif
template <class P> struct MCurvesLook {
  const MuscleTables<P>& t;
  int set, pfl;
  DN_HOST_DEVICE MCurveH<P> hdr(int c) const {
    const int ci = c == kMCurvePFL ? pfl : 4 * set + c;
#if defined(__CUDA_ARCH__)
    if constexpr (sizeof(P) == 4) {
      MCurveH<P> h;
      const float4 a = mus_ld4_here(reinterpret_cast<const float4*>(t.mc_f) + 2 * ci), b = mus_ld4_here(reinterpret_cast<const float4*>(t.mc_f) + 2 * ci + 1);
      const int2 k = mus_ld2i_here(reinterpret_cast<const int2*>(t.mc_i) + ci);
      h.x0 = a.x; h.x1 = a.y; h.h = a.z; h.inv_dx = a.w; h.a_y0 = b.x; h.a_d0 = b.y; h.a_y1 = b.z; h.a_d1 = b.w; h.k0 = k.x; h.n = k.y;
      return h;
    }
#endif
    return millard_curve_hdr(t, ci);
  }
  template <class S> DN_HOST_DEVICE void operator()(int c, S x, S* y, S* dydx) const {
    millard_curve_eval<S>(hdr(c), MKnotCell<P>{t.mc_cell}, x, y, dydx);
  }
};

// solve.h's MillardEval: the residual, its dR/dl_ce and the partials the IFT reads, at one l_ce
template <class S> struct MillardEvalM {
  S cos_phi, sin_phi, dphi;      // pennation and dphi/dl_ce
  S l_T, dlT, dcos;              // tendon length, dl_T/dl_ce, dcos(phi)/dl_ce
  S l0, v0, dtv;                 // normalized fibre length, normalized velocity, dt v_max l_opt
  S f_se, d_se;                  // tendon curve: value and slope in l_T / l_s
  S f_l, d_l, f_pe, d_pe;        // active and passive F-L: value and slope in l0
  S f_v, d_v;                    // F-V: value and slope in v0
  S fib;                         // A f_L f_V + f_PE + beta v0
  S R, dR;                       // residual and dR/dl_ce
  S sn;                          // dR/dl_mtu = d_se / l_s
};

// pennation at l_ce (solve.h millard_eval's block): cos, sin and dphi/dl_ce
template <class S>
DN_HOST_DEVICE void millard_pennation(S l_ce, const MillardPar<S>& p, S& cos_phi, S& sin_phi, S& dphi) {
  using so3::js_sqrt;
  cos_phi = S(1); sin_phi = S(0); dphi = S(0);
  if (p.pen_h > S(0)) {
    S sp = p.pen_h / l_ce;
    if (sp > p.sinmax) {
      sp = p.sinmax;                                // phi_max clamp; dphi stays 0 while it is active
    } else {
      const S r = S(1) - sp * sp;
      dphi = -(sp / l_ce) / (r > S(0) ? js_sqrt(r) : S(1));
    }
    sin_phi = sp;
    cos_phi = js_sqrt(S(1) - sp * sp);
  }
}

template <class S, class CV>
DN_HOST_DEVICE MillardEvalM<S> millard_eval_c(const CV& cv, S l_ce, S l_mtu, S l_ce_prev, S A, S dt, const MillardPar<S>& p) {
  MillardEvalM<S> e;
  e.l0 = l_ce / p.lopt;
#if defined(JS_MUS_ACT_LAW)   // the speed limit at this activation
  e.dtv = dt * (p.vmax * p.lopt * (p.vrest + (S(1) - p.vrest) * A));
#else
  e.dtv = dt * (p.vmax * p.lopt);
#endif
  e.v0 = (l_ce - l_ce_prev) / e.dtv;
  millard_pennation<S>(l_ce, p, e.cos_phi, e.sin_phi, e.dphi);
  e.l_T = l_mtu - l_ce * e.cos_phi;
  e.dlT = l_ce * e.sin_phi * e.dphi - e.cos_phi;
  e.dcos = -e.sin_phi * e.dphi;
  cv(kMCurveTFL, e.l_T / p.lslack, &e.f_se, &e.d_se);
  cv(kMCurveAFL, e.l0, &e.f_l, &e.d_l);
  cv(kMCurvePFL, p.pfl_a * e.l0 + p.pfl_b, &e.f_pe, &e.d_pe);   // the muscle's passive curve (own: a = 1, b = 0)
  e.d_pe = e.d_pe * p.pfl_a;
  cv(kMCurveFV, e.v0, &e.f_v, &e.d_v);
  e.fib = A * e.f_l * e.f_v + e.f_pe + p.beta * e.v0;
  const S d_fib = A * (e.d_l * e.f_v / p.lopt + e.f_l * e.d_v / e.dtv) + e.d_pe / p.lopt + p.beta / e.dtv;
  e.sn = e.d_se / p.lslack;
  e.R = e.f_se - e.cos_phi * e.fib;
  e.dR = e.d_se * (e.dlT / p.lslack) - (e.dcos * e.fib + e.cos_phi * d_fib);
  return e;
}
template <class S, class P>
DN_HOST_DEVICE MillardEvalM<S> millard_eval(const MuscleTables<P>& t, S l_ce, S l_mtu, S l_ce_prev, S A, S dt,
                                                  const MillardPar<S>& p) {
  return millard_eval_c<S>(MCurvesTab<P>{t, p.set, p.pfl}, l_ce, l_mtu, l_ce_prev, A, dt, p);
}

// the tendon force at (l_mtu, l_ce): F_max f_T(l_T / l_s), millard_eval's pennation and tendon lookup only (the same
// operations, so the same value as millard_eval's f_se; solve.h millard_force)
template <class S, class CV>
DN_HOST_DEVICE S millard_tendon_force_c(const CV& cv, S l_mtu, S l_ce, const MillardPar<S>& p) {
  S c, s, d;
  millard_pennation<S>(l_ce, p, c, s, d);
  S f;
  cv(kMCurveTFL, (l_mtu - l_ce * c) / p.lslack, &f, static_cast<S*>(nullptr));
  return p.fmax * f;
}
template <class S, class P>
DN_HOST_DEVICE S millard_tendon_force(const MuscleTables<P>& t, S l_mtu, S l_ce, const MillardPar<S>& p) {
  return millard_tendon_force_c<S>(MCurvesTab<P>{t, p.set, p.pfl}, l_mtu, l_ce, p);
}

// the rigid tendon (Eqs. 9-15; mtu_solve's Millard rigid branch): l_ce = hypot(l_mtu - l_s, h), clamped at lce_min where the
// tendon carries no force; F = F_max (A f_L f_V + f_PE + beta v0) cos(phi), floored at 0. Nothing is solved.
template <class S, class CV>
DN_HOST_DEVICE S millard_rigid_c(const CV& cv, S l_mtu, S l_ce_prev, S A, S dt, const MillardPar<S>& p, S* F) {
  using so3::js_sqrt;
  const S lt = l_mtu - p.lslack;
  S l_ce = p.pen_h > S(0) ? js_sqrt(lt * lt + p.pen_h * p.pen_h) : lt;
  bool clamped = false;
  if (!(l_ce > p.lce_min)) { l_ce = p.lce_min; clamped = true; }
  S sp = p.pen_h > S(0) ? p.pen_h / l_ce : S(0);
  if (sp > p.sinmax) sp = p.sinmax;
  const S cos_phi = js_sqrt(S(1) - sp * sp);
  const MillardEvalM<S> e = millard_eval_c<S>(cv, l_ce, l_mtu, l_ce_prev, A, dt, p);
  const S fib = A * e.f_l * e.f_v + e.f_pe + p.beta * e.v0;
  const S Fr = clamped ? S(0) : p.fmax * fib * cos_phi;
  *F = Fr > S(0) ? Fr : S(0);
  return l_ce;
}
template <class S, class P>
DN_HOST_DEVICE S millard_rigid(const MuscleTables<P>& t, S l_mtu, S l_ce_prev, S A, S dt, const MillardPar<S>& p, S* F) {
  return millard_rigid_c<S>(MCurvesTab<P>{t, p.set, p.pfl}, l_mtu, l_ce_prev, A, dt, p, F);
}

// The Newton from the warm start, every iterate projected onto [lce_min, inf) (OpenSim's estimateMuscleFiberState; a fibre
// pushed below the bound from the bound stays on it). tol 0 runs niter iterations; tol > 0 stops at |R| < tol. R_last (optional): the
// residual of the last iterate evaluated (with niter iterations run, the one before the last step).
template <class S, class CV>
DN_HOST_DEVICE S millard_fiber_c(const CV& cv, S l_mtu, S l_ce_prev, S A, S dt, const MillardPar<S>& p, int niter, S tol, S* F,
                                 int* iters = nullptr, S* R_last = nullptr) {
  if (p.rigid) {
    if (iters) *iters = 0;
    return millard_rigid_c<S>(cv, l_mtu, l_ce_prev, A, dt, p, F);
  }
  S l_ce = l_ce_prev;
  if (l_ce < p.lce_min) l_ce = p.lce_min;
#if defined(D16_CPU_STANDIN)
  S before = S(-1), R_before = S(0);   // the iterate before l_ce and its residual (-1: no fibre's length)
#endif
  int it = 0;
  for (; it < niter; ++it) {
    const MillardEvalM<S> e = millard_eval_c<S>(cv, l_ce, l_mtu, l_ce_prev, A, dt, p);
    if (R_last) *R_last = e.R;
    if (e.R == S(0)) break;
    if (tol > S(0) && e.R < tol && e.R > -tol) break;
    S next = l_ce - e.R / e.dR;
    if (next < p.lce_min) {
      if (l_ce == p.lce_min) break;                  // on the bound and still pushed below it: the fibre is AT its bound
      next = p.lce_min;
    }
#if defined(D16_CPU_STANDIN)
    // The CPU engine solves one fibre at a time, so it skips the rounds that change nothing: once an iterate comes back (itself, or the one
    // before it, in the last digit), every later round repeats. The length, the count and the last residual are those of all niter rounds
    if (next == l_ce || next == before) {
      if (next == before && (niter - it) % 2 == 0) { next = l_ce; if (R_last) *R_last = R_before; }
      l_ce = next;
      it = niter;
      break;
    }
    before = l_ce;
    R_before = e.R;
#endif
    l_ce = next;
  }
  if (iters) *iters = it;
  *F = millard_tendon_force_c<S>(cv, l_mtu, l_ce, p);
  return l_ce;
}
// The same Newton continued from the iterate l_ce (a compliant fibre after millard_fiber_c's fixed count, every iteration run) until
// |R| < tol or nmore more iterations, each the loop above's; *iters grows by the iterations run, and *F is the end's tendon force. The
// fixed count's call and this one together are that loop run to the tolerance once the fixed count is done.
template <class S, class CV>
DN_HOST_DEVICE S millard_fiber_more_c(const CV& cv, S l_mtu, S l_ce, S l_ce_prev, S A, S dt, const MillardPar<S>& p, int nmore, S tol,
                                      S* F, int* iters) {
  int it = 0;
  for (; it < nmore; ++it) {
    const MillardEvalM<S> e = millard_eval_c<S>(cv, l_ce, l_mtu, l_ce_prev, A, dt, p);
    if (e.R == S(0)) break;
    if (e.R < tol && e.R > -tol) break;
    S next = l_ce - e.R / e.dR;
    if (next < p.lce_min) {
      if (l_ce == p.lce_min) break;                  // on the bound and still pushed below it: the fibre is AT its bound
      next = p.lce_min;
    }
    l_ce = next;
  }
  *iters += it;
  *F = millard_tendon_force_c<S>(cv, l_mtu, l_ce, p);
  return l_ce;
}
template <class S, class P>
DN_HOST_DEVICE S millard_fiber(const MuscleTables<P>& t, S l_mtu, S l_ce_prev, S A, S dt, const MillardPar<S>& p, int niter,
                                     S tol, S* F, int* iters = nullptr) {
  return millard_fiber_c<S>(MCurvesTab<P>{t, p.set, p.pfl}, l_mtu, l_ce_prev, A, dt, p, niter, tol, F, iters);
}

// F from (l_mtu, l_ce): the adjoint's recompute of the forward's force (rigid: the closed form)
template <class S, class CV>
DN_HOST_DEVICE S millard_force_c(const CV& cv, S l_mtu, S l_ce, S l_ce_prev, S A, S dt, const MillardPar<S>& p) {
  if (p.rigid) { S F; (void)millard_rigid_c<S>(cv, l_mtu, l_ce_prev, A, dt, p, &F); return F; }
  return millard_tendon_force_c<S>(cv, l_mtu, l_ce, p);
}
template <class S, class P>
DN_HOST_DEVICE S millard_force(const MuscleTables<P>& t, S l_mtu, S l_ce, S l_ce_prev, S A, S dt, const MillardPar<S>& p) {
  return millard_force_c<S>(MCurvesTab<P>{t, p.set, p.pfl}, l_mtu, l_ce, l_ce_prev, A, dt, p);
}

// The fibre's VJP at the stored root lce (mtu_solve_vjp's Millard branches). Compliant: mu = (lce_bar + F_bar dF/dl_ce) / R_lce,
// l_bar = F_bar sP - mu R_l, lp_bar = -mu R_lp, A_bar = -mu R_A; at the lower bound (l_ce = lce_min with R < 0) l_ce is a
// constant and only the tendon sees l. Rigid: the closed form's chain rule; a clamped fibre and a floored force carry no
// force path. ACCUMULATES into l_bar, lp_bar and A_bar.
// millard_fiber_vjp_at: the same VJP given its evaluation e = millard_eval(t, lce, l, lp, A, dt, p), so a caller that also needs the
// tendon force reads it from e (a compliant muscle's F = F_max e.f_se, millard_tendon_force's operations) instead of evaluating the
// pennation and the tendon curve again.
#if defined(JS_MUS_ACT_LAW)
// d(A f_L f_V + f_PE + beta v0) / dA at the evaluation e: f_L f_V, and the speed limit's part, v0 falling as the limit rises
template <class S> DN_HOST_DEVICE S millard_dfib_da(const MillardEvalM<S>& e, S A, const MillardPar<S>& p) {
  const S c = S(1) - p.vrest;
  return e.f_l * e.f_v - (A * e.f_l * e.d_v + p.beta) * e.v0 * c / (p.vrest + c * A);
}
#endif
template <class S>
DN_HOST_DEVICE void millard_fiber_vjp_at(const MillardEvalM<S>& e, S lce, S l, S A, const MillardPar<S>& p, S F_bar, S lce_bar,
                                         S& l_bar, S& lp_bar, S& A_bar) {
  if (p.rigid) {
    if (!(lce > p.lce_min)) return;
    const S lt = l - p.lslack;
    const S dlce = p.pen_h > S(0) ? lt / lce : S(1);           // dl_ce/dl_mtu of the closed form
    l_bar = l_bar + lce_bar * dlce;                              // the fibre-state path
    if (!(p.fmax * e.fib * e.cos_phi > S(0))) return;           // the tendon floor: no force, no force path
    const S d_fib = A * (e.d_l * e.f_v / p.lopt + e.f_l * e.d_v / e.dtv) + e.d_pe / p.lopt + p.beta / e.dtv;
    const S dF_dlce = p.fmax * (d_fib * e.cos_phi + e.fib * e.dcos);
    l_bar = l_bar + F_bar * dF_dlce * dlce;
#if defined(JS_MUS_ACT_LAW)
    A_bar = A_bar + F_bar * p.fmax * millard_dfib_da<S>(e, A, p) * e.cos_phi;
#else
    A_bar = A_bar + F_bar * p.fmax * e.f_l * e.f_v * e.cos_phi;
#endif
    lp_bar = lp_bar + -F_bar * p.fmax * e.cos_phi * (A * e.f_l * e.d_v + p.beta) / e.dtv;
    return;
  }
  const S sP = p.fmax * e.sn;                                    // dF/dl_mtu (direct, l_ce fixed)
  if (!(lce > p.lce_min) && e.R < S(0)) {                        // the fibre AT its lower bound
    l_bar = l_bar + F_bar * sP;
    return;
  }
  const S lce_adj = lce_bar + F_bar * sP * e.dlT;                // the state path + the force-through-l_ce path
  if (e.dR == S(0)) {                                            // flat / singular root: the direct term only
    l_bar = l_bar + F_bar * sP;
    return;
  }
  const S mu = lce_adj / e.dR;
  l_bar = l_bar + (F_bar * sP - mu * e.sn);
#if defined(JS_MUS_ACT_LAW)
  A_bar = A_bar + mu * e.cos_phi * millard_dfib_da<S>(e, A, p);
#else
  A_bar = A_bar + mu * e.cos_phi * e.f_l * e.f_v;
#endif
  lp_bar = lp_bar + -mu * e.cos_phi * (A * e.f_l * e.d_v + p.beta) / e.dtv;
}
template <class S, class P>
DN_HOST_DEVICE void millard_fiber_vjp(const MuscleTables<P>& t, S lce, S l, S lp, S A, S dt, const MillardPar<S>& p, S F_bar,
                                            S lce_bar, S& l_bar, S& lp_bar, S& A_bar) {
  millard_fiber_vjp_at<S>(millard_eval<S>(t, lce, l, lp, A, dt, p), lce, l, A, p, F_bar, lce_bar, l_bar, lp_bar, A_bar);
}

// The fibre's tangent by the IFT at a converged primal root lce (the derivative millard_fiber_vjp transposes). SD is a
// forward-mode Dual; the branches are the primal's. At the bound, and at an exact dR = 0, l_ce is a constant.
template <class SD, class S, class P>
DN_HOST_DEVICE SD millard_fiber_ift(const MuscleTables<P>& t, S lce, SD l_mtu, SD l_ce_prev, SD A, S dt,
                                          const MillardPar<SD>& p, SD* F) {
  if (p.rigid) return millard_rigid<SD>(t, l_mtu, l_ce_prev, A, SD(dt), p, F);
  const MillardEvalM<SD> e = millard_eval<SD>(t, SD(lce), l_mtu, l_ce_prev, A, SD(dt), p);
  SD l_ce = SD(lce);
  const bool at_bound = !(lce > mus_prim(p.lce_min)) && mus_prim(e.R) < S(0);
  if (!at_bound && !(mus_prim(e.dR) == S(0)))
    for (int i = 0; i < int(sizeof(l_ce.d) / sizeof(l_ce.d[0])); ++i) l_ce.d[i] = -e.R.d[i] / e.dR.v;
  *F = millard_tendon_force<SD>(t, l_mtu, l_ce, p);
  return l_ce;
}
#endif  // JS_MUS_MILLARD

// ---------------------------------------------------------------------------------------------------------------------
// One lane: activation, path, row, fibre. The caller reduces tau and the wrenches in model order.
// ---------------------------------------------------------------------------------------------------------------------
// The fibre with its per-muscle reciprocals hoisted out of the Newton iteration. The same
// residual and Newton step, with a / c written a * (1 / c) for every constant c; only the rounding differs from
// geyer_residual / muscle_fiber, which stay bitwise today's mtu_solve (the parity path).
template <class S> struct GeyerInv {
  S lslack, lopt, dtvl, eref, pe_eps, hW, W;   // 1 / l_slack, 1 / l_opt, 1 / (dt v_max l_opt), 1 / e_ref, 1 / pe_eps, 1 / (W / 2), 1 / W
};
template <class S>
DN_HOST_DEVICE GeyerInv<S> geyer_inv(const GeyerPar<S>& p, S dt) {
  GeyerInv<S> i;
  i.lslack = S(1) / p.lslack; i.lopt = S(1) / p.lopt; i.dtvl = S(1) / (dt * (p.vmax * p.lopt));
  i.eref = S(1) / p.eref; i.pe_eps = S(1) / p.pe_eps; i.hW = S(1) / (S(0.5) * p.W); i.W = S(1) / p.W;
  return i;
}
template <class S>
DN_HOST_DEVICE S geyer_residual_h(S l_ce, S l_mtu, S l_ce_prev, S A, const GeyerPar<S>& p, const GeyerInv<S>& iv, S* dR) {
  S l_se0 = (l_mtu - l_ce) * iv.lslack;
  S l0 = l_ce * iv.lopt;
  S v0 = (l_ce - l_ce_prev) * iv.dtvl;
  S dse, dpe, dbe, dfl, dfv;
  S f_se = gmath::f_p0_i(l_se0, iv.eref, &dse);
  S f_pe = gmath::f_pe0_i(l0, p.pe_rest, iv.pe_eps, &dpe);
  S f_be = gmath::f_p0_ext_i(l0, iv.hW, S(1) - p.W, &dbe);
  S f_l = gmath::f_lce0_i(l0, p.C, iv.W, &dfl);
  S f_v = gmath::f_vce0(v0, p.K, p.N, &dfv);
  if (dR) {
    S d_se = dse * (-iv.lslack) + dbe * iv.lopt;
    S d_fib = f_v * (dpe + A * dfl) * iv.lopt + dfv * iv.dtvl * (f_pe + A * f_l) + p.beta * iv.dtvl;
    *dR = d_se - d_fib;
  }
  return (f_se + f_be) - (f_v * (f_pe + A * f_l) + p.beta * v0);
}
// F from (l_mtu, l_ce): the hoisted fibre's closed form (the forward returns it, the adjoint recomputes it)
template <class S>
DN_HOST_DEVICE S geyer_force_h(S l_mtu, S l_ce, const GeyerPar<S>& p, const GeyerInv<S>& iv) {
  return p.fmax * gmath::f_p0_i((l_mtu - l_ce) * iv.lslack, iv.eref);
}
template <class S>
DN_HOST_DEVICE S muscle_fiber_h(S l_mtu, S l_ce_prev, S A, S dt, const GeyerPar<S>& p, int niter, S tol, S* F,
                                      int* iters = nullptr) {
  if (p.rigid) {
    if (iters) *iters = 0;
    return geyer_rigid<S>(l_mtu, l_ce_prev, A, dt, p, F);
  }
  const GeyerInv<S> iv = geyer_inv<S>(p, dt);
  S l_ce = l_ce_prev, dR = S(1);
  int it = 0;
  for (; it < niter; ++it) {
    S R = geyer_residual_h(l_ce, l_mtu, l_ce_prev, A, p, iv, &dR);
    if (R == S(0)) break;
    if (tol > S(0) && R < tol && R > -tol) break;
    l_ce = l_ce - gmath::fdiv(R, dR);
  }
  if (iters) *iters = it;
  *F = geyer_force_h<S>(l_mtu, l_ce, p, iv);
  return l_ce;
}

template <class S, int NS, int KD> struct MuscleLaneOut {
  S a, l, lce, F;
  S r[KD];
  int nd, n, iters;
  so3::Vec3<S> p[NS], g[NS];
};

template <int NS, int KD, class S, class P, class MV>
DN_HOST_DEVICE void muscle_lane(const MuscleTables<P>& t, const MV& mv, const kin::Pose<S>* pose, const S* q,
                                      S dt, int m, S u, S a_prev, S lce_prev, int niter, S tol,
                                      MuscleLaneOut<S, NS, KD>& o) {
  o.a = muscle_activation<S>(t, mv, m, u, a_prev, dt);
  o.l = muscle_path<NS, S>(t, mv, pose, q, m, o.p, o.n);
  muscle_path_grad<NS, S>(o.p, o.n, o.g);
  o.nd = muscle_row<NS, KD, S>(t, mv, pose, q, m, o.p, o.g, o.n, o.r);
#ifdef JS_MUS_MILLARD
  if (t.law == kLawMillard) {   // the CPU references' dispatch (section 4m)
    o.lce = millard_fiber<S>(t, o.l, lce_prev, o.a, dt, millard_par<S>(t, mv, m), niter, tol, &o.F, &o.iters);
    return;
  }
#endif
  const GeyerPar<S> gp = muscle_par<S>(t, mv, m);
  o.lce = muscle_fiber<S>(o.l, lce_prev, o.a, dt, gp, niter, tol, &o.F, &o.iters);
}
// the same lane with the hoisted fibre (the GPU kernels' form)
template <int NS, int KD, class S, class P, class MV>
DN_HOST_DEVICE void muscle_lane_h(const MuscleTables<P>& t, const MV& mv, const kin::Pose<S>* pose, const S* q,
                                        S dt, int m, S u, S a_prev, S lce_prev, int niter, S tol,
                                        MuscleLaneOut<S, NS, KD>& o) {
  o.a = muscle_activation<S>(t, mv, m, u, a_prev, dt);
  o.l = muscle_path<NS, S>(t, mv, pose, q, m, o.p, o.n);
  muscle_path_grad<NS, S>(o.p, o.n, o.g);
  o.nd = muscle_row<NS, KD, S>(t, mv, pose, q, m, o.p, o.g, o.n, o.r);
#ifdef JS_MUS_MILLARD
  if (t.law == kLawMillard) {   // the CPU references' dispatch (section 4m)
    o.lce = millard_fiber<S>(t, o.l, lce_prev, o.a, dt, millard_par<S>(t, mv, m), niter, tol, &o.F, &o.iters);
    return;
  }
#endif
  const GeyerPar<S> gp = muscle_par<S>(t, mv, m);
  o.lce = muscle_fiber_h<S>(o.l, lce_prev, o.a, dt, gp, niter, tol, &o.F, &o.iters);
}
// the GPU kernels' lane (fixes 2 and 4): the hoisted fibre and muscle_row_ms
template <int NS, int KD, class S, class P, class MV>
DN_HOST_DEVICE void muscle_lane_p(const MuscleTables<P>& t, const MV& mv, const kin::Pose<S>* pose, const S* q,
                                        S dt, int m, S u, S a_prev, S lce_prev, int niter, S tol,
                                        MuscleLaneOut<S, NS, KD>& o) {
  o.a = muscle_activation<S>(t, mv, m, u, a_prev, dt);
  o.l = muscle_path<NS, S>(t, mv, pose, q, m, o.p, o.n);
  muscle_path_grad<NS, S>(o.p, o.n, o.g);
  o.nd = muscle_row_ms<NS, KD, S>(t, mv, pose, q, m, o.p, o.g, o.n, o.r);
#ifdef JS_MUS_MILLARD
  if (t.law == kLawMillard) {   // the CPU references' dispatch (section 4m)
    o.lce = millard_fiber<S>(t, o.l, lce_prev, o.a, dt, millard_par<S>(t, mv, m), niter, tol, &o.F, &o.iters);
    return;
  }
#endif
  const GeyerPar<S> gp = muscle_par<S>(t, mv, m);
  o.lce = muscle_fiber_h<S>(o.l, lce_prev, o.a, dt, gp, niter, tol, &o.F, &o.iters);
}

// tau[dof] -= F r, in the row's slot order (call per muscle in model order)
template <class S, class P>
DN_HOST_DEVICE void muscle_tau_add(const MuscleTables<P>& t, int m, S F, const S* r, S* tau) {
  const int r0 = t.row_off[m];
  for (int k = 0; k < t.row_off[m + 1] - r0; ++k) tau[t.row_dof[r0 + k]] = tau[t.row_dof[r0 + k]] - F * r[k];
}

// world wrench about the world origin per body: the site force f_j = -F g_j at p_j (call per muscle in model order; m: the path's index)
template <class S, class P>
DN_HOST_DEVICE void muscle_wrench_add(const MuscleTables<P>& t, int m, S F, const so3::Vec3<S>* p,
                                            const so3::Vec3<S>* g, int n, so3::Vec3<S>* Wf, so3::Vec3<S>* Wn) {
  const int s0 = t.site_off[m];
  for (int j = 0; j < n; ++j) {
    const int b = t.site_body[s0 + j];
    const so3::Vec3<S> f = so3::scale(g[j], -F);
    Wf[b] = so3::add(Wf[b], f);
    Wn[b] = so3::add(Wn[b], so3::cross(p[j], f));
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// The muscle VJP's per-lane pieces. The geometry's second-order part (J_r tau_bar and the ball term) is in the
// caller, which owns the poses.

template <class S, class P, class MV>
DN_HOST_DEVICE void JS_MUS_ACT_STEP_VJP(const MuscleTables<P>& t, const MV& mv, int m, S u, S a_prev, S dt,
                                                S a_new_bar, S& u_bar, S& a_prev_bar) {
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(P) == 4) {
    const float4 r = __ldg(reinterpret_cast<const float4*>(mv.row(kFieldMuscleAct, t.mus_rec)) + 4 * m);
    gmath::activation_step_vjp<S>(u, a_prev, dt, S(r.x), S(r.y), S(r.z), a_new_bar, u_bar, a_prev_bar);
    return;
  }
#endif
  gmath::activation_step_vjp<S>(u, a_prev, dt, S(mv.at(kFieldMuscleAct, t.tau_act + m)),
                                S(mv.at(kFieldMuscleAct, t.tau_deact + m)), S(mv.at(kFieldMuscleAct, t.tausmooth + m)),
                                a_new_bar, u_bar, a_prev_bar);
}
#if defined(JS_MUS_ACT_LAW)
// the held step's VJP: a value held at the smallest activation has no derivative; at exactly that value it has the free one's (the
// closed gates of activation_step_vjp). ACCUMULATES into u_bar and a_prev_bar.
template <class S, class P, class MV>
DN_HOST_DEVICE void muscle_activation_vjp(const MuscleTables<P>& t, const MV& mv, int m, S u, S a_prev, S dt,
                                                S a_new_bar, S& u_bar, S& a_prev_bar) {
  const S lo = muscle_act_min<S>(t, mv, m);
  const S uh = act_at_least(u, lo), ah = act_at_least(a_prev, lo);
  if (muscle_activation_step<S>(t, mv, m, uh, ah, dt) < lo) return;
  S ub = S(0), ab = S(0);
  muscle_activation_step_vjp<S>(t, mv, m, uh, ah, dt, a_new_bar, ub, ab);
  if (u >= lo) u_bar = u_bar + ub;
  if (a_prev >= lo) a_prev_bar = a_prev_bar + ab;
}
#endif

// The fibre's VJP at the stored root lce (the substep's lce_new). Compliant: R(lce, l, lce_prev, A) = 0 and
// F = F_max f_p0((l - lce) / l_slack); s = dF/dl at fixed lce; w = (lce_bar - s F_bar) / R_lce; then
// l_bar = s F_bar - w R_l, lce_prev_bar = -w R_lp, A_bar = -w R_A. Rigid: l_ce = l - l_slack and F in closed form.
// ACCUMULATES into l_bar, lce_prev_bar and A_bar.
template <class S>
DN_HOST_DEVICE void muscle_fiber_vjp(S lce, S l, S lp, S A, S dt, const GeyerPar<S>& p, S F_bar, S lce_bar,
                                           S& l_bar, S& lp_bar, S& A_bar) {
  const S idtv = S(1) / (dt * (p.vmax * p.lopt));
  if (p.rigid) {   // F = F_max [f_v(v0) (f_pe(l0) + A f_l(l0)) - f_be(l0)], l0 = lce / l_opt, v0 = (lce - lp) idtv, lce = l - l_slack
    const S l0 = lce / p.lopt, v0 = (lce - lp) / (dt * (p.vmax * p.lopt));   // the forward's expression: it decides the branch
    S dpe, dfl, dbe, dfv;
    const S fpe = gmath::f_pe0(l0, p.pe_rest, p.pe_eps, &dpe), fl = gmath::f_lce0(l0, p.C, p.W, &dfl);
#ifdef D16_RIGID2_ON
    const S fbe = gmath::f_p0_ext(l0, S(0.5) * p.W, S(1) - p.W, &dbe);
#else
    (void)gmath::f_p0_ext(l0, S(0.5) * p.W, S(1) - p.W, &dbe);
#endif
    const S fv = gmath::f_vce0(v0, p.K, p.N, &dfv);
#ifdef D16_RIGID2_ON
    if (p.rigid == 2) {   // the fixed branch (DN_GEYER_RIGID_FIX): F = F_max [f_v (f_pe + A f_l) - f_be + beta v0], floored at 0
      const S fib = fv * (fpe + A * fl) - fbe + p.beta * v0;   // the forward's expression, in its order: it decides the floor
      if (!(p.fmax * fib > S(0))) { l_bar = l_bar + lce_bar; return; }   // on the floor: only the fibre-state path
      const S dF_dlce2 = p.fmax * (dfv * idtv * (fpe + A * fl) + fv * (dpe + A * dfl) / p.lopt - dbe / p.lopt + p.beta * idtv);
      const S dF_dlp2 = -p.fmax * (dfv * idtv * (fpe + A * fl) + p.beta * idtv);
      l_bar = l_bar + (F_bar * dF_dlce2 + lce_bar);
      lp_bar = lp_bar + F_bar * dF_dlp2;
      A_bar = A_bar + F_bar * (p.fmax * fv * fl);
      return;
    }
#endif
    const S dF_dlce = p.fmax * (dfv * idtv * (fpe + A * fl) + fv * (dpe + A * dfl) / p.lopt - dbe / p.lopt);
    const S dF_dlp = -p.fmax * dfv * idtv * (fpe + A * fl);
    const S dF_dA = p.fmax * fv * fl;
    l_bar = l_bar + (F_bar * dF_dlce + lce_bar);   // lce = l - l_slack: d/dl reaches F through lce and lce itself
    lp_bar = lp_bar + F_bar * dF_dlp;
    A_bar = A_bar + F_bar * dF_dA;
    return;
  }
  // the branch-deciding values with the forward's exact expressions (geyer_residual), so the adjoint takes its branches
  const S l_se0 = (l - lce) / p.lslack, l0 = lce / p.lopt, v0 = (lce - lp) / (dt * (p.vmax * p.lopt));
  S dse, dpe, dbe, dfl, dfv;
  (void)gmath::f_p0(l_se0, p.eref, &dse);
  const S fpe = gmath::f_pe0(l0, p.pe_rest, p.pe_eps, &dpe);
  (void)gmath::f_p0_ext(l0, S(0.5) * p.W, S(1) - p.W, &dbe);
  const S fl = gmath::f_lce0(l0, p.C, p.W, &dfl);
  const S fv = gmath::f_vce0(v0, p.K, p.N, &dfv);
  // R = (f_se + f_be) - (f_v (f_pe + A f_l) + beta v0)
  const S R_lce = -dse / p.lslack + dbe / p.lopt - (fv * (dpe + A * dfl) / p.lopt + dfv * idtv * (fpe + A * fl) + p.beta * idtv);
  const S R_l = dse / p.lslack;
  const S R_lp = (dfv * (fpe + A * fl) + p.beta) * idtv;
  const S R_A = -fv * fl;
  const S s = p.fmax * dse / p.lslack;   // dF/dl at fixed lce (F = F_max f_p0(l_se0))
  const S w = (lce_bar - s * F_bar) / R_lce;
  l_bar = l_bar + (s * F_bar - w * R_l);
  lp_bar = lp_bar - w * R_lp;
  A_bar = A_bar - w * R_A;
}

// muscle_fiber_vjp for the hoisted fibre: the IFT of geyer_residual_h at its root, with the branch-deciding values
// computed by the hoisted forward's expressions. The rigid closed form is not hoisted (geyer_rigid is shared).
template <class S>
DN_HOST_DEVICE void muscle_fiber_vjp_h(S lce, S l, S lp, S A, S dt, const GeyerPar<S>& p, S F_bar, S lce_bar,
                                             S& l_bar, S& lp_bar, S& A_bar) {
  if (p.rigid) { muscle_fiber_vjp<S>(lce, l, lp, A, dt, p, F_bar, lce_bar, l_bar, lp_bar, A_bar); return; }
  const GeyerInv<S> iv = geyer_inv<S>(p, dt);
  const S idtv = iv.dtvl;
  const S l_se0 = (l - lce) * iv.lslack, l0 = lce * iv.lopt, v0 = (lce - lp) * iv.dtvl;
  S dse, dpe, dbe, dfl, dfv;
  (void)gmath::f_p0_i(l_se0, iv.eref, &dse);
  const S fpe = gmath::f_pe0_i(l0, p.pe_rest, iv.pe_eps, &dpe);
  (void)gmath::f_p0_ext_i(l0, iv.hW, S(1) - p.W, &dbe);
  const S fl = gmath::f_lce0_i(l0, p.C, iv.W, &dfl);
  const S fv = gmath::f_vce0(v0, p.K, p.N, &dfv);
  const S R_lce = -dse * iv.lslack + dbe * iv.lopt - (fv * (dpe + A * dfl) * iv.lopt + dfv * idtv * (fpe + A * fl) + p.beta * idtv);
  const S R_l = dse * iv.lslack;
  const S R_lp = (dfv * (fpe + A * fl) + p.beta) * idtv;
  const S R_A = -fv * fl;
  const S s = p.fmax * dse * iv.lslack;
  const S w = gmath::fdiv(lce_bar - s * F_bar, R_lce);
  l_bar = l_bar + (s * F_bar - w * R_l);
  lp_bar = lp_bar - w * R_lp;
  A_bar = A_bar - w * R_A;
}

#ifdef JS_MUS_MILLARD
// The law dispatch for the CPU references: one entry per fibre operation, on t.law. Geyer takes
// today's functions (hoist: the hoisted forms, the GPU kernels'); Millard has one form. The device kernels select the
// law at compile time instead (k_mus.cuh), so they carry no runtime branch on it.
template <class S, class P, class MV>
DN_HOST_DEVICE S mus_fiber(const MuscleTables<P>& t, const MV& mv, int m, S l, S lp, S A, S dt, int niter, S tol, S* F,
                                 int* iters, bool hoist) {
  if (t.law == kLawMillard) return millard_fiber<S>(t, l, lp, A, dt, millard_par<S>(t, mv, m), niter, tol, F, iters);
  const GeyerPar<S> gp = muscle_par<S>(t, mv, m);
  return hoist ? muscle_fiber_h<S>(l, lp, A, dt, gp, niter, tol, F, iters) : muscle_fiber<S>(l, lp, A, dt, gp, niter, tol, F, iters);
}
template <class S, class P, class MV>
DN_HOST_DEVICE S mus_force(const MuscleTables<P>& t, const MV& mv, int m, S l, S lnew, S lp, S A, S dt, bool hoist) {
  if (t.law == kLawMillard) return millard_force<S>(t, l, lnew, lp, A, dt, millard_par<S>(t, mv, m));
  const GeyerPar<S> gp = muscle_par<S>(t, mv, m);
  S F;
  if (gp.rigid) (void)geyer_rigid<S>(l, lp, A, dt, gp, &F);
  else if (hoist) F = geyer_force_h<S>(l, lnew, gp, geyer_inv<S>(gp, dt));
  else F = gp.fmax * gmath::f_p0((l - lnew) / gp.lslack, gp.eref);
  return F;
}
template <class S, class P, class MV>
DN_HOST_DEVICE void mus_fiber_vjp(const MuscleTables<P>& t, const MV& mv, int m, S lce, S l, S lp, S A, S dt, S F_bar,
                                        S lce_bar, S& l_bar, S& lp_bar, S& A_bar, bool hoist) {
  if (t.law == kLawMillard) {
    millard_fiber_vjp<S>(t, lce, l, lp, A, dt, millard_par<S>(t, mv, m), F_bar, lce_bar, l_bar, lp_bar, A_bar);
    return;
  }
  const GeyerPar<S> gp = muscle_par<S>(t, mv, m);
  if (hoist) muscle_fiber_vjp_h<S>(lce, l, lp, A, dt, gp, F_bar, lce_bar, l_bar, lp_bar, A_bar);
  else muscle_fiber_vjp<S>(lce, l, lp, A, dt, gp, F_bar, lce_bar, l_bar, lp_bar, A_bar);
}
template <class SD, class S, class P, class MV>
DN_HOST_DEVICE SD mus_fiber_ift(const MuscleTables<P>& t, const MV& mv, int m, S lce, SD l, SD lp, SD A, S dt, SD* F) {
  if (t.law == kLawMillard) return millard_fiber_ift<SD, S>(t, lce, l, lp, A, dt, millard_par<SD>(t, mv, m), F);
  return muscle_fiber_ift<SD, S>(lce, l, lp, A, dt, muscle_par<SD>(t, mv, m), F);
}
#endif  // JS_MUS_MILLARD

}  // namespace js::soft
