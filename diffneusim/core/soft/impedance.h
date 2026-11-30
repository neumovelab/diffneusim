#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, Dual, float), restructured for the G1 soft law and the GPU path. See core/soft/NOTICE.md.
// D16 C1 (2026-11-02): MuJoCo 3.16.0's soft-constraint impedance, regularizer and reference acceleration,
// the non-metric path (mj_isMetric(m) == 0, i.e. not the discrete integrator: the G1 scene is implicitfast). Transcribed
// from engine_core_constraint.c at tag 3.16.0; docs-dev/engine-model/20261102_d16_engine_redesign/LAW_SPEC_MUJOCO316.md
// cites the lines. Templated on the row scalar S: double for the law, js::diff::Dual for C2's forward-mode IFT JVP (the
// branches dispatch on the value, as MuJoCo's do). The model constants (solref, solimp, timestep, invweights) stay double.
#include <cassert>

#include "diffneusim/macros.h"
#include "../math/so3.h"

namespace js::soft {

constexpr double kMinVal = 1e-15;    // mjMINVAL (mjtype.h, double build)
constexpr double kMinImp = 0.0001;   // mjMINIMP (mdnmodel.h)
constexpr double kMaxImp = 0.9999;   // mjMAXIMP

template <class T> DN_HOST_DEVICE T smax(T a, T b) { return a < b ? b : a; }
template <class T> DN_HOST_DEVICE T smin(T a, T b) { return a < b ? a : b; }

// The parameter type P of the functions below (D16 L2 v2.1, 2026-11-02): double by default (the CPU law and C2's Dual JVP,
// unchanged), float on the GPU's f32 path, whose parameters are precomputed in f32 so no FP64 instruction runs there.
// lit_t<S>: the type a literal is compared in where no P is at hand: float for S = float, else double (double, and Dual,
// which compares against double only).
template <class S> struct LitType { using type = double; };
template <> struct LitType<float> { using type = float; };
template <class S> using lit_t = typename LitType<S>::type;

// solref / solimp of one row after getsolparam's checks (:1726-1802), non-metric: refsafe imposes
// timeconst >= 2 timestep (standard format only), solimp clamped to its valid ranges.
struct SolParam {
  double ref[2];   // (timeconst, dampratio) standard if both > 0; direct (-stiffness, -damping) if both <= 0
  double imp[5];   // (d0, dwidth, width, midpoint, power)
};
DN_HOST_DEVICE inline SolParam sol_param(const double* solref, const double* solimp, double timestep,
                                               bool refsafe = true) {
  SolParam p;
  p.ref[0] = solref[0];
  p.ref[1] = solref[1];
  // a mixed format is replaced by MuJoCo's default with a warning; the engine refuses it instead (fail fast)
  assert(!((p.ref[0] > 0) ^ (p.ref[1] > 0)) && "mixed solref format");
  if (refsafe && p.ref[0] > 0) p.ref[0] = smax(p.ref[0], 2 * timestep);
  p.imp[0] = smin(kMaxImp, smax(kMinImp, solimp[0]));
  p.imp[1] = smin(kMaxImp, smax(kMinImp, solimp[1]));
  p.imp[2] = smax(0.0, solimp[2]);
  p.imp[3] = smin(kMaxImp, smax(kMinImp, solimp[3]));
  p.imp[4] = smax(1.0, solimp[4]);
  return p;
}

// a^b with MuJoCo's quick returns for b = 1, 2 (power, :1840); S = Dual needs the general branch only for b not in {1, 2}
template <class S, class P = double> DN_HOST_DEVICE S power_(S a, P b) {
  if (b == P(1)) return a;
  if (b == P(2)) return a * a;
  using so3::js_exp; using so3::js_log;
  return js_exp(js_log(a) * S(b));   // a > 0 here (x in (0, 1))
}

// getimpedance (:1851-1900): imp(pos) for x = (pos - margin) / width, |x| saturated at 0 and 1. (impP, the derivative
// MuJoCo stores in KBIP[3], is not needed: S = Dual carries the derivative.)
template <class S, class P = double> DN_HOST_DEVICE S impedance(const P* solimp, S pos, P margin) {
  if (solimp[0] == solimp[1] || solimp[2] <= P(kMinVal)) return S(P(0.5) * (solimp[0] + solimp[1]));
  S x = (pos - S(margin)) / S(solimp[2]);
  if (x < P(0)) x = S(0) - x;   // comparisons against P: our Dual compares on the value (dual.h)
  if (x >= P(1) || x <= P(0)) return S(x >= P(1) ? solimp[1] : solimp[0]);
  S y;
  if (solimp[4] == P(1)) {
    y = x;
  } else if (x <= solimp[3]) {
    const P a = P(1) / power_(solimp[3], solimp[4] - P(1));
    y = S(a) * power_(x, solimp[4]);
  } else {
    const P b = P(1) / power_(P(1) - solimp[3], solimp[4] - P(1));
    y = S(1) - S(b) * power_(S(1) - x, solimp[4]);
  }
  return S(solimp[0]) + y * S(solimp[1] - solimp[0]);
}

// KBIP's K and B (mj_makeImpedance :1940-1962): standard or direct format; dof / tendon friction rows have K = 0.
template <class P = double> struct KBT { P K, B; };
using KB = KBT<double>;
DN_HOST_DEVICE inline KB stiffness_damping(const SolParam& p, bool friction_row) {
  KB r;
  if (friction_row) r.K = 0;
  else if (p.ref[0] > 0) r.K = 1 / smax(kMinVal, p.imp[1] * p.imp[1] * p.ref[0] * p.ref[0] * p.ref[1] * p.ref[1]);
  else r.K = -p.ref[0] / smax(kMinVal, p.imp[1] * p.imp[1]);
  if (p.ref[1] > 0) r.B = 2 / smax(kMinVal, p.imp[1] * p.ref[0]);
  else r.B = -p.ref[1] / smax(kMinVal, p.imp[1]);
  return r;
}

// One row's regularizer R = max(mjMINVAL, (1 - imp) diagA / imp) (:1932), before the pyramidal pass.
template <class S, class P = double> DN_HOST_DEVICE S regularizer(S imp, P diagA) {
  return smax(S(kMinVal), (S(1) - imp) * S(diagA) / imp);
}

// The reference acceleration, non-metric (mj_referenceConstraint :3180-3218): aref = -B vel - K I (pos - margin).
template <class S, class P = double> DN_HOST_DEVICE S reference_accel(const KBT<P>& kb, S imp, S vel, S pos, P margin) {
  return S(0) - S(kb.B) * vel - S(kb.K) * imp * (pos - S(margin));
}

// The pyramidal pass (mj_makeImpedance :2030-2049) for one condim-3 contact: from the first row's R0 (its own
// imp and diagA), R1 = R0 / impratio, the regularized cone's mu = friction0 sqrt(R1 / R0), and every one of the four
// pyramid rows gets Rpy = 2 mu^2 R0. Returns Rpy; D = 1 / Rpy for all four rows.
template <class S, class P = double> DN_HOST_DEVICE S pyramid_regularizer(S R0, P friction0, P impratio) {
  using so3::js_sqrt;
  const S R1 = R0 / S(smax(P(kMinVal), impratio));
  const S mu = S(friction0) * js_sqrt(R1 / R0);
  return S(2) * mu * mu * R0;
}

}  // namespace js::soft
