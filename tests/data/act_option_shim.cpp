// A C ABI over core/soft/muscle.h's activation (gmath::muscle_dynamics, activation_step, activation_step_vjp: the functions the GPU
// muscle stage and the CPU engine call), host compiled in float64 and float32, for tests/test_activation_option.py. Built with
// -DD16_X14_ACT_SMOOTHING=<b> it runs the activation option's law, without it the default law; with -DD16_X14_ACT_INTEGRATOR=1 the
// activation integrator option's step (the implicit exponential midpoint), without it explicit Euler.
#include "soft/muscle.h"

namespace {
template <class S>
void run(int n, const double* in, double* out, double ub0, double ab0) {
  // in: n rows of (u, a_prev, dt, tau_act, tau_deact, tausmooth, a_new_bar); out: n rows of (da/dt, a_new, u_bar, a_prev_bar)
  for (int i = 0; i < n; ++i) {
    const double* r = in + 7 * i;
    const S u = S(r[0]), a = S(r[1]), dt = S(r[2]), ta = S(r[3]), td = S(r[4]), ts = S(r[5]), bar = S(r[6]);
    S ub = S(ub0), ab = S(ab0);   // the VJP accumulates into these
    js::soft::gmath::activation_step_vjp<S>(u, a, dt, ta, td, ts, bar, ub, ab);
    double* o = out + 4 * i;
    o[0] = double(js::soft::gmath::muscle_dynamics<S>(u, a, ta, td, ts));
    o[1] = double(js::soft::gmath::activation_step<S>(u, a, dt, ta, td, ts));
    o[2] = double(ub);
    o[3] = double(ab);
  }
}
}  // namespace

extern "C" {
void act_f64(int n, const double* in, double* out) { run<double>(n, in, out, 0.0, 0.0); }
void act_f32(int n, const double* in, double* out) { run<float>(n, in, out, 0.0, 0.0); }
// the same with u_bar and a_prev_bar starting at (ub0, ab0): the VJP adds to them
void act_f64_acc(int n, const double* in, double* out, double ub0, double ab0) { run<double>(n, in, out, ub0, ab0); }
// the build's activation law: its b, or 0 for the default law
double act_smoothing() {
#if defined(D16_X14_ACT_SMOOTHING)
  return D16_X14_ACT_SMOOTHING;
#else
  return 0.0;
#endif
}
// the build's activation step: 1 for the implicit exponential midpoint, 0 for explicit Euler
int act_integrator() {
#if defined(D16_X14_ACT_INTEGRATOR)
  return D16_X14_ACT_INTEGRATOR;
#else
  return 0;
#endif
}
}
