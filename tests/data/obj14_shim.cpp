// A C ABI over core/soft/x14/obj14.h (the GPU path's object substep, host-compiled) for tests/test_obj14.py.
#include "soft/jvp.h"
#include "soft/x14/obj14.h"

namespace O = js::soft::obj14;

// pk [obj14::kPk]: diffneusim.engine.objects14_gpu.pack's packing, read by obj14's own unpack (iterations given separately)
static O::Params params(const double* pk) { return O::unpack(pk); }

extern "C" {
// one substep in double, in place on q [7], v [6], warm [6]; iters [2] = iterations, ls_iterations; returns the solve's ok flag
int obj_substep(const double* pk, const int* iters, double* q, double* v, double* warm) {
  O::Params o = params(pk);
  o.iterations = iters[0]; o.ls_iterations = iters[1];
  return O::substep<double>(o, q, v, warm);
}
// the same in float (the values given in double, returned in double)
int obj_substep_f(const double* pk, const int* iters, double* q, double* v, double* warm) {
  O::Params o = params(pk);
  o.iterations = iters[0]; o.ls_iterations = iters[1];
  float qf[7], vf[6], wf[6];
  for (int k = 0; k < 7; ++k) qf[k] = static_cast<float>(q[k]);
  for (int k = 0; k < 6; ++k) { vf[k] = static_cast<float>(v[k]); wf[k] = static_cast<float>(warm[k]); }
  const int ok = O::substep<float>(o, qf, vf, wf);
  for (int k = 0; k < 7; ++k) q[k] = qf[k];
  for (int k = 0; k < 6; ++k) { v[k] = vf[k]; warm[k] = wf[k]; }
  return ok;
}
// the substep's tangent map [12 x 12] at (q, v, warm), double
void obj_tangent_map(const double* pk, const int* iters, const double* q, const double* v, const double* warm, double* Jt) {
  O::Params o = params(pk);
  o.iterations = iters[0]; o.ls_iterations = iters[1];
  O::tangent_map<double>(o, q, v, warm, Jt);
}
// d q' / d w [4 x 3] of the quaternion's integration over h at the angular velocity w: obj14.h's, then the CPU tangent reference's (jvp.h)
void quat_tangents(const double* q, const double* w, double h, double* J_obj, double* J_ref) {
  using S = js::diff::Dual<double, 3>;
  S a[4], b[4], v[3];
  for (int k = 0; k < 4; ++k) a[k] = b[k] = S(q[k]);
  for (int k = 0; k < 3; ++k) v[k] = js::diff::dual_seed<double, 3>(w[k], k);
  O::quat_integrate_s(a, v, h);
  js::soft::quat_integrate_t(b, v, h);
  for (int i = 0; i < 4; ++i) for (int k = 0; k < 3; ++k) { J_obj[3 * i + k] = a[i].d[k]; J_ref[3 * i + k] = b[i].d[k]; }
}
// the smooth terms at (q, v): acc [6] (qacc_smooth), qfrc [6] (gravity, the gyroscopic term, the air forces, the rolling resistance)
void obj_smooth(const double* pk, const double* q, const double* v, double* acc, double* qfrc) {
  O::smooth<double>(params(pk), q, v, acc, qfrc);
}
// one substep with the world's impulse taken (ffired, dv [6]), double, in place
int obj_substep_pre(const double* pk, const int* iters, double* q, double* v, double* warm, int ffired, const double* dv) {
  O::Params o = params(pk);
  o.iterations = iters[0]; o.ls_iterations = iters[1];
  return O::substep_pre<double>(o, q, v, warm, ffired, dv);
}
// its tangent map [12 x 18] at (q, v, warm, ffired, dv), double
void obj_tangent_map_pre(const double* pk, const int* iters, const double* q, const double* v, const double* warm, int ffired,
                         const double* dv, double* Jt) {
  O::Params o = params(pk);
  o.iterations = iters[0]; o.ls_iterations = iters[1];
  O::tangent_map_pre<double>(o, q, v, warm, ffired, dv, Jt);
}
// column-wise tangent map via tangent_primal + tangent_col (Dual<double, 1> per column), [12 x 12]
void obj_tangent_map_cols(const double* pk, const int* iters, const double* q, const double* v, const double* warm, double* Jt) {
  O::Params o = params(pk);
  o.iterations = iters[0]; o.ls_iterations = iters[1];
  O::TangentPrimal<double> pr;
  O::tangent_primal<double>(o, q, v, warm, false, 0, nullptr, pr);
  for (int dir = 0; dir < O::kNdir; ++dir) O::tangent_col<double>(o, q, v, false, nullptr, pr, dir, Jt, O::kNdir);
}
// column-wise pre-impulse tangent map via tangent_primal + tangent_col (Dual<double, 1> per column), [12 x 18]
void obj_tangent_map_pre_cols(const double* pk, const int* iters, const double* q, const double* v, const double* warm, int ffired,
                              const double* dv, double* Jt) {
  O::Params o = params(pk);
  o.iterations = iters[0]; o.ls_iterations = iters[1];
  O::TangentPrimal<double> pr;
  O::tangent_primal<double>(o, q, v, warm, true, ffired, dv, pr);
  for (int dir = 0; dir < O::kNdirPre; ++dir) O::tangent_col<double>(o, q, v, true, dv, pr, dir, Jt, O::kNdirPre);
}
}
