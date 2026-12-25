// A C ABI over core/soft/muscle.h's muscle path and moment-arm row (muscle_path, muscle_path_grad, muscle_row: the parity path), host
// compiled, on a muscle case's tables, for tests/test_mjcf_muscles.py (and, built with D16_BODY_PATH_POLY, a case's polynomial paths
// through mus_eval_poly, for tests/test_path_poly.py; with D16_BODY_PATH_PIECES its paths in pieces through mus_eval_pieces, for
// tests/test_path_pieces.py). The slot poses are formed level by level as k_mus.cuh's
// mus_slot_pose forms them on the device: the parent's pose, then the slot's tree offset and its joint (kin::joint_transform), a coupled
// joint's angle from its master's polynomial; slot 0 is the identity (the root's frame).
#include <vector>

#include "soft/muscle.h"

namespace {
constexpr int NS = 32, KD = 32;   // the compile-time widths (the loops are guarded by each muscle's own counts)
using V = js::so3::Vec3<double>;
using Q = js::so3::Quat<double>;
}

namespace {
int eval(js::soft::MuscleTables<double>& t, const int* const* iv, const double* const* dv, const int* sz, int n, int nq, const double* qs,
         double* L, double* r, int* nd);
}

extern "C" {
// iv: int tables in the order site_off, row_off, row_dof, jent_off, jent_body, jent_mask, jent_slot, site_body, site_moving,
// site_cdof_q, site_slot, body_jtype, body_cpl_qadr, lev_off, slot_parent, slot_kjt, slot_qadr; dv: double tables in the order
// site_off3, site_coef, body_jaxis, body_cpl_coef, slot_pos, slot_quat. sz = nm, nslot, nlev. Per state q [nq]: L [nm], r [nm * KD]
// (muscle m's row in row_dof's order, the rest zero), nd [nm]. Returns 0, or -1 when a muscle is wider than the shim's NS / KD.
#if defined(D16_BODY_PATH_PIECES)
// mus_eval with the case's paths in pieces: piv the int tables sw_off, sw_q, sw_add, sw_path, crv_off; pdv the double tables sw_at, crv
// (engine/case_tables.py PIECES)
int mus_eval_pieces(const int* const* iv, const double* const* dv, const int* sz, int n, int nq, const double* qs, double* L, double* r,
                    int* nd, const int* const* piv, const double* const* pdv) {
  js::soft::MuscleTables<double> t{};
  t.sw_off = piv[0]; t.sw_q = piv[1]; t.sw_add = piv[2]; t.sw_path = piv[3]; t.crv_off = piv[4];
  t.sw_at = pdv[0]; t.crv = pdv[1];
  return eval(t, iv, dv, sz, n, nq, qs, L, r, nd);
}
#elif !defined(D16_BODY_PATH_POLY)   // a polynomial build reads the polynomial tables: mus_eval_poly below
int mus_eval(const int* const* iv, const double* const* dv, const int* sz, int n, int nq, const double* qs, double* L, double* r, int* nd) {
  js::soft::MuscleTables<double> t{};
  return eval(t, iv, dv, sz, n, nq, qs, L, r, nd);
}
#else
// mus_eval with the case's polynomial paths: piv the int tables pp_off, pp_var, pv_kind, pv_q, pv_slot, pp_exp; pdv the double tables
// pv_box, pp_coef (engine/case_tables.py POLY)
int mus_eval_poly(const int* const* iv, const double* const* dv, const int* sz, int n, int nq, const double* qs, double* L, double* r,
                  int* nd, const int* const* piv, const double* const* pdv) {
  js::soft::MuscleTables<double> t{};
  t.pp_off = piv[0]; t.pp_var = piv[1]; t.pv_kind = piv[2]; t.pv_q = piv[3]; t.pv_slot = piv[4]; t.pp_exp = piv[5];
  t.pv_box = pdv[0]; t.pp_coef = pdv[1];
  return eval(t, iv, dv, sz, n, nq, qs, L, r, nd);
}
#endif
}

namespace {
int eval(js::soft::MuscleTables<double>& t, const int* const* iv, const double* const* dv, const int* sz, int n, int nq, const double* qs,
         double* L, double* r, int* nd) {
  const int nm = sz[0], nslot = sz[1], nlev = sz[2];
  t.nm = nm; t.nbody = nslot;
  t.site_off = iv[0]; t.row_off = iv[1]; t.row_dof = iv[2]; t.jent_off = iv[3]; t.jent_body = iv[4]; t.jent_mask = iv[5]; t.jent_slot = iv[6];
  t.site_body = iv[7]; t.site_moving = iv[8]; t.site_cdof_q = iv[9]; t.site_slot = iv[10]; t.body_jtype = iv[11]; t.body_cpl_qadr = iv[12];
  t.site_off3 = dv[0]; t.site_coef = dv[1]; t.body_jaxis = dv[2]; t.body_cpl_coef = dv[3];
  const int *lev_off = iv[13], *parent = iv[14], *kjt = iv[15], *qadr = iv[16];
  const double *pos = dv[4], *quat = dv[5];
  int npath = nm;
#if defined(D16_BODY_PATH_PIECES)
  for (int i = 0; i < t.sw_off[nm]; ++i) npath += t.sw_add[i];
#endif
  for (int m = 0; m < npath; ++m)
    if (t.site_off[m + 1] - t.site_off[m] > NS || (m < nm && t.row_off[m + 1] - t.row_off[m] > KD)) return -1;
  const js::soft::gpu::ModelView<js::soft::gpu::MVShared> mv(0);
  std::vector<js::kin::Pose<double>> pose(nslot);
  for (int w = 0; w < n; ++w) {
    const double* q = qs + static_cast<size_t>(w) * nq;
    pose[0] = {Q{1, 0, 0, 0}, V{0, 0, 0}};
    for (int lv = 0; lv < nlev; ++lv)
      for (int s = lev_off[lv]; s < lev_off[lv + 1]; ++s) {   // mus_slot_pose
        Q Rj; V pj;
        const V ax{t.body_jaxis[3 * s], t.body_jaxis[3 * s + 1], t.body_jaxis[3 * s + 2]};
        const js::kin::JointType jt = static_cast<js::kin::JointType>(kjt[s]);
        if (t.body_cpl_qadr[s] >= 0) {
          const double* c = t.body_cpl_coef + 5 * s;
          const double qm = q[t.body_cpl_qadr[s]];
          double qc = c[0] + qm * (c[1] + qm * (c[2] + qm * (c[3] + qm * c[4])));
#if defined(D16_BODY_PATH_PIECES)
          if (const int rows = t.crv_off[s + 1] - t.crv_off[s]) qc = js::soft::curve14<double>(t.crv + js::soft::kCurveWords * t.crv_off[s], rows, qm).f;
#endif
          js::kin::joint_transform(jt, ax, &qc, Rj, pj);
        } else {
          js::kin::joint_transform(jt, ax, q + qadr[s], Rj, pj);
        }
        const Q qt{quat[4 * s], quat[4 * s + 1], quat[4 * s + 2], quat[4 * s + 3]};
        const V pt{pos[3 * s], pos[3 * s + 1], pos[3 * s + 2]};
        const Q R_rel = js::so3::quat_mul(qt, Rj);
        const V p_rel = js::so3::add(js::so3::quat_rotate(qt, pj), pt);
        const js::kin::Pose<double>& pp = pose[parent[s]];
        pose[s] = {js::so3::quat_normalize(js::so3::quat_mul(pp.q, R_rel)), js::so3::add(js::so3::quat_rotate(pp.q, p_rel), pp.p)};
      }
    for (int m = 0; m < nm; ++m) {
      V p[NS], g[NS];
      double row[KD] = {};
      int ns = 0;
      L[static_cast<size_t>(w) * nm + m] = js::soft::muscle_path<NS>(t, mv, pose.data(), q, m, p, ns);
      js::soft::muscle_path_grad<NS>(p, ns, g);
      const int k = js::soft::muscle_row<NS, KD>(t, mv, pose.data(), q, m, p, g, ns, row);
      nd[m] = k;
      for (int j = 0; j < KD; ++j) r[(static_cast<size_t>(w) * nm + m) * KD + j] = j < k ? row[j] : 0.0;
    }
  }
  return 0;
}
}
