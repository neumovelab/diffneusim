// D16 C1 / C2 test binding (2026-11-02): a plain C ABI over the soft law's CPU f64 headers (core/soft/), loaded
// by tools/d16/*.py with ctypes, so the law and its derivative are gated against the MuJoCo reference corpus without the
// CMake build of the CPU oracle. Not the engine's binding: the dnmodel switch (contact.law) and the GPU path come later.
// Build (Mac or Linux, no CUDA):
//   c++ -std=c++17 -O2 -fPIC -shared -I core -I core/include bindings/soft_capi.cpp -o build-soft/libsoftcapi.so
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <type_traits>
#include <vector>

#include "soft/kin.h"
#include "soft/rows.h"
#include "soft/step.h"
#include "soft/jvp.h"
#include "soft/tape.h"
#include "soft/hand.h"

namespace {

struct Model {
  std::vector<js::soft::SoftBody> bodies;
  std::vector<js::soft::SoftGeom> geoms;
  std::vector<js::soft::SoftPair> pairs;
  std::vector<js::soft::SoftJoint> joints;
  std::vector<double> dof_invweight0;
  double timestep = 0, impratio = 1;
  js::soft::SoftModel sm;   // the whole law (soft_model_act)
  std::vector<double> armature;
  double gravity[3];
  int nb = 0, nq = 0, nv = 0;
  bool law_ready = false, act_ready = false;   // soft_model_law / soft_model_act ran (fail-fast: never a silent empty law)
#if !defined(__CUDACC__) || defined(D16_G1_COMDR)
  // COMDR (tools/g1_seconds/COMDR_DESIGN.md): a per-world offset [anc_n, 3] added to body anc_body's ipos, set once
  // (soft_set_anchor_ipos_offset); read only by the *_anc batch entry points. Compiled in the CPU library (no __CUDACC__) and in a
  // CUDA unit only under -DD16_G1_COMDR, so the default CUDA builds' tokens are unchanged (tools/d16_bodies/token_check.py)
  int anc_body = -1, anc_n = 0;
  std::vector<double> anc_off;
#endif
};

// fail fast whatever NDEBUG says: a model used before its law or actuators were pushed stops with this message
inline void require(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "soft_capi: %s\n", what); std::abort(); }
}
inline const Model& law_model(void* h) {
  const Model& m = *static_cast<Model*>(h);
  require(m.law_ready, "the law (geoms, pairs, joints) was not pushed: call soft_model_law first");
  return m;
}
inline const Model& act_model(void* h) {
  const Model& m = law_model(h);
  require(m.act_ready, "the actuators and solver options were not pushed: call soft_model_act first (a step without "
                       "them has no actuator term)");
  return m;
}

}  // namespace

extern "C" {

// Model from flat arrays (the JSON's bodies in MuJoCo order); returns an opaque handle
void* soft_model_new(int nb, int nq, int nv, const int* parent, const int* jnt_type, const int* qadr, const int* dadr,
                     const double* pos, const double* quat, const double* ipos, const double* iquat, const double* mass,
                     const double* inertia, const double* axis, const double* invweight0, const double* armature,
                     const double* gravity) {
  auto* m = new Model;
  m->nb = nb; m->nq = nq; m->nv = nv;
  m->bodies.resize(nb);
  for (int b = 0; b < nb; ++b) {
    js::soft::SoftBody& d = m->bodies[b];
    d.parent = parent[b]; d.jnt_type = jnt_type[b]; d.qadr = qadr[b]; d.dadr = dadr[b];
    for (int k = 0; k < 3; ++k) { d.pos[k] = pos[3 * b + k]; d.ipos[k] = ipos[3 * b + k]; d.inertia[k] = inertia[3 * b + k];
                                  d.axis[k] = axis[3 * b + k]; }
    for (int k = 0; k < 4; ++k) { d.quat[k] = quat[4 * b + k]; d.iquat[k] = iquat[4 * b + k]; }
    d.mass = mass[b];
    d.invweight0[0] = invweight0[2 * b]; d.invweight0[1] = invweight0[2 * b + 1];
  }
  m->armature.assign(armature, armature + nv);
  for (int k = 0; k < 3; ++k) m->gravity[k] = gravity[k];
  return m;
}

void soft_model_free(void* h) { delete static_cast<Model*>(h); }

// The smooth quantities of one state: xpos [nb, 3], xquat [nb, 4], M [nv, nv], qfrc_bias [nv]
void soft_smooth(void* h, const double* qpos, const double* qvel, double* xpos, double* xquat, double* M, double* bias) {
  const Model& m = *static_cast<Model*>(h);
  std::vector<js::soft::BodyState<double>> X(m.nb);
  std::vector<double> jp(3 * m.nv), jr(3 * m.nv), w(3 * m.nb), al(3 * m.nb), vo(3 * m.nb), ao(3 * m.nb);
  js::soft::fk(m.bodies.data(), m.nb, qpos, X.data());
  for (int b = 0; b < m.nb; ++b) {
    for (int k = 0; k < 3; ++k) xpos[3 * b + k] = X[b].xpos[k];
    for (int k = 0; k < 4; ++k) xquat[4 * b + k] = X[b].xquat[k];
  }
  js::soft::mass_matrix(m.bodies.data(), m.nb, X.data(), m.nv, m.armature.data(), M, jp.data(), jr.data());
  js::soft::bias(m.bodies.data(), m.nb, X.data(), m.nv, qvel, m.gravity, bias, jp.data(), jr.data(), w.data(), al.data(),
                 vo.data(), ao.data());
}

// the law's data: geoms [ng] (body, type, size 3, pos 3, quat 4), pairs [np] (g1, g2, condim, foot; friction 3, solref 2,
// solimp 5, margin, gap), hinge joints [nj] (dof, qadr, limited; range 2, solref 2, solimp 5, margin), dof_invweight0 [nv]
void soft_model_law(void* h, int ng, const int* g_int, const double* g_dbl, int np, const int* p_int, const double* p_dbl,
                    int nj, const int* j_int, const double* j_dbl, const double* dof_invweight0, double timestep,
                    double impratio) {
  Model& m = *static_cast<Model*>(h);
  m.geoms.resize(ng);
  for (int g = 0; g < ng; ++g) {
    js::soft::SoftGeom& x = m.geoms[g];
    x.body = g_int[2 * g]; x.type = g_int[2 * g + 1];
    const double* d = g_dbl + 10 * g;
    for (int k = 0; k < 3; ++k) { x.size[k] = d[k]; x.pos[k] = d[3 + k]; }
    for (int k = 0; k < 4; ++k) x.quat[k] = d[6 + k];
  }
  m.pairs.resize(np);
  for (int i = 0; i < np; ++i) {
    js::soft::SoftPair& x = m.pairs[i];
    x.g1 = p_int[4 * i]; x.g2 = p_int[4 * i + 1]; x.condim = p_int[4 * i + 2]; x.foot = p_int[4 * i + 3];
    const double* d = p_dbl + 12 * i;
    for (int k = 0; k < 3; ++k) x.friction[k] = d[k];
    for (int k = 0; k < 2; ++k) x.solref[k] = d[3 + k];
    for (int k = 0; k < 5; ++k) x.solimp[k] = d[5 + k];
    x.margin = d[10]; x.gap = d[11];
  }
  m.joints.resize(nj);
  for (int j = 0; j < nj; ++j) {
    js::soft::SoftJoint& x = m.joints[j];
    x.dof = j_int[3 * j]; x.qadr = j_int[3 * j + 1]; x.limited = j_int[3 * j + 2] != 0;
    const double* d = j_dbl + 10 * j;
    for (int k = 0; k < 2; ++k) { x.range[k] = d[k]; x.solref[k] = d[2 + k]; }
    for (int k = 0; k < 5; ++k) x.solimp[k] = d[4 + k];
    x.margin = d[9];
  }
  m.dof_invweight0.assign(dof_invweight0, dof_invweight0 + m.nv);
  m.timestep = timestep; m.impratio = impratio;
  m.law_ready = true;
  m.act_ready = false;   // soft_model_act copies the law into the step model: a new law needs the actuators pushed again
}

// the rows of one state (up to cap): returns nefc (-1 if over cap); type, id, J [nefc, nv], pos, aref, D, R; and the
// contacts (up to ccap): pair, slot, dist, pos 3, frame 9 -> ncon in *ncon_out
int soft_rows(void* h, const double* qpos, const double* qvel, double foot_friction, int cap, int* type, int* id, double* J,
              double* pos, double* aref, double* D, double* R, int ccap, int* cpair, int* cslot, double* cdist,
              double* cpos, double* cframe, int* ncon_out) {
  const Model& m = law_model(h);
  std::vector<js::soft::BodyState<double>> X(m.nb);
  js::soft::fk(m.bodies.data(), m.nb, qpos, X.data());
  std::vector<js::soft::SoftContact<double>> con;
  js::soft::collide_all(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()),
                        X.data(), foot_friction, con);
  js::soft::Rows<double> rows;
  js::soft::make_rows(m.bodies.data(), X.data(), m.nv, m.dof_invweight0.data(), m.joints.data(),
                      static_cast<int>(m.joints.size()), m.geoms.data(), m.pairs.data(), con, qpos, qvel, m.timestep,
                      m.impratio, rows);
  *ncon_out = static_cast<int>(con.size());
  for (int c = 0; c < static_cast<int>(con.size()) && c < ccap; ++c) {
    cpair[c] = con[c].pair; cslot[c] = con[c].slot; cdist[c] = con[c].dist;
    cpos[3 * c] = con[c].pos.x; cpos[3 * c + 1] = con[c].pos.y; cpos[3 * c + 2] = con[c].pos.z;
    for (int d = 0; d < 3; ++d) { cframe[9 * c + 3 * d] = con[c].frame[d].x; cframe[9 * c + 3 * d + 1] = con[c].frame[d].y;
                                  cframe[9 * c + 3 * d + 2] = con[c].frame[d].z; }
  }
  if (rows.n > cap) return -1;
  for (int r = 0; r < rows.n; ++r) {
    type[r] = rows.type[r]; id[r] = rows.id[r]; pos[r] = rows.pos[r]; aref[r] = rows.aref[r]; D[r] = rows.D[r];
    R[r] = rows.R[r];
    for (int i = 0; i < m.nv; ++i) J[r * m.nv + i] = rows.J[static_cast<size_t>(r) * m.nv + i];
  }
  return rows.n;
}

// actuators [nu] (dof, qadr, forcelimited; kp, kd, lo, hi) and the solver options; armature / gravity / timestep come from
// soft_model_new / soft_model_law
void soft_model_act(void* h, int nu, const int* a_int, const double* a_dbl, int iterations, int ls_iterations,
                    double tolerance, double ls_tolerance) {
  Model& m = *static_cast<Model*>(h);
  require(m.law_ready, "soft_model_act before soft_model_law");
  require(nu > 0, "soft_model_act with no actuators");
  js::soft::SoftModel& sm = m.sm;
  sm.bodies = m.bodies; sm.geoms = m.geoms; sm.pairs = m.pairs; sm.joints = m.joints;
  sm.armature = m.armature; sm.dof_invweight0 = m.dof_invweight0;
  for (int k = 0; k < 3; ++k) sm.gravity[k] = m.gravity[k];
  sm.timestep = m.timestep; sm.impratio = m.impratio; sm.nq = m.nq; sm.nv = m.nv;
  sm.iterations = iterations; sm.ls_iterations = ls_iterations; sm.tolerance = tolerance; sm.ls_tolerance = ls_tolerance;
  sm.actuators.resize(nu);
  for (int u = 0; u < nu; ++u) {
    js::soft::SoftActuator& a = sm.actuators[u];
    a.dof = a_int[3 * u]; a.qadr = a_int[3 * u + 1]; a.forcelimited = a_int[3 * u + 2] != 0;
    a.kp = a_dbl[4 * u]; a.kd = a_dbl[4 * u + 1]; a.lo = a_dbl[4 * u + 2]; a.hi = a_dbl[4 * u + 3];
  }
  m.act_ready = true;
}

}  // extern "C"

namespace {

js::soft::SoftModel step_model(void* h, int iterations, double tolerance) {
  js::soft::SoftModel sm = act_model(h).sm;
  if (iterations > 0) sm.iterations = iterations;
  if (tolerance > 0) sm.tolerance = tolerance;
  return sm;
}

// the tracked bodies' frames of qpos (the law's own fk, as the step's): xpos [nbt, 3], xquat [nbt, 4]; with qvel and xvel
// (the A2, 2026-11-02) also their world velocities as the trainer defines them (dnmodel_monitor.body_twists_from_poses): the
// body origin's linear velocity xvel = Jp(b, xpos_b) qvel and the angular velocity xangvel = Jr(b) qvel, [nbt, 3] each
template <class S>
void tracked_poses(const js::soft::SoftModel& sm, const S* qpos, int nbt, const int* body_ids, S* xpos, S* xquat,
                   const S* qvel = nullptr, S* xvel = nullptr, S* xangvel = nullptr) {
  const int nb = static_cast<int>(sm.bodies.size()), nv = sm.nv;
  std::vector<js::soft::BodyState<S>> X(nb);
  js::soft::fk(sm.bodies.data(), nb, qpos, X.data());
  std::vector<S> jp(xvel ? 3 * nv : 0), jr(xvel ? 3 * nv : 0);
  for (int j = 0; j < nbt; ++j) {
    const int b = body_ids[j];
    for (int k = 0; k < 3; ++k) xpos[3 * j + k] = X[b].xpos[k];
    for (int k = 0; k < 4; ++k) xquat[4 * j + k] = X[b].xquat[k];
    if (!xvel) continue;
    js::soft::point_jacobian(sm.bodies.data(), X.data(), nv, b, X[b].xpos, jp.data(), jr.data());
    for (int k = 0; k < 3; ++k) {
      S a(0.0), w(0.0);
      for (int i = 0; i < nv; ++i) { a = a + jp[k * nv + i] * qvel[i]; w = w + jr[k * nv + i] * qvel[i]; }
      xvel[3 * j + k] = a; xangvel[3 * j + k] = w;
    }
  }
}

void check_bodies(const js::soft::SoftModel& sm, int nbt, const int* body_ids, const void* xpos, const void* xquat) {
  if (nbt == 0) return;
  require(nbt > 0 && body_ids && xpos && xquat, "tracked poses: nbt > 0 needs body_ids, xpos and xquat");
  for (int j = 0; j < nbt; ++j)
    require(body_ids[j] >= 0 && body_ids[j] < static_cast<int>(sm.bodies.size()), "tracked poses: body id out of range");
}

// one env's control step: nsub substeps in place, stats [nsub, 6] (or null), then the tracked poses at the output state
void step_one(const js::soft::SoftModel& sm, double* qpos, double* qvel, double* warm, const double* ctrl, double foot_friction,
              int nsub, int* stats, int nbt, const int* body_ids, double* xpos, double* xquat, double* xvel = nullptr,
              double* xangvel = nullptr) {
  for (int k = 0; k < nsub; ++k) {
    const js::soft::SubstepStats st = js::soft::substep(sm, qpos, qvel, warm, ctrl, foot_friction);
    if (!stats) continue;
    stats[6 * k] = st.ncon; stats[6 * k + 1] = st.nefc; stats[6 * k + 2] = st.niter; stats[6 * k + 3] = st.warm_used;
    stats[6 * k + 4] = static_cast<int>(st.dec_hash & 0xffffffffULL); stats[6 * k + 5] = static_cast<int>(st.dec_hash >> 32);
  }
  if (nbt) tracked_poses(sm, qpos, nbt, body_ids, xpos, xquat, static_cast<const double*>(qvel), xvel, xangvel);
}

// envs 0..n-1, each on one thread of nthreads (env i on thread i % T): envs are independent, so the results do not depend
// on nthreads
template <class F> void for_envs(int n, int nthreads, F f) {
  const int T = std::max(1, std::min(nthreads, n));
  if (T == 1) { for (int i = 0; i < n; ++i) f(i); return; }
  std::vector<std::thread> th;
  for (int t = 0; t < T; ++t) th.emplace_back([&f, n, T, t] { for (int i = t; i < n; i += T) f(i); });
  for (std::thread& x : th) x.join();
}

}  // namespace

extern "C" {

// nsub substeps in place on (qpos, qvel, warm) with ctrl held; iterations / tolerance override the model's when > 0;
// per substep stats [nsub, 6]: ncon, nefc, niter, warm_used, and the decisions' fingerprint as two 32-bit halves
void soft_control_step(void* h, double* qpos, double* qvel, double* warm, const double* ctrl, double foot_friction,
                       int nsub, int iterations, double tolerance, int* stats) {
  const js::soft::SoftModel sm = step_model(h, iterations, tolerance);
  step_one(sm, qpos, qvel, warm, ctrl, foot_friction, nsub, stats, 0, nullptr, nullptr, nullptr);
}

// d5's API (A) +, 2026-11-02: n envs, one control step each, MuJoCo's native layout, in place: qpos [n, nq], qvel [n, nv],
// warm [n, nv]; ctrl [n, nu]; fric [n] (null: foot_friction for every env); stats [n, nsub, 6] as soft_control_step (null:
// none); the tracked bodies' frames at the output state (the law's fk): body_ids [nbt] -> xpos [n, nbt, 3], xquat [n, nbt, 4]
// (nbt 0: none). nthreads: CPU threads over envs (the results do not depend on it).
void soft_control_step_batch(void* h, int n, double* qpos, double* qvel, double* warm, const double* ctrl, const double* fric,
                             double foot_friction, int nsub, int iterations, double tolerance, int nthreads, int* stats,
                             int nbt, const int* body_ids, double* xpos, double* xquat, double* xvel, double* xangvel) {
  const js::soft::SoftModel sm = step_model(h, iterations, tolerance);
  check_bodies(sm, nbt, body_ids, xpos, xquat);
  const size_t nq = sm.nq, nv = sm.nv, nu = sm.actuators.size();
  for_envs(n, nthreads, [&](int i) {
    step_one(sm, qpos + i * nq, qvel + i * nv, warm + i * nv, ctrl + i * nu, fric ? fric[i] : foot_friction, nsub,
             stats ? stats + static_cast<size_t>(i) * nsub * 6 : nullptr, nbt, body_ids,
             nbt ? xpos + static_cast<size_t>(i) * nbt * 3 : nullptr, nbt ? xquat + static_cast<size_t>(i) * nbt * 4 : nullptr,
             nbt && xvel ? xvel + static_cast<size_t>(i) * nbt * 3 : nullptr,
             nbt && xangvel ? xangvel + static_cast<size_t>(i) * nbt * 3 : nullptr);
  });
}

// the tracked bodies' frames and world velocities at given states (no step): qpos [n, nq], qvel [n, nv] -> xpos [n, nbt, 3],
// xquat [n, nbt, 4], xvel / xangvel [n, nbt, 3] (null: frames only)
void soft_body_frames(void* h, int n, const double* qpos, const double* qvel, int nbt, const int* body_ids, double* xpos,
                      double* xquat, double* xvel, double* xangvel) {
  const js::soft::SoftModel& sm = act_model(h).sm;
  check_bodies(sm, nbt, body_ids, xpos, xquat);
  require(!xvel == !xangvel && (!xvel || qvel), "body frames: xvel and xangvel together, with qvel");
  const size_t nq = sm.nq, nv = sm.nv;
  for (int i = 0; i < n; ++i)
    tracked_poses(sm, qpos + i * nq, nbt, body_ids, xpos + static_cast<size_t>(i) * nbt * 3, xquat + static_cast<size_t>(i) * nbt * 4,
                  xvel ? qvel + i * nv : nullptr, xvel ? xvel + static_cast<size_t>(i) * nbt * 3 : nullptr,
                  xvel ? xangvel + static_cast<size_t>(i) * nbt * 3 : nullptr);
}

}  // extern "C"

namespace {

// one env's control step and its JVP along ndir (<= 4) input directions (see soft_control_step_jvp), then the tracked poses
// at the output state and their JVP (the same fk on the output state's duals): dxpos [ndir, nbt, 3], dxquat [ndir, nbt, 4]
void jvp_one(const js::soft::SoftModel& sm, double* qpos, double* qvel, double* warm, const double* ctrl, double foot_friction,
             int nsub, int ndir, const double* vq, const double* vv, const double* vu, double* dq, double* dv, int* flags,
             int nbt, const int* body_ids, double* xpos, double* xquat, double* dxpos, double* dxquat,
             double* xvel = nullptr, double* xangvel = nullptr, double* dxvel = nullptr, double* dxangvel = nullptr) {
  constexpr int K = 4;
  using D = js::soft::DualK<K>;
  require(ndir >= 1 && ndir <= K, "jvp: 1 <= ndir <= 4");
  const int nq = sm.nq, nv = sm.nv, nu = static_cast<int>(sm.actuators.size());
  std::vector<D> q(nq, D(0.0)), v(nv, D(0.0)), u(nu, D(0.0));
  for (int i = 0; i < nq; ++i) q[i].v = qpos[i];
  for (int i = 0; i < nv; ++i) v[i].v = qvel[i];
  for (int i = 0; i < nu; ++i) u[i].v = ctrl[i];
  for (int k = 0; k < ndir; ++k) {
    const double* tq = vq + static_cast<size_t>(k) * nv;
    for (const js::soft::SoftBody& bd : sm.bodies) {
      if (bd.jnt_type == js::soft::kJntFree) {
        for (int j = 0; j < 3; ++j) q[bd.qadr + j].d[k] = tq[bd.dadr + j];
        // d quat = 0.5 quat (0, delta_body): the derivative of quat * exp(eps delta / 2) at eps = 0
        const double qq[4] = {qpos[bd.qadr + 3], qpos[bd.qadr + 4], qpos[bd.qadr + 5], qpos[bd.qadr + 6]};
        const double dl[4] = {0, tq[bd.dadr + 3], tq[bd.dadr + 4], tq[bd.dadr + 5]};
        double r[4];
        js::soft::quat_mul(qq, dl, r);
        for (int j = 0; j < 4; ++j) q[bd.qadr + 3 + j].d[k] = 0.5 * r[j];
      } else if (bd.jnt_type == js::soft::kJntHinge) {
        q[bd.qadr].d[k] = tq[bd.dadr];
      }
    }
    for (int i = 0; i < nv; ++i) v[i].d[k] = vv[static_cast<size_t>(k) * nv + i];
    for (int i = 0; i < nu; ++i) u[i].d[k] = vu[static_cast<size_t>(k) * nu + i];
  }
  for (int s = 0; s < nsub; ++s) {
    const js::soft::JvpFlags fl = js::soft::substep_jvp<K>(sm, q, v, warm, u, foot_friction);
    if (!flags) continue;
    flags[5 * s] = fl.contact_set_changed; flags[5 * s + 1] = fl.nquadratic; flags[5 * s + 2] = fl.nclamped;
    flags[5 * s + 3] = fl.niter; flags[5 * s + 4] = fl.ncon;
  }
  for (int i = 0; i < nq; ++i) qpos[i] = q[i].v;
  for (int i = 0; i < nv; ++i) qvel[i] = v[i].v;
  for (int k = 0; k < ndir; ++k) {
    for (int i = 0; i < nq; ++i) dq[static_cast<size_t>(k) * nq + i] = q[i].d[k];
    for (int i = 0; i < nv; ++i) dv[static_cast<size_t>(k) * nv + i] = v[i].d[k];
  }
  if (!nbt) return;
  std::vector<D> px(3 * nbt), pq(4 * nbt), pv(xvel ? 3 * nbt : 0), pw(xvel ? 3 * nbt : 0);
  tracked_poses(sm, q.data(), nbt, body_ids, px.data(), pq.data(), xvel ? static_cast<const D*>(v.data()) : nullptr,
                xvel ? pv.data() : nullptr, xvel ? pw.data() : nullptr);
  for (int j = 0; j < 3 * nbt; ++j) xpos[j] = px[j].v;
  for (int j = 0; j < 4 * nbt; ++j) xquat[j] = pq[j].v;
  if (xvel) for (int j = 0; j < 3 * nbt; ++j) { xvel[j] = pv[j].v; xangvel[j] = pw[j].v; }
  for (int k = 0; k < ndir; ++k) {
    if (dxpos) {
      for (int j = 0; j < 3 * nbt; ++j) dxpos[static_cast<size_t>(k) * 3 * nbt + j] = px[j].d[k];
      for (int j = 0; j < 4 * nbt; ++j) dxquat[static_cast<size_t>(k) * 4 * nbt + j] = pq[j].d[k];
    }
    if (xvel && dxvel)
      for (int j = 0; j < 3 * nbt; ++j) {
        dxvel[static_cast<size_t>(k) * 3 * nbt + j] = pv[j].d[k];
        dxangvel[static_cast<size_t>(k) * 3 * nbt + j] = pw[j].d[k];
      }
  }
}

}  // namespace

extern "C" {

// C2: one control step and its JVP along ndir (<= 4) input directions. Inputs per direction: the qpos tangent vq [ndir, nv]
// (the free root: world translation, then body-frame rotation; hinges), vv [ndir, nv], vu [ndir, nu]. Outputs: qpos, qvel,
// warm after the step (in place), dq [ndir, nq] and dv [ndir, nv]; per substep flags [nsub, 5]: contact_set_changed,
// nquadratic, nclamped, niter, ncon.
void soft_control_step_jvp(void* h, double* qpos, double* qvel, double* warm, const double* ctrl, double foot_friction,
                           int nsub, int iterations, double tolerance, int ndir, const double* vq, const double* vv,
                           const double* vu, double* dq, double* dv, int* flags) {
  const js::soft::SoftModel sm = step_model(h, iterations, tolerance);
  jvp_one(sm, qpos, qvel, warm, ctrl, foot_friction, nsub, ndir, vq, vv, vu, dq, dv, flags, 0, nullptr, nullptr, nullptr,
          nullptr, nullptr);
}

// the batched JVP (d5's small-n gradient path; the GPU adjoint replaces it): n envs as soft_control_step_batch, per env
// vq / vv [n, ndir, nv], vu [n, ndir, nu] -> dq [n, ndir, nq] (raw qpos), dv [n, ndir, nv], flags [n, nsub, 5] (or null); the
// tracked poses xpos [n, nbt, 3], xquat [n, nbt, 4] at the output state and their JVP dxpos [n, ndir, nbt, 3], dxquat
// [n, ndir, nbt, 4] (raw quaternion; dxpos null: values only)
void soft_control_step_jvp_batch(void* h, int n, double* qpos, double* qvel, double* warm, const double* ctrl,
                                 const double* fric, double foot_friction, int nsub, int iterations, double tolerance,
                                 int nthreads, int ndir, const double* vq, const double* vv, const double* vu, double* dq,
                                 double* dv, int* flags, int nbt, const int* body_ids, double* xpos, double* xquat,
                                 double* dxpos, double* dxquat, double* xvel, double* xangvel, double* dxvel,
                                 double* dxangvel) {
  const js::soft::SoftModel sm = step_model(h, iterations, tolerance);
  check_bodies(sm, nbt, body_ids, xpos, xquat);
  require(!dxpos == !dxquat, "jvp batch: dxpos and dxquat together");
  require(!xvel == !xangvel && !dxvel == !dxangvel && (xvel || !dxvel), "jvp batch: velocities and their JVP together");
  const size_t nq = sm.nq, nv = sm.nv, nu = sm.actuators.size(), nd = ndir;
  for_envs(n, nthreads, [&](int i) {
    jvp_one(sm, qpos + i * nq, qvel + i * nv, warm + i * nv, ctrl + i * nu, fric ? fric[i] : foot_friction, nsub, ndir,
            vq + i * nd * nv, vv + i * nd * nv, vu + i * nd * nu, dq + i * nd * nq, dv + i * nd * nv,
            flags ? flags + static_cast<size_t>(i) * nsub * 5 : nullptr, nbt, body_ids,
            nbt ? xpos + static_cast<size_t>(i) * nbt * 3 : nullptr, nbt ? xquat + static_cast<size_t>(i) * nbt * 4 : nullptr,
            nbt && dxpos ? dxpos + i * nd * nbt * 3 : nullptr, nbt && dxquat ? dxquat + i * nd * nbt * 4 : nullptr,
            nbt && xvel ? xvel + static_cast<size_t>(i) * nbt * 3 : nullptr,
            nbt && xangvel ? xangvel + static_cast<size_t>(i) * nbt * 3 : nullptr,
            nbt && dxvel ? dxvel + i * nd * nbt * 3 : nullptr, nbt && dxangvel ? dxangvel + i * nd * nbt * 3 : nullptr);
  });
}

// one substep with its tape record (CPU reference for engine B's adjoint): advances (qpos, qvel, warm) in place; writes
// a_star [nv], a_adv [nv], L_H [nv*nv], L_Q [nv*nv] (lower triangles, full storage), zone [cap] (row order), clamp [nv],
// con_pair / con_slot [ccap]; ints out [6]: ncon, nefc, nlim, niter, -1 if over cap; min_nu out
void soft_substep_tape(void* h, double* qpos, double* qvel, double* warm, const double* ctrl, double foot_friction,
                       int iterations, double tolerance, double* a_star, double* a_adv, double* L_H, double* L_Q, int cap,
                       int* zone, int* clamp, int ccap, int* con_pair, int* con_slot, int* ints, double* min_nu,
                       double* M, double* qfrc_smooth, double* qacc_smooth) {
  const Model& m0 = act_model(h);
  js::soft::SoftModel sm = m0.sm;
  if (iterations > 0) sm.iterations = iterations;
  if (tolerance > 0) sm.tolerance = tolerance;
  js::soft::SubstepTape t;
  js::soft::substep(sm, qpos, qvel, warm, ctrl, foot_friction, &t);
  const int nv = sm.nv;
  for (int i = 0; i < nv; ++i) { a_star[i] = t.a_star[i]; a_adv[i] = t.a_adv[i]; clamp[i] = t.clamp[i]; }
  for (int i = 0; i < nv * nv; ++i) { L_H[i] = t.L_H.empty() ? 0.0 : t.L_H[i]; L_Q[i] = t.L_Q[i]; M[i] = t.M[i]; }
  for (int i = 0; i < nv; ++i) { qfrc_smooth[i] = t.qfrc_smooth[i]; qacc_smooth[i] = t.qacc_smooth[i]; }
  ints[0] = t.ncon; ints[1] = t.nefc; ints[2] = t.nlim; ints[3] = t.niter;
  ints[4] = (t.nefc > cap || t.ncon > ccap) ? -1 : 0;
  for (int r = 0; r < t.nefc && r < cap; ++r) zone[r] = t.zone[r];
  for (int c = 0; c < t.ncon && c < ccap; ++c) { con_pair[c] = t.con_pair[c]; con_slot[c] = t.con_slot[c]; }
  *min_nu = t.min_nu;
  ints[5] = static_cast<int>(js::soft::tape_flags(false, t.ran_out, t.warm_used, t.stalled, t.min_nu));
}

// D16 L4: the tape record's layout (core/soft/tape.h) for (nq, nv, maxcon, maxrows, npose): out[24] = nq, nv, ntri, maxcon,
// maxrows, hdr, flags, min_nu, reserved, clamp, zone, con, qpos, qvel, qacc, qadv, LH, LQ, words, n_clamp, n_zone, n_con,
// npose, pose
// The layout arrays' entry counts and names (the request after d5's crash, 2026-11-02): a caller asserts both against its
// own key list, so an entry added to these arrays can never be read silently at the wrong index. New entries go at the END.
static const char* const kTapeLayoutKeys = "nq,nv,ntri,maxcon,maxrows,hdr,flags,min_nu,reserved,clamp,zone,con,qpos,qvel,qacc,"
                                           "qadv,LH,LQ,words,n_clamp,n_zone,n_con,npose,pose";
constexpr int kTapeLayoutN = 24;
int soft_tape_layout_count() { return kTapeLayoutN; }
const char* soft_tape_layout_keys() { return kTapeLayoutKeys; }
void soft_tape_layout(int nq, int nv, int maxcon, int maxrows, int npose, int* out) {
  const js::soft::TapeLayout t = js::soft::tape_layout(nq, nv, maxcon, maxrows, npose);
  const int v[kTapeLayoutN] = {t.nq, t.nv, t.ntri, t.maxcon, t.maxrows, t.hdr, t.flags, t.min_nu, t.reserved, t.clamp, t.zone,
                               t.con, t.qpos, t.qvel, t.qacc, t.qadv, t.LH, t.LQ, t.words, t.n_clamp, t.n_zone, t.n_con, t.npose,
                               t.pose};
  for (int k = 0; k < kTapeLayoutN; ++k) out[k] = v[k];
}

// D16 L4: one record packed on the CPU (lane 0 of 1) from the tape's fields as soft_substep_tape returns them (ints: ncon,
// nefc, nlim, niter, -, flags; L_H, L_Q full nv x nv, lower read), into an f64 record and an f32 record (either may be null)
void soft_tape_pack(int nq, int nv, int maxcon, int maxrows, int npose, int npair, const int* ints, double min_nu,
                    const int* clamp, const int* zone, const int* con_pair, const int* con_slot, const double* q,
                    const double* v, const double* a_star, const double* a_adv, const double* L_H, const double* L_Q,
                    const double* xpos, const double* xquat, double* rec64, float* rec32) {
  const js::soft::TapeLayout t = js::soft::tape_layout(nq, nv, maxcon, maxrows, npose);
  require(npose == 0 || (xpos && xquat), "tape pack: the POSE block needs xpos and xquat");
  assert(js::soft::tape_layout_ok(t, npair) && ints[0] <= maxcon && ints[1] <= maxrows && ints[3] <= 255);
  js::soft::TapeIn<double> in;
  in.ncon = ints[0]; in.nefc = ints[1]; in.nlim = ints[2]; in.niter = ints[3]; in.flags = static_cast<uint32_t>(ints[5]);
  in.min_nu = min_nu; in.clamp = clamp; in.zone = zone; in.con_pair = con_pair; in.con_slot = con_slot;
  in.q = q; in.v = v; in.a_star = a_star; in.a_adv = a_adv; in.L_H = L_H; in.L_Q = L_Q; in.ld_H = nv; in.ld_Q = nv;
  in.xpos = xpos; in.xquat = xquat;
  for (int c = 0; c < in.ncon; ++c) assert(con_pair[c] >= 0 && con_pair[c] < 512 && con_slot[c] >= 0 && con_slot[c] < 128);
  if (rec64) js::soft::tape_pack(rec64, t, in, 0, 1);
  if (rec32) js::soft::tape_pack(rec32, t, in, 0, 1);
}

}  // extern "C"

extern "C" {

// D16 L4 (the v3c request): the same record through tape_pack_range in k_post's order ([LH, LQ), then the rest without
// POSE, then POSE as k_pre writes it), from the bit-word and hand-conmeta sources, for the gate's equality with soft_tape_pack
void soft_tape_pack_alt(int nq, int nv, int maxcon, int maxrows, int npose, int npair, const int* ints, double min_nu,
                        const int* clamp, const int* zone, const int* con_pair, const int* con_slot, const double* q,
                        const double* v, const double* a_star, const double* a_adv, const double* L_H, const double* L_Q,
                        const double* xpos, const double* xquat, double* rec64, float* rec32) {
  const js::soft::TapeLayout t = js::soft::tape_layout(nq, nv, maxcon, maxrows, npose);
  require(js::soft::tape_layout_ok(t, npair) && ints[0] <= maxcon && ints[1] <= maxrows, "tape pack alt: capacities");
  std::vector<uint32_t> cb(t.n_clamp, 0u), zb(t.n_zone, 0xFFFFFFFFu);   // zone: garbage past nefc, which the packer masks
  for (int i = 0; i < nv; ++i) if (clamp[i]) cb[i / 32] |= 1u << (i % 32);
  for (int r = 0; r < ints[1]; ++r) { const uint32_t b = 1u << (r % 32); if (zone[r]) zb[r / 32] |= b; else zb[r / 32] &= ~b; }
  std::vector<double> meta64(maxcon, 0.0);
  std::vector<float> meta32(maxcon, 0.0f);
  for (int c = 0; c < ints[0]; ++c) {
    const uint32_t m = js::soft::hand_conmeta(con_pair[c], con_slot[c], 3, 7, 5);   // condim / row0 / nd: high bits the packer drops
    js::soft::tape_put_u(meta64.data(), c, m);
    js::soft::tape_put_u(meta32.data(), c, m);
  }
  auto run = [&](auto* rec, auto* meta) {
    using S = std::remove_pointer_t<decltype(meta)>;
    js::soft::TapeIn<double> in;
    in.ncon = ints[0]; in.nefc = ints[1]; in.nlim = ints[2]; in.niter = ints[3]; in.flags = static_cast<uint32_t>(ints[5]);
    in.min_nu = min_nu; in.q = q; in.v = v; in.a_star = a_star; in.a_adv = a_adv; in.L_H = L_H; in.L_Q = L_Q;
    in.ld_H = nv; in.ld_Q = nv; in.xpos = xpos; in.xquat = xquat; in.clamp_bits = cb.data(); in.zone_bits = zb.data();
    // con_meta is read as words of the record's scalar: the double pack reads meta64, the float pack meta32, through a
    // TapeIn of that scalar for the entries only
    js::soft::TapeIn<S> e;
    e.ncon = in.ncon; e.con_meta = meta;
    const int end = t.npose > 0 ? t.pose : t.words;
    js::soft::tape_pack_range(rec, t, in, t.LH, t.LQ, 0, 1);
    // the rest: everything but [LH, LQ) and POSE; the contact words come from the conmeta source
    js::soft::tape_pack_range(rec, t, in, 0, t.con, 0, 1);
    js::soft::tape_pack_range(rec, t, e, t.con, t.qpos, 0, 1);
    js::soft::tape_pack_range(rec, t, in, t.qpos, t.LH, 0, 1);
    js::soft::tape_pack_range(rec, t, in, t.LQ, end, 0, 1);
    if (t.npose > 0) js::soft::tape_pack_range(rec, t, in, t.pose, t.words, 0, 1);
  };
  if (rec64) run(rec64, meta64.data());
  if (rec32) run(rec32, meta32.data());
}

// D16 hand (core/soft/hand.h): the layout for (nv, nc, nr, kdof): out[19] = nv, ntri, nc, nr, kdof, M, qfrc, qacc, clamp,
// counts, min_nu, conJ, condof, conmeta, conmu, aref, efcD, rowmeta, words
// The tape layout with the MUS block (2026-11-02): the 24 entries above, then nmus, mus (appended); its own count and names
static const char* const kTapeLayout2Keys = "nq,nv,ntri,maxcon,maxrows,hdr,flags,min_nu,reserved,clamp,zone,con,qpos,qvel,qacc,"
                                            "qadv,LH,LQ,words,n_clamp,n_zone,n_con,npose,pose,nmus,mus";
constexpr int kTapeLayout2N = 26;
int soft_tape_layout2_count() { return kTapeLayout2N; }
const char* soft_tape_layout2_keys() { return kTapeLayout2Keys; }
void soft_tape_layout2(int nq, int nv, int maxcon, int maxrows, int npose, int nmus, int* out) {
  const js::soft::TapeLayout t = js::soft::tape_layout(nq, nv, maxcon, maxrows, npose, nmus);
  const int v[kTapeLayout2N] = {t.nq, t.nv, t.ntri, t.maxcon, t.maxrows, t.hdr, t.flags, t.min_nu, t.reserved, t.clamp, t.zone,
                                t.con, t.qpos, t.qvel, t.qacc, t.qadv, t.LH, t.LQ, t.words, t.n_clamp, t.n_zone, t.n_con, t.npose,
                                t.pose, t.nmus, t.mus};
  for (int k = 0; k < kTapeLayout2N; ++k) out[k] = v[k];
}
// the muscles' per-control-step record: words, then a CPU pack of a_0 and u (the gate's round trip)
int soft_tape_ctl_words(int nmus) { return js::soft::tape_ctl_layout(nmus).words; }
void soft_tape_ctl_pack(int nmus, const double* a0, const double* u, double* rec64, float* rec32) {
  const js::soft::TapeCtlLayout c = js::soft::tape_ctl_layout(nmus);
  if (rec64) js::soft::tape_ctl_pack(rec64, c, a0, u, 0, 1);
  if (rec32) js::soft::tape_ctl_pack(rec32, c, a0, u, 0, 1);
}
// one record with the MUS block (the gate's round trip): soft_tape_pack's arguments plus nmus and lce_prev [nmus]
void soft_tape_pack_mus(int nq, int nv, int maxcon, int maxrows, int npose, int nmus, int npair, const int* ints, double min_nu,
                        const int* clamp, const int* zone, const int* con_pair, const int* con_slot, const double* q,
                        const double* v, const double* a_star, const double* a_adv, const double* L_H, const double* L_Q,
                        const double* xpos, const double* xquat, const double* lce_prev, double* rec64, float* rec32) {
  const js::soft::TapeLayout t = js::soft::tape_layout(nq, nv, maxcon, maxrows, npose, nmus);
  require(js::soft::tape_layout_ok(t, npair) && (npose == 0 || (xpos && xquat)) && (nmus == 0 || lce_prev), "tape pack mus: inputs");
  js::soft::TapeIn<double> in;
  in.ncon = ints[0]; in.nefc = ints[1]; in.nlim = ints[2]; in.niter = ints[3]; in.flags = static_cast<uint32_t>(ints[5]);
  in.min_nu = min_nu; in.clamp = clamp; in.zone = zone; in.con_pair = con_pair; in.con_slot = con_slot;
  in.q = q; in.v = v; in.a_star = a_star; in.a_adv = a_adv; in.L_H = L_H; in.L_Q = L_Q; in.ld_H = nv; in.ld_Q = nv;
  in.xpos = xpos; in.xquat = xquat; in.lce_prev = lce_prev;
  if (rec64) js::soft::tape_pack(rec64, t, in, 0, 1);
  if (rec32) js::soft::tape_pack(rec32, t, in, 0, 1);
}

// (the count and names as for the tape's; min_nu sits at index 10 since 31232470, before the rule "new entries at the END")
static const char* const kHandLayoutKeys = "nv,ntri,nc,nr,kdof,M,qfrc,qacc,clamp,counts,min_nu,conJ,condof,conmeta,conmu,aref,efcD,"
                                           "rowmeta,words";
constexpr int kHandLayoutN = 19;
int soft_hand_layout_count() { return kHandLayoutN; }
const char* soft_hand_layout_keys() { return kHandLayoutKeys; }
void soft_hand_layout(int nv, int nc, int nr, int kdof, int* out) {
  const js::soft::HandLayout h = js::soft::hand_layout(nv, nc, nr, kdof);
  const int v[kHandLayoutN] = {h.nv, h.ntri, h.nc, h.nr, h.kdof, h.M, h.qfrc, h.qacc, h.clamp, h.counts, h.min_nu, h.conJ,
                               h.condof, h.conmeta, h.conmu, h.aref, h.efcD, h.rowmeta, h.words};
  for (int k = 0; k < kHandLayoutN; ++k) out[k] = v[k];
}

// D16 hand: the CPU reference record of one state (what k_pre writes), from the f64 law: the smooth terms (step.h
// smooth_terms), the contacts and rows (rows.h), the contact-frame Jacobian on each contact's support dofs. rec64 / rec32
// [words] (either may be null). Over a capacity (nc contacts, nr rows) the counts carry overflow 1 and the tables stop there.
void soft_hand(void* h, const double* qpos, const double* qvel, const double* ctrl, double foot_friction, int nc, int nr,
               int kdof, double* rec64, float* rec32) {
  const Model& m = act_model(h);
  const js::soft::SoftModel& sm = m.sm;
  const int nv = sm.nv, nb = static_cast<int>(sm.bodies.size());
  const js::soft::HandLayout L = js::soft::hand_layout(nv, nc, nr, kdof);
  require(js::soft::hand_layout_ok(L, static_cast<int>(sm.pairs.size())), "hand: field widths");
  js::soft::SmoothTerms st;
  js::soft::smooth_terms(sm, qpos, qvel, ctrl, st);
  std::vector<js::soft::SoftContact<double>> con;
  js::soft::collide_all(sm.geoms.data(), static_cast<int>(sm.geoms.size()), sm.pairs.data(), static_cast<int>(sm.pairs.size()),
                        st.X.data(), foot_friction, con);
  js::soft::Rows<double> rows;
  js::soft::make_rows(sm.bodies.data(), st.X.data(), nv, sm.dof_invweight0.data(), sm.joints.data(),
                      static_cast<int>(sm.joints.size()), sm.geoms.data(), sm.pairs.data(), con, qpos, qvel, sm.timestep,
                      sm.impratio, rows);
  // each body's chain of dofs
  std::vector<unsigned long long> mask(nb, 0ULL);
  for (int b = 1; b < nb; ++b) {
    const js::soft::SoftBody& bd = sm.bodies[b];
    unsigned long long mk = bd.parent >= 0 ? mask[bd.parent] : 0ULL;
    if (bd.jnt_type == js::soft::kJntFree) for (int k = 0; k < 6; ++k) mk |= 1ULL << (bd.dadr + k);
    else if (bd.jnt_type == js::soft::kJntHinge) mk |= 1ULL << bd.dadr;
    mask[b] = mk;
  }
  std::vector<double> V(L.words, 0.0);          // values
  std::vector<uint32_t> U(L.words, 0u);         // integer words
  std::vector<char> isint(L.words, 0);
  auto put_u = [&](int w, uint32_t x) { U[w] = x; isint[w] = 1; };
  for (int i = 0; i < nv; ++i)
    for (int j = 0; j <= i; ++j) V[L.M + i * (i + 1) / 2 + j] = st.M[static_cast<size_t>(i) * nv + j];
  for (int i = 0; i < nv; ++i) { V[L.qfrc + i] = st.qfrc_smooth[i]; V[L.qacc + i] = st.qacc_smooth[i]; }
  uint32_t cl[2] = {0u, 0u};
  for (int i = 0; i < nv; ++i) if (st.clamped[i]) cl[i / 32] |= 1u << (i % 32);
  put_u(L.clamp, cl[0]); put_u(L.clamp + 1, cl[1]);
  const int ncon = static_cast<int>(con.size());
  int nlim = 0;
  for (int r = 0; r < rows.n; ++r) nlim += rows.type[r] == js::soft::kRowLimit;
  const bool ovf = ncon > nc || rows.n > nr;
  const int nc_w = ncon < nc ? ncon : nc;
  int nr_w = rows.n < nr ? rows.n : nr;   // the rows stop with the contacts: none of a contact past the capacity
  for (int r = 0; r < nr_w; ++r) if (rows.type[r] != js::soft::kRowLimit && rows.id[r] >= nc_w) { nr_w = r; break; }
  put_u(L.counts, static_cast<uint32_t>(nc_w)); put_u(L.counts + 1, static_cast<uint32_t>(nr_w));
  put_u(L.counts + 2, static_cast<uint32_t>(nlim)); put_u(L.counts + 3, ovf ? 1u : 0u);
  {   // min_nu (step.h's SubstepTape.min_nu): the smallest dist + both radii over the contacts of two non-plane geoms
    double mn = 1e300;
    for (int c = 0; c < nc_w; ++c) {
      const js::soft::SoftPair& pr = sm.pairs[con[c].pair];
      const js::soft::SoftGeom &g1 = sm.geoms[pr.g1], &g2 = sm.geoms[pr.g2];
      if (g1.type != 0 && g2.type != 0) mn = std::min(mn, con[c].dist + g1.size[0] + g2.size[0]);
    }
    V[L.min_nu] = mn >= 1e30 ? INFINITY : mn;
  }
  // the contacts: first row, support dofs, contact-frame Jacobian
  std::vector<int> row0(ncon, -1);
  for (int r = 0; r < rows.n; ++r)
    if (rows.type[r] != js::soft::kRowLimit && row0[rows.id[r]] < 0) row0[rows.id[r]] = r;
  std::vector<double> jp1(3 * nv), jp2(3 * nv);
  std::vector<uint8_t> dofs(static_cast<size_t>(nc) * kdof, 0xFF);
  for (int c = 0; c < nc_w; ++c) {
    const js::soft::SoftContact<double>& ct = con[c];
    const js::soft::SoftPair& pr = sm.pairs[ct.pair];
    const int b1 = sm.geoms[pr.g1].body, b2 = sm.geoms[pr.g2].body;
    const unsigned long long plus = mask[b2] & ~mask[b1], minus = mask[b1] & ~mask[b2], sup = plus | minus;
    const double p[3] = {ct.pos.x, ct.pos.y, ct.pos.z};
    js::soft::point_jacobian(sm.bodies.data(), st.X.data(), nv, b2, p, jp2.data(), static_cast<double*>(nullptr));
    js::soft::point_jacobian(sm.bodies.data(), st.X.data(), nv, b1, p, jp1.data(), static_cast<double*>(nullptr));
    int nd = 0;
    for (int i = 0; i < nv; ++i) {
      if (!((sup >> i) & 1ULL)) continue;
      require(nd < kdof, "hand: a contact's support exceeds kdof");
      const double dx = jp2[i] - jp1[i], dy = jp2[nv + i] - jp1[nv + i], dz = jp2[2 * nv + i] - jp1[2 * nv + i];
      for (int k = 0; k < 3; ++k)
        V[L.conJ + (c * 3 + k) * kdof + nd] = ct.frame[k].x * dx + ct.frame[k].y * dy + ct.frame[k].z * dz;
      dofs[static_cast<size_t>(c) * kdof + nd] = static_cast<uint8_t>(i);
      ++nd;
    }
    require(row0[c] >= 0 && row0[c] < 256, "hand: contact row0");
    put_u(L.conmeta + c, js::soft::hand_conmeta(ct.pair, ct.slot, ct.condim, row0[c], nd));
    V[L.conmu + c] = ct.mu;
  }
  for (int w4 = 0; w4 < js::soft::tape_ceil(nc * kdof, 4); ++w4) {
    uint32_t x = 0;
    for (int b = 0; b < 4; ++b) x |= static_cast<uint32_t>(dofs[4 * w4 + b]) << (8 * b);
    put_u(L.condof + w4, x);
  }
  for (int w = L.condof; w < L.conmeta; ++w) if (!isint[w]) put_u(w, 0u);
  // the rows
  for (int r = 0; r < nr_w; ++r) {
    V[L.aref + r] = rows.aref[r];
    V[L.efcD + r] = rows.D[r];
    uint32_t meta;
    if (rows.type[r] == js::soft::kRowLimit) {
      const int dof = sm.joints[rows.id[r]].dof;
      meta = js::soft::hand_rowmeta(js::soft::kHandRowLimit, dof, 0, rows.J[static_cast<size_t>(r) * nv + dof] < 0);
    } else {
      const int c = rows.id[r];
      const uint32_t t = rows.type[r] == js::soft::kRowFrictionless ? js::soft::kHandRowFrictionless : js::soft::kHandRowPyramidal;
      meta = js::soft::hand_rowmeta(t, c, r - row0[c], false);
    }
    put_u(L.rowmeta + r, meta);
  }
  for (int w = L.rowmeta; w < L.words; ++w) if (!isint[w]) put_u(w, 0u);
  for (int w = L.counts; w < L.conJ; ++w) if (!isint[w] && w > L.min_nu) put_u(w, 0u);
  for (int w = 0; w < L.words; ++w) {
    if (isint[w]) {
      if (rec64) js::soft::tape_put_u(rec64, w, U[w]);
      if (rec32) js::soft::tape_put_u(rec32, w, U[w]);
    } else {
      if (rec64) rec64[w] = V[w];
      if (rec32) rec32[w] = static_cast<float>(V[w]);
    }
  }
}

}  // extern "C"

#if !defined(__CUDACC__) || defined(D16_G1_COMDR)
// ---- COMDR (tools/g1_seconds/COMDR_DESIGN.md): a per-world CoM offset of one body (the G1's anchor, torso_link) ----
namespace {
// world i's model: a copy of the shared one with the anchor body's ipos shifted by world i's offset
const js::soft::SoftModel& anc_world_model(const Model& m, const js::soft::SoftModel& sm, int i, js::soft::SoftModel& local) {
  require(!m.anc_off.empty(), "an *_anc entry point without an anchor offset (soft_set_anchor_ipos_offset first)");
  local = sm;
  for (int k = 0; k < 3; ++k) local.bodies[m.anc_body].ipos[k] += m.anc_off[3 * static_cast<size_t>(i) + k];
  return local;
}
}  // namespace

extern "C" {

// body `body`'s ipos += off[i] for world i of the *_anc batch calls; n = 0 or off null: cleared. Mass, inertia, iquat and every
// invweight0-derived constant stay nominal (a stated difference, the design note). The other entry points ignore it.
void soft_set_anchor_ipos_offset(void* h, int body, int n, const double* off) {
  Model& m = *static_cast<Model*>(h);
  if (n == 0 || !off) { m.anc_body = -1; m.anc_n = 0; m.anc_off.clear(); return; }
  require(body >= 1 && body < m.nb, "anchor offset: body out of range (the world cannot move)");
  m.anc_body = body; m.anc_n = n;
  m.anc_off.assign(off, off + 3 * static_cast<size_t>(n));
}

// soft_control_step_batch with world i on a model whose anchor ipos is shifted by world i's offset (n must be the offset's)
void soft_control_step_batch_anc(void* h, int n, double* qpos, double* qvel, double* warm, const double* ctrl, const double* fric,
                                 double foot_friction, int nsub, int iterations, double tolerance, int nthreads, int* stats,
                                 int nbt, const int* body_ids, double* xpos, double* xquat, double* xvel, double* xangvel) {
  const js::soft::SoftModel sm = step_model(h, iterations, tolerance);
  check_bodies(sm, nbt, body_ids, xpos, xquat);
  const Model& mh = *static_cast<Model*>(h);
  require(mh.anc_n == n, "control step batch (anc): the anchor offset was set for another number of worlds");
  const size_t nq = sm.nq, nv = sm.nv, nu = sm.actuators.size();
  for_envs(n, nthreads, [&](int i) {
    js::soft::SoftModel local;
    step_one(anc_world_model(mh, sm, i, local), qpos + i * nq, qvel + i * nv, warm + i * nv, ctrl + i * nu,
             fric ? fric[i] : foot_friction, nsub, stats ? stats + static_cast<size_t>(i) * nsub * 6 : nullptr, nbt, body_ids,
             nbt ? xpos + static_cast<size_t>(i) * nbt * 3 : nullptr, nbt ? xquat + static_cast<size_t>(i) * nbt * 4 : nullptr,
             nbt && xvel ? xvel + static_cast<size_t>(i) * nbt * 3 : nullptr,
             nbt && xangvel ? xangvel + static_cast<size_t>(i) * nbt * 3 : nullptr);
  });
}

// soft_control_step_jvp_batch, the same per-world model
void soft_control_step_jvp_batch_anc(void* h, int n, double* qpos, double* qvel, double* warm, const double* ctrl,
                                     const double* fric, double foot_friction, int nsub, int iterations, double tolerance,
                                     int nthreads, int ndir, const double* vq, const double* vv, const double* vu, double* dq,
                                     double* dv, int* flags, int nbt, const int* body_ids, double* xpos, double* xquat,
                                     double* dxpos, double* dxquat, double* xvel, double* xangvel, double* dxvel,
                                     double* dxangvel) {
  const js::soft::SoftModel sm = step_model(h, iterations, tolerance);
  check_bodies(sm, nbt, body_ids, xpos, xquat);
  require(!dxpos == !dxquat, "jvp batch: dxpos and dxquat together");
  require(!xvel == !xangvel && !dxvel == !dxangvel && (xvel || !dxvel), "jvp batch: velocities and their JVP together");
  const Model& mh = *static_cast<Model*>(h);
  require(mh.anc_n == n, "jvp batch (anc): the anchor offset was set for another number of worlds");
  const size_t nq = sm.nq, nv = sm.nv, nu = sm.actuators.size(), nd = ndir;
  for_envs(n, nthreads, [&](int i) {
    js::soft::SoftModel local;
    jvp_one(anc_world_model(mh, sm, i, local), qpos + i * nq, qvel + i * nv, warm + i * nv, ctrl + i * nu,
            fric ? fric[i] : foot_friction, nsub, ndir, vq + i * nd * nv, vv + i * nd * nv, vu + i * nd * nu, dq + i * nd * nq,
            dv + i * nd * nv, flags ? flags + static_cast<size_t>(i) * nsub * 5 : nullptr, nbt, body_ids,
            nbt ? xpos + static_cast<size_t>(i) * nbt * 3 : nullptr, nbt ? xquat + static_cast<size_t>(i) * nbt * 4 : nullptr,
            nbt && dxpos ? dxpos + i * nd * nbt * 3 : nullptr, nbt && dxquat ? dxquat + i * nd * nbt * 4 : nullptr,
            nbt && xvel ? xvel + static_cast<size_t>(i) * nbt * 3 : nullptr,
            nbt && xangvel ? xangvel + static_cast<size_t>(i) * nbt * 3 : nullptr,
            nbt && dxvel ? dxvel + i * nd * nbt * 3 : nullptr, nbt && dxangvel ? dxangvel + i * nd * nbt * 3 : nullptr);
  });
}

// soft_smooth with body `body`'s ipos shifted by off [3] (one state; line 23's MuJoCo parity of M and qfrc_bias)
void soft_smooth_anchor(void* h, int body, const double* off, const double* qpos, const double* qvel, double* xpos,
                        double* xquat, double* M, double* bias) {
  const Model& m = *static_cast<Model*>(h);
  require(body >= 1 && body < m.nb, "smooth anchor: body out of range");
  std::vector<js::soft::SoftBody> B(m.bodies);
  for (int k = 0; k < 3; ++k) B[body].ipos[k] += off[k];
  std::vector<js::soft::BodyState<double>> X(m.nb);
  std::vector<double> jp(3 * m.nv), jr(3 * m.nv), w(3 * m.nb), al(3 * m.nb), vo(3 * m.nb), ao(3 * m.nb);
  js::soft::fk(B.data(), m.nb, qpos, X.data());
  for (int b = 0; b < m.nb; ++b) {
    for (int k = 0; k < 3; ++k) xpos[3 * b + k] = X[b].xpos[k];
    for (int k = 0; k < 4; ++k) xquat[4 * b + k] = X[b].xquat[k];
  }
  js::soft::mass_matrix(B.data(), m.nb, X.data(), m.nv, m.armature.data(), M, jp.data(), jr.data());
  js::soft::bias(B.data(), m.nb, X.data(), m.nv, qvel, m.gravity, bias, jp.data(), jr.data(), w.data(), al.data(),
                 vo.data(), ao.data());
}

}  // extern "C"
#endif
