#pragma once
// D16 fused env side, Fwd14r's math (engine C, 2026-11-03; tools/d16_fused_env/DESIGN.md): the MuscleMimic MimicReward, its
// deviation measures and the 708-wide observation at the post-step state, from Step14's law-chart outputs. The host build here
// is the reference the device kernel will share (groundwork 2); the formulas transcribe 4fd262cd's imitation.py
// (_ref_at_frames, frame_idx, _mimic_core, _mm_sites, mimic_goal_obs) and gpu_fullbody_vec_env.py's _obs, op for op where it
// matters for the discrete outputs (the frame indices: floor / rint as torch's floor / round, half to even).
// Charts: the law chart's q is the old chart's; the law's v[0:3] is the root's linear velocity in the world and v[3:6] its
// angular velocity in the body frame; the old chart's root qd is [w body, v body] (env14.law_to_old).
#include <cmath>

#include "x14adj_common.h"
#include "tree14_adj.h"

// REW14_PLANT (default off; gates E1 / E2's planted bugs only): 1 lin's R_0 -> R_0', 2 the reference's wf -> 1 - wf, 3 site 2's (head: the only nonzero) offset
// rotation dropped
#ifndef REW14_PLANT
#define REW14_PLANT 0
#endif
// REW14_RV_ANG (default undefined = MuscleMimic's root_vel, and these lines compile out): the root's angular-velocity coefficient in
// root_vel, per (rad/s)^2 (tools/e0speed/KT_REWARD_PROPOSAL.md, KT-width: BeyondMimic's 1 / sigma_w^2 with sigma_w = 3.14). MuscleMimic's
// root_vel is w exp(-k mean_6(e^2)), so each component's coefficient is k / 6 (10 / 6). The knob scales the angular sum inside e[3] by
// 6 REW14_RV_ANG / k, so k e[3] = (k / 6) |dv body|^2 + REW14_RV_ANG |dw body|^2; the linear part and every other term are unchanged.
// Forward and reverse. Set by tools/d16_fused_env/rew14.py from E0_REW14_RV_ANG. (Ported from 62e0bd288 onto the E0 tree, 11-16.)

namespace d16::x14adj {

constexpr int kRS = 17, kRT = 8, kGoal = 277, kObs = 708, kNM14 = 356;

// the site map (tools/d16_fused_env/mimic_sites_x14.json) and MM_TERMS: qpos, qvel, root_pos, root_vel, rpos, rquat, rvel_rot,
// rvel_lin
template <class T> struct Rew14Model {
  int site_b[kRS];
  T site_p[kRS][3], site_q[kRS][4];
  T w[kRT], k[kRT];
  int root_b;   // the 14x body of the reward's root (1)
};
// the reference tables, as _mimic_build lays them out (Ttot frames over the concatenated corpus)
template <class T> struct Rew14Ref {
  const T* rpos; const T* rrot; const T* ang; const T* lin;   // [(kRS - 1) * 3][Ttot]
  const T* root_p; const T* root_q; const T* root_vw;          // [3 | 4 | 3][Ttot]
  const T* ref_q; const T* ref_qd;                             // [Ttot][NQ], [Ttot][NV] (the old chart)
  const T* goal_rpos; const T* goal_root_p; const T* goal_root_qvel;   // [Ttot][48], [Ttot][3], [Ttot][6]
  long ttot;
};
// per world: its clip (start, T, loop) and phase
template <class T> struct Rew14World {
  long start, clipT;
  bool loop;
  T phase;
};
template <class T> struct Rew14Out {
  T r, e[kRT], dev[3];   // dev: mean |d_rpos| over the sites, |root p - ref|, the root's angle to its reference
  T height, upright, maxqd;   // the env's fall gates' inputs: q[2], R[2][2] of the root, max |qd| in the old chart
  int finite;                 // q, v, lce all finite
  long i0, i1;
  T wf;
  T obs[kObs];
};

template <class T> DN_HOST_DEVICE inline void r14_quat_rot(const T* q, const T* v, T* o) {   // R(q) v (q unit, wxyz)
  T R[9];
  qmat(q, R);
  mv(R, v, o);
}
template <class T> DN_HOST_DEVICE inline T r14_angle(const T* a, const T* b) {   // imitation._tq_angle
  using std::sqrt; using std::atan2; using std::abs;
  const T w = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const T c0 = a[0] * b[1] - a[1] * b[0] - a[2] * b[3] + a[3] * b[2];
  const T c1 = a[0] * b[2] + a[1] * b[3] - a[2] * b[0] - a[3] * b[1];
  const T c2 = a[0] * b[3] - a[1] * b[2] + a[2] * b[1] - a[3] * b[0];
  T s = c0 * c0 + c1 * c1 + c2 * c2;
  if (s < T(1e-24)) s = T(1e-24);
  return T(2) * atan2(sqrt(s), abs(w));
}
template <class T> DN_HOST_DEVICE inline void r14_log(const T* qin, T* o) {   // imitation._tq_log
  using std::sqrt; using std::atan2;
  const T sg = qin[0] < T(0) ? T(-1) : T(1);
  const T q[4] = {sg * qin[0], sg * qin[1], sg * qin[2], sg * qin[3]};
  T s = q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
  if (s < T(1e-24)) s = T(1e-24);
  const T nv = sqrt(s), f = T(2) * atan2(nv, q[0]) / nv;
  for (int k = 0; k < 3; ++k) o[k] = q[k + 1] * f;
}

// frame_idx for one world (the any_nonloop branch: a loop clip wraps, a whole clip clamps at its last frame)
template <class T> DN_HOST_DEVICE inline void r14_frames(const Rew14World<T>& wd, long* i0, long* i1, T* wf) {
  using std::floor; using std::fmod;
  const T Tc = static_cast<T>(wd.clipT);
  const T f = (wd.loop ? wd.phase - floor(wd.phase) : wd.phase) * Tc;   // torch's phase % 1.0 for phase >= 0
  const long k = static_cast<long>(floor(f));
  const long last = wd.clipT - 1;
  *i0 = wd.start + (wd.loop ? ((k % wd.clipT) + wd.clipT) % wd.clipT : (k < last ? k : last));
  *i1 = wd.start + (wd.loop ? (((k + 1) % wd.clipT) + wd.clipT) % wd.clipT : (k + 1 < last ? k + 1 : last));
  *wf = f - floor(f);
}

// the host forward for one world: q, v (law chart), lce; s.t is tree14's state (the frames by tree14_pose, the w / vo chains)
// the core (one thread): the reference, the 8 terms, r, the deviation measures and the fall gates' inputs, from the frames and
// the w / vo chains already in s
template <class T>
DN_HOST_DEVICE inline void reward14_core(const Tree14<T>& s, const Rew14Model<T>& M, const Rew14Ref<T>& R,
                                               const Rew14World<T>& wd, const T* q, const T* v, const T* lce, Rew14Out<T>& o) {
  using std::sqrt; using std::exp;
  const long Tt = R.ttot;
  r14_frames(wd, &o.i0, &o.i1, &o.wf);
  const long i0 = o.i0, i1 = o.i1;
  const T wf = REW14_PLANT == 2 ? T(1) - o.wf : o.wf, w0 = T(1) - wf;
  auto lerp = [&](const T* A, long row) { return A[row * Tt + i0] * w0 + A[row * Tt + i1] * wf; };
  // q_ref, qd_ref (_ref_at_frames: scalars linear, quaternion blocks sign-aligned nlerp)
  T qr[NQ], qdr[NV];
  for (int i = 0; i < NQ; ++i) qr[i] = R.ref_q[i0 * NQ + i] * w0 + R.ref_q[i1 * NQ + i] * wf;
  for (int i = 0; i < NV; ++i) qdr[i] = R.ref_qd[i0 * NV + i] * w0 + R.ref_qd[i1 * NV + i] * wf;
  const int qb[3] = {3, 24, 32};
  for (int b = 0; b < 3; ++b) {
    const T* a = R.ref_q + i0 * NQ + qb[b];
    const T* c = R.ref_q + i1 * NQ + qb[b];
    const T d = a[0] * c[0] + a[1] * c[1] + a[2] * c[2] + a[3] * c[3];
    T bl[4], n2 = T(0);
    for (int k = 0; k < 4; ++k) { bl[k] = a[k] * w0 + (d < T(0) ? -c[k] : c[k]) * wf; n2 = n2 + bl[k] * bl[k]; }
    const T nn = sqrt(n2) + T(1e-9);
    for (int k = 0; k < 4; ++k) qr[qb[b] + k] = bl[k] / nn;
  }
  const int fb = M.root_b;
  // qpos: the scalar coordinates squared, mean; plus the mean geodesic angle of the quaternion blocks
  T eq = T(0);
  int nsc = 0;
  for (int i = 0; i < NQ; ++i) {
    const bool quat = (i >= 3 && i < 7) || (i >= 24 && i < 28) || (i >= 32 && i < 36);
    if (quat) continue;
    const T d = q[i] - qr[i];
    eq = eq + d * d;
    ++nsc;
  }
  eq = eq / static_cast<T>(nsc);
  T ang3 = T(0);
  for (int b = 0; b < 3; ++b) ang3 = ang3 + r14_angle(q + qb[b], qr + qb[b]);
  o.e[0] = eq + ang3 / T(3);
  // the root's reference orientation (lerp, then normalized by its norm)
  T rq[4], rn = T(0);
  for (int k = 0; k < 4; ++k) { rq[k] = lerp(R.root_q, k); rn = rn + rq[k] * rq[k]; }
  rn = sqrt(rn);
  for (int k = 0; k < 4; ++k) rq[k] = rq[k] / rn;
  // qvel: [v world, w body, the other dof rates] against [lerp(root_vw), the reference's w body, its other rates]
  T eqv = T(0);
  for (int k = 0; k < 3; ++k) { const T d = v[k] - lerp(R.root_vw, k); eqv = eqv + d * d; }
  for (int k = 0; k < 3; ++k) { const T d = v[3 + k] - qdr[k]; eqv = eqv + d * d; }   // the old chart's qd[0:3] = w body
  for (int i = 6; i < NV; ++i) { const T d = v[i] - qdr[i]; eqv = eqv + d * d; }
  o.e[1] = eqv / static_cast<T>(NV);
  // root_pos (the FK root position) and root_vel (the old chart's [w body, v body] against the reference's)
  T rp[3], erp = T(0);
  for (int k = 0; k < 3; ++k) { rp[k] = lerp(R.root_p, k); const T d = s.xpos[fb][k] - rp[k]; erp = erp + d * d; }
  o.e[2] = erp / T(3);
  T Rr[9], vb[3];
  qmat(s.xquat[fb], Rr);
  mtv(Rr, v, vb);   // v body = R' v world
  T erv = T(0);
  for (int k = 0; k < 3; ++k) { const T d = v[3 + k] - qdr[k]; erv = erv + d * d; }
#ifdef REW14_RV_ANG
  erv = erv * (T(6) * T(REW14_RV_ANG) / M.k[3]);   // the angular sum only (KT-width)
#endif
  for (int k = 0; k < 3; ++k) { const T d = vb[k] - qdr[3 + k]; erv = erv + d * d; }
  o.e[3] = erv / T(6);
  // the sites: P = x_b + R_b p, Q = q_b (x) q_s, V = vo_b + w_b x (R_b p), W = w_b
  T P[kRS][3], Q[kRS][4], Vs[kRS][3], Ws[kRS][3];
  for (int st = 0; st < kRS; ++st) {
    const int b = M.site_b[st];
    T off[3];
    r14_quat_rot(s.xquat[b], M.site_p[st], off);
    if (REW14_PLANT == 3 && st == 2) for (int k = 0; k < 3; ++k) off[k] = M.site_p[st][k];
    for (int k = 0; k < 3; ++k) { P[st][k] = s.xpos[b][k] + off[k]; Ws[st][k] = s.w[b][k]; }
    qmul(s.xquat[b], M.site_q[st], Q[st]);
    T wo[3];
    crs(s.w[b], off, wo);
    for (int k = 0; k < 3; ++k) Vs[st][k] = s.vo[b][k] + wo[k];
  }
  // relative to site 0 (MuscleMimic's quirks kept): rpos world; rrot = log(q0* qs); ang = R_rel' W_s - W_0; lin = R_0 (V_0 - V_s)
  T sr = T(0), sq = T(0), sa = T(0), sl = T(0), dsum = T(0);
  const T q0c[4] = {Q[0][0], -Q[0][1], -Q[0][2], -Q[0][3]};
  for (int st = 1; st < kRS; ++st) {
    const int j = st - 1;
    T qrel[4], lg[3], qrc[4], an[3], dv[3], ln[3];
    qmul(q0c, Q[st], qrel);
    r14_log(qrel, lg);
    qrc[0] = qrel[0]; qrc[1] = -qrel[1]; qrc[2] = -qrel[2]; qrc[3] = -qrel[3];
    r14_quat_rot(qrc, Ws[st], an);
    for (int k = 0; k < 3; ++k) { an[k] = an[k] - Ws[0][k]; dv[k] = Vs[0][k] - Vs[st][k]; }
    if (REW14_PLANT == 1) r14_quat_rot(q0c, dv, ln); else r14_quat_rot(Q[0], dv, ln);
    T dn = T(0);
    for (int k = 0; k < 3; ++k) {
      const long row = 3 * j + k;
      const T d = (P[st][k] - P[0][k]) - lerp(R.rpos, row);
      sr = sr + d * d; dn = dn + d * d;
      const T e2 = lg[k] - lerp(R.rrot, row); sq = sq + e2 * e2;
      const T e3 = an[k] - lerp(R.ang, row); sa = sa + e3 * e3;
      const T e4 = ln[k] - lerp(R.lin, row); sl = sl + e4 * e4;
    }
    dsum = dsum + sqrt(dn);
  }
  const T ns = static_cast<T>(3 * (kRS - 1));
  o.e[4] = sr / ns; o.e[5] = sq / ns; o.e[6] = sa / ns; o.e[7] = sl / ns;
  T r = T(0);
  for (int t = 0; t < kRT; ++t) r = r + M.w[t] * exp(-M.k[t] * o.e[t]);
  o.r = r;
  // the deviation measures mimic_failed reads
  o.dev[0] = dsum / static_cast<T>(kRS - 1);
  T de = T(0);
  for (int k = 0; k < 3; ++k) { const T d = s.xpos[fb][k] - rp[k]; de = de + d * d; }
  o.dev[1] = sqrt(de);
  o.dev[2] = r14_angle(s.xquat[fb], rq);
  // the fall gates' inputs (gpu_fullbody_vec_env.py step / _upright at 4fd262cd) and the finite mask's (q, v, lce part)
  using std::isfinite;
  o.height = q[2];
  o.upright = T(1) - T(2) * (q[4] * q[4] + q[5] * q[5]);
  {
    T m = T(0);
    const T qo[6] = {v[3], v[4], v[5], vb[0], vb[1], vb[2]};
    for (int k = 0; k < 6; ++k) { const T x = qo[k] < T(0) ? -qo[k] : qo[k]; if (x > m) m = x; }
    for (int i = 6; i < NV; ++i) { const T x = v[i] < T(0) ? -v[i] : v[i]; if (x > m) m = x; }
    o.maxqd = m;
    int fin = 1;
    for (int i = 0; i < NQ; ++i) fin &= isfinite(q[i]) ? 1 : 0;
    for (int i = 0; i < NV; ++i) fin &= isfinite(v[i]) ? 1 : 0;
    if (lce) for (int i = 0; i < kNM14; ++i) fin &= isfinite(lce[i]) ? 1 : 0;   // (the device checks lce on lanes)
    o.finite = fin;
  }
}

// the obs (lanes over its 708 entries): [q[2:], qd (old chart), lce, mimic_goal_obs(phase)]; vb = R' v world (the core's)
template <class T>
DN_HOST_DEVICE inline void reward14_obs(const Rew14Ref<T>& R, const Rew14World<T>& wd, const T* q, const T* v, const T* lce,
                                              const T* vb, T* obs, int lane) {
  (void)lane;
  using std::rint;
  long kf = static_cast<long>(rint(wd.phase * static_cast<T>(wd.clipT)));
  if (kf < 0) kf = 0;
  if (kf > wd.clipT - 1) kf = wd.clipT - 1;
  const long f = wd.start + kf, end = wd.start + wd.clipT - 1;
  X14_FOR(p, kObs) {
    T x;
    if (p < 38) x = q[p + 2];
    else if (p < 41) x = v[3 + (p - 38)];
    else if (p < 44) x = vb[p - 41];
    else if (p < 75) x = v[6 + (p - 44)];
    else if (p < 75 + kNM14) x = lce[p - 75];
    else {
      const int g0 = p - (75 + kNM14);   // the goal block: 48, then 4 x (3 + 6 + 48), then the phase
      if (g0 < 48) x = R.goal_rpos[f * 48 + g0];
      else if (g0 < 48 + 4 * 57) {
        const int jj = (g0 - 48) / 57 + 1, c = (g0 - 48) % 57;
        const long g = f + 20 * jj < end ? f + 20 * jj : end;
        if (c < 3) x = R.goal_root_p[g * 3 + c] - R.goal_root_p[f * 3 + c];
        else if (c < 9) x = R.goal_root_qvel[g * 6 + (c - 3)] - R.goal_root_qvel[f * 6 + (c - 3)];
        else x = R.goal_rpos[g * 48 + (c - 9)];
      } else {
        x = static_cast<T>(kf) / static_cast<T>(wd.clipT);
      }
    }
    obs[p] = x;
  }
  X14_SYNC();
}

// the host forward for one world (E1's build): the frames, the chains, the core, the obs
template <class T>
inline void reward14_host(Tree14<T>& s, const T* V, const Rew14Model<T>& M, const Rew14Ref<T>& R, const Rew14World<T>& wd,
                          const T* q, const T* v, const T* lce, Rew14Out<T>& o) {
  for (int i = 0; i < NQ; ++i) s.q[i] = q[i];
  for (int i = 0; i < NV; ++i) { s.v[i] = v[i]; s.a[i] = T(0); s.lam[i] = T(0); }
  tree14_pose(s, V);
  tree14_chains(s, V, 0);
  reward14_core(s, M, R, wd, q, v, lce, o);
  T Rr[9], vb[3];
  qmat(s.xquat[M.root_b], Rr);
  mtv(Rr, v, vb);
  reward14_obs(R, wd, q, v, lce, vb, o.obs, 0);
}


// ---- Bwd14r's host reverse (E2's reference build): rb = r's cotangent, ob [708] the obs'. Out (added): qg [40] RAW (each
// rotation's tangent cotangent t goes out as 2 q (x) [0, t], which Step14.backward projects back, 1/2 Im(conj(q) (x) g)), vg [37]
// (the law chart), lg [356]. The sites' cotangents become each body's wrench (force; torque about O = the root's origin, tree14's
// convention) and its twist cotangents (w_bar, vo_bar); tree14_up (the transposed rounds, the couples, the projections) takes them
// to the reduced tangent dofs. REW14_PLANT 11 / 12 / 13 (E2's plants): the site velocity's rotation couple dropped / rrot's
// inverse-Jacobian correction dropped / the root's R' v couple dropped.
template <class T> DN_HOST_DEVICE inline void r14_angle_grad(const T* a, const T* b, T scale, T* ga) {   // ga += scale d r14_angle(a, b) / d a (raw)
  using std::sqrt; using std::abs;
  const T w = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const T c0 = a[0] * b[1] - a[1] * b[0] - a[2] * b[3] + a[3] * b[2];
  const T c1 = a[0] * b[2] + a[1] * b[3] - a[2] * b[0] - a[3] * b[1];
  const T c2 = a[0] * b[3] - a[1] * b[2] + a[2] * b[1] - a[3] * b[0];
  const T s2 = c0 * c0 + c1 * c1 + c2 * c2;
  const bool live = !(s2 < T(1e-24));
  const T y = sqrt(live ? s2 : T(1e-24)), x = abs(w), den = x * x + y * y;
  const T sw = w > T(0) ? T(1) : (w < T(0) ? T(-1) : T(0));
  const T dy_c = live ? T(1) / y : T(0);   // dy = (c . dc) / y
  const T fy = T(2) * x / den, fx = -T(2) * y / den;
  const T dc0[4] = {b[1], -b[0], -b[3], b[2]}, dc1[4] = {b[2], b[3], -b[0], -b[1]}, dc2[4] = {b[3], -b[2], b[1], -b[0]};
  for (int k = 0; k < 4; ++k)
    ga[k] += scale * (fy * dy_c * (c0 * dc0[k] + c1 * dc1[k] + c2 * dc2[k]) + fx * sw * b[k]);
}

// the reverse (one thread), after the frames, the chains and the core (o): the raw parts into qg / vg / lg, the sites' wrenches and
// twist cotangents into s.acc (zeroed here), the root's body-frame couple into troot. tree14_up and reward14_raw finish it.
template <class T>
DN_HOST_DEVICE inline void reward14_reverse(Tree14<T>& s, const Rew14Model<T>& M, const Rew14Ref<T>& R, const Rew14Out<T>& o,
                                                  const T* q, const T* v, T rb, const T* ob, T* qg, T* vg, T* lg, T* troot) {
  using std::sqrt; using std::exp; using std::sin; using std::cos;
  const long Tt = R.ttot, i0 = o.i0, i1 = o.i1;
  const T wf = REW14_PLANT == 2 ? T(1) - o.wf : o.wf, w0 = T(1) - wf;
  auto lerp = [&](const T* A, long row) { return A[row * Tt + i0] * w0 + A[row * Tt + i1] * wf; };
  T eb[kRT];
  for (int t = 0; t < kRT; ++t) eb[t] = rb * M.w[t] * (-M.k[t]) * exp(-M.k[t] * o.e[t]);
  T qr[NQ], qdr[NV];   // the reference again (as the forward)
  for (int i = 0; i < NQ; ++i) qr[i] = R.ref_q[i0 * NQ + i] * w0 + R.ref_q[i1 * NQ + i] * wf;
  for (int i = 0; i < NV; ++i) qdr[i] = R.ref_qd[i0 * NV + i] * w0 + R.ref_qd[i1 * NV + i] * wf;
  const int qb[3] = {3, 24, 32};
  for (int b = 0; b < 3; ++b) {
    const T* a = R.ref_q + i0 * NQ + qb[b];
    const T* c = R.ref_q + i1 * NQ + qb[b];
    const T d = a[0] * c[0] + a[1] * c[1] + a[2] * c[2] + a[3] * c[3];
    T bl[4], n2 = T(0);
    for (int k = 0; k < 4; ++k) { bl[k] = a[k] * w0 + (d < T(0) ? -c[k] : c[k]) * wf; n2 = n2 + bl[k] * bl[k]; }
    const T nn = sqrt(n2) + T(1e-9);
    for (int k = 0; k < 4; ++k) qr[qb[b] + k] = bl[k] / nn;
  }
  const int fb = M.root_b;
  // qpos: the scalars, then each quaternion block's angle (raw)
  int nsc = 0;
  for (int i = 0; i < NQ; ++i) if (!((i >= 3 && i < 7) || (i >= 24 && i < 28) || (i >= 32 && i < 36))) ++nsc;
  for (int i = 0; i < NQ; ++i) {
    if ((i >= 3 && i < 7) || (i >= 24 && i < 28) || (i >= 32 && i < 36)) continue;
    qg[i] += eb[0] * T(2) * (q[i] - qr[i]) / static_cast<T>(nsc);
  }
  for (int b = 0; b < 3; ++b) r14_angle_grad(q + qb[b], qr + qb[b], eb[0] / T(3), qg + qb[b]);
  // qvel (the law chart's v directly)
  for (int k = 0; k < 3; ++k) vg[k] += eb[1] * T(2) * (v[k] - lerp(R.root_vw, k)) / static_cast<T>(NV);
  for (int k = 0; k < 3; ++k) vg[3 + k] += eb[1] * T(2) * (v[3 + k] - qdr[k]) / static_cast<T>(NV);
  for (int i = 6; i < NV; ++i) vg[i] += eb[1] * T(2) * (v[i] - qdr[i]) / static_cast<T>(NV);
  // root_pos: x_root = q[0:3]
  for (int k = 0; k < 3; ++k) qg[k] += eb[2] * T(2) * (s.xpos[fb][k] - lerp(R.root_p, k)) / T(3);
  // root_vel and the obs's v body u = R' v world: u_bar from both; v_bar[0:3] += R u_bar; the root's body-frame couple u_bar x u
  T Rr[9], u[3], ub[3];
  qmat(s.xquat[fb], Rr);
  mtv(Rr, v, u);
#ifdef REW14_RV_ANG
  const T rv_s = T(6) * T(REW14_RV_ANG) / M.k[3];   // the forward's angular scale (KT-width)
#endif
  for (int k = 0; k < 3; ++k) {
#ifdef REW14_RV_ANG
    vg[3 + k] += eb[3] * T(2) * rv_s * (v[3 + k] - qdr[k]) / T(6);
#else
    vg[3 + k] += eb[3] * T(2) * (v[3 + k] - qdr[k]) / T(6);
#endif
    ub[k] = eb[3] * T(2) * (u[k] - qdr[3 + k]) / T(6) + ob[41 + k];
  }
  T Rub[3];
  mv(Rr, ub, Rub);
  for (int k = 0; k < 3; ++k) vg[k] += Rub[k];
  troot[0] = troot[1] = troot[2] = T(0);
  if (REW14_PLANT != 13) crs(ub, u, troot);
  // the obs's other slices
  for (int i = 2; i < NQ; ++i) qg[i] += ob[i - 2];
  for (int k = 0; k < 3; ++k) vg[3 + k] += ob[38 + k];
  for (int i = 6; i < NV; ++i) vg[i] += ob[44 + (i - 6)];
  if (lg) for (int m = 0; m < kNM14; ++m) lg[m] += ob[75 + m];
  // the sites (the forward's quantities again)
  T P[kRS][3], Q[kRS][4], Vs[kRS][3], Ws[kRS][3], off[kRS][3];
  for (int st = 0; st < kRS; ++st) {
    const int b = M.site_b[st];
    r14_quat_rot(s.xquat[b], M.site_p[st], off[st]);
    if (REW14_PLANT == 3 && st == 2) for (int k = 0; k < 3; ++k) off[st][k] = M.site_p[st][k];
    for (int k = 0; k < 3; ++k) { P[st][k] = s.xpos[b][k] + off[st][k]; Ws[st][k] = s.w[b][k]; }
    qmul(s.xquat[b], M.site_q[st], Q[st]);
    T wo[3];
    crs(s.w[b], off[st], wo);
    for (int k = 0; k < 3; ++k) Vs[st][k] = s.vo[b][k] + wo[k];
  }
  T Pb[kRS][3] = {}, eps[kRS][3] = {}, Vb[kRS][3] = {}, Wb[kRS][3] = {};
  const T q0c[4] = {Q[0][0], -Q[0][1], -Q[0][2], -Q[0][3]};
  T R0[9];
  qmat(Q[0], R0);
  const T ns = static_cast<T>(3 * (kRS - 1));
  for (int st = 1; st < kRS; ++st) {
    const int j = st - 1;
    T qrel[4], phi[3], qrc[4], an[3], dv[3], ln[3], Rrel[9];
    qmul(q0c, Q[st], qrel);
    r14_log(qrel, phi);
    qrc[0] = qrel[0]; qrc[1] = -qrel[1]; qrc[2] = -qrel[2]; qrc[3] = -qrel[3];
    r14_quat_rot(qrc, Ws[st], an);
    for (int k = 0; k < 3; ++k) { an[k] = an[k] - Ws[0][k]; dv[k] = Vs[0][k] - Vs[st][k]; }
    if (REW14_PLANT == 1) r14_quat_rot(q0c, dv, ln); else r14_quat_rot(Q[0], dv, ln);
    qmat(qrel, Rrel);
    T gp[3], gr[3], ga[3], gl[3];
    for (int k = 0; k < 3; ++k) {
      const long row = 3 * j + k;
      gp[k] = eb[4] * T(2) * ((P[st][k] - P[0][k]) - lerp(R.rpos, row)) / ns;
      gr[k] = eb[5] * T(2) * (phi[k] - lerp(R.rrot, row)) / ns;
      ga[k] = eb[6] * T(2) * (an[k] - lerp(R.ang, row)) / ns;
      gl[k] = eb[7] * T(2) * (ln[k] - lerp(R.lin, row)) / ns;
    }
    // rpos
    for (int k = 0; k < 3; ++k) { Pb[st][k] += gp[k]; Pb[0][k] -= gp[k]; }
    // rrot = log(qrel), qrel -> Exp(eta) qrel: eta_bar = J_l^-1(phi)' g = g + 1/2 phi x g + c phi x (phi x g)
    T eta[3], pg[3], ppg[3];
    const T th2 = phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2], th = sqrt(th2);
    const T c = th < T(1e-4) ? T(1) / T(12) + th2 / T(720) : (T(1) / th2 - (T(1) + cos(th)) / (T(2) * th * sin(th)));
    crs(phi, gr, pg); crs(phi, pg, ppg);
    for (int k = 0; k < 3; ++k) eta[k] = REW14_PLANT == 12 ? gr[k] : gr[k] + T(0.5) * pg[k] + c * ppg[k];
    // ang = R_rel' W_s - W_0: W_bar_s += R_rel g; W_bar_0 -= g; eta_bar += (R_rel g) x W_s
    T Rg[3], e2[3];
    mv(Rrel, ga, Rg);
    crs(Rg, Ws[st], e2);
    for (int k = 0; k < 3; ++k) { Wb[st][k] += Rg[k]; Wb[0][k] -= ga[k]; eta[k] += e2[k]; }
    T e0w[3];
    mv(R0, eta, e0w);   // eta lives in site 0's frame: eps_s += R_0 eta, eps_0 -= R_0 eta
    for (int k = 0; k < 3; ++k) { eps[st][k] += e0w[k]; eps[0][k] -= e0w[k]; }
    // lin = R_0 (V_0 - V_s): V_bar_0 += R_0' g; V_bar_s -= R_0' g; eps_0 += lin x g
    T Rtg[3], lg3[3];
    mtv(R0, gl, Rtg);
    crs(ln, gl, lg3);
    for (int k = 0; k < 3; ++k) { Vb[0][k] += Rtg[k]; Vb[st][k] -= Rtg[k]; eps[0][k] += lg3[k]; }
  }
  // the sites into their bodies: force, torque about O (the root's origin), w_bar, vo_bar
#if !defined(__CUDA_ARCH__)
  for (int b = 0; b < NB; ++b) for (int w = 0; w < kMsg; ++w) s.acc[b][w] = T(0);   // (the device zeroes it on lanes)
#endif
  for (int st = 0; st < kRS; ++st) {
    const int b = M.site_b[st];
    T rel[3], tq[3], vw[3], cpl[3], ow[3];
    for (int k = 0; k < 3; ++k) rel[k] = P[st][k] - s.xpos[fb][k];
    crs(rel, Pb[st], tq);
    crs(Vb[st], s.w[b], vw);
    crs(off[st], vw, cpl);
    crs(off[st], Vb[st], ow);
    for (int k = 0; k < 3; ++k) {
      s.acc[b][kMF + k] += Pb[st][k];
      s.acc[b][kMT + k] += tq[k] + eps[st][k] + (REW14_PLANT == 11 ? T(0) : cpl[k]);
      s.acc[b][kMW + k] += ow[k] + Wb[st][k];
      s.acc[b][kMVO + k] += Vb[st][k];
    }
  }
}

// after tree14_up: the reduced tangent dofs tq (+ the root's couple) to the raw q (one thread)
template <class T> DN_HOST_DEVICE inline void reward14_raw(const T* q, const T* tqin, const T* troot, T* qg) {
  T tq[NV];
  for (int i = 0; i < NV; ++i) tq[i] = tqin[i];
  for (int k = 0; k < 3; ++k) tq[3 + k] += troot[k];
  for (int k = 0; k < 3; ++k) qg[k] += tq[k];
  const int rq[3] = {3, 24, 32}, rd[3] = {3, 23, 30};
  for (int b = 0; b < 3; ++b) {
    const T tv4[4] = {T(0), T(2) * tq[rd[b]], T(2) * tq[rd[b] + 1], T(2) * tq[rd[b] + 2]};
    T g4[4];
    qmul(q + rq[b], tv4, g4);
    for (int k = 0; k < 4; ++k) qg[rq[b] + k] += g4[k];
  }
  for (int d = 6; d < NV; ++d) {
    if ((d >= 23 && d < 26) || (d >= 30 && d < 33)) continue;
    qg[d < 23 ? d + 1 : (d < 30 ? d + 2 : d + 3)] += tq[d];
  }
#if !defined(__CUDA_ARCH__)
  for (int b = 1; b < NB; ++b) {   // the address map against the generated tables
    const int qa = X14T(Qadr)[b], da = X14T(Dadr)[b];
    if (qa < 0 || da < 6 || (da >= 23 && da < 26) || (da >= 30 && da < 33)) continue;
    assert((da < 23 ? da + 1 : (da < 30 ? da + 2 : da + 3)) == qa && "reward14: the hinge dof -> q address map");
    (void)qa;
  }
#endif
}

// the host reverse for one world (E2's build)
template <class T>
inline void reward14_vjp_host(Tree14<T>& s, const T* V, const Rew14Model<T>& M, const Rew14Ref<T>& R, const Rew14World<T>& wd,
                              const T* q, const T* v, const T* lce, T rb, const T* ob, T* qg, T* vg, T* lg, Rew14Out<T>& o) {
  reward14_host(s, V, M, R, wd, q, v, lce, o);
  T troot[3];
  reward14_reverse(s, M, R, o, q, v, rb, ob, qg, vg, lg, troot);
  T tq[NV] = {}, tv[NV] = {};
  tree14_up(s, V, tq, tv, 0);
  for (int i = 0; i < NV; ++i) vg[i] += tv[i];
  reward14_raw(q, tq, troot, qg);
}

}  // namespace d16::x14adj
