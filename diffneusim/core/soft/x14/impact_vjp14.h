#pragma once
// The impact phase in reverse on the CPU reference (law14.h impact_phase), host, double. The phase maps the substep's start state
// (q, v) to the velocity change dv and the displacement dq (both [nv + 6 nobj]: the body's dofs, then 6 per object); this is the
// vector-Jacobian product of that map with the selection held (which contacts fire in which round and each round's leader: piecewise
// constant in (q, v), the record's), q in its tangent coordinates (seed_q14's for the body, then each object's position and its
// own-frame rotation). docs/impact-rounds.md's reverse, a chain over the rounds, last round first:
//   - round k's impulse in reverse: the implicit function theorem on its fixed point (A_k, b_k = S J_k v_k; C_r, C_p per contact
//     state; the device's x14adj/impact14_adj.h), given dv_k's cotangent g + tau_k r + (v_{k+1}'s, from the later rounds). It gives
//     v_k's cotangent through b_k, the rows' and the mass matrix's
//   - the rows at the touches: their cotangent to each touch's normal and point (the frame, the levers, the body's point Jacobian's
//     point) and to q
//   - the touches by the implicit function theorem (x14adj/touch14_adj.h): to the round's velocity (the ball's, the body's twist), the
//     geom's pose, the ball's centre at the last event, and, for the round's leader, its s (the round's segment: into the event times
//     and the later rounds' paths); the centre back through the earlier segments (touch_centre_jac: their velocities and s)
//   - the position correction dq = sum_k tau_k dv_k: tau_k r into dv_k's cotangent, dv_k . r into tau_k's (tau_k = s_1 + ... + s_k)
//   - q's terms (the mass matrix, the rows' Jacobians at held points, the bodies' origins and twists, the geoms' poses) gathered with
//     their cotangents and taken in one forward pass over q's tangent (Dual, in chunks of kVjpChunk directions)
// impact_tape14 runs impact_phase's arithmetic again, keeping every intermediate, and asserts that the record it rebuilds equals
// impact_phase's bit for bit. plant (a test's control, 0 otherwise): 1 drops dq's tau r into dv, 2 holds the rows' geometry (the
// touches' normal and point), 3 drops the leaders' s, 4 drops dq's dv . r into tau.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <vector>

#include "jvp14.h"   // law14.h, and the Dual math's ADL names its templates call
#include "../x14adj/touch14_adj.h"

namespace js::soft::x14 {

constexpr int kVjpChunk = 16;   // q's tangent directions per Dual pass

struct ImpCon14 { int kind, obj, con, other; const ObjPair14* pr; double dist; V3<double> normal; };   // impact_phase's Con

struct ImpTouch14 {             // a fired contact's touch, as the replay found it
  int k = -1, how = kTouchNone;  // its staged contact (ImpTape14::cons) and how its touch was found
  double s = 0.0;
  double nrm[3] = {0.0, 0.0, 0.0};   // the rows' normal (a pair's from its first object to its second)
  double pos[3] = {0.0, 0.0, 0.0};   // a body contact's point on the body
  double d_end = 0.0, vn = 0.0;                                 // the floor's touch inputs
  double dc[3] = {0.0, 0.0, 0.0}, dv[3] = {0.0, 0.0, 0.0};      // a pair's
};

struct ImpRound14 {
  std::vector<double> vel;       // v_k [n], the round's velocity (and its segment's)
  std::vector<double> J, Z, A, b, p, dv, mu, sc;   // rows [3 nf][n], M^-1 rows [3 nf][n], A, b = S J v, p, dv [n], mu [nf], S [3 nf]
  std::vector<ImpTouch14> grp;   // the group, in impulse order
  double s = 0.0, tau = 0.0;     // its segment's s (the leader's touch; 0 without one) and its event's time before the substep's start
  int lead = -1;                 // the group's member whose touch set the event, -1 none
};

struct ImpTape14 {
  Impact14 imp;
  std::vector<Pose14<double>> X;
  std::vector<double> LM;        // the body's M, factored
  std::vector<ImpCon14> cons;
  std::vector<ImpRound14> rounds;
};

// the twist of body b at velocity v (its origin's velocity vx and its angular velocity w, world frame); jb, jr [3 nv] its Jacobians there
inline void imp_twist14(const Model14& m, const std::vector<Pose14<double>>& X, int b, const double* v, double* vx, double* w,
                        double* jb, double* jr) {
  const int nv = m.nv;
  jac(m, X, b, X[b].xpos, jb, jr);
  for (int a = 0; a < 3; ++a) {
    vx[a] = 0.0; w[a] = 0.0;
    for (int k = 0; k < nv; ++k) { vx[a] += jb[a * nv + k] * v[k]; w[a] += jr[a * nv + k] * v[k]; }
  }
}

// the replay of impact_phase (its arithmetic, in its order) keeping each round's intermediates; asserts its record is impact_phase's
inline void impact_tape14(const Model14& m, const double* qpos, const double* qvel, const unsigned char* active,
                          const std::vector<std::vector<ObjCon14>>& obc, ImpTape14& tp) {
  const int nv = m.nv, nob = static_cast<int>(m.objects.size()), n = nv + 6 * nob;
  tp = ImpTape14{};
  impact_phase(m, qpos, qvel, active, obc, tp.imp);
  if (tp.imp.nfired == 0) return;
  std::vector<Pose14<double>>& X = tp.X;
  fk(m, qpos, X);
  auto obase = [&](int k) { return nv + 6 * k; };
  std::vector<double> vel(n);
  for (int k = 0; k < n; ++k) vel[k] = k < nv ? qvel[k] : qvel[m.objects[(k - nv) / 6].dadr + (k - nv) % 6];
  std::vector<double> jb(3 * static_cast<size_t>(nv)), jr(3 * static_cast<size_t>(nv));
  std::vector<ImpCon14>& cons = tp.cons;
  Rows<double> rf;
  std::vector<SoftContact<double>> cf;
  for (int i = 0; i < nob; ++i) {
    const Object14& o = m.objects[i];
    if ((active && !active[i])) continue;
    const double* q = qpos + o.qadr;
    if (o.floor >= 0 && m.obj_pairs[o.floor].law == kLawImpact && object_floor_rows(m, o, q, qvel + o.dadr, rf, cf) > 0)
      cons.push_back(ImpCon14{0, i, -1, -1, &m.obj_pairs[o.floor], cf[0].dist, cf[0].frame[0]});
    for (size_t c = 0; c < obc[i].size(); ++c) {
      const ObjCon14& oc = obc[i][c];
      const ObjPair14& pr = m.obj_pairs[oc.pair];
      if (pr.law != kLawImpact) continue;
      cons.push_back(ImpCon14{oc.kind == kConBody ? 1 : 2, i, static_cast<int>(c), oc.other, &pr, oc.c.dist, oc.c.frame[0]});
    }
  }
  const int ncon = static_cast<int>(cons.size());
  auto twist = [&](int b, const std::vector<double>& v, double* vx, double* w) {
    imp_twist14(m, X, b, v.data(), vx, w, jb.data(), jr.data());
  };
  std::vector<ImpRound14>& path = tp.rounds;   // each round's segment: (its vel, its s)
  double tlast = 0.0;
  const double lim = kTouchBound * m.timestep;
  auto centre = [&](int i, double* cw) {
    const double* q = qpos + m.objects[i].qadr;
    for (int a = 0; a < 3; ++a) cw[a] = q[a];
    for (const ImpRound14& sj : path)
      for (int a = 0; a < 3; ++a) cw[a] -= sj.vel[obase(i) + a] * sj.s;
  };
  std::vector<double> dep(ncon, 0.0);   // each body contact's depth, as law14.h impact_phase takes it (the order of dropping dependent contacts)
  auto touch_of = [&](int k, double far, double* s, double* vt, double* rows, ImpTouch14* t) {
    const ImpCon14& ck = cons[k];
    const int i = ck.obj;
    const Object14& o = m.objects[i];
    const double* q = qpos + o.qadr;
    if (ck.kind == 1) {
      const SoftGeom& g = m.geoms[ck.other];
      const double* xo = X[g.body].xpos;
      double cb[3] = {q[0], q[1], q[2]}, nxt[3], vx[3], w[3];
      for (const ImpRound14& sj : path) {
        twist(g.body, sj.vel, vx, w);
        touch_centre(cb, sj.vel.data() + obase(i), xo, vx, w, sj.s, nxt);
        for (int a = 0; a < 3; ++a) cb[a] = nxt[a];
      }
      twist(g.body, vel, vx, w);
      PreContact<double> pc;
      const int r = touch_find<double, double>(cb, vel.data() + obase(i), o.size[0], g.type, geom_pose(X[g.body], g), g.size, xo, vx, w,
                                               far, &pc, s);
      assert(r != kTouchRefused && "the impact phase's touch: the ball's centre inside the geom where its touch's geometry is needed");
      if (r == kTouchNone) return r;
      *vt = touch_vn(pc, vel.data() + obase(i), xo, vx, w);
      const SoftContact<double> ct = obj_contact(pc, ck.other, *ck.pr);
      const double pb[3] = {pc.pos.x, pc.pos.y, pc.pos.z};
      const double po[3] = {q[0] + pc.normal.x * o.size[0], q[1] + pc.normal.y * o.size[0], q[2] + pc.normal.z * o.size[0]};
      dep[k] = std::sqrt((pb[0] - po[0]) * (pb[0] - po[0]) + (pb[1] - po[1]) * (pb[1] - po[1]) + (pb[2] - po[2]) * (pb[2] - po[2]));
      obj_body_rows(m, X, qpos, i, ck.other, ct.frame, pb, po, rows, jb.data());
      t->nrm[0] = pc.normal.x; t->nrm[1] = pc.normal.y; t->nrm[2] = pc.normal.z;
      for (int a = 0; a < 3; ++a) t->pos[a] = pb[a];
      return r;
    }
    double ca[3];
    centre(i, ca);
    std::fill(rows, rows + 3 * static_cast<size_t>(n), 0.0);
    V3<double> fr[3];
    double Jo[3][6];
    if (ck.kind == 0) {
      const double nn[3] = {ck.normal.x, ck.normal.y, ck.normal.z};
      double d_end = ck.dist, vn = 0.0;
      for (int a = 0; a < 3; ++a) { d_end += nn[a] * (ca[a] - q[a]); vn += nn[a] * vel[obase(i) + a]; }
      const int r = touch_floor<double, double>(d_end, vn, far, s);
      if (r == kTouchNone) return r;
      *vt = vn;
      t->d_end = d_end; t->vn = vn;
      for (int a = 0; a < 3; ++a) t->nrm[a] = nn[a];
      make_frame(ck.normal, V3<double>{0.0, 0.0, 0.0}, fr);
      const double pt[3] = {q[0] - nn[0] * o.size[0], q[1] - nn[1] * o.size[0], q[2] - nn[2] * o.size[0]};
      object_point_jac(q, pt, Jo);
      for (int d = 0; d < 3; ++d)
        for (int c = 0; c < 6; ++c) rows[d * n + obase(i) + c] = fr[d].x * Jo[0][c] + fr[d].y * Jo[1][c] + fr[d].z * Jo[2][c];
      return r;
    }
    const Object14& ob = m.objects[ck.other];
    const double* qb = qpos + ob.qadr;
    double cw[3], dc[3], dvv[3], nt[3], Jx[3][6];
    centre(ck.other, cw);
    for (int a = 0; a < 3; ++a) { dc[a] = cw[a] - ca[a]; dvv[a] = vel[obase(ck.other) + a] - vel[obase(i) + a]; }
    const int r = touch_pair<double, double>(dc, dvv, o.size[0] + ob.size[0], far, s, nt);
    if (r == kTouchNone) return r;
    *vt = nt[0] * dvv[0] + nt[1] * dvv[1] + nt[2] * dvv[2];
    for (int a = 0; a < 3; ++a) { t->dc[a] = dc[a]; t->dv[a] = dvv[a]; t->nrm[a] = nt[a]; }
    make_frame(V3<double>{nt[0], nt[1], nt[2]}, V3<double>{0.0, 0.0, 0.0}, fr);
    const double pa[3] = {q[0] + nt[0] * o.size[0], q[1] + nt[1] * o.size[0], q[2] + nt[2] * o.size[0]};
    const double pbb[3] = {qb[0] - nt[0] * ob.size[0], qb[1] - nt[1] * ob.size[0], qb[2] - nt[2] * ob.size[0]};
    object_point_jac(q, pa, Jo);
    object_point_jac(qb, pbb, Jx);
    for (int d = 0; d < 3; ++d)
      for (int c = 0; c < 6; ++c) {
        rows[d * n + obase(ck.other) + c] = fr[d].x * Jx[0][c] + fr[d].y * Jx[1][c] + fr[d].z * Jx[2][c];
        rows[d * n + obase(i) + c] -= fr[d].x * Jo[0][c] + fr[d].y * Jo[1][c] + fr[d].z * Jo[2][c];
      }
    return r;
  };
  std::vector<double> trows(static_cast<size_t>(ncon) * 3 * n);
  std::vector<ImpTouch14> tt(ncon);
  int nfired = 0;
  for (int round = 0;; ++round) {
    const bool first = path.empty();
    const double far = first ? lim : std::max(-lim, tlast);
    std::vector<int> how(ncon, kTouchNone);
    std::vector<double> sref(ncon, 0.0), vt(ncon, 0.0);
    std::vector<char> closing(ncon, 0);
    int nclosing = 0;
    for (int k = 0; k < ncon; ++k) {
      tt[k] = ImpTouch14{};
      how[k] = touch_of(k, far, &sref[k], &vt[k], trows.data() + static_cast<size_t>(k) * 3 * n, &tt[k]);
      tt[k].k = k; tt[k].how = how[k]; tt[k].s = sref[k];
      const bool stay = how[k] != kTouchNone && vt[k] < 0.0;
      if (!stay || !(vt[k] < -cons[k].pr->impact[0])) continue;
      closing[k] = 1;
      ++nclosing;
    }
    if (nclosing == 0) break;
    double ev = first ? 0.0 : 1e300;
    int lead = -1;
    for (int k = 0; k < ncon; ++k) {
      if (!closing[k]) continue;
      if (first) {
        if (how[k] == kTouchFound && (lead < 0 || sref[k] > ev)) { ev = sref[k]; lead = k; }
      } else if (how[k] == kTouchAt) {
        ev = 0.0;
      } else if (-sref[k] < ev) {
        ev = -sref[k];
        lead = k;
      }
    }
    if (!first && ev == 0.0) lead = -1;
    std::vector<int> fk;
    for (int k = 0; k < ncon; ++k) {
      if (!closing[k]) continue;
      const double lag = first ? ev - sref[k] : -sref[k] - ev;
      if ((first && how[k] == kTouchAt) || -vt[k] * lag <= m.touch_gap) fk.push_back(k);
    }
    int nf = static_cast<int>(fk.size());
    const int rem = kImpactFire - nfired;
    if (rem == 0) break;
    if (nf > rem) {
      std::nth_element(fk.begin(), fk.begin() + rem, fk.end(), [&](int a, int b) {
        return vt[a] != vt[b] ? vt[a] < vt[b] : a < b;
      });
      fk.resize(rem);
      std::sort(fk.begin(), fk.end());
      nf = rem;
      if (lead >= 0 && std::find(fk.begin(), fk.end(), lead) == fk.end()) {
        ev = first ? 0.0 : 1e300;
        lead = -1;
        for (const int k : fk) {
          if (how[k] != kTouchFound) continue;
          if (first) {
            if (lead < 0 || sref[k] > ev) { ev = sref[k]; lead = k; }
          } else if (-sref[k] < ev) {
            ev = -sref[k];
            lead = k;
          }
        }
        if (!first && (lead < 0 || ev == 0.0)) { ev = 0.0; lead = -1; }
      }
    }
    if (m.impact_merge_tol > 0.0 && nf > 1) {   // the contacts law14.h impact_phase drops (impact_merge14.h): the same rule on the same A
      if (tp.LM.empty()) {
        Smooth14 sm;
        smooth(m, qpos, qvel, nullptr, sm);
        tp.LM.assign(sm.M.begin(), sm.M.begin() + static_cast<size_t>(nv) * nv);
        newton::chol_factor(tp.LM.data(), nv, kMinVal);
      }
      const int m3 = 3 * nf;
      std::vector<double> Jt, Zt(static_cast<size_t>(m3) * n, 0.0), W(static_cast<size_t>(m3) * m3), dpt(nf), colt(nv);
      for (const int k : fk) Jt.insert(Jt.end(), trows.begin() + static_cast<long>(k) * 3 * n, trows.begin() + static_cast<long>(k + 1) * 3 * n);
      for (int r = 0; r < m3; ++r) {
        const double* Jr = Jt.data() + static_cast<size_t>(r) * n;
        double* xr = Zt.data() + static_cast<size_t>(r) * n;
        newton::chol_solve(tp.LM.data(), colt.data(), Jr, nv);
        for (int k = 0; k < nv; ++k) xr[k] = colt[k];
        for (int i = 0; i < nob; ++i) {
          const Object14& o = m.objects[i];
          for (int k = 0; k < 6; ++k) xr[obase(i) + k] = Jr[obase(i) + k] / (k < 3 ? o.mass : o.inertia[k - 3]);
        }
      }
      for (int r = 0; r < m3; ++r)
        for (int c = 0; c < m3; ++c)
          W[static_cast<size_t>(r) * m3 + c] = newton::dot(Jt.data() + static_cast<size_t>(r) * n, Zt.data() + static_cast<size_t>(c) * n, n);
      int slot = -1;
      for (int f = 0; f < nf; ++f) { dpt[f] = dep[fk[f]]; if (fk[f] == lead) slot = f; }
      const unsigned kept = impact_merge_keep<double>(W.data(), nf, dpt.data(), slot, m.impact_merge_tol);
      if (kept != (1u << nf) - 1u) {
        std::vector<int> fk2;
        for (int f = 0; f < nf; ++f)
          if ((kept >> f) & 1u) fk2.push_back(fk[f]);
        fk = fk2;
        nf = static_cast<int>(fk.size());
      }
    }
    const int n3 = 3 * nf;
    const double tau_ev = first ? ev : -(tlast + ev);
    ImpRound14 R;
    R.vel = vel;
    for (int f = 0; f < nf; ++f) {
      R.J.insert(R.J.end(), trows.begin() + static_cast<long>(fk[f]) * 3 * n, trows.begin() + static_cast<long>(fk[f] + 1) * 3 * n);
      R.grp.push_back(tt[fk[f]]);
      if (fk[f] == lead) R.lead = f;
    }
    if (tp.LM.empty()) {
      Smooth14 sm;
      smooth(m, qpos, qvel, nullptr, sm);
      tp.LM.assign(sm.M.begin(), sm.M.begin() + static_cast<size_t>(nv) * nv);
      newton::chol_factor(tp.LM.data(), nv, kMinVal);
    }
    R.Z.assign(static_cast<size_t>(n3) * n, 0.0);
    std::vector<double> col(nv);
    for (int r = 0; r < n3; ++r) {
      const double* Jr = R.J.data() + static_cast<size_t>(r) * n;
      double* xr = R.Z.data() + static_cast<size_t>(r) * n;
      newton::chol_solve(tp.LM.data(), col.data(), Jr, nv);
      for (int k = 0; k < nv; ++k) xr[k] = col[k];
      for (int i = 0; i < nob; ++i) {
        const Object14& o = m.objects[i];
        for (int k = 0; k < 6; ++k) xr[obase(i) + k] = Jr[obase(i) + k] / (k < 3 ? o.mass : o.inertia[k - 3]);
      }
    }
    R.A.assign(static_cast<size_t>(n3) * n3, 0.0);
    R.b.assign(n3, 0.0);
    R.mu.assign(nf, 0.0);
    R.sc.assign(n3, 1.0);
    for (int r = 0; r < n3; ++r) {
      for (int c = 0; c < n3; ++c)
        R.A[static_cast<size_t>(r) * n3 + c] =
            newton::dot(R.J.data() + static_cast<size_t>(r) * n, R.Z.data() + static_cast<size_t>(c) * n, n);
      R.b[r] = newton::dot(R.J.data() + static_cast<size_t>(r) * n, vel.data(), n);
    }
    for (int f = 0; f < nf; ++f) {
      R.b[3 * f] += cons[fk[f]].pr->impact[1] * R.b[3 * f];
      R.sc[3 * f] = 1.0 + cons[fk[f]].pr->impact[1];
      R.mu[f] = cons[fk[f]].pr->impact[2];
    }
    int sweeps = 0;
    coulomb_impulse(R.A, R.b, R.mu, R.p, 1e-13, 20000, &sweeps);
    R.s = first ? ev : -ev;
    R.tau = tau_ev;
    tlast = -tau_ev;
    R.dv.assign(n, 0.0);
    for (int k = 0; k < n; ++k)
      for (int r = 0; r < n3; ++r) R.dv[k] += R.Z[static_cast<size_t>(r) * n + k] * R.p[r];
    for (int k = 0; k < n; ++k) vel[k] += R.dv[k];
    path.push_back(std::move(R));
    nfired += nf;
  }
  // the record rebuilt is impact_phase's, bit for bit (the same arithmetic in the same order)
  const Impact14& imp = tp.imp;
  assert(nfired == imp.nfired && static_cast<int>(path.size()) == imp.rounds && "impact_tape14: the replay's rounds are impact_phase's");
  int f0 = 0;
  for (size_t k = 0; k < path.size(); ++k) {
    const ImpRound14& R = path[k];
    for (size_t f = 0; f < R.grp.size(); ++f) {
      const int fi = f0 + static_cast<int>(f);
      const ImpCon14& cf = cons[R.grp[f].k];
      assert(imp.round[fi] == static_cast<int>(k) && imp.tau[fi] == R.tau && imp.lead[fi] == (static_cast<int>(f) == R.lead ? 1 : 0));
      assert(imp.who[fi] == (cf.kind == 0 ? -1 : cf.kind == 1 ? cf.other : -2 - cf.other));
      for (int a = 0; a < 3; ++a) assert(imp.p[3 * fi + a] == R.p[3 * f + a]);
      for (int e = 0; e < 3 * n; ++e) assert(imp.JF[static_cast<size_t>(3 * fi) * n + e] == R.J[3 * f * static_cast<size_t>(n) + e]);
      (void)cf;
    }
    f0 += static_cast<int>(R.grp.size());
  }
}

// an object's point Jacobian (law14.h object_point_jac) from its pose qo [7] and the point's lever from its centre: [I, (R e_k) x lever]
template <class S> void imp_obj_jac(const S* qo, const S* lever, S (*Jo)[6]) {
  S qn[4] = {qo[3], qo[4], qo[5], qo[6]}, Ro[9];
  quat_normalize(qn);
  quat_to_mat(qn, Ro);
  for (int a = 0; a < 3; ++a)
    for (int k = 0; k < 6; ++k) Jo[a][k] = S(a == k ? 1.0 : 0.0);
  for (int k = 0; k < 3; ++k) {
    const S e[3] = {Ro[k], Ro[3 + k], Ro[6 + k]};
    Jo[0][3 + k] = e[1] * lever[2] - e[2] * lever[1];
    Jo[1][3 + k] = e[2] * lever[0] - e[0] * lever[2];
    Jo[2][3 + k] = e[0] * lever[1] - e[1] * lever[0];
  }
}

// a fired contact's frame rows [3][n] (impact_phase's touch_of) as a function of the bodies' frames X, the objects' poses (in qpos) and
// the touch's normal and point: the floor's from the plane's normal, a body contact's frame . (J(body, pos) - J(ball, c + r n)), a
// pair's frame . (J(b, c_b - r_b n) - J(a, c_a + r_a n)); the levers from the centres exactly (the forward's differ by rounding)
template <class S> void imp_rows_t(const Model14& m, const std::vector<Pose14<S>>& X, const S* qpos, const ImpCon14& ck, const S* nrm,
                                   const S* pos, S* rows) {
  const int nv = m.nv, n = m.nv_all();
  for (int e = 0; e < 3 * n; ++e) rows[e] = S(0.0);
  const Object14& o = m.objects[ck.obj];
  const int oa = nv + 6 * ck.obj;
  V3<S> fr[3];
  S Jo[3][6], lev[3];
  if (ck.kind == 0) {
    make_frame(V3<S>{S(ck.normal.x), S(ck.normal.y), S(ck.normal.z)}, V3<S>{S(0.0), S(0.0), S(0.0)}, fr);
    const double nn[3] = {ck.normal.x, ck.normal.y, ck.normal.z};
    for (int a = 0; a < 3; ++a) lev[a] = S(-nn[a] * o.size[0]);
    imp_obj_jac(qpos + o.qadr, lev, Jo);
    for (int d = 0; d < 3; ++d)
      for (int c = 0; c < 6; ++c) rows[d * n + oa + c] = fr[d].x * Jo[0][c] + fr[d].y * Jo[1][c] + fr[d].z * Jo[2][c];
    return;
  }
  make_frame(V3<S>{nrm[0], nrm[1], nrm[2]}, V3<S>{S(0.0), S(0.0), S(0.0)}, fr);
  if (ck.kind == 1) {
    std::vector<S> jb(3 * static_cast<size_t>(nv));
    jac(m, X, m.geoms[ck.other].body, pos, jb.data(), static_cast<S*>(nullptr));
    for (int a = 0; a < 3; ++a) lev[a] = nrm[a] * o.size[0];
    imp_obj_jac(qpos + o.qadr, lev, Jo);
    for (int d = 0; d < 3; ++d) {
      for (int k = 0; k < nv; ++k) rows[d * n + k] = fr[d].x * jb[k] + fr[d].y * jb[nv + k] + fr[d].z * jb[2 * nv + k];
      for (int c = 0; c < 6; ++c)
        rows[d * n + oa + c] = rows[d * n + oa + c] - (fr[d].x * Jo[0][c] + fr[d].y * Jo[1][c] + fr[d].z * Jo[2][c]);
    }
    return;
  }
  const Object14& ob = m.objects[ck.other];
  const int obb = nv + 6 * ck.other;
  S Jx[3][6], levb[3];
  for (int a = 0; a < 3; ++a) { lev[a] = nrm[a] * o.size[0]; levb[a] = -nrm[a] * ob.size[0]; }
  imp_obj_jac(qpos + o.qadr, lev, Jo);
  imp_obj_jac(qpos + ob.qadr, levb, Jx);
  for (int d = 0; d < 3; ++d)
    for (int c = 0; c < 6; ++c) {
      rows[d * n + obb + c] = fr[d].x * Jx[0][c] + fr[d].y * Jx[1][c] + fr[d].z * Jx[2][c];
      rows[d * n + oa + c] = rows[d * n + oa + c] - (fr[d].x * Jo[0][c] + fr[d].y * Jo[1][c] + fr[d].z * Jo[2][c]);
    }
}

template <class S> std::vector<Pose14<S>> imp_frames_as(const std::vector<Pose14<double>>& X) {   // X's values in S
  std::vector<Pose14<S>> Y(X.size());
  for (size_t b = 0; b < X.size(); ++b) {
    for (int a = 0; a < 3; ++a) { Y[b].xpos[a] = S(X[b].xpos[a]); Y[b].xipos[a] = S(X[b].xipos[a]); }
    for (int a = 0; a < 4; ++a) Y[b].xquat[a] = S(X[b].xquat[a]);
    for (int a = 0; a < 9; ++a) { Y[b].xmat[a] = S(X[b].xmat[a]); Y[b].ximat[a] = S(X[b].ximat[a]); }
    Y[b].rate = S(X[b].rate); Y[b].bend = S(X[b].bend);
  }
  return Y;
}

// K x = rhs by Gaussian elimination with complete pivoting; a pivot below 1e-12 of K's largest entry ends it and the remaining unknowns
// are 0 (impact14_adj.h's: K is singular only for fired contacts with the same rows, and the system is then consistent)
inline void imp_solve_complete(std::vector<double> K, std::vector<double> rhs, int n3, double* x) {
  std::vector<int> perm(n3);
  for (int i = 0; i < n3; ++i) perm[i] = i;
  double big = 0.0;
  for (const double e : K) big = std::max(big, std::fabs(e));
  int rank = n3;
  for (int col = 0; col < n3; ++col) {
    int pi = col, pj = col;
    for (int i = col; i < n3; ++i)
      for (int j = col; j < n3; ++j)
        if (std::fabs(K[i * n3 + j]) > std::fabs(K[pi * n3 + pj])) { pi = i; pj = j; }
    if (!(std::fabs(K[pi * n3 + pj]) > 1e-12 * big)) { rank = col; break; }
    if (pi != col) {
      for (int j = 0; j < n3; ++j) std::swap(K[col * n3 + j], K[pi * n3 + j]);
      std::swap(rhs[col], rhs[pi]);
    }
    if (pj != col) {
      for (int i = 0; i < n3; ++i) std::swap(K[i * n3 + col], K[i * n3 + pj]);
      std::swap(perm[col], perm[pj]);
    }
    for (int i = col + 1; i < n3; ++i) {
      const double fct = K[i * n3 + col] / K[col * n3 + col];
      for (int j = col; j < n3; ++j) K[i * n3 + j] -= fct * K[col * n3 + j];
      rhs[i] -= fct * rhs[col];
    }
  }
  std::vector<double> yb(n3, 0.0);
  for (int i = n3 - 1; i >= 0; --i) {
    if (i >= rank) continue;
    double s = rhs[i];
    for (int j = i + 1; j < rank; ++j) s -= K[i * n3 + j] * yb[j];
    yb[i] = s / K[i * n3 + i];
  }
  for (int i = 0; i < n3; ++i) x[perm[i]] = yb[i];
}

// the vector-Jacobian product (above): gdv, rdq [n] the cotangents of dv and dq; qbar [n] q's (tangent), vbar [n] v's (the body's dofs,
// then 6 per object), both assigned. kinds [3] (optional): the fired contacts' states at their impulses, added (separated, sticking,
// sliding)
inline void impact_vjp14(const Model14& m, const double* qpos, const ImpTape14& tp, const double* gdv, const double* rdq, double* qbar,
                         double* vbar, int plant = 0, int* kinds = nullptr) {
  const int nv = m.nv, nob = static_cast<int>(m.objects.size()), n = nv + 6 * nob, nb = static_cast<int>(m.bodies.size());
  const int ng = static_cast<int>(m.geoms.size()), K = static_cast<int>(tp.rounds.size());
  std::fill(qbar, qbar + n, 0.0);
  std::fill(vbar, vbar + n, 0.0);
  if (K == 0) return;
  const std::vector<Pose14<double>>& X = tp.X;
  auto obase = [&](int k) { return nv + 6 * k; };
  auto minv = [&](const double* x, double* y) {   // y = M^-1 x
    newton::chol_solve(tp.LM.data(), y, x, nv);
    for (int i = 0; i < nob; ++i)
      for (int k = 0; k < 6; ++k) y[obase(i) + k] = x[obase(i) + k] / (k < 3 ? m.objects[i].mass : m.objects[i].inertia[k - 3]);
  };
  // the gathered q terms: M's cotangent (the body's block), each body's origin and twist Jacobians', each geom's pose, each fired
  // contact's rows (at its held normal and point), each object's position
  std::vector<double> Mbar(static_cast<size_t>(nv) * nv, 0.0), xbar(3 * static_cast<size_t>(nb), 0.0);
  std::vector<double> gpbar(3 * static_cast<size_t>(ng), 0.0), grbar(3 * static_cast<size_t>(ng), 0.0);
  std::vector<double> obar(3 * static_cast<size_t>(nob), 0.0);
  std::vector<double> Wx(3 * static_cast<size_t>(nv) * nb, 0.0), Ww(3 * static_cast<size_t>(nv) * nb, 0.0);
  std::vector<char> body_used(nb, 0), geom_used(ng, 0);
  struct Fired { const ImpCon14* ck; double nrm[3], pos[3]; std::vector<double> Jbar; };
  std::vector<Fired> fired;
  std::vector<std::vector<double>> Vacc(K, std::vector<double>(n, 0.0));   // each round's velocity's direct cotangent
  std::vector<double> sbar(K, 0.0), U(n, 0.0);                              // each segment's s's; v_{k+1}'s, all of it
  std::vector<double> jb(3 * static_cast<size_t>(nv)), jr(3 * static_cast<size_t>(nv));
  // a twist's cotangent (vxb, wb) at round j's velocity on body b: into v_j's (vacc) and the twist Jacobians' (q)
  auto twist_back = [&](int b, int j, const double* vxb, const double* wb, double* vacc) {
    jac(m, X, b, X[b].xpos, jb.data(), jr.data());
    const double* v = tp.rounds[j].vel.data();
    for (int k = 0; k < nv; ++k)
      for (int a = 0; a < 3; ++a) vacc[k] += jb[a * nv + k] * vxb[a] + jr[a * nv + k] * wb[a];
    for (int a = 0; a < 3; ++a)
      for (int k = 0; k < nv; ++k) {
        Wx[(static_cast<size_t>(b) * 3 + a) * nv + k] += vxb[a] * v[k];
        Ww[(static_cast<size_t>(b) * 3 + a) * nv + k] += wb[a] * v[k];
      }
    body_used[b] = 1;
  };
  // an object's centre at round k's last event, c = q - sum_{j<k} v_j s_j: its cotangent cb into the segments and the position
  auto centre_back = [&](int i, int k, const double* cb) {
    for (int j = 0; j < k; ++j) {
      const ImpRound14& Rj = tp.rounds[j];
      for (int a = 0; a < 3; ++a) {
        Vacc[j][obase(i) + a] -= Rj.s * cb[a];
        sbar[j] -= Rj.vel[obase(i) + a] * cb[a];
      }
    }
    for (int a = 0; a < 3; ++a) obar[3 * i + a] += cb[a];
  };
  for (int k = K - 1; k >= 0; --k) {
    const ImpRound14& R = tp.rounds[k];
    const int nf = static_cast<int>(R.grp.size()), n3 = 3 * nf;
    std::vector<double> dvbar(n), y(n), r(n3), Cr(9 * static_cast<size_t>(nf), 0.0), Cp(9 * static_cast<size_t>(nf), 0.0);
    for (int i = 0; i < n; ++i) dvbar[i] = gdv[i] + (plant == 1 ? 0.0 : R.tau * rdq[i]) + U[i];
    if (plant != 4) {
      double tb = 0.0;
      for (int i = 0; i < n; ++i) tb += R.dv[i] * rdq[i];
      for (int j = 0; j <= k; ++j) sbar[j] += tb;
    }
    // the impulse's fixed point in reverse
    minv(dvbar.data(), y.data());
    for (int i = 0; i < n3; ++i) {
      double ri = R.b[i];
      for (int j = 0; j < n3; ++j) ri += R.A[static_cast<size_t>(i) * n3 + j] * R.p[j];
      r[i] = ri;
    }
    std::vector<int> st(nf, 0);
    for (int f = 0; f < nf; ++f) {
      const int s3 = 3 * f;
      double* cr = Cr.data() + 9 * f;
      double* cp = Cp.data() + 9 * f;
      const double pn = R.p[s3], p1 = R.p[s3 + 1], p2 = R.p[s3 + 2], mf = R.mu[f];
      if (!(pn > 0.0)) { cp[0] = cp[4] = cp[8] = 1.0; continue; }
      const double a11 = R.A[static_cast<size_t>(s3 + 1) * n3 + s3 + 1], a12 = R.A[static_cast<size_t>(s3 + 1) * n3 + s3 + 2];
      const double a21 = R.A[static_cast<size_t>(s3 + 2) * n3 + s3 + 1], a22 = R.A[static_cast<size_t>(s3 + 2) * n3 + s3 + 2];
      const double r1 = r[s3 + 1], r2 = r[s3 + 2], det = a11 * a22 - a12 * a21;
      const double u1 = p1 - (a22 * r1 - a12 * r2) / det, u2 = p2 - (a11 * r2 - a21 * r1) / det;
      const bool stick = std::sqrt(u1 * u1 + u2 * u2) <= mf * pn;   // coulomb_impulse's nt <= mu pn
      st[f] = stick ? 1 : 2;
      if (!(mf > 0.0)) { cr[0] = 1.0; cp[4] = cp[8] = 1.0; continue; }   // frictionless disk |p_t| <= 0: r_n = 0, p_t = 0
      if (stick) { cr[0] = cr[4] = cr[8] = 1.0; continue; }
      cr[0] = 1.0;
      cp[3] = -2.0 * mf * mf * pn; cp[4] = 2.0 * p1; cp[5] = 2.0 * p2;
      const double q1 = a11 * p1 + a12 * p2, q2 = a21 * p1 + a22 * p2;
      cr[7] = q2; cr[8] = -q1;
      cp[7] = r1 * a21 - r2 * a11; cp[8] = r1 * a22 - r2 * a12;
    }
    if (kinds)
      for (int f = 0; f < nf; ++f) ++kinds[st[f]];
    std::vector<double> Km(static_cast<size_t>(n3) * n3), rhs(n3), mu(n3), w(n3), nu(n);
    for (int i = 0; i < n3; ++i) {
      for (int eq = 0; eq < n3; ++eq) {
        const int f = eq / 3, el = eq % 3;
        double kv = 0.0;
        for (int mm = 0; mm < 3; ++mm) kv += R.A[static_cast<size_t>(i) * n3 + 3 * f + mm] * Cr[9 * f + 3 * el + mm];
        if (i / 3 == f) kv += Cp[9 * f + 3 * el + i % 3];
        Km[static_cast<size_t>(i) * n3 + eq] = kv;
      }
      rhs[i] = newton::dot(R.J.data() + static_cast<size_t>(i) * n, y.data(), n);
    }
    imp_solve_complete(Km, rhs, n3, mu.data());
    for (int i = 0; i < n3; ++i) {
      const int f = i / 3, rl = i % 3;
      double s = 0.0;
      for (int el = 0; el < 3; ++el) s += Cr[9 * f + 3 * el + rl] * mu[3 * f + el];
      w[i] = s;
    }
    for (int c = 0; c < n; ++c) {
      double s = y[c];
      for (int i = 0; i < n3; ++i) s -= w[i] * R.Z[static_cast<size_t>(i) * n + c];
      nu[c] = s;
    }
    // v_k's through b = S J v; the rows' p nu' - w dv' - S w v'; M's -nu dv'
    std::vector<double> Jbar(static_cast<size_t>(n3) * n);
    for (int i = 0; i < n3; ++i)
      for (int c = 0; c < n; ++c) {
        Vacc[k][c] -= R.sc[i] * w[i] * R.J[static_cast<size_t>(i) * n + c];
        Jbar[static_cast<size_t>(i) * n + c] = R.p[i] * nu[c] - w[i] * R.dv[c] - R.sc[i] * w[i] * R.vel[c];
      }
    for (int a = 0; a < nv; ++a)
      for (int c = 0; c < nv; ++c) Mbar[static_cast<size_t>(a) * nv + c] -= nu[a] * R.dv[c];
    // a sliding contact's third condition through A_tt: rows -mu_c (rho_a zeta + p_a eta), M +mu_c eta zeta'
    for (int f = 0; f < nf; ++f) {
      if (st[f] != 2 || !(R.mu[f] > 0.0)) continue;
      const int s3 = 3 * f;
      const double mc = mu[s3 + 2], rho[2] = {-r[s3 + 2], r[s3 + 1]}, pt[2] = {R.p[s3 + 1], R.p[s3 + 2]};
      std::vector<double> ze(n), et(n);
      for (int c = 0; c < n; ++c) {
        ze[c] = pt[0] * R.Z[static_cast<size_t>(s3 + 1) * n + c] + pt[1] * R.Z[static_cast<size_t>(s3 + 2) * n + c];
        et[c] = rho[0] * R.Z[static_cast<size_t>(s3 + 1) * n + c] + rho[1] * R.Z[static_cast<size_t>(s3 + 2) * n + c];
      }
      for (int a = 0; a < 2; ++a)
        for (int c = 0; c < n; ++c) Jbar[static_cast<size_t>(s3 + 1 + a) * n + c] -= mc * (rho[a] * ze[c] + pt[a] * et[c]);
      for (int a = 0; a < nv; ++a)
        for (int c = 0; c < nv; ++c) Mbar[static_cast<size_t>(a) * nv + c] += mc * et[a] * ze[c];
    }
    // the touches
    for (int f = 0; f < nf; ++f) {
      const ImpTouch14& t = R.grp[f];
      const ImpCon14& ck = tp.cons[t.k];
      const int i = ck.obj;
      const Object14& o = m.objects[i];
      const double* Jb = Jbar.data() + static_cast<size_t>(3 * f) * n;
      const double sb = (f == R.lead && plant != 3) ? sbar[k] : 0.0;
      Fired fd;
      fd.ck = &ck;
      for (int a = 0; a < 3; ++a) { fd.nrm[a] = t.nrm[a]; fd.pos[a] = t.pos[a]; }
      fd.Jbar.assign(Jb, Jb + 3 * static_cast<size_t>(n));
      fired.push_back(std::move(fd));
      // the rows' cotangent to the touch's normal and point (held: plant 2; the floor's rows hold none)
      double nbar[3] = {0.0, 0.0, 0.0}, pbar[3] = {0.0, 0.0, 0.0};
      if (ck.kind != 0 && plant != 2) {
        using D6 = diff::Dual<double, 6>;
        const std::vector<Pose14<D6>> X6 = imp_frames_as<D6>(X);
        std::vector<D6> q6(m.nq_all()), rows6(3 * static_cast<size_t>(n));
        for (int e = 0; e < m.nq_all(); ++e) q6[e] = D6(qpos[e]);
        D6 nr[3], ps[3];
        for (int a = 0; a < 3; ++a) {
          nr[a] = diff::dual_seed<double, 6>(t.nrm[a], a);
          ps[a] = diff::dual_seed<double, 6>(t.pos[a], 3 + a);
        }
        imp_rows_t(m, X6, q6.data(), ck, nr, ps, rows6.data());
        for (int e = 0; e < 3 * n; ++e)
          for (int a = 0; a < 3; ++a) { nbar[a] += Jb[e] * rows6[e].d[a]; pbar[a] += Jb[e] * rows6[e].d[3 + a]; }
      }
      if (ck.kind == 1) {
        const SoftGeom& g = m.geoms[ck.other];
        const int gb = g.body;
        const double* xo = X[gb].xpos;
        std::vector<double> cbs(3 * static_cast<size_t>(k + 1)), vxs(3 * static_cast<size_t>(k + 1)), ws(3 * static_cast<size_t>(k + 1));
        const double* q = qpos + o.qadr;
        for (int a = 0; a < 3; ++a) cbs[a] = q[a];
        for (int j = 0; j <= k; ++j) {
          imp_twist14(m, X, gb, tp.rounds[j].vel.data(), &vxs[3 * j], &ws[3 * j], jb.data(), jr.data());
          if (j < k)
            touch_centre(&cbs[3 * j], tp.rounds[j].vel.data() + obase(i), xo, &vxs[3 * j], &ws[3 * j], tp.rounds[j].s, &cbs[3 * (j + 1)]);
        }
        double Jt[kTouchOut * kTouchTheta];
        const bool ok = touch_find_jac<double>(&cbs[3 * k], R.vel.data() + obase(i), o.size[0], g.type, geom_pose(X[gb], g), g.size, xo,
                                               &vxs[3 * k], &ws[3 * k], t.s, t.how, Jt);
        assert(ok && "impact_vjp14: a fired body contact's touch has no derivative");
        (void)ok;
        const double ob[kTouchOut] = {sb, pbar[0], pbar[1], pbar[2], nbar[0], nbar[1], nbar[2]};
        double th[kTouchTheta];
        for (int e = 0; e < kTouchTheta; ++e) {
          th[e] = 0.0;
          for (int rr = 0; rr < kTouchOut; ++rr) th[e] += Jt[rr * kTouchTheta + e] * ob[rr];
        }
        double cb[3] = {th[0], th[1], th[2]};
        for (int a = 0; a < 3; ++a) {
          Vacc[k][obase(i) + a] += th[3 + a];
          xbar[3 * gb + a] += th[6 + a];
          gpbar[3 * ck.other + a] += th[15 + a];
          grbar[3 * ck.other + a] += th[18 + a];
        }
        geom_used[ck.other] = 1;
        twist_back(gb, k, th + 9, th + 12, Vacc[k].data());
        for (int j = k - 1; j >= 0; --j) {
          double Jc[3 * kCentreTheta], ib[kCentreTheta];
          touch_centre_jac(&cbs[3 * j], tp.rounds[j].vel.data() + obase(i), xo, &vxs[3 * j], &ws[3 * j], tp.rounds[j].s, Jc);
          for (int e = 0; e < kCentreTheta; ++e) ib[e] = Jc[e] * cb[0] + Jc[kCentreTheta + e] * cb[1] + Jc[2 * kCentreTheta + e] * cb[2];
          for (int a = 0; a < 3; ++a) {
            cb[a] = ib[a];
            Vacc[j][obase(i) + a] += ib[3 + a];
            xbar[3 * gb + a] += ib[6 + a];
          }
          twist_back(gb, j, ib + 9, ib + 12, Vacc[j].data());
          sbar[j] += ib[15];
        }
        for (int a = 0; a < 3; ++a) obar[3 * i + a] += cb[a];
      } else if (ck.kind == 0) {
        double Jf[2];
        touch_floor_jac(t.d_end, t.vn, t.s, t.how, Jf);
        const double db = sb * Jf[0], vnb = sb * Jf[1];
        double cb[3];
        for (int a = 0; a < 3; ++a) { Vacc[k][obase(i) + a] += t.nrm[a] * vnb; cb[a] = t.nrm[a] * db; }
        centre_back(i, k, cb);
      } else {
        double Jp[4 * 6], th[6];
        touch_pair_jac(t.dc, t.dv, t.s, t.how, Jp);
        const double ob[4] = {sb, nbar[0], nbar[1], nbar[2]};
        for (int e = 0; e < 6; ++e) th[e] = Jp[e] * ob[0] + Jp[6 + e] * ob[1] + Jp[12 + e] * ob[2] + Jp[18 + e] * ob[3];
        double ca[3], cbb[3];
        for (int a = 0; a < 3; ++a) {
          Vacc[k][obase(ck.other) + a] += th[3 + a];
          Vacc[k][obase(i) + a] -= th[3 + a];
          cbb[a] = th[a];
          ca[a] = -th[a];
        }
        centre_back(ck.other, k, cbb);
        centre_back(i, k, ca);
      }
    }
    for (int c = 0; c < n; ++c) U[c] += Vacc[k][c];
  }
  for (int c = 0; c < n; ++c) vbar[c] = U[c];
  // q's terms, by chunks of its tangent's directions
  using DQ = diff::Dual<double, kVjpChunk>;
  const int nqa = m.nq_all();
  std::vector<double> t(nv);
  for (int c0 = 0; c0 < n; c0 += kVjpChunk) {
    std::vector<DQ> qd(nqa);
    for (int e = 0; e < nqa; ++e) qd[e] = DQ(qpos[e]);
    for (int kk = 0; kk < kVjpChunk && c0 + kk < n; ++kk) {
      const int d = c0 + kk;
      if (d < nv) {
        std::fill(t.begin(), t.end(), 0.0);
        t[d] = 1.0;
        seed_q14<kVjpChunk>(m, qpos, t.data(), kk, qd);
      } else {
        const int i = (d - nv) / 6, comp = (d - nv) % 6, qa = m.objects[i].qadr;
        if (comp < 3) {
          qd[qa + comp].d[kk] = 1.0;
        } else {   // d quat = 0.5 quat (x) (0, e): the object's own-frame rotation
          const double qq[4] = {qpos[qa + 3], qpos[qa + 4], qpos[qa + 5], qpos[qa + 6]};
          const double dl[4] = {0.0, comp == 3 ? 1.0 : 0.0, comp == 4 ? 1.0 : 0.0, comp == 5 ? 1.0 : 0.0};
          double rq[4];
          quat_mul(qq, dl, rq);
          for (int j = 0; j < 4; ++j) qd[qa + 3 + j].d[kk] = 0.5 * rq[j];
        }
      }
    }
    std::vector<Pose14<DQ>> Xd;
    fk(m, qd.data(), Xd);
    double acc[kVjpChunk] = {};
    auto add = [&](const DQ& x, double wgt) {
      if (wgt == 0.0) return;
      for (int kk = 0; kk < kVjpChunk; ++kk) acc[kk] += wgt * x.d[kk];
    };
    std::vector<DQ> Md;
    mass(m, Xd, Md);
    for (size_t e = 0; e < Mbar.size(); ++e) add(Md[e], Mbar[e]);
    std::vector<DQ> jbd(3 * static_cast<size_t>(nv)), jrd(3 * static_cast<size_t>(nv));
    for (int b = 0; b < nb; ++b) {
      if (!body_used[b]) continue;
      jac(m, Xd, b, Xd[b].xpos, jbd.data(), jrd.data());
      for (size_t e = 0; e < 3 * static_cast<size_t>(nv); ++e) {
        add(jbd[e], Wx[static_cast<size_t>(b) * 3 * nv + e]);
        add(jrd[e], Ww[static_cast<size_t>(b) * 3 * nv + e]);
      }
      for (int a = 0; a < 3; ++a) add(Xd[b].xpos[a], xbar[3 * b + a]);
    }
    for (int g = 0; g < ng; ++g) {
      if (!geom_used[g]) continue;
      const GeomPose<DQ> gp = geom_pose(Xd[m.geoms[g].body], m.geoms[g]);
      add(gp.p.x, gpbar[3 * g]); add(gp.p.y, gpbar[3 * g + 1]); add(gp.p.z, gpbar[3 * g + 2]);
      for (int kk = 0; kk < kVjpChunk; ++kk) {   // the frame's world rotation: phi = vee(dR R')
        double Om[9];
        for (int a = 0; a < 3; ++a)
          for (int c = 0; c < 3; ++c) {
            double s = 0.0;
            for (int e = 0; e < 3; ++e) s += gp.R[3 * a + e].d[kk] * gp.R[3 * c + e].v;
            Om[3 * a + c] = s;
          }
        const double phi[3] = {0.5 * (Om[7] - Om[5]), 0.5 * (Om[2] - Om[6]), 0.5 * (Om[3] - Om[1])};
        acc[kk] += grbar[3 * g] * phi[0] + grbar[3 * g + 1] * phi[1] + grbar[3 * g + 2] * phi[2];
      }
    }
    std::vector<DQ> rowsd(3 * static_cast<size_t>(n));
    for (const Fired& fd : fired) {
      DQ nr[3], ps[3];
      for (int a = 0; a < 3; ++a) { nr[a] = DQ(fd.nrm[a]); ps[a] = DQ(fd.pos[a]); }
      imp_rows_t(m, Xd, qd.data(), *fd.ck, nr, ps, rowsd.data());
      for (size_t e = 0; e < rowsd.size(); ++e) add(rowsd[e], fd.Jbar[e]);
    }
    for (int kk = 0; kk < kVjpChunk && c0 + kk < n; ++kk) qbar[c0 + kk] += acc[kk];
  }
  for (int i = 0; i < nob; ++i)
    for (int a = 0; a < 3; ++a) qbar[obase(i) + a] += obar[3 * i + a];
}

// q's and dq's cotangents (qbar, rbar [n], assigned) from the cotangent gq1 [n] of q1 = displace(q, dq) (all in the tangent
// coordinates): positions and hinges the identity; a quaternion moved by dq's rotation part a (q1 = q (x) exp(a / 2)): q1's tangent is
// Rot(a)' (q's) + J_r(a) (a's), so q's cotangent is Rot(a) gq1 and a's J_r(a)' gq1 (J_r the rotation group's right Jacobian)
inline void displace_vjp14(const Model14& m, const double* dq, const double* gq1, double* qbar, double* rbar) {
  const int nv = m.nv, n = m.nv_all();
  for (int k = 0; k < n; ++k) { qbar[k] = 0.0; rbar[k] = 0.0; }
  auto rot = [&](const double* a, const double* g, double* qb, double* rb) {
    const double th2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2], th = std::sqrt(th2);
    double c1, c2;   // (1 - cos) / th^2, (th - sin) / th^3; and Rot(a) = I + (sin / th) [a] + c1 [a]^2
    double sn;
    if (th2 < 1e-8) { c1 = 0.5 - th2 / 24.0; c2 = 1.0 / 6.0 - th2 / 120.0; sn = 1.0 - th2 / 6.0; }
    else { c1 = (1.0 - std::cos(th)) / th2; c2 = (th - std::sin(th)) / (th2 * th); sn = std::sin(th) / th; }
    const double A[9] = {0.0, -a[2], a[1], a[2], 0.0, -a[0], -a[1], a[0], 0.0};
    double A2[9];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) A2[3 * i + j] = A[3 * i] * A[j] + A[3 * i + 1] * A[3 + j] + A[3 * i + 2] * A[6 + j];
    for (int i = 0; i < 3; ++i) {
      double sq = 0.0, sr = 0.0;
      for (int j = 0; j < 3; ++j) {
        const double Rij = (i == j ? 1.0 : 0.0) + sn * A[3 * i + j] + c1 * A2[3 * i + j];   // Rot(a)
        const double Jji = (i == j ? 1.0 : 0.0) - c1 * A[3 * j + i] + c2 * A2[3 * j + i];   // J_r(a)', entry (i, j)
        sq += Rij * g[j];
        sr += Jji * g[j];
      }
      qb[i] = sq;
      rb[i] = sr;
    }
  };
  for (size_t b = 1; b < m.bodies.size(); ++b) {
    const Body14& bd = m.bodies[b];
    if (bd.jtype == kFree) {
      for (int k = 0; k < 3; ++k) { qbar[bd.dadr + k] = gq1[bd.dadr + k]; rbar[bd.dadr + k] = gq1[bd.dadr + k]; }
      rot(dq + bd.dadr + 3, gq1 + bd.dadr + 3, qbar + bd.dadr + 3, rbar + bd.dadr + 3);
    } else if (bd.jtype == kBall) {
      rot(dq + bd.dadr, gq1 + bd.dadr, qbar + bd.dadr, rbar + bd.dadr);
    } else if (bd.master_dadr < 0) {
      qbar[bd.dadr] = gq1[bd.dadr];
      rbar[bd.dadr] = gq1[bd.dadr];
    }
  }
  for (size_t i = 0; i < m.objects.size(); ++i) {
    const int o = nv + 6 * static_cast<int>(i);
    for (int k = 0; k < 3; ++k) { qbar[o + k] = gq1[o + k]; rbar[o + k] = gq1[o + k]; }
    rot(dq + o + 3, gq1 + o + 3, qbar + o + 3, rbar + o + 3);
  }
}

}  // namespace js::soft::x14
