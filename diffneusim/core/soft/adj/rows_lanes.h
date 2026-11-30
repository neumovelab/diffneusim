#pragma once
// D16 adjoint (engine B, 2026-11-02): the row + PD reverse of rows_adj.h reorganized for one warp per world (NablaEngine's
// shape), the same math in a different summation order (gated against rows_adj.h, host f64 <= 1e-12; on the device f64 against
// host, f32 against f64). Phases, each lane writing only its own slots (deterministic, no float atomics):
//   F  lane = body, root to leaf: for x in {lambda, a*, v} the twist of every body (Om_b(x), V_b(x) at the body origin), so a
//      point p on body b moves at V_b + Om_b x (p - xpos_b) (kin.h point_jacobian's columns summed against x);
//   C  lane = contact (batches of kConBatch): the primal contact (collide at the pair / slot, make_frame, mu), its rows (J_r x =
//      d_r . dV(x), imp, D, aref), their cotangents, p_bar = sum_x W_x x (Om_2(x) - Om_1(x)), the frame / collider reverse
//      (rows_adj.h helpers) -> the two geoms' body pose cotangents (direct), and the deposit (W_x, p x W_x) for D;
//   D  lane = body, contacts in order: the deposits at b2 (+) and b1 (-), into the lane's subtree accumulator;
//   B  lane = body, leaf to root: subtree sums; each body's dofs: axis / anchor cotangents -> xrot_bar / xpos_bar, and the
//      pull-back of W_v (aref's J v) -> v_bar;
//   L  lane = joint: limit rows (J = +-1 at the dof): v_bar, q_bar;  P  lane = dof: PD (u_bar, q_bar, v_bar).
// The model is read through Tab (d5's body accessor, rnea_adj.h) and CTab (contact / joint / actuator data, below).
#include <cstdint>

#include "shell_adj.h"  // ADJ_STAMP (L5 section timers, compiled out by default)
#include "tree_adj.h"   // d5: rnea_adj.h (lanes, Tab) + the pose layout (pose_xpos / pose_xquat)
#include "rows_adj.h"

namespace js::soft::adj {

constexpr int kConBatch = 12;   // contacts per batch of phase C (shared words: kConBatch x kConRec; 12 so that the twists,
                                // a batch and an FK pose (224) fit the shell's 1,152-word staging scratch)
constexpr int kConRec = 24;     // W_x 9, p 3, direct pose cotangents of the two bodies 6 + 6
constexpr int kTw = 18;
constexpr uint32_t kRowsNoContact = 1u << 8;   // flag: a recorded contact did not reproduce in the recompute (its rows are skipped:
                                              // the gradient is not valid; the trainer reads the flag once per iteration)         // per body: Om_x 9, V_x 9 (phase F), reused as the subtree message (phase B)

// The contact / joint / actuator model as the reverse reads it: VIEWS whose fields are already the derived law values (K, B, the
// clamped solimp, tran, the joint's dof invweight0), of the parameter type P (double on the host and the f64 gate, float on the f32
// device path: L5 (i), no FP64 in the f32 kernel). Hook 2: the scalable fields (K, B, imp, margin, mu0) are what an accessor scales;
// the derived values (cR, dA, imp, its derivative) are recomputed from them per contact (README / EXTENSION_HOOKS.md).
template <class P> struct PairV { int g1, g2, condim, foot; P margin, gap, mu0, tran, imp[5]; KBT<P> kb; };
template <class P> struct GeomV { int body, type; P size[3], pos[3], quat[4]; };
template <class P> struct JointV { int dof, qadr; bool limited; P range[2], margin, diw, imp[5]; KBT<P> kb; };
template <class P> struct ActV { int dof; P kp, kd; };

template <class P> inline PairV<P> pair_view(const SoftPair& pr, const SoftGeom* geoms, const double* body_iw, double timestep) {
  const SolParam sp = sol_param(pr.solref, pr.solimp, timestep);
  const KB kb = stiffness_damping(sp, false);
  PairV<P> v;
  v.g1 = pr.g1; v.g2 = pr.g2; v.condim = pr.condim; v.foot = pr.foot;
  v.margin = P(pr.margin); v.gap = P(pr.gap); v.mu0 = P(pr.friction[0]);
  v.tran = P(body_iw[geoms[pr.g1].body] + body_iw[geoms[pr.g2].body]);
  for (int k = 0; k < 5; ++k) v.imp[k] = P(sp.imp[k]);
  v.kb = KBT<P>{P(kb.K), P(kb.B)};
  return v;
}
template <class P> inline GeomV<P> geom_view(const SoftGeom& sg) {
  GeomV<P> v;
  v.body = sg.body; v.type = sg.type;
  for (int k = 0; k < 3; ++k) { v.size[k] = P(sg.size[k]); v.pos[k] = P(sg.pos[k]); }
  for (int k = 0; k < 4; ++k) v.quat[k] = P(sg.quat[k]);
  return v;
}
template <class P> inline JointV<P> joint_view(const SoftJoint& jt, const double* dof_iw, double timestep) {
  const SolParam sp = sol_param(jt.solref, jt.solimp, timestep);
  const KB kb = stiffness_damping(sp, false);
  JointV<P> v;
  v.dof = jt.dof; v.qadr = jt.qadr; v.limited = jt.limited;
  v.range[0] = P(jt.range[0]); v.range[1] = P(jt.range[1]); v.margin = P(jt.margin); v.diw = P(dof_iw[jt.dof]);
  for (int k = 0; k < 5; ++k) v.imp[k] = P(sp.imp[k]);
  v.kb = KBT<P>{P(kb.K), P(kb.B)};
  return v;
}
template <class P> inline ActV<P> act_view(const SoftActuator& A) { return ActV<P>{A.dof, P(A.kp), P(A.kd)}; }

struct HostCTab {   // host only (std::vector): the views computed on the fly in double, the same law calls as before
  using P = double;
  const SoftModel* m;
  PairV<double> pair(int i) const {
    std::vector<double> biw(m->bodies.size());
    for (size_t b = 0; b < biw.size(); ++b) biw[b] = m->bodies[b].invweight0[0];
    return pair_view<double>(m->pairs[i], m->geoms.data(), biw.data(), m->timestep);
  }
  GeomV<double> geom(int g) const { return geom_view<double>(m->geoms[g]); }
  JointV<double> joint(int j) const { return joint_view<double>(m->joints[j], m->dof_invweight0.data(), m->timestep); }
  int njoint() const { return static_cast<int>(m->joints.size()); }
  int nact() const { return static_cast<int>(m->actuators.size()); }
  ActV<double> act(int a) const { return act_view<double>(m->actuators[a]); }
  double impratio() const { return m->impratio; }
  int nv() const { return m->nv; }
};

// L5 (ii): an exclusive prefix sum of one int per lane and the total, on every lane (integer shuffles: exact and fixed order). Used as
// LANE_SCAN(cnt, pre, tot) after a block that set LV(cnt); cnt / pre / tot are LANE1(int, ...) arrays.
#if defined(__CUDA_ARCH__)
#define LANE_SCAN(cnt, pre, tot) ADJ_LANES(lane) { int v_ = LV(cnt), in_ = v_; \
    for (int o_ = 1; o_ < 32; o_ <<= 1) { const int t_ = __shfl_up_sync(0xffffffffu, in_, o_); if (lane >= o_) in_ += t_; } \
    LV(pre) = in_ - v_; LV(tot) = __shfl_sync(0xffffffffu, in_, 31); }
#else
#define LANE_SCAN(cnt, pre, tot) { int a_ = 0; for (int l_ = 0; l_ < 32; ++l_) { pre[l_] = a_; a_ += cnt[l_]; } \
    for (int l_ = 0; l_ < 32; ++l_) tot[l_] = a_; }
#endif

template <class S, class Tab>
DN_HOST_DEVICE inline bool tab_static(const Tab& B, int b) {
  for (; b > 0; b = B.parent(b)) if (B.jnt(b) != -1) return false;
  return true;
}

// the geom's world pose from its body's (xpos, xquat): geom_pose's formula
template <class S, class G>
DN_HOST_DEVICE inline GeomPose<S> geom_pose_from(const S* xp, const S* xq, const G& g) {
  GeomPose<S> gp;
  S R[9], t[3];
  quat_to_mat(xq, R);
  mat_vec(R, g.pos, t);
  gp.p = V<S>{xp[0] + t[0], xp[1] + t[1], xp[2] + t[2]};
  S gq[4] = {S(g.quat[0]), S(g.quat[1]), S(g.quat[2]), S(g.quat[3])}, q[4];
  quat_mul(xq, gq, q);
  quat_to_mat(q, gp.R);
  return gp;
}

// inputs of one substep: pose (SoA, d5's pose_xpos / pose_xquat), q, v, lambda, a*, zone(row) / clamp(dof) bits, the contact table
// (pair, slot) in row order, ncon, foot friction (< 0: the pair's own). ADDS into q_bar, v_bar, u_bar, xpos_bar, xrot_bar (nb x 3).
// scratch: kNB x kTw + kConBatch x kConRec words of S.
// con(i, pair, slot): contact i of the row order (the record's table, or arrays on the host)
template <class S, class Tab, class CTab, class ZoneFn, class ClampFn, class ConFn>
DN_HOST_DEVICE void rows_act_reverse_lanes(const Tab& B, const CTab& C, const S* pose, const S* q, const S* v, const S* lambda,
                                                 const S* a_star, ZoneFn zone, ClampFn clamp, ConFn con, int ncon,
                                                 double foot_friction, S* q_bar, S* v_bar, S* u_bar, S* xpos_bar, S* xrot_bar,
                                                 S* scratch, uint32_t* flag, int sect_substep = -1) {
#define RL_STAMP(k) do { if (sect_substep >= 0) ADJ_STAMP(sect_substep, (k)); } while (0)
  (void)sect_substep;
  S (*tw)[kTw] = reinterpret_cast<S (*)[kTw]>(scratch);
  S (*cr)[kConRec] = reinterpret_cast<S (*)[kConRec]>(scratch + kNB * kTw);
  using P = typename CTab::P;
  const int nb = B.nb(), nv = C.nv();
  const S* xs[3] = {lambda, a_star, v};
  LANE1(int, dep); LANE1(int, par); LANE1(int, jtl); LANE1(int, stl);
  LANEA(S, Rm, 9); LANEA(S, ax, 3);
  ADJ_LANES(lane) {
    LV(dep) = lane < nb ? B.depth(lane) : -1;
    LV(par) = lane < nb ? B.parent(lane) : 0;
    LV(jtl) = lane < nb ? B.jnt(lane) : -1;
    LV(stl) = lane < nb ? (tab_static<S>(B, lane) ? 1 : 0) : 1;
    if (lane < nb) {
      quat_to_mat(pose_xquat(pose, lane), LV(Rm));
      if (LV(jtl) == kJntHinge) mat_vec(LV(Rm), B.axis(lane), LV(ax));
      else LV(ax)[0] = LV(ax)[1] = LV(ax)[2] = S(0);
    }
    if (lane == 0) for (int k = 0; k < kTw; ++k) tw[0][k] = S(0);
  }
  RL_STAMP(6);
  // ---- F: the twists, root to leaf
  for (int d = 1; d <= B.maxdepth(); ++d) {
    ADJ_LANES(lane) {
      if (LV(dep) == d) {
        S* t = tw[lane];
        const S* tp = tw[LV(par)];
        const S* xb = pose_xpos(pose, lane);
        const S* xpp = pose_xpos(pose, LV(par));
        if (LV(stl)) {
          for (int k = 0; k < kTw; ++k) t[k] = S(0);
        } else if (LV(jtl) == kJntFree) {
          const int da = B.dadr(lane);
          for (int x = 0; x < 3; ++x) {
            const S wb[3] = {xs[x][da + 3], xs[x][da + 4], xs[x][da + 5]};
            S w[3];
            mat_vec(LV(Rm), wb, w);
            for (int k = 0; k < 3; ++k) { t[3 * x + k] = w[k]; t[9 + 3 * x + k] = xs[x][da + k]; }
          }
        } else {
          const S r[3] = {xb[0] - xpp[0], xb[1] - xpp[1], xb[2] - xpp[2]};
          const int da = B.dadr(lane);
          for (int x = 0; x < 3; ++x) {
            const S* Om = tp + 3 * x;
            const S* Vp = tp + 9 + 3 * x;
            S c[3];
            cross3(Om, r, c);
            const S xi = LV(jtl) == kJntHinge ? xs[x][da] : S(0);
            for (int k = 0; k < 3; ++k) { t[3 * x + k] = Om[k] + LV(ax)[k] * xi; t[9 + 3 * x + k] = Vp[k] + c[k]; }
          }
        }
      }
    }
  }
  RL_STAMP(7);
  // ---- C + D: contacts in batches; each lane = body keeps its subtree accumulator (A_x 9, B_x 9) in registers
  LANEA(S, acc, kTw);
  ADJ_LANES(lane) { for (int k = 0; k < kTw; ++k) LV(acc)[k] = S(0); }
  // limit rows come first in the row order (make_rows: joints in order, lower side then upper): lane = joint counts its active sides,
  // an exclusive scan gives each joint's first row and nlim (L5 (ii); was a serial scan on every lane)
#if !defined(__CUDA_ARCH__)
  assert(C.njoint() <= 32 && "rows_act_reverse_lanes: one lane per joint");
#endif
  LANE1(int, jcnt); LANE1(int, jrow); LANE1(int, nlimv);
  ADJ_LANES(lane) {
    LV(jcnt) = 0;
    if (lane < C.njoint()) {
      const auto jt = C.joint(lane);
      if (jt.limited) {
        const S qj = q[jt.qadr];
        LV(jcnt) = ((qj - S(jt.range[0])) < jt.margin ? 1 : 0) + ((S(jt.range[1]) - qj) < jt.margin ? 1 : 0);
      }
    }
  }
  LANE_SCAN(jcnt, jrow, nlimv);
  int carry = 0;   // contact rows before the current batch
  for (int c0 = 0; c0 < ncon; c0 += kConBatch) {
    LANE1(int, ccnt); LANE1(int, crow); LANE1(int, ctot);
    ADJ_LANES(lane) {
      LV(ccnt) = 0;
      if (lane < kConBatch && c0 + lane < ncon) { int pk, sk; con(c0 + lane, pk, sk); LV(ccnt) = C.pair(pk).condim == 1 ? 1 : 4; }
    }
    LANE_SCAN(ccnt, crow, ctot);
    ADJ_LANES(lane) {
      const int ci = c0 + lane;
      if (lane < kConBatch) for (int k = 0; k < kConRec; ++k) cr[lane][k] = S(0);
      if (lane < kConBatch && ci < ncon) {
        int cpi, csl;
        con(ci, cpi, csl);
        const auto pr = C.pair(cpi);
        const auto ga = C.geom(pr.g1), gb = C.geom(pr.g2);
        const int b1 = ga.body, b2 = gb.body;
        const int row0 = LV(nlimv) + carry + LV(crow);
        const GeomPose<S> pa = geom_pose_from(pose_xpos(pose, b1), pose_xquat(pose, b1), ga);
        const GeomPose<S> pbp = geom_pose_from(pose_xpos(pose, b2), pose_xquat(pose, b2), gb);
        PreContact<S> pc[2];   // L5 (iii): every collider writes at most 2 (capsule-capsule returns once it has two; plane-capsule 2)
        const int n = collide(pc, pr.margin + pr.gap, ga.type, pa, ga.size, gb.type, pbp, gb.size);
        int hit = -1;
        for (int k = 0; k < n; ++k) if (pc[k].slot == csl) hit = k;
        if (hit < 0) {   // fail fast through the flag (no device assert, no silent use of another contact)
          *flag = *flag | kRowsNoContact;
          continue;
        }
        V<S> fr[3];
        make_frame(pc[hit].normal, pc[hit].tangent, fr);
        const S dist = pc[hit].dist;
        const V<S> p = pc[hit].pos;
        const P f0 = (pr.foot >= 0 && foot_friction >= 0) ? P(foot_friction) : pr.mu0;
        const P mu = smax(P(1e-5), f0);
        const int k = pr.condim == 1 ? 1 : 4;
        // dV(x) = (V_b2 + Om_b2 x (p - xpos_b2)) - (same for b1)
        V<S> dV[3], dOm[3];
        for (int x = 0; x < 3; ++x) {
          V<S> s2 = vz<S>(), s1 = vz<S>(), o2 = vz<S>(), o1 = vz<S>();
          for (int side = 0; side < 2; ++side) {
            const int b = side == 0 ? b2 : b1;
            const V<S> Om = va(tw[b] + 3 * x), Vb = va(tw[b] + 9 + 3 * x);
            const V<S> pt = vadd(Vb, vcr(Om, vsub(p, va(pose_xpos(pose, b)))));
            if (side == 0) { s2 = pt; o2 = Om; } else { s1 = pt; o1 = Om; }
          }
          dV[x] = vsub(s2, s1);
          dOm[x] = vsub(o2, o1);
        }
        // the rows: primal and cotangents
        const KBT<P> kb = pr.kb;
        const P tran = pr.tran;
        const P dA = k == 1 ? tran : tran + mu * mu * tran;
        const S imp = impedance(pr.imp, dist, pr.margin);
        const S R0 = (S(1) - imp) * S(dA) / imp;
        const P cR = k == 1 ? P(1) : P(2) * mu * mu / smax(P(kMinVal), P(C.impratio()));
        const S Dv = S(1) / (S(cR) * R0);
        V<S> dr[4], W[3] = {vz<S>(), vz<S>(), vz<S>()};
        S co[4][3], Dbs = S(0), ibs = S(0), pbs = S(0);
        for (int j = 0; j < k; ++j) {
          dr[j] = k == 1 ? fr[0] : vadd(fr[0], vsc(fr[1 + j / 2], S(j % 2 == 0 ? mu : -mu)));
          co[j][0] = co[j][1] = co[j][2] = S(0);
          if (!zone(row0 + j)) continue;
          const S s = vdot(dr[j], dV[0]), t = vdot(dr[j], dV[1]), vel = vdot(dr[j], dV[2]);
          const S aref = reference_accel(kb, imp, vel, dist, pr.margin);
          const S e = t - aref;
          S arb = Dv * s;
#ifdef DN_ADJ_TEST_HOOKS
          if (g_test_flip == 11 && ci == 0 && j == 0) arb = S(0) - arb;   // planted bug: one row's arb sign flipped
#endif
          Dbs = Dbs - s * e;
          co[j][0] = S(0) - Dv * e;
          co[j][1] = S(0) - Dv * s;
          co[j][2] = S(0) - S(kb.B) * arb;
          ibs = ibs - S(kb.K) * (dist - S(pr.margin)) * arb;
          pbs = pbs - S(kb.K) * imp * arb;
          for (int x = 0; x < 3; ++x) W[x] = vadd(W[x], vsc(dr[j], co[j][x]));
        }
        P cRd = cR;
#ifdef DN_ADJ_TEST_HOOKS
        if (g_test_flip == 12 && k != 1) cRd = P(1);   // planted bug: the pyramid's cR factor dropped from the D -> imp derivative
#endif
        ibs = ibs + Dbs * Dv * Dv * S(cRd * dA) / (imp * imp);
        pbs = pbs + ibs * impedance_dpos(pr.imp, dist, pr.margin);
        // p_bar and the frame cotangent
        V<S> pbar = vz<S>(), fbar[3] = {vz<S>(), vz<S>(), vz<S>()};
        for (int x = 0; x < 3; ++x) pbar = vadd(pbar, vcr(W[x], dOm[x]));
        for (int j = 0; j < k; ++j) {
          V<S> g = vz<S>();
          for (int x = 0; x < 3; ++x) g = vadd(g, vsc(dV[x], co[j][x]));
          fbar[0] = vadd(fbar[0], g);
          if (k != 1) fbar[1 + j / 2] = vadd(fbar[1 + j / 2], vsc(g, S(j % 2 == 0 ? mu : -mu)));
        }
        V<S> nbr, tbr;
        bool tused;
        make_frame_reverse(pc[hit].normal, pc[hit].tangent, fbar, nbr, tbr, tused);
        if (!tused) tbr = vz<S>();
        GeomBar<S> bA{vz<S>(), vz<S>()}, bB{vz<S>(), vz<S>()};
        collide_reverse(tab_static<S>(B, b1) != 0, ga, pa, gb, pbp, csl, pbs, pbar, nbr, tbr, bA, bB);
        S* rec = cr[lane];
        for (int x = 0; x < 3; ++x) { rec[3 * x] = W[x].x; rec[3 * x + 1] = W[x].y; rec[3 * x + 2] = W[x].z; }
        rec[9] = p.x; rec[10] = p.y; rec[11] = p.z;
        for (int side = 0; side < 2; ++side) {   // direct pose cotangents of the geoms' bodies (static ones dropped by D)
          const GeomBar<S>& gbar = side == 0 ? bA : bB;
          const GeomPose<S>& P = side == 0 ? pa : pbp;
          const int b = side == 0 ? b1 : b2;
          const V<S> off = vsub(P.p, va(pose_xpos(pose, b)));
          const V<S> rot = vadd(vcr(off, gbar.p), vcr(zaxis(P.R), gbar.z));
          S* o = rec + 12 + 6 * side;
          o[0] = gbar.p.x; o[1] = gbar.p.y; o[2] = gbar.p.z; o[3] = rot.x; o[4] = rot.y; o[5] = rot.z;
        }
      }
    }
    // D: lane = body, the batch's contacts in order
    ADJ_LANES(lane) {
      if (lane < nb && !LV(stl)) {
        for (int c = 0; c < kConBatch && c0 + c < ncon; ++c) {
          int cpi, csl;
          con(c0 + c, cpi, csl);
          const auto pr = C.pair(cpi);
          const int b1 = C.geom(pr.g1).body, b2 = C.geom(pr.g2).body;
          const S* rec = cr[c];
          for (int side = 0; side < 2; ++side) {
            const int b = side == 0 ? b2 : b1;
            if (b != lane) continue;
            const S sg = S(side == 0 ? 1.0 : -1.0);
            for (int x = 0; x < 3; ++x) {
              const S Wx[3] = {rec[3 * x], rec[3 * x + 1], rec[3 * x + 2]};
              S pW[3];
              cross3(rec + 9, Wx, pW);
              for (int kk = 0; kk < 3; ++kk) { LV(acc)[3 * x + kk] = LV(acc)[3 * x + kk] + sg * Wx[kk];
                                               LV(acc)[9 + 3 * x + kk] = LV(acc)[9 + 3 * x + kk] + sg * pW[kk]; }
            }
          }
          for (int side = 0; side < 2; ++side) {
            const int b = side == 0 ? b1 : b2;
            if (b != lane) continue;
            const S* o = rec + 12 + 6 * side;
            for (int kk = 0; kk < 3; ++kk) { xpos_bar[3 * b + kk] = xpos_bar[3 * b + kk] + o[kk];
                                             xrot_bar[3 * b + kk] = xrot_bar[3 * b + kk] + o[3 + kk]; }
          }
        }
      }
    }
#if defined(__CUDA_ARCH__)
    carry += ctot;
#else
    carry += ctot[0];
#endif
  }
  RL_STAMP(8);
  // ---- B: leaf to root, the subtree sums and each body's dof terms (tw[] reused as the message rows)
  for (int d = B.maxdepth(); d >= 1; --d) {
    ADJ_LANES(lane) {
      if (LV(dep) == d && !LV(stl)) {
        for (int ci = 0; ci < B.nchild(lane); ++ci) {
          const S* m = tw[B.child(lane, ci)];
          for (int kk = 0; kk < kTw; ++kk) LV(acc)[kk] = LV(acc)[kk] + m[kk];
        }
        const S* anc = pose_xpos(pose, lane);
        const int da = B.dadr(lane);
        auto dof_terms = [&](const S* a, int dof) {   // one rotational dof with world axis a, anchor xpos_b
          S ab[3] = {S(0), S(0), S(0)}, anb[3] = {S(0), S(0), S(0)};
          for (int x = 0; x < 3; ++x) {
            const S xi = xs[x][dof];
            const S* A = LV(acc) + 3 * x;
            const S* Bt = LV(acc) + 9 + 3 * x;
            S aA[3], Aa[3];
            cross3(anc, A, aA);
            cross3(A, a, Aa);
            for (int kk = 0; kk < 3; ++kk) { ab[kk] = ab[kk] + xi * (Bt[kk] - aA[kk]); anb[kk] = anb[kk] - xi * Aa[kk]; }
            if (x == 2) {   // the pull-back of W_v (aref's J v): v_bar[dof] += a . (B_v - anc x A_v)
              S t[3] = {Bt[0] - aA[0], Bt[1] - aA[1], Bt[2] - aA[2]};
              v_bar[dof] = v_bar[dof] + dot3(a, t);
            }
          }
          S rot[3];
          cross3(a, ab, rot);
          for (int kk = 0; kk < 3; ++kk) { xrot_bar[3 * lane + kk] = xrot_bar[3 * lane + kk] + rot[kk];
                                           xpos_bar[3 * lane + kk] = xpos_bar[3 * lane + kk] + anb[kk]; }
        };
        if (LV(jtl) == kJntHinge) {
          dof_terms(LV(ax), da);
        } else if (LV(jtl) == kJntFree) {
          for (int kk = 0; kk < 3; ++kk) v_bar[da + kk] = v_bar[da + kk] + LV(acc)[6 + kk];   // translation: A_v
          for (int e = 0; e < 3; ++e) {
            const S a[3] = {LV(Rm)[e], LV(Rm)[3 + e], LV(Rm)[6 + e]};
            dof_terms(a, da + 3 + e);
          }
        }
        for (int kk = 0; kk < kTw; ++kk) tw[lane][kk] = LV(acc)[kk];
      }
    }
  }
  RL_STAMP(9);
  // ---- L: lane = joint, the limit rows (J = +-1 at the dof; lower side first)
  ADJ_LANES(lane) {
    if (lane < C.njoint()) {
      int row = LV(jrow);   // this joint's first limit row (the scan above, L5 (ii))
      const auto jt = C.joint(lane);
      if (jt.limited) {
        for (int side = -1; side <= 1; side += 2) {
          const S qj = q[jt.qadr];
          const S dist = side < 0 ? qj - S(jt.range[0]) : S(jt.range[1]) - qj;
          if (!(dist < jt.margin)) continue;
          const int r = row++;
          if (!zone(r)) continue;
          const S sg = S(side < 0 ? 1.0 : -1.0);
          const KBT<P> kb = jt.kb;
          const P dA = jt.diw;
          const S imp = impedance(jt.imp, dist, jt.margin);
          const S Dv = S(1) / ((S(1) - imp) * S(dA) / imp);
          const S s = sg * lambda[jt.dof], t = sg * a_star[jt.dof], vel = sg * v[jt.dof];
          const S aref = reference_accel(kb, imp, vel, dist, jt.margin);
          const S e = t - aref, arb = Dv * s;
          const S cv = S(0) - S(kb.B) * arb;
          S ib = S(0) - S(kb.K) * (dist - S(jt.margin)) * arb;
          S pb = S(0) - S(kb.K) * imp * arb;
          ib = ib + (S(0) - s * e) * Dv * Dv * S(dA) / (imp * imp);
          pb = pb + ib * impedance_dpos(jt.imp, dist, jt.margin);
          v_bar[jt.dof] = v_bar[jt.dof] + cv * sg;
          q_bar[jt.dof] = q_bar[jt.dof] + pb * sg;
        }
      }
    }
  }
  // ---- P: lane = actuator (one per dof on the G1), PD on the unclamped
  ADJ_LANES(lane) {
    if (lane < C.nact()) {
      const auto A = C.act(lane);
      if (!clamp(A.dof)) {
        u_bar[lane] = u_bar[lane] + lambda[A.dof] * S(A.kp);
        q_bar[A.dof] = q_bar[A.dof] - lambda[A.dof] * S(A.kp);
        v_bar[A.dof] = v_bar[A.dof] - lambda[A.dof] * S(A.kd);
      }
    }
  }
  RL_STAMP(10);
  (void)nv;
#undef RL_STAMP
}

}  // namespace js::soft::adj
