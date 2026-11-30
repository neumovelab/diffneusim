#pragma once
// D16 adjoint, the contact-free reverse half (d5, 2026-11-02; B's tools/d16_adj/INTERFACE.md "Revision of the slot",
// preregistered in tools/d16_adj_rnea/PREREG.md):
//   adj_rnea         adds coef * d/d(q tangent, v) of s = seed' RNEA(q, v, acc)   (RNEA = M(q) acc + qfrc_bias(q, v))
//   adj_fk_pullback  adds the pull-back of world body-origin cotangents and world rotation-vector cotangents through fk
// in core/soft/kin.h's world-frame formulation and MuJoCo's coordinates. The q tangent is: root world translation, root
// body-frame rotation (quat <- quat (x) exp(d / 2)), hinges in dof order; v is qvel (v_world, w_body, hinges).
//
// seed' RNEA = sum_b f_b . vc~_b + n_b . w~_b: kin.h's Newton-Euler forces f_b = m a_com, n_b = I al + w x I w against body
// b's COM and angular velocity under the virtual joint velocity `seed` (the virtual power). The reverse runs level-parallel
// over the tree with lane = body. Rotation cotangents are world rotation-vector cotangents tau (the moment about the body
// origin): a hinge's q_bar = a . tau, the root's (xpos_bar, R' tau). Children hand their parent one message each (21 words);
// a parent sums its children in increasing body index, so the sums are deterministic with no atomics or float shuffles.
//
// Every phase is an ADJ_LANES block: on the device lane = threadIdx.x & 31 followed by __syncwarp(); on the host a loop over
// the 32 lanes. No phase reads what another lane writes in the same phase, so the host loop is exact and the same template
// is gated on the CPU (tools/d16_adj_rnea/gate.py). Per-lane values that live across phases are LANEA / LANE1 variables: one
// register set per thread on the device, one array slot per lane on the host.
#include <type_traits>

#include "../kin.h"
#if defined(__CUDACC__)
#include "../gpu/fk_rn.cuh"
#endif

namespace js::soft::adj {

constexpr int kNB = 32;          // bodies, one per lane (the G1 law: 32 with the world and the terrain)
constexpr int kMsg = 21;         // child -> parent message: xpos_bar 3, tau 3, w_bar, al_bar, ao_bar, wt_bar, vot_bar 3 each
constexpr int kPub = 22;         // parent -> child values: xquat 4, xpos 3, w, al, ao, wt, vot 3 each
constexpr int kSlot = 22;        // scratch words per body (max of the two; the reverse reuses the forward's slots)

// ADJ_PROF (section timers, tools/d16_adj_rnea/g3.cu's profiling build only): the first active lane of a phase writes clock64
// stamps into prof[]; per call 2 + 10 per level: forward (phase start, pose, velocities, COM / inertia, published), reverse
// (phase start, children summed, own terms, recursion / message), and the end.
constexpr int kProf = 128;
#if defined(ADJ_PROF) && defined(__CUDA_ARCH__)
#define ADJ_LEAD(cond) const int adj_lead_ = __ffs(__ballot_sync(0xffffffffu, (cond))) - 1
#define ADJ_TS(idx) do { if (prof && lane == adj_lead_) prof[(idx)] = clock64(); } while (0)
#else
#define ADJ_LEAD(cond) do {} while (0)
#define ADJ_TS(idx) do {} while (0)
#endif

#if defined(__CUDA_ARCH__)
#define ADJ_LANES(lane) for (int lane = static_cast<int>(threadIdx.x & 31u), adj_once_ = 1; adj_once_; adj_once_ = 0, __syncwarp())
#define LANEA(T, name, n) T name[n]
#define LANE1(T, name) T name
#define LV(name) name
#else
#define ADJ_LANES(lane) for (int lane = 0; lane < 32; ++lane)
#define LANEA(T, name, n) T name[32][n]
#define LANE1(T, name) T name[32]
#define LV(name) name[lane]
#endif

// The model as the functions read it, through an accessor (Tab): nb(), maxdepth(), parent / jnt / qadr / dadr / depth (b),
// nchild(b), child(b, i) in increasing index, pos / quat / ipos / iquat / inertia / axis (b) -> const S*, mass(b), gravity(k).
// The device uses the generated tables (core/soft/gpu/adj_tab.cuh); the host gate uses BodyTable through HostTab. Bodies in
// topological order (parent < body), body 0 the world, depth(0) = 0.
template <class S> struct BodyTable {
  int nb = 0, maxdepth = 0;
  int parent[kNB], jnt[kNB], qadr[kNB], dadr[kNB], depth[kNB], nchild[kNB], child[kNB][kNB];
  S pos[kNB][3], quat[kNB][4], ipos[kNB][3], iquat[kNB][4], mass[kNB], inertia[kNB][3], axis[kNB][3];
  S gravity[3];
};
template <class S> struct HostTab {
  const BodyTable<S>* t;
  DN_HOST_DEVICE int nb() const { return t->nb; }
  DN_HOST_DEVICE int maxdepth() const { return t->maxdepth; }
  DN_HOST_DEVICE int parent(int b) const { return t->parent[b]; }
  DN_HOST_DEVICE int jnt(int b) const { return t->jnt[b]; }
  DN_HOST_DEVICE int qadr(int b) const { return t->qadr[b]; }
  DN_HOST_DEVICE int dadr(int b) const { return t->dadr[b]; }
  DN_HOST_DEVICE int depth(int b) const { return t->depth[b]; }
  DN_HOST_DEVICE int nchild(int b) const { return t->nchild[b]; }
  DN_HOST_DEVICE int child(int b, int i) const { return t->child[b][i]; }
  DN_HOST_DEVICE const S* pos(int b) const { return t->pos[b]; }
  DN_HOST_DEVICE const S* quat(int b) const { return t->quat[b]; }
  DN_HOST_DEVICE const S* ipos(int b) const { return t->ipos[b]; }
  DN_HOST_DEVICE const S* iquat(int b) const { return t->iquat[b]; }
  DN_HOST_DEVICE const S* inertia(int b) const { return t->inertia[b]; }
  DN_HOST_DEVICE const S* axis(int b) const { return t->axis[b]; }
  DN_HOST_DEVICE S mass(int b) const { return t->mass[b]; }
  DN_HOST_DEVICE S gravity(int k) const { return t->gravity[k]; }
};

template <class S> DN_HOST_DEVICE inline void add3(S* a, const S* b) { a[0] = a[0] + b[0]; a[1] = a[1] + b[1]; a[2] = a[2] + b[2]; }
template <class S> DN_HOST_DEVICE inline S dot3(const S* a, const S* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
template <class S> DN_HOST_DEVICE inline void mat_tvec(const S* R, const S* v, S* r) {   // r = R' v
  for (int i = 0; i < 3; ++i) r[i] = R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2];
}
// I = X diag(d) X' (X row-major), the world inertia as kin.h forms it
template <class S> DN_HOST_DEVICE inline void world_inertia(const S* X, const S* d, S* I) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      S s = S(0);
      for (int k = 0; k < 3; ++k) s = s + X[3 * i + k] * d[k] * X[3 * j + k];
      I[3 * i + j] = s;
    }
}

// The per-body kinematic forward from the parent's published (xquat, xpos): xquat, xpos, R, r = R_p pos (non-root), a.
template <class S, class Tab>
DN_HOST_DEVICE inline void body_kin(const Tab& B, int b, const S* q, const S* pq, const S* pp, S* xq, S* xp,
                                          S* R, S* r, S* a) {
  const int jt = B.jnt(b);
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same<S, float>::value) {   // kernel P's own per-body FK (core/soft/gpu/fk_rn.cuh)
    if (jt == kJntFree) {
      d16::fk_free_rn(q + B.qadr(b), xp, xq);
      r[0] = r[1] = r[2] = 0.f;
    } else {
      const bool hinge = jt == kJntHinge;
      d16::fk_child_rn(pp, pq, B.pos(b), B.quat(b), hinge, hinge ? q[B.qadr(b)] : 0.f, B.axis(b), xp, xq);
      d16::qrot_rn(pq, B.pos(b), r);
    }
    quat_to_mat(xq, R);
    if (jt == kJntHinge) mat_vec(R, B.axis(b), a);
    else a[0] = a[1] = a[2] = 0.f;
    return;
  }
#endif
  if (jt == kJntFree) {
    for (int k = 0; k < 3; ++k) { xp[k] = q[B.qadr(b) + k]; r[k] = S(0); }
    for (int k = 0; k < 4; ++k) xq[k] = q[B.qadr(b) + 3 + k];
    quat_normalize(xq);
  } else {
    S Rp[9];
    quat_to_mat(pq, Rp);
    mat_vec(Rp, B.pos(b), r);
    for (int k = 0; k < 3; ++k) xp[k] = pp[k] + r[k];
    quat_mul(pq, B.quat(b), xq);
    if (jt == kJntHinge) {
      using so3::js_sin; using so3::js_cos;
      const S half = q[B.qadr(b)] * S(0.5);
      const S sh = js_sin(half);
      const S ql[4] = {js_cos(half), B.axis(b)[0] * sh, B.axis(b)[1] * sh, B.axis(b)[2] * sh};
      S t[4];
      quat_mul(xq, ql, t);
      for (int k = 0; k < 4; ++k) xq[k] = t[k];
    }
    quat_normalize(xq);
  }
  quat_to_mat(xq, R);
  if (jt == kJntHinge) mat_vec(R, B.axis(b), a);
  else a[0] = a[1] = a[2] = S(0);
}

// adds coef * d/d(q tangent, v) of seed' RNEA(q, v, acc); v == nullptr: v = 0 and no v_bar. scratch: kSlot * kNB S words.
// PC (the gate's positive controls only, 0 in every real build): 1 drops the gyroscopic term's reverse, 2 maps the root's
// rotation cotangent as tau instead of R' tau.
template <class S, int PC = 0, class Tab>
DN_HOST_DEVICE void adj_rnea(const Tab& B, const S* q, const S* v, const S* acc, bool gravity, const S* seed,
                                   S coef, S* q_bar, S* v_bar, S* scratch, long long* prof = nullptr) {
  (void)prof;
  S (*slot)[kSlot] = reinterpret_cast<S (*)[kSlot]>(scratch);
  const int nb = B.nb();
  // per-lane values kept from the forward for the reverse
  LANEA(S, R, 9); LANEA(S, r, 3); LANEA(S, rc, 3); LANEA(S, a, 3); LANEA(S, I, 9);
  LANEA(S, w, 3); LANEA(S, al, 3); LANEA(S, wt, 3); LANEA(S, vct, 3); LANEA(S, f, 3); LANEA(S, n, 3);
  LANEA(S, wp, 3); LANEA(S, alp, 3); LANEA(S, wtp, 3);
  LANE1(S, vb); LANE1(S, sb); LANE1(S, ab); LANE1(S, m);
  ADJ_LANES(lane) {
    if (lane == 0) {   // the world: at rest, base acceleration -gravity
      S* s = slot[0];
      s[0] = S(1); s[1] = s[2] = s[3] = S(0);
      for (int k = 4; k < kPub; ++k) s[k] = S(0);
      if (gravity) for (int k = 0; k < 3; ++k) s[13 + k] = S(0) - B.gravity(k);   // ao at words 13-15
    }
  }
  for (int d = 1; d <= B.maxdepth(); ++d) {
    ADJ_LANES(lane) {
      ADJ_LEAD(lane < nb && B.depth(lane) == d);
      if (lane < nb && B.depth(lane) == d) {
        ADJ_TS(2 + 10 * (d - 1));
        const int b = lane, p = B.parent(b), jt = B.jnt(b);
        const S* ps = slot[p];
        S xq[4], xp[3];
        body_kin(B, b, q, ps, ps + 4, xq, xp, LV(R), LV(r), LV(a));
        ADJ_TS(3 + 10 * (d - 1));
        for (int k = 0; k < 3; ++k) { LV(wp)[k] = ps[7 + k]; LV(alp)[k] = ps[10 + k]; LV(wtp)[k] = ps[16 + k]; }
        const S* aop = ps + 13;
        const S* votp = ps + 19;
        S ao[3], vot[3];
        LV(vb) = S(0); LV(sb) = S(0); LV(ab) = S(0);
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          S wbody[3] = {v ? v[dd + 3] : S(0), v ? v[dd + 4] : S(0), v ? v[dd + 5] : S(0)};
          S abody[3] = {acc[dd + 3], acc[dd + 4], acc[dd + 5]}, sbody[3] = {seed[dd + 3], seed[dd + 4], seed[dd + 5]};
          S t[3];
          mat_vec(LV(R), wbody, LV(w));
          mat_vec(LV(R), abody, t);
          for (int k = 0; k < 3; ++k) LV(al)[k] = LV(alp)[k] + t[k];
          for (int k = 0; k < 3; ++k) ao[k] = aop[k] + acc[dd + k];
          mat_vec(LV(R), sbody, t);
          for (int k = 0; k < 3; ++k) { LV(wt)[k] = LV(wtp)[k] + t[k]; vot[k] = votp[k] + seed[dd + k]; }
        } else {
          S t1[3], t2[3], t3[3];
          cross3(LV(wp), LV(r), t1);
          cross3(LV(alp), LV(r), t2);
          cross3(LV(wp), t1, t3);
          for (int k = 0; k < 3; ++k) ao[k] = aop[k] + t2[k] + t3[k];
          cross3(LV(wtp), LV(r), t1);
          for (int k = 0; k < 3; ++k) vot[k] = votp[k] + t1[k];
          if (jt == kJntHinge) {
            const int dd = B.dadr(b);
            LV(vb) = v ? v[dd] : S(0); LV(ab) = acc[dd]; LV(sb) = seed[dd];
            S sq[3], c[3];
            for (int k = 0; k < 3; ++k) sq[k] = LV(a)[k] * LV(vb);
            cross3(LV(wp), sq, c);
            for (int k = 0; k < 3; ++k) {
              LV(w)[k] = LV(wp)[k] + sq[k];
              LV(al)[k] = LV(alp)[k] + c[k] + LV(a)[k] * LV(ab);
              LV(wt)[k] = LV(wtp)[k] + LV(a)[k] * LV(sb);
            }
          } else {
            for (int k = 0; k < 3; ++k) { LV(w)[k] = LV(wp)[k]; LV(al)[k] = LV(alp)[k]; LV(wt)[k] = LV(wtp)[k]; }
          }
        }
        ADJ_TS(4 + 10 * (d - 1));
        // COM: rc = R ipos, a_c = ao + al x rc + w x (w x rc), f = m a_c, n = I al + w x I w, vc~ = vo~ + w~ x rc
        LV(m) = B.mass(b);
        mat_vec(LV(R), B.ipos(b), LV(rc));
        S xq2[4], X[9];
        quat_mul(xq, B.iquat(b), xq2);
        quat_to_mat(xq2, X);
        world_inertia(X, B.inertia(b), LV(I));
        S u1[3], u2[3], u3[3], Iw[3], Ial[3], wIw[3];
        cross3(LV(al), LV(rc), u1);
        cross3(LV(w), LV(rc), u2);
        cross3(LV(w), u2, u3);
        for (int k = 0; k < 3; ++k) LV(f)[k] = LV(m) * (ao[k] + u1[k] + u3[k]);
        mat_vec(LV(I), LV(w), Iw);
        mat_vec(LV(I), LV(al), Ial);
        cross3(LV(w), Iw, wIw);
        for (int k = 0; k < 3; ++k) LV(n)[k] = Ial[k] + wIw[k];
        cross3(LV(wt), LV(rc), u1);
        for (int k = 0; k < 3; ++k) LV(vct)[k] = vot[k] + u1[k];
        ADJ_TS(5 + 10 * (d - 1));
        // publish for the children
        S* s = slot[b];
        for (int k = 0; k < 4; ++k) s[k] = xq[k];
        for (int k = 0; k < 3; ++k) {
          s[4 + k] = xp[k]; s[7 + k] = LV(w)[k]; s[10 + k] = LV(al)[k]; s[13 + k] = ao[k]; s[16 + k] = LV(wt)[k];
          s[19 + k] = vot[k];
        }
        ADJ_TS(6 + 10 * (d - 1));
      }
    }
  }
  // reverse, deepest level first: sum the children's messages, add this body's own terms, send the message to the parent
  for (int d = B.maxdepth(); d >= 1; --d) {
    ADJ_LANES(lane) {
      ADJ_LEAD(lane < nb && B.depth(lane) == d);
      if (lane < nb && B.depth(lane) == d) {
        ADJ_TS(7 + 10 * (d - 1));
        const int b = lane, jt = B.jnt(b);
        S xpb[3] = {S(0), S(0), S(0)}, tau[3] = {S(0), S(0), S(0)}, wb[3] = {S(0), S(0), S(0)}, alb[3] = {S(0), S(0), S(0)},
          aob[3] = {S(0), S(0), S(0)}, wtb[3] = {S(0), S(0), S(0)}, vtb[3] = {S(0), S(0), S(0)};
        for (int ci = 0; ci < B.nchild(b); ++ci) {   // the children, in increasing index (deterministic order)
          const S* mc = slot[B.child(b, ci)];
          add3(xpb, mc); add3(tau, mc + 3); add3(wb, mc + 6); add3(alb, mc + 9); add3(aob, mc + 12); add3(wtb, mc + 15);
          add3(vtb, mc + 18);
        }
        ADJ_TS(8 + 10 * (d - 1));
        // own terms: s_b = coef (f . vc~ + n . w~)
        {
          S fb[3], nbar[3], vcb[3], acb[3], rcb[3] = {S(0), S(0), S(0)}, Ib[9], t[3], t2[3];
          for (int k = 0; k < 3; ++k) { fb[k] = coef * LV(vct)[k]; nbar[k] = coef * LV(wt)[k]; vcb[k] = coef * LV(f)[k];
                                        wtb[k] = wtb[k] + coef * LV(n)[k]; acb[k] = LV(m) * fb[k]; }
          // n = I al + w x (I w)
          S Iw[3], nxw[3];
          mat_vec(LV(I), nbar, t);
          add3(alb, t);
          mat_vec(LV(I), LV(w), Iw);
          cross3(nbar, LV(w), nxw);
          if (PC != 1) {
            cross3(Iw, nbar, t);
            add3(wb, t);
            mat_vec(LV(I), nxw, t);
            add3(wb, t);
          }
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Ib[3 * i + j] = nbar[i] * LV(al)[j] + nxw[i] * LV(w)[j];
          // a_c = ao + al x rc + w x (w x rc)
          add3(aob, acb);
          cross3(LV(rc), acb, t); add3(alb, t);
          cross3(acb, LV(al), t); add3(rcb, t);
          S u[3], ub[3];
          cross3(LV(w), LV(rc), u);
          cross3(acb, LV(w), ub);
          cross3(u, acb, t); add3(wb, t);
          cross3(LV(rc), ub, t); add3(wb, t);
          cross3(ub, LV(w), t); add3(rcb, t);
          // vc~ = vo~ + w~ x rc
          add3(vtb, vcb);
          cross3(LV(rc), vcb, t); add3(wtb, t);
          cross3(vcb, LV(wt), t); add3(rcb, t);
          // rotations of the body-attached rc and I: tau += rc x rc_bar + vee(Ib I - I Ib)
          cross3(LV(rc), rcb, t); add3(tau, t);
          S G[9];
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
              S s1 = S(0), s2 = S(0);
              for (int k = 0; k < 3; ++k) { s1 = s1 + Ib[3 * i + k] * LV(I)[3 * k + j]; s2 = s2 + LV(I)[3 * i + k] * Ib[3 * k + j]; }
              G[3 * i + j] = s1 - s2;
            }
          t2[0] = G[7] - G[5]; t2[1] = G[2] - G[6]; t2[2] = G[3] - G[1];
          add3(tau, t2);
        }
        ADJ_TS(9 + 10 * (d - 1));
        S out[kMsg];
        for (int k = 0; k < kMsg; ++k) out[k] = S(0);
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          S t[3];
          // w = R w_body, al = al_p + R acc_ang, w~ = w~_p + R seed_ang; ao, vo~ carry no q / v dependence of their own
          cross3(LV(w), wb, t); add3(tau, t);
          S alown[3] = {LV(al)[0] - LV(alp)[0], LV(al)[1] - LV(alp)[1], LV(al)[2] - LV(alp)[2]};
          cross3(alown, alb, t); add3(tau, t);
          S wtown[3] = {LV(wt)[0] - LV(wtp)[0], LV(wt)[1] - LV(wtp)[1], LV(wt)[2] - LV(wtp)[2]};
          cross3(wtown, wtb, t); add3(tau, t);
          if (v_bar) { mat_tvec(LV(R), wb, t); for (int k = 0; k < 3; ++k) v_bar[dd + 3 + k] = v_bar[dd + 3 + k] + t[k]; }
          if (PC == 2) for (int k = 0; k < 3; ++k) t[k] = tau[k];
          else mat_tvec(LV(R), tau, t);
          for (int k = 0; k < 3; ++k) { q_bar[dd + k] = q_bar[dd + k] + xpb[k]; q_bar[dd + 3 + k] = q_bar[dd + 3 + k] + t[k]; }
          // the root's parent is the world: its message is not needed
        } else {
          S t[3], rb[3] = {xpb[0], xpb[1], xpb[2]};
          S* ow = out + 6; S* oal = out + 9; S* oao = out + 12; S* owt = out + 15; S* ovt = out + 18;
          // ao = ao_p + al_p x r + w_p x (w_p x r)
          add3(oao, aob);
          cross3(LV(r), aob, t); add3(oal, t);
          cross3(aob, LV(alp), t); add3(rb, t);
          S u[3], ub[3];
          cross3(LV(wp), LV(r), u);
          cross3(aob, LV(wp), ub);
          cross3(u, aob, t); add3(ow, t);
          cross3(LV(r), ub, t); add3(ow, t);
          cross3(ub, LV(wp), t); add3(rb, t);
          // vo~ = vo~_p + w~_p x r
          add3(ovt, vtb);
          cross3(LV(r), vtb, t); add3(owt, t);
          cross3(vtb, LV(wtp), t); add3(rb, t);
          if (jt == kJntHinge) {
            const int dd = B.dadr(b);
            S ab3[3] = {S(0), S(0), S(0)}, sq[3], sqb[3];
            // w = w_p + a v, al = al_p + w_p x (a v) + a acc, w~ = w~_p + a seed
            add3(ow, wb); add3(oal, alb); add3(owt, wtb);
            for (int k = 0; k < 3; ++k) { ab3[k] = LV(vb) * wb[k] + LV(ab) * alb[k] + LV(sb) * wtb[k]; sq[k] = LV(a)[k] * LV(vb); }
            cross3(sq, alb, t); add3(ow, t);
            cross3(alb, LV(wp), sqb);
            for (int k = 0; k < 3; ++k) ab3[k] = ab3[k] + LV(vb) * sqb[k];
            if (v_bar) v_bar[dd] = v_bar[dd] + dot3(LV(a), wb) + dot3(LV(a), sqb);
            cross3(LV(a), ab3, t); add3(tau, t);   // a = R axis
            q_bar[dd] = q_bar[dd] + dot3(LV(a), tau);
          } else {
            add3(ow, wb); add3(oal, alb); add3(owt, wtb);
          }
          // xpos = xpos_p + r, r = R_p pos: the parent's position and rotation
          for (int k = 0; k < 3; ++k) out[k] = xpb[k];
          cross3(LV(r), rb, t);
          for (int k = 0; k < 3; ++k) out[3 + k] = tau[k] + t[k];
        }
        if (jt != kJntFree) for (int k = 0; k < kMsg; ++k) slot[b][k] = out[k];   // read by the parent in the next phase
        ADJ_TS(10 + 10 * (d - 1));
      }
    }
  }
  ADJ_LANES(lane) {
    ADJ_LEAD(lane == 0);
    ADJ_TS(kProf - 1);
  }
}

// adds the pull-back of xpos_bar[b] (world, body origin) and xrot_bar[b] (world rotation-vector cotangent, dR_b = [dtheta]x R_b),
// nb x 3 each, through fk to the q tangent. scratch: kSlot * kNB S words.
template <class S, class Tab>
DN_HOST_DEVICE void adj_fk_pullback(const Tab& B, const S* q, const S* xpos_bar, const S* xrot_bar, S* q_bar,
                                          S* scratch, long long* prof = nullptr) {
  (void)prof;
  S (*slot)[kSlot] = reinterpret_cast<S (*)[kSlot]>(scratch);
  const int nb = B.nb();
  LANEA(S, R, 9); LANEA(S, r, 3); LANEA(S, a, 3);
  ADJ_LANES(lane) {
    if (lane == 0) { S* s = slot[0]; s[0] = S(1); for (int k = 1; k < 7; ++k) s[k] = S(0); }
  }
  for (int d = 1; d <= B.maxdepth(); ++d) {
    ADJ_LANES(lane) {
      if (lane < nb && B.depth(lane) == d) {
        const int b = lane;
        const S* ps = slot[B.parent(b)];
        S xq[4], xp[3];
        body_kin(B, b, q, ps, ps + 4, xq, xp, LV(R), LV(r), LV(a));
        for (int k = 0; k < 4; ++k) slot[b][k] = xq[k];
        for (int k = 0; k < 3; ++k) slot[b][4 + k] = xp[k];
      }
    }
  }
  for (int d = B.maxdepth(); d >= 1; --d) {
    ADJ_LANES(lane) {
      if (lane < nb && B.depth(lane) == d) {
        const int b = lane, jt = B.jnt(b);
        S xpb[3], tau[3], t[3];
        for (int k = 0; k < 3; ++k) { xpb[k] = xpos_bar[3 * b + k]; tau[k] = xrot_bar[3 * b + k]; }
        for (int ci = 0; ci < B.nchild(b); ++ci) {   // the children, in increasing index
          const S* mc = slot[B.child(b, ci)];
          add3(xpb, mc); add3(tau, mc + 3);
        }
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          mat_tvec(LV(R), tau, t);
          for (int k = 0; k < 3; ++k) { q_bar[dd + k] = q_bar[dd + k] + xpb[k]; q_bar[dd + 3 + k] = q_bar[dd + 3 + k] + t[k]; }
        } else {
          if (jt == kJntHinge) q_bar[B.dadr(b)] = q_bar[B.dadr(b)] + dot3(LV(a), tau);
          cross3(LV(r), xpb, t);
          for (int k = 0; k < 3; ++k) { slot[b][k] = xpb[k]; slot[b][3 + k] = tau[k] + t[k]; }
        }
      }
    }
  }
}

}  // namespace js::soft::adj
