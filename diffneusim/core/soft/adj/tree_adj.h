#pragma once
// D16 adjoint, the contact-free reverse half FUSED into one tree sweep per substep (d5, 2026-11-02; prediction and gate in
// tools/d16_adj_rnea/PREREG.md, "Section split ... and the fused version's prediction"). adj_tree adds, in one root-to-leaf and
// one leaf-to-root sweep, the sum of what B's three calls per substep add:
//   coef1 d/d(q, v) [seed1' RNEA(q, v, acc1)] with gravity       (channel 1: B's (q, v, a*, gravity, lambda, -1))
//   coef2 d/d q     [seed2' RNEA(q, 0, acc2)] without gravity    (channel 2: B's (q, null, a* - a_adv, y, +1))
//   the pull-back of xpos_bar / xrot_bar through fk              (B's pose cotangents of the substep)
// NablaEngine's organization (adjoint.py A3 / A4 / A7): the poses once, both channels as two interleaved chains on the levels,
// each body's own terms off the chain in one phase with all lanes active, then one reverse sweep with a 33-word message.
// The math of each term is rnea_adj.h's (gated there against kin.h in Dual); this file only reorganizes it.
#include "rnea_adj.h"

namespace js::soft::adj {

constexpr int kSlotT = 36;   // forward publish: xq 4, xp 3, w, al, ao, wt, vot (ch 1), al2, ao2, wt2, vot2 (ch 2); 2 pad words
constexpr int kMsgT = 36;    // reverse message: xpb, tau, ch 1 (wb, alb, aob, wtb, vtb), ch 2 (alb2, aob2, wtb2, vtb2); 3 pad
constexpr int kMaxKids = 4;  // children per body held in registers (the G1: at most 3)

// The pose input's layout, in one place (the review: fixes ONE layout in tape.h): SoA as kernel P's hand, xpos [kNB][3] at word 0,
// then xquat [kNB][4]; the world's row holds the identity.
constexpr int kPoseXpos = 0, kPoseXquat = 3 * kNB, kPoseWords = 7 * kNB;
template <class S> DN_HOST_DEVICE inline const S* pose_xpos(const S* pose, int b) { return pose + kPoseXpos + 3 * b; }
template <class S> DN_HOST_DEVICE inline const S* pose_xquat(const S* pose, int b) { return pose + kPoseXquat + 4 * b; }
template <class S> DN_HOST_DEVICE inline S* pose_xpos(S* pose, int b) { return pose + kPoseXpos + 3 * b; }
template <class S> DN_HOST_DEVICE inline S* pose_xquat(S* pose, int b) { return pose + kPoseXquat + 4 * b; }

// 36-word row operations: float4 on the device for float (rows are 144-byte aligned), word by word elsewhere. Pure data movement
// and the same additions in the same order, so the results are bitwise those of the word-by-word loop.
template <class S> DN_HOST_DEVICE inline void add_row36(S* acc, const S* m) {
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same<S, float>::value) {
    const float4* m4 = reinterpret_cast<const float4*>(m);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      const float4 x = m4[i];
      acc[4 * i] = acc[4 * i] + x.x; acc[4 * i + 1] = acc[4 * i + 1] + x.y; acc[4 * i + 2] = acc[4 * i + 2] + x.z;
      acc[4 * i + 3] = acc[4 * i + 3] + x.w;
    }
    return;
  }
#endif
  for (int k = 0; k < 36; ++k) acc[k] = acc[k] + m[k];
}
template <class S> DN_HOST_DEVICE inline void store_row36(S* dst, const S* src) {
#if defined(__CUDA_ARCH__)
  if constexpr (std::is_same<S, float>::value) {
    float4* d4 = reinterpret_cast<float4*>(dst);
#pragma unroll
    for (int i = 0; i < 9; ++i) d4[i] = make_float4(src[4 * i], src[4 * i + 1], src[4 * i + 2], src[4 * i + 3]);
    return;
  }
#endif
  for (int k = 0; k < 36; ++k) dst[k] = src[k];
}


// R, r = X_b - X_p as the forward forms it (R_p pos), and the hinge axis a = R axis, from the poses (xq, xp) of the body and
// (pq) of its parent: what body_kin derives besides the pose itself, so a given pose gives bitwise body_kin's values.
template <class S, class Tab>
DN_HOST_DEVICE inline void body_pose_derived(const Tab& B, int b, const S* xq, const S* pq, S* R, S* r, S* a) {
  const int jt = B.jnt(b);
  if (jt == kJntFree) {
    r[0] = r[1] = r[2] = S(0);
  } else {
#if defined(__CUDA_ARCH__)
    if constexpr (std::is_same<S, float>::value) {
      d16::qrot_rn(pq, B.pos(b), r);
    } else
#endif
    {
      S Rp[9];
      quat_to_mat(pq, Rp);
      mat_vec(Rp, B.pos(b), r);
    }
  }
  quat_to_mat(xq, R);
  if (jt == kJntHinge) mat_vec(R, B.axis(b), a);
  else a[0] = a[1] = a[2] = S(0);
}

// pose: kernel P's poses in the layout of pose_xpos / pose_xquat (kPoseWords words), or nullptr to recompute them via body_kin.
template <class S, class Tab>
DN_HOST_DEVICE void adj_tree(const Tab& B, const S* q, const S* v, const S* acc1, const S* acc2, const S* seed1, S coef1,
                                   const S* seed2, S coef2, const S* xpos_bar, const S* xrot_bar, S* q_bar, S* v_bar, S* scratch,
                                   long long* prof = nullptr, const S* pose = nullptr) {
  (void)prof;
  S (*slot)[kSlotT] = reinterpret_cast<S (*)[kSlotT]>(scratch);
  const int nb = B.nb();
  LANEA(S, R, 9); LANEA(S, r, 3); LANEA(S, a, 3);
  LANEA(S, own, kMsgT);   // the body's own cotangent terms (off the chain), the reverse sweep's starting values
  LANE1(int, dep); LANE1(int, par); LANE1(int, jtl); LANE1(int, nk); LANEA(int, kid, kMaxKids);
  ADJ_LANES(lane) {   // each lane's structure, read once (not per level)
    LV(dep) = lane < nb ? B.depth(lane) : -1;
    LV(par) = lane < nb ? B.parent(lane) : 0;
    LV(jtl) = lane < nb ? B.jnt(lane) : -1;
    LV(nk) = lane < nb ? B.nchild(lane) : 0;
#if !defined(__CUDA_ARCH__)   // the device's table is checked at compile time (adj_tab.cuh), so no device assert and no stack
    assert(LV(nk) <= kMaxKids && "adj_tree holds at most kMaxKids children per body in registers");
#endif
#pragma unroll
    for (int i = 0; i < kMaxKids; ++i) LV(kid)[i] = i < LV(nk) ? B.child(lane, i) : 0;
  }
  if (pose) {   // the poses are given: R, r and a for every body at once, off the levels' chain
    ADJ_LANES(lane) {
      if (LV(dep) >= 1) body_pose_derived(B, lane, pose_xquat(pose, lane), pose_xquat(pose, LV(par)), LV(R), LV(r), LV(a));
    }
  }
  ADJ_LANES(lane) {
    if (lane == 0) {   // the world: at rest; channel 1 has the base acceleration -gravity, channel 2 none
      S* s = slot[0];
      s[0] = S(1);
      for (int k = 1; k < kSlotT; ++k) s[k] = S(0);
      for (int k = 0; k < 3; ++k) s[13 + k] = S(0) - B.gravity(k);
    }
  }
  // ---- A3: root-to-leaf, the poses and both channels' velocity / acceleration chains
  for (int d = 1; d <= B.maxdepth(); ++d) {
    ADJ_LANES(lane) {
      ADJ_LEAD(LV(dep) == d);
      if (LV(dep) == d) {
        ADJ_TS(2 + 10 * (d - 1));
        const int b = lane, jt = LV(jtl);
        const S* ps = slot[LV(par)];
        S* s = slot[b];
        S xq[4], xp[3];
        // the posed path needs no pose on the chain: R, r, a came from the pre-pass and the off-chain phase reads the pose itself
        if (pose) { for (int k = 0; k < 4; ++k) xq[k] = S(0); for (int k = 0; k < 3; ++k) xp[k] = S(0); }
        else body_kin(B, b, q, ps, ps + 4, xq, xp, LV(R), LV(r), LV(a));
        ADJ_TS(3 + 10 * (d - 1));
        const S *wp = ps + 7, *alp = ps + 10, *aop = ps + 13, *wtp = ps + 16, *votp = ps + 19;
        const S *al2p = ps + 22, *ao2p = ps + 25, *wt2p = ps + 28, *vot2p = ps + 31;
        S w[3], al[3], ao[3], wt[3], vot[3], al2[3], ao2[3], wt2[3], vot2[3], t[3];
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          S wbody[3] = {v[dd + 3], v[dd + 4], v[dd + 5]}, a1b[3] = {acc1[dd + 3], acc1[dd + 4], acc1[dd + 5]},
            a2b[3] = {acc2[dd + 3], acc2[dd + 4], acc2[dd + 5]}, s1b[3] = {seed1[dd + 3], seed1[dd + 4], seed1[dd + 5]},
            s2b[3] = {seed2[dd + 3], seed2[dd + 4], seed2[dd + 5]};
          mat_vec(LV(R), wbody, w);
          mat_vec(LV(R), a1b, t); for (int k = 0; k < 3; ++k) al[k] = alp[k] + t[k];
          mat_vec(LV(R), a2b, t); for (int k = 0; k < 3; ++k) al2[k] = al2p[k] + t[k];
          mat_vec(LV(R), s1b, t); for (int k = 0; k < 3; ++k) wt[k] = wtp[k] + t[k];
          mat_vec(LV(R), s2b, t); for (int k = 0; k < 3; ++k) wt2[k] = wt2p[k] + t[k];
          for (int k = 0; k < 3; ++k) {
            ao[k] = aop[k] + acc1[dd + k]; ao2[k] = ao2p[k] + acc2[dd + k];
            vot[k] = votp[k] + seed1[dd + k]; vot2[k] = vot2p[k] + seed2[dd + k];
          }
        } else {
          S t1[3], t2[3], t3[3];
          cross3(wp, LV(r), t1); cross3(alp, LV(r), t2); cross3(wp, t1, t3);
          for (int k = 0; k < 3; ++k) ao[k] = aop[k] + t2[k] + t3[k];
          cross3(al2p, LV(r), t2);
          for (int k = 0; k < 3; ++k) ao2[k] = ao2p[k] + t2[k];
          cross3(wtp, LV(r), t1); for (int k = 0; k < 3; ++k) vot[k] = votp[k] + t1[k];
          cross3(wt2p, LV(r), t1); for (int k = 0; k < 3; ++k) vot2[k] = vot2p[k] + t1[k];
          if (jt == kJntHinge) {
            const int dd = B.dadr(b);
            const S vb = v[dd];
            S sq[3], c[3];
            for (int k = 0; k < 3; ++k) sq[k] = LV(a)[k] * vb;
            cross3(wp, sq, c);
            for (int k = 0; k < 3; ++k) {
              w[k] = wp[k] + sq[k];
              al[k] = alp[k] + c[k] + LV(a)[k] * acc1[dd];
              wt[k] = wtp[k] + LV(a)[k] * seed1[dd];
              al2[k] = al2p[k] + LV(a)[k] * acc2[dd];
              wt2[k] = wt2p[k] + LV(a)[k] * seed2[dd];
            }
          } else {
            for (int k = 0; k < 3; ++k) { w[k] = wp[k]; al[k] = alp[k]; wt[k] = wtp[k]; al2[k] = al2p[k]; wt2[k] = wt2p[k]; }
          }
        }
        ADJ_TS(4 + 10 * (d - 1));
        S pub[kSlotT];
        for (int k = 0; k < 4; ++k) pub[k] = xq[k];
        for (int k = 0; k < 3; ++k) {
          pub[4 + k] = xp[k]; pub[7 + k] = w[k]; pub[10 + k] = al[k]; pub[13 + k] = ao[k]; pub[16 + k] = wt[k]; pub[19 + k] = vot[k];
          pub[22 + k] = al2[k]; pub[25 + k] = ao2[k]; pub[28 + k] = wt2[k]; pub[31 + k] = vot2[k];
        }
        pub[34] = pub[35] = S(0);
        store_row36(s, pub);
        ADJ_TS(5 + 10 * (d - 1));
      }
    }
  }
  // ---- A4: each body's own terms, all lanes at once (off the levels' chain)
  ADJ_LANES(lane) {
    ADJ_LEAD(lane == 1);
    ADJ_TS(kProf - 3);
    if (lane >= 1 && lane < nb) {
      const int b = lane;
      const S* s = slot[b];
      const S *w = s + 7, *al = s + 10, *ao = s + 13, *wt = s + 16, *vot = s + 19, *al2 = s + 22, *ao2 = s + 25, *wt2 = s + 28,
              *vot2 = s + 31;
      S* o = LV(own);
      for (int k = 0; k < kMsgT; ++k) o[k] = S(0);
      if (xpos_bar) for (int k = 0; k < 3; ++k) { o[k] = xpos_bar[3 * b + k]; o[3 + k] = xrot_bar[3 * b + k]; }
      const S m = B.mass(b);
      S rc[3], I[9], xq2[4], X[9];
      mat_vec(LV(R), B.ipos(b), rc);
      quat_mul(pose ? pose_xquat(pose, b) : s, B.iquat(b), xq2);
      quat_to_mat(xq2, X);
      world_inertia(X, B.inertia(b), I);
      S *tau = o + 3, *wb = o + 6, *alb = o + 9, *aob = o + 12, *wtb = o + 15, *vtb = o + 18, *alb2 = o + 21, *aob2 = o + 24,
        *wtb2 = o + 27, *vtb2 = o + 30;
      S rcb[3] = {S(0), S(0), S(0)}, Ib[9], t[3], u[3], ub[3];
      // channel 1: f = m (ao + al x rc + w x (w x rc)), n = I al + w x I w, vc~ = vo~ + w~ x rc; s1 = coef1 (f . vc~ + n . w~)
      {
        S u1[3], u2[3], u3[3], Iw[3], Ial[3], wIw[3], f[3], n[3], vct[3];
        cross3(al, rc, u1); cross3(w, rc, u2); cross3(w, u2, u3);
        for (int k = 0; k < 3; ++k) f[k] = m * (ao[k] + u1[k] + u3[k]);
        mat_vec(I, w, Iw); mat_vec(I, al, Ial); cross3(w, Iw, wIw);
        for (int k = 0; k < 3; ++k) n[k] = Ial[k] + wIw[k];
        cross3(wt, rc, u1);
        for (int k = 0; k < 3; ++k) vct[k] = vot[k] + u1[k];
        S fb[3], nbar[3], vcb[3], acb[3], nxw[3];
        for (int k = 0; k < 3; ++k) { fb[k] = coef1 * vct[k]; nbar[k] = coef1 * wt[k]; vcb[k] = coef1 * f[k];
                                      wtb[k] = wtb[k] + coef1 * n[k]; acb[k] = m * fb[k]; }
        mat_vec(I, nbar, t); add3(alb, t);
        cross3(nbar, w, nxw);
        cross3(Iw, nbar, t); add3(wb, t);
        mat_vec(I, nxw, t); add3(wb, t);
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) Ib[3 * i + j] = nbar[i] * al[j] + nxw[i] * w[j];
        add3(aob, acb);
        cross3(rc, acb, t); add3(alb, t);
        cross3(acb, al, t); add3(rcb, t);
        cross3(w, rc, u); cross3(acb, w, ub);
        cross3(u, acb, t); add3(wb, t);
        cross3(rc, ub, t); add3(wb, t);
        cross3(ub, w, t); add3(rcb, t);
        add3(vtb, vcb);
        cross3(rc, vcb, t); add3(wtb, t);
        cross3(vcb, wt, t); add3(rcb, t);
      }
      // channel 2 (w = 0): f2 = m (ao2 + al2 x rc), n2 = I al2, vc2~ = vo2~ + w2~ x rc; s2 = coef2 (f2 . vc2~ + n2 . w2~)
      {
        S u1[3], f2[3], n2[3], vct2[3];
        cross3(al2, rc, u1);
        for (int k = 0; k < 3; ++k) f2[k] = m * (ao2[k] + u1[k]);
        mat_vec(I, al2, n2);
        cross3(wt2, rc, u1);
        for (int k = 0; k < 3; ++k) vct2[k] = vot2[k] + u1[k];
        S fb[3], nbar[3], vcb[3], acb[3];
        for (int k = 0; k < 3; ++k) { fb[k] = coef2 * vct2[k]; nbar[k] = coef2 * wt2[k]; vcb[k] = coef2 * f2[k];
                                      wtb2[k] = wtb2[k] + coef2 * n2[k]; acb[k] = m * fb[k]; }
        mat_vec(I, nbar, t); add3(alb2, t);
        for (int i = 0; i < 3; ++i)
          for (int j = 0; j < 3; ++j) Ib[3 * i + j] = Ib[3 * i + j] + nbar[i] * al2[j];
        add3(aob2, acb);
        cross3(rc, acb, t); add3(alb2, t);
        cross3(acb, al2, t); add3(rcb, t);
        add3(vtb2, vcb);
        cross3(rc, vcb, t); add3(wtb2, t);
        cross3(vcb, wt2, t); add3(rcb, t);
      }
      // rotations of the body-attached rc and I (both channels): tau += rc x rc_bar + vee(Ib I - I Ib)
      cross3(rc, rcb, t); add3(tau, t);
      S G[9];
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          S s1 = S(0), s2 = S(0);
          for (int k = 0; k < 3; ++k) { s1 = s1 + Ib[3 * i + k] * I[3 * k + j]; s2 = s2 + I[3 * i + k] * Ib[3 * k + j]; }
          G[3 * i + j] = s1 - s2;
        }
      t[0] = G[7] - G[5]; t[1] = G[2] - G[6]; t[2] = G[3] - G[1];
      add3(tau, t);
    }
    ADJ_TS(kProf - 2);
  }
  // ---- A7: leaf-to-root, both channels and the pose pull-back in one message
  for (int d = B.maxdepth(); d >= 1; --d) {
    ADJ_LANES(lane) {
      ADJ_LEAD(LV(dep) == d);
      if (LV(dep) == d) {
        ADJ_TS(7 + 10 * (d - 1));
        const int b = lane, jt = LV(jtl);
        S acc[kMsgT];
        for (int k = 0; k < kMsgT; ++k) acc[k] = LV(own)[k];
#pragma unroll
        for (int ci = 0; ci < kMaxKids; ++ci)   // the children, in increasing index (unrolled: kid[] stays in registers)
          if (ci < LV(nk)) add_row36(acc, slot[LV(kid)[ci]]);
        ADJ_TS(8 + 10 * (d - 1));
        S *xpb = acc, *tau = acc + 3, *wb = acc + 6, *alb = acc + 9, *aob = acc + 12, *wtb = acc + 15, *vtb = acc + 18,
          *alb2 = acc + 21, *aob2 = acc + 24, *wtb2 = acc + 27, *vtb2 = acc + 30;
        const S* s = slot[b];
        S t[3];
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          const S *w = s + 7, *al = s + 10, *wt = s + 16, *al2 = s + 22, *wt2 = s + 28;   // the root's parent is the world (at rest)
          cross3(w, wb, t); add3(tau, t);
          cross3(al, alb, t); add3(tau, t);
          cross3(wt, wtb, t); add3(tau, t);
          cross3(al2, alb2, t); add3(tau, t);
          cross3(wt2, wtb2, t); add3(tau, t);
          mat_tvec(LV(R), wb, t);
          for (int k = 0; k < 3; ++k) v_bar[dd + 3 + k] = v_bar[dd + 3 + k] + t[k];
          mat_tvec(LV(R), tau, t);
          for (int k = 0; k < 3; ++k) { q_bar[dd + k] = q_bar[dd + k] + xpb[k]; q_bar[dd + 3 + k] = q_bar[dd + 3 + k] + t[k]; }
        } else {
          const S* ps = slot[LV(par)];   // the parent's forward values (it overwrites its slot only in the next phase)
          const S *wp = ps + 7, *alp = ps + 10, *wtp = ps + 16, *al2p = ps + 22, *wt2p = ps + 28;
          S out[kMsgT];
          for (int k = 0; k < kMsgT; ++k) out[k] = S(0);
          S rb[3] = {xpb[0], xpb[1], xpb[2]}, u[3], ub[3];
          S *ow = out + 6, *oal = out + 9, *oao = out + 12, *owt = out + 15, *ovt = out + 18, *oal2 = out + 21, *oao2 = out + 24,
            *owt2 = out + 27, *ovt2 = out + 30;
          // channel 1: ao = ao_p + al_p x r + w_p x (w_p x r); vo~ = vo~_p + w~_p x r
          add3(oao, aob);
          cross3(LV(r), aob, t); add3(oal, t);
          cross3(aob, alp, t); add3(rb, t);
          cross3(wp, LV(r), u); cross3(aob, wp, ub);
          cross3(u, aob, t); add3(ow, t);
          cross3(LV(r), ub, t); add3(ow, t);
          cross3(ub, wp, t); add3(rb, t);
          add3(ovt, vtb);
          cross3(LV(r), vtb, t); add3(owt, t);
          cross3(vtb, wtp, t); add3(rb, t);
          // channel 2: ao2 = ao2_p + al2_p x r; vo2~ = vo2~_p + w2~_p x r
          add3(oao2, aob2);
          cross3(LV(r), aob2, t); add3(oal2, t);
          cross3(aob2, al2p, t); add3(rb, t);
          add3(ovt2, vtb2);
          cross3(LV(r), vtb2, t); add3(owt2, t);
          cross3(vtb2, wt2p, t); add3(rb, t);
          add3(ow, wb); add3(oal, alb); add3(owt, wtb); add3(oal2, alb2); add3(owt2, wtb2);
          if (jt == kJntHinge) {
            const int dd = B.dadr(b);
            const S vb = v[dd];
            S ab3[3], sq[3], sqb[3];
            for (int k = 0; k < 3; ++k) {
              sq[k] = LV(a)[k] * vb;
              ab3[k] = vb * wb[k] + acc1[dd] * alb[k] + seed1[dd] * wtb[k] + acc2[dd] * alb2[k] + seed2[dd] * wtb2[k];
            }
            cross3(sq, alb, t); add3(ow, t);
            cross3(alb, wp, sqb);
            for (int k = 0; k < 3; ++k) ab3[k] = ab3[k] + vb * sqb[k];
            v_bar[dd] = v_bar[dd] + dot3(LV(a), wb) + dot3(LV(a), sqb);
            cross3(LV(a), ab3, t); add3(tau, t);
            q_bar[dd] = q_bar[dd] + dot3(LV(a), tau);
          }
          for (int k = 0; k < 3; ++k) out[k] = xpb[k];
          cross3(LV(r), rb, t);
          for (int k = 0; k < 3; ++k) out[3 + k] = tau[k] + t[k];
          store_row36(slot[b], out);   // read by the parent in the next phase
        }
        ADJ_TS(10 + 10 * (d - 1));
      }
    }
  }
  ADJ_LANES(lane) {
    ADJ_LEAD(lane == 0);
    ADJ_TS(kProf - 1);
  }
}

}  // namespace js::soft::adj
