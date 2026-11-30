#pragma once
// D16 adjoint, the control step's OUTPUT pull-back (d5, 2026-11-02; tools/d16_adj_shell/PREREG.md, gate G-TW): the tracked bodies'
// world poses and twists at (q, v) = (q_{t+1}, v_{t+1}), the trainer's definition [v_b; w_b] = J_b(q) v (v_b the body origin's
// world velocity, w_b its world angular velocity), and their cotangents pulled back to the q tangent and to v:
//   s = sum_b xpos_bar_b . xpos_b + xrot_bar_b . theta_b + vb_bar_b . v_b + wb_bar_b . w_b
//   q_bar += ds/dq (tangent; through fk and through dJ/dq along v), v_bar += J' [vb_bar; wb_bar]
// One level sweep each way, lane = body, the same conventions and phases as rnea_adj.h (host-emulable, deterministic).
#include "rnea_adj.h"

namespace js::soft::adj {

constexpr int kSlotO = 16;   // publish: xq 4, xp 3, w 3, vo 3 (+3 pad); message: xpb 3, tau 3, wbar 3, vobar 3

// cotangent arrays are nb x 3 (world frame), nullptr for none; PC (the gate's positive control, 0 in real builds): 1 drops the
// q terms through dJ/dq (the velocities' dependence on the frames)
template <class S, int PC = 0, class Tab>
DN_HOST_DEVICE void adj_out_pullback(const Tab& B, const S* q, const S* v, const S* xpos_bar, const S* xrot_bar,
                                           const S* vb_bar, const S* wb_bar, S* q_bar, S* v_bar, S* scratch) {
  S (*slot)[kSlotO] = reinterpret_cast<S (*)[kSlotO]>(scratch);
  const int nb = B.nb();
  LANEA(S, R, 9); LANEA(S, r, 3); LANEA(S, a, 3);
  ADJ_LANES(lane) {
    if (lane == 0) { S* s = slot[0]; s[0] = S(1); for (int k = 1; k < kSlotO; ++k) s[k] = S(0); }
  }
  for (int d = 1; d <= B.maxdepth(); ++d) {
    ADJ_LANES(lane) {
      if (lane < nb && B.depth(lane) == d) {
        const int b = lane, jt = B.jnt(b);
        const S* ps = slot[B.parent(b)];
        S xq[4], xp[3], w[3], vo[3];
        body_kin(B, b, q, ps, ps + 4, xq, xp, LV(R), LV(r), LV(a));
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          const S wbody[3] = {v[dd + 3], v[dd + 4], v[dd + 5]};
          mat_vec(LV(R), wbody, w);
          for (int k = 0; k < 3; ++k) vo[k] = v[dd + k];
        } else {
          const S *wp = ps + 7, *vop = ps + 10;
          S t[3];
          cross3(wp, LV(r), t);
          for (int k = 0; k < 3; ++k) vo[k] = vop[k] + t[k];
          const S vb = jt == kJntHinge ? v[B.dadr(b)] : S(0);
          for (int k = 0; k < 3; ++k) w[k] = wp[k] + LV(a)[k] * vb;
        }
        S* s = slot[b];
        for (int k = 0; k < 4; ++k) s[k] = xq[k];
        for (int k = 0; k < 3; ++k) { s[4 + k] = xp[k]; s[7 + k] = w[k]; s[10 + k] = vo[k]; }
      }
    }
  }
  for (int d = B.maxdepth(); d >= 1; --d) {
    ADJ_LANES(lane) {
      if (lane < nb && B.depth(lane) == d) {
        const int b = lane, jt = B.jnt(b);
        S xpb[3], tau[3], wb[3], vob[3], t[3];
        for (int k = 0; k < 3; ++k) {
          xpb[k] = xpos_bar ? xpos_bar[3 * b + k] : S(0); tau[k] = xrot_bar ? xrot_bar[3 * b + k] : S(0);
          wb[k] = wb_bar ? wb_bar[3 * b + k] : S(0); vob[k] = vb_bar ? vb_bar[3 * b + k] : S(0);
        }
        for (int ci = 0; ci < B.nchild(b); ++ci) {   // the children, in increasing index
          const S* mc = slot[B.child(b, ci)];
          add3(xpb, mc); add3(tau, mc + 3); add3(wb, mc + 6); add3(vob, mc + 9);
        }
        const S* s = slot[b];
        if (jt == kJntFree) {
          const int dd = B.dadr(b);
          const S* w = s + 7;
          if (PC != 1) { cross3(w, wb, t); add3(tau, t); }        // w = R w_body
          mat_tvec(LV(R), wb, t);
          for (int k = 0; k < 3; ++k) { v_bar[dd + 3 + k] = v_bar[dd + 3 + k] + t[k]; v_bar[dd + k] = v_bar[dd + k] + vob[k]; }
          mat_tvec(LV(R), tau, t);
          for (int k = 0; k < 3; ++k) { q_bar[dd + k] = q_bar[dd + k] + xpb[k]; q_bar[dd + 3 + k] = q_bar[dd + 3 + k] + t[k]; }
        } else {
          const S* ps = slot[B.parent(b)];   // the parent's forward values (overwritten only in the next phase)
          const S* wp = ps + 7;
          S rb[3] = {xpb[0], xpb[1], xpb[2]}, out[kSlotO];
          for (int k = 0; k < kSlotO; ++k) out[k] = S(0);
          // vo = vo_p + w_p x r
          for (int k = 0; k < 3; ++k) out[9 + k] = vob[k];
          cross3(LV(r), vob, t); for (int k = 0; k < 3; ++k) out[6 + k] = t[k];
          if (PC != 1) { cross3(vob, wp, t); add3(rb, t); }
          // w = w_p + a v_b
          add3(out + 6, wb);
          if (jt == kJntHinge) {
            const int dd = B.dadr(b);
            v_bar[dd] = v_bar[dd] + dot3(LV(a), wb);
            S ab3[3];
            for (int k = 0; k < 3; ++k) ab3[k] = v[dd] * wb[k];
            if (PC != 1) { cross3(LV(a), ab3, t); add3(tau, t); }   // a = R axis
            q_bar[dd] = q_bar[dd] + dot3(LV(a), tau);
          }
          for (int k = 0; k < 3; ++k) out[k] = xpb[k];
          cross3(LV(r), rb, t);
          for (int k = 0; k < 3; ++k) out[3 + k] = tau[k] + t[k];
          for (int k = 0; k < kSlotO; ++k) slot[b][k] = out[k];   // read by the parent in the next phase
        }
      }
    }
  }
}

}  // namespace js::soft::adj
