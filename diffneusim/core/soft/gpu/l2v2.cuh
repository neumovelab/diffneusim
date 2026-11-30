#pragma once
// Portions of this file are translated from MuJoCo 3.16.0 (https://github.com/google-deepmind/mujoco), Copyright 2021
// DeepMind Technologies Limited, licensed under the Apache License, Version 2.0. Changed by this project: transcribed to
// templated C++ (double, Dual, float), restructured for the G1 soft law and the GPU path. See core/soft/NOTICE.md.
// D16 L2 v2 (2026-11-02): the soft law's collision and constraint rows on the GPU, the second half of k_pre
// (NablaEngine's split: k_pre = P + L2 -> hand -> k_post = N). It reads L1's state (p_world's SharedP, or for the standalone
// gate the same fields from global memory: body frames xpos / xquat, each dof's world axis; a dof's anchor is its body's xpos)
// and writes the hand's contact and row blocks (core/soft/hand.h), plus the world's nefc to a dense array (k_post's row-count
// dispatch). One world per 32-thread block, deterministic (ballots, prefix sums, fixed-order butterflies; no atomics), the
// CPU law's order (pairs in broadphase order, each collider's slots; rows: limits by joint (lower, upper), then contacts in
// contact order, 1 or 4 rows each).
// Lanes: geoms (poses), pairs (broadphase), candidates (narrowphase), joints (limits), then two contacts per pass with
// lane = support slot (16 per contact: the contact-frame Jacobian on the support dofs, J2 - J1 = +lin on b2's chain, -lin on
// b1's, the shared ancestors left out since their terms cancel exactly), the row scalars on the first lanes of each half.
// Shared memory: L2Geo is dead once the hand is written (in k_pre a union with p_world's scratch), L2Keep is the contact table.
// v2.1 (2026-11-02, after k_pre's first timing: L2 60k of 185k lane-0 cycles per world, contact rows 34k, broadphase 14k):
// every model parameter comes from host-built tables in T (L2Tab), so the f32 path runs no FP64 instruction (the law's
// headers take a parameter type P); the broadphase reads one 8-byte record per pair and prefetches the next pass; a contact
// row reads its pair's precomputed K, B, impedance parameters, tran and support masks in one dependent step.
#include <cuda_runtime.h>

#include "../collide.h"
#include "../hand.h"
#include "../impedance.h"
#include "../kin.h"
#include "../rows.h"
#include "model_view.cuh"

namespace js::soft::gpu {

// the model as L2 reads it: host-built tables in T (float in production, double for the f64 gate), structure as ints
template <class T> struct L2Tab {
  int ng, np, nj, nv, nb;
  // geoms: body, type, pos [3] and quat [4] in the body frame, size [3]
  const int* geom_body; const int* geom_type; const T* geom_pq; const T* geom_size;
  // pairs, struct of arrays: geo = g1 | g2 << 8 | condim << 16 | foot << 18; thr: the broadphase bound (plane: on the signed
  // distance, else on the squared distance); reach = margin + gap (the colliders' margin); margin: a contact is kept iff
  // dist < margin; mu0 = friction[0] (before the foot override); K, B, imp [5]: sol_param / stiffness_damping at the
  // timestep; tran: the two bodies' translational invweight0; plus / minus: the support dofs on b2's / b1's chain only
  const unsigned* pr_geo; const T* pr_thr; const T* pr_reach; const T* pr_margin; const T* pr_mu0;
  const T* pr_K; const T* pr_B; const T* pr_imp; const T* pr_tran;
  const unsigned long long* pr_plus; const unsigned long long* pr_minus;
  // joints: dof, qadr, limited; range [2], margin, K, B, imp [5], the dof's invweight0
  const int* jt_dof; const int* jt_qadr; const unsigned char* jt_limited;
  const T* jt_range; const T* jt_margin; const T* jt_K; const T* jt_B; const T* jt_imp; const T* jt_invw;
  // dofs: 1 for a free joint's translation (lin = axis); the dof's body (its anchor is that body's xpos)
  const unsigned char* dof_trans; const unsigned char* dof_body;
  T impratio;
};

// L1's state for one world (in k_pre: pointers into p_world's SharedP)
template <class T> struct L2In { const T* xpos; const T* xquat; const T* dofax; const T* qpos; const T* qvel; };

// a geom's world position and local z axis: all the G1 law's colliders read of its pose (collide.h)
template <class T> struct GeomAx { V3<T> p, z; };

// Shared memory per world, sized for 16 worlds per SM with k_pre (the residency step, 2026-11-02: 7,456 -> 5,184 B): the z axis
// instead of the whole rotation, the broadphase's candidates as one bit per pair, the contact's table in the hand's own conmeta
// word, the friction recomputed where it is used (section 7), not kept per contact.
template <class T, int NG, int NP, int NC> struct L2Geo {   // dead once the hand is written
  GeomAx<T> ga[NG];
  T con_dist[NC], con_pos[NC][3], con_frame[NC][6];   // frame: normal, tangent 1 (tangent 2 = n x t1, make_frame's)
  uint32_t cmask[(NP + 31) / 32];                     // broadphase pass w's ballot: bit l = pair 32 w + l is a candidate
};

template <int NC> struct L2Keep {   // the contact table and counts
  int ncon, nlim, nefc, overflow;
  uint32_t con_meta[NC];   // hand_conmeta(pair, slot, condim, row0, nd), filled by sections 3 (pair, slot, condim), 5 (row0), 6 (nd)
};

namespace l2v2d {
__device__ __forceinline__ unsigned below(int lane) { return (1u << lane) - 1u; }
__device__ __forceinline__ int scan_incl(int v, int lane) {
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, v, o);
    if (lane >= o) v += t;
  }
  return v;
}
template <class T> __device__ __forceinline__ T half_sum(T v) {   // a butterfly inside each 16-lane half, a fixed order
  for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// the n-th (0-based) set bit of a 64-bit mask, -1 past its count
__device__ __forceinline__ int nth_bit(unsigned long long m, int n) {
  const unsigned lo = static_cast<unsigned>(m), hi = static_cast<unsigned>(m >> 32);
  const int clo = __popc(lo);
  if (n < clo) return __fns(lo, 0, n + 1);
  if (n < clo + __popc(hi)) return 32 + __fns(hi, 0, n - clo + 1);
  return -1;
}
}  // namespace l2v2d

// One world: writes the hand's counts, contact and row blocks into rec (layout h) and nefc into *nefc_out. NG, NP, NC, NR:
// the model's geoms and pairs, the contact and row capacities (h.nc == NC, h.nr == NR); overflow is flagged in the counts,
// never silent. Every lane calls it.
template <class T, int NG, int NP, int NC, int NR, class MV = ModelView<MVShared>>
__device__ void l2v2_world(const L2Tab<T>& m, L2Geo<T, NG, NP, NC>& g, L2Keep<NC>& k, const L2In<T>& in, T foot_friction,
                           const HandLayout& h, T* rec, int* nefc_out, int lane, long long* tmr = nullptr,
                           int world = 0) {
  using namespace l2v2d;
  using V = V3<T>;
  const int KD = h.kdof;
  const MV mv(world);   // extension hook 2: every model value below is read through mv (the default ignores the world)
  // section marks (lane 0's clock64; null: none): 0 start, 1 poses, 2 broadphase, 3 narrowphase, 4 limits, 5 row offsets,
  // 6 contact rows, 7 end
#define L2MARK(i) do { if (lane == 0 && tmr) tmr[i] = clock64(); } while (0)
  L2MARK(0);
  // 1. geom world poses, one lane per geom (rows.h geom_pose's arithmetic on the body frame)
  for (int gi = lane; gi < m.ng; gi += 32) {
    const int body = __ldg(m.geom_body + gi);
    const T* pq = m.geom_pq + 7 * gi;
    const T gpos[3] = {mv.at(kFieldGeomPose, pq), mv.at(kFieldGeomPose, pq + 1), mv.at(kFieldGeomPose, pq + 2)};
    const T gq[4] = {mv.at(kFieldGeomPose, pq + 3), mv.at(kFieldGeomPose, pq + 4), mv.at(kFieldGeomPose, pq + 5),
                     mv.at(kFieldGeomPose, pq + 6)};
    const T* bx = in.xpos + 3 * body;
    const T bq[4] = {in.xquat[4 * body], in.xquat[4 * body + 1], in.xquat[4 * body + 2], in.xquat[4 * body + 3]};
    T R[9], t[3], q[4], Rg[9];
    quat_to_mat(bq, R);
    mat_vec(R, gpos, t);
    g.ga[gi].p = V{bx[0] + t[0], bx[1] + t[1], bx[2] + t[2]};
    quat_mul(bq, gq, q);
    quat_to_mat(q, Rg);
    g.ga[gi].z = zaxis(Rg);
  }
  __syncwarp();
  L2MARK(1);
  // 2. broadphase (v1's test), compacted by ballot in pair order
  int ncand = 0;
  unsigned geo_n = lane < m.np ? __ldg(m.pr_geo + lane) : 0u;   // the next pass's records, loaded one pass ahead
  T thr_n = lane < m.np ? mv.at(kFieldPairThr, m.pr_thr + lane) : T(0);
  for (int c0 = 0; c0 < m.np; c0 += 32) {
    const int pr = c0 + lane;
    const unsigned geo = geo_n;
    const T thr = thr_n;
    if (pr + 32 < m.np) { geo_n = __ldg(m.pr_geo + pr + 32); thr_n = mv.at(kFieldPairThr, m.pr_thr + pr + 32); }
    bool keep = false;
    if (pr < m.np) {
      const int g1 = geo & 255u, g2 = (geo >> 8) & 255u;
      const GeomAx<T>& a = g.ga[g1];
      const GeomAx<T>& b = g.ga[g2];
      if (__ldg(m.geom_type + g1) == 0) {
        keep = so3::dot(so3::sub(b.p, a.p), a.z) <= thr;
      } else {
        const V d = so3::sub(b.p, a.p);
        keep = so3::dot(d, d) <= thr;
      }
    }
    const unsigned bal = __ballot_sync(0xffffffffu, keep);
    if (lane == 0) g.cmask[c0 >> 5] = bal;
    ncand += __popc(bal);
  }
  __syncwarp();
  L2MARK(2);
  // 3. narrowphase: one candidate per lane, up to 2 kept contacts each (dist < margin), slots by two ballots + popc
  //    The ci-th candidate in pair order (the old compacted list's order): lane w holds mask word w and the candidates before it;
  //    a binary search over the words by shuffles on every lane (never behind ci < ncand), then the bit inside the word.
  constexpr int NW = (NP + 31) / 32;
  static_assert(NW <= 32, "one mask word per lane");
  constexpr int kTop = NW > 16 ? 16 : NW > 8 ? 8 : NW > 4 ? 4 : NW > 2 ? 2 : 1;   // 2 kTop >= NW
  const unsigned cw = lane < ((m.np + 31) >> 5) ? g.cmask[lane] : 0u;   // words past the model's pairs were not written
  const int cw_excl = scan_incl(__popc(cw), lane) - __popc(cw);
  int ncon = 0, ovf = 0;
  for (int c0 = 0; c0 < ncand; c0 += 32) {
    const int ci = c0 + lane;
    int w = 0;
    for (int st = kTop; st > 0; st >>= 1)   // the last word whose candidates-before count is <= ci (word 0's is 0)
      if (__shfl_sync(0xffffffffu, cw_excl, w + st) <= ci) w += st;
    const unsigned word = __shfl_sync(0xffffffffu, cw, w);
    const int rank = ci - __shfl_sync(0xffffffffu, cw_excl, w);
    PreContact<T> pc[4];
    int n = 0, keepmask = 0;
    int pr = 0;
    unsigned geo = 0;
    if (ci < ncand) {
      pr = 32 * w + static_cast<int>(__fns(word, 0, rank + 1));
      geo = __ldg(m.pr_geo + pr);
      const int g1 = geo & 255u, g2 = (geo >> 8) & 255u;
      const T sz1[3] = {mv.at(kFieldGeomSize, m.geom_size + 3 * g1), mv.at(kFieldGeomSize, m.geom_size + 3 * g1 + 1),
                        mv.at(kFieldGeomSize, m.geom_size + 3 * g1 + 2)};
      const T sz2[3] = {mv.at(kFieldGeomSize, m.geom_size + 3 * g2), mv.at(kFieldGeomSize, m.geom_size + 3 * g2 + 1),
                        mv.at(kFieldGeomSize, m.geom_size + 3 * g2 + 2)};
      n = collide(pc, mv.at(kFieldPairReach, m.pr_reach + pr), __ldg(m.geom_type + g1), g.ga[g1].p, g.ga[g1].z, sz1,
                  __ldg(m.geom_type + g2), g.ga[g2].p, g.ga[g2].z, sz2);
      const T margin = mv.at(kFieldPairMargin, m.pr_margin + pr);
      for (int kk = 0; kk < n; ++kk)
        if (pc[kk].dist < margin) keepmask |= 1 << kk;
    }
    const int cnt = __popc(keepmask);
    const unsigned b1 = __ballot_sync(0xffffffffu, cnt >= 1), b2 = __ballot_sync(0xffffffffu, cnt >= 2);
    const int off = ncon + __popc(b1 & below(lane)) + __popc(b2 & below(lane));
    if (cnt) {
      int j = 0;
      for (int kk = 0; kk < n; ++kk) {
        if (!((keepmask >> kk) & 1)) continue;
        const int c = off + j++;
        if (c >= NC) { ovf = 1; continue; }
        k.con_meta[c] = hand_conmeta(pr, pc[kk].slot, static_cast<int>((geo >> 16) & 3u), 0, 0);
        g.con_dist[c] = pc[kk].dist;
        g.con_pos[c][0] = pc[kk].pos.x; g.con_pos[c][1] = pc[kk].pos.y; g.con_pos[c][2] = pc[kk].pos.z;
        V fr[3];
        make_frame(pc[kk].normal, pc[kk].tangent, fr);
        for (int d = 0; d < 2; ++d) { g.con_frame[c][3 * d] = fr[d].x; g.con_frame[c][3 * d + 1] = fr[d].y;
                                      g.con_frame[c][3 * d + 2] = fr[d].z; }
      }
    }
    ncon += __popc(b1) + __popc(b2);
  }
  ovf = __any_sync(0xffffffffu, ovf) || ncon > NC;
  ncon = ncon < NC ? ncon : NC;
  L2MARK(3);
  // 4. limit rows: one lane per joint, lower then upper in joint order; the hand implies their J (+-e_dof)
  int nlim = 0;
  for (int j0 = 0; j0 < m.nj; j0 += 32) {
    const int j = j0 + lane;
    bool lo = false, hi = false;
    T dlo = 0, dhi = 0;
    if (j < m.nj && __ldg(m.jt_limited + j)) {
      const T q = in.qpos[__ldg(m.jt_qadr + j)];
      const T jm = mv.at(kFieldJointMargin, m.jt_margin + j);
      dlo = q - mv.at(kFieldJointRange, m.jt_range + 2 * j);
      dhi = mv.at(kFieldJointRange, m.jt_range + 2 * j + 1) - q;
      lo = dlo < jm;
      hi = dhi < jm;
    }
    const unsigned blo = __ballot_sync(0xffffffffu, lo), bhi = __ballot_sync(0xffffffffu, hi);
    int r = nlim + __popc(blo & below(lane)) + __popc(bhi & below(lane));
    for (int side = 0; side < 2; ++side) {
      if (!(side == 0 ? lo : hi)) continue;
      if (r >= NR) { ovf = 1; ++r; continue; }
      const int dof = __ldg(m.jt_dof + j);
      const T jm = mv.at(kFieldJointMargin, m.jt_margin + j);
      const T pos = side == 0 ? dlo : dhi;
      const KBT<T> kb{mv.at(kFieldJointK, m.jt_K + j), mv.at(kFieldJointB, m.jt_B + j)};
      const T imp = impedance(mv.row(kFieldJointImp, m.jt_imp + 5 * j), pos, jm);
      const T R = regularizer(imp, mv.at(kFieldJointInvw, m.jt_invw + j));
      const T vel = (side == 0 ? T(1) : -T(1)) * in.qvel[dof];
      rec[h.aref + r] = reference_accel(kb, imp, vel, pos, jm);
      rec[h.efcD + r] = T(1) / R;
      tape_put_u(rec, h.rowmeta + r, hand_rowmeta(kHandRowLimit, dof, 0, side == 1));
      ++r;
    }
    nlim += __popc(blo) + __popc(bhi);
  }
  ovf = __any_sync(0xffffffffu, ovf);
  const int nlim_w = nlim < NR ? nlim : NR;
  L2MARK(4);
  // 5. the contacts' first rows, a warp scan in contact order
  int base = nlim_w;
  for (int c0 = 0; c0 < ncon; c0 += 32) {
    const int c = c0 + lane;
    const int nr = c < ncon ? (hand_con_condim(k.con_meta[c]) == 1 ? 1 : 4) : 0;
    const int incl = scan_incl(nr, lane);
    if (c < ncon) k.con_meta[c] |= static_cast<uint32_t>(base + incl - nr < 255 ? base + incl - nr : 255) << 16;
    base += __shfl_sync(0xffffffffu, incl, 31);
  }
  __syncwarp();
  if (base > NR) ovf = 1;
  L2MARK(5);
  // 6. two contacts per pass, lane = support slot in each 16-lane half: the contact-frame Jacobian and the frame rows' J qvel
  //    (v2.2: the support masks loaded one pass ahead; the row scalars moved to the lane-per-contact pass 7)
  const int half = lane >> 4, s = lane & 15;
  unsigned long long plus_n = 0ULL, minus_n = 0ULL;
  if (half < ncon) { const int pr0 = hand_con_pair(k.con_meta[half]); plus_n = __ldg(m.pr_plus + pr0); minus_n = __ldg(m.pr_minus + pr0); }
  for (int c0 = 0; c0 < ncon; c0 += 2) {
    const int c = c0 + half;
    const bool live = c < ncon;
    const unsigned long long plus = plus_n, minus = minus_n;
    if (c + 2 < ncon) { const int pn = hand_con_pair(k.con_meta[c + 2]); plus_n = __ldg(m.pr_plus + pn); minus_n = __ldg(m.pr_minus + pn); }
    int dof = -1;
    if (live) {
      const unsigned long long sup = plus | minus;
      dof = s < KD ? nth_bit(sup, s) : -1;
      if (s == 0 && nth_bit(sup, KD) >= 0) ovf = 1;   // the support exceeds the hand's slots
    }
    T jn = T(0), j1 = T(0), j2 = T(0);
    if (dof >= 0) {
      const T* ax = in.dofax + 3 * dof;
      const T* P = g.con_pos[c];
      T lx, ly, lz;
      if (__ldg(m.dof_trans + dof)) { lx = ax[0]; ly = ax[1]; lz = ax[2]; }
      else {
        const T* an = in.xpos + 3 * __ldg(m.dof_body + dof);
        const T rx = P[0] - an[0], ry = P[1] - an[1], rz = P[2] - an[2];
        lx = ax[1] * rz - ax[2] * ry; ly = ax[2] * rx - ax[0] * rz; lz = ax[0] * ry - ax[1] * rx;
      }
      if (!((plus >> dof) & 1ULL)) { lx = -lx; ly = -ly; lz = -lz; }
      const T* F = g.con_frame[c];
      const V t2 = so3::cross(V{F[0], F[1], F[2]}, V{F[3], F[4], F[5]});   // make_frame's frame[2], the same bits
      jn = F[0] * lx + F[1] * ly + F[2] * lz;
      j1 = F[3] * lx + F[4] * ly + F[5] * lz;
      j2 = t2.x * lx + t2.y * ly + t2.z * lz;
    }
    if (live && s < KD) {
      rec[h.conJ + (c * 3 + 0) * KD + s] = jn;
      rec[h.conJ + (c * 3 + 1) * KD + s] = j1;
      rec[h.conJ + (c * 3 + 2) * KD + s] = j2;
    }
    const T qv = dof >= 0 ? in.qvel[dof] : T(0);
    const T vn = half_sum(jn * qv), vt1 = half_sum(j1 * qv), vt2 = half_sum(j2 * qv);
    // the dofs of the support slots, 4 per word: lane w (w < KD / 4) of the half gathers slots 4w .. 4w + 3
    unsigned dw = 0;
    for (int b = 0; b < 4; ++b) {
      const int d = __shfl_sync(0xffffffffu, dof, (half << 4) + ((4 * s + b) & 15));
      dw |= static_cast<unsigned>(d >= 0 ? d : 255) << (8 * b);
    }
    if (live && s < KD / 4) tape_put_u(rec, h.condof + (c * KD) / 4 + s, dw);
    // the ballot on every lane (a full-mask ballot behind `live` deadlocked the warp when the last pass had one contact)
    const unsigned dbal = __ballot_sync(0xffffffffu, dof >= 0);
    __syncwarp();   // every lane has read con_pos[c]: lane 0 of the half overwrites it with the frame rows' J qvel
    if (live && s == 0) {
      g.con_pos[c][0] = vn; g.con_pos[c][1] = vt1; g.con_pos[c][2] = vt2;
      k.con_meta[c] |= static_cast<uint32_t>(__popc((dbal >> (half << 4)) & 0xFFFFu)) << 24;
    }
  }
  __syncwarp();
  // 7. the row scalars, one lane per contact (v1's arithmetic): the impedance, the regularizer and the pyramid's R once per
  //    contact, then its 1 or 4 rows; the contact's meta and mu; and min_nu, the smallest core distance (dist + both radii)
  //    over the contacts of two non-plane geoms (the hand's word at counts + 4, +inf without one)
  T mn = T(INFINITY);
  for (int c = lane; c < ncon; c += 32) {
    const uint32_t meta = k.con_meta[c];
    const int pr = hand_con_pair(meta), nr = hand_con_condim(meta) == 1 ? 1 : 4, r0 = hand_con_row0(meta);
    const unsigned geo = __ldg(m.pr_geo + pr);
    const T tran = mv.at(kFieldPairTran, m.pr_tran + pr), margin = mv.at(kFieldPairMargin, m.pr_margin + pr);
    const KBT<T> kb{mv.at(kFieldPairK, m.pr_K + pr), mv.at(kFieldPairB, m.pr_B + pr)};
    const T f0 = (((geo >> 18) & 1u) && foot_friction >= T(0)) ? foot_friction : mv.at(kFieldPairMu0, m.pr_mu0 + pr);
    const T dist = g.con_dist[c], mu = smax(T(1e-5), f0);   // mjMINMU
    const T vn = g.con_pos[c][0], vt1 = g.con_pos[c][1], vt2 = g.con_pos[c][2];
    const T imp = impedance(mv.row(kFieldPairImp, m.pr_imp + 5 * pr), dist, margin);
    const T dA = nr == 1 ? tran : tran + mu * mu * tran;
    T R = regularizer(imp, dA);
    if (nr == 4) R = pyramid_regularizer(R, mu, m.impratio);
    const T D = T(1) / R;
    for (int q = 0; q < nr; ++q) {
      const int r = r0 + q;
      if (r >= NR) break;   // overflow (flagged above)
      const T vel = nr == 1 ? vn : vn + (T(hand_pyr_s(q)) * mu) * (hand_pyr_t(q) == 1 ? vt1 : vt2);
      rec[h.aref + r] = reference_accel(kb, imp, vel, dist, margin);
      rec[h.efcD + r] = D;
      tape_put_u(rec, h.rowmeta + r, hand_rowmeta(nr == 1 ? kHandRowFrictionless : kHandRowPyramidal, c, q, false));
    }
    tape_put_u(rec, h.conmeta + c, meta);
    rec[h.conmu + c] = mu;
    const int g1 = geo & 255u, g2 = (geo >> 8) & 255u;
    if (__ldg(m.geom_type + g1) != 0 && __ldg(m.geom_type + g2) != 0) {
      const T nu = dist + mv.at(kFieldGeomSize, m.geom_size + 3 * g1) + mv.at(kFieldGeomSize, m.geom_size + 3 * g2);
      mn = nu < mn ? nu : mn;
    }
  }
  for (int o = 16; o > 0; o >>= 1) { const T y = __shfl_xor_sync(0xffffffffu, mn, o); mn = y < mn ? y : mn; }   // exact in any order
  if (lane == 0) rec[h.min_nu] = mn;
  ovf = __any_sync(0xffffffffu, ovf);
  L2MARK(6);
  if (lane == 0) {
    const int nefc = base < NR ? base : NR;
    k.ncon = ncon; k.nlim = nlim_w; k.nefc = nefc; k.overflow = ovf;
    tape_put_u(rec, h.counts, static_cast<uint32_t>(ncon)); tape_put_u(rec, h.counts + 1, static_cast<uint32_t>(nefc));
    tape_put_u(rec, h.counts + 2, static_cast<uint32_t>(nlim_w)); tape_put_u(rec, h.counts + 3, ovf ? 1u : 0u);
    *nefc_out = nefc;
  }
  __syncwarp();
  L2MARK(7);
#undef L2MARK
}

}  // namespace js::soft::gpu
