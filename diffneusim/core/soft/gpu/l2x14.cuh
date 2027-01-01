#pragma once
// D16 14x L2: collision and constraint rows of one world per 32-thread
// block, after kp14.cuh's p14_world, into the hand (core/soft/hand.h), gated against the CPU 14x hand (s14_hand,
// bindings/soft14_capi.cpp). The plain build, correct first:
//   GEOM    lanes over geoms: the world position and z axis (the colliders read a geom's rotation only through it)
//   COLLIDE lanes over pairs in rounds of 32: collide.h's colliders (the CPU law's), kept iff dist < margin; the contacts
//           compacted in pair order, then collider slot order, by warp scans (the CPU's order)
//   LIMITS  lanes over limits in rounds: a row iff dist < margin, the lower side first; unit form (J' = sign e_m,
//           D' = c^2 D, aref' = aref / |c|); rows compacted in limit order
//   CONTACT lanes over contacts: the support columns (the pair's generated signed expanded-dof lists: sum of sign coef
//           w_e x (p - x_e), or the root's e_k), the contact frame's rows of them (CONJ), J qvel, then the rows (condim 1: one;
//           condim 3: the pyramid's four with Rpy), each with impedance, R, D and aref from the precomputed K, B, imp
// Integer words are written bitwise (tape_put_u); only the fields k_post reads are written.
#include <cstddef>
#include <cstdint>

#include "../collide.h"
#include "../hand.h"
#include "../impedance.h"
#include "../tape.h"
#include "../x14/collide14.h"   // MuJoCo 3.16's plane-ellipsoid beside collide.h's colliders
#include "kp14.cuh"

namespace d16 {
namespace l2x14 {
namespace MD = D16_X14_NS;
using kp14::Shared14;
// NR: the row cap, 255 (was 192, which sit_stand's 214 rows and mm training's fallen worlds exceed).
// 255 is the record formats' ceiling: the tape hdr's nefc and the hand's conmeta row0 are u8. Above it: fail-fast (overflow).
#if defined(D16_NV_GT64)   // phase B: 20 support slots, and the hand's M block is kernel P's split storage, copied as it is
constexpr int NC = 64, NR = 255, KD = 20;
constexpr js::soft::HandLayout HL = js::soft::hand_layout(MD::NV, NC, NR, KD, ::d16::split::WORDS);
static_assert(HL.ntri == ::d16::split::WORDS && KD % 4 == 0, "the hand's M block is the split storage; the support dofs pack 4 per word");
#elif defined(D16_X14_CAP_EXT) && (D16_X14_NC > 128 || D16_X14_NR > 511)   // past 128 contacts or 511 rows: the hand's row0 (10 bits),
// rowmeta's contact index (8 bits) and the record's wide counts hold up to 1023 rows and 192 contacts
constexpr int NC = D16_X14_NC, NR = D16_X14_NR, KD = 16;
constexpr js::soft::HandLayout HL = js::soft::hand_layout(MD::NV, NC, NR, KD);
static_assert(NC > 64 && NC <= 192 && NC % 32 == 0 && NR > 255 && NR <= 1023 && (NR + 1) % 32 == 0,
              "X14_CAPACITY: 96 to 192 contacts in 32-contact words (the solve's lanes hold 4, the hand the rest), 287..1023 rows in 32-row "
              "words (one row short of a word, as 255)");
#elif defined(D16_X14_CAP_EXT)   // the larger capacity (engine option X14_CAPACITY, engine14.py): D16_X14_NC contacts, D16_X14_NR rows; the
// hand's row0 and the record's counts are wide in this build (hand.h hand_conmeta, tape.h tape_wide)
constexpr int NC = D16_X14_NC, NR = D16_X14_NR, KD = 16;
constexpr js::soft::HandLayout HL = js::soft::hand_layout(MD::NV, NC, NR, KD);
static_assert(NC > 64 && NC <= 128 && NC % 32 == 0 && NR > 255 && NR <= 511 && (NR + 1) % 32 == 0,
              "X14_CAPACITY: 96 or 128 contacts (the solve's lanes hold up to 4), 287..511 rows in 32-row words (one row short of a word, as 255)");
#else
constexpr int NC = 64, NR = 255, KD = 16;
constexpr js::soft::HandLayout HL = js::soft::hand_layout(MD::NV, NC, NR, KD);
#endif
static_assert(MD::KDOF <= KD, "the generated support fits the hand's slots");
#if defined(D16_X14_CAP_EXT)
static_assert(js::soft::hand_layout_ok(HL, MD::NPR), "the row cap fits the hand's wide row0 and the tape's wide counts");
#else
static_assert(js::soft::hand_layout_ok(HL, MD::NPR) && NR <= 255, "the row cap fits the hand's and the tape's u8 row fields");
#endif
template <class T> using V3 = js::soft::V3<T>;

// L2's scratch overlays Shared14's regions A and U (kernel P's ci / fs, M, DOWN block, S / F and factor, all dead once L2 has
// copied M into the hand, its first step); it must stop before qf / qa, which the hand copies at the end. The check is the
// exact byte span, not a sum of member sizes. A contact keeps its normal and tangent; the frame is rebuilt from them with the
// same make_frame call when the rows are formed (bitwise the frame once stored).
// The larger capacity's scratch holds no geom poses: COLLIDE forms each pair's two from the body poses with GEOM's own operations
// (l2_geom_pose, bitwise the stored values), so its 128 contacts fit where the default's 64 and the poses do and k_pre14 keeps 8 worlds
// per SM on the 4090 (with the poses: 14,784 B of shared memory, 6 worlds).
#if defined(D16_X14_CAP_EXT)
#define L2_GP_STORED 0
#else
#define L2_GP_STORED 1
#endif
// Past 128 contacts the scratch stays within that budget too: a contact's distance waits in its hand CONMU word (COLLIDE writes it,
// pass B reads it on the contact's lane and then writes the friction over it), and its pair with its slot, its first row and its first
// support item are 16-bit words (pair 9 bits | slot << 9; rows <= 1023; items <= 192 x 16). Every value is the one the wide words held.
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128
#define L2_SCRATCH_NARROW 1
#else
#define L2_SCRATCH_NARROW 0
#endif
template <class T> struct alignas(16) L2S {
#if L2_GP_STORED
  T gp[MD::NG][12];                // geom position, rotation (row-major)
#endif
#if L2_SCRATCH_NARROW
  T cpos[NC][3], cnt[NC][6];        // position, normal and tangent (the distance: the hand's CONMU word)
  uint16_t cps[NC], crow0[NC];      // pair | slot << 9, the first row
  uint16_t coff[NC + 1];            // each contact's first (contact, slot) item: the prefix of its support sizes
#else
  T cdist[NC], cpos[NC][3], cnt[NC][6];   // distance, position, normal and tangent
  int cpair[NC], cslot[NC], crow0[NC];
  int coff[NC + 1];                 // each contact's first (contact, slot) item: the prefix of its support sizes
#endif
  int nlim, ncon, nrow;
};
// a contact's pair and slot (the default layouts: the int words, these expand to the tokens they replace)
#if L2_SCRATCH_NARROW
#define L2_PAIR(o, c) static_cast<int>((o).cps[c] & 511u)
#define L2_SLOT(o, c) static_cast<int>((o).cps[c] >> 9)
static_assert(NC * KD <= 65535 && NR <= 65535 && MD::NPR <= 512, "the narrow scratch's 16-bit words hold every item, row and pair");
#else
#define L2_PAIR(o, c) o.cpair[c]
#define L2_SLOT(o, c) o.cslot[c]
#endif
template <class T> constexpr bool l2s_fits() {
  return offsetof(Shared14<T>, a) % 16 == 0 && offsetof(Shared14<T>, qf) - offsetof(Shared14<T>, a) >= sizeof(L2S<T>);
}
static_assert(l2s_fits<float>() && l2s_fits<double>(), "L2's scratch fits over kernel P's dead regions A and U");

template <class T> __device__ __forceinline__ T ldv(const T* V, int i) { return __ldg(V + i); }
// geom g's world pose from its body's: position (3) then rotation R_body R_geom (row-major, 9)
#if L2_GP_STORED
#define L2_GEOM_POSE_INLINE __forceinline__
#else   // one compiled body for COLLIDE's two calls, its arithmetic contracted as GEOM's loop had it (bitwise its stored poses)
#define L2_GEOM_POSE_INLINE __noinline__
#endif
template <class T> __device__ L2_GEOM_POSE_INLINE void l2_geom_pose(const Shared14<T>& s, const T* V, int b, int g, T* o) {
  const T* gv = V + MD::O_GEOM + 15 * g;
  T R[9];
  kp14::qmat(s.xquat[b], R);
  const T gpos[3] = {ldv(gv, 3), ldv(gv, 4), ldv(gv, 5)};
  T t[3];
  kp14::mv(R, gpos, t);
  for (int k = 0; k < 3; ++k) o[k] = s.xpos[b][k] + t[k];
  for (int i = 0; i < 3; ++i)   // the geom's world rotation R_body R_geom
    for (int j = 0; j < 3; ++j)
      o[3 + 3 * i + j] = R[3 * i] * ldv(gv, 6 + j) + R[3 * i + 1] * ldv(gv, 9 + j) + R[3 * i + 2] * ldv(gv, 12 + j);
}
// the model's index tables at a lane-varying index: the global copy through the read-only path (the generated g<name>), not the
// constant cache, which serves distinct addresses one per pass
#define G14(name, i) __ldg(&MD::g##name[i])
__device__ __forceinline__ int warp_excl(int x, int lane, int* total) {   // exclusive prefix sum over lanes, and the total
#if defined(D16_CPU_STANDIN)
  return __cpu_exclusive_sum(x, total);
#else
  int inc = x;
  for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += y; }
  *total = __shfl_sync(0xffffffffu, inc, 31);
  return inc - x;
#endif
}

// TM (compile time, the cost model only; off in every gated or production build): clock marks into tm[0..7] (start, the M
// copy, GEOM, COLLIDE, LIMITS, the contact row scan, CONTACT, the smooth block and counts), lane 0.
// TP (compile time, the taped forward): the active-limit mask into the tape record's clamp words at limmask (bit l of word
// l / 32: limit l has a row this substep; at most one side can be active, the generator asserts range > 2 margin), so the adjoint
// reads the forward's limit set instead of deciding it again from q (which once made 3 of 4,096 worlds differ in f32)
template <class T, bool TM = false, bool TP = false>
__device__ void l2x14_world(Shared14<T>& s, const T* __restrict__ V, T* rec, int* nefc_out, int lane, long long* tm = nullptr,
                            T* limmask = nullptr) {
  using namespace js::soft;
#define L2_MARK(i) do { if constexpr (TM) { __syncwarp(); if (lane == 0) tm[i] = clock64(); } } while (0)
  L2_MARK(0);
  // the hand's M first: L2's scratch overlays it
#if defined(D16_NV_GT64)
  for (int t = lane; t < HL.ntri; t += 32) rec[HL.M + t] = s.a.M[t];   // the split words, kernel P's layout (gSplitWord)
#else
  for (int t = lane; t < MD::NTRI; t += 32) rec[HL.M + t] = s.a.M[t];
#endif
  __syncwarp();
  L2_MARK(1);
  L2S<T>& o = *reinterpret_cast<L2S<T>*>(&s.a);
  // GEOM
#if L2_GP_STORED
  for (int g = lane; g < MD::NG; g += 32) l2_geom_pose<T>(s, V, G14(GBody, g), g, o.gp[g]);
#endif
  if (lane == 0) { o.ncon = 0; o.nlim = 0; }
  __syncwarp();
  L2_MARK(2);
  // COLLIDE
  bool ovf = false;
  for (int r0 = 0; r0 < MD::NPR; r0 += 32) {
    const int pr = r0 + lane;
    PreContact<T> pc[4];
    int nk = 0;
    if (pr < MD::NPR) {
      const int g1 = G14(PG1, pr), g2 = G14(PG2, pr);
      const T* pv = V + MD::O_PAIR + 10 * pr;
      const T margin = ldv(pv, 1), gap = ldv(pv, 2);
      GeomPose<T> G1, G2;
#if L2_GP_STORED
      const T* gp1 = o.gp[g1];
      const T* gp2 = o.gp[g2];
#else
      T gp1[12], gp2[12];
      l2_geom_pose<T>(s, V, G14(GBody, g1), g1, gp1);
      l2_geom_pose<T>(s, V, G14(GBody, g2), g2, gp2);
#endif
      G1.p = V3<T>{gp1[0], gp1[1], gp1[2]}; G2.p = V3<T>{gp2[0], gp2[1], gp2[2]};
      for (int k = 0; k < 9; ++k) { G1.R[k] = gp1[3 + k]; G2.R[k] = gp2[3 + k]; }
      const T sz1[3] = {ldv(V, MD::O_GEOM + 15 * g1), ldv(V, MD::O_GEOM + 15 * g1 + 1), ldv(V, MD::O_GEOM + 15 * g1 + 2)};
      const T sz2[3] = {ldv(V, MD::O_GEOM + 15 * g2), ldv(V, MD::O_GEOM + 15 * g2 + 1), ldv(V, MD::O_GEOM + 15 * g2 + 2)};
      PreContact<T> all[4];
      const int n = js::soft::x14::collide14<T, T>(all, margin + gap, G14(GType, g1), G1, sz1, G14(GType, g2), G2, sz2);
      for (int k = 0; k < n; ++k)
        if (all[k].dist < margin) pc[nk++] = all[k];
    }
    int tot;
    const int off = warp_excl(nk, lane, &tot);
    const int base = o.ncon;
    for (int k = 0; k < nk; ++k) {
      const int c = base + off + k;
      if (c >= NC) continue;
#if L2_SCRATCH_NARROW
      rec[HL.conmu + c] = pc[k].dist; o.cps[c] = static_cast<uint16_t>(pr | pc[k].slot << 9);
#else
      o.cdist[c] = pc[k].dist; o.cpair[c] = pr; o.cslot[c] = pc[k].slot;
#endif
      o.cpos[c][0] = pc[k].pos.x; o.cpos[c][1] = pc[k].pos.y; o.cpos[c][2] = pc[k].pos.z;
      o.cnt[c][0] = pc[k].normal.x; o.cnt[c][1] = pc[k].normal.y; o.cnt[c][2] = pc[k].normal.z;
      o.cnt[c][3] = pc[k].tangent.x; o.cnt[c][4] = pc[k].tangent.y; o.cnt[c][5] = pc[k].tangent.z;
    }
    __syncwarp();
    if (lane == 0) o.ncon = base + tot;
    __syncwarp();
  }
  const int ncon = o.ncon, nc_w = ncon < NC ? ncon : NC;
  ovf = ncon > NC;
  L2_MARK(3);
  // LIMITS (rows first, in limit order: lower then upper)
  int nrow = 0;
  for (int l0 = 0; l0 < MD::NLIM; l0 += 32) {
    const int l = l0 + lane;
    int nl = 0;
    T dist[2];
    int side[2];
    if (l < MD::NLIM) {
      const T* lv = V + MD::O_LIM + 12 * l;
      const T c = ldv(lv, 0), q = c * s.qpos[G14(LimQadr, l)], margin = ldv(lv, 3);
      const T dlo = q - ldv(lv, 1), dhi = ldv(lv, 2) - q;
      if (dlo < margin) { dist[nl] = dlo; side[nl++] = -1; }
      if (dhi < margin) { dist[nl] = dhi; side[nl++] = 1; }
    }
    int tot;
    const int off = warp_excl(nl, lane, &tot);
    if constexpr (TP) {
      const uint32_t act = __ballot_sync(0xffffffffu, nl > 0);   // the warp's 32 limits l0 .. l0 + 31
      if (lane == 0) tape_put_u(limmask, l0 / 32, act);
    }
    for (int k = 0; k < nl; ++k) {
      const int r = nrow + off + k;
      if (r >= NR) continue;
      const T* lv = V + MD::O_LIM + 12 * l;
      const int dof = G14(LimDof, l);
      const T c = ldv(lv, 0), margin = ldv(lv, 3), diagA = ldv(lv, 4);
      const KBT<T> kb{ldv(lv, 5), ldv(lv, 6)};
      const T imp5[5] = {ldv(lv, 7), ldv(lv, 8), ldv(lv, 9), ldv(lv, 10), ldv(lv, 11)};
      const T Jd = side[k] < 0 ? c : -c;
      const T imp = impedance<T, T>(imp5, dist[k], margin);
      const T R = regularizer<T, T>(imp, diagA), D = T(1) / R;
      const T aref = reference_accel<T, T>(kb, imp, Jd * s.qvel[dof], dist[k], margin);
      const T ac = c < T(0) ? -c : c;
      rec[HL.aref + r] = aref / ac;
      rec[HL.efcD + r] = D * c * c;
      tape_put_u(rec, HL.rowmeta + r, hand_rowmeta(kHandRowLimit, dof, 0, Jd < T(0)));
    }
    nrow += tot;
  }
#if defined(D16_NV_LE32)
  // the record's second clamp word: the loop above writes one mask word per 32 limits, and at most 32 limits leave this word to nobody; the tape is not cleared, and every record word is written
  if constexpr (TP) {
    if (MD::NLIM <= 32 && lane == 0) tape_put_u(limmask, 1, 0u);
  }
#endif
#if defined(D16_BODY_NLIM0)
  // a body with no joint limit (gen14.py marks it): the loop above runs zero times, so neither clamp word is written and the tape is
  // not cleared. The record's two words (a body of at most 64 dofs, hand.h) are written here as zero; under D16_NV_LE32 the block above
  // already writes the second. X14ADJ_PLANT 99 (the gates' planted-bug build only) omits the clamp word(s) written here.
#if defined(D16_NV_GT64)
#error "D16_BODY_NLIM0 is for a body of at most 64 dofs (a phase B body has zero-sized limit tables)"
#endif
#ifndef X14ADJ_PLANT
#define X14ADJ_PLANT 0
#endif
  static_assert(MD::NLIM == 0, "D16_BODY_NLIM0 is written by the generator for a body with no joint limit");
  if constexpr (TP) {
    if (X14ADJ_PLANT != 99 && lane == 0) {
      tape_put_u(limmask, 0, 0u);
#if !defined(D16_NV_LE32)
      tape_put_u(limmask, 1, 0u);
#endif
    }
  }
#endif
  const int nlim = nrow;
  L2_MARK(4);
  // CONTACT: per contact (lanes), its rows' first index from a scan over the contacts' row counts, and its first support item
  int rowc = 0, itc = 0;
  for (int c0 = 0; c0 < nc_w; c0 += 32) {
    const int c = c0 + lane;
    const int pr = c < nc_w ? L2_PAIR(o, c) : 0;
    const int nr = c < nc_w ? (G14(PCondim, pr) == 1 ? 1 : 4) : 0;
    const int nd = c < nc_w ? G14(SupOff, pr + 1) - G14(SupOff, pr) : 0;
    int tot, toti;
    const int off = warp_excl(nr, lane, &tot), offi = warp_excl(nd, lane, &toti);
    if (c < nc_w) { o.crow0[c] = nlim + rowc + off; o.coff[c] = itc + offi; }
    rowc += tot; itc += toti;
  }
  if (lane == 0) o.coff[nc_w] = itc;
  __syncwarp();
  L2_MARK(5);
  const int nall = nlim + rowc;
  ovf = ovf || nall > NR;
  const int nr_w = nall < NR ? nall : NR;
  // pass A, lanes over the (contact, slot) items (a contact's support slots spread over the warp, not one lane's loop): each
  // item's Jacobian column from its signed entries, rotated into the contact frame, stored as the hand's CONJ entries
  const int nitem = o.coff[nc_w];
  for (int i = lane; i < nitem; i += 32) {
    int lo = 0, hi = nc_w - 1;   // the contact holding item i: the last c with coff[c] <= i
    while (lo < hi) { const int mid = (lo + hi + 1) >> 1; if (o.coff[mid] <= i) lo = mid; else hi = mid - 1; }
    const int c = lo, sl = i - o.coff[c];
    const int pr = L2_PAIR(o, c), s0 = G14(SupOff, pr);
    const T* p = o.cpos[c];
    T fr[9];
    {
      V3<T> F3[3];
      make_frame(V3<T>{o.cnt[c][0], o.cnt[c][1], o.cnt[c][2]}, V3<T>{o.cnt[c][3], o.cnt[c][4], o.cnt[c][5]}, F3);
      for (int k = 0; k < 3; ++k) { fr[3 * k] = F3[k].x; fr[3 * k + 1] = F3[k].y; fr[3 * k + 2] = F3[k].z; }
    }
    T col[3] = {T(0), T(0), T(0)};
    for (int k = G14(SentOff, s0 + sl); k < G14(SentOff, s0 + sl + 1); ++k) {
      const int e = G14(SentE, k);
      const T cf = T(G14(SentSign, k)) * ldv(V, MD::O_ECOEF + e);
#if defined(D16_BODY_SLIDE)   // kind 3 (a slide): the point moves along the slide's world axis
      const int kind = G14(EKind, e);
      if (kind == 0 || (KP14_PLANT == 3 && kind == 3)) {   // (plant 3: a slide's column from the world axis EK)
        col[G14(EK, e)] += cf;
      } else if (kind == 3) {
        for (int q = 0; q < 3; ++q) col[q] += cf * s.eax[e][q];
      } else {
#else
      if (G14(EKind, e) == 0) {
        col[G14(EK, e)] += cf;
      } else {
#endif
        const int be = G14(EBody, e);
        const T r[3] = {p[0] - s.xpos[be][0], p[1] - s.xpos[be][1], p[2] - s.xpos[be][2]};
        T wr[3];
        kp14::crs(s.eax[e], r, wr);
        for (int q = 0; q < 3; ++q) col[q] += cf * wr[q];
      }
    }
    for (int k = 0; k < 3; ++k) rec[HL.conJ + (c * 3 + k) * KD + sl] = fr[3 * k] * col[0] + fr[3 * k + 1] * col[1] + fr[3 * k + 2] * col[2];
  }
  __syncwarp();   // pass B reads the CONJ entries other lanes stored (the barrier orders the warp's global memory)
  // pass B, lanes over contacts: the contact velocity in slot order from the stored entries (the same products and sums as one
  // lane's loop), the support's dof bytes, the zero slots, the meta words and the rows
  T mn = T(INFINITY);
  for (int c = lane; c < nc_w; c += 32) {
    const int pr = L2_PAIR(o, c), g1 = G14(PG1, pr), g2 = G14(PG2, pr);
    const int b1 = G14(GBody, g1), b2 = G14(GBody, g2);
    T vel[3] = {T(0), T(0), T(0)};
    const int s0 = G14(SupOff, pr), s1 = G14(SupOff, pr + 1), nd = s1 - s0;
    uint32_t dw[KD / 4];
    for (int w = 0; w < KD / 4; ++w) dw[w] = 0xFFFFFFFFu;
    for (int sl = 0; sl < nd; ++sl) {
      const int dof = G14(SupDof, s0 + sl);
      for (int k = 0; k < 3; ++k) {
        const T j = rec[HL.conJ + (c * 3 + k) * KD + sl];
        vel[k] += j * s.qvel[dof];
      }
      dw[sl / 4] = (dw[sl / 4] & ~(0xFFu << (8 * (sl % 4)))) | (static_cast<uint32_t>(dof) << (8 * (sl % 4)));
    }
    for (int k = 0; k < 3; ++k)
      for (int sl = nd; sl < KD; ++sl) rec[HL.conJ + (c * 3 + k) * KD + sl] = T(0);
    for (int w = 0; w < KD / 4; ++w) tape_put_u(rec, HL.condof + c * (KD / 4) + w, dw[w]);
    const T* pv = V + MD::O_PAIR + 10 * pr;
    const T mu0 = ldv(pv, 0), mu = mu0 < T(1e-5) ? T(1e-5) : mu0, margin = ldv(pv, 1);
    const KBT<T> kb{ldv(pv, 3), ldv(pv, 4)};
    const T imp5[5] = {ldv(pv, 5), ldv(pv, 6), ldv(pv, 7), ldv(pv, 8), ldv(pv, 9)};
    const T tran = ldv(V, MD::O_BIW + 2 * b1) + ldv(V, MD::O_BIW + 2 * b2);
    const int condim = G14(PCondim, pr), row0 = o.crow0[c];
#if L2_SCRATCH_NARROW   // COLLIDE's distance, read before the friction takes its word below
    const T dist = rec[HL.conmu + c];
#else
    const T dist = o.cdist[c];
#endif
    const T imp = impedance<T, T>(imp5, dist, margin);
    tape_put_u(rec, HL.conmeta + c, hand_conmeta(pr, L2_SLOT(o, c), condim, row0, nd));
    rec[HL.conmu + c] = mu;
#if D16_X14_BOXES
    if (G14(GType, g1) != 0 && G14(GType, g1) != js::soft::x14::kGeomBox && G14(GType, g2) != 0) {   // (static geoms: no min_nu)
#else
    if (G14(GType, g1) != 0 && G14(GType, g2) != 0) {
#endif
      const T v = dist + ldv(V, MD::O_GEOM + 15 * g1) + ldv(V, MD::O_GEOM + 15 * g2);
      mn = v < mn ? v : mn;
    }
    if (condim == 1) {
      if (row0 < NR) {
        const T R = regularizer<T, T>(imp, tran), D = T(1) / R;
        rec[HL.aref + row0] = reference_accel<T, T>(kb, imp, vel[0], dist, margin);
        rec[HL.efcD + row0] = D;
        tape_put_u(rec, HL.rowmeta + row0, hand_rowmeta(kHandRowFrictionless, c, 0, false));
      }
    } else {
      const T dA = tran + mu * mu * tran;
      const T R0 = regularizer<T, T>(imp, dA);
      const T Rpy = pyramid_regularizer<T, T>(R0, mu, T(MD::IMPRATIO)), D = T(1) / Rpy;
      int j = 0;
      for (int k = 1; k < 3; ++k)
        for (int sg = 0; sg < 2; ++sg, ++j) {
          const int r = row0 + j;
          if (r >= NR) continue;
          const T v = vel[0] + (sg == 0 ? mu : -mu) * vel[k];
          rec[HL.aref + r] = reference_accel<T, T>(kb, imp, v, dist, margin);
          rec[HL.efcD + r] = D;
          tape_put_u(rec, HL.rowmeta + r, hand_rowmeta(kHandRowPyramidal, c, j, false));
        }
    }
  }
  for (int x = 16; x > 0; x >>= 1) { const T y = __shfl_xor_sync(0xffffffffu, mn, x); mn = y < mn ? y : mn; }
  L2_MARK(6);
  // the smooth block (M went first) and the counts
  for (int d = lane; d < MD::NV; d += 32) { rec[HL.qfrc + d] = s.qf[d]; rec[HL.qacc + d] = s.qa[d]; }
  if (lane == 0) {
#if defined(D16_NV_GT64)
    for (int k = 0; k < HL.n_clamp; ++k) tape_put_u(rec, HL.clamp + k, 0u);
#else
    tape_put_u(rec, HL.clamp, 0u); tape_put_u(rec, HL.clamp + 1, 0u);
#endif
    tape_put_u(rec, HL.counts, static_cast<uint32_t>(nc_w)); tape_put_u(rec, HL.counts + 1, static_cast<uint32_t>(nr_w));
    tape_put_u(rec, HL.counts + 2, static_cast<uint32_t>(nlim)); tape_put_u(rec, HL.counts + 3, ovf ? 1u : 0u);
    rec[HL.min_nu] = mn;
    if (nefc_out) *nefc_out = nr_w;
  }
  L2_MARK(7);
#undef L2_MARK
}

}  // namespace l2x14
}  // namespace d16
