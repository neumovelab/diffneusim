#pragma once
// Free objects coupled to the 14x body on the GPU (docs/free-objects.md), the objects build only (-DD16_X14_OBJ=<K>, K
// objects in the scene). The CPU reference is core/soft/x14/law14.h substep_with_objects; this is its device form:
//   l2obj_world  in k_pre14, after l2x14_world (its geom poses still in the L2 scratch): each active object with body pairs, a
//                sphere, against its pair geoms (collide14, kept iff dist < margin); the contacts appended to the hand after the
//                body's, as body contacts against the world (CONJ: the contact frame's rows of J(b2, p) on the support dofs of b2's
//                chain, found at run time from the expanded dofs' bodies), their object columns (-frame J_object(p)) in the object
//                block; then each coupled object's floor rows (obj14.h floor_rows) after the hand's rows. diagA = invweight0[b2] +
//                1 / m, and J v counts the object's velocity. With no object-body contact the hand is left as l2x14_world wrote it.
//   ObjSolve     l3.cuh solve's object policy: the coupled objects' dofs and rows, and the Newton direction of the joint H by the
//                objects-first elimination (section 3.1): per coupled object H_oo = M_o + its rows' J_o' D J_o (6 x 6, factored),
//                H_bo from its object-body contacts, W = H_bo L_oo^-T, the body's factor taken of S = H_bb - W W' (the hand
//                assembly's pre-factor hook), x_b = S^-1 (g_b - W y) with y = L_oo^-1 g_o, x_o = L_oo^-T (y - W' x_b).
//   kpost14_obj  the coupled worlds' k_post (rows in shared at the big path's NRK; at the larger capacity the hand's rows rounded up to
//                a warp, as the huge or giant path's); the other paths skip them.
//   k_objstep    each active object not coupled this substep: obj14.h substep, the stage-2 arithmetic, so an object out of reach
//                follows the stage-2 path bit for bit.
// Objects do not touch each other (each coupled object's block is its own). Forward only: the record and the adjoint of a coupled
// world are in adj14.cuh (the taped forward refuses a scene with body pairs).
#include <cstdint>
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
#include <cstring>
#endif

#include "../x14/obj14.h"
#include "../x14/touch14.h"
#include "l2x14.cuh"
#include "l3.cuh"

#if !defined(D16_X14_OBJ)
#error "objx14.cuh is the objects build's (-DD16_X14_OBJ=<objects>)"
#endif
#if defined(D16_BODY_SLIDE)   // obj_support's columns read kind 0 as a translation and every other kind as a rotation
#error "objx14.cuh: the objects build has no branch for a slide joint yet (a body with D16_BODY_SLIDE)"
#endif
#if defined(D16_BODY_CURVE)   // the columns' and the frames' coefficients are constants here
#error "objx14.cuh: the objects build has no branch for a joint on a curve yet (a body with D16_BODY_CURVE)"
#endif
#if defined(D16_BODY_NOFREE_ROOT)   // its impact adjoint (impact14_adj.h) reads kind 0 as the free root's translation
#error "objx14.cuh: the objects build needs a free root (a body with D16_BODY_NOFREE_ROOT has none)"
#endif
#if defined(D16_NV_GT64)
#error "objects coupled to the body: a 14x body of nv <= 64"
#endif

namespace d16 {
namespace objx14 {
namespace MD = D16_X14_NS;
namespace O = js::soft::obj14;
using kp14::Shared14;
using l2x14::HL;
using l2x14::KD;
using l2x14::NC;
using l2x14::NR;
template <class T> using V3 = js::soft::V3<T>;

constexpr int KO = D16_X14_OBJ;   // the scene's objects
constexpr int NCO = 24;           // object-body contacts per world (more: the world overflows, held and flagged; a hand's geoms on a ball)
constexpr int NFR = 4 * KO;       // the coupled objects' floor rows
constexpr int kPk = O::kPk;       // objects14_gpu.pack's packing (O::unpack)
static_assert(KO >= 1 && KO <= 4, "1 to 4 objects (their blocks and W in the coupled k_post's shared memory)");
static_assert(NCO <= 32 && NFR <= 32, "a lane per object contact and per object row");

// the object block of the hand (per world, words of T; integer fields bitwise, tape.h tape_put_u)
constexpr int kOhCounts = 0;   // [0] the coupled objects' mask (bit k), [1] object-body contacts, [2] floor rows, [3] their first row
constexpr int kOhCon = 8;      // per contact: [0] its hand contact, [1] its object, [2..19] J_co [3][6] (the frame's rows of -J_object),
constexpr int kOhConW = 24;    // [20] its body geom, [21] the collider's slot (the adjoint recollides at them), [22] 1 if elliptic (its
                               // three rows are three one-row hand contacts from [0]: the normal, the two tangents; in the record of a
                               // coupled solve 1 + the cone's final zone, ObjSolve::tape), [23] its cone's mu
constexpr int kOhFr = kOhCon + NCO * kOhConW;   // per floor row: [0] its object, [1] its row, [2..7] J_o [6], [8] an elliptic floor
constexpr int kOhFrW = 10;                      // pair's cone mu (its three rows: normal, tangents), 0 otherwise; [9] 0, in the record
                                                // 1 + the cone's final zone on an elliptic floor's first row (ObjSolve::tape)
constexpr int NCONE = NCO + KO;                 // elliptic contacts per world: the object contacts' and the coupled objects' floors
// The impact phase (law14.h impact_phase; obj_impact below), in rounds in the order of the touches (touch14.h): [0] its fired contacts
// over all rounds, [1] 1 if every round's sweeps converged (u32), then per object [0] its floor contact fired and no longer closing
// (u32) and [1..6] its velocity change (the rounds' summed), then the body's velocity change [NV], the impulses p [3 NFIRE] (normal,
// the frame's two tangents per fired contact, round after round) and per fired contact its identity (u32: a floor contact 1 << 31 |
// object; a body contact object << 28 | slot << 16 | geom; bit 30 set on the slot whose touch set its round's event, the leader),
// the adjoint's; then at kOhRounds the rounds' word (u32: bit f set when slot f begins a round, bit 0 whenever something fired; bits
// 20-27 the contacts left closing at the cap, at most 255) and at kOhRounds + 1 a word for the impulses' sweeps summed, written only
// under the define D16_X14_IMPACT_SWEEPS (no build of the package sets it: 0 otherwise)
constexpr int NFIRE = 20;                       // fired contacts per world over all rounds (law14.h kImpactFire: the cap)
static_assert(NFIRE == js::soft::x14::kImpactFire, "the record's fired slots are the CPU reference's cap");
static_assert(NFIRE <= 20, "the rounds' word: a round-start bit per fired slot in bits 0-19, the capped count in bits 20-27");
constexpr int kOhImp = kOhFr + NFR * kOhFrW;
constexpr int kImpP = 2 + 7 * KO + MD::NV, kImpId = kImpP + 3 * NFIRE;
constexpr int kOhImpW = kImpId + NFIRE;
constexpr int kOhRounds = kOhImp + kOhImpW;     // the rounds' word, then the dev sweep count
constexpr int kOhWords = (kOhRounds + 2 + 31) / 32 * 32;   // the recorded part of the object block
static_assert(kOhWords - kOhRounds >= 2, "the rounds' word and the sweeps' word inside the recorded part, for every body and KO");
// the impact's scratch after the recorded part (per world, not recorded): the body's M factor, a round's fired rows J [3 NFIRE][NVF]
// over the body's dofs and 6 per object, M^-1 J' (the same shape), A, b, p, per fired contact its restitution and impact friction;
// then the round's velocity [NVF], the positions' displacement dq [NVF] (law14.h displace), each round's velocity [NFIRE + 1][NVF] (the
// shared path's segments are taken at them: one per round), the segments' lengths [NFIRE], the last event's time, the segments'
// count and the fired slots that separate at the end (u32 bit f: the contact leaves the soft solve, matched again after the restaging),
// and per fired slot its event's time and its contact's lane
constexpr int NVF = MD::NV + 6 * KO;
constexpr int kScrL = 0, kScrJ = MD::NV * MD::NV, kScrX = kScrJ + 3 * NFIRE * NVF, kScrA = kScrX + 3 * NFIRE * NVF;
constexpr int kScrB = kScrA + 9 * NFIRE * NFIRE, kScrP = kScrB + 3 * NFIRE, kScrE = kScrP + 3 * NFIRE, kScrM = kScrE + NFIRE;
constexpr int kScrVel = kScrM + NFIRE, kScrDq = kScrVel + NVF, kScrHist = kScrDq + NVF, kScrSeg = kScrHist + (NFIRE + 1) * NVF;
constexpr int kScrTl = kScrSeg + NFIRE, kScrTau = kScrTl + 3, kScrLane = kScrTau + NFIRE;
#if defined(D16_X14_IMPACT_MERGE_TOL)
// the dependent body contacts a round dropped (impact_merge14.h), for the restaging pass, which takes them out of the soft solve with the
// fired ones that separate: NCO id slots and their count. Scratch only (the record holds the fired contacts). A body contact's lane is its
// place in the staged list, below NCO, so the ids are collected by lane (one each, however many rounds dropped it) and cannot overflow
constexpr int kScrDropId = kScrLane + NFIRE, kScrDropN = kScrDropId + NCO;
constexpr int kScrEnd = kScrDropN + 1;
constexpr int kScrMergeWords = NCO + 1;
#else
constexpr int kScrEnd = kScrLane + NFIRE;
constexpr int kScrMergeWords = 0;
#endif
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
// held-world skip latch (not recorded; after the impact scratch in oh): once a world hits the impact cap, it stays held at its
// unchanged (qpos, qvel, oq, ov, active) and skips re-running obj_impact on later substeps and control steps until reset changes that
// state. [0] valid (u32: 1u latched, 0u clear), [1] active bitmask (u32), [2..] qpos [NQ], qvel [NV], oq [7 KO], ov [6 KO]
constexpr int kLatchOff = kOhWords + (kScrEnd + 31) / 32 * 32;
constexpr int kLatchStateW = MD::NQ + MD::NV + KO * 13;
constexpr int kOhBlock = kLatchOff + (2 + kLatchStateW + 31) / 32 * 32;   // a world's object block in memory (the stride)
static_assert(kLatchOff >= kOhWords + kScrEnd && kOhBlock >= kLatchOff + 2 + kLatchStateW && kOhBlock % 32 == 0,
              "oh holds the recorded object block, impact scratch and skip latch on 32-word boundaries");
#else
constexpr int kOhBlock = kOhWords + (kScrEnd + 31) / 32 * 32;   // a world's object block in memory (the stride)
static_assert(kOhBlock >= kOhWords + kScrEnd && kOhBlock % 32 == 0,
              "oh holds the recorded object block and impact scratch on 32-word boundaries");
#endif
static_assert(NCONE <= 32 && NFIRE <= 32, "a lane per elliptic cone and a 32-bit mask per fired contact");
static_assert(kOhCon - (kOhCounts + 5) >= 3, "the object block header keeps spare words past counts[0..3] and active mask[4]");
static_assert(kOhWords >= kOhRounds + 2 && kOhWords % 32 == 0, "the recorded object block holds the impact record and rounds words");
static_assert(kScrEnd == MD::NV * MD::NV + (7 * NFIRE + 3) * NVF + 9 * NFIRE * NFIRE + 11 * NFIRE + 3 + kScrMergeWords,
              "the impact scratch width matches L, J, X, A, b, p, e, mu, vel, dq, history, segments, timeline, tau and lanes");
constexpr bool oh_layout_valid_for_body(int nv, int nq, int ko) {
  const int nfr = 4 * ko, imp = kOhCon + NCO * kOhConW + nfr * kOhFrW;
  const int rounds = imp + 2 + 7 * ko + nv + 4 * NFIRE;
  const int ohw = (rounds + 2 + 31) / 32 * 32;
  const int nvf = nv + 6 * ko;
  const int scrw = nv * nv + (7 * NFIRE + 3) * nvf + 9 * NFIRE * NFIRE + 11 * NFIRE + 3;
  const int rec_oh = (ko * 19 + 3) / 4 * 4;
  const int rec_q0 = rec_oh + ohw + ko * (42 + 6 * nv);
  const int rec_w = (rec_q0 + nq + 7 * ko + 31) / 32 * 32;
  return kOhCon - (kOhCounts + 5) >= 3 && ohw - rounds >= 2 && rec_w >= rec_q0 + nq + 7 * ko && scrw > 0;
}
static_assert(oh_layout_valid_for_body(37, 40, KO) && oh_layout_valid_for_body(77, 80, KO),
              "the object block keeps spare words and positive scratch widths for M356C (nv=37) and M416C (nv=77)");
constexpr unsigned kImpBody = 1u << 31;          // coupled[w]'s bit: the impact moved the body (its k_post is kpost14_obj's)
constexpr int kPairBase = 511;   // an object contact's pair field: 511 - object (hand.h: 9 bits); above every law pair
static_assert(MD::NPR < kPairBase - KO, "the object contacts' pair codes clear the law's pairs");

// the substep record's object block, after the body's record (TL14.words) in the objects build: every object's input state,
// the substep's object block as the forward built it (the coupled mask, the object contacts with their geoms and slots, the floor rows),
// and per object its coupled solve: a* [6], L_oo [36] (row-major lower) and W = H_bo L_oo^-T [NV][6] (the joint factor in the order
// [objects; body], the body's L_H being the factor of S). An uncoupled object's coupled part is not written (its backward is obj14's).
constexpr int kRecIn = 0;                       // per object: q [7], v [6], warm [6] at the substep's start
constexpr int kRecInW = 19;
constexpr int kRecOh = (KO * kRecInW + 3) / 4 * 4;
constexpr int kRecCpl = kRecOh + kOhWords;      // per object: a* [6], L_oo [36], W [NV][6]
constexpr int kRecCplW = 42 + 6 * MD::NV;
// the impact phase's own inputs (G1: the substep's soft part runs at the positions corrected onto the event-driven path, so the record's
// q fields hold those): the body's q [NQ] and every object's q [7 KO] at the substep's start, before the correction; every world's
constexpr int kRecQ0 = kRecCpl + KO * kRecCplW;
constexpr int kRecQ0W = MD::NQ + 7 * KO;
constexpr int kObjRecWords = (kRecQ0 + kRecQ0W + 31) / 32 * 32;
static_assert(kObjRecWords >= kRecQ0 + kRecQ0W && kObjRecWords % 32 == 0,
              "the substep record's object block holds inputs, oh, coupled factors and pre-correction q");
// the opt-in contact output (MuJoCo's mj_contactForce / cfrc_ext, per object and body, over a control step; forward only): per world,
// object k and body b (kernel P's bodies, the body of the geom touched), kCfW words of T: [0..2] the linear impulse on object k from
// body b's geoms (world frame, N s), summed over the substeps: the impact phase's impulses (obj_impact) and h times the coupled solve's contact
// forces at its final iterate (ObjSolve::contact_out); [3] the largest substep normal force (the substep's normal impulse over h);
// [4] the last substep's; [5] the current substep's normal impulse (scratch, folded into [3] and [4] by k_objcf_fold at the substep's
// end). Off (ObjState::cf null): nothing is read, written or launched for it
constexpr int kCfW = 6;
// an uncoupled object's tangent map in the adjoint (adj14.cuh k_objtan14): Jt [12 x 18], double, d (q1's tangent, v1) / d (q's tangent,
// v, dv), dv the world's impulse (obj14.h tangent_map_pre; without an impulse tangent_map's 12 x 12 and dv's columns 0)
constexpr int kTanW = O::kNdir * O::kNdirPre;

// the objects' tables: pk [KO][kPk] (O::unpack), the pair geoms of object k: geoms[goff[k] .. goff[k + 1])
struct ObjTab {
  const double* pk;
  const int *goff, *geoms;
};
// the objects' state, updated in place each substep: q [n][KO][7], v, warm [n][KO][6]; active [n][KO]; coupled [n] (the mask)
template <class T> struct ObjState {
  T *q, *v, *warm;
  const bool* active;
  int* coupled;
  T* oh;   // [n][kOhBlock]: the recorded part (kOhWords), then the impact's scratch
  T* cf = nullptr;   // the contact output [n][KO][MD::NB][kCfW] (zeroed by the caller at the control step's start), or null: off
};

#define G14O(name, i) __ldg(&MD::g##name[i])

// body b and its ancestors, a bit per body: one walk up the tree, where a walk for every expanded entry waits for each parent's load
struct BodyChain {
  static constexpr int kW = (MD::NB + 63) / 64;
  uint64_t on[kW];
  __device__ __forceinline__ explicit BodyChain(int b) {
    for (int i = 0; i < kW; ++i) on[i] = 0u;
    for (; b > 0; b = G14O(Parent, b)) on[kW > 1 ? b / 64 : 0] |= uint64_t{1} << (b & 63);
  }
  __device__ __forceinline__ bool has(int b) const { return (on[kW > 1 ? b / 64 : 0] >> (b & 63)) & 1u; }
};

// ---------------------------------------------------------------------------------------------------------------------------
// k_pre14's object pass

// f . c for obj_support's columns. In float32 nvcc fuses one of the first two products and rounds the other, and which one it picks
// depends on the code around the sum (a change of the loops above it swapped them for one body and not for another), so the choice it
// made on every body before is written out: the middle product is rounded. The CPU engine's compiler sees the plain sum, as before
template <class T> __device__ __forceinline__ T obj_col_dot(const T* f, const T* c) {
#if defined(__CUDA_ARCH__)
  if constexpr (sizeof(T) == sizeof(float)) return fmaf(f[2], c[2], fmaf(f[0], c[0], f[1] * c[1]));
  else
#endif
  return f[0] * c[0] + f[1] * c[1] + f[2] * c[2];
}

// the support of a contact on body b2 against the world: the sorted distinct dofs of the expanded entries on b2's chain, and the
// contact frame's rows of J(b2, p) on them (pass A's columns: a root translation e_k, else coef w_e x (p - x_e)); returns nd, or -1
// past KD slots.
// The sums stay one dof at a time: summing every column in one pass gives the same values here, but in float32 it changed how nvcc rounds
// a multiply-add of the capsule collider, inlined in the same kernel (kpre14_obj at 64 contacts). Compare the PTX before changing this
template <class T>
__device__ int obj_support(const Shared14<T>& s, const T* V, int b2, const T* p, const T* fr, int* dofs, T (*J)[KD]) {
  constexpr int kEw = (MD::NE + 63) / 64;
  const BodyChain ch(b2);
  uint64_t em[kEw] = {};   // the chain's expanded entries, a bit each
  int nd = 0;
  for (int e = 0; e < MD::NE; ++e) {
    if (!ch.has(G14O(EBody, e))) continue;
    em[e / 64] |= uint64_t{1} << (e & 63);
    const int d = G14O(EDof, e);
    int at = 0;
    while (at < nd && dofs[at] < d) ++at;
    if (at < nd && dofs[at] == d) continue;
    if (nd == KD) return -1;
    for (int k = nd; k > at; --k) dofs[k] = dofs[k - 1];
    dofs[at] = d;
    ++nd;
  }
  for (int sl = 0; sl < nd; ++sl) {
    T col[3] = {T(0), T(0), T(0)};
    for (int i = 0; i < kEw; ++i)
      for (uint64_t m = em[i]; m != 0u; m &= m - 1u) {   // in the entries' order
        const int e = 64 * i + __ffsll(static_cast<long long>(m)) - 1;
        if (G14O(EDof, e) != dofs[sl]) continue;
        const T cf = __ldg(V + MD::O_ECOEF + e);
        if (G14O(EKind, e) == 0) {
          col[G14O(EK, e)] += cf;
        } else {
          const int be = G14O(EBody, e);
          const T r[3] = {p[0] - s.xpos[be][0], p[1] - s.xpos[be][1], p[2] - s.xpos[be][2]};
          T wr[3];
          kp14::crs(s.eax[e], r, wr);
          for (int q = 0; q < 3; ++q) col[q] += cf * wr[q];
        }
      }
    for (int k = 0; k < 3; ++k) J[k][sl] = obj_col_dot<T>(fr + 3 * k, col);
  }
  return nd;
}

// d p / d (v, w) of an object's point p (Jo [3][6], obj14 floor_rows' form: [I, (R e_k) x r], r = p - c), from its q
template <class T> __device__ void obj_point_jac(const T* q, const T* p, T (*Jo)[6]) {
  T qn[4] = {q[3], q[4], q[5], q[6]}, Ro[9];
  js::soft::quat_normalize(qn);
  js::soft::quat_to_mat(qn, Ro);
  const T r[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
  for (int a = 0; a < 3; ++a)
    for (int i = 0; i < 6; ++i) Jo[a][i] = T(a == i ? 1 : 0);
  for (int k = 0; k < 3; ++k) {
    const T e[3] = {Ro[k], Ro[3 + k], Ro[6 + k]};
    Jo[0][3 + k] = e[1] * r[2] - e[2] * r[1];
    Jo[1][3 + k] = e[2] * r[0] - e[0] * r[2];
    Jo[2][3 + k] = e[0] * r[1] - e[1] * r[0];
  }
}

// the twist of body b2 at the velocity qv (the body's dofs first): its origin's velocity vx and its angular velocity w (world frame),
// from pass A's expanded entries as obj_support takes them (law14.h impact_phase's twist: J(b2, x) and the rotational Jacobian at its
// origin x: a root translation e_k moves it by coef qd; a rotation turns it by coef qd eax_e and moves it by coef qd eax_e x (x - x_e))
template <class T> __device__ void obj_body_twist(const Shared14<T>& s, const T* V, int b2, const T* qv, T* vx, T* w) {
  const BodyChain ch(b2);
  for (int k = 0; k < 3; ++k) { vx[k] = T(0); w[k] = T(0); }
  for (int e = 0; e < MD::NE; ++e) {
    const int be = G14O(EBody, e);
    if (!ch.has(be)) continue;
    const T cq = __ldg(V + MD::O_ECOEF + e) * qv[G14O(EDof, e)];
    if (G14O(EKind, e) == 0) { vx[G14O(EK, e)] += cq; continue; }
    const T r[3] = {s.xpos[b2][0] - s.xpos[be][0], s.xpos[b2][1] - s.xpos[be][1], s.xpos[b2][2] - s.xpos[be][2]};
    T wr[3];
    kp14::crs(s.eax[e], r, wr);
    for (int a = 0; a < 3; ++a) { vx[a] += cq * wr[a]; w[a] += cq * s.eax[e][a]; }
  }
}

// body geom gi's world pose as COLLIDE forms it (the stored poses l2x14_world left, or l2_geom_pose's bitwise same arithmetic)
template <class T> __device__ js::soft::GeomPose<T> obj_geom_pose(const Shared14<T>& s, const T* V, int gi) {
  js::soft::GeomPose<T> G2;
#if L2_GP_STORED
  const l2x14::L2S<T>& g = *reinterpret_cast<const l2x14::L2S<T>*>(&s.a);
  G2.p = V3<T>{g.gp[gi][0], g.gp[gi][1], g.gp[gi][2]};
  for (int m = 0; m < 9; ++m) G2.R[m] = g.gp[gi][3 + m];
#else
  T gpv[12];
  l2x14::l2_geom_pose<T>(s, V, G14O(GBody, gi), gi, gpv);
  G2.p = V3<T>{gpv[0], gpv[1], gpv[2]};
  for (int m = 0; m < 9; ++m) G2.R[m] = gpv[3 + m];
#endif
  return G2;
}

// obj14.h's chol_factor (dense, lower, row-major; the pivot floor's column 0) over the warp's lanes: column by column, a row per lane (the
// pivot's on lane 0), each entry by chol_factor's operations in its order, so the factor is chol_factor's bit for bit. On one lane an
// entry waits for the loads of the one before it, and a GeForce card issues a float64 instruction over as many cycles for one lane as for
// 32. L in global or shared memory; every lane calls it
template <class T> __device__ void warp_chol_factor(T* L, int n, T mindiag, int lane) {
  using js::so3::js_sqrt;
  for (int j = 0; j < n; ++j) {
    const T* Lj = L + j * n;
    const int i0 = j + lane;
    const T x = i0 < n ? L[i0 * n + j] - O::sdot(L + i0 * n, Lj, j) : T(0);
    const T tmp = __shfl_sync(0xffffffffu, x, 0);
    const bool low = tmp < mindiag;
    const T d = js_sqrt(low ? mindiag : tmp), inv = T(1) / d;
    for (int i = i0 + 32; i < n; i += 32) L[i * n + j] = low ? T(0) : (L[i * n + j] - O::sdot(L + i * n, Lj, j)) * inv;
    __syncwarp();   // (the rows past the warp's 32 have read row j before its pivot is written)
    if (i0 < n) L[i0 * n + j] = lane == 0 ? d : (low ? T(0) : x * inv);
    __syncwarp();
  }
}

// The impact phase in the objects build (law14.h impact_phase, docs/impact-rounds.md), at the substep's start (the body's s.qvel,
// the objects' st.v), in rounds in the order of the touches on one timeline shared by every object (touch14.h): a lane per staged
// object-body contact (lane c < ns) and per active object's floor contact (lane NCO + k). A round, at the round's velocity (the start,
// then each round's dv added; each round's kept in the scratch as the shared path's segment): every contact's touch on the path's last
// segment (a body contact's by touch_find with the earlier segments applied to the ball's centre in the geom body's current frame, the
// floor's by touch_floor along the centre's path); the closing ones (a touch closing faster than the pair's impact speed); the event (a
// first round's largest touch time of the closing crossings, a later round's smallest delay; its leader the crossing that sets it,
// the first in impact_phase's order on a tie); the group (the closing contacts in contact at the event: a crossing within kTouchGap of
// it, or one in contact over the whole first search). One impulse over the group, in impact_phase's order (object by object, its floor
// contact, then its body contacts in staged order), each at its touch's rows (the exact Coulomb impulse: projected Gauss-Seidel, the
// tangential impulse projected radially onto the disk) with A = J M^-1 J' over the body's dofs (its M from the hand, factored once as
// newton.h's chol_factor) and 6 per object, b = J v_round - (-e v_n, 0, 0); its dv added to the round's velocity and to the impact
// record, and dv times the event's time before the substep's start to dq (kScrDq: law14.h displace's input). The rounds end when nothing
// closes, or before a round past NFIRE fired contacts: the contacts still closing stay in the soft solve, counted in the rounds' word.
// Returns the staged contacts that fired and separate at the end (bit c: they leave the soft solve); the floors likewise in the record
// (kOhImp 2 + 7 k), and the fired slots that separate in the scratch (kScrTl + 2). *moved: a body contact fired (the body's dv is not
// 0); *displaced: an event before the substep's start fired (dq is not 0: the positions move onto the event-driven path, G1); *ovf: a
// fired body contact's support exceeds KD slots (obj_support < 0), a touch's geometry was needed where the ball's centre is inside a
// geom (kTouchRefused), or the sweeps ran out (O::kImpactSweeps) (no impulse; the world is held and flagged); *imp_cap: specifically
// the sweeps ran out without meeting tolerance.
template <class T>
__device__ unsigned obj_impact(const Shared14<T>& s, const T* __restrict__ V, const T* rec, T* oh, int w, const ObjTab& tab,
                               const ObjState<T>& st, int ns, bool* ovf,
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
                               bool* imp_cap,
#endif
                               bool* moved, bool* displaced, int lane) {
  using namespace js::soft;
  static_assert(NCO + KO <= 32, "a lane per staged object contact and per object's floor contact");
  constexpr int NVB = MD::NV;
  constexpr unsigned kAll = 0xffffffffu;
  T* imp = oh + kOhImp;
  T* scr = oh + kOhWords;
  T *vel = scr + kScrVel, *dq = scr + kScrDq, *hist = scr + kScrHist, *seg = scr + kScrSeg, *tl = scr + kScrTl, *taus = scr + kScrTau;
  T* slane = scr + kScrLane;   // (u32 per fired slot: its contact's lane)
  for (int e = lane; e < kOhImpW + 2; e += 32) imp[e] = T(0);
  for (int i = lane; i < NVF; i += 32) {
    vel[i] = i < NVB ? s.qvel[i] : st.v[static_cast<size_t>(w) * KO * 6 + (i - NVB)];
    dq[i] = T(0);
  }
  if (lane == 0) { tl[0] = T(0); tape_put_u(tl, 1, 0u); tape_put_u(tl, 2, 0u); }
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
  *imp_cap = false;
#endif
  *moved = false;
  *displaced = false;
  __syncwarp();
  // this lane's contact: a staged body contact of an impact-law pair, or object kf's floor contact of an impact-law pair (its staged distance and the
  // plane's normal); its place in impact_phase's order, key = object * 64 + (0 for the floor, 1 + lane for a body contact)
  const int kf = lane - NCO;
  int kobj = 0, gi = -1, b2 = 0, slot = 0;
  bool isb = false, isf = false;
  T fdist = T(0), fn[3] = {T(0), T(0), T(0)}, thr = T(0), e_rest = T(0), mu_imp = T(0);
  if (lane < ns) {
    const T* cw = oh + kOhCon + lane * kOhConW;
    kobj = static_cast<int>(tape_get_u(cw, 1));
    gi = static_cast<int>(tape_get_u(cw, 0));
    slot = static_cast<int>(tape_get_u(cw, 12));
    b2 = G14O(GBody, gi);
    const O::Params o = O::body_params(O::unpack(tab.pk + kobj * kPk));
    isb = o.law == 1;
    thr = T(o.impact[0]); e_rest = T(o.impact[1]); mu_imp = T(o.impact[2]);
  } else if (kf >= 0 && kf < KO && st.active[w * KO + kf]) {
    kobj = kf;
    const O::Params o = O::unpack(tab.pk + kf * kPk);
    if (o.law == 1) {
      T jtmp[3][6];
      isf = O::floor_contact<T>(o, st.q + (static_cast<size_t>(w) * KO + kf) * 7, jtmp, &fdist);
      for (int a = 0; a < 3; ++a) fn[a] = T(o.floor_z[a]);
      thr = T(o.impact[0]); e_rest = T(o.impact[1]); mu_imp = T(o.impact[2]);
    }
  }
  const int key = kobj * 64 + (isf ? 0 : 1 + lane);
  const T* q = st.q + (static_cast<size_t>(w) * KO + kobj) * 7;
  const T lim = T(D16_X14_H(MD)) * T(x14::kTouchBound);
  unsigned fired_ever = 0u, stay = 0u;   // lane bits: fired in some round; approaching at its touch in the last search
  int nfired = 0, capped = 0;
#if defined(D16_X14_IMPACT_MERGE_TOL)
  unsigned dropped_ever = 0u;   // lane 0: lane bits of the body contacts dropped over the rounds (their ids at kScrDropId + lane)
#endif
  bool fact = false, any_body = false, any_tau = false;
  for (int round = 0; round <= NFIRE; ++round) {   // (each firing round fires one or more; round NFIRE can only find the cap)
    const int nseg = static_cast<int>(tape_get_u(tl, 1));   // the path's segments: the rounds fired so far
    const bool first = nseg == 0;
    const T far = first ? lim : (tl[0] > -lim ? tl[0] : -lim);
    for (int i = lane; i < NVF; i += 32) hist[round * NVF + i] = vel[i];
    __syncwarp();
    int how = x14::kTouchNone;
    T sref = T(0), vt = T(0);
    PreContact<T> pc{};
    if (isb) {
      const T* xo = s.xpos[b2];
      T c0[3] = {q[0], q[1], q[2]}, nxt[3], vx[3], wv[3];
      for (int j = 0; j < nseg; ++j) {
        const T* vj = hist + j * NVF;
        obj_body_twist<T>(s, V, b2, vj, vx, wv);
        x14::touch_centre<T>(c0, vj + NVB + 6 * kobj, xo, vx, wv, seg[j], nxt);
        for (int a = 0; a < 3; ++a) c0[a] = nxt[a];
      }
      obj_body_twist<T>(s, V, b2, vel, vx, wv);
      const GeomPose<T> G2 = obj_geom_pose<T>(s, V, gi);
      const T sz2[3] = {__ldg(V + MD::O_GEOM + 15 * gi), __ldg(V + MD::O_GEOM + 15 * gi + 1), __ldg(V + MD::O_GEOM + 15 * gi + 2)};
      const O::Params o = O::body_params(O::unpack(tab.pk + kobj * kPk));
      how = x14::touch_find<T, T>(c0, vel + NVB + 6 * kobj, T(o.radius), G14O(GType, gi), G2, sz2, xo, vx, wv, far, &pc, &sref);
      if (how == x14::kTouchFound || how == x14::kTouchAt) vt = x14::touch_vn<T>(pc, vel + NVB + 6 * kobj, xo, vx, wv);
    } else if (isf) {
      T cw[3] = {q[0], q[1], q[2]};
      for (int j = 0; j < nseg; ++j)
        for (int a = 0; a < 3; ++a) cw[a] -= hist[j * NVF + NVB + 6 * kobj + a] * seg[j];
      T d_end = fdist;
      for (int a = 0; a < 3; ++a) { d_end += fn[a] * (cw[a] - q[a]); vt += fn[a] * vel[NVB + 6 * kobj + a]; }
      how = x14::touch_floor<T, T>(d_end, vt, far, &sref);
    }
    if (__any_sync(kAll, how == x14::kTouchRefused)) { *ovf = true; return 0u; }
    const bool approach = (isb || isf) && how != x14::kTouchNone && vt < T(0);
    const bool cl = approach && vt < -thr;
    stay = __ballot_sync(kAll, approach);
    const unsigned clm = __ballot_sync(kAll, cl);
    if (clm == 0u) break;
    // the event and its leader
    const bool fnd = cl && how == x14::kTouchFound, at = cl && how == x14::kTouchAt;
    T ev;
    if (first) {
      T mx = fnd ? sref : T(-1);
      for (int off = 16; off > 0; off >>= 1) mx = fmax(mx, __shfl_xor_sync(kAll, mx, off));
      ev = mx > T(0) ? mx : T(0);
    } else {
      T mn = fnd ? -sref : T(1e30);
      for (int off = 16; off > 0; off >>= 1) mn = fmin(mn, __shfl_xor_sync(kAll, mn, off));
      ev = __any_sync(kAll, at) ? T(0) : mn;
    }
    const bool lcand = fnd && (first ? sref == ev : (-sref == ev && ev != T(0)));
    int lk = lcand ? key : (1 << 30);
    for (int off = 16; off > 0; off >>= 1) lk = min(lk, __shfl_xor_sync(kAll, lk, off));
    bool leader = lcand && key == lk;
    // the group
    const T lag = first ? ev - sref : -sref - ev;
    bool grp = cl && ((first && at) || -vt * lag <= T(x14::kTouchGap));
    unsigned gm = __ballot_sync(kAll, grp);
    int nf = __popc(gm);
    const int rem = NFIRE - nfired;
    if (rem == 0) { capped = __popc(clm); break; }
    if (nf > rem) {   // more in the group than free slots: fire the rem fastest-closing, ties by staged order
      int rank = 0;
      for (int j = 0; j < 32; ++j) {
        const T vj = __shfl_sync(kAll, vt, j);
        const int kj = __shfl_sync(kAll, key, j);
        if (((gm >> j) & 1u) && (vj < vt || (vj == vt && kj < key))) ++rank;
      }
      grp = grp && rank < rem;
      gm = __ballot_sync(kAll, grp);
      nf = __popc(gm);
      if (__any_sync(kAll, leader) && !__any_sync(kAll, leader && grp)) {
        const bool fnd_g = grp && fnd;
        if (first) {
          T mx = fnd_g ? sref : T(-1);
          for (int off = 16; off > 0; off >>= 1) mx = fmax(mx, __shfl_xor_sync(kAll, mx, off));
          ev = mx > T(0) ? mx : T(0);
        } else {
          T mn = fnd_g ? -sref : T(1e30);
          for (int off = 16; off > 0; off >>= 1) mn = fmin(mn, __shfl_xor_sync(kAll, mn, off));
          ev = __any_sync(kAll, fnd_g) ? mn : T(0);
        }
        const bool lcand_g = fnd_g && (first ? sref == ev : (-sref == ev && ev != T(0)));
        int lk_g = lcand_g ? key : (1 << 30);
        for (int off = 16; off > 0; off >>= 1) lk_g = min(lk_g, __shfl_xor_sync(kAll, lk_g, off));
        leader = lcand_g && key == lk_g;
      }
    }
    const T tau_ev = first ? ev : -(tl[0] + ev);   // the event's time before the substep's start
    int f = 0;   // this contact's place in the round, in impact_phase's order
    for (int j = 0; j < 32; ++j) {
      const int kj = __shfl_sync(kAll, key, j);
      if (((gm >> j) & 1u) && kj < key) ++f;
    }
    const int fs = nfired + f;   // its slot
    T* J = scr + kScrJ;          // the round's rows, in that order
    for (int e = lane; e < 3 * nf * NVF; e += 32) J[e] = T(0);
    __syncwarp();
    bool supp_ovf = false;
#if defined(D16_X14_IMPACT_MERGE_TOL)
    T mg_depth = T(0);   // a body contact's depth (the distance between its two points at the current centre): the order of dropping dependent contacts
#endif
    if (grp && isb) {   // its touch's rows: the frame from the touch's normal, the body's point there, the ball's lever from its centre
      const O::Params o = O::body_params(O::unpack(tab.pk + kobj * kPk));
      T fr[9];
      {
        V3<T> F3[3];
        make_frame(pc.normal, pc.tangent, F3);
        for (int m = 0; m < 3; ++m) { fr[3 * m] = F3[m].x; fr[3 * m + 1] = F3[m].y; fr[3 * m + 2] = F3[m].z; }
      }
      const T pb[3] = {pc.pos.x, pc.pos.y, pc.pos.z};
      const T po[3] = {q[0] + pc.normal.x * T(o.radius), q[1] + pc.normal.y * T(o.radius), q[2] + pc.normal.z * T(o.radius)};
      int dofs[KD];
      T Jb[3][KD], Jo[3][6];
      const int nd = obj_support<T>(s, V, b2, pb, fr, dofs, Jb);
      supp_ovf = nd < 0;
      obj_point_jac<T>(q, po, Jo);
#if defined(D16_X14_IMPACT_MERGE_TOL)
      mg_depth = sqrt((pb[0] - po[0]) * (pb[0] - po[0]) + (pb[1] - po[1]) * (pb[1] - po[1]) + (pb[2] - po[2]) * (pb[2] - po[2]));
#endif
      for (int d = 0; d < 3; ++d) {
        T* Jr = J + (3 * f + d) * NVF;
        for (int sl = 0; sl < nd; ++sl) Jr[dofs[sl]] = Jb[d][sl];
        for (int i = 0; i < 6; ++i) Jr[NVB + 6 * kobj + i] = -(fr[3 * d] * Jo[0][i] + fr[3 * d + 1] * Jo[1][i] + fr[3 * d + 2] * Jo[2][i]);
      }
      tape_put_u(imp, kImpId + fs, (static_cast<uint32_t>(kobj) << 28) | (leader ? 1u << 30 : 0u) | (static_cast<uint32_t>(slot) << 16) |
                                       static_cast<uint32_t>(gi));
    } else if (grp && isf) {   // the floor's rows at the touch: the ball's lowest point
      T jf[3][6], dist;
      O::floor_contact<T>(O::unpack(tab.pk + kobj * kPk), q, jf, &dist, true);
      for (int d = 0; d < 3; ++d)
        for (int i = 0; i < 6; ++i) J[(3 * f + d) * NVF + NVB + 6 * kobj + i] = jf[d][i];
      tape_put_u(imp, kImpId + fs, (1u << 31) | (leader ? 1u << 30 : 0u) | static_cast<uint32_t>(kobj));
    }
    if (grp) {
      scr[kScrE + f] = e_rest; scr[kScrM + f] = mu_imp;
      taus[fs] = tau_ev;
      tape_put_u(slane, fs, static_cast<uint32_t>(lane));
    }
    if (__any_sync(kAll, supp_ovf)) { *ovf = true; return 0u; }
    const bool body_in = __any_sync(kAll, grp && isb);
#if defined(D16_X14_IMPACT_MERGE_TOL)
    const unsigned gm_grp = gm;   // the round's whole group: a dropped contact leaves the soft solve with its twin once it separates
    T mg_dep[NFIRE];   // lane 0: each slot's depth (gathered from the lanes, in the round's order)
    for (int i = 0; i < NFIRE; ++i) mg_dep[i] = T(0);
    for (int j = 0; j < 32; ++j) {
      const int fj = __shfl_sync(kAll, f, j);
      const T dj = __shfl_sync(kAll, mg_depth, j);
      if (lane == 0 && ((gm >> j) & 1u) && fj >= 0 && fj < NFIRE) mg_dep[fj] = dj;
    }
#endif
    __syncwarp();
    // the round's impulse. Every other world of the batch waits for one that fired, so all but the sweeps runs over the lanes
    T *L = scr + kScrL, *X = scr + kScrX, *A = scr + kScrA, *b = scr + kScrB, *p = scr + kScrP;
    int n3 = 3 * nf;
    if (body_in && !fact) {   // the body's M at the substep's start (the hand's lower triangle: kernel P's), factored once
      for (int e = lane; e < NVB * NVB; e += 32) {
        const int i = e / NVB, j = e % NVB;
        L[e] = j <= i ? rec[HL.M + i * (i + 1) / 2 + j] : T(0);
      }
      __syncwarp();
      warp_chol_factor<T>(L, NVB, T(kMinVal), lane);
      fact = true;
    }
    if (lane < n3) {
      T minv[KO][6];
      for (int k = 0; k < KO; ++k) {
        const O::Params o = O::unpack(tab.pk + k * kPk);
        for (int i = 0; i < 6; ++i) minv[k][i] = T(1) / T(i < 3 ? o.mass : o.inertia[i - 3]);
      }
      for (int r = lane; r < n3; r += 32) {   // X row r = M^-1 (row r of J), a row per lane
        const T* Jr = J + r * NVF;
        T* Xr = X + r * NVF;
        if (body_in) O::chol_solve<T>(L, Xr, Jr, NVB);
        else for (int i = 0; i < NVB; ++i) Xr[i] = T(0);
        for (int k = 0; k < KO; ++k)
          for (int i = 0; i < 6; ++i) Xr[NVB + 6 * k + i] = Jr[NVB + 6 * k + i] * minv[k][i];
        T bv = T(0);
        for (int i = 0; i < NVF; ++i) bv += Jr[i] * vel[i];
        b[r] = r % 3 == 0 ? bv + scr[kScrE + r / 3] * bv : bv;   // J v - target: v_n (1 + e)
      }
    }
    __syncwarp();
    for (int e = lane; e < n3 * n3; e += 32) {
      const T *Jr = J + (e / n3) * NVF, *Xc = X + (e % n3) * NVF;
      T a = T(0);
      for (int i = 0; i < NVF; ++i) a += Jr[i] * Xc[i];
      A[e] = a;
    }
    __syncwarp();
    if (lane == 0) {
#if defined(D16_X14_IMPACT_MERGE_TOL)
      if (nf > 1) {   // drop the contacts whose rows the kept ones span (x14/impact_merge14.h, as law14.h impact_phase): the elimination runs on A
        int lslot = -1;   // in place; A is rebuilt below for the kept contacts
        for (int g = 0; g < nf; ++g)
          if ((tape_get_u(imp, kImpId + nfired + g) >> 30) & 1u) lslot = g;
        const unsigned kept = js::soft::x14::impact_merge_keep<T>(A, nf, mg_dep, lslot, T(js::soft::x14::kImpactMergeTol));
        unsigned gmk = 0u;
        int nk = 0;
        for (int g = 0; g < nf; ++g) {
          if (!((kept >> g) & 1u)) {   // dropped: a body contact's id is kept at its lane (it leaves the soft solve once it separates; a
            const uint32_t id = tape_get_u(imp, kImpId + nfired + g);   // floor contact leaves through its object's leave bit)
            if (!(id >> 31)) {
              const int dl = static_cast<int>(tape_get_u(slane, nfired + g));
              tape_put_u(scr, kScrDropId + dl, id & ~(1u << 30));
              dropped_ever |= 1u << dl;
            }
            continue;
          }
          const int src = nfired + g, dst = nfired + nk;
          gmk |= 1u << tape_get_u(slane, src);
          if (nk != g) {   // compact the kept slots to the front (dst < src: forward is safe)
            for (int d = 0; d < 3; ++d)
              for (int i = 0; i < NVF; ++i) {
                J[(3 * nk + d) * NVF + i] = J[(3 * g + d) * NVF + i];
                X[(3 * nk + d) * NVF + i] = X[(3 * g + d) * NVF + i];
              }
            for (int d = 0; d < 3; ++d) b[3 * nk + d] = b[3 * g + d];
            scr[kScrE + nk] = scr[kScrE + g];
            scr[kScrM + nk] = scr[kScrM + g];
            taus[dst] = taus[src];
            tape_put_u(slane, dst, tape_get_u(slane, src));
            tape_put_u(imp, kImpId + dst, tape_get_u(imp, kImpId + src));
          }
          ++nk;
        }
        for (int g = nk; g < nf; ++g) tape_put_u(imp, kImpId + nfired + g, 0u);   // the dropped contacts are not in the record
        nf = nk;
        gm = gmk;
        n3 = 3 * nf;
        for (int r = 0; r < n3; ++r) {   // A for the kept contacts (b's rows were moved with them)
          const T* Jr = J + r * NVF;
          for (int c = 0; c < n3; ++c) {
            T a = T(0);
            for (int i = 0; i < NVF; ++i) a += Jr[i] * X[c * NVF + i];
            A[r * n3 + c] = a;
          }
        }
      }
#endif
      // the exact Coulomb impact by projected Gauss-Seidel (law14.h coulomb_impulse); sweeps until one changes p by at most tol max(1,
      // max |p|): 1e-13 in double, 1e-6 in float (or X14_IMPACT_TOL when set)
#if defined(D16_X14_IMPACT_TOL)
      const T tol = T(O::kImpactTol);
#else
      const T tol = T(sizeof(T) >= 8 ? 1e-13 : 1e-6);
#endif
      for (int r = 0; r < n3; ++r) p[r] = T(0);
      int conv = 0, it = 0;
      for (; it < O::kImpactSweeps && !conv; ++it) {
        T dmax = T(0);
        for (int g = 0; g < nf; ++g) {
          const int s3 = 3 * g;
          const T o0 = p[s3], o1 = p[s3 + 1], o2 = p[s3 + 2];
          T r0 = T(0);
          for (int j = 0; j < n3; ++j) r0 += A[s3 * n3 + j] * p[j];
          const T pn0 = p[s3] - (r0 + b[s3]) / A[s3 * n3 + s3];
          const T pn = pn0 > T(0) ? pn0 : T(0);
          p[s3] = pn;
          T r1 = T(0), r2 = T(0);
          for (int j = 0; j < n3; ++j) { r1 += A[(s3 + 1) * n3 + j] * p[j]; r2 += A[(s3 + 2) * n3 + j] * p[j]; }
          r1 += b[s3 + 1]; r2 += b[s3 + 2];
          const T a11 = A[(s3 + 1) * n3 + s3 + 1], a12 = A[(s3 + 1) * n3 + s3 + 2], a21 = A[(s3 + 2) * n3 + s3 + 1], a22 = A[(s3 + 2) * n3 + s3 + 2];
          const T det = a11 * a22 - a12 * a21;
          T t1 = p[s3 + 1] - (a22 * r1 - a12 * r2) / det, t2 = p[s3 + 2] - (a11 * r2 - a21 * r1) / det;
          const T nt = sqrt(t1 * t1 + t2 * t2), mu = scr[kScrM + g];
          if (nt > mu * pn) { const T sc = mu * pn / nt; t1 *= sc; t2 *= sc; }
          p[s3 + 1] = t1; p[s3 + 2] = t2;
          dmax = fmax(dmax, fmax(fabs(p[s3] - o0), fmax(fabs(p[s3 + 1] - o1), fabs(p[s3 + 2] - o2))));
        }
        T pmax = T(0);
        for (int r = 0; r < n3; ++r) pmax = fmax(pmax, fabs(p[r]));
        conv = dmax <= tol * fmax(T(1), pmax);
      }
#if defined(D16_X14_IMPACT_SWEEPS)   // (development only: the impulses' sweeps summed; no build of the package sets it)
      tape_put_u(imp, kOhImpW + 1, tape_get_u(imp, kOhImpW + 1) + static_cast<uint32_t>(it));
#endif
      if (conv) {
        for (int r = 0; r < n3; ++r) imp[kImpP + 3 * nfired + r] = p[r];
        tape_put_u(imp, 0, static_cast<uint32_t>(nfired + nf));
        tape_put_u(imp, 1, 1u);
        tape_put_u(imp, kOhImpW, tape_get_u(imp, kOhImpW) | (1u << nfired));   // the round starts at this slot
        if (st.cf != nullptr) {   // the contact output: each fired body contact's impulse on its object (the object's columns of J' p)
          T* cf = st.cf + static_cast<size_t>(w) * KO * MD::NB * kCfW;
          for (int g = 0; g < nf; ++g) {
            const uint32_t id = tape_get_u(imp, kImpId + nfired + g);
            if (id >> 31) continue;   // a floor contact
            const int k = static_cast<int>((id >> 28) & 3u), bb = G14O(GBody, static_cast<int>(id & 0xFFFFu));
            T* e = cf + (k * MD::NB + bb) * kCfW;
            for (int i = 0; i < 3; ++i) {
              T a = T(0);
              for (int d = 0; d < 3; ++d) a += J[(3 * g + d) * NVF + NVB + 6 * k + i] * p[3 * g + d];
              e[i] += a;
            }
            e[5] += p[3 * g];
          }
        }
        seg[nseg] = first ? ev : -ev;   // this round's segment, at its velocity (hist[round])
        tl[0] = T(0) - tau_ev;
        tape_put_u(tl, 1, static_cast<uint32_t>(nseg + 1));
      } else {
        tape_put_u(imp, 0, 0u);
        tape_put_u(imp, 1, 2u);   // sweeps ran out: k_objstep holds every object of this world with the body
      }
    }
#if defined(D16_X14_IMPACT_MERGE_TOL)
    nf = __shfl_sync(kAll, nf, 0);   // the contacts kept (lane 0 dropped the dependent ones)
    gm = __shfl_sync(kAll, gm, 0);
    n3 = 3 * nf;
    const bool body_kept = __any_sync(kAll, ((gm >> lane) & 1u) && isb);
#else
    const bool body_kept = body_in;
#endif
    __syncwarp();
    if (tape_get_u(imp, 1) != 1u) {   // sweeps ran out: no converged impulse; the world is held and flagged
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
      *imp_cap = true;
#endif
      *ovf = true;
      return 0u;
    }
    for (int i = lane; i < NVF; i += 32) {   // dv = X' p: into the round's velocity, the record's summed dv and dq (dv tau)
      T dv = T(0);
      for (int r = 0; r < n3; ++r) dv += X[r * NVF + i] * p[r];
      vel[i] += dv;
      dq[i] += tau_ev * dv;
      if (i < NVB) imp[2 + 7 * KO + i] += dv;
      else imp[3 + 7 * ((i - NVB) / 6) + (i - NVB) % 6] += dv;
    }
    __syncwarp();
#if defined(D16_X14_IMPACT_MERGE_TOL)
    fired_ever |= gm_grp;   // (the kept ones fire; the dropped ones only leave: law14.h impact_phase's fired_ever)
#else
    fired_ever |= gm;
#endif
    nfired += nf;
    any_body = any_body || body_kept;
    any_tau = any_tau || tau_ev != T(0);
  }
  if (nfired == 0) return 0u;
  // a contact that fired and separates at the end leaves the soft solve; one still approaching stays (slower than its impact speed, or
  // closing at the cap)
  const unsigned leave = fired_ever & ~stay;
  if (lane == 0) {
    tape_put_u(imp, kOhImpW, tape_get_u(imp, kOhImpW) | (static_cast<uint32_t>(capped < 255 ? capped : 255) << 20));
    uint32_t sm = 0u;
    for (int g = 0; g < nfired; ++g) sm |= ((leave >> tape_get_u(slane, g)) & 1u) << g;
#if defined(D16_X14_IMPACT_MERGE_TOL)
    {   // the dropped body contacts that separate, for the restaging pass (compacted in place: the write index never passes the read one)
      int n = 0;
      for (int l = 0; l < NCO; ++l)
        if (((dropped_ever & leave) >> l) & 1u) tape_put_u(scr, kScrDropId + n++, tape_get_u(scr, kScrDropId + l));
      tape_put_u(scr, kScrDropN, static_cast<uint32_t>(n));
    }
#endif
    tape_put_u(tl, 2, sm);
    for (int k = 0; k < KO; ++k) tape_put_u(imp, 2 + 7 * k, (leave >> (NCO + k)) & 1u);
  }
  __syncwarp();
  *moved = any_body;
  *displaced = any_tau;
  return leave & (ns >= 32 ? 0xffffffffu : (1u << ns) - 1u);
}

// an object's velocity after the world's impact (the impact record's dv; v when nothing fired): its rows' and its integration's
template <class T> __device__ __forceinline__ void obj_vpost(const T* oh, const T* v, int k, T* vp) {
  const T* imp = oh + kOhImp;
  const bool fired = js::soft::tape_get_u(imp, 0) != 0u;
  for (int i = 0; i < 6; ++i) vp[i] = fired ? v[i] + imp[3 + 7 * k + i] : v[i];
}

#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
template <class T> __device__ __forceinline__ bool latch_bits_eq(T a, T b) {
  using U = typename js::soft::TapeWord<T>::U;
  U ua, ub;
#ifdef __CUDA_ARCH__
  ua = *reinterpret_cast<const U*>(&a);
  ub = *reinterpret_cast<const U*>(&b);
#else
  std::memcpy(&ua, &a, sizeof(U));
  std::memcpy(&ub, &b, sizeof(U));
#endif
  return ua == ub;
}

template <class T>
__device__ __forceinline__ T latch_state_word(const T* qpos, const T* qvel, const ObjState<T>& st, int w, int e) {
  if (e < MD::NQ) return qpos[e];
  e -= MD::NQ;
  if (e < MD::NV) return qvel[e];
  e -= MD::NV;
  if (e < KO * 7) return st.q[static_cast<size_t>(w) * KO * 7 + e];
  e -= KO * 7;
  return st.v[static_cast<size_t>(w) * KO * 6 + e];
}
#endif

// the object pass of k_pre14: COLLIDE, the impact phase (obj_impact) and the object contacts' and coupled floors' rows. displaced
// (out): the impact phase's positions move onto the event-driven path (kpre14_obj's G1). restage: the pass again at the corrected
// positions, after kernel P and the body's contacts ran there (G1): no impact phase (its record and the scratch's dq are the first
// pass's), the fired contacts that separate (the scratch's slots, matched by object, geom and slot) leave the soft solve
template <class T>
__device__ void l2obj_world(Shared14<T>& s, const T* __restrict__ V, T* rec, int* nefc_out, int w, const ObjTab& tab, const ObjState<T>& st,
                            int lane, bool* displaced, bool restage
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
                            , const T* __restrict__ qpos, const T* __restrict__ qvel
#endif
                            ) {
  using namespace js::soft;
  const l2x14::L2S<T>& g = *reinterpret_cast<const l2x14::L2S<T>*>(&s.a);   // the geom poses l2x14_world left
  T* oh = st.oh + static_cast<size_t>(w) * kOhBlock;
  const int ncon_b = static_cast<int>(tape_get_u(rec, HL.counts)), nefc_b = static_cast<int>(tape_get_u(rec, HL.counts + 1));
  bool ovf = tape_get_u(rec, HL.counts + 3) != 0u;
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
  // if this world already hit the impact cap and its (qpos, qvel, oq, ov, active) is unchanged (not yet reset), stay held and flagged
  // without re-running the capped impact solve on later substeps or control steps
  T* lat = oh + kLatchOff;
  unsigned amask = 0u;
  for (int k = 0; k < KO; ++k) amask |= st.active[w * KO + k] ? (1u << k) : 0u;
  if (!restage && tape_get_u(lat, 0) == 1u) {
    bool eq = tape_get_u(lat, 1) == amask;
    for (int e = lane; eq && e < kLatchStateW; e += 32)
      eq = latch_bits_eq(lat[2 + e], latch_state_word(qpos, qvel, st, w, e));
    if (__all_sync(0xffffffffu, eq)) {
      T* imp = oh + kOhImp;
      for (int e = lane; e < kOhImpW; e += 32) imp[e] = T(0);
      __syncwarp();
      if (lane == 0) {
        tape_put_u(imp, 1, 2u);   // k_objstep holds every object of this world with the body
        st.coupled[w] = 0;
        tape_put_u(oh, kOhCounts, 0u); tape_put_u(oh, kOhCounts + 1, 0u); tape_put_u(oh, kOhCounts + 2, 0u);
        tape_put_u(rec, HL.counts + 3, 3u);   // overflow (world held) + kFlagImpactCap
      }
      __syncwarp();
      return;
    }
    __syncwarp();
    if (lane == 0) tape_put_u(lat, 0, 0u);   // state changed (reset): clear latch and solve normally
    __syncwarp();
  }
#endif
  // COLLIDE, object by object; the contacts' (geom, slot, dist, pos, normal, tangent) staged in the object block's contact words
  // (overwritten below by their final fields, lane c reading only its own)
  int nco = 0;
  unsigned mask = 0u, inside = 0u;   // inside: the objects whose centre lies inside a body ellipsoid (collide14's refusal, -1)
  for (int k = 0; k < KO; ++k) {
    if (!st.active[w * KO + k]) continue;
    const O::Params o = O::body_params(O::unpack(tab.pk + k * kPk));   // (its body pairs')
    const T* q = st.q + (static_cast<size_t>(w) * KO + k) * 7;
    const int g0 = __ldg(tab.goff + k), g1 = __ldg(tab.goff + k + 1);
    for (int r0 = g0; r0 < g1; r0 += 32) {
      const int i = r0 + lane;
      PreContact<T> pc[4];
      int nk = 0, gi = -1;
      bool refused = false;
      if (i < g1) {
        gi = __ldg(tab.geoms + i);
        GeomPose<T> G1, G2;
        G1.p = V3<T>{q[0], q[1], q[2]};
        for (int m = 0; m < 9; ++m) G1.R[m] = T(m % 4 == 0 ? 1 : 0);
#if L2_GP_STORED
        G2.p = V3<T>{g.gp[gi][0], g.gp[gi][1], g.gp[gi][2]};
        for (int m = 0; m < 9; ++m) G2.R[m] = g.gp[gi][3 + m];
#else   // the larger capacity's scratch holds no geom poses: formed from the body's as COLLIDE forms them (l2_geom_pose, bitwise)
        T gpv[12];
        l2x14::l2_geom_pose<T>(s, V, G14O(GBody, gi), gi, gpv);
        G2.p = V3<T>{gpv[0], gpv[1], gpv[2]};
        for (int m = 0; m < 9; ++m) G2.R[m] = gpv[3 + m];
#endif
        const T sz1[3] = {T(o.radius), T(0), T(0)};
        const T sz2[3] = {__ldg(V + MD::O_GEOM + 15 * gi), __ldg(V + MD::O_GEOM + 15 * gi + 1), __ldg(V + MD::O_GEOM + 15 * gi + 2)};
        PreContact<T> all[4];
        const int n = x14::collide14<T, T>(all, T(o.margin), 2 /* mjGEOM_SPHERE */, G1, sz1, G14O(GType, gi), G2, sz2);
        refused = n < 0;
        for (int m = 0; m < n; ++m)
          if (all[m].dist < T(o.margin)) pc[nk++] = all[m];
      }
      if (__any_sync(0xffffffffu, refused)) inside |= 1u << k;
      int tot;
      const int off = l2x14::warp_excl(nk, lane, &tot);
      for (int m = 0; m < nk; ++m) {
        const int c = nco + off + m;
        if (c >= NCO) continue;
        T* cw = oh + kOhCon + c * kOhConW;   // staging: dist, pos, normal, tangent, slot
        cw[2] = pc[m].dist; cw[3] = pc[m].pos.x; cw[4] = pc[m].pos.y; cw[5] = pc[m].pos.z;
        cw[6] = pc[m].normal.x; cw[7] = pc[m].normal.y; cw[8] = pc[m].normal.z;
        cw[9] = pc[m].tangent.x; cw[10] = pc[m].tangent.y; cw[11] = pc[m].tangent.z;
        tape_put_u(cw, 12, static_cast<uint32_t>(pc[m].slot));
        tape_put_u(cw, 0, static_cast<uint32_t>(gi));
        tape_put_u(cw, 1, static_cast<uint32_t>(k));
      }
      if (tot > 0) mask |= 1u << k;
      nco += tot;
    }
  }
  __syncwarp();   // the staged words other lanes wrote
  if (inside || nco > NCO) {   // a centre inside a body ellipsoid, or more than NCO object-body contacts: the world overflows, held and
    // flagged as past the capacity, and the objects inside and those touching the body are held with it (marked coupled, so k_objstep
    // leaves them to kpost14_obj, whose overflow path keeps their state). No impact phase runs: its record is cleared, as obj_impact
    // clears it (a previous substep's would be replayed by k_objstep for the other objects and copied into the taped record)
    T* imp = oh + kOhImp;
    for (int e = lane; e < kOhImpW + 2 && !restage; e += 32) imp[e] = T(0);   // (the restaging keeps the first pass's record)
    if (lane == 0) {
      st.coupled[w] = static_cast<int>(inside | mask);
      tape_put_u(oh, kOhCounts, 0u); tape_put_u(oh, kOhCounts + 1, 0u); tape_put_u(oh, kOhCounts + 2, 0u);
      tape_put_u(rec, HL.counts + 3, 1u);
    }
    __syncwarp();   // the words written above, before the taped forward copies the block on every lane (obj_record_inputs)
    return;
  }
  // the impact phase (obj_impact); the fired contacts leave the staged list (each kept one's 13 staged words to its place), and the
  // coupled mask is that of the kept ones
  bool moved = false, disp = false;
  unsigned fired = 0u;
  if (restage) {   // the first pass's fired contacts that separate (its moved: kImpBody in the coupled word it wrote)
    moved = (st.coupled[w] & static_cast<int>(kImpBody)) != 0;
    const int ns = nco < NCO ? nco : NCO;
    const T* imp = oh + kOhImp;
    const int nfd = static_cast<int>(tape_get_u(imp, 0));
    const uint32_t sm = tape_get_u(oh + kOhWords + kScrTl, 2);
    bool out = false;
    if (lane < ns) {
      const T* cw = oh + kOhCon + lane * kOhConW;
      const uint32_t gi = tape_get_u(cw, 0), kk = tape_get_u(cw, 1), sl = tape_get_u(cw, 12);
      for (int f = 0; f < nfd; ++f) {
        const uint32_t id = tape_get_u(imp, kImpId + f);
        out = out || (((sm >> f) & 1u) && !(id >> 31) && (id & 0xFFFFu) == gi && ((id >> 16) & 0xFFFu) == sl && ((id >> 28) & 3u) == kk);
      }
#if defined(D16_X14_IMPACT_MERGE_TOL)
      const T* scr = oh + kOhWords;   // the separating body contacts the merge rule dropped (body contacts only)
      for (int f = 0, nd = static_cast<int>(tape_get_u(scr, kScrDropN)); f < nd; ++f) {
        const uint32_t id = tape_get_u(scr, kScrDropId + f);
        out = out || ((id & 0xFFFFu) == gi && ((id >> 16) & 0xFFFu) == sl && ((id >> 28) & 3u) == kk);
      }
#endif
    }
    fired = __ballot_sync(0xffffffffu, out);
  } else {
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
  bool imp_cap = false;
  fired = obj_impact<T>(s, V, rec, oh, w, tab, st, nco < NCO ? nco : NCO, &ovf, &imp_cap, &moved, &disp, lane);
  if (imp_cap) {
    for (int e = lane; e < kLatchStateW; e += 32)
      lat[2 + e] = latch_state_word(qpos, qvel, st, w, e);
    __syncwarp();
    if (lane == 0) {
      tape_put_u(lat, 1, amask);
      tape_put_u(lat, 0, 1u);
      st.coupled[w] = 0;
      tape_put_u(oh, kOhCounts, 0u); tape_put_u(oh, kOhCounts + 1, 0u); tape_put_u(oh, kOhCounts + 2, 0u);
      tape_put_u(rec, HL.counts + 3, 3u);
    }
    __syncwarp();
    return;
  }
#else
  fired = obj_impact<T>(s, V, rec, oh, w, tab, st, nco < NCO ? nco : NCO, &ovf, &moved, &disp, lane);
#endif
  }
  if (displaced) *displaced = disp;
  if (fired) {
    const int ns = nco < NCO ? nco : NCO;
    T wv[13];
    int kk = -1;
    const bool keep = lane < ns && !((fired >> lane) & 1u);
    if (lane < ns) {
      for (int j = 0; j < 13; ++j) wv[j] = oh[kOhCon + lane * kOhConW + j];
      kk = static_cast<int>(tape_get_u(oh + kOhCon + lane * kOhConW, 1));
    }
    __syncwarp();
    if (keep) {
      const int dst = __popc(~fired & ((1u << lane) - 1u));
      for (int j = 0; j < 13; ++j) oh[kOhCon + dst * kOhConW + j] = wv[j];
    }
    nco = ns - __popc(fired);
    mask = 0u;
    for (int k = 0; k < KO; ++k) mask |= __any_sync(0xffffffffu, keep && kk == k) ? 1u << k : 0u;
    __syncwarp();
  }
  if (nco == 0) {   // no object-body contact: the hand as l2x14_world wrote it (the stage-2 path); a moved body: kpost14_obj's
    if (lane == 0) {
      st.coupled[w] = moved ? static_cast<int>(kImpBody) : 0;
      tape_put_u(oh, kOhCounts, 0u); tape_put_u(oh, kOhCounts + 1, 0u); tape_put_u(oh, kOhCounts + 2, 0u);
      if (ovf) tape_put_u(rec, HL.counts + 3, 1u);
    }
    __syncwarp();   // lane 0's words, before the taped forward copies the block on every lane (obj_record_inputs)
    return;
  }
  ovf = ovf || nco > NCO;
  const int nc_o = nco < NCO ? nco : NCO;
  // rows: each object contact's (1, 4 pyramidal, 3 elliptic), from the body's last row; hand contacts: one each, three for an
  // elliptic one (the normal and the two tangents as one-row contacts, so the hand's row code takes them unchanged)
  int row0 = 0, nr = 0, hc0 = 0, nhc = 0, hn0 = 0;   // (hn0: this lane's hand contacts)
  {
    uint32_t kk = 0u;
    if (lane < nc_o) kk = tape_get_u(oh + kOhCon + lane * kOhConW, 1);
    const O::Params o = O::body_params(O::unpack(tab.pk + (lane < nc_o ? static_cast<int>(kk) : 0) * kPk));
    const bool ell = lane < nc_o && o.condim != 1 && o.cone == 1;
    nr = lane < nc_o ? (o.condim == 1 ? 1 : (ell ? 3 : 4)) : 0;
    int tot;
    row0 = nefc_b + l2x14::warp_excl(nr, lane, &tot);
    nr = tot;
    hn0 = lane < nc_o ? (ell ? 3 : 1) : 0;
    hc0 = ncon_b + l2x14::warp_excl(hn0, lane, &tot);
    nhc = tot;
  }
  const int nefc_c = nefc_b + nr;   // the rows through the object contacts
  // CONTACT, a lane per object contact: support, CONJ, CONDOF, meta, the rows, and the object block's fields
  bool supp_ovf = false;
  if (lane < nc_o) {
    const int c = lane, hc = hc0;
    T* cw = oh + kOhCon + c * kOhConW;
    const int gi = static_cast<int>(tape_get_u(cw, 0)), k = static_cast<int>(tape_get_u(cw, 1)), slot = static_cast<int>(tape_get_u(cw, 12));
    const T dist = cw[2];
    const T p[3] = {cw[3], cw[4], cw[5]};
    T fr[9];
    {
      V3<T> F3[3];
      make_frame(V3<T>{cw[6], cw[7], cw[8]}, V3<T>{cw[9], cw[10], cw[11]}, F3);
      for (int m = 0; m < 3; ++m) { fr[3 * m] = F3[m].x; fr[3 * m + 1] = F3[m].y; fr[3 * m + 2] = F3[m].z; }
    }
    const O::Params o = O::body_params(O::unpack(tab.pk + k * kPk));   // (its body pairs')
    const T* q = st.q + (static_cast<size_t>(w) * KO + k) * 7;
    T v[6];   // its rows take its velocity after the impact (obj_vpost)
    obj_vpost<T>(oh, st.v + (static_cast<size_t>(w) * KO + k) * 6, k, v);
    const int b2 = G14O(GBody, gi);
    int dofs[KD];
    T Jb[3][KD];
    const bool ell = o.condim != 1 && o.cone == 1;
    const int hlast = hc + (ell ? 2 : 0);   // its last hand contact
    const int nd = hlast < NC ? obj_support<T>(s, V, b2, p, fr, dofs, Jb) : 0;
    supp_ovf = nd < 0;
    T Jo[3][6], Jco[3][6];
    obj_point_jac<T>(q, p, Jo);
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < 6; ++i) Jco[d][i] = -(fr[3 * d] * Jo[0][i] + fr[3 * d + 1] * Jo[1][i] + fr[3 * d + 2] * Jo[2][i]);
    T vel[3] = {T(0), T(0), T(0)};
    for (int m = 0; m < 3; ++m) {
      for (int sl = 0; sl < nd; ++sl) vel[m] += Jb[m][sl] * s.qvel[dofs[sl]];
      for (int i = 0; i < 6; ++i) vel[m] += Jco[m][i] * v[i];
    }
    if (nd < 0 || hlast >= NC) {
      // past the hand's contacts or KD support slots: the world overflows (held, flagged); nothing written for this contact
    } else {
      uint32_t dw[KD / 4];
      for (int x = 0; x < KD / 4; ++x) dw[x] = 0xFFFFFFFFu;
      for (int sl = 0; sl < nd; ++sl) dw[sl / 4] = (dw[sl / 4] & ~(0xFFu << (8 * (sl % 4)))) | (static_cast<uint32_t>(dofs[sl]) << (8 * (sl % 4)));
      const double mu = o.mu > 1e-5 ? o.mu : 1e-5;   // mjMINMU
      for (int e = 0; e < (ell ? 3 : 1); ++e) {   // an elliptic contact's entries: frame row e as each one's row 0, condim 1
        const int he = hc + e;
        for (int m = 0; m < 3; ++m)
          for (int sl = 0; sl < KD; ++sl) rec[HL.conJ + (he * 3 + m) * KD + sl] = sl < nd ? (ell ? (m == 0 ? Jb[e][sl] : T(0)) : Jb[m][sl]) : T(0);
        for (int x = 0; x < KD / 4; ++x) tape_put_u(rec, HL.condof + he * (KD / 4) + x, dw[x]);
        tape_put_u(rec, HL.conmeta + he, hand_conmeta(kPairBase - k, slot, ell ? 1 : o.condim, row0 + e, nd));
        rec[HL.conmu + he] = T(mu);
      }
      const double tran = static_cast<double>(__ldg(V + MD::O_BIW + 2 * b2)) + 1.0 / o.mass;
      const SolParam sp = sol_param(o.solref, o.solimp, o.h);
      const KB kb = stiffness_damping(sp, false);
      const double margin = o.margin - o.gap;   // includemargin
      const T imp = impedance(sp.imp, dist, margin);
      if (ell) {   // law14.h coupling_rows' elliptic branch: diagA tran each, MuJoCo's R, the friction rows' solreffriction
        const double* ref = (o.solreffriction[0] != 0.0 || o.solreffriction[1] != 0.0) ? o.solreffriction : o.solref;
        const KB kf = stiffness_damping(sol_param(ref, o.solimp, o.h), true);
        T R[3];
        for (int m = 0; m < 3; ++m) R[m] = regularizer(imp, tran);
        R[1] = R[0] / T(MD::IMPRATIO > kMinVal ? MD::IMPRATIO : kMinVal);
        cw[23] = T(mu) * sqrt(R[1] / R[0]);   // the regularized cone's mu (written before the final fields below; [23] is not staging)
        R[2] = R[1] * T(mu) * T(mu) / (T(mu) * T(mu));
        for (int m = 0; m < 3; ++m) {
          const int r = row0 + m;
          if (r >= NR) continue;
          rec[HL.aref + r] = reference_accel(m == 0 ? kb : kf, imp, vel[m], dist, margin);
          rec[HL.efcD + r] = T(1) / R[m];
          tape_put_u(rec, HL.rowmeta + r, hand_rowmeta(kHandRowFrictionless, hc + m, 0, false));
        }
      } else if (o.condim == 1) {
        if (row0 < NR) {
          rec[HL.aref + row0] = reference_accel(kb, imp, vel[0], dist, margin);
          rec[HL.efcD + row0] = T(1) / regularizer(imp, tran);
          tape_put_u(rec, HL.rowmeta + row0, hand_rowmeta(kHandRowFrictionless, hc, 0, false));
        }
      } else {
        const T R0 = regularizer(imp, tran + mu * mu * tran);
        const T Dpy = T(1) / pyramid_regularizer(R0, mu, MD::IMPRATIO);
        int j = 0;
        for (int m = 1; m < 3; ++m)
          for (int sg = 0; sg < 2; ++sg, ++j) {
            const int r = row0 + j;
            if (r >= NR) continue;
            const T vv = vel[0] + T(sg == 0 ? mu : -mu) * vel[m];
            rec[HL.aref + r] = reference_accel(kb, imp, vv, dist, margin);
            rec[HL.efcD + r] = Dpy;
            tape_put_u(rec, HL.rowmeta + r, hand_rowmeta(kHandRowPyramidal, hc, j, false));
          }
      }
    }
    // the object block's final fields (this lane's own words)
    tape_put_u(cw, 0, static_cast<uint32_t>(hc));
    tape_put_u(cw, 1, static_cast<uint32_t>(k));
    for (int d = 0; d < 3; ++d)
      for (int i = 0; i < 6; ++i) cw[2 + 6 * d + i] = Jco[d][i];
    tape_put_u(cw, 20, static_cast<uint32_t>(gi));
    tape_put_u(cw, 21, static_cast<uint32_t>(slot));
    tape_put_u(cw, 22, ell ? 1u : 0u);
    if (!ell) cw[23] = T(0);
  }
  const bool bad = __any_sync(0xffffffffu, lane < nc_o && (supp_ovf || hc0 + hn0 > NC));
  // the coupled objects' floor rows (obj14 floor_rows), object by object, after the object contacts' rows; lane 0 writes them
  int nfr = 0;
  if (lane == 0) {
    for (int k = 0; k < KO; ++k) {
      if (!((mask >> k) & 1u)) continue;
      const O::Params o = O::unpack(tab.pk + k * kPk);
      const T* q = st.q + (static_cast<size_t>(w) * KO + k) * 7;
      T v[6];
      obj_vpost<T>(oh, st.v + (static_cast<size_t>(w) * KO + k) * 6, k, v);
      O::Rows<T> rows;
      if (tape_get_u(oh + kOhImp, 2 + 7 * k) != 0u) rows.n = 0;   // its floor contact fired: no floor rows this substep
      else O::floor_rows<T>(o, q, v, rows);
      for (int r = 0; r < rows.n; ++r, ++nfr) {
        const int row = nefc_c + nfr;
        T* fw = oh + kOhFr + nfr * kOhFrW;
        tape_put_u(fw, 0, static_cast<uint32_t>(k));
        tape_put_u(fw, 1, static_cast<uint32_t>(row));
        for (int i = 0; i < 6; ++i) fw[2 + i] = rows.J[r][i];
        fw[8] = rows.cone ? rows.cmu : T(0);   // an elliptic floor pair: its cone's mu on each of its three rows
        tape_put_u(fw, 9, 0u);
        if (row < NR) {
          rec[HL.aref + row] = rows.aref[r];
          rec[HL.efcD + row] = rows.D[r];
          tape_put_u(rec, HL.rowmeta + row, 0u);   // (type 0: an object's own row, not the hand's)
        }
      }
    }
  }
  nfr = __shfl_sync(0xffffffffu, nfr, 0);
  const int nall = nefc_c + nfr;
  ovf = ovf || bad || nall > NR || ncon_b + nhc > NC;
  if (lane == 0) {
    tape_put_u(oh, kOhCounts, mask);
    tape_put_u(oh, kOhCounts + 1, static_cast<uint32_t>(nc_o));
    tape_put_u(oh, kOhCounts + 2, static_cast<uint32_t>(nfr));
    tape_put_u(oh, kOhCounts + 3, static_cast<uint32_t>(nefc_c));
    const int ncw = ncon_b + nhc < NC ? ncon_b + nhc : NC, nrw = nall < NR ? nall : NR;
    tape_put_u(rec, HL.counts, static_cast<uint32_t>(ncw));
    tape_put_u(rec, HL.counts + 1, static_cast<uint32_t>(nrw));
    tape_put_u(rec, HL.counts + 3, ovf ? 1u : 0u);
    if (nefc_out) *nefc_out = nrw;
    st.coupled[w] = static_cast<int>(mask | (moved ? kImpBody : 0u));
  }
  __syncwarp();
}

// the taped forward: every object's input state and the substep's object block into the record's object block (k_pre14's part; the
// coupled solve's part is ObjSolve::tape's). rec: this world's record at its object block
template <class T> __device__ void obj_record_inputs(T* rec, int w, const ObjState<T>& st, int lane) {
  for (int e = lane; e < KO * kRecInW; e += 32) {
    const int k = e / kRecInW, i = e % kRecInW;
    const size_t o = static_cast<size_t>(w) * KO + k;
    rec[kRecIn + e] = i < 7 ? st.q[o * 7 + i] : (i < 13 ? st.v[o * 6 + i - 7] : st.warm[o * 6 + i - 13]);
  }
  const T* oh = st.oh + static_cast<size_t>(w) * kOhBlock;
  for (int e = lane; e < kOhWords; e += 32) rec[kRecOh + e] = oh[e];
  __syncwarp();
  if (lane == 0) {   // the objects' active mask (bit k), in the copy's counts word 4 (the adjoint: an inactive object's substep is the identity)
    unsigned am = 0u;
    for (int k = 0; k < KO; ++k) am |= st.active[w * KO + k] ? 1u << k : 0u;
    js::soft::tape_put_u(rec + kRecOh, kOhCounts + 4, am);
  }
  __syncwarp();
}

// ---------------------------------------------------------------------------------------------------------------------------
// the coupled k_post's object policy
template <class T, int NV> struct ObjShared {
  static constexpr int kVecs = 12;
  T v[kVecs][KO * 6];
  T L[KO][36];        // L_oo (row-major lower, obj14 chol_factor's storage)
  T W[KO][NV][6];     // H_bo, then W = H_bo L_oo^-T
  T Jco[NCO][3][6];
  T Jfr[NFR][6];
  T q[KO][7];
  int con_hc[NCO], con_slot[NCO], fr_row[NFR], fr_slot[NFR], slot_obj[KO];
  int nslot, nco, nfr;
  // the elliptic contacts (newton.h's cones): an object contact (kind 0, index its contact) or a coupled object's floor (kind 1, index
  // its first floor row); their three rows from row0; mu (the regularized cone's), fric; zone 0 top (satisfied), 1 bottom (quadratic),
  // 2 the cone zone with Hc; cq: the line search's quadratic (newton.h prepare's nine)
  T cone_mu[NCONE], cone_fric[NCONE], Hc[NCONE][9], cq[NCONE][9];
  int cone_row0[NCONE], cone_kind[NCONE], cone_idx[NCONE], cone_zone[NCONE], con_cone[NCO], ncone;
  T cg[NCO][3];   // the contact output only (ObjState::cf): each object contact's frame forces at the last gradient (the final iterate)
};

template <class T, int NV, int NR> struct ObjSolve {
  static constexpr bool kOn = true;
  enum { kQacc = 0, kMa, kGrad, kMgrad, kSearch, kMv, kQfrc, kY, kMd, kQsm, kQa0, kWarm };
  ObjShared<T, NV>& o;
  const T* rec;      // the world's hand
  const ObjState<T>* st;
  int w;
  T h;

  // the coupled objects' state and constants into shared memory (before the solve)
  __device__ void load(const ObjTab& tab, int lane) {
    using js::soft::tape_get_u;
    const T* oh = st->oh + static_cast<size_t>(w) * kOhBlock;
    const unsigned mask = tape_get_u(oh, kOhCounts);
    if (lane == 0) {
      int ns = 0;
      for (int k = 0; k < KO; ++k)
        if ((mask >> k) & 1u) o.slot_obj[ns++] = k;
      o.nslot = ns;
      o.nco = static_cast<int>(tape_get_u(oh, kOhCounts + 1));
      o.nfr = static_cast<int>(tape_get_u(oh, kOhCounts + 2));
    }
    __syncwarp();
    auto slot_of = [&](int k) { int sl = 0; for (int i = 0; i < o.nslot; ++i) if (o.slot_obj[i] == k) sl = i; return sl; };
    if (lane < o.nslot) {
      const int k = o.slot_obj[lane];
      const O::Params p = O::unpack(tab.pk + k * kPk);
      const T* q = st->q + (static_cast<size_t>(w) * KO + k) * 7;
      const T* vv = st->v + (static_cast<size_t>(w) * KO + k) * 6;
      const T* wm = st->warm + (static_cast<size_t>(w) * KO + k) * 6;
      T acc[6], qf[6], vl[6];
      for (int i = 0; i < 6; ++i) vl[i] = vv[i];
      O::smooth<T>(p, q, vl, acc, qf);
      for (int i = 0; i < 7; ++i) o.q[lane][i] = q[i];
      for (int i = 0; i < 6; ++i) {
        const int e = 6 * lane + i;
        o.v[kMd][e] = T(i < 3 ? p.mass : p.inertia[i - 3]);
        o.v[kQsm][e] = qf[i]; o.v[kQa0][e] = acc[i]; o.v[kWarm][e] = wm[i];
        o.v[kQfrc][e] = T(0);
      }
    }
    if (lane < o.nco) {
      const T* cw = oh + kOhCon + lane * kOhConW;
      o.con_hc[lane] = static_cast<int>(tape_get_u(cw, 0));
      o.con_slot[lane] = slot_of(static_cast<int>(tape_get_u(cw, 1)));
      for (int d = 0; d < 3; ++d)
        for (int i = 0; i < 6; ++i) o.Jco[lane][d][i] = cw[2 + 6 * d + i];
    }
    if (lane < o.nfr) {
      const T* fw = oh + kOhFr + lane * kOhFrW;
      o.fr_slot[lane] = slot_of(static_cast<int>(tape_get_u(fw, 0)));
      o.fr_row[lane] = static_cast<int>(tape_get_u(fw, 1));
      for (int i = 0; i < 6; ++i) o.Jfr[lane][i] = fw[2 + i];
    }
    __syncwarp();
    if (lane == 0) {   // the elliptic contacts, in order: the object contacts', then the coupled objects' floors
      constexpr js::soft::HandLayout H = js::soft::hand_layout(NV, NC, l2x14::NR, KD);
      int nk = 0;
      for (int c = 0; c < o.nco; ++c) {
        const T* cw = oh + kOhCon + c * kOhConW;
        o.con_cone[c] = -1;
        if (tape_get_u(cw, 22) == 0u) continue;
        o.con_cone[c] = nk;
        o.cone_kind[nk] = 0; o.cone_idx[nk] = c; o.cone_zone[nk] = 0;
        o.cone_row0[nk] = js::soft::hand_con_row0(tape_get_u(rec, H.conmeta + o.con_hc[c]));
        o.cone_mu[nk] = cw[23]; o.cone_fric[nk] = rec[H.conmu + o.con_hc[c]];
        ++nk;
      }
      for (int r = 0; r < o.nfr; ++r) {
        const T* fw = oh + kOhFr + r * kOhFrW;
        if (!(fw[8] > T(0)) || (r > 0 && o.fr_slot[r - 1] == o.fr_slot[r])) continue;   // an elliptic floor: its first row
        const O::Params pp = O::unpack(tab.pk + o.slot_obj[o.fr_slot[r]] * kPk);
        o.cone_kind[nk] = 1; o.cone_idx[nk] = r; o.cone_zone[nk] = 0;
        o.cone_row0[nk] = o.fr_row[r];
        o.cone_mu[nk] = fw[8]; o.cone_fric[nk] = T(pp.mu > 1e-5 ? pp.mu : 1e-5);
        ++nk;
      }
      o.ncone = nk;
    }
    __syncwarp();
  }
  __device__ __forceinline__ int n6() const { return 6 * o.nslot; }
  // a full warp's dot over the coupled entries
  __device__ T dot(int a, int b, int lane) const {
    T x = lane < n6() ? o.v[a][lane] * o.v[b][lane] : T(0);
    return js::soft::gpu::l3::warp_sum(x);
  }
  __device__ void copy(int dst, int src, int lane) { if (lane < n6()) o.v[dst][lane] = o.v[src][lane]; }
  __device__ void neg(int dst, int src, int lane) { if (lane < n6()) o.v[dst][lane] = -o.v[src][lane]; __syncwarp(); }
  __device__ void warm_start(int lane) {
    if (lane < n6()) {
      o.v[kQacc][lane] = o.v[kWarm][lane];
      o.v[kGrad][lane] = o.v[kQa0][lane];
      o.v[kMgrad][lane] = o.v[kQacc][lane] - o.v[kQa0][lane];
    }
  }
  __device__ T gauss_da(int lane) const { return lane < n6() ? T(0.5) * o.v[kMgrad][lane] * o.v[kMd][lane] * o.v[kMgrad][lane] : T(0); }
  __device__ T trace(int lane) const { return lane < n6() ? o.v[kMd][lane] : T(0); }
  __device__ void ma(int lane) { if (lane < n6()) o.v[kMa][lane] = o.v[kMd][lane] * o.v[kQacc][lane]; __syncwarp(); }
  __device__ void minv_grad(int lane) { if (lane < n6()) o.v[kMgrad][lane] = o.v[kGrad][lane] / o.v[kMd][lane]; __syncwarp(); }
  __device__ void mv_search(int lane) { if (lane < n6()) o.v[kMv][lane] = o.v[kMd][lane] * o.v[kSearch][lane]; __syncwarp(); }
  __device__ void search_terms(T& ss, T& g1, int lane) const {
    if (lane < n6()) {
      const T si = o.v[kSearch][lane];
      ss += si * si;
      g1 += si * (o.v[kMa][lane] - o.v[kQsm][lane]);
    }
  }
  __device__ void step(T alpha, int lane) {
    if (lane < n6()) { o.v[kQacc][lane] += alpha * o.v[kSearch][lane]; o.v[kMa][lane] += alpha * o.v[kMv][lane]; }
  }
  // out[r] += the object columns of row r times x (the object contacts' rows); out[r] = J_o x - sub[r] (the floor rows)
  __device__ void jv(int vec, const T* sub, T* out, int lane) {
    using namespace js::soft;
    constexpr js::soft::HandLayout H = js::soft::hand_layout(NV, NC, l2x14::NR, KD);   // (a local copy: device code reads no static member)
    if (lane < o.nco) {
      const int sl = o.con_slot[lane];
      const T* x = &o.v[vec][6 * sl];
      T d[3];
      for (int k = 0; k < 3; ++k) { d[k] = T(0); for (int i = 0; i < 6; ++i) d[k] += o.Jco[lane][k][i] * x[i]; }
      const uint32_t meta = tape_get_u(rec, H.conmeta + o.con_hc[lane]);
      const T mu = rec[H.conmu + o.con_hc[lane]];
      const int row0 = hand_con_row0(meta);
      if (o.con_cone[lane] >= 0)   // elliptic: its three rows are the frame's
        for (int k = 0; k < 3; ++k) out[row0 + k] += d[k];
      else if (hand_con_condim(meta) == 1) out[row0] += d[0];
      else
        for (int j = 0; j < 4; ++j) out[row0 + j] += d[0] + (j % 2 == 0 ? mu : -mu) * (j < 2 ? d[1] : d[2]);
    }
    if (lane < o.nfr) {
      const int r = o.fr_row[lane];
      const T* x = &o.v[vec][6 * o.fr_slot[lane]];
      T a = T(0);
      for (int i = 0; i < 6; ++i) a += o.Jfr[lane][i] * x[i];
      out[r] = sub ? a - sub[r] : a;
    }
    __syncwarp();
  }
  // the objects' constraint force J_o' f (f: the rows' forces), the gradient Ma - qfrc_smooth - J_o' f, Mgrad = grad
  __device__ void gradient(const T* f, int lane) {
    using namespace js::soft;
    constexpr js::soft::HandLayout H = js::soft::hand_layout(NV, NC, l2x14::NR, KD);   // (a local copy: device code reads no static member)
    if (lane < n6()) {
      const int sl = lane / 6, i = lane % 6;
      T acc = T(0);
      for (int c = 0; c < o.nco; ++c) {
        if (o.con_slot[c] != sl) continue;
        const uint32_t meta = tape_get_u(rec, H.conmeta + o.con_hc[c]);
        const T mu = rec[H.conmu + o.con_hc[c]];
        const int row0 = hand_con_row0(meta);
        T g0, g1 = T(0), g2 = T(0);
        if (o.con_cone[c] >= 0) { g0 = f[row0]; g1 = f[row0 + 1]; g2 = f[row0 + 2]; }   // elliptic: the frame's forces
        else if (hand_con_condim(meta) == 1) g0 = f[row0];
        else { g0 = f[row0] + f[row0 + 1] + f[row0 + 2] + f[row0 + 3]; g1 = mu * (f[row0] - f[row0 + 1]); g2 = mu * (f[row0 + 2] - f[row0 + 3]); }
        acc += o.Jco[c][0][i] * g0 + o.Jco[c][1][i] * g1 + o.Jco[c][2][i] * g2;
      }
      for (int r = 0; r < o.nfr; ++r)
        if (o.fr_slot[r] == sl) acc += o.Jfr[r][i] * f[o.fr_row[r]];
      o.v[kQfrc][lane] = acc;
      const T g = o.v[kMa][lane] - o.v[kQsm][lane] - acc;
      o.v[kGrad][lane] = g;
      o.v[kMgrad][lane] = g;
    }
    if (st->cf != nullptr && lane < o.nco) {   // the contact output: contact `lane`'s frame forces at these forces (the same three as above)
      const uint32_t meta = tape_get_u(rec, H.conmeta + o.con_hc[lane]);
      const T mu = rec[H.conmu + o.con_hc[lane]];
      const int row0 = hand_con_row0(meta);
      T* cg = o.cg[lane];
      if (o.con_cone[lane] >= 0) { cg[0] = f[row0]; cg[1] = f[row0 + 1]; cg[2] = f[row0 + 2]; }
      else if (hand_con_condim(meta) == 1) { cg[0] = f[row0]; cg[1] = T(0); cg[2] = T(0); }
      else {
        cg[0] = f[row0] + f[row0 + 1] + f[row0 + 2] + f[row0 + 3];
        cg[1] = mu * (f[row0] - f[row0 + 1]); cg[2] = mu * (f[row0 + 2] - f[row0 + 3]);
      }
    }
  }
  // the contact output (ObjState::cf) after the solve: each object contact's linear force on its object (its frame forces through the
  // object columns J_co), times h, into its (object, body) impulse, and its normal force times h into the substep's normal impulse.
  // Lane 0, contact by contact (two contacts may share a body)
  __device__ void contact_out(int lane) const {
    using js::soft::tape_get_u;
    if (st->cf == nullptr) return;
    __syncwarp();
    if (lane == 0) {
      const T* oh = st->oh + static_cast<size_t>(w) * kOhBlock;
      T* cf = st->cf + static_cast<size_t>(w) * KO * MD::NB * kCfW;
      for (int c = 0; c < o.nco; ++c) {
        const T* cw = oh + kOhCon + c * kOhConW;
        const int k = static_cast<int>(tape_get_u(cw, 1)), b = G14O(GBody, static_cast<int>(tape_get_u(cw, 20)));
        T* e = cf + (k * MD::NB + b) * kCfW;
        for (int i = 0; i < 3; ++i) e[i] += h * (o.Jco[c][0][i] * o.cg[c][0] + o.Jco[c][1][i] * o.cg[c][1] + o.Jco[c][2][i] * o.cg[c][2]);
        e[5] += h * o.cg[c][0];
      }
    }
    __syncwarp();
  }
  // a contact's 3 x 3 Hessian coefficients at the zones (l3 contact_C's five: nn, n1, 11, n2, 22)
  __device__ void contact_C3(const js::soft::gpu::l3::Shared<T, NV, NR>& s, int c, T (*Cm)[3]) const {
    using namespace js::soft;
    constexpr js::soft::HandLayout H = js::soft::hand_layout(NV, NC, l2x14::NR, KD);   // (a local copy: device code reads no static member)
    const uint32_t meta = tape_get_u(rec, H.conmeta + o.con_hc[c]);
    const int kc = o.con_cone[c];
    if (kc >= 0) {   // elliptic: the bottom zone's D on the frame, the cone zone's Hessian, nothing on top
      const int r0 = hand_con_row0(meta), z = o.cone_zone[kc];
      for (int a = 0; a < 3; ++a)
        for (int b = 0; b < 3; ++b) Cm[a][b] = z == 2 ? o.Hc[kc][3 * a + b] : (z == 1 && a == b ? s.D[r0 + a] : T(0));
      return;
    }
    T C[5];
    gpu::l3::contact_C<T, NV, NR>(s, meta, rec[H.conmu + o.con_hc[c]], C);
    Cm[0][0] = C[0]; Cm[0][1] = Cm[1][0] = C[1]; Cm[1][1] = C[2]; Cm[0][2] = Cm[2][0] = C[3]; Cm[2][2] = C[4]; Cm[1][2] = Cm[2][1] = T(0);
  }
  // at the zones s.zw: H_oo, H_bo, L_oo, W; then the right side s.Mgrad <- g_b - W y (s.Mgrad holds g_b)
  __device__ void prefactor(js::soft::gpu::l3::Shared<T, NV, NR>& s, int lane) {
    using namespace js::soft;
    constexpr js::soft::HandLayout H = js::soft::hand_layout(NV, NC, l2x14::NR, KD);   // (a local copy: device code reads no static member)
    const int ns = o.nslot;
    for (int e = lane; e < ns * 36; e += 32) { const int sl = e / 36, ij = e % 36; o.L[sl][ij] = (ij / 6 == ij % 6) ? o.v[kMd][6 * sl + ij / 6] : T(0); }
    for (int e = lane; e < ns * NV * 6; e += 32) (&o.W[0][0][0])[e] = T(0);
    __syncwarp();
    for (int c = 0; c < o.nco; ++c) {   // contact by contact (uniform), in order: H_oo += Jco' C Jco, H_bo += Jcb' C Jco
      const int sl = o.con_slot[c], hc = o.con_hc[c];
      T Cm[3][3];
      contact_C3(s, c, Cm);
      T G[3][6];
      for (int k = 0; k < 3; ++k)
        for (int j = 0; j < 6; ++j) G[k][j] = Cm[k][0] * o.Jco[c][0][j] + Cm[k][1] * o.Jco[c][1][j] + Cm[k][2] * o.Jco[c][2][j];
      for (int e = lane; e < 36; e += 32) {
        const int i = e / 6, j = e % 6;
        if (j <= i) o.L[sl][e] += o.Jco[c][0][i] * G[0][j] + o.Jco[c][1][i] * G[1][j] + o.Jco[c][2][i] * G[2][j];
      }
      const uint32_t meta = tape_get_u(rec, H.conmeta + hc);
      const int nd = hand_con_nd(meta);
      const bool ell = o.con_cone[c] >= 0;   // elliptic: the frame's rows are row 0 of its three hand contacts
      const T* Jb0 = rec + H.conJ + hc * 3 * KD;
      const T* Jb1 = ell ? rec + H.conJ + (hc + 1) * 3 * KD : Jb0 + KD;
      const T* Jb2 = ell ? rec + H.conJ + (hc + 2) * 3 * KD : Jb0 + 2 * KD;
      for (int e = lane; e < nd * 6; e += 32) {
        const int a = e / 6, j = e % 6;
        const int dof = hand_con_dof(rec, H, hc, a);
        o.W[sl][dof][j] += Jb0[a] * G[0][j] + Jb1[a] * G[1][j] + Jb2[a] * G[2][j];
      }
      __syncwarp();
    }
    for (int r = 0; r < o.nfr; ++r) {   // the floor rows at their zones
      const int row = o.fr_row[r], sl = o.fr_slot[r];
      if (!((s.zw[row >> 5] >> (row & 31)) & 1u)) continue;
      const T d = s.D[row];
      for (int e = lane; e < 36; e += 32) {
        const int i = e / 6, j = e % 6;
        if (j <= i) o.L[sl][e] += d * o.Jfr[r][i] * o.Jfr[r][j];
      }
      __syncwarp();
    }
    for (int k = 0; k < o.ncone; ++k) {   // an elliptic floor in its cone zone: Jfr' Hc Jfr (its bottom zone: the rows' bits above)
      if (o.cone_kind[k] != 1 || o.cone_zone[k] != 2) continue;
      const int r0 = o.cone_idx[k], sl = o.fr_slot[r0];
      for (int e = lane; e < 36; e += 32) {
        const int i = e / 6, j = e % 6;
        if (j > i) continue;
        T a = T(0);
        for (int m = 0; m < 3; ++m)
          for (int n = 0; n < 3; ++n) a += o.Jfr[r0 + m][i] * o.Hc[k][3 * m + n] * o.Jfr[r0 + n][j];
        o.L[sl][e] += a;
      }
      __syncwarp();
    }
    if (lane < ns) O::chol_factor<T>(o.L[lane], 6, T(js::soft::kMinVal));
    __syncwarp();
    for (int e = lane; e < ns * NV; e += 32) {   // W = H_bo L^-T: each body row solved forward
      const int sl = e / NV, d = e % NV;
      T* x = o.W[sl][d];
      const T* L = o.L[sl];
      for (int i = 0; i < 6; ++i) {
        T a = x[i];
        for (int j = 0; j < i; ++j) a -= L[i * 6 + j] * x[j];
        x[i] = a / L[i * 6 + i];
      }
    }
    __syncwarp();
    rhs(s, lane);
  }
  // y = L_oo^-1 g_o; s.Mgrad -= W y
  __device__ void rhs(js::soft::gpu::l3::Shared<T, NV, NR>& s, int lane) {
    if (lane < o.nslot) {
      const T* L = o.L[lane];
      T* y = &o.v[kY][6 * lane];
      const T* g = &o.v[kGrad][6 * lane];
      for (int i = 0; i < 6; ++i) {
        T a = g[i];
        for (int j = 0; j < i; ++j) a -= L[i * 6 + j] * y[j];
        y[i] = a / L[i * 6 + i];
      }
    }
    __syncwarp();
    for (int d = lane; d < NV; d += 32) {
      T a = s.Mgrad[d];
      for (int sl = 0; sl < o.nslot; ++sl)
        for (int k = 0; k < 6; ++k) a -= o.W[sl][d][k] * o.v[kY][6 * sl + k];
      s.Mgrad[d] = a;
    }
    __syncwarp();
  }
  // S: the assembled H_bb -= W W' (the hand assembly's pre-factor hook); an elliptic object contact in its cone zone adds its body
  // block J_b' Hc J_b first (its rows' zone bits are clear there, so the assembly took none of it)
  __device__ void schur(js::soft::gpu::l3::Shared<T, NV, NR>& s, int lane) const {
    using namespace js::soft;
    constexpr int NTRI = NV * (NV + 1) / 2;
    constexpr js::soft::HandLayout H = js::soft::hand_layout(NV, NC, l2x14::NR, KD);   // (a local copy: device code reads no static member)
    for (int k = 0; k < o.ncone; ++k) {
      if (o.cone_kind[k] != 0 || o.cone_zone[k] != 2) continue;
      const int hc = o.con_hc[o.cone_idx[k]];
      const int nd = hand_con_nd(tape_get_u(rec, H.conmeta + hc));
      for (int e = lane; e < nd * nd; e += 32) {
        const int a = e / nd, b = e % nd;
        if (b > a) continue;
        const int da = hand_con_dof(rec, H, hc, a), db = hand_con_dof(rec, H, hc, b);   // (sorted: da >= db)
        T x = T(0);
        for (int m = 0; m < 3; ++m)
          for (int n = 0; n < 3; ++n)
            x += rec[H.conJ + (hc + m) * 3 * KD + a] * o.Hc[k][3 * m + n] * rec[H.conJ + (hc + n) * 3 * KD + b];
        s.L[da * (da + 1) / 2 + db] += x;
      }
      __syncwarp();
    }
    for (int e = lane; e < NTRI; e += 32) {
      int i = static_cast<int>((sqrtf(8.0f * e + 1.0f) - 1.0f) * 0.5f);   // a first guess: the two loops make it exact
      while (i * (i + 1) / 2 > e) --i;
      while ((i + 1) * (i + 2) / 2 <= e) ++i;
      const int j = e - i * (i + 1) / 2;
      T a = T(0);
      for (int sl = 0; sl < o.nslot; ++sl)
        for (int k = 0; k < 6; ++k) a += o.W[sl][i][k] * o.W[sl][j][k];
      s.L[e] -= a;
    }
    __syncwarp();
  }
  // the elliptic contacts after l3's per-row update (newton.h constraint_update's cone): each one's zone, its rows' forces (s.Jv) and
  // in the cone zone its Hessian; its rows' zone bits set in the bottom zone only (s.zw and the lanes' zw). Returns the zone changes
  // l3's count missed or added on these rows, plus 1 while any is in the cone zone (its Hessian moves with the solve: refactor), plus
  // 1 when any changed zone since the last update (old given). l3 stops on a count of 0 (kFlagLanded: its last Newton step exact on
  // the current pieces), and a contact that leaves the cone zone for the top zone changes no row bit: without its own count the solve
  // stopped there, a step taken on the cone's model away from the optimum
  template <class S> __device__ int cones(S& s, unsigned* zw, const unsigned* old, int lane) {
    constexpr int RT = NR / 32;
    if (o.ncone == 0) return 0;
    int mid = 0, zchg = 0;
    if (lane < o.ncone) {
      const int r0 = o.cone_row0[lane];
      const T mu = o.cone_mu[lane], fr = o.cone_fric[lane];
      const T j0 = s.Jaref[r0], j1 = s.Jaref[r0 + 1], j2 = s.Jaref[r0 + 2];
      const T U1 = j1 * fr, U2 = j2 * fr, N = j0 * mu;
      const T Tn = sqrt(U1 * U1 + U2 * U2);
      int z;
      if (N >= mu * Tn || (Tn <= T(0) && N >= T(0))) {
        z = 0;
        s.Jv[r0] = s.Jv[r0 + 1] = s.Jv[r0 + 2] = T(0);
      } else if (mu * N + Tn <= T(0) || (Tn <= T(0) && N < T(0))) {
        z = 1;
        s.Jv[r0] = -s.D[r0] * j0; s.Jv[r0 + 1] = -s.D[r0 + 1] * j1; s.Jv[r0 + 2] = -s.D[r0 + 2] * j2;
      } else {
        z = 2;
        mid = 1;
        const T Dm = s.D[r0] / (mu * mu * (T(1) + mu * mu));
        const T NmT = N - mu * Tn;
        const T f0 = -Dm * NmT * mu;
        s.Jv[r0] = f0;
        s.Jv[r0 + 1] = -f0 / Tn * U1 * fr;
        s.Jv[r0 + 2] = -f0 / Tn * U2 * fr;
        const T U[3] = {N, U1, U2};
        T* Hh = o.Hc[lane];
        T scl = -mu / Tn;
        Hh[0] = T(1);
        for (int j = 1; j < 3; ++j) Hh[j] = scl * U[j];
        scl = mu * N / (Tn * Tn * Tn);
        for (int a = 1; a < 3; ++a)
          for (int j = a; j < 3; ++j) Hh[a * 3 + j] = scl * U[j] * U[a];
        scl = mu * mu - mu * N / Tn;
        for (int j = 1; j < 3; ++j) Hh[j * 4] += scl;
        for (int a = 0; a < 3; ++a) {
          scl = Dm * (a == 0 ? mu : fr);
          for (int j = a; j < 3; ++j) Hh[a * 3 + j] *= scl * (j == 0 ? mu : fr);
        }
        for (int a = 0; a < 3; ++a)
          for (int j = a + 1; j < 3; ++j) Hh[j * 3 + a] = Hh[a * 3 + j];
      }
      if (old && z != o.cone_zone[lane]) zchg = 1;   // (the zone of the last update: this solve's, set at its first, old-less call)
      o.cone_zone[lane] = z;
    }
    __syncwarp();
    int dchg = 0;
    if (lane == 0) {
      for (int k = 0; k < o.ncone; ++k)
        for (int m = 0; m < 3; ++m) {
          const int r = o.cone_row0[k] + m;
          const unsigned bit = 1u << (r & 31);
          const bool want = o.cone_zone[k] == 1, raw = s.Jaref[r] < T(0);   // (raw: l3's per-row zone, which its count saw)
          if (old) { const bool was = (old[r >> 5] & bit) != 0u; dchg += (want != was) - (raw != was); }
          if (want) s.zw[r >> 5] |= bit; else s.zw[r >> 5] &= ~bit;
        }
    }
    __syncwarp();
#pragma unroll
    for (int t = 0; t < RT; ++t) zw[t] = s.zw[t];
    mid = __any_sync(0xffffffffu, mid != 0);
    zchg = __any_sync(0xffffffffu, zchg != 0);
    return __shfl_sync(0xffffffffu, dchg, 0) + (mid ? 1 : 0) + (zchg ? 1 : 0);
  }
  // the line search: the elliptic contacts' rows leave l3's per-row pieces (dd 0), each cone's quadratic from J search (s.Jv) and the
  // rows at the iterate (s.Jaref) (newton.h prepare's nine)
  template <class S> __device__ void ls_prepare(const S& s, T* dd, int lane) {
    constexpr int RT = NR / 32;
    if (o.ncone == 0) return;
#pragma unroll
    for (int t = 0; t < RT; ++t) {
      const int r = lane + 32 * t;
      for (int k = 0; k < o.ncone; ++k)
        if (r >= o.cone_row0[k] && r < o.cone_row0[k] + 3) dd[t] = T(0);
    }
    if (lane < o.ncone) {
      const int r0 = o.cone_row0[lane];
      const T mu = o.cone_mu[lane], fr = o.cone_fric[lane];
      T* q = o.cq[lane];
      q[0] = q[1] = q[2] = T(0);
      T UU = T(0), UV = T(0), VV = T(0);
      for (int j = 0; j < 3; ++j) {
        const T x = s.Jaref[r0 + j], v = s.Jv[r0 + j], d = s.D[r0 + j];
        q[0] += x * d * x; q[1] += v * d * x; q[2] += v * d * v;
        if (j > 0) { const T U = x * fr, V = v * fr; UU += U * U; UV += U * V; VV += V * V; }
      }
      q[0] *= T(0.5); q[2] *= T(0.5);
      q[3] = s.Jaref[r0] * mu; q[4] = s.Jv[r0] * mu; q[5] = UU; q[6] = UV; q[7] = VV;
      q[8] = s.D[r0] / ((mu * mu) * (T(1) + mu * mu));
    }
    __syncwarp();
  }
  // the elliptic contacts' first and second alpha derivatives at alpha, onto this lane's (fd, fdd); true while any is in its cone zone
  __device__ bool ls_terms(T alpha, T& fd, T& fdd, unsigned, int lane) const {
    if (o.ncone == 0) return false;
    bool mid = false;
    if (lane < o.ncone) {
      const T* q = o.cq[lane];
      const T mu = o.cone_mu[lane];
      const T N = q[3] + alpha * q[4], Tsqr = q[5] + alpha * (T(2) * q[6] + alpha * q[7]);
      if (Tsqr <= T(0)) {
        if (N < T(0)) { fd += T(2) * alpha * q[2] + q[1]; fdd += T(2) * q[2]; }
      } else {
        const T Tn = sqrt(Tsqr);
        if (N >= mu * Tn) {
        } else if (mu * N + Tn <= T(0)) {
          fd += T(2) * alpha * q[2] + q[1]; fdd += T(2) * q[2];
        } else {
          const T N1 = q[4], T1 = (q[6] + alpha * q[7]) / Tn, T2 = q[7] / Tn - (q[6] + alpha * q[7]) * T1 / (Tn * Tn);
          fd += q[8] * (N - mu * Tn) * (N1 - mu * T1);
          fdd += q[8] * ((N1 - mu * T1) * (N1 - mu * T1) + (N - mu * Tn) * (-mu * T2));
          mid = true;
        }
      }
    }
    return __any_sync(0xffffffffu, mid);
  }
  // the elliptic contacts' cost change from the iterate to alpha (this lane's cones; l3 sums the warp)
  __device__ T ls_cost(T alpha, int lane) const {
    return lane < o.ncone ? O::elliptic_cost_dif<T>(o.cq[lane], alpha, o.cone_mu[lane], o.cq[lane][8]) : T(0);
  }
  // x_o = L_oo^-T (y - W' x_b), x_b = s.Mgrad (S^-1 of the right side)
  __device__ void back(const js::soft::gpu::l3::Shared<T, NV, NR>& s, int lane) {
    if (lane < o.nslot) {
      const T* L = o.L[lane];
      T t[6];
      for (int k = 0; k < 6; ++k) {
        T a = o.v[kY][6 * lane + k];
        for (int d = 0; d < NV; ++d) a -= o.W[lane][d][k] * s.Mgrad[d];
        t[k] = a;
      }
      for (int i = 5; i >= 0; --i) {
        T a = t[i];
        for (int j = i + 1; j < 6; ++j) a -= L[j * 6 + i] * t[j];
        t[i] = a / L[i * 6 + i];
      }
      for (int k = 0; k < 6; ++k) o.v[kMgrad][6 * lane + k] = t[k];
    }
    __syncwarp();
  }
  // the record's coupled part (the taped forward): per coupled object a* (before finish integrates it), L_oo and W at the final
  // zones (the factor's last assembly, which the body's L_H is); each elliptic contact's final zone (0 top, 1 bottom, 2 the cone)
  // as 1 + zone in its record words (an object contact's [22], an elliptic floor's first row's [9]). rec: this world's record at its
  // object block
  __device__ void tape(T* rec, int lane) const {
    for (int sl = 0; sl < o.nslot; ++sl) {
      T* c = rec + kRecCpl + o.slot_obj[sl] * kRecCplW;
      for (int e = lane; e < kRecCplW; e += 32)
        c[e] = e < 6 ? o.v[kQacc][6 * sl + e] : (e < 42 ? o.L[sl][e - 6] : (&o.W[sl][0][0])[e - 42]);
    }
    if (lane < o.ncone) {
      const uint32_t z = 1u + static_cast<uint32_t>(o.cone_zone[lane]);
      if (o.cone_kind[lane] == 0) js::soft::tape_put_u(rec + kRecOh + kOhCon + o.cone_idx[lane] * kOhConW, 22, z);
      else js::soft::tape_put_u(rec + kRecOh + kOhFr + o.cone_idx[lane] * kOhFrW, 9, z);
    }
    __syncwarp();
  }
  // the body's new velocity with the impact's change (l3 solve's integration hook): (qvel + dv) + h a_adv once a body contact fired
  __device__ T body_v1(int i, T qv, T ha, T v1) const {
    const T* imp = st->oh + static_cast<size_t>(w) * kOhBlock + kOhImp;
    return (st->coupled[w] & static_cast<int>(kImpBody)) ? (qv + imp[2 + 7 * KO + i]) + ha : v1;
  }
  // the coupled objects' outputs: warm = qacc; Euler (qvel += h qacc, the position by the new velocity, mju_quatIntegrate)
  __device__ void finish(int lane) {
    if (lane < o.nslot) {
      const int k = o.slot_obj[lane];
      T* q = st->q + (static_cast<size_t>(w) * KO + k) * 7;
      T* v = st->v + (static_cast<size_t>(w) * KO + k) * 6;
      T* wm = st->warm + (static_cast<size_t>(w) * KO + k) * 6;
      T qq[7], vv[6];
      for (int i = 0; i < 7; ++i) qq[i] = o.q[lane][i];
      T vp[6];   // its velocity after the impact (obj_vpost): the integration's
      obj_vpost<T>(st->oh + static_cast<size_t>(w) * kOhBlock, v, k, vp);
      for (int i = 0; i < 6; ++i) { const T a = o.v[kQacc][6 * lane + i]; vv[i] = vp[i] + h * a; wm[i] = a; }
      for (int i = 0; i < 3; ++i) qq[i] = qq[i] + h * vv[i];
      js::soft::gpu::l3::quat_integrate(qq + 3, vv + 3, h);
      for (int i = 0; i < 7; ++i) q[i] = qq[i];
      for (int i = 0; i < 6; ++i) v[i] = vv[i];
    }
    __syncwarp();
  }
};

template <class T, int NV, int NR> struct SchurPre {
  const ObjSolve<T, NV, NR>* ob;
  template <class S> __device__ __forceinline__ void operator()(S& s, int lane) const { ob->schur(s, lane); }
};

// the hand's rows with the objects' Schur update inside the assembly
template <class T, int NV, int NR, int NRH, class Opt> struct ObjHandRows : js::soft::gpu::l3::HandRows<T, NV, NR, NC, NRH, KD, Opt> {
  const ObjSolve<T, NV, NR>* ob;
  __device__ __forceinline__ int assemble_factor(js::soft::gpu::l3::Shared<T, NV, NR>& s, int lane) const {
    return hand_assemble_obj(s, lane);
  }
  __device__ __noinline__ int hand_assemble_obj(js::soft::gpu::l3::Shared<T, NV, NR>& s, int lane) const {
    return js::soft::gpu::l3::hand_assemble_body<T, NV, NR, NC, NRH, KD>(s, this->rec, this->ncon, this->nlim, this->cl, lane,
                                                                           SchurPre<T, NV, NR>{ob});
  }
};

// a coupled world's k_post: world_hand's inputs and checks, the object policy, then the solve
template <class T, int NV, int NRS, int NRH, class Opt>
__device__ void world_hand_obj(const js::soft::gpu::l3::Args<T>& A, js::soft::gpu::l3::Shared<T, NV, NRS>& s, ObjShared<T, NV>& os, int w,
                               int lane, const ObjTab& tab, const ObjState<T>& st, int obj_rec_off) {
  using namespace js::soft;
  using namespace js::soft::gpu::l3;
  constexpr HandLayout Hh = hand_layout(NV, NC, NRH, KD);
  const T* rec = A.hand + static_cast<size_t>(w) * Hh.words;
  const int ncon = static_cast<int>(tape_get_u(rec, Hh.counts)), nefc = static_cast<int>(tape_get_u(rec, Hh.counts + 1)),
            nlim = static_cast<int>(tape_get_u(rec, Hh.counts + 2));
  const bool ovf = tape_get_u(rec, Hh.counts + 3) != 0u || ncon > NC || nefc > NRS || (Opt::kLimGuard && nlim > 64);
  const WorldIn<T> in{rec + Hh.M, rec + Hh.qfrc, rec + Hh.qacc, rec + Hh.efcD, rec + Hh.aref, tape_get_u(rec, Hh.clamp),
                      tape_get_u(rec, Hh.clamp + 1), nefc, ovf};
  if (ovf) {   // held as the body is (solve's overflow path): the coupled objects keep their state, warm carried
    solve<T, NV, NRS, HandRows<T, NV, NRS, NC, NRH, KD, Opt>, Opt>(A, s, in, HandRows<T, NV, NRS, NC, NRH, KD, Opt>{rec, nefc, ncon, nlim,
                                                                   con_lane<T, NV, NC, NRH, KD>(rec, ncon, nlim, lane)}, w, lane);
    return;
  }
  ObjSolve<T, NV, NRS> ob{os, rec, &st, w, A.h};
  ob.load(tab, lane);
  if (st.cf != nullptr && lane < NCO) os.cg[lane][0] = os.cg[lane][1] = os.cg[lane][2] = T(0);   // (the contact output: set by gradient)
  ObjHandRows<T, NV, NRS, NRH, Opt> R;
  R.rec = rec; R.nefc = nefc; R.ncon = ncon; R.nlim = nlim; R.cl = con_lane<T, NV, NC, NRH, KD>(rec, ncon, nlim, lane); R.ob = &ob;
  solve<T, NV, NRS, ObjHandRows<T, NV, NRS, NRH, Opt>, Opt, ObjSolve<T, NV, NRS>>(A, s, in, R, w, lane, &ob);
  ob.contact_out(lane);   // (the contact output only: nothing without ObjState::cf)
  if (A.tape) ob.tape(A.tape + static_cast<size_t>(w) * A.tape_stride + obj_rec_off, lane);   // (a* survives finish: finish reads it)
}

// each active object not coupled this substep: obj14 substep (the same arithmetic); an inactive one keeps its state, warm 0
template <class T>
__global__ void k_objstep(int nw, ObjTab tab, ObjState<T> st) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nw * KO) return;
  const int w = i / KO, k = i % KO;
  T* wm = st.warm + static_cast<size_t>(i) * 6;
  if (!st.active[i]) { for (int c = 0; c < 6; ++c) wm[c] = T(0); return; }
  if ((st.coupled[w] >> k) & 1) return;   // solved with the body in kpost14_obj
#if defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL)
  const T* imp = st.oh + static_cast<size_t>(w) * kOhBlock + kOhImp;
  if (js::soft::tape_get_u(imp, 1) == 2u) return;   // impact sweeps ran out: every object of the world is held with the body
#endif
  const O::Params o = O::unpack(tab.pk + k * kPk);
  T qq[7], vv[6], ww[6];
  T* q = st.q + static_cast<size_t>(i) * 7;
  T* v = st.v + static_cast<size_t>(i) * 6;
  for (int c = 0; c < 7; ++c) qq[c] = q[c];
  for (int c = 0; c < 6; ++c) { vv[c] = v[c]; ww[c] = wm[c]; }
#if !(defined(D16_X14_IMPACT_ITERS) || defined(D16_X14_IMPACT_TOL))
  const T* imp = st.oh + static_cast<size_t>(w) * kOhBlock + kOhImp;
#endif
  if (js::soft::tape_get_u(imp, 0) != 0u)   // the world's impact (obj_impact) fired: its result, not obj14's own floor impact
    O::substep_pre<T>(o, qq, vv, ww, static_cast<int>(js::soft::tape_get_u(imp, 2 + 7 * k)), imp + 3 + 7 * k);
  else
    O::substep_call<T>(o, qq, vv, ww);
  for (int c = 0; c < 7; ++c) q[c] = qq[c];
  for (int c = 0; c < 6; ++c) { v[c] = vv[c]; wm[c] = ww[c]; }
}

// the contact output's substep end (ObjState::cf, launched only with it): each (world, object, body)'s substep normal impulse over h into
// the largest and the last substep normal force, and the substep's word cleared
template <class T>
__global__ void k_objcf_fold(int nw, T* cf, T h) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nw * KO * MD::NB) return;
  T* e = cf + static_cast<size_t>(i) * kCfW;
  const T fn = e[5] / h;
  e[3] = fn > e[3] ? fn : e[3];
  e[4] = fn;
  e[5] = T(0);
}

#undef G14O
}  // namespace objx14
}  // namespace d16
