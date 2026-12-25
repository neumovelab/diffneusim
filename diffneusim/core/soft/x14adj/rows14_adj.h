#pragma once
// D16 14x adjoint, the constraint rows: the cotangent of
//   F_rows(q, v) = sum over the QUADRATIC rows r of D_r (J_r lam) (J_r a - aref_r)
// for held lam, a, the contact list (pair, slot) and the zones (the solve's decisions, from the tape).
// The rows are recomputed from the tree's poses (tree14's DOWN), exactly as the L2 forms them (core/soft/gpu/l2x14.cuh):
// - limits in limit order, lower then upper, with the TRUE slope J = +-c on the master (the hand's unit form only encodes the
//   solve);
// - then the contacts in contact order, each by collide14 at its (pair, slot), make_frame, condim 1 (one row) or 3 (four pyramid
//   rows d = F0 +- mu Fk).
// Law: impedance -> R (pyramid: c R0, c = 2 mu^2 / impratio) -> D = 1 / R, aref = -B vel - K imp (dist - margin).
// A contact row's J x = d . (P_x(b2) - P_x(b1)), P_x(b) = vo_x + w_x x (p - x_b): the point velocity of body b under the twist of
// x taken as joint velocities (x = lam: tree14's (lw, lo); x = a: (wa, voa); x = v: (w, vo)), the signed support lists of L2.
// Reverse:
//   per row the scalar cotangents; per contact the three channels' point cotangents, deposited into tree14's accumulators of its
//   two bodies (the twist words and the pose wrench about O: the contact point and the body origin as points, the geoms' pose
//   cotangents through the collider's reverse: B's collide_reverse for plane / capsule pairs, passive's sibling
//   collide14_adj.h for the plane-ellipsoid); limits straight into q_bar / v_bar of their master dof.
// ADDS into the cotangents: the caller's convention is F_rows itself (the shell negates through lam).
#include "x14adj_common.h"
#include "tree14_adj.h"
#include "collide14_adj.h"
#include "../collide.h"
#include "../impedance.h"
#include "../x14/collide14.h"
#include "../adj/rows_adj.h"   // B's impedance_dpos, make_frame_reverse, collide_reverse (sphere / capsule / plane)
#if defined(D16_X14_OBJ)   // the objects build: object-body contacts in the rows' reverse
#include "obj14_adj.h"
#endif

namespace d16::x14adj {

#if defined(D16_NV_GT64)   // a body with more limits than the 14x: every limit has a slot, so `nl < kMaxLim14` drops none
constexpr int kMaxCon14 = 64, kMaxLim14 = MD::NLIM, kConBatch14 = 8;
static_assert(kMaxLim14 >= MD::NLIM, "one limit row slot per limit (one side at most: gen14 asserts range > 2 margin)");
#else
#if defined(D16_X14_CAP_EXT) && defined(D16_X14_ADJ_LAYOUT)   // the larger capacity's contact list (l2x14.cuh); k_adj14's layout reverses
// 6 contacts at a time, so that its shared memory fits 5 worlds per SM (adj14.cuh): each batch's deposits still go in contact order
constexpr int kMaxCon14 = D16_X14_NC, kMaxLim14 = 64, kConBatch14 = 6;
#elif defined(D16_X14_CAP_EXT)   // the larger capacity's contact list (l2x14.cuh)
constexpr int kMaxCon14 = D16_X14_NC, kMaxLim14 = 64, kConBatch14 = 8;
#else
constexpr int kMaxCon14 = 64, kMaxLim14 = 64, kConBatch14 = 8;   // contacts reversed 8 at a time (lane = contact)
#endif
#endif

// Past 128 contacts the list of the contacts' first rows is not kept: a batch's first rows are the running count of the rows before it
// (the limits', then each contact's 1 or 4 in contact order), the values the list held, so that k_adj14 keeps 5 worlds per SM (adj14.cuh)
#if defined(D16_X14_CAP_EXT) && D16_X14_NC > 128 && !defined(D16_NV_GT64) && !defined(D16_X14_OBJ)
#define D16_X14_ROW0_RUN 1
#else
#define D16_X14_ROW0_RUN 0
#endif
template <class T> struct Rows14 {
#if D16_X14_ROW0_RUN
  int ncon, nlim;
  short lim_l[kMaxLim14], lim_side[kMaxLim14];
#elif defined(D16_X14_ADJ5) || defined(D16_X14_ADJ_LAYOUT)   // k_adj14 at 5 per SM: the row indices in 16 bits; every read widens to int
  int ncon, nlim;
  short crow0[kMaxCon14];
  short lim_l[kMaxLim14], lim_side[kMaxLim14];
#else
  int ncon, nlim, crow0[kMaxCon14];
  int lim_l[kMaxLim14], lim_side[kMaxLim14];
#endif
  T lq[kMaxLim14], lv[kMaxLim14];          // the limit rows' q / v cotangents (on their master dof)
  int cb[kConBatch14][2];                  // the batch's contacts' bodies (b2, b1; 0: the world)
  T dep[kConBatch14][2][kMsg];             // their deposits into tree14's accumulators (the same word layout)
  int flags;                               // 1: a contact did not reproduce at its (pair, slot)
};

template <class T> DN_HOST_DEVICE inline bool zone_on(const unsigned* zone, int r) { return (zone[r >> 5] >> (r & 31)) & 1u; }

// the geom's world pose from its body's (L2's GEOM phase)
template <class T> DN_HOST_DEVICE inline void r14_geom_pose(const Tree14<T>& s, const T* V, int g, js::soft::GeomPose<T>& G) {
  const int b = X14T(GBody)[g];
  const T* gv = V + MD::O_GEOM + 15 * g;
  T R[9];
  qmat(s.xquat[b], R);
  const T gpos[3] = {gv[3], gv[4], gv[5]};
  T t[3];
  mv(R, gpos, t);
  G.p = js::soft::V3<T>{s.xpos[b][0] + t[0], s.xpos[b][1] + t[1], s.xpos[b][2] + t[2]};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) G.R[3 * i + j] = R[3 * i] * gv[6 + j] + R[3 * i + 1] * gv[9 + j] + R[3 * i + 2] * gv[12 + j];
}

// one limit row (row r of the hand's order) of limit l, side -1 (lower) / +1 (upper): its q / v cotangents of D s e
template <class T> DN_HOST_DEVICE inline void r14_limit(const Tree14<T>& s, const T* V, int l, int side, T* qb, T* vb) {
  using namespace js::soft;
  const T* lv = V + MD::O_LIM + 12 * l;
  const int dof = X14T(LimDof)[l];
  const T c = lv[0], q = c * s.q[X14T(LimQadr)[l]], margin = lv[3], diagA = lv[4];
  const T dist = side < 0 ? q - lv[1] : lv[2] - q;
  const KBT<T> kb{lv[5], lv[6]};
  const T imp5[5] = {lv[7], lv[8], lv[9], lv[10], lv[11]};
  const T Jd = side < 0 ? c : -c;
  const T Jq = X14ADJ_PLANT == 31 ? (side < 0 ? T(1) : T(-1)) : Jd;   // (planted: the hand's unit slope in the q path)
  const T imp = impedance<T, T>(imp5, dist, margin);
  const T R = regularizer<T, T>(imp, diagA), D = T(1) / R;
  const T vel = Jd * s.v[dof];
  const T aref = reference_accel<T, T>(kb, imp, vel, dist, margin);
  const T sl = Jd * s.lam[dof], t = Jd * s.a[dof], e = t - aref;
  // F = D sl e:  Dbar = sl e, arefbar = -D sl
  const T Db = sl * e, arb = -D * sl;
  const T velb = -kb.B * arb;
  T impb = -kb.K * (dist - margin) * arb, distb = -kb.K * imp * arb;
  const T Rb = -D * D * Db;
  JS_DEVICE_ASSERT((T(1) - imp) * diagA / imp > T(kMinVal) && "r14_limit: the regularizer at mjMINVAL");
  impb = impb + Rb * (-diagA / (imp * imp));
  distb = distb + impb * adj::impedance_dpos<T, T>(imp5, dist, margin);
  *qb = distb * Jq;
  *vb = velb * Jd;
}

// one contact (index ci, its rows from row0): the deposits into its two bodies' accumulators
template <class T>
DN_HOST_DEVICE inline bool r14_contact(const Tree14<T>& s, const T* V, int pr, int slot, int row0, const unsigned* zone,
                                             int* bodies, T (*dep)[kMsg]) {
  using namespace js::soft;
  using V3T = V3<T>;
  const int g1 = X14T(PG1)[pr], g2 = X14T(PG2)[pr], t1 = X14T(GType)[g1], t2 = X14T(GType)[g2];
  const int b1 = X14T(GBody)[g1], b2 = X14T(GBody)[g2];
  bodies[0] = b2; bodies[1] = b1;
  for (int sd = 0; sd < 2; ++sd)
    for (int k = 0; k < kMsg; ++k) dep[sd][k] = T(0);
  GeomPose<T> G1, G2;
  r14_geom_pose(s, V, g1, G1);
  r14_geom_pose(s, V, g2, G2);
  const T* pv = V + MD::O_PAIR + 10 * pr;
  const T mu0 = pv[0], mu = mu0 < T(1e-5) ? T(1e-5) : mu0, margin = pv[1], gap = pv[2];
  const T sz1[3] = {V[MD::O_GEOM + 15 * g1], V[MD::O_GEOM + 15 * g1 + 1], V[MD::O_GEOM + 15 * g1 + 2]};
  const T sz2[3] = {V[MD::O_GEOM + 15 * g2], V[MD::O_GEOM + 15 * g2 + 1], V[MD::O_GEOM + 15 * g2 + 2]};
  PreContact<T> all[4];
  const int n = js::soft::x14::collide14<T, T>(all, margin + gap, t1, G1, sz1, t2, G2, sz2,
                                               D16_X14_BOXES ? slot : -1);   // (a terrain build: every pair's gates held)
  int k0 = -1;
  for (int k = 0; k < n; ++k)   // the forward's decision is held: the contact by its slot (its dist < margin test was the forward's)
    if (all[k].slot == slot) k0 = k;
  if (k0 < 0) return false;   // the collider no longer produces the slot (flagged by the caller)
  const PreContact<T>& pc = all[k0];
  V3T F3[3];
  make_frame(pc.normal, pc.tangent, F3);
  const T dist = pc.dist;
  const T pp[3] = {pc.pos.x, pc.pos.y, pc.pos.z};
  // the three channels' point velocities of both bodies: x = 0 lam (lw, lo), 1 a (wa, voa), 2 v (w, vo)
  T P[3][2][3];
  for (int sd = 0; sd < 2; ++sd) {
    const int b = bodies[sd];
    for (int x = 0; x < 3; ++x) {
      if (b == 0) { for (int i = 0; i < 3; ++i) P[x][sd][i] = T(0); continue; }
      const T* wx = x == 0 ? s.lw[b] : (x == 1 ? s.wa[b] : s.w[b]);
      const T* vx = x == 0 ? s.lo[b] : (x == 1 ? s.voa[b] : s.vo[b]);
      const T d[3] = {pp[0] - s.xpos[b][0], pp[1] - s.xpos[b][1], pp[2] - s.xpos[b][2]};
      T wd[3];
      crs(wx, d, wd);
      for (int i = 0; i < 3; ++i) P[x][sd][i] = vx[i] + wd[i];
    }
  }
  T dP[3][3];
  for (int x = 0; x < 3; ++x)
    for (int i = 0; i < 3; ++i) dP[x][i] = P[x][0][i] - P[x][1][i];
  const int condim = X14T(PCondim)[pr], nr = condim == 1 ? 1 : 4;
  const T Fm[3][3] = {{F3[0].x, F3[0].y, F3[0].z}, {F3[1].x, F3[1].y, F3[1].z}, {F3[2].x, F3[2].y, F3[2].z}};
  T dr[4][3];
  for (int j = 0; j < nr; ++j) {
    if (condim == 1) { for (int i = 0; i < 3; ++i) dr[j][i] = Fm[0][i]; continue; }
    const int kk = 1 + j / 2;
    const T sg = j % 2 == 0 ? mu : -mu;
    for (int i = 0; i < 3; ++i) dr[j][i] = Fm[0][i] + sg * Fm[kk][i];
  }
  // the law (L2's): imp, R, D, aref per row
  const KBT<T> kb{pv[3], pv[4]};
  const T imp5[5] = {pv[5], pv[6], pv[7], pv[8], pv[9]};
  const T tran = V[MD::O_BIW + 2 * b1] + V[MD::O_BIW + 2 * b2];
  const T imp = impedance<T, T>(imp5, dist, margin);
  T D, cR, dA;
  if (condim == 1) { dA = tran; cR = T(1); D = T(1) / regularizer<T, T>(imp, dA); }
  else {
    dA = tran + mu * mu * tran;
    const T R0 = regularizer<T, T>(imp, dA);
    const T Rpy = pyramid_regularizer<T, T>(R0, mu, T(MD::IMPRATIO));
    cR = Rpy / R0;   // 2 mu^2 / impratio
    D = T(1) / Rpy;
  }
  JS_DEVICE_ASSERT((T(1) - imp) * dA / imp > T(kMinVal) && "r14_contact: the regularizer at mjMINVAL");
  // the rows' scalar cotangents
  T co[4][3];   // per row: sbar (lam), tbar (a), velbar (v)
  T Db = T(0), impb = T(0), distb = T(0);
  for (int j = 0; j < nr; ++j) {
    co[j][0] = co[j][1] = co[j][2] = T(0);
    if (!zone_on<T>(zone, row0 + j)) continue;
    const T sl = dot3(dr[j], dP[0]), t = dot3(dr[j], dP[1]), vel = dot3(dr[j], dP[2]);
    const T aref = reference_accel<T, T>(kb, imp, vel, dist, margin);
    const T e = t - aref;
    Db = Db + sl * e;
    co[j][0] = D * e; co[j][1] = D * sl;
    const T arb = -D * sl;
    co[j][2] = -kb.B * arb;
    impb = impb - kb.K * (dist - margin) * arb;
    distb = distb - kb.K * imp * arb;
  }
  const T Rb = -D * D * Db;
  impb = impb + Rb * cR * (-dA / (imp * imp));
  distb = distb + impb * (X14ADJ_PLANT == 33 ? T(0) : adj::impedance_dpos<T, T>(imp5, dist, margin));   // (33: planted)
  // the channels' direction-weighted cotangent vectors W[x] = sum_j co_j[x] d_j, and the frame's cotangent
  T Wv[3][3];
  V3T fbar[3] = {V3T{T(0), T(0), T(0)}, V3T{T(0), T(0), T(0)}, V3T{T(0), T(0), T(0)}};
  for (int x = 0; x < 3; ++x) for (int i = 0; i < 3; ++i) Wv[x][i] = T(0);
  for (int j = 0; j < nr; ++j) {
    for (int x = 0; x < 3; ++x)
      for (int i = 0; i < 3; ++i) Wv[x][i] = Wv[x][i] + co[j][x] * dr[j][i];
    // d_j . dP_x per channel: frame0 gets sum_x co_j[x] dP_x; the pyramid's tangent k gets +-mu of it
    T g3[3] = {T(0), T(0), T(0)};
    for (int x = 0; x < 3; ++x) for (int i = 0; i < 3; ++i) g3[i] = g3[i] + co[j][x] * dP[x][i];
    fbar[0] = V3T{fbar[0].x + g3[0], fbar[0].y + g3[1], fbar[0].z + g3[2]};
    if (condim != 1) {
      const int kk = 1 + j / 2;
      const T sg = j % 2 == 0 ? mu : -mu;
      fbar[kk] = V3T{fbar[kk].x + sg * g3[0], fbar[kk].y + sg * g3[1], fbar[kk].z + sg * g3[2]};
    }
  }
  // the bodies' twist words and the points' cotangents (the contact point p, the body origins)
  T pbar[3] = {T(0), T(0), T(0)};
  for (int sd = 0; sd < 2; ++sd) {
    const int b = bodies[sd];
    if (b == 0) continue;
    const T sgn = sd == 0 ? T(1) : T(-1);
    const T d[3] = {pp[0] - s.xpos[b][0], pp[1] - s.xpos[b][1], pp[2] - s.xpos[b][2]};
    T* o = dep[sd];
    const int wo[3] = {kMLW, kMWA, kMW}, vo[3] = {kMLO, kMVOA, kMVO};
    T xbb[3] = {T(0), T(0), T(0)};
    for (int x = 0; x < 3; ++x) {
      const T Wx[3] = {sgn * Wv[x][0], sgn * Wv[x][1], sgn * Wv[x][2]};
      const T* wx = x == 0 ? s.lw[b] : (x == 1 ? s.wa[b] : s.w[b]);
      add3(o + vo[x], Wx);                // vobar += W
      add_crs(o + wo[x], d, Wx);          // wbar += (p - x_b) x W
      T t3[3];
      crs(Wx, wx, t3);                    // d/dp [W . (w x (p - x_b))] = W x w
      add3(pbar, t3);
      for (int i = 0; i < 3; ++i) xbb[i] = xbb[i] - t3[i];
    }
    // the body origin as a point: force xbb at x_b, torque about O (x_b - O) x xbb
    add3(o + kMF, xbb);
    const T xo[3] = {s.xpos[b][0] - s.xpos[1][0], s.xpos[b][1] - s.xpos[1][1], s.xpos[b][2] - s.xpos[1][2]};
    add_crs(o + kMT, xo, xbb);
  }
  // the contact's outputs -> the geoms' poses -> the bodies' wrenches about O
  V3T nb, tb;
  bool tused;
  if (X14ADJ_PLANT == 32) for (int k = 0; k < 3; ++k) fbar[k] = V3T{T(0), T(0), T(0)};   // (planted: no frame cotangent)
  adj::make_frame_reverse<T>(pc.normal, pc.tangent, fbar, nb, tb, tused);
  if (!tused) tb = V3T{T(0), T(0), T(0)};   // (the hint's cotangent only when the frame used it)
  const V3T posb{pbar[0], pbar[1], pbar[2]};
  T xgb[2][3] = {{T(0), T(0), T(0)}, {T(0), T(0), T(0)}}, rgb[2][3] = {{T(0), T(0), T(0)}, {T(0), T(0), T(0)}};   // g2, g1
  if (t1 == 0 && t2 == 4) {   // plane-ellipsoid: the frame is the plane's (no pose dependence: nb, tb unused)
    T Rg[9];
    for (int k = 0; k < 9; ++k) Rg[k] = G2.R[k];
    collide14_plane_ellipsoid_vjp<T>(V, pr, Rg, distb, pbar, xgb[0], rgb[0]);
#if D16_X14_BOXES
  } else if (t1 == js::soft::x14::kGeomBox) {   // a static box: geom 2's pose only (the normal's cotangent counts here)
    const T nbv[3] = {nb.x, nb.y, nb.z};
    box_contact_vjp<T>(G1, sz1, t2, G2, sz2, slot, distb, pbar, nbv, xgb[0], rgb[0]);
#endif
  } else {
    struct G14 { int type; T size[3]; } ga{t1, {sz1[0], sz1[1], sz1[2]}}, gb{t2, {sz2[0], sz2[1], sz2[2]}};
    adj::GeomBar<T> ba{V3T{T(0), T(0), T(0)}, V3T{T(0), T(0), T(0)}}, bb{V3T{T(0), T(0), T(0)}, V3T{T(0), T(0), T(0)}};
    adj::collide_reverse<T>(b1 == 0, ga, G1, gb, G2, slot, distb, posb, nb, tb, ba, bb);
    const V3T z1 = zaxis(G1.R), z2 = zaxis(G2.R);
    xgb[0][0] = bb.p.x; xgb[0][1] = bb.p.y; xgb[0][2] = bb.p.z;
    xgb[1][0] = ba.p.x; xgb[1][1] = ba.p.y; xgb[1][2] = ba.p.z;
    const V3T r2 = js::so3::cross(z2, bb.z), r1 = js::so3::cross(z1, ba.z);   // z_bar . (dphi x z) = dphi . (z x z_bar)
    rgb[0][0] = r2.x; rgb[0][1] = r2.y; rgb[0][2] = r2.z;
    rgb[1][0] = r1.x; rgb[1][1] = r1.y; rgb[1][2] = r1.z;
  }
  const GeomPose<T>* GP[2] = {&G2, &G1};
  for (int sd = 0; sd < 2; ++sd) {
    if (bodies[sd] == 0) continue;
    T* o = dep[sd];
    add3(o + kMF, xgb[sd]);
#if X14ADJ_PLANT == 93   // (planted, the non-free root gates: the geom's lever arm about the world origin instead of O)
    const T xo[3] = {GP[sd]->p.x, GP[sd]->p.y, GP[sd]->p.z};
#else
    const T xo[3] = {GP[sd]->p.x - s.xpos[1][0], GP[sd]->p.y - s.xpos[1][1], GP[sd]->p.z - s.xpos[1][2]};
#endif
    add_crs(o + kMT, xo, xgb[sd]);
    add3(o + kMT, rgb[sd]);
  }
  return true;
}

#if defined(D16_X14_OBJ)
// an object-body contact's collider in forward mode (object k's sphere at qo against body geom gi, the sphere's centre 3, the geom's position 3
// and rotation 3 as directions), in the adjoint's scratch [kObjColW]: 1 when the collider returns the contact's slot (0: nothing else is
// written), its 10 outputs (dist, pos, normal, tangent), their derivatives [9][10]. rows14_vjp gives every (contact, direction) of a world
// a lane: on the contact's own lane the nine passes, in float64, set the pace of every world that touches an object
constexpr int kObjColW = 1 + 10 + 9 * 10;
template <class T>
DN_HOST_DEVICE inline void r14_obj_col(const Tree14<T>& s, const T* V, const O::Params& o, const T* qo, int gi, int slot, int dir, double* col) {
  using namespace js::soft;
  using D1 = js::diff::Dual<double, 1>;   // in double whatever T is (the shared helpers' literals are double)
  const int t2 = X14T(GType)[gi];
  GeomPose<T> G2;
  r14_geom_pose(s, V, gi, G2);
  GeomPose<D1> D1p, D2p;
  D1p.p = V3<D1>{D1(static_cast<double>(qo[0])), D1(static_cast<double>(qo[1])), D1(static_cast<double>(qo[2]))};
  for (int m = 0; m < 9; ++m) D1p.R[m] = D1(m % 4 == 0 ? 1.0 : 0.0);
  D2p.p = V3<D1>{D1(static_cast<double>(G2.p.x)), D1(static_cast<double>(G2.p.y)), D1(static_cast<double>(G2.p.z))};
  for (int m = 0; m < 9; ++m) D2p.R[m] = D1(static_cast<double>(G2.R[m]));
  const double sz1[3] = {o.radius, 0.0, 0.0};
  const double sz2[3] = {static_cast<double>(V[MD::O_GEOM + 15 * gi]), static_cast<double>(V[MD::O_GEOM + 15 * gi + 1]),
                         static_cast<double>(V[MD::O_GEOM + 15 * gi + 2])};
  D1p.p.x.d[0] = dir == 0 ? 1.0 : 0.0; D1p.p.y.d[0] = dir == 1 ? 1.0 : 0.0; D1p.p.z.d[0] = dir == 2 ? 1.0 : 0.0;
  D2p.p.x.d[0] = dir == 3 ? 1.0 : 0.0; D2p.p.y.d[0] = dir == 4 ? 1.0 : 0.0; D2p.p.z.d[0] = dir == 5 ? 1.0 : 0.0;
  for (int i = 0; i < 3; ++i)   // R2 + [dphi]x R2: row i of [dphi]x is (0, -dz, dy), (dz, 0, -dx), (-dy, dx, 0)
    for (int j = 0; j < 3; ++j) {
      double dr = 0.0;
      if (dir >= 6) {
        const double Rc[3] = {static_cast<double>(G2.R[j]), static_cast<double>(G2.R[3 + j]), static_cast<double>(G2.R[6 + j])};
        if (i == 0) dr = dir == 8 ? -Rc[1] : (dir == 7 ? Rc[2] : 0.0);
        else if (i == 1) dr = dir == 8 ? Rc[0] : (dir == 6 ? -Rc[2] : 0.0);
        else dr = dir == 7 ? -Rc[0] : (dir == 6 ? Rc[1] : 0.0);
      }
      D2p.R[3 * i + j].d[0] = dr;
    }
  PreContact<D1> all[1];
  const int n = js::soft::x14::collide14<D1, double>(all, o.margin, 2, D1p, sz1, t2, D2p, sz2);
  int k0 = -1;
  for (int m = 0; m < n; ++m)
    if (all[m].slot == slot) k0 = m;
  if (dir == 0) col[0] = k0 < 0 ? 0.0 : 1.0;   // (the collider branches on values only: every direction finds the slot or none does)
  if (k0 < 0) return;
  const PreContact<D1>& p1 = all[k0];
  const D1 out[10] = {p1.dist, p1.pos.x, p1.pos.y, p1.pos.z, p1.normal.x, p1.normal.y, p1.normal.z, p1.tangent.x, p1.tangent.y, p1.tangent.z};
  for (int i = 0; i < 10; ++i) {
    if (dir == 0) col[1 + i] = out[i].v;
    col[11 + 10 * dir + i] = out[i].d[0];
  }
}

// the contact's geometry from its collider columns col (r14_obj_col's; false when the slot was not reproduced) and its three channels'
// relative point velocities dP[x] = P_body - P_object: the body's twists the tree's (x = 0 its lam, 1 its a, 2 its v), the object's ch[x]
// (its linear velocity in the world, its angular velocity in its own frame)
template <class T> struct ObjConGeo {
  int b2;
  const double* dcol;   // the collider's derivatives [9][10]
  js::soft::GeomPose<T> G2;
  js::soft::V3<T> nrm, tng, F3[3];
  T dist, pp[3], Ro[9], dO[3], om[3][3], Om[3][3], dP[3][3];
};
template <class T>
DN_HOST_DEVICE inline bool r14_obj_geo(const Tree14<T>& s, const T* V, const T* qo, int gi, const double* col, const T (*ch)[6], ObjConGeo<T>& g) {
  using namespace js::soft;
  if (col[0] == 0.0) return false;
  const int b2 = X14T(GBody)[gi];
  g.b2 = b2;
  r14_geom_pose(s, V, gi, g.G2);
  g.dcol = col + 11;
  g.nrm = V3<T>{T(col[5]), T(col[6]), T(col[7])};
  g.tng = V3<T>{T(col[8]), T(col[9]), T(col[10])};
  make_frame(g.nrm, g.tng, g.F3);
  g.dist = T(col[1]);
  T* pp = g.pp;
  pp[0] = T(col[2]); pp[1] = T(col[3]); pp[2] = T(col[4]);
  // the object's rotation and lever arm
  T qn[4] = {qo[3], qo[4], qo[5], qo[6]};
  quat_normalize(qn);
  quat_to_mat(qn, g.Ro);
  for (int i = 0; i < 3; ++i) g.dO[i] = pp[i] - qo[i];
  T uo[3][3];   // per channel the object's linear twist; om its angular (own frame), Om the world angular
  for (int x = 0; x < 3; ++x)
    for (int i = 0; i < 3; ++i) { uo[x][i] = ch[x][i]; g.om[x][i] = ch[x][3 + i]; }
  for (int x = 0; x < 3; ++x) mv(g.Ro, g.om[x], g.Om[x]);
  for (int x = 0; x < 3; ++x) {
    const T* wx = x == 0 ? s.lw[b2] : (x == 1 ? s.wa[b2] : s.w[b2]);
    const T* vx = x == 0 ? s.lo[b2] : (x == 1 ? s.voa[b2] : s.vo[b2]);
    const T d[3] = {pp[0] - s.xpos[b2][0], pp[1] - s.xpos[b2][1], pp[2] - s.xpos[b2][2]};
    T wd[3], od3[3];
    crs(wx, d, wd);
    crs(g.Om[x], g.dO, od3);
    for (int i = 0; i < 3; ++i) g.dP[x][i] = (vx[i] + wd[i]) - (uo[x][i] + od3[i]);
  }
  return true;
}

// the deposits of an object-body contact's cotangents (ObjConGeo g): Wv[x] the channels' direction-weighted cotangent vectors
// (sum_j co_j[x] d_j over its rows), fbar the frame's cotangent, distb the distance's. The body side's (b2) into dep[0], the object
// side's into od [12] (its centre 3, its rotation 3 right-trivialised, its velocity 6 from the v channel), the collider's reverse
// through its columns (r14_obj_col)
template <class T>
DN_HOST_DEVICE inline void r14_obj_deposit(const Tree14<T>& s, const ObjConGeo<T>& g, const T (*Wv)[3], const js::soft::V3<T>* fbarc, T distb,
                                           int* bodies, T (*dep)[kMsg], T* od) {
  using namespace js::soft;
  using V3T = V3<T>;
  const int b2 = g.b2;
  const T* pp = g.pp;
  bodies[0] = b2; bodies[1] = 0;
  for (int sd = 0; sd < 2; ++sd)
    for (int m = 0; m < kMsg; ++m) dep[sd][m] = T(0);
  for (int m = 0; m < 12; ++m) od[m] = T(0);
  T pbar[3] = {T(0), T(0), T(0)};
  {   // the body side (b2): r14_contact's side 0
    const T d[3] = {pp[0] - s.xpos[b2][0], pp[1] - s.xpos[b2][1], pp[2] - s.xpos[b2][2]};
    T* og = dep[0];
    const int wo[3] = {kMLW, kMWA, kMW}, vo[3] = {kMLO, kMVOA, kMVO};
    T xbb[3] = {T(0), T(0), T(0)};
    for (int x = 0; x < 3; ++x) {
      const T* wx = x == 0 ? s.lw[b2] : (x == 1 ? s.wa[b2] : s.w[b2]);
      add3(og + vo[x], Wv[x]);
      add_crs(og + wo[x], d, Wv[x]);
      T t3[3];
      crs(Wv[x], wx, t3);
      add3(pbar, t3);
      for (int i = 0; i < 3; ++i) xbb[i] = xbb[i] - t3[i];
    }
    add3(og + kMF, xbb);
    const T xo[3] = {s.xpos[b2][0] - s.xpos[1][0], s.xpos[b2][1] - s.xpos[1][1], s.xpos[b2][2] - s.xpos[1][2]};
    add_crs(og + kMT, xo, xbb);
  }
  {   // the object side (sign -1): its centre, rotation and velocity
    for (int x = 0; x < 3; ++x) {
      const T Wx[3] = {T(0) - Wv[x][0], T(0) - Wv[x][1], T(0) - Wv[x][2]};
      T t3[3], dxW[3], RtdxW[3], rot[3];
      crs(Wx, g.Om[x], t3);                     // d/dp [W . (Om x (p - c))] = W x Om
      add3(pbar, t3);
      for (int i = 0; i < 3; ++i) od[i] = od[i] - t3[i];   // the centre as a point
      crs(g.dO, Wx, dxW);
      for (int i = 0; i < 3; ++i) RtdxW[i] = g.Ro[i] * dxW[0] + g.Ro[3 + i] * dxW[1] + g.Ro[6 + i] * dxW[2];   // R' (d x W)
      crs(g.om[x], RtdxW, rot);                 // the rotation (right-trivialised): w x R' (d x W)
      add3(od + 3, rot);
      if (x == 2) { add3(od + 6, Wx); add3(od + 9, RtdxW); }   // the velocity: the linear part W, the angular R' (d x W)
    }
  }
  // the collider's reverse: the frame's cotangent to the normal and tangent hint, then the columns
  V3T fbar[3] = {fbarc[0], fbarc[1], fbarc[2]};
  V3T nb, tb;
  bool tused;
  adj::make_frame_reverse<T>(g.nrm, g.tng, fbar, nb, tb, tused);
  if (!tused) tb = V3T{T(0), T(0), T(0)};
  T inb[9];
  for (int j = 0; j < 9; ++j) {
    const double* d = g.dcol + 10 * j;   // (dist, pos, normal, tangent) along direction j
    inb[j] = T(static_cast<double>(distb) * d[0] + static_cast<double>(pbar[0]) * d[1] + static_cast<double>(pbar[1]) * d[2] +
               static_cast<double>(pbar[2]) * d[3] + static_cast<double>(nb.x) * d[4] + static_cast<double>(nb.y) * d[5] +
               static_cast<double>(nb.z) * d[6] + static_cast<double>(tb.x) * d[7] + static_cast<double>(tb.y) * d[8] +
               static_cast<double>(tb.z) * d[9]);
  }
  for (int i = 0; i < 3; ++i) od[i] = od[i] + inb[i];
  {   // the body geom's pose -> body b2's wrench about O (r14_contact's)
    T* og = dep[0];
    const T xg[3] = {inb[3], inb[4], inb[5]}, rg[3] = {inb[6], inb[7], inb[8]};
    add3(og + kMF, xg);
    const T xo[3] = {g.G2.p.x - s.xpos[1][0], g.G2.p.y - s.xpos[1][1], g.G2.p.z - s.xpos[1][2]};
    add_crs(og + kMT, xo, xg);
    add3(og + kMT, rg);
  }
}

// an object-body contact (the record's object contact oc: object k's sphere against body geom gi at the collider's slot, its collider
// columns ocol [oc][kObjColW]): r14_contact's arithmetic with the object as side 1 (r14_obj_geo, the law, r14_obj_deposit). lam's channel is
// the tree's (negated) on the body and c.lam negated on the object, as the shell negates through lam; the object's v channel is its
// velocity after the impact impulse (vp)
template <class T>
DN_HOST_DEVICE inline bool r14_obj_contact(const Tree14<T>& s, const T* V, const ObjAdj<T>& c, const double* pk, const double* ocol, int oc,
                                           int row0, const unsigned* zone, int* bodies, T (*dep)[kMsg], T* od) {
  using namespace js::soft;
  using V3T = V3<T>;
  const int k = c.c_k[oc];
  const O::Params o = O::body_params(O::unpack(pk + k * OX::kPk));   // (its body pairs')
  T ch[3][6];
  for (int i = 0; i < 6; ++i) { ch[0][i] = T(0) - c.lam[k][i]; ch[1][i] = c.a[k][i]; ch[2][i] = c.vp[k][i]; }
  ObjConGeo<T> g;
  if (!r14_obj_geo<T>(s, V, c.q[k], c.c_gi[oc], ocol + oc * kObjColW, ch, g)) return false;
  const T dist = g.dist;
  const T (&dP)[3][3] = g.dP;
  const V3T* F3 = g.F3;
  const int b2 = g.b2;
  const int condim = o.condim, ez = c.c_zone[oc];   // ez: an elliptic contact's final zone (-1: pyramidal or condim 1)
  const bool ell = ez >= 0;
  const int nr = ell ? 3 : (condim == 1 ? 1 : 4);
  const T mu = T(o.mu > 1e-5 ? o.mu : 1e-5);
  const T Fm[3][3] = {{F3[0].x, F3[0].y, F3[0].z}, {F3[1].x, F3[1].y, F3[1].z}, {F3[2].x, F3[2].y, F3[2].z}};
  T dr[4][3];
  for (int j = 0; j < nr; ++j) {
    if (condim == 1 || ell) { for (int i = 0; i < 3; ++i) dr[j][i] = Fm[ell ? j : 0][i]; continue; }
    const int kk = 1 + j / 2;
    const T sg = j % 2 == 0 ? mu : -mu;
    for (int i = 0; i < 3; ++i) dr[j][i] = Fm[0][i] + sg * Fm[kk][i];
  }
  // the law (objx14.cuh l2obj_world's): the object's pair parameters, diagA = invweight0[b2] + 1 / m
  const SolParam sp = sol_param(o.solref, o.solimp, o.h);
  const KB kbd = stiffness_damping(sp, false);
  const KBT<T> kb{T(kbd.K), T(kbd.B)};
  const double margind = o.margin - o.gap;
  const T margin = T(margind);
  const T imp5[5] = {T(sp.imp[0]), T(sp.imp[1]), T(sp.imp[2]), T(sp.imp[3]), T(sp.imp[4])};
  const T tran = V[MD::O_BIW + 2 * b2] + T(1.0 / o.mass);
  const T imp = impedance<T, T>(imp5, dist, margin);
  T co[4][3];
  T impb = T(0), distb = T(0);
  if (ell) {
    // the elliptic cone (objx14.cuh l2obj_world's elliptic branch): the frame's three rows, diagA tran each, R0 = regularizer(imp,
    // tran), R1 = R2 = R0 / impratio; the normal row's aref by solref, the tangents' by solreffriction (solref's when (0, 0)). At the
    // record's zone: top, no force; bottom, three quadratic rows (D_j jar_j); the cone zone, the forces f(jar) of newton.h's cone
    // (Dm = D0 / (mu^2 (1 + mu^2)), mu the regularized cone's), whose theta term -sum_j sl_j f_j gives sl's cotangent -f, jar's
    // Hc sl (df / djar = -Hc, the cone Hessian), and D0's F / D0 (f is linear in D0)
    const double* ref = (o.solreffriction[0] != 0.0 || o.solreffriction[1] != 0.0) ? o.solreffriction : o.solref;
    const KB kfd = stiffness_damping(sol_param(ref, o.solimp, o.h), true);
    const KBT<T> kbj[3] = {kb, KBT<T>{T(kfd.K), T(kfd.B)}, KBT<T>{T(kfd.K), T(kfd.B)}};
    const T ir = T(MD::IMPRATIO > kMinVal ? MD::IMPRATIO : kMinVal);
    const T R0 = regularizer<T, T>(imp, tran), R1 = R0 / ir;
    const T Dj[3] = {T(1) / R0, T(1) / R1, T(1) / R1};
    T sl[3], jar[3], arj[3];
    for (int j = 0; j < 3; ++j) {
      sl[j] = dot3(dr[j], dP[0]);
      arj[j] = reference_accel<T, T>(kbj[j], imp, dot3(dr[j], dP[2]), dist, margin);
      jar[j] = dot3(dr[j], dP[1]) - arj[j];
      co[j][0] = co[j][1] = co[j][2] = T(0);
    }
    T Rb0 = T(0);   // R0's cotangent (R1 = R2 = R0 / impratio)
    if (ez == 1) {
      for (int j = 0; j < 3; ++j) {
        co[j][0] = Dj[j] * jar[j]; co[j][1] = Dj[j] * sl[j];
        const T arb = -Dj[j] * sl[j];
        co[j][2] = -kbj[j].B * arb;
        impb = impb - kbj[j].K * (dist - margin) * arb;
        distb = distb - kbj[j].K * imp * arb;
        const T Rbj = -Dj[j] * Dj[j] * (sl[j] * jar[j]);
        Rb0 = Rb0 + (j == 0 ? Rbj : Rbj / ir);
      }
    } else if (ez == 2) {
      const T cm = c.c_cmu[oc], fr = mu;
      const T U1 = jar[1] * fr, U2 = jar[2] * fr, N = jar[0] * cm;
      const T Tn = sqrt(U1 * U1 + U2 * U2);
      const T Dm = Dj[0] / (cm * cm * (T(1) + cm * cm));
      const T f0 = -Dm * (N - cm * Tn) * cm;
      const T f[3] = {f0, -f0 / Tn * U1 * fr, -f0 / Tn * U2 * fr};
      T Hh[9];   // the cone Hessian (objx14.cuh ObjSolve::cones', newton.h's)
      {
        const T U[3] = {N, U1, U2};
        T scl = -cm / Tn;
        Hh[0] = T(1);
        for (int j = 1; j < 3; ++j) Hh[j] = scl * U[j];
        scl = cm * N / (Tn * Tn * Tn);
        for (int a = 1; a < 3; ++a)
          for (int j = a; j < 3; ++j) Hh[a * 3 + j] = scl * U[j] * U[a];
        scl = cm * cm - cm * N / Tn;
        for (int j = 1; j < 3; ++j) Hh[j * 4] = Hh[j * 4] + scl;
        for (int a = 0; a < 3; ++a) {
          scl = Dm * (a == 0 ? cm : fr);
          for (int j = a; j < 3; ++j) Hh[a * 3 + j] = Hh[a * 3 + j] * scl * (j == 0 ? cm : fr);
        }
        for (int a = 0; a < 3; ++a)
          for (int j = a + 1; j < 3; ++j) Hh[j * 3 + a] = Hh[a * 3 + j];
      }
      T F = T(0);
      for (int j = 0; j < 3; ++j) F = F - sl[j] * f[j];
      for (int j = 0; j < 3; ++j) {
        T jb = T(0);
        for (int m = 0; m < 3; ++m) jb = jb + Hh[j * 3 + m] * sl[m];
        co[j][0] = T(0) - f[j]; co[j][1] = jb;
        const T arb = T(0) - jb;
        co[j][2] = -kbj[j].B * arb;
        impb = impb - kbj[j].K * (dist - margin) * arb;
        distb = distb - kbj[j].K * imp * arb;
      }
      Rb0 = T(0) - Dj[0] * F;   // dF/dR0 = dF/dD0 dD0/dR0 = (F / D0)(-D0^2)
    }
    impb = impb + Rb0 * (-tran / (imp * imp));
  } else {
    T D, cR, dA;
    if (condim == 1) { dA = tran; cR = T(1); D = T(1) / regularizer<T, T>(imp, dA); }
    else {
      dA = tran + mu * mu * tran;
      const T R0 = regularizer<T, T>(imp, dA);
      const T Rpy = pyramid_regularizer<T, T>(R0, mu, T(MD::IMPRATIO));
      cR = Rpy / R0;
      D = T(1) / Rpy;
    }
    T Db = T(0);
    for (int j = 0; j < nr; ++j) {
      co[j][0] = co[j][1] = co[j][2] = T(0);
      if (!zone_on<T>(zone, row0 + j)) continue;
      const T sl = dot3(dr[j], dP[0]), t = dot3(dr[j], dP[1]), vel = dot3(dr[j], dP[2]);
      const T aref = reference_accel<T, T>(kb, imp, vel, dist, margin);
      const T e = t - aref;
      Db = Db + sl * e;
      co[j][0] = D * e; co[j][1] = D * sl;
      const T arb = -D * sl;
      co[j][2] = -kb.B * arb;
      impb = impb - kb.K * (dist - margin) * arb;
      distb = distb - kb.K * imp * arb;
    }
    const T Rb = -D * D * Db;
    impb = impb + Rb * cR * (-dA / (imp * imp));
  }
  distb = distb + impb * adj::impedance_dpos<T, T>(imp5, dist, margin);
  T Wv[3][3];
  V3T fbar[3] = {V3T{T(0), T(0), T(0)}, V3T{T(0), T(0), T(0)}, V3T{T(0), T(0), T(0)}};
  for (int x = 0; x < 3; ++x) for (int i = 0; i < 3; ++i) Wv[x][i] = T(0);
  for (int j = 0; j < nr; ++j) {
    for (int x = 0; x < 3; ++x)
      for (int i = 0; i < 3; ++i) Wv[x][i] = Wv[x][i] + co[j][x] * dr[j][i];
    T g3[3] = {T(0), T(0), T(0)};
    for (int x = 0; x < 3; ++x) for (int i = 0; i < 3; ++i) g3[i] = g3[i] + co[j][x] * dP[x][i];
    if (ell) {   // row j is the frame's row j
      fbar[j] = V3T{fbar[j].x + g3[0], fbar[j].y + g3[1], fbar[j].z + g3[2]};
      continue;
    }
    fbar[0] = V3T{fbar[0].x + g3[0], fbar[0].y + g3[1], fbar[0].z + g3[2]};
    if (condim != 1) {
      const int kk = 1 + j / 2;
      const T sg = j % 2 == 0 ? mu : -mu;
      fbar[kk] = V3T{fbar[kk].x + sg * g3[0], fbar[kk].y + sg * g3[1], fbar[kk].z + sg * g3[2]};
    }
  }
  r14_obj_deposit<T>(s, g, Wv, fbar, distb, bodies, dep, od);
  return true;
}
#endif

// the rows' VALUE F_rows from the tree's state (the same recomputation as the reverse; the self-check differentiates it in Dual)
template <class T>
DN_HOST_DEVICE inline T rows14_value(const Tree14<T>& s, const T* V, int ncon, const int* con_pair, const int* con_slot,
                                          const unsigned* zone, int* ok) {
  using namespace js::soft;
  T F = T(0);
  int r = 0;
  for (int l = 0; l < MD::NLIM; ++l) {
    const T* lv = V + MD::O_LIM + 12 * l;
    const int dof = X14T(LimDof)[l];
    const T c = lv[0], q = c * s.q[X14T(LimQadr)[l]], margin = lv[3], diagA = lv[4];
    for (int side = -1; side <= 1; side += 2) {
      const T dist = side < 0 ? q - lv[1] : lv[2] - q;
      if (!(dist < margin)) continue;
      if (zone_on<T>(zone, r)) {
        const KBT<T> kb{lv[5], lv[6]};
        const T imp5[5] = {lv[7], lv[8], lv[9], lv[10], lv[11]};
        const T Jd = side < 0 ? c : -c;
        const T imp = impedance<T, T>(imp5, dist, margin), D = T(1) / regularizer<T, T>(imp, diagA);
        const T aref = reference_accel<T, T>(kb, imp, Jd * s.v[dof], dist, margin);
        F = F + D * (Jd * s.lam[dof]) * (Jd * s.a[dof] - aref);
      }
      ++r;
    }
  }
  for (int c = 0; c < ncon; ++c) {
    const int pr = con_pair[c], slot = con_slot[c];
    const int g1 = X14T(PG1)[pr], g2 = X14T(PG2)[pr], t1 = X14T(GType)[g1], t2 = X14T(GType)[g2];
    const int bod[2] = {X14T(GBody)[g2], X14T(GBody)[g1]};
    GeomPose<T> G1, G2;
    r14_geom_pose(s, V, g1, G1);
    r14_geom_pose(s, V, g2, G2);
    const T* pv = V + MD::O_PAIR + 10 * pr;
    const T mu0 = pv[0], mu = mu0 < T(1e-5) ? T(1e-5) : mu0, margin = pv[1], gap = pv[2];
    const T sz1[3] = {V[MD::O_GEOM + 15 * g1], V[MD::O_GEOM + 15 * g1 + 1], V[MD::O_GEOM + 15 * g1 + 2]};
    const T sz2[3] = {V[MD::O_GEOM + 15 * g2], V[MD::O_GEOM + 15 * g2 + 1], V[MD::O_GEOM + 15 * g2 + 2]};
    PreContact<T> all[4];
    const int n = js::soft::x14::collide14<T, T>(all, margin + gap, t1, G1, sz1, t2, G2, sz2,
                                                 D16_X14_BOXES ? slot : -1);
    int k0 = -1;
    for (int k = 0; k < n; ++k)
      if (all[k].slot == slot) k0 = k;
    if (k0 < 0) { *ok = 0; return F; }
    V3<T> F3[3];
    make_frame(all[k0].normal, all[k0].tangent, F3);
    const T pp[3] = {all[k0].pos.x, all[k0].pos.y, all[k0].pos.z}, dist = all[k0].dist;
    T dP[3][3];
    for (int x = 0; x < 3; ++x) {
      T P2[2][3];
      for (int sd = 0; sd < 2; ++sd) {
        const int b = bod[sd];
        if (b == 0) { for (int i = 0; i < 3; ++i) P2[sd][i] = T(0); continue; }
        const T* wx = x == 0 ? s.lw[b] : (x == 1 ? s.wa[b] : s.w[b]);
        const T* vx = x == 0 ? s.lo[b] : (x == 1 ? s.voa[b] : s.vo[b]);
        const T d[3] = {pp[0] - s.xpos[b][0], pp[1] - s.xpos[b][1], pp[2] - s.xpos[b][2]};
        T wd[3];
        crs(wx, d, wd);
        for (int i = 0; i < 3; ++i) P2[sd][i] = vx[i] + wd[i];
      }
      for (int i = 0; i < 3; ++i) dP[x][i] = P2[0][i] - P2[1][i];
    }
    const int condim = X14T(PCondim)[pr], nr = condim == 1 ? 1 : 4;
    const KBT<T> kb{pv[3], pv[4]};
    const T imp5[5] = {pv[5], pv[6], pv[7], pv[8], pv[9]};
    const T tran = V[MD::O_BIW + 2 * bod[1]] + V[MD::O_BIW + 2 * bod[0]];
    const T imp = impedance<T, T>(imp5, dist, margin);
    T D;
    if (condim == 1) D = T(1) / regularizer<T, T>(imp, tran);
    else D = T(1) / pyramid_regularizer<T, T>(regularizer<T, T>(imp, tran + mu * mu * tran), mu, T(MD::IMPRATIO));
    for (int j = 0; j < nr; ++j, ++r) {
      if (!zone_on<T>(zone, r)) continue;
      T d[3];
      for (int i = 0; i < 3; ++i) {
        const T f0 = i == 0 ? F3[0].x : (i == 1 ? F3[0].y : F3[0].z);
        if (condim == 1) { d[i] = f0; continue; }
        const int kk = 1 + j / 2;
        const T fk = i == 0 ? F3[kk].x : (i == 1 ? F3[kk].y : F3[kk].z);
        d[i] = f0 + (j % 2 == 0 ? mu : -mu) * fk;
      }
      const T sl = dot3(d, dP[0]), t = dot3(d, dP[1]), vel = dot3(d, dP[2]);
      F = F + D * sl * (t - reference_accel<T, T>(kb, imp, vel, dist, margin));
    }
  }
  return F;
}

// the rows' reverse for one world: limits into qbar / vbar (by master dof, row order), contacts into s.acc (by body, contact
// order). con_pair / con_slot [ncon]: the tape's contacts; zone: the tape's zone words. Call between tree14's LOCAL and UP.
template <class T>
DN_HOST_DEVICE inline void rows14_vjp(Tree14<T>& s, Rows14<T>& w, const T* V, int ncon, const D16_IDX_T* con_pair,
                                            const D16_IDX_T* con_slot, int nlim_tape, const unsigned* zone, T* qbar, T* vbar, int lane,
                                            const unsigned* limmask = nullptr
#if defined(D16_X14_OBJ)   // ocol: the object contacts' collider columns' scratch [NCO][kObjColW] (r14_obj_col)
                                            , ObjAdj<T>* oc = nullptr, const double* opk = nullptr, double* ocol = nullptr
#endif
                                            ) {
  (void)lane;
  // the limit rows in L2's order (lane 0: a short serial scan; <= 60 limits). limmask (the record's, the k_pre14): the forward's
  // decision held, limit l active iff its bit, on its nearer side (one side at most: range > 2 margin, the generator's assert); null: L2's test
  if (lane == 0) {
    int nl = 0;
    for (int l = 0; l < MD::NLIM; ++l) {
      const T* lv = V + MD::O_LIM + 12 * l;
      const T c = lv[0], q = c * s.q[X14T(LimQadr)[l]], margin = lv[3];
      if (limmask) {
        if (((limmask[l >> 5] >> (l & 31)) & 1u) && nl < kMaxLim14) { w.lim_l[nl] = l; w.lim_side[nl++] = q - lv[1] < lv[2] - q ? -1 : 1; }
        continue;
      }
      if (q - lv[1] < margin && nl < kMaxLim14) { w.lim_l[nl] = l; w.lim_side[nl++] = -1; }
      if (lv[2] - q < margin && nl < kMaxLim14) { w.lim_l[nl] = l; w.lim_side[nl++] = 1; }
    }
    w.nlim = nl;
    w.ncon = ncon;
    int r = nl;
#if defined(D16_X14_OBJ)   // an object contact's condim and cone are its object's (the pair code 511 - k is past the law's pair table);
                           // an elliptic one is three one-row hand contacts (objx14.cuh)
    for (int c = 0; c < ncon; ++c) {
      w.crow0[c] = r;
      const int pr = con_pair[c];
      if (pr > OX::kPairBase - OX::KO) {
        const O::Params o = O::body_params(O::unpack(opk + (OX::kPairBase - pr) * OX::kPk));
        r += (o.condim == 1 || o.cone == 1) ? 1 : 4;
      } else {
        r += X14T(PCondim)[pr] == 1 ? 1 : 4;
      }
    }
#elif D16_X14_ROW0_RUN
    (void)r;   // (the batches count the rows: below)
#else
    for (int c = 0; c < ncon; ++c) { w.crow0[c] = r; r += X14T(PCondim)[con_pair[c]] == 1 ? 1 : 4; }
#endif
    w.flags = nl == nlim_tape ? 0 : 2;   // 2: the limit rows differ from the tape's count
  }
  X14_SYNC();
  X14_FOR(i, w.nlim) {
    w.lq[i] = T(0); w.lv[i] = T(0);
    if (zone_on<T>(zone, i)) r14_limit(s, V, w.lim_l[i], w.lim_side[i], &w.lq[i], &w.lv[i]);
  }
  X14_SYNC();
  X14_FOR(d, NV) {   // the limit rows by master dof, in row order
    T sq = T(0), sv = T(0);
    for (int i = 0; i < w.nlim; ++i)
      if (X14T(LimDof)[w.lim_l[i]] == d) { sq = sq + w.lq[i]; sv = sv + w.lv[i]; }
    qbar[d] = qbar[d] + sq;
    vbar[d] = vbar[d] + sv;
  }
#if D16_X14_ROW0_RUN
  int rb = w.nlim;   // the next batch's first row (the same on every lane)
#endif
#if defined(D16_X14_OBJ)   // the object contacts' colliders, a (contact, direction) per lane, before the batches read them
  X14_FOR(e, 9 * oc->nco) {
    const int x = e / 9, k = oc->c_k[x];
    r14_obj_col<T>(s, V, O::body_params(O::unpack(opk + k * OX::kPk)), oc->q[k], oc->c_gi[x], oc->c_slot[x], e % 9, ocol + x * kObjColW);
  }
  X14_SYNC();
#endif
  for (int c0 = 0; c0 < ncon; c0 += kConBatch14) {   // the contacts by batch; each batch's deposits added in contact order
    const int nb = ncon - c0 < kConBatch14 ? ncon - c0 : kConBatch14;
#if defined(D16_X14_OBJ)
    X14_FOR(i, nb) {
      const int pr = con_pair[c0 + i];
      oc->depk[i] = -1;
      if (pr > OX::kPairBase - OX::KO) {   // an object contact: its index in the record's object contacts
        int x = -1, xs = -1;
        for (int m = 0; m < oc->nco; ++m) {
          if (oc->c_hc[m] == c0 + i) x = m;
          else if (oc->c_zone[m] >= 0 && c0 + i > oc->c_hc[m] && c0 + i <= oc->c_hc[m] + 2) xs = m;
        }
        if (x < 0 && xs >= 0) {   // an elliptic contact's second or third hand contact: its first carries its three rows
          w.cb[i][0] = w.cb[i][1] = 0;
        } else if (x < 0 || !r14_obj_contact(s, V, *oc, opk, ocol, x, w.crow0[c0 + i], zone, w.cb[i], w.dep[i], oc->dep[i])) {
          // not found, or its slot not reproduced (r14_obj_contact returns before it writes its bodies and deposits): it deposits
          // nothing, as a body contact that does not reproduce deposits zeros, and the world is flagged. Its bodies were left as the
          // shared buffer held them (a batch's earlier contact, or another kernel's words), and the deposits read and wrote s.acc there
          w.cb[i][0] = w.cb[i][1] = 0;
          w.flags |= 1;
        } else {
          oc->depk[i] = oc->c_k[x];
        }
      } else if (!r14_contact(s, V, pr, con_slot[c0 + i], w.crow0[c0 + i], zone, w.cb[i], w.dep[i])) {
        w.flags |= 1;
      }
    }
    X14_SYNC();
    if (lane == 0)   // the object sides' deposits, in contact order
      for (int i = 0; i < nb; ++i)
        if (oc->depk[i] >= 0)
          for (int m = 0; m < 6; ++m) { oc->qb[oc->depk[i]][m] = oc->qb[oc->depk[i]][m] + oc->dep[i][m]; oc->vb[oc->depk[i]][m] = oc->vb[oc->depk[i]][m] + oc->dep[i][6 + m]; }
#elif D16_X14_ROW0_RUN   // contact c0 + i's first row: the batch's, rb, and its batch predecessors' rows
    X14_FOR(i, nb) {
      int row0 = rb;
      for (int k = 0; k < i; ++k) row0 += X14T(PCondim)[con_pair[c0 + k]] == 1 ? 1 : 4;
      if (!r14_contact(s, V, con_pair[c0 + i], con_slot[c0 + i], row0, zone, w.cb[i], w.dep[i])) w.flags |= 1;
    }
    for (int k = 0; k < nb; ++k) rb += X14T(PCondim)[con_pair[c0 + k]] == 1 ? 1 : 4;
#else
    X14_FOR(i, nb) {
      if (!r14_contact(s, V, con_pair[c0 + i], con_slot[c0 + i], w.crow0[c0 + i], zone, w.cb[i], w.dep[i]))
#if D16_X14_BOXES
        w.flags |= 1 | ((con_slot[c0 + i] & 0xF) << 12) | ((con_pair[c0 + i] & 0x3FF) << 16);   // 1, and which contact: its slot, its pair
#else
        w.flags |= 1;
#endif
    }
#endif
    X14_SYNC();
    X14_FOR(k, kMsg)
      for (int i = 0; i < nb; ++i)
        for (int sd = 0; sd < 2; ++sd)
          if (w.cb[i][sd] != 0) s.acc[w.cb[i][sd]][k] = s.acc[w.cb[i][sd]][k] + w.dep[i][sd][k];
    X14_SYNC();
  }
}

}  // namespace d16::x14adj
