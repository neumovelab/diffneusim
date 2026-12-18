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

namespace d16::x14adj {

#if defined(D16_NV_GT64)   // a body with more limits than the 14x: every limit has a slot, so `nl < kMaxLim14` drops none
constexpr int kMaxCon14 = 64, kMaxLim14 = MD::NLIM, kConBatch14 = 8;
static_assert(kMaxLim14 >= MD::NLIM, "one limit row slot per limit (one side at most: gen14 asserts range > 2 margin)");
#else
constexpr int kMaxCon14 = 64, kMaxLim14 = 64, kConBatch14 = 8;   // contacts reversed 8 at a time (lane = contact)
#endif

template <class T> struct Rows14 {
#if defined(D16_X14_ADJ5) || defined(D16_X14_ADJ_LAYOUT)   // k_adj14 at 5 per SM: the row indices in 16 bits; every read widens to int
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
    const T xo[3] = {GP[sd]->p.x - s.xpos[1][0], GP[sd]->p.y - s.xpos[1][1], GP[sd]->p.z - s.xpos[1][2]};
    add_crs(o + kMT, xo, xgb[sd]);
    add3(o + kMT, rgb[sd]);
  }
  return true;
}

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
                                            const unsigned* limmask = nullptr) {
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
    for (int c = 0; c < ncon; ++c) { w.crow0[c] = r; r += X14T(PCondim)[con_pair[c]] == 1 ? 1 : 4; }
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
  for (int c0 = 0; c0 < ncon; c0 += kConBatch14) {   // the contacts by batch; each batch's deposits added in contact order
    const int nb = ncon - c0 < kConBatch14 ? ncon - c0 : kConBatch14;
    X14_FOR(i, nb) {
      if (!r14_contact(s, V, con_pair[c0 + i], con_slot[c0 + i], w.crow0[c0 + i], zone, w.cb[i], w.dep[i]))
#if D16_X14_BOXES
        w.flags |= 1 | ((con_slot[c0 + i] & 0xF) << 12) | ((con_pair[c0 + i] & 0x3FF) << 16);   // 1, and which contact: its slot, its pair
#else
        w.flags |= 1;
#endif
    }
    X14_SYNC();
    X14_FOR(k, kMsg)
      for (int i = 0; i < nb; ++i)
        for (int sd = 0; sd < 2; ++sd)
          if (w.cb[i][sd] != 0) s.acc[w.cb[i][sd]][k] = s.acc[w.cb[i][sd]][k] + w.dep[i][sd][k];
    X14_SYNC();
  }
}

}  // namespace d16::x14adj
