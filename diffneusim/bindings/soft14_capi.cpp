// D16 14x: the C ABI of the 14x soft law's CPU f64 reference (core/soft/x14/law14.h), for the parity
// tools, the composed gate (soft_substep: one substep with an external generalized force) and the
// GPU gates. The model comes from the law JSON as flat arrays.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "soft/hand.h"
#include "soft/tape.h"
#include "soft/x14/jvp14.h"   // law14.h and its forward-mode derivative (C2 for the 14x)
#include "soft/x14/impact_vjp14.h"   // the impact phase in reverse

using js::soft::x14::Model14;
namespace X = js::soft::x14;

extern "C" {

// bodies: bint [nb][6] = parent, jtype, qadr, dadr, master_qadr, master_dadr; bdbl [nb][24] = coef, axis 3, pos 3, quat 4,
// ipos 3, iquat 4, inertia 3, mass, invweight0 2; dof entries: ent_int [nent][2] = dof, body; ent_coef [nent]
void* s14_new(int nb, int nq, int nv, const int* bint, const double* bdbl, int nent, const int* ent_int, const double* ent_coef,
              const double* armature, const double* damping) {
  Model14* m = new Model14;
  m->nq = nq; m->nv = nv;
  m->bodies.resize(nb);
  for (int b = 0; b < nb; ++b) {
    X::Body14& x = m->bodies[b];
    const int* i = bint + 6 * b;
    const double* d = bdbl + 24 * b;
    x.parent = i[0]; x.jtype = i[1]; x.qadr = i[2]; x.dadr = i[3]; x.master_qadr = i[4]; x.master_dadr = i[5];
    x.coef = d[0];
    std::memcpy(x.axis, d + 1, 3 * sizeof(double)); std::memcpy(x.pos, d + 4, 3 * sizeof(double));
    std::memcpy(x.quat, d + 7, 4 * sizeof(double)); std::memcpy(x.ipos, d + 11, 3 * sizeof(double));
    std::memcpy(x.iquat, d + 14, 4 * sizeof(double)); std::memcpy(x.inertia, d + 18, 3 * sizeof(double));
    x.mass = d[21]; x.invweight0[0] = d[22]; x.invweight0[1] = d[23];
  }
  m->dofs.assign(nv, {});
  for (int e = 0; e < nent; ++e) m->dofs[ent_int[2 * e]].push_back(X::DofEnt{ent_int[2 * e + 1], ent_coef[e]});
  m->armature.assign(armature, armature + nv);
  m->damping.assign(damping, damping + nv);
  m->finalize();
  return m;
}
// the curves of coupled joints (after s14_new): per curve its body, its rows in the table and their number; rows [][6] (curve14.h)
void s14_curves(void* h, int n, const int* body, const int* first, const int* count, const double* rows) {
  Model14& m = *static_cast<Model14*>(h);
  for (int i = 0; i < n; ++i) {
    X::Body14& b = m.bodies[body[i]];
    if (b.master_qadr < 0 || b.coef != 1.0) throw std::runtime_error("s14_curves: a curve is a coupled joint's, whose coef is 1");
    const double* r = rows + js::soft::kCurveWords * first[i];
    b.curve.assign(r, r + js::soft::kCurveWords * count[i]);
  }
}
void s14_free(void* h) { delete static_cast<Model14*>(h); }

// geoms: g_int [ng][2] = body, type; g_dbl [ng][10] = size 3, pos 3, quat 4. pairs: p_int [np][4] = g1, g2, condim, foot (-1);
// p_dbl [np][12] = friction 3, solref 2, solimp 5, margin, gap. limits: l_int [nl][2] = dof, qadr; l_dbl [nl][13] = coef,
// range 2, solref 2, solimp 5, margin, diagA. springs: s_int [ns][2] = dof, qadr; s_dbl [ns][2] = k, rest. ball_rom: r_int
// [nr][2] = qadr, dadr; r_dbl [nr][12] = lo 3, hi 3, d_lim 3, exp_a, exp_w, beta. opt_d [7] = gravity 3, timestep, impratio,
// tolerance, ls_tolerance; opt_i [3] = iterations, ls_iterations, nsub
void s14_law(void* h, int ng, const int* g_int, const double* g_dbl, int np, const int* p_int, const double* p_dbl, int nl,
             const int* l_int, const double* l_dbl, int ns, const int* s_int, const double* s_dbl, int nr, const int* r_int,
             const double* r_dbl, const double* opt_d, const int* opt_i) {
  Model14& m = *static_cast<Model14*>(h);
  m.geoms.resize(ng);
  for (int g = 0; g < ng; ++g) {
    js::soft::SoftGeom& x = m.geoms[g];
    x.body = g_int[2 * g]; x.type = g_int[2 * g + 1];
    std::memcpy(x.size, g_dbl + 10 * g, 3 * sizeof(double)); std::memcpy(x.pos, g_dbl + 10 * g + 3, 3 * sizeof(double));
    std::memcpy(x.quat, g_dbl + 10 * g + 6, 4 * sizeof(double));
  }
  m.pairs.resize(np);
  for (int p = 0; p < np; ++p) {
    js::soft::SoftPair& x = m.pairs[p];
    x.g1 = p_int[4 * p]; x.g2 = p_int[4 * p + 1]; x.condim = p_int[4 * p + 2]; x.foot = p_int[4 * p + 3];
    const double* d = p_dbl + 12 * p;
    std::memcpy(x.friction, d, 3 * sizeof(double)); std::memcpy(x.solref, d + 3, 2 * sizeof(double));
    std::memcpy(x.solimp, d + 5, 5 * sizeof(double)); x.margin = d[10]; x.gap = d[11];
  }
  m.limits.resize(nl);
  for (int l = 0; l < nl; ++l) {
    X::Limit14& x = m.limits[l];
    x.dof = l_int[2 * l]; x.qadr = l_int[2 * l + 1];
    const double* d = l_dbl + 13 * l;
    x.coef = d[0]; x.range[0] = d[1]; x.range[1] = d[2];
    std::memcpy(x.solref, d + 3, 2 * sizeof(double)); std::memcpy(x.solimp, d + 5, 5 * sizeof(double));
    x.margin = d[10]; x.diagA = d[11];
  }
  m.springs.resize(ns);
  for (int s = 0; s < ns; ++s) m.springs[s] = X::Spring14{s_int[2 * s], s_int[2 * s + 1], s_dbl[2 * s], s_dbl[2 * s + 1]};
  m.roms.resize(nr);
  for (int r = 0; r < nr; ++r) {
    X::BallRom14& x = m.roms[r];
    x.qadr = r_int[2 * r]; x.dadr = r_int[2 * r + 1];
    const double* d = r_dbl + 12 * r;
    std::memcpy(x.lo, d, 3 * sizeof(double)); std::memcpy(x.hi, d + 3, 3 * sizeof(double));
    std::memcpy(x.d_lim, d + 6, 3 * sizeof(double));
    x.exp_a = d[9]; x.exp_w = d[10]; x.beta = d[11];
  }
  std::memcpy(m.gravity, opt_d, 3 * sizeof(double));
  m.timestep = opt_d[3]; m.impratio = opt_d[4]; m.tolerance = opt_d[5]; m.ls_tolerance = opt_d[6];
  m.iterations = opt_i[0]; m.ls_iterations = opt_i[1]; m.nsub = opt_i[2];
#if defined(D16_ROM_KNEE_REFSAFE)   // X14_ROM_KNEE="refsafe": each ball_rom's knee, from its body's invweight0 and the timestep set above
  for (X::BallRom14& x : m.roms) x.knee = X::rom_knee14(m, x);
#endif
}

// the hinges' exponential springs (the law's passive.hinge_exp), after s14_law (their knees take its timestep): x_int [n][2] = dof,
// qadr; x_dbl [n][9] = two terms (sigma, a, w, theta), the dof's invweight0
void s14_hinge_exp(void* h, int n, const int* x_int, const double* x_dbl) {
  Model14& m = *static_cast<Model14*>(h);
  m.hinges.resize(n);
  for (int k = 0; k < n; ++k) {
    X::HingeExp14& x = m.hinges[k];
    x.dof = x_int[2 * k]; x.qadr = x_int[2 * k + 1];
    const double* d = x_dbl + 9 * k;
    x.iw = d[8];
    for (int t = 0; t < 2; ++t) {
      x.sg[t] = d[4 * t]; x.a[t] = d[4 * t + 1]; x.w[t] = d[4 * t + 2]; x.th[t] = d[4 * t + 3];
      x.knee[t] = X::exp_knee14(x.a[t], x.w[t], x.iw, m.timestep);
    }
  }
}

// the smooth terms at one state: xpos [nb][3], xquat [nb][4], xipos [nb][3], M [nv][nv], bias, passive, qfrc_smooth,
// qacc_smooth [nv]; tau_ext [nv] or null
void s14_smooth(void* h, const double* qpos, const double* qvel, const double* tau_ext, double* xpos, double* xquat, double* xipos,
                double* M, double* bias, double* passive, double* qfrc_smooth, double* qacc_smooth) {
  const Model14& m = *static_cast<Model14*>(h);
  X::Smooth14 o;
  X::smooth(m, qpos, qvel, tau_ext, o);
  for (size_t b = 0; b < o.X.size(); ++b) {
    for (int k = 0; k < 3; ++k) { xpos[3 * b + k] = o.X[b].xpos[k]; xipos[3 * b + k] = o.X[b].xipos[k]; }
    for (int k = 0; k < 4; ++k) xquat[4 * b + k] = o.X[b].xquat[k];
  }
  std::memcpy(M, o.M.data(), o.M.size() * sizeof(double));
  for (int i = 0; i < m.nv; ++i) { bias[i] = o.bias[i]; passive[i] = o.passive[i]; qfrc_smooth[i] = o.qfrc_smooth[i];
                                   qacc_smooth[i] = o.qacc_smooth[i]; }
}

// the contacts and rows at one state (cap rows / contacts at most; returns nefc, or -1 if over cap): type, id, J [cap][nv],
// pos, margin, diagA, aref, R, D; contacts: con_int [cap][3] = pair, slot, condim; con_dbl [cap][13] = dist, pos 3, frame 9
int s14_rows(void* h, const double* qpos, const double* qvel, double foot_friction, int cap, int* type, int* id, double* J,
             double* pos, double* margin, double* diagA, double* aref, double* R, double* D, int* ncon, int* con_int,
             double* con_dbl) {
  const Model14& m = *static_cast<Model14*>(h);
  std::vector<X::Pose14<double>> Xs;
  X::fk(m, qpos, Xs);
  std::vector<js::soft::SoftContact<double>> con;
  X::collide_all14(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()),
                        Xs.data(), foot_friction, con);
  js::soft::Rows<double> rows;
  X::make_rows(m, Xs, con, qpos, qvel, rows);
  if (rows.n > cap || static_cast<int>(con.size()) > cap) return -1;
  for (int r = 0; r < rows.n; ++r) {
    type[r] = rows.type[r]; id[r] = rows.id[r]; pos[r] = rows.pos[r]; margin[r] = rows.margin[r]; diagA[r] = rows.diagA[r];
    aref[r] = rows.aref[r]; R[r] = rows.R[r]; D[r] = rows.D[r];
  }
  std::memcpy(J, rows.J.data(), rows.J.size() * sizeof(double));
  *ncon = static_cast<int>(con.size());
  for (size_t c = 0; c < con.size(); ++c) {
    con_int[3 * c] = con[c].pair; con_int[3 * c + 1] = con[c].slot; con_int[3 * c + 2] = con[c].condim;
    double* d = con_dbl + 13 * c;
    d[0] = con[c].dist; d[1] = con[c].pos.x; d[2] = con[c].pos.y; d[3] = con[c].pos.z;
    for (int k = 0; k < 3; ++k) { d[4 + 3 * k] = con[c].frame[k].x; d[5 + 3 * k] = con[c].frame[k].y; d[6 + 3 * k] = con[c].frame[k].z; }
  }
  return rows.n;
}

// the entry point: one substep from (qpos, qvel, warm) with the external
// generalized force tau_ext [nv] added to qfrc_smooth as k_pre adds it; outputs to qpos1 / qvel1 / warm1 (inputs untouched);
// stats [9] = ncon, nefc, nlim, niter, warm_used, ran_out, then the impact phase's rounds, the contacts left closing at its cap and the
// objects solved with the body (all three 0 without objects). foot_friction < 0: the exported values.
// With objects (s14_objects) the state is the body's then the objects' (nq_all, nv_all; tau_ext stays the body's [nv]); an object
// touching only the floor takes its own substep after the body's, one touching the body is solved with it (law14.h
// substep_with_objects, docs/free-objects.md). active [nobj] (null: all) masks them.
void soft_substep_active(void* h, const double* qpos, const double* qvel, const double* warm, const double* tau_ext, double foot_friction,
                         const unsigned char* active, double* qpos1, double* qvel1, double* warm1, int* stats) {
  const Model14& m = *static_cast<Model14*>(h);
  std::memcpy(qpos1, qpos, m.nq_all() * sizeof(double));
  std::memcpy(qvel1, qvel, m.nv_all() * sizeof(double));
  std::memcpy(warm1, warm, m.nv_all() * sizeof(double));
  // with objects, their pairs decide the islands (an object touching the body is solved with it); without, substep() alone
  X::Impact14 imp;
  int ncoupled = 0;
  const X::Stats14 st = m.objects.empty() ? X::substep(m, qpos1, qvel1, warm1, tau_ext, foot_friction)
                                          : X::substep_with_objects(m, qpos1, qvel1, warm1, tau_ext, foot_friction, active, &ncoupled, &imp);
  stats[0] = st.ncon; stats[1] = st.nefc; stats[2] = st.nlim; stats[3] = st.niter; stats[4] = st.warm_used; stats[5] = st.ran_out;
  stats[6] = imp.rounds; stats[7] = imp.ncapped; stats[8] = ncoupled;
}
void soft_substep(void* h, const double* qpos, const double* qvel, const double* warm, const double* tau_ext, double foot_friction,
                  double* qpos1, double* qvel1, double* warm1, int* stats) {
  soft_substep_active(h, qpos, qvel, warm, tau_ext, foot_friction, nullptr, qpos1, qvel1, warm1, stats);
}

// the free objects, after the body (s14_new): gtype [nobj] (kObjSphere, kObjBox); per object mass, the three principal moments
// and the geom's size (sphere: radius; box: half-sizes) [nobj][7]. Replaces any set before.
void s14_objects(void* h, int nobj, const int* gtype, const double* dbl) {
  Model14& m = *static_cast<Model14*>(h);
  m.objects.clear();
  for (int i = 0; i < nobj; ++i) {
    X::Object14 o{};
    o.qadr = m.nq + 7 * i; o.dadr = m.nv + 6 * i; o.gtype = gtype[i];
    const double* d = dbl + 7 * i;
    o.mass = d[0];
    for (int k = 0; k < 3; ++k) { o.inertia[k] = d[1 + k]; o.size[k] = d[4 + k]; }
    if (!(o.gtype == X::kObjSphere || o.gtype == X::kObjBox) || !(o.mass > 0) || !(o.inertia[0] > 0 && o.inertia[1] > 0 && o.inertia[2] > 0))
      throw std::runtime_error("s14_objects: a sphere or a box with a positive mass and principal moments");
    m.objects.push_back(o);
  }
  m.floor_geom = -1;   // the objects' floor: the law's first plane geom (mjGEOM_PLANE)
  for (size_t g = 0; g < m.geoms.size() && m.floor_geom < 0; ++g)
    if (m.geoms[g].type == 0) m.floor_geom = static_cast<int>(g);
}

// the objects' pair parameter sets (diffneusim.objects: object_pairs; law14.h ObjPair14), replacing any set before: ints [np][3] =
// law (0 soft, 1 impact), cone (0 pyramidal, 1 elliptic), condim (1 or 3); dbl [np][20] = friction, solref[2], solreffriction[2], solimp[5],
// margin, gap, impact[3] (the impact law's: approach speed, restitution, friction), then a floor pair's rolling resistance: on (0 / 1), deceleration,
// height, eps
void s14_obj_pairs(void* h, int np, const int* ints, const double* dbl) {
  Model14& m = *static_cast<Model14*>(h);
  m.obj_pairs.clear();
  for (int i = 0; i < np; ++i) {
    X::ObjPair14 p{};
    p.law = ints[3 * i]; p.cone = ints[3 * i + 1]; p.condim = ints[3 * i + 2];
    const double* d = dbl + 20 * i;
    p.friction = d[0];
    for (int k = 0; k < 2; ++k) { p.solref[k] = d[1 + k]; p.solreffriction[k] = d[3 + k]; }
    for (int k = 0; k < 5; ++k) p.solimp[k] = d[5 + k];
    p.margin = d[10]; p.gap = d[11];
    for (int k = 0; k < 3; ++k) p.impact[k] = d[12 + k];
    p.roll_on = d[15] != 0.0 ? 1 : 0; p.roll_decel = d[16]; p.roll_height = d[17]; p.roll_eps = d[18];
    if (!(p.law == X::kLawSoft || p.law == X::kLawImpact) || !(p.cone == X::kConePyramidal || p.cone == X::kConeElliptic) ||
        !(p.condim == 1 || p.condim == 3) || (p.cone == X::kConeElliptic && p.condim != 3) || (p.law == X::kLawImpact && p.cone != X::kConeElliptic))
      throw std::runtime_error("s14_obj_pairs: law soft or impact (impact elliptic), cone pyramidal or elliptic (condim 3), condim 1 or 3");
    m.obj_pairs.push_back(p);
  }
}

// object i's air forces (diffneusim.objects: an object's fluid block; law14.h Object14): a [10] = drag on (0 / 1), its cd, area and
// minimum speed, lift on, its area, radius, maximum coefficient and minimum height, the angular damping
void s14_object_air(void* h, int i, const double* a) {
  Model14& m = *static_cast<Model14*>(h);
  if (i < 0 || i >= static_cast<int>(m.objects.size())) throw std::runtime_error("s14_object_air: an existing object");
  X::Object14& o = m.objects[i];
  o.drag_on = a[0] != 0.0 ? 1 : 0; o.drag_cd = a[1]; o.drag_area = a[2]; o.drag_vmin = a[3];
  o.lift_on = a[4] != 0.0 ? 1 : 0; o.lift_area = a[5]; o.lift_radius = a[6]; o.lift_cmax = a[7]; o.lift_hmin = a[8];
  o.ang_damp = a[9];
}

// the medium's density (the model's option, kg / m^3): the objects' air forces
void s14_density(void* h, double rho) { static_cast<Model14*>(h)->density = rho; }

// object i's floor pair: its pair set (s14_obj_pairs), -1 for none
void s14_object_floor(void* h, int i, int pair) {
  Model14& m = *static_cast<Model14*>(h);
  if (i < 0 || i >= static_cast<int>(m.objects.size()) || pair < -1 || pair >= static_cast<int>(m.obj_pairs.size()))
    throw std::runtime_error("s14_object_floor: an existing object and pair set (-1: none)");
  m.objects[i].floor = pair;
}

// object i's object-body pairs: the n body geoms (indices into the law's geoms) it may touch and each one's pair set
void s14_object_pairs(void* h, int i, int n, const int* geoms, const int* pairs) {
  Model14& m = *static_cast<Model14*>(h);
  if (i < 0 || i >= static_cast<int>(m.objects.size())) throw std::runtime_error("s14_object_pairs: an existing object");
  std::vector<int> g(geoms, geoms + n), pr(pairs, pairs + n);
  for (int k = 0; k < n; ++k)
    if (g[k] <= 0 || g[k] >= static_cast<int>(m.geoms.size()) || m.geoms[g[k]].body <= 0 || pr[k] < 0 ||
        pr[k] >= static_cast<int>(m.obj_pairs.size()))
      throw std::runtime_error("s14_object_pairs: body geoms only (not the world's), each with an existing pair set");
  m.objects[i].body_geoms = g;
  m.objects[i].body_pair = pr;
}

// the pairs of objects: abp [n][3] = a, b (a < b), its pair set; replaces any set before
void s14_objobj(void* h, int n, const int* abp) {
  Model14& m = *static_cast<Model14*>(h);
  m.obj_obj.clear();
  for (int k = 0; k < n; ++k) {
    const X::ObjObj14 oo{abp[3 * k], abp[3 * k + 1], abp[3 * k + 2]};
    if (!(0 <= oo.a && oo.a < oo.b && oo.b < static_cast<int>(m.objects.size())) || oo.pair < 0 || oo.pair >= static_cast<int>(m.obj_pairs.size()))
      throw std::runtime_error("s14_objobj: existing objects a < b and an existing pair set");
    m.obj_obj.push_back(oo);
  }
}

// the joint island at one state (law14.h build_island; for the checks against MuJoCo): dims [5] = n (its dofs), nefc, nefc of the
// body, the coupling contacts, the elliptic contacts; rows J [cap][n], aref, D; the coupling contacts con_int [cap][3] = object, the
// other side (a body geom, or -1 - b for object b), slot and con_dbl [cap][13] = dist, pos 3, frame 9; coupled [nobj] = each object's
// place in the island (-1: not in it); cones [cap][3] = the elliptic contacts' first row, mu, friction. Returns 0, -1 if over cap.
// With no coupling contact the island is the body alone (n = nv, the body's rows).
int s14_island(void* h, const double* qpos, const double* qvel, const unsigned char* active, int cap, int* dims, double* J,
               double* aref, double* D, int* con_int, double* con_dbl, int* coupled, double* cones) {
  const Model14& m = *static_cast<Model14*>(h);
  std::vector<std::vector<X::ObjCon14>> obc;
  const int nc = X::object_body_contacts(m, qpos, active, obc);
  std::vector<double> warm(m.nv_all(), 0.0);
  X::Island14 is;
  X::build_island(m, qpos, qvel, warm.data(), nullptr, -1.0, obc, is, nullptr, X::islands(m, obc).body, true);   // the body's island
  const int nefc = static_cast<int>(is.aref.size()), ncone = static_cast<int>(is.cone_row0.size());
  if (nefc > cap || nc > cap) return -1;
  dims[0] = is.n; dims[1] = nefc; dims[2] = is.nefc_body; dims[3] = nc; dims[4] = ncone;
  std::memcpy(J, is.J.data(), is.J.size() * sizeof(double));
  std::memcpy(aref, is.aref.data(), nefc * sizeof(double));
  std::memcpy(D, is.D.data(), nefc * sizeof(double));
  int c = 0;
  for (size_t i = 0; i < obc.size(); ++i)
    for (const X::ObjCon14& oc : obc[i]) {
      const auto& ct = oc.c;
      con_int[3 * c] = static_cast<int>(i); con_int[3 * c + 1] = oc.kind == X::kConBody ? oc.other : -1 - oc.other; con_int[3 * c + 2] = ct.slot;
      double* d = con_dbl + 13 * c;
      d[0] = ct.dist; d[1] = ct.pos.x; d[2] = ct.pos.y; d[3] = ct.pos.z;
      for (int k = 0; k < 3; ++k) { d[4 + 3 * k] = ct.frame[k].x; d[5 + 3 * k] = ct.frame[k].y; d[6 + 3 * k] = ct.frame[k].z; }
      ++c;
    }
  for (size_t i = 0; i < obc.size(); ++i) coupled[i] = -1;
  for (size_t k = 0; k < is.cpl.size(); ++k) coupled[is.cpl[k]] = static_cast<int>(k);
  for (int k = 0; k < ncone; ++k) { cones[3 * k] = is.cone_row0[k]; cones[3 * k + 1] = is.cone_mu[k]; cones[3 * k + 2] = is.cone_fric[k]; }
  return 0;
}

// The impact phase at one state (law14.h impact_phase): qvel1 [nv_all] the velocity after its rounds; out [5] = fired contacts,
// sweeps, converged, rounds, contacts left closing at the cap; p [cap] the impulses (3 per fired contact, round by round); JF
// [cap][nv_all] the fired contacts' frame rows; A [cap * cap] the rounds' J M^-1 J' on the diagonal (3 nfired square); tau [cap / 3]
// each fired contact's touch time (0: the floor's, an object pair's); round, who [cap / 3] each fired contact's round and other side (a
// body geom, -1 the floor, -2 - b object b). Returns the fired
// contacts, -1 if over cap.
int s14_impact(void* h, const double* qpos, const double* qvel, const unsigned char* active, double* qvel1, int* out, double* p, int cap,
               double* JF, double* A, double* tau, int* round, int* who, int* lead) {
  const Model14& m = *static_cast<Model14*>(h);
  std::vector<std::vector<X::ObjCon14>> obc;
  X::object_body_contacts(m, qpos, active, obc);
  std::memcpy(qvel1, qvel, m.nv_all() * sizeof(double));
  X::Impact14 imp;
  X::impact_phase(m, qpos, qvel, active, obc, imp);
  for (size_t k = 0; k < imp.dv.size(); ++k) {   // the velocity after the impact (its dofs: the body's, then 6 per object)
    const int nv = m.nv;
    if (static_cast<int>(k) < nv) qvel1[k] += imp.dv[k];
    else qvel1[m.objects[(k - nv) / 6].dadr + (k - nv) % 6] += imp.dv[k];
  }
  if (static_cast<int>(imp.p.size()) > cap) return -1;
  out[0] = imp.nfired; out[1] = imp.sweeps; out[2] = imp.converged ? 1 : 0; out[3] = imp.rounds; out[4] = imp.ncapped;
  std::memcpy(p, imp.p.data(), imp.p.size() * sizeof(double));
  std::memcpy(tau, imp.tau.data(), imp.tau.size() * sizeof(double));
  std::memcpy(round, imp.round.data(), imp.round.size() * sizeof(int));
  std::memcpy(who, imp.who.data(), imp.who.size() * sizeof(int));
  for (size_t f = 0; f < imp.lead.size(); ++f) lead[f] = imp.lead[f];
  std::memcpy(JF, imp.JF.data(), imp.JF.size() * sizeof(double));
  std::memcpy(A, imp.A.data(), imp.A.size() * sizeof(double));   // [3 nfired][3 nfired], row-major
  return imp.nfired;
}

// an object's body contact's frame rows at its staged geometry (law14.h obj_body_rows at the staged pos for both sides, as the
// impact phase took every contact before first touch): contact con of object obj in object_body_contacts' order; rows [3][nv_all];
// dist [1] its staged distance. Returns 0, or -1 if there is no such contact or it is an object pair's.
int s14_contact_rows(void* h, const double* qpos, const unsigned char* active, int obj, int con, double* rows, double* dist) {
  const Model14& m = *static_cast<Model14*>(h);
  std::vector<std::vector<X::ObjCon14>> obc;
  X::object_body_contacts(m, qpos, active, obc);
  if (obj < 0 || obj >= static_cast<int>(obc.size()) || con < 0 || con >= static_cast<int>(obc[obj].size())) return -1;
  const X::ObjCon14& oc = obc[obj][con];
  if (oc.kind != X::kConBody) return -1;
  std::vector<X::Pose14<double>> Xs;
  X::fk(m, qpos, Xs);
  std::vector<double> jb(3 * static_cast<size_t>(m.nv));
  const double p[3] = {oc.c.pos.x, oc.c.pos.y, oc.c.pos.z};
  X::obj_body_rows(m, Xs, qpos, obj, oc.other, oc.c.frame, p, p, rows, jb.data());
  dist[0] = oc.c.dist;
  return 0;
}

// The impact phase's first-touch group tolerance (law14.h Model14::touch_gap, touch14.h kTouchGap by default), for a sensitivity check
void s14_set_reposition(void* h, int on) { static_cast<Model14*>(h)->impact_reposition = on != 0; }   // (law14.h impact_reposition)

void s14_set_touch_gap(void* h, double dg) {
  if (!(dg > 0.0)) throw std::runtime_error("s14_set_touch_gap: the tolerance must be positive");
  static_cast<Model14*>(h)->touch_gap = dg;
}

// the Schur fraction below which the impact phase drops a dependent contact of a round (law14.h Model14::impact_merge_tol, the build's
// impact_merge14.h kImpactMergeTol by default; 0: none dropped), for tests that compare the solve with and without it
void s14_set_impact_merge_tol(void* h, double tol) {
  if (!(tol >= 0.0 && tol < 1.0)) throw std::runtime_error("s14_set_impact_merge_tol: the fraction must be in [0, 1)");
  static_cast<Model14*>(h)->impact_merge_tol = tol;
}

// impact_merge14.h's selection alone, in double or (single != 0) in float, as the device runs it: A [3 nf][3 nf] (not changed), depth [nf],
// lead (the slot of the round's leader, or -1); returns the kept contacts' bit mask
unsigned s14_impact_merge_keep(const double* A, int nf, const double* depth, int lead, double tol, int single) {
  if (nf < 1 || nf > js::soft::x14::kMergeMax) throw std::runtime_error("s14_impact_merge_keep: 1 to 20 contacts");
  const int n3 = 3 * nf;
  if (single) {
    std::vector<float> W(A, A + static_cast<size_t>(n3) * n3), d(depth, depth + nf);
    return js::soft::x14::impact_merge_keep<float>(W.data(), nf, d.data(), lead, static_cast<float>(tol));
  }
  std::vector<double> W(A, A + static_cast<size_t>(n3) * n3), d(depth, depth + nf);
  return js::soft::x14::impact_merge_keep<double>(W.data(), nf, d.data(), lead, tol);
}

// the exact Coulomb impulse alone (law14.h coulomb_impulse, impact_phase's tolerance and sweeps): A [3 nf][3 nf], b [3 nf], mu [nf];
// p [3 nf] out. Returns 1 if it converged, 0 if the sweeps ran out; *sweeps the sweeps taken.
int s14_coulomb(int nf, const double* A, const double* b, const double* mu, double* p, int* sweeps) {
  const size_t n3 = 3 * static_cast<size_t>(nf);
  const std::vector<double> Av(A, A + n3 * n3), bv(b, b + n3), mv(mu, mu + nf);
  std::vector<double> pv;
  const int ok = X::coulomb_impulse(Av, bv, mv, pv, 1e-13, 20000, sweeps);
  std::memcpy(p, pv.data(), n3 * sizeof(double));
  return ok;
}

// qpos1 [nq_all] <- qpos moved by dq [nv_all] in its tangent coordinates (law14.h displace: as the integrator moves it by h qvel, h = 1)
void s14_displace(void* h, const double* qpos, const double* dq, double* qpos1) {
  const Model14& m = *static_cast<Model14*>(h);
  std::memcpy(qpos1, qpos, m.nq_all() * sizeof(double));
  X::displace(m, qpos1, dq);
}

// t [nv_all] <- the tangent from q0 to q1 to first order (displace's coordinates): positions and hinges q1 - q0, a quaternion's
// 2 Im(conj(q0) (x) q1)
void s14_qdiff(void* h, const double* q0, const double* q1, double* t) {
  const Model14& m = *static_cast<Model14*>(h);
  auto qd = [](const double* a, const double* b, double* out) {
    const double ca[4] = {a[0], -a[1], -a[2], -a[3]}, bb[4] = {b[0], b[1], b[2], b[3]};
    double r[4];
    js::soft::quat_mul(ca, bb, r);
    for (int k = 0; k < 3; ++k) out[k] = 2.0 * r[1 + k];
  };
  for (int k = 0; k < m.nv_all(); ++k) t[k] = 0.0;
  for (size_t b = 1; b < m.bodies.size(); ++b) {
    const X::Body14& bd = m.bodies[b];
    if (bd.jtype == X::kFree) {
      for (int k = 0; k < 3; ++k) t[bd.dadr + k] = q1[bd.qadr + k] - q0[bd.qadr + k];
      qd(q0 + bd.qadr + 3, q1 + bd.qadr + 3, t + bd.dadr + 3);
    } else if (bd.jtype == X::kBall) {
      qd(q0 + bd.qadr, q1 + bd.qadr, t + bd.dadr);
    } else if (bd.master_dadr < 0) {
      t[bd.dadr] = q1[bd.qadr] - q0[bd.qadr];
    }
  }
  for (size_t i = 0; i < m.objects.size(); ++i) {
    const int qa = m.objects[i].qadr, o = m.nv + 6 * static_cast<int>(i);
    for (int k = 0; k < 3; ++k) t[o + k] = q1[qa + k] - q0[qa + k];
    qd(q0 + qa + 3, q1 + qa + 3, t + o + 3);
  }
}

// The impact phase as a state map (substep_with_objects' first step): qpos1 [nq_all] the positions it leaves (displace(qpos, dq) when
// an event before the substep's start fired and the repositioning is on, else qpos), qvel1 [nv_all] the velocity after its rounds.
// Returns the fired contacts
int s14_impact_state(void* h, const double* qpos, const double* qvel, const unsigned char* active, double* qpos1, double* qvel1) {
  const Model14& m = *static_cast<Model14*>(h);
  std::vector<std::vector<X::ObjCon14>> obc;
  X::object_body_contacts(m, qpos, active, obc);
  X::Impact14 imp;
  X::impact_phase(m, qpos, qvel, active, obc, imp);
  std::memcpy(qpos1, qpos, m.nq_all() * sizeof(double));
  std::memcpy(qvel1, qvel, m.nv_all() * sizeof(double));
  for (size_t k = 0; k < imp.dv.size(); ++k) {
    const int nv = m.nv;
    if (static_cast<int>(k) < nv) qvel1[k] += imp.dv[k];
    else qvel1[m.objects[(k - nv) / 6].dadr + (k - nv) % 6] += imp.dv[k];
  }
  if (imp.moved && m.impact_reposition) X::displace(m, qpos1, imp.dq.data());
  return imp.nfired;
}

// the state map's reverse (core/soft/x14/impact_vjp14.h), the selection held: gq1 [nv_all] the cotangent of qpos1 (tangent
// coordinates at qpos1), gv1 [nv_all] of qvel1; qbar [nv_all] qpos's (tangent coordinates at qpos), vbar [nv_all] qvel's. plant: 0, or
// a test's control (impact_vjp14.h); kinds [3] (or null): the fired contacts separated, sticking and sliding at their impulses.
// Returns the fired contacts
int s14_impact_vjp(void* h, const double* qpos, const double* qvel, const unsigned char* active, const double* gq1, const double* gv1,
                   double* qbar, double* vbar, int plant, int* kinds) {
  const Model14& m = *static_cast<Model14*>(h);
  const int nv = m.nv, n = m.nv_all();
  std::vector<std::vector<X::ObjCon14>> obc;
  X::object_body_contacts(m, qpos, active, obc);
  X::ImpTape14 tp;
  X::impact_tape14(m, qpos, qvel, active, obc, tp);
  auto vidx = [&](int k) { return k < nv ? k : m.objects[(k - nv) / 6].dadr + (k - nv) % 6; };   // impact order -> qvel's
  std::vector<double> gdv(n), qd(n, 0.0), rdq(n, 0.0), qi(n), vi(n);
  for (int k = 0; k < n; ++k) gdv[k] = gv1[vidx(k)];
  if (tp.imp.nfired > 0 && tp.imp.moved && m.impact_reposition) X::displace_vjp14(m, tp.imp.dq.data(), gq1, qd.data(), rdq.data());
  else for (int k = 0; k < n; ++k) qd[k] = gq1[k];
  if (kinds) kinds[0] = kinds[1] = kinds[2] = 0;
  X::impact_vjp14(m, qpos, tp, gdv.data(), rdq.data(), qi.data(), vi.data(), plant, kinds);
  for (int k = 0; k < n; ++k) {
    qbar[k] = qd[k] + qi[k];
    vbar[vidx(k)] = gv1[vidx(k)] + vi[k];
  }
  return tp.imp.nfired;
}

}  // extern "C"

namespace {
void need(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
#if defined(D16_NV_GT64)   // a phase B body: the hand's M block is kernel P's split storage, its map given once by s14_set_split
static std::vector<int> g_split_word;   // per dense packed entry its split word, -1 off the storage (gen_split.py's gSplitWord)
static int g_split_words = -1;
static js::soft::HandLayout hand14_layout(int nv, int nc, int nr, int kdof) {
  need(g_split_words > 0 && static_cast<int>(g_split_word.size()) == nv * (nv + 1) / 2, "hand: a phase B body needs its split map first (s14_set_split)");
  return js::soft::hand_layout(nv, nc, nr, kdof, g_split_words);
}
#endif
}  // namespace

extern "C" {
// D16 14x hand: the CPU reference record of one state (what the 14x k_pre writes; core/soft/hand.h's layout), from law14.h: the
// smooth terms with tau_ext, the contacts and rows, the contact-frame Jacobian on each contact's support. Two 14x rules:
//   support: dof d is in a contact's support iff its driven joints on b2's chain differ from those on b1's (a coupled master
//     can drive a joint on the shared path and another on one branch only; the G1's dof-mask rule would drop it). The shared
//     joints' terms are computed identically on both sides and cancel exactly.
//   limit rows in unit form: a row J = +-c e_m is written as J' = sign(J) e_m with D' = c^2 D and
//     aref' = aref / |c| (the same cost, active test and force J' f'), so the hand's limit row stays a signed unit row.
// rec64 / rec32 [words] (either may be null). Over a capacity the counts carry overflow 1 and the tables stop there.
void s14_hand(void* h, const double* qpos, const double* qvel, const double* tau_ext, double foot_friction, int nc, int nr, int kdof,
              double* rec64, float* rec32) {
  const Model14& m = *static_cast<Model14*>(h);
  const int nv = m.nv, nb = static_cast<int>(m.bodies.size());
#if defined(D16_NV_GT64)
  const js::soft::HandLayout L = hand14_layout(nv, nc, nr, kdof);
#else
  const js::soft::HandLayout L = js::soft::hand_layout(nv, nc, nr, kdof);
#endif
  need(js::soft::hand_layout_ok(L, static_cast<int>(m.pairs.size())), "hand: field widths");
  X::Smooth14 st;
  X::smooth(m, qpos, qvel, tau_ext, st);
  std::vector<js::soft::SoftContact<double>> con;
  X::collide_all14(m.geoms.data(), static_cast<int>(m.geoms.size()), m.pairs.data(), static_cast<int>(m.pairs.size()),
                        st.X.data(), foot_friction, con);
  js::soft::Rows<double> rows;
  X::make_rows(m, st.X, con, qpos, qvel, rows);
  // per body, the (dof, body) entries on its chain
  std::vector<std::vector<long long>> chain(nb);
  for (int d = 0; d < nv; ++d)
    for (const X::DofEnt& e : m.dofs[d])
      for (int b = 1; b < nb; ++b)
        if (m.anc[b][e.body]) chain[b].push_back(static_cast<long long>(d) * 1000 + e.body);
  for (auto& c : chain) std::sort(c.begin(), c.end());
  auto entries_of = [&](int b, int d) {
    std::vector<long long> o;
    if (b <= 0) return o;
    for (long long x : chain[b]) if (x / 1000 == d) o.push_back(x);
    return o;
  };
  std::vector<double> V(L.words, 0.0);
  std::vector<uint32_t> U(L.words, 0u);
  std::vector<char> isint(L.words, 0);
  auto put_u = [&](int w, uint32_t x) { U[w] = x; isint[w] = 1; };
#if defined(D16_NV_GT64)   // M through the split map: an entry off the storage must be an exact zero
  for (int i = 0; i < nv; ++i)
    for (int j = 0; j <= i; ++j) {
      const int w = g_split_word[static_cast<size_t>(i) * (i + 1) / 2 + j];
      const double x = st.M[static_cast<size_t>(i) * nv + j];
      if (w >= 0) V[L.M + w] = x;
      else need(x == 0.0, "hand: an entry of M off the split storage");
    }
  for (int i = 0; i < nv; ++i) { V[L.qfrc + i] = st.qfrc_smooth[i]; V[L.qacc + i] = st.qacc_smooth[i]; }
  for (int k = 0; k < L.n_clamp; ++k) put_u(L.clamp + k, 0u);
#else
  for (int i = 0; i < nv; ++i)
    for (int j = 0; j <= i; ++j) V[L.M + i * (i + 1) / 2 + j] = st.M[static_cast<size_t>(i) * nv + j];
  for (int i = 0; i < nv; ++i) { V[L.qfrc + i] = st.qfrc_smooth[i]; V[L.qacc + i] = st.qacc_smooth[i]; }
  put_u(L.clamp, 0u); put_u(L.clamp + 1, 0u);   // no PD actuators on the 14x
#endif
  const int ncon = static_cast<int>(con.size());
  int nlim = 0;
  for (int r = 0; r < rows.n; ++r) nlim += rows.type[r] == js::soft::kRowLimit;
  const bool ovf = ncon > nc || rows.n > nr;
  const int nc_w = ncon < nc ? ncon : nc;
  int nr_w = rows.n < nr ? rows.n : nr;
  for (int r = 0; r < nr_w; ++r) if (rows.type[r] != js::soft::kRowLimit && rows.id[r] >= nc_w) { nr_w = r; break; }
  put_u(L.counts, static_cast<uint32_t>(nc_w)); put_u(L.counts + 1, static_cast<uint32_t>(nr_w));
  put_u(L.counts + 2, static_cast<uint32_t>(nlim)); put_u(L.counts + 3, ovf ? 1u : 0u);
  {
    double mn = 1e300;
    for (int c = 0; c < nc_w; ++c) {
      const js::soft::SoftPair& pr = m.pairs[con[c].pair];
      const js::soft::SoftGeom &g1 = m.geoms[pr.g1], &g2 = m.geoms[pr.g2];
      if (g1.type != 0 && g2.type != 0) mn = std::min(mn, con[c].dist + g1.size[0] + g2.size[0]);
    }
    V[L.min_nu] = mn >= 1e30 ? INFINITY : mn;
  }
  std::vector<int> row0(ncon, -1);
  for (int r = 0; r < rows.n; ++r)
    if (rows.type[r] != js::soft::kRowLimit && row0[rows.id[r]] < 0) row0[rows.id[r]] = r;
  std::vector<double> jp1(3 * nv), jp2(3 * nv);
  std::vector<uint8_t> dofs(static_cast<size_t>(nc) * kdof, 0xFF);
  for (int c = 0; c < nc_w; ++c) {
    const js::soft::SoftContact<double>& ct = con[c];
    const js::soft::SoftPair& pr = m.pairs[ct.pair];
    const int b1 = m.geoms[pr.g1].body, b2 = m.geoms[pr.g2].body;
    const double p[3] = {ct.pos.x, ct.pos.y, ct.pos.z};
    X::jac(m, st.X, b2, p, jp2.data(), static_cast<double*>(nullptr));
    X::jac(m, st.X, b1, p, jp1.data(), static_cast<double*>(nullptr));
    int nd = 0;
    for (int i = 0; i < nv; ++i) {
      if (entries_of(b2, i) == entries_of(b1, i)) continue;
      need(nd < kdof, "hand: a contact's support exceeds kdof");
      const double dx = jp2[i] - jp1[i], dy = jp2[nv + i] - jp1[nv + i], dz = jp2[2 * nv + i] - jp1[2 * nv + i];
      for (int k = 0; k < 3; ++k)
        V[L.conJ + (c * 3 + k) * kdof + nd] = ct.frame[k].x * dx + ct.frame[k].y * dy + ct.frame[k].z * dz;
      dofs[static_cast<size_t>(c) * kdof + nd] = static_cast<uint8_t>(i);
      ++nd;
    }
    need(row0[c] >= 0 && row0[c] < 256, "hand: contact row0");
    put_u(L.conmeta + c, js::soft::hand_conmeta(ct.pair, ct.slot, ct.condim, row0[c], nd));
    V[L.conmu + c] = ct.mu;
  }
  for (int w4 = 0; w4 < js::soft::tape_ceil(nc * kdof, 4); ++w4) {
    uint32_t x = 0;
    for (int b = 0; b < 4; ++b) x |= static_cast<uint32_t>(dofs[4 * w4 + b]) << (8 * b);
    put_u(L.condof + w4, x);
  }
  for (int w = L.condof; w < L.conmeta; ++w) if (!isint[w]) put_u(w, 0u);
  for (int r = 0; r < nr_w; ++r) {
    uint32_t meta;
    if (rows.type[r] == js::soft::kRowLimit) {
      const X::Limit14& lm = m.limits[rows.id[r]];
      const double Jd = rows.J[static_cast<size_t>(r) * nv + lm.dof], c = std::fabs(lm.coef);
      V[L.aref + r] = rows.aref[r] / c;
      V[L.efcD + r] = rows.D[r] * c * c;
      meta = js::soft::hand_rowmeta(js::soft::kHandRowLimit, lm.dof, 0, Jd < 0);
    } else {
      V[L.aref + r] = rows.aref[r];
      V[L.efcD + r] = rows.D[r];
      const int c = rows.id[r];
      const uint32_t t = rows.type[r] == js::soft::kRowFrictionless ? js::soft::kHandRowFrictionless : js::soft::kHandRowPyramidal;
      meta = js::soft::hand_rowmeta(t, c, r - row0[c], false);
    }
    put_u(L.rowmeta + r, meta);
  }
  for (int w = L.rowmeta; w < L.words; ++w) if (!isint[w]) put_u(w, 0u);
  for (int w = L.counts; w < L.conJ; ++w) if (!isint[w] && w > L.min_nu) put_u(w, 0u);
  for (int w = 0; w < L.words; ++w) {
    if (isint[w]) {
      if (rec64) js::soft::tape_put_u(rec64, w, U[w]);
      if (rec32) js::soft::tape_put_u(rec32, w, U[w]);
    } else {
      if (rec64) rec64[w] = V[w];
      if (rec32) rec32[w] = static_cast<float>(V[w]);
    }
  }
}

// n states (each thread its own), qpos [n][nq], qvel [n][nv], tau_ext [n][nv] or null, fric [n]; rec64 [n][words]
void s14_hand_batch(void* h, int n, const double* qpos, const double* qvel, const double* tau_ext, const double* fric, int nc, int nr,
                    int kdof, double* rec64, int nthreads) {
  const Model14& m = *static_cast<Model14*>(h);
#if defined(D16_NV_GT64)
  const int words = hand14_layout(m.nv, nc, nr, kdof).words;
#else
  const int words = js::soft::hand_layout(m.nv, nc, nr, kdof).words;
#endif
  const int T = std::max(1, std::min(nthreads, n));
  std::vector<std::thread> th;
  for (int t = 0; t < T; ++t)
    th.emplace_back([&, t] {
      for (int i = t; i < n; i += T)
        s14_hand(h, qpos + static_cast<size_t>(i) * m.nq, qvel + static_cast<size_t>(i) * m.nv,
                 tau_ext ? tau_ext + static_cast<size_t>(i) * m.nv : nullptr, fric[i], nc, nr, kdof,
                 rec64 + static_cast<size_t>(i) * words, nullptr);
    });
  for (std::thread& x : th) x.join();
}
#if defined(D16_NV_GT64)
int s14_hand_words(int nv, int nc, int nr, int kdof) { return hand14_layout(nv, nc, nr, kdof).words; }
// the split map of a phase B body (gen_split.py's gSplitWord [ntri], WORDS): once, before any hand
void s14_set_split(const int* word, int ntri, int words) {
  need(ntri > 0 && words > 0, "split map: sizes");
  g_split_word.assign(word, word + ntri);
  g_split_words = words;
}
#else
int s14_hand_words(int nv, int nc, int nr, int kdof) { return js::soft::hand_layout(nv, nc, nr, kdof).words; }
#endif
}  // extern "C"

// ---- D16 14x: the substep's JVP and VJP for the adjoint gates (core/soft/x14/jvp14.h) ----
// Tangent coordinates [nv]: the free root (world translation 3, body-frame rotation 3), each ball (body-frame rotation 3,
// quat <- quat (x) exp(delta / 2)), each independent hinge or coupling master; v and tau_ext in qvel's coordinates. The warm
// start has no tangent. The exported friction (law14's foot_friction -1). Outputs' values are soft_substep's, bitwise.
namespace {
constexpr int kJvpK = 4;
using DJ = X::D14<kJvpK>;
void jvp_flags(const X::JvpFlags14& fl, int* flags) {
  if (!flags) return;
  flags[0] = fl.contact_set_changed; flags[1] = fl.nquadratic; flags[2] = fl.ncon; flags[3] = fl.nefc; flags[4] = fl.niter;
  flags[5] = fl.nlim;
}
}  // namespace

extern "C" {

// One law14 substep and its JVP along ndir (1..4) directions: tq, tv, ttau [ndir][nv] -> tq1, tv1, ta1 [ndir][nv]; q1 [nq],
// v1 [nv], a1 [nv] (a*, the next warm start); flags [6] = contact_set_changed, nquadratic, ncon, nefc, niter, nlim.
void s14_substep_jvp(void* h, const double* q, const double* v, const double* warm, const double* tau_ext, int ndir,
                     const double* tq, const double* tv, const double* ttau, double* q1, double* v1, double* a1, double* tq1,
                     double* tv1, double* ta1, int* flags) {
  const Model14& m = *static_cast<Model14*>(h);
  need(ndir >= 1 && ndir <= kJvpK, "s14_substep_jvp: 1 <= ndir <= 4");
  const int nq = m.nq, nv = m.nv;
  std::vector<DJ> qd(nq), vd(nv), td(nv), as;
  for (int i = 0; i < nq; ++i) qd[i] = DJ(q[i]);
  for (int i = 0; i < nv; ++i) { vd[i] = DJ(v[i]); td[i] = DJ(tau_ext ? tau_ext[i] : 0.0); }
  for (int k = 0; k < ndir; ++k) {
    X::seed_q14<kJvpK>(m, q, tq + static_cast<size_t>(k) * nv, k, qd);
    for (int i = 0; i < nv; ++i) { vd[i].d[k] = tv[static_cast<size_t>(k) * nv + i]; td[i].d[k] = ttau[static_cast<size_t>(k) * nv + i]; }
  }
  std::vector<double> w(warm, warm + nv);
  const X::JvpFlags14 fl = X::substep_jvp14<kJvpK>(m, qd, vd, w.data(), td, -1.0, as);
  for (int i = 0; i < nq; ++i) q1[i] = qd[i].v;
  for (int i = 0; i < nv; ++i) { v1[i] = vd[i].v; a1[i] = w[i]; }
  for (int k = 0; k < ndir; ++k) {
    X::tangent_q14<kJvpK>(m, qd, k, tq1 + static_cast<size_t>(k) * nv);
    for (int i = 0; i < nv; ++i) { tv1[static_cast<size_t>(k) * nv + i] = vd[i].d[k]; ta1[static_cast<size_t>(k) * nv + i] = as[i].d[k]; }
  }
  jvp_flags(fl, flags);
}

// The VJP as the transpose of the JVP's Jacobian (3 nv columns, 4 per pass; a reference, not a fast path): the cotangents of
// (q1's tangent, v1, a1) [nv] each -> those of (q's tangent, v, tau_ext) [nv] each. flags: the first pass's.
void s14_substep_vjp(void* h, const double* q, const double* v, const double* warm, const double* tau_ext, const double* bq1,
                     const double* bv1, const double* ba1, double* bq, double* bv, double* btau, int* flags) {
  const Model14& m = *static_cast<Model14*>(h);
  const int nq = m.nq, nv = m.nv, nin = 3 * nv;
  std::vector<double> T(static_cast<size_t>(3) * kJvpK * nv), O(static_cast<size_t>(3) * kJvpK * nv), q1(nq), v1(nv), a1(nv);
  std::vector<double> bin(nin, 0.0);
  int fl[6];
  for (int c0 = 0; c0 < nin; c0 += kJvpK) {
    const int nd = std::min(kJvpK, nin - c0);
    std::fill(T.begin(), T.end(), 0.0);
    double *tq = T.data(), *tv = tq + kJvpK * nv, *tt = tv + kJvpK * nv;
    for (int k = 0; k < nd; ++k) {
      const int c = c0 + k;
      (c < nv ? tq : c < 2 * nv ? tv : tt)[static_cast<size_t>(k) * nv + c % nv] = 1.0;
    }
    double *oq = O.data(), *ov = oq + kJvpK * nv, *oa = ov + kJvpK * nv;
    s14_substep_jvp(h, q, v, warm, tau_ext, nd, tq, tv, tt, q1.data(), v1.data(), a1.data(), oq, ov, oa, fl);
    if (c0 == 0) for (int j = 0; j < 6 && flags; ++j) flags[j] = fl[j];
    for (int k = 0; k < nd; ++k) {
      double s = 0.0;
      for (int i = 0; i < nv; ++i)
        s += bq1[i] * oq[static_cast<size_t>(k) * nv + i] + bv1[i] * ov[static_cast<size_t>(k) * nv + i] + ba1[i] * oa[static_cast<size_t>(k) * nv + i];
      bin[c0 + k] = s;
    }
  }
  for (int i = 0; i < nv; ++i) { bq[i] = bin[i]; bv[i] = bin[nv + i]; btau[i] = bin[2 * nv + i]; }
}

}  // extern "C"

extern "C" {
// The 14x tape record (core/soft/tape.h, the layout for the adjoint): tape_layout(nq, nv, maxcon, maxrows, npose,
// nmus, lq false) (Euler: no L_Q). out [20] = words, hdr, flags, min_nu, clamp, zone, con, qpos, qvel, qacc, qadv, LH, LQ, pose,
// mus, n_clamp, n_zone, n_con, ctl words (tape_ctl_layout(nmus)), ctl u offset. npair: the law's NPR.
#if defined(D16_NV_GT64)   // a phase B record needs the limit count and the split words (tape.h): s14_tape_layout_b, after s14_set_split
static void tape_layout_out(const js::soft::TapeLayout& t, int npair, int nmus, int* out) {
  need(js::soft::tape_layout_ok(t, npair), "s14_tape_layout: the packing's field widths");
  const js::soft::TapeCtlLayout c = js::soft::tape_ctl_layout(nmus);
  const int v[20] = {t.words, t.hdr, t.flags, t.min_nu, t.clamp, t.zone, t.con, t.qpos, t.qvel, t.qacc, t.qadv, t.LH, t.LQ, t.pose,
                     t.mus, t.n_clamp, t.n_zone, t.n_con, c.words, c.u};
  for (int i = 0; i < 20; ++i) out[i] = v[i];
}
void s14_tape_layout(int, int, int, int, int, int, int, int*) {
  need(false, "s14_tape_layout: a phase B body's record needs its limit count and split words: call s14_tape_layout_b");
}
void s14_tape_layout_b(int nq, int nv, int maxcon, int maxrows, int npose, int nmus, int npair, int nlim, int* out) {
  need(g_split_words > 0, "s14_tape_layout_b: the split map first (s14_set_split)");
  tape_layout_out(js::soft::tape_layout(nq, nv, maxcon, maxrows, npose, nmus, false, nlim, g_split_words), npair, nmus, out);
}
#else
void s14_tape_layout(int nq, int nv, int maxcon, int maxrows, int npose, int nmus, int npair, int* out) {
  const js::soft::TapeLayout t = js::soft::tape_layout(nq, nv, maxcon, maxrows, npose, nmus, false);
  need(js::soft::tape_layout_ok(t, npair), "s14_tape_layout: the packing's field widths");
  const js::soft::TapeCtlLayout c = js::soft::tape_ctl_layout(nmus);
  const int v[20] = {t.words, t.hdr, t.flags, t.min_nu, t.clamp, t.zone, t.con, t.qpos, t.qvel, t.qacc, t.qadv, t.LH, t.LQ, t.pose,
                     t.mus, t.n_clamp, t.n_zone, t.n_con, c.words, c.u};
  for (int i = 0; i < 20; ++i) out[i] = v[i];
}
#endif
}  // extern "C"
