// D16 14x (2026-11-02): the C ABI of the 14x soft law's CPU f64 reference (core/soft/x14/law14.h), for the parity
// tools (tools/d16_14x/x14_parity.py), the composed gate (soft_substep: one substep with an external generalized force) and the
// GPU gates. The model comes from the law JSON as flat arrays (tools/d16_14x/soft14.py documents each layout).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#include "soft/hand.h"
#include "soft/tape.h"
#include "soft/x14/jvp14.h"   // law14.h and its forward-mode derivative (C2 for the 14x)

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
  std::vector<js::soft::BodyState<double>> Xs;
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

// the entry point (X14_COMPOSED_PREREG.md, agreed 2026-11-02 22:2x): one substep from (qpos, qvel, warm) with the external
// generalized force tau_ext [nv] added to qfrc_smooth as k_pre adds it; outputs to qpos1 / qvel1 / warm1 (inputs untouched);
// stats [6] = ncon, nefc, nlim, niter, warm_used, ran_out. foot_friction < 0: the exported values.
void soft_substep(void* h, const double* qpos, const double* qvel, const double* warm, const double* tau_ext, double foot_friction,
                  double* qpos1, double* qvel1, double* warm1, int* stats) {
  const Model14& m = *static_cast<Model14*>(h);
  std::memcpy(qpos1, qpos, m.nq * sizeof(double));
  std::memcpy(qvel1, qvel, m.nv * sizeof(double));
  std::memcpy(warm1, warm, m.nv * sizeof(double));
  const X::Stats14 st = X::substep(m, qpos1, qvel1, warm1, tau_ext, foot_friction);
  stats[0] = st.ncon; stats[1] = st.nefc; stats[2] = st.nlim; stats[3] = st.niter; stats[4] = st.warm_used; stats[5] = st.ran_out;
}

}  // extern "C"

namespace {
void need(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }
#if defined(D16_NV_GT64)   // a phase B body (tools/d16_bodies/PHASE_B.md): the hand's M block is kernel P's split storage, its map given once by s14_set_split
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
//   limit rows in unit form (KPRE14_PREREG.md): a row J = +-c e_m is written as J' = sign(J) e_m with D' = c^2 D and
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

// ---- D16 14x C2 (2026-11-03): the substep's JVP and VJP for the adjoint gates (core/soft/x14/jvp14.h) ----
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
// The 14x tape record (core/soft/tape.h, the layout for the adjoint, 2026-11-03): tape_layout(nq, nv, maxcon, maxrows, npose,
// nmus, lq false) (Euler: no L_Q). out [20] = words, hdr, flags, min_nu, clamp, zone, con, qpos, qvel, qacc, qadv, LH, LQ, pose,
// mus, n_clamp, n_zone, n_con, ctl words (tape_ctl_layout(nmus)), ctl u offset. npair: the law's NPR.
#if defined(D16_NV_GT64)   // B3c: a phase B record needs the limit count and the split words (tape.h): s14_tape_layout_b, after s14_set_split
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
