#pragma once
// The muscle stage by class, on the host (2026-11-08; tools/d16_bodies/MUSCLE_SPLIT.md, the review R1-R5): a case's two muscle classes and
// each class's tables, derived from the case's own arrays (mus_upload_tables' layout: the tables a[0..42], the perm a[51]). No device or CUDA
// dependency, so tools/d16_bodies/split/mus_classes_check.cpp runs it on the CPU against split/mus_classes.py; k_mus_host.cuh mus_class_upload
// uploads its output.
//   class 0, narrow: the muscles with at most ns0 sites and kd0 row entries; class 1, wide: the rest
//   a class's slot table: its muscles' site and joint-entry slots with their ancestors (slot_parent), plus the identity, in global order (so
//   by level); its levels are the global levels it touches
//   R2: every value array stays global; a class has its own copies only of the slot-indexed arrays, of site_body, jent_body and the entry
//   records' int part (full length, indexed by the global site / entry, holding class slots; the other class's entries hold -1), and of its
//   rounds' perm (global muscle ids, in the case perm's relative order) and gather (at the class's KD)
#include <cstdio>
#include <cstdlib>
#include <vector>
#if defined(D16_BODY_ROW_CF)
#include "mus_row_cf.h"
#endif

namespace js::soft::gpu {

// the export's tau / q_bar gather (muscle_ref_gate.cpp export_gpu_case) for the muscle order perm [nm] at the staging stride kd: per round r and
// dof d, the round's lanes in order, each lane's row entries on d as lane * kd + (k - row_off[m]); g_off [nround nv + 1]
inline void mus_gather(int nv, int nm, const int* perm, const int* row_off, const int* row_dof, int kd, std::vector<int>& g_off,
                       std::vector<int>& g_ent) {
  g_off.assign(1, 0);
  g_ent.clear();
  for (int r = 0; r * 32 < nm; ++r)
    for (int d = 0; d < nv; ++d) {
      for (int ln = 0; ln < 32 && 32 * r + ln < nm; ++ln) {
        const int m = perm[32 * r + ln];
        for (int k = row_off[m]; k < row_off[m + 1]; ++k)
          if (row_dof[k] == d) g_ent.push_back(ln * kd + (k - row_off[m]));
      }
      g_off.push_back(static_cast<int>(g_ent.size()));
    }
}
// a muscle's class: 1 (wide) when its sites or row entries exceed the narrow class's widths
inline int mus_class_of(const int* site_off, const int* row_off, int m, int ns0, int kd0) {
  return site_off[m + 1] - site_off[m] > ns0 || row_off[m + 1] - row_off[m] > kd0 ? 1 : 0;
}
// every muscle's class. fill (gen_body --mus-fill; PREREG_MW2.md, the 12-round partition): the narrow muscles past the narrow class's whole rounds of 32,
// the last ones in perm order, join the wide class when the wide round has the lanes for them, so the narrow class runs whole rounds only
inline void mus_class_vec(int nm, const int* perm, const int* site_off, const int* row_off, int ns0, int kd0, bool fill, std::vector<int>& cls) {
  cls.assign(nm, 0);
  int n0 = 0;
  for (int m = 0; m < nm; ++m) n0 += (cls[m] = mus_class_of(site_off, row_off, m, ns0, kd0)) == 0 ? 1 : 0;
  const int rem = n0 % 32, n1 = nm - n0;
  if (!fill || rem == 0 || n1 + rem > 32 || n0 == rem) return;
  for (int i = nm - 1, moved = 0; i >= 0 && moved < rem; --i)
    if (cls[perm[i]] == 0) { cls[perm[i]] = 1; ++moved; }
}
// the class order (the Q2): perm with the class 1 muscles moved last, each class in perm's relative order. The split's sums equal the single
// kernel's on this order with its gather rebuilt for it: the bitwise control.
inline void mus_perm_prime(int nm, const int* perm, const std::vector<int>& cls, std::vector<int>& pp) {
  pp.clear();
  for (int c = 0; c < 2; ++c)
    for (int i = 0; i < nm; ++i)
      if (cls[perm[i]] == c) pp.push_back(perm[i]);
}

[[noreturn]] inline void mus_class_fail(const char* what, int c, int i) {
  std::fprintf(stderr, "mus_classes: %s (class %d, index %d)\n", what, c, i);
  std::abort();
}

// the case's dims, in kmus_gate.py bind_dims' order (k_mus_host.cuh MusDim)
enum MusClsDim { kMcNQ, kMcNV, kMcNM, kMcNSITE, kMcNSLOT, kMcNLEV, kMcNROUND, kMcNNZ, kMcNJE, kMcNSEED, kMcNGENT, kMcNW, kMcKD };

// R4's premise: mus_gather rebuilds the case's own gather from its perm at its KD
inline void mus_gather_check(const int* dm, void* const* a) {
  std::vector<int> go, ge;
  mus_gather(dm[kMcNV], dm[kMcNM], static_cast<const int*>(a[51]), static_cast<const int*>(a[17]), static_cast<const int*>(a[18]), dm[kMcKD], go, ge);
  const int* g_off = static_cast<const int*>(a[40]);
  const int* g_ent = static_cast<const int*>(a[41]);
  bool same = static_cast<int>(go.size()) == dm[kMcNROUND] * dm[kMcNV] + 1 && static_cast<int>(ge.size()) == dm[kMcNGENT];
  for (size_t i = 0; same && i < go.size(); ++i) same = go[i] == g_off[i];
  for (size_t i = 0; same && i < ge.size(); ++i) same = ge[i] == g_ent[i];
  if (!same) mus_class_fail("the gather rule does not rebuild the case's g_off / g_ent", -1, -1);
}

template <class T> struct MusClassHost {
  int nm = 0, nslot = 0, nlev = 0, nround = 0;
  std::vector<int> perm, lev_off, parent, kjt, qadr, vadr, jtype, cpl_qadr, site_body, jent_body, erec_i, g_off, g_ent;
  std::vector<T> pos, quat, axis, cpl_coef;
};

// Both classes' tables, with R4's checks (each aborts with its reason): the class perms are disjoint and cover every muscle; each class's
// muscles fit its widths (sites 2 .. ns_c, row entries <= kd_c); each class slot holds its global slot's fields, its parent is its global
// slot's parent, on an earlier level of the class's table; the gather rule rebuilds the case's own gather.
// What two of them can catch (the review of the diff): the class is a function of the muscle, so "in two classes or in none" checks that the case
// perm is a permutation; the field compare reads back the arrays this function just copied, so only a NaN can fail it. The evidence for the
// derivation is the CPU check against mus_classes.py (split/mus_classes_check.py) and the device's bitwise gate (split/split_gate.py).
template <class T>
void mus_classes_host(const int* dm, void* const* a, const int ns[2], const int kd[2], bool fill, MusClassHost<T> out[2]) {
  const int nm = dm[kMcNM], nsite = dm[kMcNSITE], ns_ = dm[kMcNSLOT], nje = dm[kMcNJE], nlev = dm[kMcNLEV], nv = dm[kMcNV];
  const auto I = [&](int k) { return static_cast<const int*>(a[k]); };
  const auto F = [&](int k) { return static_cast<const T*>(a[k]); };
  const int *site_off = I(16), *row_off = I(17), *row_dof = I(18), *jent_off = I(19), *jent_body = I(20), *jent_mask = I(21), *jent_slot = I(22);
  const int *site_body = I(23), *bj = I(29), *bcq = I(31), *lev_off = I(33), *parent = I(34), *kjt = I(35), *qadr = I(36), *vadr = I(37);
  const T *bax = F(30), *bcc = F(32), *pos = F(38), *quat = F(39);
  const int* perm = I(51);
#if defined(D16_BODY_ROW_CF)   // the class records carry the entries' codes (mus_row_cf.h), as the full records do
  std::vector<int> rcode;
  mus_row_codes(nm, site_off, jent_off, jent_mask, rcode);
  jent_mask = rcode.data();
#endif
  mus_gather_check(dm, a);
  std::vector<int> glev(ns_, -1);   // each global slot's level (slot 0, the identity, is in none)
  if (lev_off[0] != 1 || lev_off[nlev] != ns_) mus_class_fail("the global levels do not cover slots 1 ..", -1, nlev);
  for (int lv = 0; lv < nlev; ++lv)
    for (int s = lev_off[lv]; s < lev_off[lv + 1]; ++s) glev[s] = lv;
  std::vector<int> seen(nm, 0), cls;
  mus_class_vec(nm, perm, site_off, row_off, ns[0], kd[0], fill, cls);
  for (int c = 0; c < 2; ++c) {
    MusClassHost<T>& o = out[c];
    o = MusClassHost<T>{};
    for (int i = 0; i < nm; ++i)
      if (cls[perm[i]] == c) o.perm.push_back(perm[i]);
    o.nm = static_cast<int>(o.perm.size());
    o.nround = (o.nm + 31) / 32;
    std::vector<char> in(ns_, 0);
    in[0] = 1;
    const auto add = [&](int s) { while (s > 0 && !in[s]) { in[s] = 1; s = parent[s]; } };
    for (const int m : o.perm) {
      if (++seen[m] != 1) mus_class_fail("a muscle in two classes", c, m);
      const int nsm = site_off[m + 1] - site_off[m], ndm = row_off[m + 1] - row_off[m];
      if (nsm < 2 || nsm > ns[c] || ndm > kd[c]) mus_class_fail("a muscle wider than its class's build (sites, row entries)", c, m);
      for (int s = site_off[m]; s < site_off[m + 1]; ++s) add(site_body[s]);
      for (int e = jent_off[m]; e < jent_off[m + 1]; ++e) add(jent_body[e]);
    }
    std::vector<int> gsl, cmap(ns_, -1);   // class slot -> global slot (ascending, so by level); global -> class
    for (int s = 0; s < ns_; ++s)
      if (in[s]) { cmap[s] = static_cast<int>(gsl.size()); gsl.push_back(s); }
    const int cn = static_cast<int>(gsl.size());
    o.nslot = cn;
    o.lev_off = {1};   // a new class level where the global level changes
    for (int i = 2; i < cn; ++i)
      if (glev[gsl[i]] != glev[gsl[i - 1]]) o.lev_off.push_back(i);
    o.lev_off.push_back(cn);
    o.nlev = static_cast<int>(o.lev_off.size()) - 1;
    std::vector<int> clv(cn, -1);
    for (int lv = 0; lv < o.nlev; ++lv)
      for (int i = o.lev_off[lv]; i < o.lev_off[lv + 1]; ++i) clv[i] = lv;
    o.parent.resize(cn); o.kjt.resize(cn); o.qadr.resize(cn); o.vadr.resize(cn); o.jtype.resize(cn); o.cpl_qadr.resize(cn);
    o.pos.resize(3 * static_cast<size_t>(cn)); o.quat.resize(4 * static_cast<size_t>(cn)); o.axis.resize(3 * static_cast<size_t>(cn));
    o.cpl_coef.resize(5 * static_cast<size_t>(cn));
    for (int i = 0; i < cn; ++i) {
      const int g = gsl[i];
      o.parent[i] = i == 0 ? parent[0] : cmap[parent[g]];
      o.kjt[i] = kjt[g]; o.qadr[i] = qadr[g]; o.vadr[i] = vadr[g]; o.jtype[i] = bj[g]; o.cpl_qadr[i] = bcq[g];
      for (int k = 0; k < 3; ++k) { o.pos[3 * i + k] = pos[3 * g + k]; o.axis[3 * i + k] = bax[3 * g + k]; }
      for (int k = 0; k < 4; ++k) o.quat[4 * i + k] = quat[4 * g + k];
      for (int k = 0; k < 5; ++k) o.cpl_coef[5 * i + k] = bcc[5 * g + k];
    }
    for (int i = 1; i < cn; ++i) {   // R4: fields, parent, level
      const int g = gsl[i];
      if (glev[g] < 0) mus_class_fail("a class slot outside the global levels", c, i);
      if (o.parent[i] < 0 || gsl[o.parent[i]] != parent[g]) mus_class_fail("a class slot's parent is not its global slot's parent", c, i);
      if (o.parent[i] != 0 && clv[o.parent[i]] >= clv[i]) mus_class_fail("a class slot's parent is not on an earlier level", c, i);
      bool same = o.kjt[i] == kjt[g] && o.qadr[i] == qadr[g] && o.vadr[i] == vadr[g] && o.jtype[i] == bj[g] && o.cpl_qadr[i] == bcq[g];
      for (int k = 0; k < 3; ++k) same = same && o.pos[3 * i + k] == pos[3 * g + k] && o.axis[3 * i + k] == bax[3 * g + k];
      for (int k = 0; k < 4; ++k) same = same && o.quat[4 * i + k] == quat[4 * g + k];
      for (int k = 0; k < 5; ++k) same = same && o.cpl_coef[5 * i + k] == bcc[5 * g + k];
      if (!same) mus_class_fail("a class slot's fields differ from its global slot's", c, i);
    }
    // site_body, jent_body and the entry records (body, mask, row slot, jtype | (cpl_qadr + 1) << 8) at full length
    o.site_body.assign(nsite, -1); o.jent_body.assign(nje, -1); o.erec_i.assign(4 * static_cast<size_t>(nje), -1);
    for (const int m : o.perm) {
      for (int s = site_off[m]; s < site_off[m + 1]; ++s) o.site_body[s] = cmap[site_body[s]];
      for (int e = jent_off[m]; e < jent_off[m + 1]; ++e) {
        const int b = jent_body[e];
        o.jent_body[e] = cmap[b];
        o.erec_i[4 * e] = cmap[b]; o.erec_i[4 * e + 1] = jent_mask[e]; o.erec_i[4 * e + 2] = jent_slot[e]; o.erec_i[4 * e + 3] = bj[b] | ((bcq[b] + 1) << 8);
      }
    }
    mus_gather(nv, o.nm, o.perm.data(), row_off, row_dof, kd[c], o.g_off, o.g_ent);
  }
  for (int m = 0; m < nm; ++m)
    if (seen[m] != 1) mus_class_fail("a muscle in no class", -1, m);
}

}  // namespace js::soft::gpu
