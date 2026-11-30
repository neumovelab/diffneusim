#pragma once
// D16 adjoint (engine B, 2026-11-02): the contact / joint / actuator tables B's row reverse reads on the device (the CTab interface of
// core/soft/adj/rows_lanes.h), as plain device arrays of the law structs (SoftGeom / SoftPair / SoftJoint / SoftActuator, FP64
// parameters as in L2 v2; their f32 form is an L5 item shared with L2).
#include <vector>

#include "../adj/rows_lanes.h"

namespace js::soft::adj {



// L5 (i): the precomputed views of type P in device memory (P = float for the f32 kernel: no FP64; P = double for the f64 gate build,
// whose values equal the host's bit for bit, the same law calls). Hook 2 (EXTENSION_HOOKS.md): the scalable fields (K, B, imp, margin,
// mu0) go through the accessor here when it lands; tran / diw are Shared per model (MuJoCo's compile-time invweight0).
template <class Pp> struct DevCTabV {
  using P = Pp;
  const PairV<P>* pv; const GeomV<P>* gv; const JointV<P>* jv; const ActV<P>* av;
  int nj, na, nv_; P ir;
  DN_HOST_DEVICE const PairV<P>& pair(int i) const { return pv[i]; }
  DN_HOST_DEVICE const GeomV<P>& geom(int g) const { return gv[g]; }
  DN_HOST_DEVICE const JointV<P>& joint(int j) const { return jv[j]; }
  DN_HOST_DEVICE int njoint() const { return nj; }
  DN_HOST_DEVICE int nact() const { return na; }
  DN_HOST_DEVICE const ActV<P>& act(int a) const { return av[a]; }
  DN_HOST_DEVICE P impratio() const { return ir; }
  DN_HOST_DEVICE int nv() const { return nv_; }
};
template <class P> struct CTabViews {   // host-built tables, uploaded by the caller
  std::vector<PairV<P>> pv; std::vector<GeomV<P>> gv; std::vector<JointV<P>> jv; std::vector<ActV<P>> av;
};
template <class P>
inline CTabViews<P> build_ctab_views(const std::vector<SoftGeom>& G, const std::vector<SoftPair>& Pp, const std::vector<SoftJoint>& J,
                                     const std::vector<SoftActuator>& A, const std::vector<double>& dof_iw,
                                     const std::vector<double>& body_iw, double timestep) {
  CTabViews<P> t;
  for (const SoftPair& pr : Pp) t.pv.push_back(pair_view<P>(pr, G.data(), body_iw.data(), timestep));
  for (const SoftGeom& g : G) t.gv.push_back(geom_view<P>(g));
  for (const SoftJoint& j : J) t.jv.push_back(joint_view<P>(j, dof_iw.data(), timestep));
  for (const SoftActuator& a : A) t.av.push_back(act_view<P>(a));
  return t;
}

}  // namespace js::soft::adj
