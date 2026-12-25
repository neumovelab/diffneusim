#pragma once
// D16 extension hook 2: every read of a model value in device code goes
// through one accessor that takes the world, mv.at(field, p), so per-world model values (digital twins, populations,
// domain randomization) can be switched on at compile time without touching the call sites.
// The default policy, MVShared, ignores the world and the field and reads __ldg(p): the same load as before the hook,
// so a default build's SASS is unchanged (the hook's acceptance gate). MVScaled and MVPerWorld are
// declared for the call sites' sake and refuse to compile until they are implemented (fail fast, no half-built path).
#include "diffneusim/macros.h"

namespace js::soft::gpu {

// the fields a policy can make per-world (a field id is only an index for the non-shared policies' descriptor tables)
enum ModelField : int {
  kFieldGeomPose = 0, kFieldGeomSize, kFieldPairThr, kFieldPairReach, kFieldPairMargin, kFieldPairMu0, kFieldPairK,
  kFieldPairB, kFieldPairImp, kFieldPairTran, kFieldJointRange, kFieldJointMargin, kFieldJointK, kFieldJointB,
  kFieldJointImp, kFieldJointInvw,
  // the muscles (appended, so the ids above keep their values)
  kFieldMuscleFmax, kFieldMuscleLopt, kFieldMuscleLslack, kFieldMuscleVmax, kFieldMuscleCurve, kFieldMuscleAct, kFieldMuscleSite,
#if defined(D16_BODY_PATH_POLY)
  kFieldMusclePoly,   // a polynomial path's boxes and coefficients (core/soft/muscle.h section 2p)
#endif
  kFieldCount
};

struct MVShared {};     // one table for every world (the default)
struct MVScaled {};     // a shared base times a per-world scale table (not implemented yet)
struct MVPerWorld {};   // a whole table per world (not implemented yet)

template <class Policy> struct ModelView;

// host and device (the CPU reference shares the templates): on the device the load is __ldg, exactly the pre-hook load (the SASS
// gate), on the host a plain read
template <> struct ModelView<MVShared> {
  DN_HOST_DEVICE explicit ModelView(int /*world*/) {}
  // at(field, p): the value at p, a pointer into the field's table written exactly as the pre-hook load was (the same
  // pointer arithmetic keeps the same SASS); a per-world policy recovers the entry's index as p - the field's base
  template <class T> DN_HOST_DEVICE T at(int /*field*/, const T* p) const {
#ifdef __CUDA_ARCH__
    return __ldg(p);
#else
    return *p;
#endif
  }
  // a run of values a law function reads through a pointer (e.g. impedance's solimp [5]): the same pointer
  template <class T> DN_HOST_DEVICE const T* row(int /*field*/, const T* base) const { return base; }
};

// ModelView<MVScaled> and ModelView<MVPerWorld> are left undefined on purpose: selecting either is a compile error (an
// incomplete type) until it is implemented (hook 2).

}  // namespace js::soft::gpu
