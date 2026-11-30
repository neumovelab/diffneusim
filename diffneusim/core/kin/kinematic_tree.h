#pragma once
// Phase 2: minimal-coordinate kinematic tree + forward kinematics.
//
// Codex-debated (discuss_20260621_1008): minimal/generalized coordinates (matches
// mujoco-son for parity, smallest solve). FK is a per-body assembly stage — the
// batch maps env x body in parallel (NOT one thread per env walking the whole
// tree, which is the mjwarp env-serial trap, postmortem). Bodies are stored in
// tree order (parent index < child), so a single forward sweep resolves poses.
//
// Pose = body->world (quat q, position p), matching mujoco xquat/xpos so the
// FK parity check is direct. Per body i:
//   pose[i] = pose[parent] ∘ ( T_tree[i] · T_joint(q_i) )
// where T_tree is the fixed rest offset (parent frame -> joint frame) and
// T_joint is the joint displacement. Reuses so3 (quat mul/rotate/exp_map).
#include "diffneusim/macros.h"
#include "../math/so3.h"

namespace js::kin {

using so3::Vec3;
using so3::Quat;

enum class JointType { Fixed = 0, Revolute, Slide, Ball, Free };

// nq (q coords) / nv (dof) per joint type.
DN_HOST_DEVICE inline int joint_nq(JointType t) {
  switch (t) {
    case JointType::Fixed: return 0;
    case JointType::Revolute: case JointType::Slide: return 1;
    case JointType::Ball: return 4;
    case JointType::Free: return 7;
  }
  return 0;
}
DN_HOST_DEVICE inline int joint_nv(JointType t) {
  switch (t) {
    case JointType::Fixed: return 0;
    case JointType::Revolute: case JointType::Slide: return 1;
    case JointType::Ball: return 3;
    case JointType::Free: return 6;
  }
  return 0;
}

// Read-only model parameters (shared across envs; q is per-env state). Pointer
// view so the same struct is host- and device-usable.
//
// Compound joints (MuJoCo-style ordered scalar primitive stacks) are ADDITIVE:
// the four stack_* / jnt_* members default to nullptr, so every existing
// aggregate-initialized KinModel (Ant, myoLeg, all tests) is unchanged and
// single-joint behaviour is bit-identical. A body i is a compound stack iff
//   m.jnt_num && m.jnt_num[i] > 1
// in which case its jnt_num[i] primitive scalar joints live at stack index
// jnt_adr[i] .. jnt_adr[i]+jnt_num[i]-1 (each a Revolute/Slide with one nq=nv=1
// scalar dof; q-offsets accumulate per primitive from qadr[i], v-offsets from
// vadr[i]). Otherwise the legacy jtype[i]/jaxis[i] path is used verbatim.
// Primitive k applies first (nearest the parent); the body frame is AFTER all
// primitives (see compound_joint_transform / compound_subspace_axis).
template <class S> struct KinModel {
  int nbody;
  const int* parent;          // [nbody], <0 = attached to world
  const JointType* jtype;     // [nbody]
  const Vec3<S>* jaxis;       // [nbody] revolute/slide axis (joint frame, unit)
  const Quat<S>* quat_tree;   // [nbody] rest orientation: parent -> joint frame
  const Vec3<S>* pos_tree;    // [nbody] rest position: joint origin in parent frame
  const int* qadr;            // [nbody] start index of this joint's coords in q
  // --- compound-joint stack (optional; nullptr => single-joint legacy path) ---
  const int* jnt_num = nullptr;          // [nbody] primitives in this body's stack (0 => use jtype[i])
  const int* jnt_adr = nullptr;          // [nbody] start index into stack_type/stack_axis
  const JointType* stack_type = nullptr; // [n_stack] per-primitive type (Revolute|Slide)
  const Vec3<S>* stack_axis = nullptr;   // [n_stack] per-primitive axis (its own frame, unit)
  // --- coupled ("mimic") joint (optional; nullptr => no coupling) ---
  // A coupled body has ZERO own coords in q; its scalar joint (jtype[i]/jaxis[i], a hinge or slide)
  // is DRIVEN by a master DOF: q_dep = Σ_k coef[5*i+k]·q[master]^k (a quartic, so it covers the
  // source mjEQ_JOINT couplings — the same quartic-in-one-master form MuJoCo's mjEQ_JOINT uses;
  // linear for the spine, quartic for the knee). This is the
  // coordinate-reduction of the MuJoCo equality constraints the engine cannot solve; it REMOVES the
  // dependent coord from nq/nv. coupled_master_qadr[i] < 0 => body i is not coupled (legacy path).
  const int* coupled_master_qadr = nullptr;  // [nbody] master coord index in q, or <0 if uncoupled
  const int* coupled_master_vadr = nullptr;  // [nbody] master velocity-dof index (dynamics reads qd/writes tau here)
  const S* coupled_coef = nullptr;           // [nbody*5] per-body quartic coef c0..c4
};

#if defined(DN_KIN_SIMPLE_JOINTS)
// A build for models without compound stacks or coupled joints (the rigid GPU ext, which refuses any other model at load):
// both tests are false at compile time, so the per-body null-pointer tests and their branches inside every FK / RNE / M loop
// disappear (forward item (c), 2026-11-01: about 10-17% of the forward kernel's stall samples on an RTX 3080 Ti laptop GPU). The same answers
// as the runtime tests give for such a model, so the arithmetic is unchanged.
template <class S>
DN_HOST_DEVICE inline constexpr bool is_compound(const KinModel<S>&, int) { return false; }
template <class S>
DN_HOST_DEVICE inline constexpr bool is_coupled(const KinModel<S>&, int) { return false; }
#else
// True iff body i owns a >1-primitive scalar stack (else the single-joint path).
template <class S>
DN_HOST_DEVICE inline bool is_compound(const KinModel<S>& m, int i) {
  return m.jnt_num != nullptr && m.jnt_num[i] > 1;
}

// True iff body i's joint is DRIVEN by a master DOF (q_dep = poly(q_master), 0 own coords).
template <class S>
DN_HOST_DEVICE inline bool is_coupled(const KinModel<S>& m, int i) {
  return m.coupled_master_qadr != nullptr && m.coupled_master_qadr[i] >= 0;
}
#endif

// Dependent joint coordinate q_dep = f(q_master) = Σ_k coef[k]·q_master^k (Horner), plus its first
// and second derivatives when the out-pointers are non-null.
//
// BOTH derivatives are load-bearing, and for a while only the first one existed anywhere and only its
// CONSTANT term was used (docs/logs/bug-grad-audits.md, 2026-08-27). The kinematic relations are
//     q̇_dep = f'(q_m) q̇_m                    -- the coupling Jacobian G
//     q̈_dep = f'(q_m) q̈_m + f''(q_m) q̇_m²    -- the second term is the joint's Ṡq̇ bias
// so a non-linear coupling needs f' at every site that projects through G (velocity, force, the mass
// matrix) AND f'' wherever a velocity-product acceleration is formed. For a LINEAR coupling f' is the
// constant c1 and f'' is 0, which is why the spine worked while both were missing.
template <class S>
DN_HOST_DEVICE inline S coupled_q(const KinModel<S>& m, int i, const S* q, S* dcoef = nullptr,
                                        S* d2coef = nullptr) {
  const S qm = q[m.coupled_master_qadr[i]];
  const S* c = m.coupled_coef + 5 * i;
  if (dcoef) *dcoef = c[1] + qm * (S(2) * c[2] + qm * (S(3) * c[3] + qm * S(4) * c[4]));
  if (d2coef) *d2coef = S(2) * c[2] + qm * (S(6) * c[3] + qm * S(12) * c[4]);
  return c[0] + qm * (c[1] + qm * (c[2] + qm * (c[3] + qm * c[4])));
}

// The coupling Jacobian f'(q_master) alone -- the value that must be used wherever the old code read
// `coupled_coef[5*i + 1]`. Identical to that read for a linear coupling.
template <class S>
DN_HOST_DEVICE inline S coupled_dcoef(const KinModel<S>& m, int i, const S* q) {
  const S qm = q[m.coupled_master_qadr[i]];
  const S* c = m.coupled_coef + 5 * i;
  return c[1] + qm * (S(2) * c[2] + qm * (S(3) * c[3] + qm * S(4) * c[4]));
}

// THIRD derivative of f. Needed only by the ADJOINT: the acceleration carries an f''(q_m) qd_m^2
// term, and that term's own q-derivative brings in the third. Zero below a cubic coupling.
template <class S>
DN_HOST_DEVICE inline S coupled_d3coef(const KinModel<S>& m, int i, const S* q) {
  const S qm = q[m.coupled_master_qadr[i]];
  const S* c = m.coupled_coef + 5 * i;
  return S(6) * c[3] + qm * S(24) * c[4];
}

// f''(q_master): the second-order term of q̈_dep. Zero for a linear coupling.
template <class S>
DN_HOST_DEVICE inline S coupled_d2coef(const KinModel<S>& m, int i, const S* q) {
  const S qm = q[m.coupled_master_qadr[i]];
  const S* c = m.coupled_coef + 5 * i;
  return S(2) * c[2] + qm * (S(6) * c[3] + qm * S(12) * c[4]);
}

template <class S> struct Pose { Quat<S> q; Vec3<S> p; };  // body -> world

// Joint displacement transform (R_j, p_j) from this joint's q coords. A Ball / Free quaternion is normalized here,
// the one place every path reads a joint rotation from q (forward_kinematics, the spatial transforms of
// body_velocities / RNE / ABA, the contact and muscle chains, their adjoints). The GPU state stores q in f32, so its
// quaternions are unit only to ~1e-7; read raw, from_pose -> quat_to_mat built a non-orthogonal transform while the
// pose chains normalized, and the two paths disagreed by ~|q| - 1 (docs/logs/bug-grad-audits.md 2026-10-29). Every q
// cotangent is in the right-trivialized chart (q (x) exp(d) keeps |q|), where the normalization's Jacobian
// (I - qh qh^T) / |q| acts as the identity; a Dual-seeded VJP carries it through this quat_normalize. The lift to a raw
// 4-component cotangent (gpu_bridge._lift_quat) applies it explicitly.
template <class S>
DN_HOST_DEVICE void joint_transform(JointType t, Vec3<S> axis, const S* q,
                                    Quat<S>& R_j, Vec3<S>& p_j) {
  using namespace so3;
  R_j = {S(1), S(0), S(0), S(0)};
  p_j = {S(0), S(0), S(0)};
  switch (t) {
    case JointType::Fixed: break;
    case JointType::Revolute: R_j = exp_map(scale(axis, q[0])); break;
    case JointType::Slide: p_j = scale(axis, q[0]); break;
    case JointType::Ball: R_j = quat_normalize(Quat<S>{q[0], q[1], q[2], q[3]}); break;
    case JointType::Free:
      p_j = {q[0], q[1], q[2]};
      R_j = quat_normalize(Quat<S>{q[3], q[4], q[5], q[6]});
      break;
  }
}

// Compound-joint displacement transform: the ordered composition of the body's
// primitive scalar joints T_J = T_0(q0)·T_1(q1)·…·T_{n-1}, with primitive 0
// applied first (nearest the parent) and the body frame AFTER the last primitive.
// q points at this body's first coord; primitive k consumes joint_nq(stack[k])
// (== 1 for Revolute/Slide) coords. (Used only when is_compound(m,i).)
template <class S>
DN_HOST_DEVICE void compound_joint_transform(const KinModel<S>& m, int i, const S* q,
                                             Quat<S>& R_j, Vec3<S>& p_j) {
  using namespace so3;
  const int base = m.jnt_adr[i], n = m.jnt_num[i];
  R_j = {S(1), S(0), S(0), S(0)};
  p_j = {S(0), S(0), S(0)};
  int qoff = 0;
  for (int k = 0; k < n; ++k) {
    Quat<S> R_k; Vec3<S> p_k;
    joint_transform(m.stack_type[base + k], m.stack_axis[base + k], q + qoff, R_k, p_k);
    // T_J <- T_J · T_k : p_J += R_J p_k ; R_J = R_J R_k.
    p_j = add(p_j, quat_rotate(R_j, p_k));
    R_j = quat_mul(R_j, R_k);
    qoff += joint_nq(m.stack_type[base + k]);
  }
}

// Body-frame screw AXIS of compound primitive k (local index 0..jnt_num[i]-1):
//   axis_k^body = (R_{k+1}·…·R_{n-1})^T · axis_k
// where R_j is primitive j's joint rotation. The screw direction axis_k is
// invariant under its OWN rotation/translation T_k (a hinge rotation is about
// axis_k; a slide has identity rotation), so axis_k expressed in the frame just
// AFTER T_k equals axis_k; the remaining primitives k+1..n-1 rotate it into the
// body frame. The last primitive (k=n-1) has an empty product => its axis is the
// body-frame axis directly (today's single-joint convention). Caller forms the
// 6-column from this: hinge S_k=[axis_k^body;0], slide S_k=[0;axis_k^body].
template <class S>
DN_HOST_DEVICE so3::Vec3<S> compound_subspace_axis(const KinModel<S>& m, int i, int k, const S* q) {
  using namespace so3;
  const int base = m.jnt_adr[i], n = m.jnt_num[i];
  // R_rest = R_{k+1}·…·R_{n-1} (product of the LATER primitives' joint rotations).
  Quat<S> R_rest{S(1), S(0), S(0), S(0)};
  int qoff = 0;
  for (int j = 0; j < k; ++j) qoff += joint_nq(m.stack_type[base + j]);  // skip to primitive k's coords
  int qoff_j = qoff + joint_nq(m.stack_type[base + k]);                  // first coord of primitive k+1
  for (int j = k + 1; j < n; ++j) {
    Quat<S> R_jj; Vec3<S> p_jj;
    joint_transform(m.stack_type[base + j], m.stack_axis[base + j], q + qoff_j, R_jj, p_jj);
    R_rest = quat_mul(R_rest, R_jj);
    qoff_j += joint_nq(m.stack_type[base + j]);
  }
  // (R_{k+1}…R_{n-1})^T · axis_k = quat_rotate(conj(R_rest), axis_k).
  return quat_rotate(quat_conj(R_rest), m.stack_axis[base + k]);
}

// Joint displacement (R_j, p_j) of body i read from the FULL coordinate vector q. A coupled body
// evaluates its driven q_dep = poly(q_master) (its own qadr is a phantom that aliases another body's
// coordinate), a compound body composes its stack, and a single joint reads its own coords. Every
// sweep that rebuilds a body transform from q goes through here, so none of them can read a coupled
// body through its phantom address (the contact velocity sweeps did, docs/logs/bug-grad-audits.md
// 2026-10-25).
template <class S>
DN_HOST_DEVICE void body_joint_transform(const KinModel<S>& m, int i, const S* q, Quat<S>& R_j,
                                               Vec3<S>& p_j) {
  if (is_coupled(m, i)) {
    const S qc = coupled_q(m, i, q);
    joint_transform(m.jtype[i], m.jaxis[i], &qc, R_j, p_j);
  } else if (is_compound(m, i)) {
    compound_joint_transform(m, i, q + m.qadr[i], R_j, p_j);
  } else {
    joint_transform(m.jtype[i], m.jaxis[i], q + m.qadr[i], R_j, p_j);
  }
}

// Forward kinematics: fill pose[i] (body->world) for all bodies. q = one env's
// generalized coords. Single forward sweep (bodies in tree order). Compound
// bodies compose their primitive stack; single-joint bodies use joint_transform.
template <class S>
DN_HOST_DEVICE void forward_kinematics(const KinModel<S>& m, const S* q, Pose<S>* pose) {
  using namespace so3;
  for (int i = 0; i < m.nbody; ++i) {
    Quat<S> R_j; Vec3<S> p_j;
    body_joint_transform(m, i, q, R_j, p_j);
    // relative pose parent-frame -> body: T_tree · T_joint
    Quat<S> R_rel = quat_mul(m.quat_tree[i], R_j);
    Vec3<S> p_rel = add(quat_rotate(m.quat_tree[i], p_j), m.pos_tree[i]);
    if (m.parent[i] < 0) {
      pose[i] = {quat_normalize(R_rel), p_rel};
    } else {
      const Pose<S>& pp = pose[m.parent[i]];
      pose[i] = {quat_normalize(quat_mul(pp.q, R_rel)),
                 add(quat_rotate(pp.q, p_rel), pp.p)};
    }
  }
}

}  // namespace js::kin
