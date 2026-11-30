#pragma once
// Host/device decoration. Same source compiles for the CPU f64 oracle build
// and the CUDA build (dev-rules §1: forward and adjoint share one code path).
#if defined(__CUDACC__)
  #define DN_HOST_DEVICE __host__ __device__
  #define DN_DEVICE __device__
  #define DN_NOINLINE __noinline__
#else
  #define DN_HOST_DEVICE
  #define DN_DEVICE
  #define DN_NOINLINE __attribute__((noinline))
#endif

// Break the mega-inline of the analytic contact adjoint on the FULL-BODY ext only. At full-body scale
// (NV padded to 130) the whole analytic contact adjoint (wrench VJP + friction/stick IMEX adjoint + the
// chain q/qd-VJP sweeps) inlines into one imex_contact_adj_kernel that hits REG:224 + ~65KB register
// spill -> CUDA reserves ~14GB of local memory (the throughput/memory wall, issue #31). Forcing a
// __noinline__ boundary on the heavy per-contact VJP functions keeps the kernel's live register set small
// (only one callee frame live at a time) -> far less spill/reservation. myoLeg (no MTU_FULLBODY) keeps
// full inlining: its NV is small, it does not spill, and inlining is faster there.
#ifdef MTU_FULLBODY
  #define DN_FULLBODY_NOINLINE DN_NOINLINE
#else
  #define DN_FULLBODY_NOINLINE
#endif

// JS_DEVICE_ASSERT(c): assert(c) on the host always; in device code only in gate builds (-DJS_DEVICE_ASSERTS). Each device
// assert is an __assertfail call (its message and ABI set-up) that grows a hot kernel: k_post with 3 asserts was 8.7% slower
// at equal clocks (C and d5, the 2026-11-02 rule). Structural conditions are checked on the host where the tables are built
// or the kernel launched; data-dependent ones stay in the gate builds, which compute the same values.
#if defined(__CUDA_ARCH__) && !defined(JS_DEVICE_ASSERTS)
  #define JS_DEVICE_ASSERT(c) ((void)0)
#else
  #define JS_DEVICE_ASSERT(c) assert(c)
#endif
