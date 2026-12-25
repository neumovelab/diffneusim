#pragma once
// Muscle-tendon length (l_MTU) and moment-arm matrix (dl/dq in MuJoCo's dof space) at body poses q [n, NQ]:
// one world per 32-thread warp, lanes striding over the body's muscles, running the muscle stage's own relative
// forward kinematics (mus_rel_fk), path (muscle_path), path gradient (KMUS_PATHG), and moment-arm row function
// (KMUS_ROW: row_ms_rec_cf when the body header defines D16_BODY_ROW_CF, else row_ms_rec).
//
// Shared between the CUDA extension (bindings/transmission14_ext.cu) and the host CPU library
// (bindings/transmission14_cpu.cpp, compiled through core/cpu_engine/fiber/cuda_runtime.h): both instantiate the
// exact same kernel template and build the muscle tables through k_mus_host.cuh's own mus_upload_tables.
//
// Caller must include <cuda_runtime.h>, D16_BODY_HEADER, "soft/gpu/body14.cuh", "soft/gpu/k_mus.cuh", and either
// "soft/gpu/k_mus_host.cuh" (CUDA) or "k_mus_host_tables.inc" (CPU) before this header.

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace d16::transmission {

namespace sg = js::soft::gpu;
namespace MD = D16_X14_NS;

constexpr int NQ = D16_BODY_NQ;
constexpr int NV = D16_BODY_NV;
constexpr int NM = D16_BODY_NM;
constexpr int NS = D16_BODY_NS;
constexpr int MKD = D16_BODY_MKD;
constexpr int NSLOT = D16_BODY_NSLOT;

template <class T> struct Tables {
  sg::MusPool pool;
  js::soft::MuscleTables<T> mt{};
  sg::MusSlots<T> ms{};
  sg::MusBall mb{};
  const int* slot_to_csr = nullptr;
  int nnz = 0;
};

// Upload a muscle case's tables for transmission queries, validating case dimensions, widths, and the CSR slot map
// slot_to_csr [nnz] (a bijection per muscle row mapping each row slot to its ascending-dof CSR offset).
// dims: case_tables.bind_dims (13 ints). tabs: case_tables.TABLE (43 arrays) + perm (44 pointers total).
// Returns false and writes a short message to err on validation or allocation failure.
template <class T>
bool build_tables(Tables<T>& out, const int* dims, void* const* tabs, const int* slot_to_csr_h, int nnz_h,
                  char* err, size_t err_cap) {
  auto fail = [&](const char* msg) {
    if (err && err_cap) std::snprintf(err, err_cap, "%s", msg);
    return false;
  };
  if (dims[sg::kMusNQ] != NQ || dims[sg::kMusNV] != NV || dims[sg::kMusNM] != NM || dims[sg::kMusNSLOT] != NSLOT)
    return fail("the muscle case does not match this body build (nq, nv, nm or nslot)");
  const int* site_off = static_cast<const int*>(tabs[16]);
  const int* row_off = static_cast<const int*>(tabs[17]);
  const int* row_dof = static_cast<const int*>(tabs[18]);
  if (!sg::mus_case_fits(dims[sg::kMusNM], dims[sg::kMusNSLOT], dims[sg::kMusKD], site_off, row_off, NM, NSLOT, NS, MKD))
    return fail("the muscle case does not fit this body build's widths (NS, MKD)");
  const int nnz = dims[sg::kMusNNZ];
  if (nnz != nnz_h || row_off[0] != 0 || row_off[NM] != nnz)
    return fail("slot_to_csr length does not match row_off[nm]");
  std::vector<unsigned char> seen_dst(static_cast<size_t>(nnz), 0);
  std::vector<unsigned char> seen_dof(static_cast<size_t>(NV), 0);
  for (int m = 0; m < NM; ++m) {
    const int r0 = row_off[m], r1 = row_off[m + 1];
    if (r0 < 0 || r1 < r0 || r1 > nnz || r1 - r0 > MKD)
      return fail("invalid row_off bounds");
    for (int k = r0; k < r1; ++k) {
      const int d = row_dof[k];
      const int dst = slot_to_csr_h[k];
      if (d < 0 || d >= NV || seen_dof[static_cast<size_t>(d)])
        return fail("row_dof out of range or duplicated within a muscle row");
      if (dst < r0 || dst >= r1 || seen_dst[static_cast<size_t>(dst)])
        return fail("slot_to_csr is not a valid permutation of the muscle row");
      seen_dof[static_cast<size_t>(d)] = 1;
      seen_dst[static_cast<size_t>(dst)] = 1;
    }
    for (int k = r0; k < r1; ++k) seen_dof[static_cast<size_t>(row_dof[k])] = 0;
  }
#if (defined(D16_BODY_PATH_POLY) || defined(D16_BODY_PATH_PIECES)) && defined(D16_X14_MILLARD)
#error "the transmission build carries no muscle law: its polynomial and piecewise path tables sit at mus_upload_tables' a[52 ..]"
#endif
#if defined(D16_BODY_PATH_PIECES)
  // the arrays past the perm (tabs[44 ..]): a polynomial path case's eight (case_tables.POLY), then the paths in pieces' seven (PIECES)
  void* a[sg::kMusPiecesTab + sg::kMusPieces] = {};
  for (int i = 0; i < 43; ++i) a[i] = tabs[i];
  a[51] = tabs[43];
  for (int i = 52; i < sg::kMusPiecesTab + sg::kMusPieces; ++i) a[i] = tabs[i - 8];
  int at = 0;
#if defined(D16_BODY_PATH_POLY)
  if (const char* why = sg::mus_poly_check_tables<T>(NM, NQ, a, at)) {
    if (err && err_cap) std::snprintf(err, err_cap, "mus_poly_check: %s (%d)", why, at);
    return false;
  }
#endif
  if (const char* why = sg::mus_pieces_check_tables<T>(NM, NQ, NSLOT, NS, a, at)) {
    if (err && err_cap) std::snprintf(err, err_cap, "mus_pieces_check: %s (%d)", why, at);
    return false;
  }
#elif defined(D16_BODY_PATH_POLY)
  void* a[60] = {};   // the polynomial paths' eight arrays follow the perm (tabs[44 ..], case_tables.POLY) at a[52 ..]
  for (int i = 0; i < 43; ++i) a[i] = tabs[i];
  a[51] = tabs[43];
  for (int i = 0; i < 8; ++i) a[52 + i] = tabs[44 + i];
  int at = 0;
  if (const char* why = sg::mus_poly_check_tables<T>(NM, NQ, a, at)) {
    if (err && err_cap) std::snprintf(err, err_cap, "mus_poly_check: %s (%d)", why, at);
    return false;
  }
#else
  void* a[52] = {};
  for (int i = 0; i < 43; ++i) a[i] = tabs[i];
  a[51] = tabs[43];
#endif
  sg::mus_upload_tables<T, NQ, NV>(out.pool, dims, a, out.mt, out.ms, out.mb);
  out.slot_to_csr = out.pool.template up<int>(slot_to_csr_h, static_cast<size_t>(nnz));
  out.nnz = nnz;
  if (!out.slot_to_csr || !out.mt.site_off || !out.mt.site_rec || !out.mt.site_mmask || !out.ms.erec_i || !out.ms.erec_f)
    return fail("table allocation failed");
  return true;
}

// One world per 32-thread warp: relative slot FK, then each muscle's path length and/or moment-arm row using the
// step's exact path and row templates (muscle_path, KMUS_PATHG, KMUS_ROW).
//   WRITE_L: write l_MTU [n, NM] to L_o
//   WRITE_R: write dl/dq to R_o:
//     SPARSE == false: dense [n, NM, NV] (unwritten entries zeroed in-kernel, so one launch suffices)
//     SPARSE == true:  sparse CSR [n, nnz] written through slot_to_csr in ascending dof order per row
template <class T, bool WRITE_L, bool WRITE_R, bool SPARSE>
__global__ void __launch_bounds__(32)
k_transmission(js::soft::MuscleTables<T> t, sg::MusSlots<T> sl, const int* __restrict__ slot_to_csr,
               const T* __restrict__ q_g, T* __restrict__ L_o, T* __restrict__ R_o, int nnz) {
  using namespace js::soft;
  using namespace js::soft::gpu;
  const int w = blockIdx.x, lane = threadIdx.x;
  __shared__ T q[NQ];
  __shared__ js::kin::Pose<T> pose[NSLOT];
  __shared__ T rsh[(WRITE_R && kShRow) ? 32 * MKD : 1];
  for (int i = lane; i < NQ; i += 32) q[i] = q_g[static_cast<long long>(w) * NQ + i];
  __syncwarp();
  mus_rel_fk<T>(sl, q, pose, lane);
  ModelView<MVShared> mv(w);
  for (int m = lane; m < NM; m += 32) {
    js::so3::Vec3<T> p[NS];
    int np = 0; D16_PE_VAR(T, pe)
    const T l = muscle_path<NS, T>(t, mv, pose, q, m, p, D16_PE_ARG(np, WRITE_R ? &pe : nullptr));
    if constexpr (WRITE_L) {
      L_o[static_cast<long long>(w) * NM + m] = l;
    }
    if constexpr (WRITE_R) {
      js::so3::Vec3<T> g[NS];
      KMUS_PATHG<NS, T>(p, np, g);
      T r[MKD];
      const EntryRecs<T> R{sl.erec_i, sl.erec_f};
      int nd;
      if constexpr (kShRow) {
        nd = KMUS_ROW<NS, MKD, 0, T, T>(t, mv, R, pose, q, m, p, g, np, D16_PE_ARG(rsh + lane * MKD, &pe));
        JS_MUS_UNROLL
        for (int k = 0; k < MKD; ++k) r[k] = rsh[lane * MKD + k];
      } else {
        nd = KMUS_ROW<NS, MKD, 0, T, T>(t, mv, R, pose, q, m, p, g, np, D16_PE_ARG(r, &pe));
      }
      const int r0 = t.row_off[m];
      if constexpr (SPARSE) {
        T* row_out = R_o + static_cast<long long>(w) * nnz;
        JS_MUS_UNROLL
        for (int k = 0; k < MKD; ++k)
          if (k < nd) row_out[slot_to_csr[r0 + k]] = r[k];
      } else {
        T* row_out = R_o + (static_cast<long long>(w) * NM + m) * NV;
        for (int d = 0; d < NV; ++d) row_out[d] = T(0);
        JS_MUS_UNROLL
        for (int k = 0; k < MKD; ++k)
          if (k < nd) row_out[t.row_dof[r0 + k]] = r[k];
      }
    }
  }
}

}  // namespace d16::transmission
