#pragma once
// Does a muscle case fit the kernels it is about to run on? (PORT_DESIGN.md 7.1; C, 2026-11-06) A case from another body, or wider than its
// build, gives wrong physics with no error: -DNDEBUG drops the device asserts, the guarded loops skip the excess sites, and the upload takes
// nm and nslot from the case's own dims. Every binding that uploads tables calls this on the host, in every build, so all three share one
// check. nm, nslot and KD must equal the build's (g_ent holds lane * KD + k). The export's NS is only a capacity (myoLeg26's build runs NS 8 on
// a case that records 10), so sites and row entries are read from the tables themselves. No device or CUDA dependency:
// tools/d16_bodies/case_fits_plant.cpp plants each failure on the host.
namespace js::soft::gpu {
inline bool mus_case_fits(int case_nm, int case_nslot, int case_kd, const int* site_off, const int* row_off, int NM, int NSLOT, int NS, int KD) {
  if (case_nm != NM || case_nslot != NSLOT || case_kd != KD) return false;
  for (int m = 0; m < case_nm; ++m)
    if (site_off[m + 1] - site_off[m] > NS || row_off[m + 1] - row_off[m] > KD) return false;
  return true;
}
}  // namespace js::soft::gpu
