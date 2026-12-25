"""Regression test for objx14.cuh support-slot overflow (nd < 0 when obj_support exceeds KD = 16 DOFs).

Compiles the real objx14.cuh device code through the CPU fiber shim (core/cpu_engine/fiber/cuda_runtime.h) against a
temporary copy of a body header where one extra expanded-DOF entry is attached to a 16-DOF distal body (giving it 17
distinct chain DOFs > KD = 16, while another distal body keeps 16 == KD DOFs):
  1. obj_support returns -1 on the 17-DOF body and 16 on the 16-DOF body.
  2. Soft contact (law 0) on the 17-DOF body with contact count well below NC sets the hand overflow bit (counts[3] == 1)
     instead of silently dropping the contact; the 16-DOF body stays non-overflowing (counts[3] == 0).
  3. High-speed impact (law 1) on the 17-DOF body sets *ovf = true in obj_impact and sets counts[3] == 1 instead of
     silently suppressing the impact.

    python -m pytest tests/test_obj_support_overflow.py -q
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BODY_HDR = ROOT / "diffneusim" / "core" / "soft" / "gpu" / "generated" / "x14_soft_a944653edd64_mmfloor_rampsb3l_n6t12.cuh"

HARNESS = r'''
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "synth_17dof.cuh"
#define D16_X14_NS d16::x14_soft_a944653edd64_mmfloor_rampsb3l_n6t12
#include "soft/gpu/body14.cuh"
#include "soft/gpu/kp14.cuh"
#include "soft/gpu/l2x14.cuh"
#include "soft/gpu/l3.cuh"
#include "soft/gpu/objx14.cuh"

namespace OX = d16::objx14;
namespace MD = D16_X14_NS;

static void make_pack(double* pk, int law, double radius) {
  for (int i = 0; i < OX::kPk; ++i) pk[i] = 0.0;
  const double mass = 0.45;
  const double I = (2.0 / 3.0) * mass * radius * radius;
  pk[0] = mass;
  pk[1] = I; pk[2] = I; pk[3] = I;
  pk[4] = radius;
  pk[5] = 3.0;       // condim
  pk[6] = 0.7;       // mu
  pk[7] = -10000.0; pk[8] = -1000.0;
  pk[9] = 0.9; pk[10] = 0.95; pk[11] = 0.001; pk[12] = 0.5; pk[13] = 2.0;
  pk[14] = 0.002; pk[15] = 0.0;
  pk[19] = 0.0; pk[20] = 0.0; pk[21] = 1.0;  // floor_z
  pk[22] = 0.0;                              // has_floor = 0 (isolate body contact)
  pk[25] = -9.81;
  pk[26] = 0.002; pk[27] = 1.0; pk[28] = 1e-8; pk[29] = 0.01; pk[30] = 10.0; pk[31] = 10.0;
  pk[32] = static_cast<double>(law); pk[33] = 0.0;
  pk[36] = 0.5; pk[37] = 0.6; pk[38] = 0.7;
  // Body-pair parameters [40..57] (obj14.h unpack / body_params)
  pk[40] = static_cast<double>(law);
  pk[41] = 0.0;       // b_cone (pyramidal)
  pk[42] = 3.0;       // b_condim
  pk[43] = 0.7;       // b_mu
  pk[44] = -10000.0; pk[45] = -1000.0;
  pk[46] = 0.9; pk[47] = 0.95; pk[48] = 0.001; pk[49] = 0.5; pk[50] = 2.0;
  pk[51] = 0.002; pk[52] = 0.0;
  pk[55] = 0.5; pk[56] = 0.6; pk[57] = 0.7;
}

static int run_case(int geom_idx, int body_idx, int law, double vz) {
  static d16::kp14::Shared14<double> sh;
  std::memset(&sh, 0, sizeof(sh));
  for (int b = 0; b < MD::NB; ++b) {
    sh.xpos[b][0] = 0.0; sh.xpos[b][1] = 0.0; sh.xpos[b][2] = 1.0;
    sh.xquat[b][0] = 1.0; sh.xquat[b][1] = 0.0; sh.xquat[b][2] = 0.0; sh.xquat[b][3] = 0.0;
  }
  for (int e = 0; e < MD::NE; ++e) sh.eax[e][2] = 1.0;

  // Populate geom poses in L2 scratch (L2_GP_STORED = 1 at default 64/255 capacity)
  auto& g = *reinterpret_cast<d16::l2x14::L2S<double>*>(&sh.a);
  std::memset(&g, 0, sizeof(g));
  g.gp[geom_idx][0] = 0.0; g.gp[geom_idx][1] = 0.0; g.gp[geom_idx][2] = 1.0;
  g.gp[geom_idx][3] = 1.0; g.gp[geom_idx][7] = 1.0; g.gp[geom_idx][11] = 1.0;

  std::vector<double> V(MD::O_PAIR + 64, 0.0);
  for (int e = 0; e < MD::NE; ++e) V[MD::O_ECOEF + e] = 1.0;
  for (int b = 0; b < MD::NB; ++b) { V[MD::O_BIW + 2 * b] = 1.0; V[MD::O_BIW + 2 * b + 1] = 1.0; }
  // Capsule geom at geom_idx: radius 0.03, half-length 0.05
  V[MD::O_GEOM + 15 * geom_idx + 0] = 0.03;
  V[MD::O_GEOM + 15 * geom_idx + 1] = 0.05;
  V[MD::O_GEOM + 15 * geom_idx + 2] = 0.0;

  std::vector<double> rec(OX::HL.words, 0.0);
  // Identity mass matrix M in hand (packed lower triangle) so obj_impact Cholesky succeeds if reached
  for (int i = 0; i < MD::NV; ++i) rec[OX::HL.M + i * (i + 1) / 2 + i] = 1.0;

  double pk[OX::kPk];
  make_pack(pk, law, 0.11);
  // Check unpack actually matches requested law
  auto up = js::soft::obj14::body_params(js::soft::obj14::unpack(pk));
  if (up.law != law) { std::fprintf(stderr, "unpack law mismatch %d != %d\n", up.law, law); return -99; }

  int goff[2] = {0, 1};
  int geoms[1] = {geom_idx};
  OX::ObjTab tab{pk, goff, geoms};

  // Sphere touching capsule from +z (dist = 0.135 - (0.11 + 0.03) = -0.005 < margin 0.002)
  double oq[7] = {0.0, 0.0, 1.135, 1.0, 0.0, 0.0, 0.0};
  double ov[6] = {0.0, 0.0, vz, 0.0, 0.0, 0.0};
  double ow[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  bool active[1] = {true};
  int coupled[1] = {0};
  std::vector<double> oh(OX::kOhBlock, 0.0);
  OX::ObjState<double> st{oq, ov, ow, active, coupled, oh.data(), nullptr};
  int nefc_out = 0;

  int nd_direct = -123;
  int imp_ovf_direct = -1;
  unsigned imp_fired_direct = 999u;
  cpu_cuda::run_warp([&](int lane) {
    if (lane == 0) {
      int dofs[OX::KD];
      double Jb[3][OX::KD];
      const double p[3] = {0.0, 0.0, 1.03};
      const double fr[9] = {0, 0, 1, 1, 0, 0, 0, 1, 0};
      nd_direct = OX::obj_support<double>(sh, V.data(), body_idx, p, fr, dofs, Jb);
    }
    __syncwarp();
    if (law == 1) {
      // one contact into the block directly and invoke obj_impact in isolation so obj_impact's own nd < 0 guard is verified independently
      double* cw = oh.data() + OX::kOhCon;
      if (lane == 0) {
        js::soft::tape_put_u(cw, 0, static_cast<uint32_t>(geom_idx));
        js::soft::tape_put_u(cw, 1, 0u);
        cw[2] = -0.005;
        cw[3] = 0.0; cw[4] = 0.0; cw[5] = 1.03;
        cw[6] = 0.0; cw[7] = 0.0; cw[8] = -1.0;  // normal from sphere (+z) toward body (-z) so vz = -5.0 gives vn = -5.0
        cw[9] = 1.0; cw[10] = 0.0; cw[11] = 0.0;
        js::soft::tape_put_u(cw, 12, 0u);
      }
      __syncwarp();
      bool ovf_i = false, moved_i = false, displaced_i = false;
      const unsigned fired_i = OX::obj_impact<double>(sh, V.data(), rec.data(), oh.data(), 0, tab, st, 1, &ovf_i, &moved_i, &displaced_i,
                                                      lane);
      if (lane == 0) { imp_ovf_direct = ovf_i ? 1 : 0; imp_fired_direct = fired_i; }
      __syncwarp();
    }
    bool displaced = false;
    OX::l2obj_world<double>(sh, V.data(), rec.data(), &nefc_out, 0, tab, st, lane, &displaced, false);
  });

  const uint32_t ovf_word = js::soft::tape_get_u(rec.data(), OX::HL.counts + 3);
  const uint32_t ncon_w = js::soft::tape_get_u(rec.data(), OX::HL.counts);
  std::printf("{\"geom\":%d,\"body\":%d,\"law\":%d,\"vz\":%.1f,\"nd\":%d,\"imp_ovf\":%d,\"imp_fired\":%u,\"ovf\":%u,\"ncon\":%u}\n",
              geom_idx, body_idx, law, vz, nd_direct, imp_ovf_direct, imp_fired_direct, ovf_word, ncon_w);
  return 0;
}

int main() {
  if (run_case(15, 37, 0, -0.1) != 0) return 1;  // 17-DOF body, soft contact (l2obj_world bad check)
  if (run_case(15, 37, 1, -5.0) != 0) return 2;  // 17-DOF body, high-speed impact (obj_impact + l2obj_world)
  if (run_case(45, 55, 0, -0.1) != 0) return 3;  // 16-DOF body, soft contact (must NOT overflow)
  if (run_case(45, 55, 1, -5.0) != 0) return 4;  // 16-DOF body, high-speed impact (must NOT overflow)
  return 0;
}
'''


def _make_synth_header(dst: pathlib.Path) -> None:
    """Copy the generated body header and move EBody[60] (EDof 23, off body 37 and 55's chains) to body 37 -> 17 DOFs."""
    src = BODY_HDR.read_text(encoding="utf-8")
    n_patched = 0

    def _repl(m: re.Match) -> str:
        nonlocal n_patched
        vals = [int(x.strip()) for x in m.group(2).split(",") if x.strip()]
        assert vals[60] == 56, f"unexpected EBody[60]={vals[60]}"
        vals[60] = 37
        n_patched += 1
        return m.group(1) + ", ".join(str(v) for v in vals) + m.group(3)

    patched = re.sub(r"([kcg]EBody\[\d*\]\s*=\s*\{)([^}]+)(\})", _repl, src)
    assert n_patched == 3, f"expected 3 EBody tables (k/c/g), patched {n_patched}"
    dst.write_text(patched, encoding="utf-8")


@pytest.mark.skipif(shutil.which("g++") is None or sys.platform == "win32", reason="needs Linux/macOS g++ for fiber shim")
def test_obj_support_overflow_propagates_to_ovf(tmp_path):
    _make_synth_header(tmp_path / "synth_17dof.cuh")
    cpp = tmp_path / "harness.cpp"
    exe = tmp_path / "harness"
    cpp.write_text(HARNESS, encoding="utf-8")
    cmd = [
        "g++", "-std=c++17", "-O2", "-DD16_X14_OBJ=1",
        "-I", str(ROOT / "diffneusim" / "core" / "cpu_engine" / "fiber"),
        "-I", str(ROOT / "diffneusim" / "core"),
        "-I", str(ROOT / "diffneusim" / "core" / "include"),
        "-I", str(ROOT / "diffneusim" / "core" / "soft" / "gpu"),
        "-I", str(tmp_path),
        str(cpp), "-o", str(exe),
    ]
    r_c = subprocess.run(cmd, capture_output=True, text=True)
    assert r_c.returncode == 0, f"compile failed:\n{r_c.stderr}"
    r = subprocess.run([str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, f"run failed (rc={r.returncode}):\n{r.stderr}\n{r.stdout}"
    rows = [json.loads(line) for line in r.stdout.strip().splitlines()]
    assert len(rows) == 4, rows

    # Body 37 (17 DOFs > KD=16): both soft (law 0) and high-speed impact (law 1) must report nd=-1 and ovf=1 (and obj_impact sets imp_ovf=1, fired=0)
    assert rows[0]["body"] == 37 and rows[0]["law"] == 0 and rows[0]["nd"] == -1 and rows[0]["ovf"] == 1, rows[0]
    assert (
        rows[1]["body"] == 37 and rows[1]["law"] == 1 and rows[1]["nd"] == -1
        and rows[1]["imp_ovf"] == 1 and rows[1]["imp_fired"] == 0 and rows[1]["ovf"] == 1
    ), rows[1]

    # Body 55 (16 DOFs == KD=16): both soft and high-speed impact must report nd=16 and ovf=0 (and obj_impact fires contact 0 cleanly)
    assert rows[2]["body"] == 55 and rows[2]["law"] == 0 and rows[2]["nd"] == 16 and rows[2]["ovf"] == 0, rows[2]
    assert (
        rows[3]["body"] == 55 and rows[3]["law"] == 1 and rows[3]["nd"] == 16
        and rows[3]["imp_ovf"] == 0 and rows[3]["imp_fired"] == 1 and rows[3]["ovf"] == 0
    ), rows[3]
