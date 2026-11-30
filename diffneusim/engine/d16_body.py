"""The body a gate tool runs on (2026-11-06; PORT_DESIGN.md section 5, "Gates", and 7.6). D16_BODY=<tag> names core/soft/gpu/generated/body_<tag>.cuh;
it is required (unset, the run is refused with the shipped bodies' builds named). The values are read from that header, the file the kernels compile, so a tool cannot hold its
own copy of them: 7.6's literal `(3, 24, 32)` normalizes quaternions at the 14x's addresses and silently corrupts another body's hinges.
  TAG, V (every D16_BODY_ value), QUATS (qpos addresses of the root's and the balls' quaternions), LAW (the law JSON), MODEL (the .dnmodel, for the
  CPU muscle references), fused() (the fused .dnmodel they load), build_flags() (nvcc / c++); X14 (the generated x14 header the body compiles), NLIM
  (its limits, asserted equal to the law's), NLW (its limit mask words: a phase B header's, else None), PHASE_B (NV > 64: build_flags() then
  carries -DD16_NV_GT64) and SPLIT_WORDS (a phase B body's split storage words, the record's L_H; else None).
A tool picks up its sizes at import, so the whole process runs one body."""
import json
import os
import re

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
GPU = ROOT / "core" / "soft" / "gpu"
TAG = os.environ.get("D16_BODY", "")


def _read(path):
    return {k: int(v) for k, v in re.findall(r"^#define D16_BODY_(\w+) (\d+)\s*$", path.read_text(), re.M)}


def _no_body():
    from diffneusim.model import bodies, body_info
    shipped = "; ".join(f"{n}: {body_info(n)['tag']}" for n in bodies() if body_info(n).get("tag"))
    return ("D16_BODY is not set: a run must name its body's engine build. Set D16_BODY (every task file in diffneusim-paper does) to "
            f"one of the shipped bodies' builds ({shipped}) or one of a body's contact floors (models/BODIES.toml)")


assert TAG, _no_body()   # the 14x default this module once fell back to does not ship
_h = GPU / "generated" / f"body_{TAG}.cuh"
assert _h.exists(), f"D16_BODY={TAG}: no {_h}: tools/d16_bodies/gen_body.py"
V = _read(_h)
_hash, _, _variant = TAG.partition("_")
_laws = sorted((ROOT / "models" / "derived").glob(f"d16_soft_law_{_hash}*{'_' + _variant if _variant else ''}.json"))
if not _variant:
    _laws = [p for p in _laws if "_mmfloor" not in p.name]
assert len(_laws) == 1, f"D16_BODY={TAG}: the law JSON: {_laws}"
LAW = _laws[0]
_m = re.search(r"^// model: (\S+)$", _h.read_text(), re.M)
assert _m is not None, f"{_h}: no model line: tools/d16_bodies/gen_body.py --model"
MODEL = ROOT / "models" / _m.group(1)
assert V, "no D16_BODY_ values read"
NQ, NV, NM, NPOSE, NTRI, NPR = V["NQ"], V["NV"], V["NM"], V["NPOSE"], V["NTRI"], V["NPR"]
TAPE_WORDS, TAPE_MUS = V["TAPE_WORDS"], V["TAPE_MUS"]
QUATS = (3, V["BQ0"], V["BQ1"])
# the x14 header the build compiles: the body header's include
_x = re.search(r'^#include "soft/gpu/generated/(x14_soft_\w+\.cuh)"$', _h.read_text(), re.M)
assert _x is not None, f"{_h}: no x14 header include"
X14 = GPU / "generated" / _x.group(1)
_xt = X14.read_text()
NLIM = int(re.search(r"\bNLIM = (\d+)\b", _xt).group(1))
_nlw = re.search(r"\bNLW = (\d+)\b", _xt)
NLW = int(_nlw.group(1)) if _nlw else None
# a phase B body (NV > 64, PHASE_B.md): every build carries D16_NV_GT64, and the record's factors are the split storage's words (its generated
# split header, gen_split.py), not NTRI (B3c item 4)
PHASE_B = NV > 64
SPLIT_WORDS = None
if PHASE_B:
    _sw = re.findall(r"\bWORDS = (\d+)\b", (GPU / "generated" / f"split_{TAG}.cuh").read_text())
    assert len(set(_sw)) == 1, _sw
    SPLIT_WORDS = int(_sw[0])
assert len(json.loads(LAW.read_text())["limits"]) == NLIM, f"{LAW.name} and {X14.name} disagree on the limits: regenerate the header (tools/d16_14x/gen14.py)"


def fused(mrg, model, outdir):
    """The fused model a CPU reference loads. D16_FUSED names the file the case was exported from. Otherwise it is fused here, which is host dependent: the arithmetic on ARM and x86 differs in the last bits (Mac
    against Linux on the armless: 204 of 13,221 numbers, at most 1.2e-14 relative), and so does the file's content tag. A gate that compares a CPU reference with a case's device run should set it."""
    return mrg.fused(model, outdir)


def build_flags():
    """the compile flag of a build for this body: one argv entry, no shell quoting (torch's ninja build needs engine14's own form)"""
    return ([f'-DD16_BODY_HEADER="soft/gpu/generated/body_{TAG}.cuh"'] + (["-DD16_NV_GT64"] if PHASE_B else [])) if TAG else []


def cpu_flags():
    """(B3d) the flags of the composed CPU library (tools/d16_14x/x14c_capi.cpp: soft14_capi plus the CPU muscle stage) for a phase B body: the
    macro's law variant, and the muscle stage's site and row capacities from the body header (muscle_ref_gate.cpp's MUSREF_NS / MUSREF_KD; its
    defaults are the 14x's 10 / 6, and load_model's CHECK stops the 416's 12-site muscles). Empty for the 14x and phase A, whose builds stay as they were"""
    return ["-DD16_NV_GT64", f"-DMUSREF_NS={V['NS']}", f"-DMUSREF_KD={V['MKD']}"] if PHASE_B else []
