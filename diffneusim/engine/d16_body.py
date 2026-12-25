"""The body a gate tool or run executes on. D16_BODY=<tag> names the body build: for a shipped body (D16_BODY_DIR unset),
core/soft/gpu/generated/body_<tag>.cuh; for an outside body (D16_BODY_DIR=<dir>), its body.toml description and headers generated into
the user's build cache ($XDG_CACHE_HOME/diffneusim/bodies/, never inside the package). D16_BODY is required (unset, the run is refused
with the shipped bodies' builds named). The values are read from the compiled body header so a tool cannot hold its own copy of them. For
shipped builds MODEL stays the body header's model line (exact parity with the shipped path); for an outside body MODEL comes from its
body.toml build description.
  TAG, BODY_DIR, EXTERNAL, HEADER_ROOT, HEADER, HEADERS, V (every D16_BODY_ value), QUATS (qpos addresses of the root's and the balls'
  quaternions), LAW (the law JSON), MODEL (the .dnmodel, for the CPU muscle references), fused() (the fused .dnmodel they load),
  build_flags() (nvcc / c++); X14 (the generated x14 header the body compiles), SPLIT (the split header for NV > 64, else None), NLIM (its
  limits, asserted equal to the law's), NLW (its limit mask words: a phase B header's, else None), PHASE_B (NV > 64: build_flags() then
  carries -DD16_NV_GT64) and SPLIT_WORDS (a phase B body's split storage words, the record's L_H; else None).
A tool picks up its sizes at import, so the whole process runs one body."""
import json
import re

from diffneusim.options import OPTIONS as _OPT

from diffneusim._paths import ROOT as ROOT  # the package directory
GPU = ROOT / "core" / "soft" / "gpu"
TAG = _OPT.get("D16_BODY", "")
BODY_DIR = _OPT.get("D16_BODY_DIR", "")


def _read(path):
    return {k: int(v) for k, v in re.findall(r"^#define D16_BODY_(\w+) (\d+)\s*$", path.read_text(), re.M)}


def _no_body():
    from diffneusim.model import bodies, body_info
    shipped = "; ".join(f"{n}: {body_info(n)['tag']}" for n in bodies() if body_info(n).get("tag"))
    return ("D16_BODY is not set: a run must name its body's engine build. Set D16_BODY (every task file in diffneusim-experiments does) to "
            f"one of the shipped bodies' builds ({shipped}) or one of a body's contact floors (models/BODIES.toml)")


assert TAG, _no_body()   # the 14x default this module once fell back to does not ship
if BODY_DIR:
    from diffneusim.engine import gen_body as _gen_body
    from diffneusim.model import read_body_dir as _read_body_dir
    _spec = _read_body_dir(BODY_DIR)
    assert TAG in _spec["laws"], f"D16_BODY={TAG!r} is not among {BODY_DIR}'s builds {sorted(_spec['laws'])}"
    _hdr = _gen_body.ensure_headers(_spec["laws"][TAG], _spec["case"], _spec["model"], build=_spec["build"])
    EXTERNAL = True
    HEADER_ROOT = _hdr["header_root"]
    HEADER = _hdr["body"]
    LAW = _spec["laws"][TAG]
    MODEL = _spec["model"]
    X14 = _hdr["x14"]
    SPLIT = _hdr["split"]
    HEADERS = _hdr["headers"]
else:
    from diffneusim.model import shipped_law as _shipped_law
    EXTERNAL = False
    HEADER_ROOT = None
    HEADER = GPU / "generated" / f"body_{TAG}.cuh"
    assert HEADER.exists(), f"D16_BODY={TAG}: no generated body header {HEADER}"
    _ht = HEADER.read_text()
    LAW = _shipped_law(TAG)
    _m = re.search(r"^// model: (\S+)$", _ht, re.M)
    assert _m is not None, f"{HEADER}: no model line (the body header names its model file)"
    MODEL = ROOT / "models" / _m.group(1)
    # the x14 header the build compiles: the body header's include
    _x = re.search(r'^#include "soft/gpu/generated/(x14_soft_\w+\.cuh)"$', _ht, re.M)
    assert _x is not None, f"{HEADER}: no x14 header include"
    X14 = GPU / "generated" / _x.group(1)
    SPLIT = None
    HEADERS = ()
assert MODEL.is_file(), f"D16_BODY={TAG}: missing model file {MODEL}"
V = _read(HEADER)
assert V, "no D16_BODY_ values read"
NQ, NV, NM, NPOSE, NTRI, NPR = V["NQ"], V["NV"], V["NM"], V["NPOSE"], V["NTRI"], V["NPR"]
TAPE_WORDS, TAPE_MUS = V["TAPE_WORDS"], V["TAPE_MUS"]
_xt = X14.read_text()
if re.search(r"^#define D16_BODY_BALLS\b", HEADER.read_text(), re.M):
    _bq_m = re.search(r"constexpr int kBallQ\[(\d+)\] = \{([^}]*)\};", _xt)
    assert _bq_m is not None, f"{X14}: missing kBallQ under D16_BODY_BALLS"
    _bq = [int(x) for x in _bq_m.group(2).split(",")]
    assert len(_bq) == int(_bq_m.group(1)) == max(1, V["NBALL"]), (X14.name, _bq, V["NBALL"])
    # the root's quaternion at qpos[3:7] (a free root), then the balls' (a non-free root, D16_BODY_NOFREE_ROOT, has only the balls')
    QUATS = (*(() if re.search(r"^#define D16_BODY_NOFREE_ROOT\b", _xt, re.M) else (3,)), *_bq[:V["NBALL"]])
else:
    QUATS = (3, V["BQ0"], V["BQ1"])
NLIM = int(re.search(r"\bNLIM = (\d+)\b", _xt).group(1))
_nlw = re.search(r"\bNLW = (\d+)\b", _xt)
NLW = int(_nlw.group(1)) if _nlw else None
# a phase B body (NV > 64): every build carries D16_NV_GT64, and the record's factors are the split storage's words (its generated
# split header, gen_split.py), not NTRI
PHASE_B = NV > 64
if not EXTERNAL:
    SPLIT = (GPU / "generated" / f"split_{TAG}.cuh") if PHASE_B else None
    HEADERS = (HEADER, X14) + ((SPLIT,) if SPLIT is not None else ())
SPLIT_WORDS = None
if PHASE_B:
    assert SPLIT is not None and SPLIT.is_file(), f"D16_BODY={TAG}: missing split header {SPLIT}"
    _sw = re.findall(r"\bWORDS = (\d+)\b", SPLIT.read_text())
    assert len(set(_sw)) == 1, _sw
    SPLIT_WORDS = int(_sw[0])
assert len(json.loads(LAW.read_text())["limits"]) == NLIM, f"{LAW.name} and {X14.name} disagree on the limits: regenerate the x14 header"


def fused(mrg, model, outdir):
    """The fused model a CPU reference loads, fused here from the body's model. The fusion is host dependent: the arithmetic on ARM and x86
    differs in the last bits (Mac against Linux on the armless: 204 of 13,221 numbers, at most 1.2e-14 relative), and so does the file's
    content tag. A gate that compares a CPU reference with a case's device run should load the fused file the case was exported from
    instead; this function takes no such file."""
    return mrg.fused(model, outdir)


def build_flags():
    """the compile flag of a build for this body: one argv entry, no shell quoting (torch's ninja build needs engine14's own form)"""
    inc = [f"-I{HEADER_ROOT}"] if EXTERNAL else []
    return (inc + [f'-DD16_BODY_HEADER="soft/gpu/generated/body_{TAG}.cuh"'] + (["-DD16_NV_GT64"] if PHASE_B else [])) if TAG else []


def cpu_flags():
    """the flags of the composed CPU library (soft14_capi plus the CPU muscle stage) for a phase B body: the
    macro's law variant, and the muscle stage's site and row capacities from the body header (MUSREF_NS / MUSREF_KD; their
    defaults are the 14x's 10 / 6, and load_model's CHECK stops the 416's 12-site muscles). Empty for the 14x and phase A, whose builds stay as they were"""
    return ["-DD16_NV_GT64", f"-DMUSREF_NS={V['NS']}", f"-DMUSREF_KD={V['MKD']}"] if PHASE_B else []
