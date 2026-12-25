"""The substep option's limit and contact terms (core/soft/gpu/body14.cuh x14_substep_sol): a build with another substep
(-DD16_X14_TIMESTEP, -DD16_X14_NSUB) takes MuJoCo's refsafe (a solref time constant at least 2 x timestep) at its own substep, not at
the law's. Checked on the CPU engine's value array (x14cpu_values, the substep build's readback) for a copy of M356C-SRC's law:
  - a limit's and a contact pair's time constant set to r0, and another limit and pair in direct mode (solref <= 0), at a substep h:
    every limit's and pair's (K, B) is MuJoCo's sol_param at h, bit for bit, and every other value is the header's. Three cases: 3 ms at
    1 ms (between 2 h and 2 x the law's 2 ms: kept at 3 ms, where the header's precomputed terms, which a build before this fix ran,
    raise it to 4 ms), 1.5 ms at 1 ms (raised to 2 h = 2 ms, the header 4 ms) and 4.5 ms at 2.5 ms (raised to 2 h = 5 ms, the header
    keeps 4.5 ms). The direct rows are the header's. The float32 engine's array is the float64 one rounded to float32
  - the same law with the option at the law's own substep (5 of 2 ms): the header's values, bit for bit
  - the shipped law (every time constant at least 7.5 ms) at a substep of 1 ms: the header's values, bit for bit
  - the shipped terrain floor (its boxes' pairs after the body's own) at a substep of 1 ms: its header's values, bit for bit
  - engine14's import refuses a time constant under twice the substep, not under twice the law's timestep: an outside body whose
    every limit and pair time constant is 3 ms imports at 1 ms (must-not-fire), the same at 1.5 ms is refused (must-fire)
  - the generator refuses a law whose solref or solimp is not 2 and 5 numbers (must-fire: a 4-number solimp; must-not-fire: every
    shipped law, whose regenerated headers are the shipped headers followed by the option's block)
The GPU engine's terms: tests/test_substep_refsafe_gpu.py.

    python -m pytest tests/test_substep_refsafe.py -q      (a C++ compiler; no GPU)
"""
import json
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "data"))
from diffneusim.engine import gen14  # noqa: E402
from diffneusim.model import body_info, read_law, shipped_law  # noqa: E402
from refsafe_body import stage_body  # noqa: E402

BODY = "M356C-SRC"

RUN = r'''
import sys, json, ctypes, re; sys.path.insert(0, {root!r})
import numpy as np
from diffneusim.engine import gen_body, cpu_lib, x14cpu
if {floor!r}:   # a shipped floor's build, on its shipped headers
    G = cpu_lib.ROOT / "core" / "soft" / "gpu" / "generated"
    hdr = dict(tag={floor!r}, header_root=None, headers=(), x14=G / re.search(r'generated/(x14_soft_\w+\.cuh)', (G / "body_{floor}.cuh").read_text()).group(1))
else:
    hdr = gen_body.ensure_headers({law!r}, {case!r}, {model!r})
flags = ["-DD16_X14_MILLARD", "-DD16_X14_TIMESTEP={h!r}", "-DD16_X14_NSUB={n}"]
lib = cpu_lib.build(hdr["tag"], flags=flags, no_varinit=True, header_root=hdr["header_root"], headers=hdr["headers"])
E = x14cpu.X14Cpu(lib, {case!r}, 1)
E.L.x14cpu_timestep.restype = ctypes.c_double
assert E.L.x14cpu_timestep() == {h!r}, E.L.x14cpu_timestep()   # the build runs the substep
text = hdr["x14"].read_text()
nvals = int(re.search(r"NVALS = (\d+)", text).group(1))
out = np.zeros(nvals, np.float64)
assert E.L.x14cpu_values(1, E.h, out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == nvals
E32 = x14cpu.X14Cpu(lib, {case!r}, 0)
out32 = np.zeros(nvals, np.float64)
assert E.L.x14cpu_values(0, E32.h, out32.ctypes.data_as(ctypes.POINTER(ctypes.c_double))) == nvals
print("RESULT " + json.dumps(dict(values=out.tolist(), values32=out32.tolist(), header=str(hdr["x14"]))))
'''


def sol_param(solref, solimp, h):
    """MuJoCo's refsafe and (K, B) of one row (impedance.h sol_param, stiffness_damping): an independent reference"""
    r0, r1 = solref
    i1 = min(0.9999, max(0.0001, solimp[1]))
    if r0 > 0:
        r0 = max(r0, 2 * h)
    K = 1 / max(1e-15, i1 * i1 * r0 * r0 * r1 * r1) if r0 > 0 else -r0 / max(1e-15, i1 * i1)
    B = 2 / max(1e-15, i1 * r0) if r1 > 0 else -r1 / max(1e-15, i1)
    return K, B


def header(path):
    t = pathlib.Path(path).read_text()
    g = lambda k: int(re.search(rf"\b{k} = (\d+)", t).group(1))   # noqa: E731
    vals = [float(x) for x in re.search(r"constexpr double kValues\[\d+\] = \{([^}]*)\}", t).group(1).split(",")]
    return dict(values=vals, o_lim=g("O_LIM"), o_pair=g("O_PAIR"), nlim=g("NLIM"), npr=g("NPR"))


def stage(tmp, change=None):
    """a copy of the body's law (change(L) edits it), its case and model in tmp"""
    b = body_info(BODY)
    src = shipped_law(b["tag"])
    L = read_law(src)
    if change is not None:
        change(L)
    tmp.mkdir(parents=True, exist_ok=True)
    law = tmp / src.name
    law.write_text(json.dumps(L))
    return law, b


def values(law, b, h, n, floor=""):
    code = RUN.format(root=str(ROOT), law=str(law), case=str(b["case"]), model=str(b["model"]), h=h, n=n, floor=floor)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    x = json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:])
    return x["values"], x["values32"], header(x["header"]), read_law(law)


def short_rows(r0):
    """the first limit and pair at time constant r0, the second limit and pair in direct mode (solref = -K, -B)"""
    def change(L):
        L["limits"][0]["solref"][0] = L["pairs"][0]["solref"][0] = r0
        L["limits"][1]["solref"] = [-20000.0, -300.0]
        L["pairs"][1]["solref"] = [-30000.0, -400.0]
    return change


@pytest.mark.parametrize("h, n, r0, applied", [(0.001, 10, 0.003, 0.003), (0.001, 10, 0.0015, 0.002), (0.0025, 4, 0.0045, 0.005)])
def test_a_time_constant_takes_refsafe_at_the_substep(tmp_path, h, n, r0, applied):
    law, b = stage(tmp_path / "short", short_rows(r0))
    V, V32, H, L = values(law, b, h, n)
    want = list(H["values"])
    for rows, off, w in ((L["limits"], H["o_lim"] + 5, 12), (L["pairs"], H["o_pair"] + 3, 10)):
        for i, x in enumerate(rows):
            want[off + w * i], want[off + w * i + 1] = sol_param(x["solref"], x["solimp"], h)
    bad = [i for i, (x, y) in enumerate(zip(V, want)) if x != y]
    assert not bad, [(i, V[i], want[i], H["values"][i]) for i in bad[:8]]
    bad32 = [i for i, (x, y) in enumerate(zip(V32, V)) if x != float(np.float32(y))]
    assert not bad32, [(i, V32[i], V[i]) for i in bad32[:8]]
    # the r0 rows: the applied time constant (r0, or 2 h where refsafe raises it), where the header holds max(r0, 2 x 2 ms)
    for off, x in ((H["o_lim"] + 5, L["limits"][0]), (H["o_pair"] + 3, L["pairs"][0])):
        assert x["solref"][0] == r0 and max(r0, 2 * h) == applied
        assert V[off:off + 2] == list(sol_param([applied, x["solref"][1]], x["solimp"], 0.0)), off
        assert V[off] != H["values"][off], off
    # the direct rows: no refsafe, the header's
    for off in (H["o_lim"] + 5 + 12, H["o_pair"] + 3 + 10):
        assert V[off:off + 2] == H["values"][off:off + 2], off


def test_the_laws_own_substep_is_the_headers_values(tmp_path):
    law, b = stage(tmp_path / "short", short_rows(0.003))
    V, _, H, _ = values(law, b, 0.002, 5)
    assert V == H["values"]


def test_time_constants_of_at_least_twice_the_laws_timestep_are_the_headers_values(tmp_path):
    law, b = stage(tmp_path / "shipped")
    V, _, H, L = values(law, b, 0.001, 10)
    assert min(x["solref"][0] for x in L["limits"] + L["pairs"]) >= 0.004
    assert V == H["values"]


def test_a_terrain_floors_pairs_have_their_own_rows():
    b = body_info(BODY)
    tag = next(t for t in b["floors"] if t.endswith("_stairs"))
    V, _, H, L = values(shipped_law(tag), b, 0.001, 10, floor=tag)
    assert H["npr"] == len(L["pairs"]) > len(read_law(shipped_law(b["tag"]))["pairs"])
    assert V == H["values"]


IMPORT = r'''
import sys, json; sys.path.insert(0, {root!r})
import diffneusim as dn
m = dn.Model.load({body!r})
from diffneusim.engine import engine14 as E
print("RESULT " + json.dumps([E.DT, E.NSUB, E.DT_LAW, E.NSUB_LAW]))
'''


@pytest.mark.parametrize("tc, ok", [(0.003, True), (0.0015, False)])
def test_the_engines_import_takes_refsafe_at_the_substep(tmp_path, tc, ok):
    body = stage_body(tmp_path / "body", BODY, 0.001, 10, tc)
    r = subprocess.run([sys.executable, "-c", IMPORT.format(root=str(ROOT), body=str(body))], capture_output=True, text=True)
    if ok:
        assert r.returncode == 0, r.stderr[-4000:]
        assert json.loads(next(ln for ln in r.stdout.splitlines() if ln.startswith("RESULT "))[7:]) == [0.001, 10, 0.002, 5]
    else:
        assert r.returncode != 0 and f"time constant {tc!r} under 2 x 0.001" in r.stderr, r.stderr[-4000:]


def test_the_generator_refuses_a_malformed_solimp(tmp_path):
    def bad(L):
        L["limits"][0]["solimp"] = L["limits"][0]["solimp"][:4]
    law, _ = stage(tmp_path / "bad", bad)
    (tmp_path / "out").mkdir()
    with pytest.raises(AssertionError, match="solref 2 numbers and solimp 5"):
        gen14.x14_header(law, tmp_path / "out")
    law, _ = stage(tmp_path / "good")
    gen14.x14_header(law, tmp_path / "out")
