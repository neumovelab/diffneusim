"""The reset schedule of a Geyer case, the Geyer-root reset: the model option reset_schedule, [[rounds, dt], ...] with dt in seconds,
which Model.load turns into X14_EQUIL_SCHEDULE for a Geyer case (options.py): the reset runs the schedule's launches of the fibre solve
(the first from the seed, the rest in place) instead of the unset reset's 8 rounds at dt 0.002 s; e.g. [[8, 0.1], [4, 2.0]], 8 rounds at
0.1 s then 4 at 2.0 s, which brings a Geyer case's fibres to the static root.
  - the parse: "8:0.1,4:2.0" -> [(8, 0.1), (4, 2.0)]; a malformed value is refused
  - the CPU engine (G356-SRC's Geyer case, float64, the keyframe), each case in a fresh process: with the schedule, the reset is its
    launches one after the other bit for bit (equil_log the schedule) and differs from the unset reset; unset, the reset is today's (8
    rounds at dt 0.002 s); on a Millard case (M356C-SRC) the same option is the Millard reset's schedule, and X14_EQUIL_SCHEDULE set
    directly is refused
  - the GPU engine (a CUDA GPU): reset with the schedule through Data (equil_log the schedule), float64, within 1e-9 of the CPU engine's

    python -m pytest tests/test_equil_schedule.py -q      (a C++ compiler; the GPU case needs a CUDA GPU)
"""
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim import options  # noqa: E402

SCHED = "8:0.1,4:2.0"
SCHED_OPTION = [[8, 0.1], [4, 2.0]]   # the same as the model option reset_schedule
NO_VARINIT = False   # the CPU engine's build without -ftrivial-auto-var-init (a GCC < 12 host; cpu_lib.build's no_varinit)

CPU = r'''
import sys; sys.path.insert(0, {root!r})
import numpy as np, torch
import diffneusim as dn, diffneusim.options as O
from diffneusim.model import body_info, write_model
{pre}
m = dn.Model.load({model!r})
from diffneusim.engine import cpu_lib, cpu14
info = body_info(m.body)
lib = cpu_lib.build(info["tag"], flags=["-DD16_X14_MILLARD"] if m.law == "millard" else [], no_varinit={nv})
E = cpu14.CpuEngine14(1, torch.float64, str(info["case"]), lib)
q = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float64)[None]
a = torch.full((1, m.nmus), 0.05, dtype=torch.float64)
l0 = torch.as_tensor(E.case["lopt"], dtype=torch.float64)[None].clone()
r = E.equil_lce(q, l0, a, torch.ones(1, dtype=torch.bool)).numpy()
x = l0.numpy()
for k, d in (E.equil_schedule or [(8, 0.002)]):
    x = E.E.equil(q.numpy(), x, a.numpy(), k, dt=d)
np.savez({out!r}, reset=r, manual=x)
print("RESULT", E.equil_schedule, E.equil_log, E.millard_schedule)
'''


def _cpu(tmp_path, body="G356-SRC", sched=None, name="r", pre=""):
    """the CPU reset of `body`, or of a copy of its model with the option reset_schedule `sched` ([[rounds, dt], ...])"""
    out, model = tmp_path / f"{name}.npz", body
    if sched is not None:
        model = str(tmp_path / f"{name}.dnmodel")
        pre += f"\nwrite_model({model!r}, {body!r}, {{'reset_schedule': {sched!r}}})"
    r = subprocess.run([sys.executable, "-c", CPU.format(root=str(ROOT), pre=pre, model=model, nv=NO_VARINIT, out=str(out))],
                       capture_output=True, text=True)
    return r, out


def test_parse():
    assert options.parse_schedule("X14_EQUIL_SCHEDULE", SCHED) == [(8, 0.1), (4, 2.0)]
    assert options.parse_schedule("X14_EQUIL_SCHEDULE", "") is None
    for bad in ("8", "8:", ":0.1", "0:0.1", "8:0", "8:-1", "a:b", "8:0.1;4:2", "8:1e-3", "8:0.1,"):
        with pytest.raises(AssertionError, match="rounds:dt"):
            options.parse_schedule("X14_EQUIL_SCHEDULE", bad)


def test_the_model_option_reads_as_the_engine_option():
    assert options.schedule_option(SCHED_OPTION, "reset_schedule") == SCHED


def test_cpu_reset_runs_the_schedule(tmp_path):
    r, out = _cpu(tmp_path, sched=SCHED_OPTION, name="sched")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT [(8, 0.1), (4, 2.0)] [(8, 0.1), (4, 2.0)] None" in r.stdout, r.stdout
    z = np.load(out)
    assert np.array_equal(z["reset"], z["manual"]), "the reset is not the schedule's launches"
    r0, out0 = _cpu(tmp_path, name="unset")
    assert r0.returncode == 0, r0.stderr[-3000:]
    assert "RESULT None [(8, 0.002)] None" in r0.stdout, r0.stdout
    z0 = np.load(out0)
    assert np.array_equal(z0["reset"], z0["manual"]), "the unset reset is not 8 rounds at dt 0.002 s"
    assert not np.array_equal(z["reset"], z0["reset"]), "the schedule changed nothing"
    print(f"\n[schedule] CPU f64: |reset(schedule) - reset(unset)| max {float(np.abs(z['reset'] - z0['reset']).max()):.3e}")


def test_millard_case_takes_it_as_its_own_schedule(tmp_path):
    """on a Millard case the model option is the Millard reset's schedule (X14_MILLARD_EQUIL_SCHEDULE), not the Geyer one's"""
    r, _ = _cpu(tmp_path, body="M356C-SRC", sched=SCHED_OPTION, name="millard")
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT None [(8, 0.1), (4, 2.0)] [(8, 0.1), (4, 2.0)]" in r.stdout, r.stdout


def test_the_engine_option_set_directly_is_refused(tmp_path):
    """X14_EQUIL_SCHEDULE set directly, with a model that does not carry the schedule: refused, naming the model option"""
    r, _ = _cpu(tmp_path, name="direct", pre=f"O.set(X14_EQUIL_SCHEDULE={SCHED!r})")
    assert r.returncode != 0 and "X14_EQUIL_SCHEDULE='8:0.1,4:2.0' is set, but" in r.stderr and "reset_schedule" in r.stderr, \
        r.stderr[-3000:]


GPU = r'''
import sys; sys.path.insert(0, {root!r})
import numpy as np, torch
import diffneusim as dn
from diffneusim.model import write_model
write_model({model!r}, "G356-SRC", {{"reset_schedule": {sched!r}}})
m = dn.Model.load({model!r})
d = dn.Data(m, n=2, dtype=torch.float64)
q = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float64, device="cuda")[None].expand(2, -1).contiguous()
a = torch.full((2, m.nmus), 0.05, dtype=torch.float64, device="cuda")
l0 = torch.as_tensor(m.case["lopt"], dtype=torch.float64, device="cuda")[None].expand(2, -1).contiguous()
r = d.engine.equil_lce(q, l0.clone(), a, torch.ones(2, dtype=torch.bool, device="cuda"))
np.save({out!r}, r[0].cpu().numpy())
print("RESULT", d.engine.equil_schedule, d.engine.equil_log)
'''


def test_gpu_reset_runs_the_schedule(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    out = tmp_path / "gpu.npy"
    code = GPU.format(root=str(ROOT), sched=SCHED_OPTION, model=str(tmp_path / "gpu.dnmodel"), out=str(out))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT [(8, 0.1), (4, 2.0)] [(8, 0.1), (4, 2.0)]" in r.stdout, r.stdout
    rc, outc = _cpu(tmp_path, sched=SCHED_OPTION, name="cpu")
    assert rc.returncode == 0, rc.stderr[-3000:]
    g, c = np.load(out), np.load(outc)["reset"][0]
    rel = float(np.max(np.abs(g - c) / np.maximum(1.0, np.abs(c))))
    print(f"\n[schedule] GPU f64 against CPU f64: {rel:.2e} (relative)")
    assert rel < 1e-9, rel
