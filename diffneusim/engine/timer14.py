"""The engine's timer: MuJoCo's mjData.timer for the GPU engine (Data(m, n, timer=True); d.timer, d.reset_timer()).

Per stage, the time the engine's calls took on the GPU and their number (MuJoCo's mjTimerStat: duration, number):
  step      the forward control step: dn.step's engine step, dn.diff.step's taped step
  adjoint   the taped step's backward (the engine's adjoint and the cotangents' boundary)
A stage's time runs from the engine's first launch of a call to its last on the current stream (bindings/timer_ext.cu reads the GPU's
nanosecond clock there), so it holds the engine's kernels and the gaps between them, and not the caller's work before or after. It
accumulates on the device: no host read per call, and a call captured in a CUDA graph adds its time at every replay. Reading d.timer
copies it to the host (one sync). Off by default (timer=False): nothing is loaded or launched, the engine runs as without it; on, the
results are the same bit for bit (the stamps write only the timer's own buffer).
"""
import collections

import torch

from diffneusim import options
from diffneusim._paths import ROOT

STAGES = ("step", "adjoint")
TimerStat = collections.namedtuple("TimerStat", "duration number")   # seconds, calls (mjTimerStat's fields)
_EXT = {}


def load_ext():
    """the timer's own extension (bindings/timer_ext.cu), built once per content tag; the engine's build is not touched"""
    if "ext" in _EXT:
        return _EXT["ext"]
    import importlib.util
    from diffneusim.engine.ext_load import load   # torch's load, its build lock waited on with a bound (ext_load.py)
    from diffneusim.engine import torch_req
    torch_req.check()
    s = importlib.util.spec_from_file_location("d16_build_tag", ROOT / "engine" / "build_tag.py")
    BT = importlib.util.module_from_spec(s)
    s.loader.exec_module(BT)
    flags = ["-O3", "-std=c++17", "-DNDEBUG"]
    src = ROOT / "bindings" / "timer_ext.cu"
    tag = BT.tag(ROOT, [src], flags)
    e = load(name=f"dn_timer_{tag}", sources=[str(src)], extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"], verbose=False)
    options.record_build(f"dn_timer_{tag}", flags)
    _EXT["ext"] = e
    return e


class Timer:
    """per stage (start, duration in ns, calls) on the device; begin(stage) and end(stage) launch the stamps on the current stream"""

    def __init__(self, device):
        self.ext = load_ext()
        self.t = torch.zeros(len(STAGES), 3, dtype=torch.int64, device=device)

    def begin(self, stage):
        self.ext.stamp(self.t, STAGES.index(stage), False)

    def end(self, stage):
        self.ext.stamp(self.t, STAGES.index(stage), True)

    def read(self):
        """{stage: TimerStat(duration in s, number)}: one copy to the host"""
        h = self.t.cpu()
        return {s: TimerStat(float(h[i, 1]) * 1e-9, int(h[i, 2])) for i, s in enumerate(STAGES)}

    def reset(self):
        """durations and counts to zero, in place (a graph that holds the buffer keeps it)"""
        self.t[:, 1:].zero_()
