"""The model's Newton cap on the GPU engine (tests/test_model_option.py for the option block and the CPU engine): Data for a copy of
M356C's model with "option": {"iterations": 12} runs the extension built with -DD16_X14_ITERATIONS=12, whose readback is 12, and one
control step from the keyframe runs; the shipped model runs the law's 6. Each in a fresh process (the options are per process).

    python -m pytest tests/test_model_option_gpu.py -q      (a CUDA GPU; the two builds exist or are made)
"""
import json
import pathlib
import subprocess
import sys

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim.model import body_path, read_model  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
BODY = "M356C-SRC"


def _run(model):
    code = f"""import sys; sys.path.insert(0, {str(ROOT)!r})
import numpy as np, torch
import diffneusim as dn
m = dn.Model.load({str(model)!r})
d = dn.Data(m, n=4)
q0 = torch.tensor(np.loadtxt(m.model_path.with_name(m.model_path.stem + "_qk.txt")), dtype=torch.float32, device="cuda")   # the keyframe
dn.reset(m, d, q0.expand(4, -1).contiguous())
dn.step(m, d, torch.full((4, m.nmus), 0.1, device="cuda"))
assert bool(torch.isfinite(d.q).all())
flags = [f for fl in dn.compiled_options().values() for f in fl if "ITERATIONS" in f]
print("RESULT", m.model_file.name, m.iterations, int(d.engine.ext.newton_iterations()), flags)
"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_gpu_model_cap(tmp_path):
    d = read_model(body_path(BODY))
    d["option"] = {"iterations": 12}
    p = tmp_path / "m356c_cap12.dnmodel"
    p.write_bytes(json.dumps(d).encode())
    r = _run(p)
    assert r.returncode == 0, r.stderr[-3000:]
    assert "RESULT m356c_cap12.dnmodel 12 12 ['-DD16_X14_ITERATIONS=12']" in r.stdout, r.stdout
    r = _run(BODY)
    assert r.returncode == 0, r.stderr[-3000:]
    assert f"RESULT {body_path(BODY).name} 6 6 []" in r.stdout, r.stdout
