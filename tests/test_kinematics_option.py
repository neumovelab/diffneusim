"""The kinematics' compile switches are model options (a .dnmodel's "option" block: fk_compile, fk_pointwise, twist_compile), and the
render look is a render option (RenderOptions.look); the engine options they were (DN_FK_COMPILE, DN_FK_POINTWISE, DN_TWIST_COMPILE,
DN_RENDER_LOOK) are refused with where each setting is now.
  - the option block takes the three as booleans and refuses anything else; diffneusim.model.write_model writes a copy that resolves to
    its body
  - diffneusim.kinematics(m) builds its monitor from the loaded model's option block: true when left out (the faster forms), false
    from a copy that sets them (the paper's, diffneusim.options.FAST_DEFAULTS)
  - with fk_compile and twist_compile false, a call whose output enters the backward runs eager (nothing compiled), and its outputs
    and gradients equal the eager form's
  - options.set and check_environment refuse the four former options, naming the model or render option
No GPU: the kinematics run on the CPU, eager.

    python -m pytest tests/test_kinematics_option.py -q
"""
import pathlib
import sys
import types

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim import api, options  # noqa: E402
from diffneusim.model import (KINEMATICS_KEYS, body_path, model_dims, model_option, read_model, resolve_body,  # noqa: E402
                              write_model)

BODY = "M356C-SRC"
PAPER = {k: paper for k, (default, paper) in options.FAST_DEFAULTS.items()}


def _model(option_file):
    """the two fields kinematics() reads from a loaded Model (Model.load sets both): its shipped model and its option block"""
    return types.SimpleNamespace(model_path=pathlib.Path(body_path(BODY)), model_option=model_option(option_file))


def test_fast_defaults_are_the_kinematics_options():
    assert tuple(options.FAST_DEFAULTS) == KINEMATICS_KEYS
    assert all(v == (True, False) for v in options.FAST_DEFAULTS.values())


def test_option_block_takes_booleans(tmp_path):
    p = write_model(tmp_path / "paper.dnmodel", BODY, PAPER)
    assert resolve_body(p) == (BODY, p)
    assert model_option(p) == PAPER
    for i, bad in enumerate(({"fk_compile": 0}, {"fk_pointwise": "false"}, {"twist_compile": None})):
        q = write_model(tmp_path / f"bad{i}.dnmodel", BODY, bad)
        with pytest.raises(AssertionError, match="true or false"):
            model_option(q)


def test_kinematics_reads_the_model_option(tmp_path):
    mon = api.kinematics(_model(body_path(BODY)), device="cpu")
    assert (mon._fk_compile, mon._fk_pointwise, mon._tw_compile) == (True, True, True)
    p = write_model(tmp_path / "paper.dnmodel", BODY, PAPER)
    mon = api.kinematics(_model(p), device="cpu")
    assert (mon._fk_compile, mon._fk_pointwise, mon._tw_compile) == (False, False, False)
    p = write_model(tmp_path / "eager_twists.dnmodel", BODY, {"twist_compile": False})
    mon = api.kinematics(_model(p), device="cpu")
    assert (mon._fk_compile, mon._fk_pointwise, mon._tw_compile) == (True, True, False)


def test_eager_switches_run_eager(tmp_path):
    """the paper's switches: a call that enters the backward compiles nothing, and equals the eager form bit for bit"""
    mon = api.kinematics(_model(write_model(tmp_path / "paper.dnmodel", BODY, PAPER)), device="cpu")
    nq, nv = model_dims(read_model(body_path(BODY)))[:2]
    g = torch.Generator().manual_seed(3)
    q = 0.2 * torch.randn(nq, 4, generator=g, dtype=torch.float64)
    q[3] += 1.0
    q[3:7] = q[3:7] / q[3:7].norm(dim=0, keepdim=True)
    qd = torch.randn(nv, 4, generator=g, dtype=torch.float64)
    bodies = list(range(len(mon.bodies)))

    def run(q, qd):
        pos, quat, com = mon.body_poses_subset(q, bodies=bodies, need_com=True)
        tw = mon.body_twists_from_poses(pos, quat, q, qd, bodies)
        return torch.cat([t.reshape(-1) for t in [pos[b] for b in bodies] + [quat[b] for b in bodies] + [com]
                          + [x for b in bodies for x in tw[b]]])

    qg, qdg = q.clone().requires_grad_(True), qd.clone().requires_grad_(True)
    out = run(qg, qdg)
    out.sum().backward()
    assert not mon._fk_compiled and not mon._tw_compiled
    with torch.no_grad():
        ref = run(q, qd)                       # a call outside the backward: the eager form in every configuration
    assert torch.equal(out.detach(), ref)


def test_former_options_refused():
    for name, where in (("DN_FK_COMPILE", "fk_compile"), ("DN_FK_POINTWISE", "fk_pointwise"), ("DN_TWIST_COMPILE", "twist_compile"),
                        ("DN_RENDER_LOOK", "RenderOptions.look")):
        assert name not in options.ENGINE_OPTIONS and name in options.MOVED
        with pytest.raises(AssertionError, match=f"no longer an engine option.*{where}"):
            options.set(**{name: "0"})
        with pytest.raises(AssertionError, match=f"{name}='0' is set in the process environment.*{where}"):
            options.check_environment({name: "0", "PATH": "/usr/bin"})
