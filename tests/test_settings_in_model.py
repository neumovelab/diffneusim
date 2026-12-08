"""The settings that change results live in the model file (its "option" block, as MuJoCo reads <option>), never in an API call or the
environment: the fibre solve's fixed Newton count (fibre_newton_iters), the reset's fibre equilibrium (reset_rounds, reset_schedule,
reset_f32) and the contact floor (floor), with the options already there. CPU only, nothing is built:
  - the block's new keys are checked: their types and ranges, reset_rounds and reset_schedule not both, reset_f32 only with a schedule
  - the former names are refused with where the setting is now: the G1's law option D16_G1_LAW (its law file is given where the law is
    made) and the viewer's DN_VIEW_FIBER_INIT_ITERS (the model's reset_rounds), through diffneusim.options.set and in the environment
  - the G1's GPU extension holds one law per process: another law file after the first is refused
Model.load's side (each set from the model file, another value given another way refused): tests/test_option_integrity.py; the engine
reading them back, Data's dtype and the tape budget's results: tests/test_settings_in_model_gpu.py.

    python -m pytest tests/test_settings_in_model.py -q
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffneusim import options  # noqa: E402
from diffneusim.model import model_option, write_model  # noqa: E402

BODY = "M356C-SRC"


@pytest.mark.parametrize("option, match", [
    ({"fibre_newton_iters": 0}, "fibre_newton_iters is a positive integer"),
    ({"fibre_newton_iters": 6.0}, "fibre_newton_iters is a positive integer"),
    ({"fibre_newton_iters": True}, "fibre_newton_iters is a positive integer"),
    ({"reset_rounds": -1}, "reset_rounds is a positive integer"),
    ({"reset_schedule": []}, r"reset_schedule is \[\[rounds, dt\], ...\]"),
    ({"reset_schedule": [[8, 0]]}, r"reset_schedule is \[\[rounds, dt\], ...\]"),
    ({"reset_schedule": [[0, 0.1]]}, r"reset_schedule is \[\[rounds, dt\], ...\]"),
    ({"reset_schedule": [8, 0.1]}, r"reset_schedule is \[\[rounds, dt\], ...\]"),
    ({"reset_schedule": [[8, "0.1"]]}, r"reset_schedule is \[\[rounds, dt\], ...\]"),
    ({"reset_schedule": [[8, 0.1]], "reset_rounds": 4}, "the schedule sets the rounds"),
    ({"reset_f32": True}, "give the schedule too"),
    ({"reset_f32": 1}, "reset_f32 is true or false"),
    ({"floor": ""}, "option floor is a floor build's suffix"),
    ({"floor": 3}, "option floor is a floor build's suffix"),
])
def test_bad_values_are_refused(tmp_path, option, match):
    p = write_model(tmp_path / "m.dnmodel", BODY, option)
    with pytest.raises(AssertionError, match=match):
        model_option(p)


def test_good_values_are_read(tmp_path):
    o = {"fibre_newton_iters": 8, "reset_schedule": [[8, 0.1], [4, 2.0]], "reset_f32": True, "floor": "rhlsdef_n6t12"}
    assert model_option(write_model(tmp_path / "a.dnmodel", BODY, o)) == o
    assert model_option(write_model(tmp_path / "b.dnmodel", BODY, {"reset_rounds": 12})) == {"reset_rounds": 12}
    assert options.schedule_option([[8, 0.1], [4, 2.0]], "x") == "8:0.1,4:2.0"


@pytest.mark.parametrize("name, where", [("D16_G1_LAW", "law_path"), ("DN_VIEW_FIBER_INIT_ITERS", "reset_rounds")])
def test_former_names_are_refused(name, where):
    with pytest.raises(AssertionError, match=f"{name} is no longer an engine option: the setting is .*{where}"):
        options.set(**{name: "x"})
    with pytest.raises(AssertionError, match=f"{name}='x' is set in the process environment, which the engine never reads: .*{where}"):
        options.check_environment({name: "x"})


def test_a_model_setting_in_the_environment_names_its_model_option():
    with pytest.raises(AssertionError, match="ENGINE14_KFIB='8' is set in the process environment, which the engine never reads: the "
                                             "setting is the model option fibre_newton_iters"):
        options.check_environment({"ENGINE14_KFIB": "8"})
    assert set(options.MODEL_SET) <= set(options.ENGINE_OPTIONS)


def test_one_g1_law_per_process(tmp_path):
    """the G1 extension's model handle holds the law of its first init; another law file in the same process is refused before
    anything is built"""
    pytest.importorskip("torch")
    from diffneusim.engine import soft_capi, soft_engine as SE
    held = list(SE._LAW)
    try:
        SE._LAW[:] = [soft_capi.LAW.resolve()]
        other = tmp_path / "floor_only.json"
        other.write_bytes(soft_capi.LAW.read_bytes())
        with pytest.raises(AssertionError, match="one G1 law per process"):
            SE.load_ext(law_path=other)
    finally:
        SE._LAW[:] = held
