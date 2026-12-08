"""DiffNeuSim's model files, torch-free (json, numpy): the body, its fused form, the muscle case and the contact law.

    from diffneusim.model import read_model, fuse_fixed_bodies, read_case, read_law
    jm = read_model("models/<body>.dnmodel")            # the body file as a dict (JSON with // and /* */ comments)
    fused, body_map = fuse_fixed_bodies(jm)            # every welded body merged into its moving parent; body_map[i] = (new, pos, quat)
    case = read_case("<case dir>")                     # case.json + case.bin: named numpy arrays (the engine's muscle tables)
    law = read_law("models/derived/<law>.json")        # the body's soft-contact law parameters
    path = body_path("M356C-SRC")                      # a shipped body by name (bodies() lists them) -> its .dnmodel
    write_model("m.dnmodel", "M356C-SRC", option={"fk_compile": False})   # a copy of a shipped body's model with an option block
"""
import json
import pathlib
import sys

from diffneusim._paths import ROOT
from diffneusim.model.case import read_case
from diffneusim.model.fuse_fixed import fuse_fixed_bodies
from diffneusim.model.dnmodel import model_dims, parse as read_model

__all__ = ["read_model", "fuse_fixed_bodies", "read_case", "read_law", "model_dims", "bodies", "body_info", "body_of", "body_path",
           "model_option", "resolve_body", "write_model"]

OPTION_KEYS = ("iterations", "fibre_newton_iters", "timestep", "nsub", "fk_compile", "fk_pointwise", "twist_compile", "rom_knee",
               "reset_rounds", "reset_schedule", "reset_f32", "floor")   # a .dnmodel's "option" block: the engine settings the model
                                                                         # carries, as MuJoCo's <option>
KINEMATICS_KEYS = ("fk_compile", "fk_pointwise", "twist_compile")   # the option block's kinematics switches (booleans; default true)
# the blocks a copy of a shipped body's model may add (resolve_body): its options
MODEL_BLOCKS = ("option",)


def read_law(path):
    """the soft-contact law file (plain JSON) as a dict"""
    return json.loads(pathlib.Path(path).read_text())


def _table():
    if sys.version_info >= (3, 11):
        import tomllib
    else:                               # Python 3.10: the same parser, as a package
        import tomli as tomllib
    return tomllib.loads((ROOT / "models" / "BODIES.toml").read_text(encoding="utf-8"))


def bodies():
    """the shipped bodies, name -> .dnmodel path (models/BODIES.toml)"""
    return {name: ROOT / "models" / b["model"] for name, b in _table().items()}


def body_info(name):
    """a shipped body's entry: model (path), tag (the engine build, D16_BODY), floors (other contact-floor builds), case (path); a body
    without muscles (the G1) has no tag or case"""
    t = _table()
    assert name in t, f"{name!r} is not a shipped body ({', '.join(sorted(t))})"
    b = dict(t[name])
    b["model"] = ROOT / "models" / b["model"]
    if "case" in b:
        b["case"] = ROOT / "models" / b["case"]
    return b


def body_of(path):
    """the shipped body a .dnmodel path is (by its resolved path), or None"""
    p = pathlib.Path(path).resolve()
    hit = [n for n, m in bodies().items() if m.resolve() == p]
    return hit[0] if hit else None


def model_option(path):
    """a .dnmodel's "option" block ({} without one): the engine settings that stay with the model, as MuJoCo reads its <option>.
    iterations: the 14x Newton solve's iteration cap, a positive integer (Model.load sets X14_ITERATIONS from it; without it the
    law's own cap). timestep and nsub, together:
    the control step's substeps, nsub (a positive integer) of timestep seconds (a positive number), in place of the law's; the
    engine checks that the control step's duration is the law's (Model.load sets X14_TIMESTEP / X14_NSUB from them; without them
    the law's substeps). fk_compile, fk_pointwise and twist_compile, booleans (true when left out: the faster
    implementation): diffneusim.kinematics(m) runs its forward kinematics compiled (fk_compile; false: eager), the compiled form's
    constant contractions as pointwise products (fk_pointwise; false: matmuls) and its body twists compiled (twist_compile; false:
    eager), for calls whose outputs enter the backward; the paper's values are all false (diffneusim.options.FAST_DEFAULTS). They change
    the kinematics' rounding, not the engine's step. rom_knee: the hips' range spring past its bound, "legacy" (the default, every
    release's law) or "refsafe" (linear past the knee where its explicit step reaches omega h = 1/2, stable far past the bound;
    diffneusim.rom); Model.load sets X14_ROM_KNEE from it. fibre_newton_iters: the fibre solve's fixed Newton count in the step and
    the reset, a positive integer (Model.load sets ENGINE14_KFIB from it; without it 6, every release's). reset_rounds: the reset's
    fibre equilibrium rounds, a positive integer (without it 8, every release's); reset_schedule instead: the reset's launches of the
    fibre solve as [[rounds, dt], ...] (rounds a positive integer, dt a positive number of seconds; the first from the seed, the rest in
    place; a Millard case's: Model.load sets X14_MILLARD_EQUIL_SCHEDULE); reset_f32: true runs that schedule's rounds at a float32
    engine's own precision (without it, or false, on float64 copies; Model.load sets X14_MILLARD_RESET_F32). floor: the contact floor,
    one of the body's other floor builds by its suffix (models/BODIES.toml "floors", e.g. "rhlsdef_n6t12"; without it the body's own).
    Another key is refused."""
    o = read_model(path).get("option", {})
    assert isinstance(o, dict), f"{path}: \"option\" is an object, got {o!r}"
    unknown = sorted(set(o) - set(OPTION_KEYS))
    assert not unknown, f"{path}: unknown option {unknown} (a model's option block takes {list(OPTION_KEYS)})"
    if "iterations" in o:
        it = o["iterations"]
        assert isinstance(it, int) and not isinstance(it, bool) and it > 0, f"{path}: option iterations is a positive integer, got {it!r}"
    assert ("timestep" in o) == ("nsub" in o), f"{path}: options timestep and nsub go together"
    if "timestep" in o:
        h, ns = o["timestep"], o["nsub"]
        assert isinstance(h, (int, float)) and not isinstance(h, bool) and 0 < h < float("inf"), \
            f"{path}: option timestep is a positive number (seconds), got {h!r}"
        assert isinstance(ns, int) and not isinstance(ns, bool) and ns > 0, f"{path}: option nsub is a positive integer, got {ns!r}"
    if "rom_knee" in o:
        assert o["rom_knee"] in ("legacy", "refsafe"), f"{path}: option rom_knee is \"legacy\" or \"refsafe\", got {o['rom_knee']!r}"
    for k in KINEMATICS_KEYS:
        if k in o:
            assert isinstance(o[k], bool), f"{path}: option {k} is true or false, got {o[k]!r}"
    for k in ("fibre_newton_iters", "reset_rounds"):
        if k in o:
            assert isinstance(o[k], int) and not isinstance(o[k], bool) and o[k] > 0, f"{path}: option {k} is a positive integer, got {o[k]!r}"
    if "reset_schedule" in o:
        from diffneusim.options import schedule_option
        schedule_option(o["reset_schedule"], f"{path}: option reset_schedule")
        assert "reset_rounds" not in o, f"{path}: options reset_rounds and reset_schedule: the schedule sets the rounds, give one of them"
    if "reset_f32" in o:
        assert isinstance(o["reset_f32"], bool), f"{path}: option reset_f32 is true or false, got {o['reset_f32']!r}"
        assert not o["reset_f32"] or "reset_schedule" in o, f"{path}: option reset_f32 sets the precision of reset_schedule's rounds: give the schedule too"
    if "floor" in o:
        assert isinstance(o["floor"], str) and o["floor"], f"{path}: option floor is a floor build's suffix (a string), got {o['floor']!r}"
    return dict(o)


def write_model(path, body, option):
    """write a copy of a shipped body's .dnmodel (plain JSON) with an "option" block (a dict, model_option's keys); returns the path,
    which a run loads (diffneusim.Model.load(path)). Model.load checks the block."""
    jm = read_model(body_path(body))
    assert "option" not in jm, f"{body}: already has an option block (write_model starts from a shipped body)"
    jm["option"] = dict(option)
    p = pathlib.Path(path)
    p.write_bytes(json.dumps(jm).encode())
    return p


def resolve_body(body):
    """Model.load's body -> (shipped body name, its model file): a shipped body's name; its .dnmodel; or a copy of one that differs from
    it only in its option block (the engine is built for the shipped bodies, so the copy runs on its body's build, with its options)"""
    known = bodies()
    if str(body) in known:
        return str(body), known[str(body)]
    p = pathlib.Path(body)
    assert p.suffix == ".dnmodel" and p.is_file(), f"{body!r} is neither a shipped body ({', '.join(sorted(known))}) nor a .dnmodel file"
    hit = body_of(p)
    if hit is not None:
        return hit, p
    mine = read_model(p)
    for k in MODEL_BLOCKS:
        mine.pop(k, None)
    for name, path in known.items():
        if path.suffix != ".dnmodel" or not path.is_file():
            continue
        ref = read_model(path)
        for k in MODEL_BLOCKS:
            ref.pop(k, None)
        if ref == mine:
            return name, p
    raise AssertionError(f"{p} is not a shipped body's model, nor a copy of one that differs only in its {', '.join(MODEL_BLOCKS)} "
                         f"blocks (the engine runs the shipped bodies' builds)")


def body_path(body):
    """a shipped body's name (see bodies()) or a .dnmodel file's path -> the .dnmodel path"""
    known = bodies()
    if str(body) in known:
        return known[str(body)]
    p = pathlib.Path(body)
    assert p.suffix in (".dnmodel", ".jmodel") and p.is_file(),         f"{body!r} is neither a shipped body ({', '.join(sorted(known))}) nor a .dnmodel file"
    return p
