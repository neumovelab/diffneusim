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
from diffneusim.options import ACT_INTEGRATORS, ACT_SMOOTHING_RANGE, check_control_timestep
from diffneusim.model.case import read_case
from diffneusim.model.fuse_fixed import fuse_fixed_bodies
from diffneusim.model.dnmodel import model_dims, parse as read_model

__all__ = ["read_model", "fuse_fixed_bodies", "read_case", "read_law", "model_dims", "bodies", "body_info", "body_of", "body_path",
           "shipped_law", "parse_build", "read_body_dir", "find_body_spec", "resolve_body_spec",
           "model_option", "resolve_body", "write_model", "BODY_FILE", "BODY_KEYS", "BUILD_KEYS"]

BODY_FILE = "body.toml"   # per-body build description inside an outside body directory (as models/BODIES.toml is for shipped bodies)
BODY_KEYS = ("model", "law", "case", "name", "floors", "build")
BUILD_KEYS = ("row_cf", "mus_split", "mus_fill", "mus_w2", "up_sweep")   # generator levers (engine/gen_body.py)

# a .dnmodel's "option" block: the engine settings the model carries, as MuJoCo's <option> (and <size>'s nconmax / njmax)
OPTION_KEYS = ("iterations", "fibre_newton_iters", "fibre_tolerance", "fibre_iterations", "activation_smoothing", "activation_integrator",
               "impact_iterations", "impact_tolerance", "impact_merge_tol",
               "timestep", "nsub", "control_timestep", "density", "fk_compile", "fk_pointwise", "twist_compile", "rom_knee", "nconmax", "njmax",
               "reset_rounds", "reset_schedule", "reset_f32", "floor", "muscle_read", "lane_world")
KINEMATICS_KEYS = ("fk_compile", "fk_pointwise", "twist_compile")   # the option block's kinematics switches (booleans; default true)
# the blocks a copy of a shipped body's model may add (resolve_body): its options, and its free objects with their contact pairs
# (diffneusim.objects: the format)
MODEL_BLOCKS = ("option", "objects", "object_pairs", "sensor")


def read_law(path):
    """the soft-contact law file (plain JSON) as a dict"""
    return json.loads(pathlib.Path(path).read_text())


def _toml_loads(text):
    if sys.version_info >= (3, 11):
        import tomllib
    else:                               # Python 3.10: the same parser, as a package
        import tomli as tomllib
    return tomllib.loads(text)


def _table():
    return _toml_loads((ROOT / "models" / "BODIES.toml").read_text(encoding="utf-8"))


def parse_build(raw, what="build"):
    """validate and normalize a body's generator levers (the [build] table shared by models/BODIES.toml and an outside body's body.toml)"""
    assert isinstance(raw, dict), f"{what}: build table is an object, got {raw!r}"
    unknown = sorted(set(raw) - set(BUILD_KEYS))
    assert not unknown, f"{what}: unknown build lever(s) {unknown} (takes {list(BUILD_KEYS)})"
    out = {}
    for k in ("row_cf", "mus_fill", "mus_w2", "up_sweep"):
        v = raw.get(k, False)
        assert isinstance(v, bool), f"{what}: build.{k} is true or false, got {v!r}"
        out[k] = v
    ms = raw.get("mus_split")
    if ms is not None:
        assert isinstance(ms, (list, tuple)) and len(ms) == 2 and all(
            isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in ms), (
            f"{what}: build.mus_split is [NS0, KD0] (two positive integers), got {ms!r}")
        ms = (int(ms[0]), int(ms[1]))
    out["mus_split"] = ms
    assert not ((out["mus_fill"] or out["mus_w2"]) and not out["mus_split"]), f"{what}: mus_fill and mus_w2 go with mus_split"
    return out


def shipped_law(tag):
    """a shipped build tag's soft-contact law JSON under models/derived/"""
    h, _, variant = tag.partition("_")
    laws = sorted((ROOT / "models" / "derived").glob(f"d16_soft_law_{h}*{'_' + variant if variant else ''}.json"))
    if not variant:
        laws = [p for p in laws if "_mmfloor" not in p.name]
    assert len(laws) == 1, f"D16_BODY={tag}: the law JSON: {laws}"
    return laws[0]


def bodies():
    """the shipped bodies, name -> .dnmodel path (models/BODIES.toml)"""
    return {name: ROOT / "models" / b["model"] for name, b in _table().items()}


def body_info(name):
    """a shipped body's entry: model (path), tag (the engine build, D16_BODY), floors (other contact-floor builds), case (path) and build
    (generator levers); a body without muscles (the G1) has no tag or case"""
    t = _table()
    assert name in t, f"{name!r} is not a shipped body ({', '.join(sorted(t))})"
    b = dict(t[name])
    b["model"] = ROOT / "models" / b["model"]
    if "case" in b:
        b["case"] = ROOT / "models" / b["case"]
    b["build"] = parse_build(b.get("build", {}), f"models/BODIES.toml [{name}]")
    return b


def read_body_dir(path):
    """read an outside body directory's build description (body.toml): its .dnmodel, soft-contact law JSON, muscle case directory, optional
    contact-floor laws and optional [build] generator levers (the same levers models/BODIES.toml holds for shipped bodies)"""
    d = pathlib.Path(path).resolve()
    assert d.is_dir(), f"{path}: not a body directory"
    cfg = d / BODY_FILE
    assert cfg.is_file(), f"{d}: missing {BODY_FILE} (an outside body directory holds its {BODY_FILE} build description)"
    raw = _toml_loads(cfg.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"{cfg}: expected a TOML table"
    unknown = sorted(set(raw) - set(BODY_KEYS))
    assert not unknown, f"{cfg}: unknown key(s) {unknown} (takes {list(BODY_KEYS)})"
    for k in ("model", "law", "case"):
        assert k in raw and isinstance(raw[k], str) and raw[k], f"{cfg}: required string key {k!r}"
    model = (d / raw["model"]).resolve()
    assert model.suffix == ".dnmodel" and model.is_file(), f"{cfg}: model {model} is not an existing .dnmodel file"
    law = (d / raw["law"]).resolve()
    assert law.suffix == ".json" and law.is_file(), f"{cfg}: law {law} is not an existing JSON file"
    case = (d / raw["case"]).resolve()
    assert (case / "case.json").is_file() and (case / "case.bin").is_file(), f"{cfg}: case {case} must hold case.json and case.bin"
    name = raw.get("name", d.name)
    assert isinstance(name, str) and name, f"{cfg}: name must be a non-empty string, got {name!r}"
    build = parse_build(raw.get("build", {}), str(cfg))
    from diffneusim.engine.gen14 import law_tag
    tag = law_tag(read_law(law))[len("x14_soft_"):]
    laws = {tag: law}
    floors_raw = raw.get("floors", [])
    assert isinstance(floors_raw, list) and all(isinstance(x, str) and x for x in floors_raw), (
        f"{cfg}: floors is a list of law JSON paths, got {floors_raw!r}")
    floor_tags = []
    for fp in floors_raw:
        lp = (d / fp).resolve()
        assert lp.suffix == ".json" and lp.is_file(), f"{cfg}: floor law {lp} is not an existing JSON file"
        ftag = law_tag(read_law(lp))[len("x14_soft_"):]
        assert ftag not in laws, f"{cfg}: duplicate build tag {ftag!r} in floors ({lp})"
        laws[ftag] = lp
        floor_tags.append(ftag)
    return dict(name=name, external=True, body_dir=d, model=model, case=case, law=law, tag=tag, floors=floor_tags, laws=laws, build=build)


def _shipped_spec(name):
    b = body_info(name)
    spec = dict(b, name=name, external=False, body_dir=None)
    if "tag" in b:
        tags = [b["tag"], *b.get("floors", ())]
        spec["laws"] = {t: shipped_law(t) for t in tags}
        spec["law"] = spec["laws"][b["tag"]]
    return spec


def _same_without_blocks(a_path, b_path):
    a, b = read_model(a_path), read_model(b_path)
    for k in MODEL_BLOCKS:
        a.pop(k, None)
        b.pop(k, None)
    return a == b


def body_of(path):
    """the shipped body a .dnmodel path is (by its resolved path), or None"""
    p = pathlib.Path(path).resolve()
    hit = [n for n, m in bodies().items() if m.resolve() == p]
    return hit[0] if hit else None


def model_option(path):
    """a .dnmodel's "option" block ({} without one): the engine settings that stay with the model, as MuJoCo reads its <option>.
    iterations: the 14x Newton solve's iteration cap, a positive integer (Model.load sets X14_ITERATIONS from it; without it the
    law's own cap). fibre_tolerance and fibre_iterations, together: the step's Millard fibre solve runs the fixed count and, a fibre whose
    residual before the last of those iterations was at or above fibre_tolerance (F_max units, a positive number), on until
    |R| < fibre_tolerance or fibre_iterations iterations in all (a positive integer past the fixed count,
    which the engine checks), and a fibre that ends at the cap flags its world (Model.load
    sets X14_FIBRE_TOL / X14_FIBRE_ITERS from them; without them the fixed count, every iteration). activation_smoothing: the muscles'
    activation law is the smooth one of OpenSim's DeGrooteFregly2016Muscle with this tanh steepness b (a positive number; that class's
    activation_dynamics_smoothing; core/soft/muscle.h muscle_dynamics), for every muscle (Model.load sets X14_ACT_SMOOTHING from it;
    without it the default law, MuJoCo's muscle activation with tausmooth). activation_integrator: the step that advances every
    muscle's activation over a substep, "euler" (explicit Euler, MuJoCo's; the default) or "implicit_exp_midpoint" (the implicit
    exponential midpoint step, second order; core/soft/muscle.h act_root), with either law (Model.load sets X14_ACT_INTEGRATOR from it
    when it is not "euler"). impact_iterations and impact_tolerance
    (independent, each optional, for a model with objects): the impact phase's projected Gauss-Seidel sweep cap (a positive integer; without
    it 20,000) and stopping tolerance (a positive number, relative sweep step dmax <= tol max(1, max |p|); without it 1e-6 in float32 and
    1e-13 in float64); reaching the cap without meeting tolerance holds the world and flags it (Model.load sets X14_IMPACT_ITERS /
    X14_IMPACT_TOL from them). impact_merge_tol (optional, for a model with objects): a number in [0, 1), the fraction of its own
    trace below which the impact phase drops a contact of a round whose frame rows the kept contacts already span (deepest first, by
    the Schur complement of its 3 x 3 block of J M^-1 J'; a dropped contact stays in the soft solve). 0 or without it no contact is
    dropped and the solve is the one without this option bit for bit; Model.load sets X14_IMPACT_MERGE_TOL from it (a derived value is
    1e-3, see diffneusim.options). timestep and nsub, together:
    the control step's substeps, nsub (a positive integer) of timestep seconds (a positive number), in place of the law's; the
    engine checks that the control step's duration is the law's (Model.load sets X14_TIMESTEP / X14_NSUB from them; without them
    the law's substeps). control_timestep, with both of them: the control step in seconds (a positive number), the interval at which the
    excitation is applied and the sensors are read, when it is not the law's; nsub x timestep equals it exactly, as decimal numbers
    (Model.load sets X14_CONTROL_TIMESTEP from it). density: the medium's density in kg / m^3, a positive number (MuJoCo's <option density>), which the objects' air
    forces read (diffneusim.objects). fk_compile, fk_pointwise and twist_compile, booleans (true when left out: the faster
    implementation): diffneusim.kinematics(m) runs its forward kinematics compiled (fk_compile; false: eager), the compiled form's
    constant contractions as pointwise products (fk_pointwise; false: matmuls) and its body twists compiled (twist_compile; false:
    eager), for calls whose outputs enter the backward; the paper's values are all false (diffneusim.options.FAST_DEFAULTS). They change
    the kinematics' rounding, not the engine's step. rom_knee: the hips' range spring past its bound, "legacy" (the default, every
    release's law) or "refsafe" (linear past the knee where its explicit step reaches omega h = 1/2, stable far past the bound;
    diffneusim.rom); Model.load sets X14_ROM_KNEE from it. nconmax and njmax, together: the substep's contact and constraint-row
    capacity (MuJoCo's <size nconmax njmax>), 64 and 255 (the default build) or nconmax 96, 128, 160 or 192 with njmax in 287..1023 one
    short of a 32-row word, e.g. 192 and 831 (Model.load sets X14_CAPACITY from them; without them the option's value, 64 / 255 by
    default). fibre_newton_iters: the fibre solve's fixed Newton count in the step and the reset, a positive integer (Model.load sets
    ENGINE14_KFIB from it; without it 6, every release's). reset_rounds: the reset's fibre equilibrium rounds, a positive integer (without
    it 8, every release's); reset_schedule instead: the reset's launches of the fibre solve as [[rounds, dt], ...] (rounds a positive
    integer, dt a positive number of seconds; the first from the seed, the rest in place; Model.load sets X14_MILLARD_EQUIL_SCHEDULE for
    a Millard case, X14_EQUIL_SCHEDULE for a Geyer one); reset_f32: true runs that schedule's rounds at a float32 engine's own precision
    (a Millard case's; without it, or false, on float64 copies; Model.load sets X14_MILLARD_RESET_F32). floor: the contact floor, one of
    the body's other floor builds by its suffix (models/BODIES.toml "floors", e.g. "rhlsdef_n6t12"; without it the body's own).
    muscle_read: true builds the engine with the per-muscle read (a Millard body without coupled objects; Data's muscle_read, diff.step's
    last output; without it, or false, the build without it). lane_world: true runs the GPU step's muscle stage, and its reverse, with a
    world per lane in place of a world per warp (core/soft/gpu/k_mus_lw.cuh; Model.load sets X14_LANE_WORLD from it), the same law in
    another order of operations, so float32 results are not the default's bit for bit; without it, or false, the default stage. A Millard
    body of nv <= 64, with the fixed fibre count and the default activation law, without the muscle read. Another key is refused."""
    o = read_model(path).get("option", {})
    assert isinstance(o, dict), f"{path}: \"option\" is an object, got {o!r}"
    unknown = sorted(set(o) - set(OPTION_KEYS))
    assert not unknown, f"{path}: unknown option {unknown} (a model's option block takes {list(OPTION_KEYS)})"
    if "iterations" in o:
        it = o["iterations"]
        assert isinstance(it, int) and not isinstance(it, bool) and it > 0, f"{path}: option iterations is a positive integer, got {it!r}"
    assert ("fibre_tolerance" in o) == ("fibre_iterations" in o), f"{path}: options fibre_tolerance and fibre_iterations go together"
    if "fibre_tolerance" in o:
        ft, fi = o["fibre_tolerance"], o["fibre_iterations"]
        assert isinstance(ft, (int, float)) and not isinstance(ft, bool) and 0 < ft < float("inf"), \
            f"{path}: option fibre_tolerance is a positive number (|R| in F_max units), got {ft!r}"
        assert isinstance(fi, int) and not isinstance(fi, bool) and fi > 0, f"{path}: option fibre_iterations is a positive integer, got {fi!r}"
    if "activation_smoothing" in o:
        b = o["activation_smoothing"]
        # float32's normal range: the float kernels narrow b to float (a larger b is inf there, a smaller one subnormal or 0); the
        # comparison is exact for an int too, so a huge JSON integer is refused here rather than overflowing float() later
        assert isinstance(b, (int, float)) and not isinstance(b, bool) and ACT_SMOOTHING_RANGE[0] <= b <= ACT_SMOOTHING_RANGE[1], \
            (f"{path}: option activation_smoothing is a positive number (the tanh steepness b) in float32's normal range "
             f"{list(ACT_SMOOTHING_RANGE)}, got {b!r}")
    if "activation_integrator" in o:
        ai = o["activation_integrator"]
        assert isinstance(ai, str) and ai in ACT_INTEGRATORS, \
            f"{path}: option activation_integrator is one of {list(ACT_INTEGRATORS)}, got {ai!r}"
    if "impact_iterations" in o:
        ii = o["impact_iterations"]
        assert isinstance(ii, int) and not isinstance(ii, bool) and ii > 0, \
            f"{path}: option impact_iterations is a positive integer, got {ii!r}"
    if "impact_tolerance" in o:
        it = o["impact_tolerance"]
        assert isinstance(it, (int, float)) and not isinstance(it, bool) and 0 < it < float("inf"), \
            f"{path}: option impact_tolerance is a positive number, got {it!r}"
    if "impact_merge_tol" in o:
        mt = o["impact_merge_tol"]
        assert isinstance(mt, (int, float)) and not isinstance(mt, bool) and 0 <= mt < 1, \
            f"{path}: option impact_merge_tol is a number in [0, 1), got {mt!r}"
    assert ("timestep" in o) == ("nsub" in o), f"{path}: options timestep and nsub go together"
    if "timestep" in o:
        h, ns = o["timestep"], o["nsub"]
        assert isinstance(h, (int, float)) and not isinstance(h, bool) and 0 < h < float("inf"), \
            f"{path}: option timestep is a positive number (seconds), got {h!r}"
        assert isinstance(ns, int) and not isinstance(ns, bool) and ns > 0, f"{path}: option nsub is a positive integer, got {ns!r}"
    if "control_timestep" in o:
        ct = o["control_timestep"]
        assert "timestep" in o, f"{path}: option control_timestep needs timestep and nsub (the control step is their product)"
        assert isinstance(ct, (int, float)) and not isinstance(ct, bool) and 0 < ct < float("inf"), \
            f"{path}: option control_timestep is a positive number (seconds), got {ct!r}"
        check_control_timestep(h, ns, ct, path)
    if "density" in o:
        rho = o["density"]
        assert isinstance(rho, (int, float)) and not isinstance(rho, bool) and 0 < rho < float("inf"), \
            f"{path}: option density is a positive number (kg / m^3), got {rho!r}"
    if "rom_knee" in o:
        assert o["rom_knee"] in ("legacy", "refsafe"), f"{path}: option rom_knee is \"legacy\" or \"refsafe\", got {o['rom_knee']!r}"
    for k in KINEMATICS_KEYS:
        if k in o:
            assert isinstance(o[k], bool), f"{path}: option {k} is true or false, got {o[k]!r}"
    assert ("nconmax" in o) == ("njmax" in o), f"{path}: options nconmax and njmax go together"
    if "nconmax" in o:
        from diffneusim.options import capacity_option
        nc, nr = o["nconmax"], o["njmax"]
        assert all(isinstance(x, int) and not isinstance(x, bool) for x in (nc, nr)), \
            f"{path}: options nconmax and njmax are integers, got {nc!r} and {nr!r}"
        capacity_option(nc, nr)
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
    if "muscle_read" in o:
        assert isinstance(o["muscle_read"], bool), f"{path}: option muscle_read is true or false, got {o['muscle_read']!r}"
    if "lane_world" in o:
        assert isinstance(o["lane_world"], bool), f"{path}: option lane_world is true or false, got {o['lane_world']!r}"
        no = [k for k in ("fibre_tolerance", "activation_smoothing", "muscle_read") if o.get(k)]
        no += ["activation_integrator"] if o.get("activation_integrator", "euler") != "euler" else []
        assert not (o["lane_world"] and no), (f"{path}: option lane_world runs the fixed fibre count and the default activation law, without "
                                              f"the muscle read: not together with {', '.join(no)}")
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


def find_body_spec(body):
    """look up a body as (spec, model_file), or None if `body` is neither a shipped body (name, .dnmodel, or MODEL_BLOCKS copy) nor an
    outside body directory (holding body.toml, or a .dnmodel inside it). Fails fast if a present body.toml is malformed."""
    if not body:
        return None
    known = bodies()
    if str(body) in known:
        return _shipped_spec(str(body)), known[str(body)]
    p = pathlib.Path(body)
    if p.is_dir():
        if (p / BODY_FILE).is_file():
            spec = read_body_dir(p)
            return spec, spec["model"]
        return None
    if p.suffix != ".dnmodel" or not p.is_file():
        return None
    if (p.parent / BODY_FILE).is_file():
        spec = read_body_dir(p.parent)
        if p.resolve() == spec["model"].resolve() or _same_without_blocks(p, spec["model"]):
            return spec, p
        return None
    hit = body_of(p)
    if hit is not None:
        return _shipped_spec(hit), p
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
            return _shipped_spec(name), p
    return None


def resolve_body_spec(body):
    """Model.load's body -> (spec, model_file), as MuJoCo's mj_loadXML loads a model from any path: a shipped body's name, its .dnmodel,
    a copy of one differing only in MODEL_BLOCKS, or an outside body directory holding body.toml (or a .dnmodel inside it)"""
    known = bodies()
    if str(body) in known:
        return _shipped_spec(str(body)), known[str(body)]
    p = pathlib.Path(body)
    if p.is_dir():
        spec = read_body_dir(p)
        return spec, spec["model"]
    assert p.suffix == ".dnmodel" and p.is_file(), (
        f"{body!r} is neither a shipped body ({', '.join(sorted(known))}), a body directory holding {BODY_FILE}, nor a .dnmodel file")
    if (p.parent / BODY_FILE).is_file():
        spec = read_body_dir(p.parent)
        if p.resolve() == spec["model"].resolve() or _same_without_blocks(p, spec["model"]):
            return spec, p
        raise AssertionError(f"{p} is not {spec['model']}, nor a copy of it that differs only in its {', '.join(MODEL_BLOCKS)} blocks")
    hit = find_body_spec(p)
    if hit is not None:
        return hit
    raise AssertionError(f"{p} is not a shipped body's model, nor a copy of one that differs only in its {', '.join(MODEL_BLOCKS)} "
                         f"blocks (or place it in a body directory with {BODY_FILE})")


def resolve_body(body):
    """Model.load's body -> (body name, its model file): a shipped body's name, its .dnmodel, a copy differing only in MODEL_BLOCKS, or an
    outside body directory holding body.toml (or a .dnmodel inside it)"""
    spec, model_file = resolve_body_spec(body)
    return spec["name"], model_file


def body_path(body):
    """a shipped body's name (see bodies()), an outside body directory holding body.toml, or a .dnmodel file's path -> the .dnmodel path"""
    known = bodies()
    if str(body) in known:
        return known[str(body)]
    p = pathlib.Path(body)
    if p.is_dir():
        return read_body_dir(p)["model"]
    assert p.suffix in (".dnmodel", ".jmodel") and p.is_file(), (
        f"{body!r} is neither a shipped body ({', '.join(sorted(known))}), a body directory holding {BODY_FILE}, nor a .dnmodel file")
    return p
