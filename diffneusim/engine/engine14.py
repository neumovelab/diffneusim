"""The 14x engine (bindings/soft14_engine_ext.cu): the composed forward k_mus -> k_pre14 -> order -> k_post14 -> tail, one control
step of NSUB substeps on device tensors. The model: the generated law values (compiled in) and the muscle tables from a
case directory (case.json + case.bin; diffneusim.model.read_case).
  e = Engine14(n, dtype); out = e.control_step(q, v, warm, lce, a, u[, record=True])
State convention: the law's (MuJoCo's); soft14.from_old_engine converts the old engine's qd."""
import importlib.util
import json
import os
from diffneusim import options
from diffneusim.options import OPTIONS as _OPT
import pathlib
import re

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
from diffneusim._paths import ROOT as ROOT  # the package directory
from diffneusim.engine import d16_body as BODY  # noqa: E402   # the process's body: D16_BODY=<tag>, unset the 14x
NQ, NV, NM, NSUB, KFIB, DT = BODY.NQ, BODY.NV, BODY.NM, 5, 6, 0.002
# X14_TIMESTEP / X14_NSUB (a model's "option": {"timestep": h, "nsub": N}, which Model.load turns into them; read at import): the control
# step runs N substeps of h seconds in place of the law's NSUB_LAW of DT_LAW, a separate build (-DD16_X14_TIMESTEP, -DD16_X14_NSUB). The
# control step's duration stays the law's unless X14_CONTROL_TIMESTEP (the block's "control_timestep") states another, which N h must equal
# exactly (CONTROL_DT; no kernel reads it). The x14 header's contact and limit solref terms are precomputed with refsafe (a time constant
# at least 2 x timestep) at the law's timestep; the substep build recomputes them with refsafe at its own substep (body14.cuh
# x14_substep_sol, from the law's solref and solimp), so a time constant under 2 x the law's timestep keeps its value at a smaller
# substep. A time constant under 2 h, which refsafe would raise, is refused here, as before. The reset
# keeps the law's timestep (equil_lce), so both builds start from the same states. Objects take the law's timestep (objects14_gpu):
# refused with the option (Engine14)
NSUB_LAW, DT_LAW = NSUB, DT
SUBSTEP_FLAGS = options.substep_flags()
if SUBSTEP_FLAGS:
    DT, NSUB = options.substeps()
    options.check_substep_law(DT, NSUB, options.control_timestep(), json.loads(BODY.LAW.read_text()), BODY.LAW.name, (DT_LAW, NSUB_LAW))
CONTROL_DT = NSUB * DT if options.control_timestep() is None else options.control_timestep()   # the control step, seconds
SIZE_FIELDS = ("nq", "nv", "nm", "nb", "npr", "nsub", "ns", "mkd", "nslot")   # the extension's sizes()
# Millard's reset: the equilibration's rounds run the fibre solve at a
# larger dt than DT. Every round's fixed point is the static (v = 0) root at any dt, and a larger dt takes larger pseudo-time steps, so the
# rounds reach it fast; at DT, 8 damped rounds leave up to 5.5e-2 F_max. A very large dt alone (100) removes the damping that conditions the
# Newton and, from a cold start, cycles on the active curve's descending limb with a slack tendon (addmagProx_r at A = 1: 0.88 F_max). So
# the outer rounds run at EQUIL_DT_MILLARD[0] (the damping still conditions them) and EQUIL_POLISH_MILLARD more at EQUIL_DT_MILLARD[1]:
# 1.4e-11 F_max on the case's warm states and 5.4e-6 on the jump clip's cold starts (CPU f64, 8 + 4 rounds). Geyer's reset keeps DT and its
# 8 damped rounds (by design: not the isometric root; the census needed up to 1,229 rounds for that), so its call is unchanged.
EQUIL_DT_MILLARD, EQUIL_POLISH_MILLARD = (0.1, 2.0), 4
# ENGINE14_KFIB=n: the fibre's Newton count for this process (the model option fibre_newton_iters, which Model.load sets). Unset: KFIB.
KFIB_RUN = int(_OPT.get("ENGINE14_KFIB", str(KFIB)))
assert KFIB_RUN >= 1, KFIB_RUN
# X14_CAPACITY="contacts/rows": the substep's contact and constraint-row capacity (read at import; a model file's option nconmax / njmax sets
# it, Model.load). The default, 64/255, is the build and the record every release had; a larger one (96 to 192 contacts in 32-contact words,
# 287..1023 rows in 32-row words) is a separate build (-DD16_X14_CAP_EXT) whose record has wide counts (tape.h tape_wide) and whose solver runs
# the worlds over 256 rows on a third path (x14_engine_kernels.cuh kpost14_huge, 512 rows) and, past 511 rows, the worlds over 512 rows on a
# fourth (kpost14_giant); every other world runs the default's kernels. Past 128 contacts the solve's lanes hold the first 128 and read the
# rest from the hand. Past the capacity a substep overflows as before: the forward holds the world's state and the adjoint refuses the
# window (Window14.check).
CAPACITY_DEFAULT = (64, 255)
CAPACITY = tuple(int(x) for x in _OPT.get("X14_CAPACITY", "64/255").split("/"))
assert len(CAPACITY) == 2, f"X14_CAPACITY={_OPT.get('X14_CAPACITY')!r}: contacts/rows, as 128/511"
CAP_EXT = CAPACITY != CAPACITY_DEFAULT
if CAP_EXT:
    _c, _r = CAPACITY
    assert _c in (96, 128, 160, 192) and 255 < _r <= 1023 and (_r + 1) % 32 == 0, (
        f"X14_CAPACITY={_c}/{_r}: 64/255 (the default), or 96, 128, 160 or 192 contacts with 287..1023 rows, one short of a 32-row word "
        f"(as 255)")
NBIG = 1 if not CAP_EXT else (2 if CAPACITY[1] <= 511 else 3)   # k_order14's path counts: 2 at the larger capacity, 3 past 511 rows
# X14_ROM_KNEE: the hips' ball_rom spring past its bound, "legacy" (the default, every release's law) or "refsafe" (linear past the knee
# where its explicit step reaches omega h = 1/2: kp14.cuh limexp), a separate build (-DD16_ROM_KNEE_REFSAFE); read at import
ROM_KNEE_FLAGS = options.rom_knee_flags()
ACT_FLAGS = options.activation_flags()   # X14_ACT_SMOOTHING, X14_ACT_INTEGRATOR: the activation law and step (unset: none, the default)
FIBRE_FLAGS = options.fibre_flags()      # X14_FIBRE_TOL / X14_FIBRE_ITERS: the step's fibre solve to a tolerance (unset: none)
FLAG_FIBRE_CAP = options.FLAG_FIBRE_CAP      # a world's flag-word bit: a step's fibre ended at the cap above its tolerance (k_mus.cuh kFlagFibreCap)
FLAG_IMPACT_CAP = options.FLAG_IMPACT_CAP    # a world's flag-word bit: the impact phase's sweeps reached the cap without meeting tolerance (kFlagImpactCap)
# the option's fibre runs the fixed count's iterations first and goes on to its tolerance, so its cap is past that count
assert not FIBRE_FLAGS or int(_OPT["X14_FIBRE_ITERS"]) > KFIB_RUN, (
    f"X14_FIBRE_ITERS={_OPT['X14_FIBRE_ITERS']}: the fibre option's cap must exceed the fixed count ENGINE14_KFIB={KFIB_RUN} (its first "
    f"iterations)")
# X14_LANE_WORLD="1": the muscle stage with a world per lane (core/soft/gpu/k_mus_lw.cuh), a separate build (-DD16_X14_LANE_WORLD); read at import
LANE_WORLD = options.lane_world()
assert not (LANE_WORLD and (FIBRE_FLAGS or ACT_FLAGS)), "X14_LANE_WORLD: the fixed fibre count and the default activation law only"
ITER_FLAGS = options.iterations_flags()   # X14_ITERATIONS: the solve's iteration cap (unset: the law's; the default's flags unchanged)
_s = importlib.util.spec_from_file_location("case_tables", ROOT / "engine" / "case_tables.py")
KG = importlib.util.module_from_spec(_s); _s.loader.exec_module(KG)
_s = importlib.util.spec_from_file_location("d16_build_tag", ROOT / "engine" / "build_tag.py")
BT = importlib.util.module_from_spec(_s); _s.loader.exec_module(BT)
_EXT = {}


ADJ5 = False   # a development tool's --adj5 sets it; no path the paper ran does
ROWCF = False  # a development tool's --rowcf sets it; no path the paper ran does
KPOST9 = False  # the 416's kpost14 at 9 per SM; a development tool's --kpost9 sets it; no path the paper ran does
MUSREAD_PLANT = 0   # test builds only: k_mus.cuh's MUSREAD_PLANT in the muscle read's build (tests/data/muscle_read.py sets it)


MUSCLE_READ = ("tendon_force", "fibre_force", "fibre_length", "fibre_velocity")   # the read's values per muscle (k_mus.cuh kMusRead)
MUSCLE_READ_N = len(MUSCLE_READ)


def load_ext(fmad=True, millard=False, body=None, adj5=None, rowcf=None, kpost9=None, objects=None, reset_read=False, muscle_read=False):
    """millard: the Millard 2013 muscle law (-DD16_X14_MILLARD; a Millard case). body: a body's tag, the
    extension for core/soft/gpu/generated/body_<tag>.cuh, by default D16_BODY's. Unset, the 14x's Geyer build. The
    tag hashes every header the build reads and the body's own, and body is in _EXT's key, so a re-exported header or
    another body never reuses a cached extension. objects: the objects build (-DD16_X14_OBJ=<objects>, core/soft/gpu/objx14.cuh), for a
    scene whose objects touch the body (docs/free-objects.md); None, the default build. reset_read: the build with the reset's
    readout (-DD16_X14_RESET_READ, k_mus_imbalance; Engine14.imbalance loads it beside the stepping build, which it never replaces).
    muscle_read: the muscle read's build (-DD16_X14_MUSCLE_READ, k_mus.cuh; the model option muscle_read), whose step also writes the per-muscle read and whose adjoint takes
    its cotangent; a Millard body without coupled objects."""
    body = body if body is not None else (BODY.TAG or None)
    ext_body = body is not None and BODY.EXTERNAL and body == BODY.TAG
    adj5 = ADJ5 if adj5 is None else adj5
    assert not (adj5 and body is not None), "D16_X14_ADJ5 is the 14x's lever (a phase B body has stage A already)"
    rowcf = ROWCF if rowcf is None else rowcf
    assert not (rowcf and body is not None), "D16_X14_ROWCF is the 14x's lever (a body header sets D16_BODY_ROW_CF itself)"
    kpost9 = KPOST9 if kpost9 is None else kpost9
    key = (fmad, millard, body, adj5, rowcf) + ((("header_root", str(BODY.HEADER_ROOT)),) if ext_body else ()) + ((True,) if kpost9 else ()) + ((CAPACITY,) if CAP_EXT else ()) + tuple(ROM_KNEE_FLAGS) + tuple(ITER_FLAGS) + tuple(FIBRE_FLAGS) + tuple(SUBSTEP_FLAGS)   # (the default's key unchanged)
    imp_flags = []
    if objects is not None:
        assert isinstance(objects, int) and 1 <= objects <= 4 and not kpost9, f"objects={objects!r}: 1 to 4 (objx14.cuh)"
        imp_flags = options.impact_flags()
        options.lock_impact()
        key += (("objects", objects),) + tuple(imp_flags)
    if reset_read:
        assert objects is None, "reset_read: the body's own build (the readout reads no object)"
        key += (("reset_read",),)
    if muscle_read:
        assert millard and objects is None, "the muscle read: a Millard body without coupled objects (k_mus.cuh)"
        key += (("muscle_read",),) + ((("plant", MUSREAD_PLANT),) if MUSREAD_PLANT else ())
    if key in _EXT:
        return _EXT[key]
    from diffneusim.engine import torch_req
    torch_req.check()   # a torch whose headers need C++20 stops here with the install line, not in the compiler
    from diffneusim.engine.ext_load import load   # torch's load, its build lock waited on with a bound (ext_load.py)
    flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG"] + ([] if fmad else ["-fmad=false"]) + (["-DD16_X14_MILLARD"] if millard else [])
    v = _OPT.get("X14_VARIANT", "mm")   # soft14.VARIANT's default: the floor-contact set
    assert v in ("mm", "e0"), f"X14_VARIANT={v!r}: mm or e0"
    SOFT = ROOT / "core" / "soft"
    extra = []
    if body is not None:
        h = BODY.HEADER if ext_body else (SOFT / "gpu" / "generated" / f"body_{body}.cuh")
        assert h.exists(), f"no generated body header {h}"
        extra = [] if ext_body else [h]
        flags += [f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""]   # single quotes: torch's build runs the flags through a shell
        nv = int(re.search(r"#define D16_BODY_NV (\d+)", h.read_text()).group(1))
        if nv > 64:   # a phase B body builds only with its macro (its x14 header's #error otherwise; d16_body.build_flags)
            flags += ["-DD16_NV_GT64"]
    elif v == "mm":
        flags += ["-DD16_X14_MMFLOOR"]
    assert not kpost9 or (body is not None and "-DD16_NV_GT64" in flags), "D16_B416_KPOST9 is the 416's kpost14 lever (a phase B body)"
    if adj5:
        flags += ["-DD16_X14_ADJ5"]
    if rowcf:
        flags += ["-DD16_X14_ROWCF"]
    if kpost9:
        flags += ["-DD16_B416_KPOST9"]
    if CAP_EXT:   # the larger capacity's build (the default's flags, and so its build tag, unchanged)
        assert body is None or "-DD16_NV_GT64" not in flags, "X14_CAPACITY is the 14x's (nv <= 64) option"
        flags += ["-DD16_X14_CAP_EXT", f"-DD16_X14_NC={CAPACITY[0]}", f"-DD16_X14_NR={CAPACITY[1]}"]
    flags += ROM_KNEE_FLAGS   # X14_ROM_KNEE="refsafe" only (the default's flags unchanged)
    flags += ITER_FLAGS       # X14_ITERATIONS only
    if FIBRE_FLAGS:
        assert millard, "X14_FIBRE_TOL: the Millard law's fibre (a Geyer case has no such option)"
        flags += FIBRE_FLAGS  # X14_FIBRE_TOL / X14_FIBRE_ITERS only
    flags += SUBSTEP_FLAGS    # X14_TIMESTEP / X14_NSUB only
    flags += ACT_FLAGS        # X14_ACT_SMOOTHING and X14_ACT_INTEGRATOR only
    if LANE_WORLD:            # X14_LANE_WORLD only
        assert millard and not muscle_read, "X14_LANE_WORLD: a Millard body, without the muscle read"
        assert "-DD16_NV_GT64" not in flags, "X14_LANE_WORLD: a body of nv <= 64 (one record holds a world's muscles)"
        flags += ["-DD16_X14_LANE_WORLD"]
    if objects is not None:
        assert "-DD16_NV_GT64" not in flags, "objects coupled to the body: a 14x body of nv <= 64 (objx14.cuh)"
        flags += [f"-DD16_X14_OBJ={objects}"] + imp_flags
    if reset_read:
        flags += ["-DD16_X14_RESET_READ"]
    if muscle_read:
        assert "-DD16_NV_GT64" not in flags, "the muscle read: a 14x body of nv <= 64 (k_mus.cuh)"
        flags += ["-DD16_X14_MUSCLE_READ"] + ([f"-DMUSREAD_PLANT={int(MUSREAD_PLANT)}"] if MUSREAD_PLANT else [])
    srcs = ([ROOT / "bindings" / "soft14_engine_ext.cu"] + sorted((SOFT / "gpu").glob("*.cuh")) + sorted((SOFT / "gpu").glob("*.h")) + sorted(SOFT.glob("*.h"))
            + ([] if ext_body else sorted((SOFT / "gpu" / "generated").glob("x14_*.cuh")))
            + sorted((SOFT / "x14").glob("*.h")) + sorted((SOFT / "x14adj").glob("*.h")) + extra)
    if ext_body:
        tag = BT.tag(ROOT, srcs, flags, extra_headers=BODY.HEADERS, include_dirs=(BODY.HEADER_ROOT,))
        inc = [str(BODY.HEADER_ROOT), str(ROOT / "core"), str(ROOT / "core" / "include")]
    else:
        tag = BT.tag(ROOT, srcs, flags)   # the flags and every file the build reads: srcs, their include closure, every generated header
        inc = [str(ROOT / "core"), str(ROOT / "core" / "include")]
    e = load(name=f"soft14_engine_{tag}", sources=[str(srcs[0])], extra_include_paths=inc,
             extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"], verbose=False)
    options.record_build(f"soft14_engine_{tag}", flags)   # diffneusim.compiled_options(): the flags this build was made with
    options.check_iterations(e.newton_iterations(), e.law_iterations(), flags, f"soft14_engine_{tag}")
    options.check_fibre(e.fibre_tolerance(), e.fibre_iterations(), flags, f"soft14_engine_{tag}")   # the fibre solve the build runs   # the cap the build runs
    options.check_activation(e.activation_smoothing() if hasattr(e, "activation_smoothing") else None, flags, f"soft14_engine_{tag}")
    options.check_integrator(e.activation_integrator() if hasattr(e, "activation_integrator") else None, flags, f"soft14_engine_{tag}")
    options.check_substeps(e.timestep(), e.sizes()[SIZE_FIELDS.index("nsub")], (DT_LAW, NSUB_LAW), flags, f"soft14_engine_{tag}")
    options.check_capacity(e.capacity(), flags, f"soft14_engine_{tag}")   # the contacts and rows the build holds
    if objects is not None:
        options.check_impact(e.impact_iterations(), e.impact_tolerance(), flags, f"soft14_engine_{tag}", merge=e.impact_merge_tolerance())
    assert hasattr(e, "reset_read") == reset_read, f"soft14_engine_{tag}: the readout's export is {'missing' if reset_read else 'present'}"
    assert hasattr(e, "muscle_read") == bool(muscle_read), (
        f"soft14_engine_{tag} {'has' if hasattr(e, 'muscle_read') else 'lacks'} the muscle read, its flags ask for "
        f"{'it' if muscle_read else 'none'}: a stale or foreign build; rebuild it")
    assert not muscle_read or int(e.muscle_read()) == MUSCLE_READ_N, int(e.muscle_read())
    assert hasattr(e, "init_lane_world") == LANE_WORLD, f"soft14_engine_{tag}: the lane-per-world stage's export is {'missing' if LANE_WORLD else 'present'}"
    _EXT[key] = e
    return e


def init_model(e, case_dir, C=None):
    C = KG.load_case(case_dir) if C is None else C
    s = dict(zip(SIZE_FIELDS, e.sizes()))
    d = [int(x) for x in C["dims"]]
    assert (d[0], d[1], d[2], d[4]) == (s["nq"], s["nv"], s["nm"], s["nslot"]), f"the case's nq, nv, nm, nslot are not this extension's {s} ({case_dir})"
    assert int(e.law()) == int(KG.is_millard(C)), f"the extension's muscle law ({int(e.law())}) is not the case's ({case_dir})"
    KG.check_msite_range(C, hasattr(e, "msite_range"), f"engine ({case_dir})")   # the loaded extension's own export, not the process body's
    KG.check_path_poly(C, tuple(e.path_poly()) if hasattr(e, "path_poly") else None, f"engine ({case_dir})")
    KG.check_act_law(C, hasattr(e, "act_law"), f"engine ({case_dir})")
    KG.check_path_pieces(C, hasattr(e, "path_pieces"), f"engine ({case_dir})")
    rig = np.asarray(C["rigid"])                      # rigid = 2: this build has no rigid = 2 path (the device would treat it as rigid = 1)
    assert set(np.unique(rig).tolist()) <= {0, 1, 2}, np.unique(rig)
    assert not (rig == 2).any(), \
        "the case has rigid = 2 muscles, which this build does not support (its device code would treat them as rigid = 1)"
    # rigid2's `model_of(C) == 1` ("the 14x case") would refuse every body build (the 290, the 14x rom23), and the rigid = 2 code is
    # not body-specific: it is per muscle in muscle.h, and the dims assert above ties the case to this extension. What IS specific is
    # the law: rigid = 2's damping and floor exist only in the Geyer branch (geyer_rigid, muscle_fiber_vjp under D16_RIGID2_ON);
    # Millard's millard_rigid takes any nonzero rigid as 1, so a Millard case with rigid = 2 would run as rigid = 1 silently.
    assert not ((rig == 2).any() and KG.is_millard(C)), f"rigid = 2 is the Geyer law's (muscle.h geyer_rigid); this case is Millard ({case_dir})"
    if "perm" not in C:
        C["perm"] = np.arange(s["nm"], dtype=np.int32)
    tabs = {}
    for ft, key in ((np.float32, 32), (np.float64, 64)):
        lst = []
        for k in KG.TABLE + ["perm"] + KG.law_names(C):
            a = C[k]
            a = np.ascontiguousarray(a, dtype=ft if (k in KG.FLOATS or (k not in KG.POLY and a.dtype.kind == "f")) else np.int32)
            lst.append(torch.from_numpy(a))
        tabs[key] = lst
    e.init(tabs[32], tabs[64], KG.bind_dims(C))
    if LANE_WORLD:
        from diffneusim.engine import lane_world
        e.init_lane_world(*lane_world.tensors(C, DT))
    return C


class Engine14:
    def __init__(self, n, dtype=torch.float32, case_dir=None, device="cuda", equil_kfib=None, objects=None, muscle_read=False):
        assert case_dir is not None, "the muscle case directory"
        self.timer = None   # timer14.Timer when the Data keeps the engine's timer (Data(m, n, timer=True)): Step14 and dn.step stamp it
        C = KG.load_case(case_dir)
        self.millard = KG.is_millard(C)   # the case's muscle law selects the build (one law per model)
        # a Millard case with at least one compliant muscle runs its reset rounds in float64
        # (equil_lce); an all-rigid case (M290R) has no fibre Newton and keeps the shipped float32 lines
        self.millard_f64_reset = bool(self.millard and not np.all(np.asarray(C["rigid"]) != 0))
        self.millard_polish = None   # the last f64 Millard reset's end states (l_prev, l_end, l_more, a, dt) for env14's logged counter
        self.equil_log = []               # the first reset's kernel launches as (rounds, dt), for the trainer's log (env14.install_equil14)
        # the reset's Newton count: KFIB_RUN (ENGINE14_KFIB, else KFIB) unless set; env14's E0_ENV14_RESET32 sets KFIB, the policy's own reset
        self.equil_kfib = KFIB_RUN if equil_kfib is None else int(equil_kfib)
        assert self.equil_kfib >= 1, self.equil_kfib
        # X14_EQUIL_SCHEDULE="rounds:dt,..." (the Geyer-root arm): a Geyer case's reset runs these launches of the fibre solve
        # (the first from the seed, the rest in place) instead of `outer` rounds at DT, so it can reach the static root as Millard's does.
        # Unset: the Geyer reset is unchanged. A Millard case refuses it (its schedule is EQUIL_DT_MILLARD's).
        sch = _OPT.get("X14_EQUIL_SCHEDULE", "")
        self.equil_schedule = options.parse_schedule("X14_EQUIL_SCHEDULE", sch)
        assert self.equil_schedule is None or not self.millard, \
            f"X14_EQUIL_SCHEDULE={sch!r}: Geyer cases only (a Millard case's is X14_MILLARD_EQUIL_SCHEDULE)"
        # X14_MILLARD_EQUIL_SCHEDULE="rounds:dt,..." (the Geyer hard start from a SETTLED start failed as the Millard one had, so the
        # Millard body gets the Geyer walking reset's start as an option): a Millard case's reset runs
        # these launches of the fibre solve (the first from the seed, the rest in place) INSTEAD of EQUIL_DT_MILLARD / EQUIL_POLISH_MILLARD.
        # "8:0.002" = the Geyer walking reset (8 rounds at DT from the l_opt seed): unconverged BY DESIGN, not the static root. Unset: the
        # Millard reset is today's code, unchanged. A Geyer case refuses it (its key is X14_EQUIL_SCHEDULE). The f64 rounds of a float32
        # engine and env14's logged counter keep working (_equil_millard_scheduled).
        msch = _OPT.get("X14_MILLARD_EQUIL_SCHEDULE", "")
        self.millard_schedule = [(int(r), float(d)) for r, d in (x.split(":") for x in msch.split(","))] if msch else None
        assert self.millard_schedule is None or (self.millard and all(r >= 1 and d > 0 for r, d in self.millard_schedule)), \
            f"X14_MILLARD_EQUIL_SCHEDULE={msch!r}: Millard cases only, rounds >= 1, dt > 0"
        # X14_MILLARD_RESET_F32=1, the imitation task's reset precision: the schedule's rounds run at the engine's precision, in place, as the
        # paper's imitation runs ran them. Unset, a float32 engine with compliant muscles runs them on float64 copies,
        # the predictive walking line's setting. Each line keeps its own numerics; neither is a fallback for the other.
        r32 = _OPT.get("X14_MILLARD_RESET_F32", "0")
        assert r32 in ("0", "1"), f"X14_MILLARD_RESET_F32={r32!r}: 0 or 1"
        self.millard_reset_f32 = r32 == "1"
        assert not self.millard_reset_f32 or self.millard_schedule is not None, \
            "X14_MILLARD_RESET_F32 sets the precision of X14_MILLARD_EQUIL_SCHEDULE's rounds: set the schedule too"
        self.ext = load_ext(fmad=dtype == torch.float32, millard=self.millard, objects=objects, muscle_read=muscle_read)
        self.muscle_read = bool(muscle_read)   # the muscle read's build: control_step's "read", adjoint_mus_raw's gread
        # a body with torque actuators (the law's motors, D16_BODY_QFRC): control_step's qfrc, adjoint_mus_raw's qfrcbar
        self.qfrc_build = hasattr(self.ext, "qfrc")
        self.objects = objects   # the objects build's object count (objects coupled to the body), or None
        assert objects is None or not SUBSTEP_FLAGS, "X14_TIMESTEP / X14_NSUB: a body without objects (their steps take the law's timestep)"
        self.case = init_model(self.ext, case_dir, C)
        self.case_dir, self.read_ext = case_dir, None   # read_ext: the readout's build (imbalance), loaded on first use
        self.fibre_option = int(self.ext.fibre_iterations()) > 0   # the model's fibre option is built in (its cap flags a world)
        self.impact_option = objects is not None and options.impact_cap_built_in()   # impact_iterations or impact_tolerance built in (the cap flag and latch)
        self.n, self.dt = n, dtype
        self.sizes = dict(zip(SIZE_FIELDS, self.ext.sizes()))
        assert (self.sizes["nq"], self.sizes["nv"], self.sizes["nm"], self.sizes["nsub"]) == (NQ, NV, NM, NSUB), self.sizes
        f = lambda *s: torch.zeros(*s, dtype=dtype, device=device)  # noqa: E731
        i = lambda *s, dt=torch.int32: torch.zeros(*s, dtype=dt, device=device)  # noqa: E731
        self.o = dict(oq=f(n, NQ), ov=f(n, NV), ow=f(n, NV), olce=f(n, NM), oa=f(n, NM))
        self.s = dict(sq=f(n, NQ), sv=f(n, NV), sw=f(n, NV), slce=f(n, NM), sa=f(n, NM), tau=f(n, NV), hand=f(n, int(self.ext.hand_words())), aadv=f(n, NV))
        # nbig: 2 ints in the larger capacity's build (the big and the huge path's counts, k_order14), 3 past 511 rows (the giant path's)
        self.i = dict(nefc=i(n), order=i(n), nbig=i(NBIG), niter=i(n), kflags=i(n), nls=i(n), nfact=i(n), cycles=i(n, dt=torch.int64), flags=i(n),
                      stats=i(n, NSUB, 6))
        self.rec = dict(tau=f(NSUB, n, NV), lce=f(NSUB, n, NM), a=f(NSUB, n, NM))
        self.empty = f(0)
        self.read = f(n, NM, MUSCLE_READ_N) if self.muscle_read else None   # the per-muscle read (MUSCLE_READ), the last substep's
        if objects is not None:   # the objects build's buffers: the coupled masks, the object block, the masks' record per substep
            assert int(self.ext.objects()) == objects, (int(self.ext.objects()), objects)
            self.obj = dict(coupled=i(n), oh=f(n, int(self.ext.object_block_words())), crec=i(NSUB, n), qc=f(n, NQ))
            self.contact_shape = tuple(int(x) for x in self.ext.object_contact_shape())   # (objects, bodies, words): objx14.cuh kCfW

    def control_step(self, q, v, warm, lce, a, u, record=False, parts=15, tape=None, obj=None, qfrc=None):
        """tape: None (untaped, the record-off kernels) or rec_h [nsub, n, words], this control step's slice of alloc_tape: k_mus
        writes MUS, k_pre14 POSE, k_post the rest. No control record: the adjoint reads the step's own a and u.
        obj (the objects build, and only there): dict(q [n, K, 7], v, warm [n, K, 6], stepped in place with the body, active [n, K] bool,
        pk [K, 32] float64, goff [K + 1] int32, geoms int32, and optionally contact: [n, K, nbody, 6] of the state's dtype, the opt-in
        contact output (objx14.cuh kCfW), zeroed and filled by this step); the result's "coupled" [nsub, n] holds each substep's
        coupled-object mask.
        qfrc (a body with torque actuators, and only there): [nsub, n, NV] of the state's dtype, each substep's applied generalized force
        (diffneusim.engine.motors14), added to the muscles' force before the substep's dynamics"""
        o, s, i = self.o, self.s, self.i
        r = [self.rec["tau"], self.rec["lce"], self.rec["a"]] if record else [self.empty] * 3
        t = [tape if tape is not None else self.empty]
        b = [q, v, warm, lce, a, u, o["oq"], o["ov"], o["ow"], o["olce"], o["oa"], s["sq"], s["sv"], s["sw"], s["slce"], s["sa"], s["tau"],
             s["hand"], i["nefc"], i["order"], i["nbig"], i["niter"], i["kflags"], i["nls"], i["nfact"], i["cycles"], i["flags"], i["stats"], *r, s["aadv"],
             *t]
        assert (obj is None) == (self.objects is None), "obj= is the objects build's (Engine14(objects=K)), and that build needs it"
        if obj is not None:
            x = self.obj
            cf = obj.get("contact")
            b += [obj["q"], obj["v"], obj["warm"], obj["active"], obj["pk"], obj["goff"], obj["geoms"], x["coupled"], x["oh"], x["crec"],
                  cf if cf is not None else self.empty, x["qc"]]
        if self.muscle_read:
            b.append(self.read)
        assert (qfrc is None) != self.qfrc_build, "qfrc= is a body with torque actuators' (the law's motors), and that body needs it"
        if qfrc is not None:
            b.append(qfrc.contiguous())
        self.ext.control_step(b, NSUB, KFIB_RUN, DT, parts)
        out = dict(qpos=o["oq"], qvel=o["ov"], warm=o["ow"], lce=o["olce"], a=o["oa"], stats=i["stats"], flags=i["flags"])
        if self.muscle_read:   # [n, NM, 4] (MUSCLE_READ): the control step's last substep's, reused by the next step
            out["read"] = self.read
        if obj is not None:
            out["coupled"] = self.obj["crec"]
        return out

    def equil_lce(self, q, lce, a0, mask, outer=8, out=None):
        """the reset's fibre equilibrium on this law. q [n, NQ] (the law chart), lce / a0
        [n, NM], mask [n] (bool or uint8: the worlds to equilibrate; the others copy lce through) -> lce [n, NM] (into `out`,
        which may be lce itself). outer rounds of the stage's fibre solve (KFIB Newton steps each) at A = a0 with
        l_ce_prev <- l_ce, as mtu_gpu.equilibrate_fibers iterates the old engine's coupling call (its default 8 rounds). A Millard case's
        outer rounds run at EQUIL_DT_MILLARD[0], then EQUIL_POLISH_MILLARD more at EQUIL_DT_MILLARD[1] (in place), so they reach the static root."""
        out = torch.empty_like(lce) if out is None else out
        m = mask.to(torch.uint8).contiguous()
        if not self.millard and self.equil_schedule is None:
            self._equil([q, lce, a0, m, out], int(outer), DT_LAW)   # the law's timestep (with X14_TIMESTEP too: the reset is the law's)
            return out
        if not self.millard:   # X14_EQUIL_SCHEDULE replaces the round count: refuse a non-default reset_rounds (Options) rather than ignore it
            assert int(outer) == 8, f"X14_EQUIL_SCHEDULE with outer {outer}: the schedule sets the rounds"
            src = lce
            for r, d in self.equil_schedule:
                self._equil([q, src, a0, m, out], r, d)
                src = out
            return out
        if self.millard_schedule is not None:   # X14_MILLARD_EQUIL_SCHEDULE (an option, OFF by default): the branches below are not entered
            return self._equil_millard_scheduled(q, lce, a0, m, outer, out)
        if self.millard_f64_reset and lce.dtype == torch.float32:
            # (the f32 reset miss) the same rounds on float64 copies through the same extension,
            # rounded to float32 once at the end. The f32 fibre Newton's undamped step (muscle.h millard_fiber) threw short trunk fibres
            # off the root at the reset's large dt (M290C state 227, LTpL_L1_r: f32 0.799 against the f64 0.238
            # l_opt); the f64 rounds match the CPU f64 reference (0 pairs off on case and reset states). No clamp, no retry, no fallback.
            # the polish's LAST round runs as its own launch so the state before it is kept: env14's logged counter
            # takes the tendon force at a round's end as the fibre side at that round's own velocity (millard_curves_torch). The same kernel
            # rounds in the same order as one launch of EQUIL_POLISH_MILLARD (gated bitwise); the log still names the schedule (4, 2.0).
            # Then ONE further f64 polish round from the result, for the counter only (the result is the schedule's end).
            q64, a64, l64 = q.double(), a0.double(), lce.double()
            self._equil([q64, l64, a64, m, l64], int(outer), EQUIL_DT_MILLARD[0])
            if len(self.equil_log) < max(2, len(self.equil_schedule or ())):
                self.equil_log.append((EQUIL_POLISH_MILLARD, EQUIL_DT_MILLARD[1]))
            self.ext.equil_lce([q64, l64, a64, m, l64], self.equil_kfib, EQUIL_POLISH_MILLARD - 1, EQUIL_DT_MILLARD[1])
            l_prev = l64.clone()
            self.ext.equil_lce([q64, l64, a64, m, l64], self.equil_kfib, 1, EQUIL_DT_MILLARD[1])
            chk = torch.empty_like(l64)
            self.ext.equil_lce([q64, l64, a64, m, chk], self.equil_kfib, 1, EQUIL_DT_MILLARD[1])
            self.millard_polish = dict(l_prev=l_prev, l_end=l64, l_more=chk, a=a64, dt=float(EQUIL_DT_MILLARD[1]))
            out.copy_(l64)
            return out
        self._equil([q, lce, a0, m, out], int(outer), EQUIL_DT_MILLARD[0])
        self._equil([q, out, a0, m, out], EQUIL_POLISH_MILLARD, EQUIL_DT_MILLARD[1])
        return out

    def imbalance(self, q, lce, a0, bound32=False):
        """the reset's readout: each muscle's fibre-tendon force imbalance at (q, lce, a0) with its fibre at rest, in F_max units, [n, NM]
        in the inputs' dtype (float32 or float64, whatever the engine's). The residual the reset's rounds drive to zero (k_mus_imbalance:
        Millard f_T - cos(phi) (A f_L f_V(0) + f_PE), Geyer (f_SE + f_BE) - (f_PE + A f_L) f_V(0)); 0 for a rigid tendon and for a
        Millard fibre held on its bound lce_min. Its kernel is in the D16_X14_RESET_READ build of this body, compiled and given this case's
        tables on first use; the stepping build is not touched. q is the law chart, as equil_lce's. bound32: the state was held in float32
        and is read in float64 (dn.reset_imbalance's call), so a fibre on its bound sits at float32(lce_min), not lce_min."""
        assert q.dtype == lce.dtype == a0.dtype, (q.dtype, lce.dtype, a0.dtype)
        if self.read_ext is None:
            e = load_ext(fmad=self.dt == torch.float32, millard=self.millard, reset_read=True)
            assert int(e.reset_read()) == 1
            init_model(e, self.case_dir, KG.load_case(self.case_dir))
            self.read_ext = e
        out = torch.empty_like(lce)
        self.read_ext.imbalance([q.contiguous(), lce.contiguous(), a0.contiguous(), out], int(bool(bound32)))
        return out

    def equil_residual(self, q, lce, a0, mask):
        """|one further round of the fibre solve at the step's DT from lce - lce| [n, NM]: how far the first substep's fibre solve would
        move a reset fibre with q and A held, i.e. its spurious fibre velocity times DT. For the trainer's log only; no state is written.
        Refused at a substep under the law's (a model option's timestep): the reset's kernel takes dt >= the law's timestep."""
        from diffneusim.engine.cpu14 import equil_residual_refusal
        assert DT >= DT_LAW, equil_residual_refusal(DT, DT_LAW)
        out = torch.empty_like(lce)
        self.ext.equil_lce([q, lce, a0, mask.to(torch.uint8).contiguous(), out], self.equil_kfib, 1, DT)
        return (out - lce).abs()

    def _equil_millard_scheduled(self, q, lce, a0, m, outer, out):
        """X14_MILLARD_EQUIL_SCHEDULE's reset: the schedule's launches of the stage's fibre solve on a Millard case, the
        first from the seed, the rest in place. On a float32 engine with compliant muscles they run on float64 copies through the same
        extension, rounded to float32 once, as the default Millard reset's rounds do; the schedule's LAST round runs as its own launch and
        one further round from the result is taken for env14's logged counter only (millard_polish, at the last launch's dt), as the
        default branch does. The log holds the schedule itself, written once."""
        assert int(outer) == 8, f"X14_MILLARD_EQUIL_SCHEDULE with outer {outer}: the schedule sets the rounds"
        sch = self.millard_schedule
        if not self.equil_log:
            self.equil_log.extend(sch)
        if self.millard_f64_reset and lce.dtype == torch.float32 and not self.millard_reset_f32:
            q64, a64, l64 = q.double(), a0.double(), lce.double()
            for r, d in sch[:-1]:
                self.ext.equil_lce([q64, l64, a64, m, l64], self.equil_kfib, r, d)
            r, d = sch[-1]
            if r > 1:
                self.ext.equil_lce([q64, l64, a64, m, l64], self.equil_kfib, r - 1, d)
            l_prev = l64.clone()
            self.ext.equil_lce([q64, l64, a64, m, l64], self.equil_kfib, 1, d)
            chk = torch.empty_like(l64)
            self.ext.equil_lce([q64, l64, a64, m, chk], self.equil_kfib, 1, d)
            self.millard_polish = dict(l_prev=l_prev, l_end=l64, l_more=chk, a=a64, dt=float(d))
            out.copy_(l64)
            return out
        src = lce
        for r, d in sch:
            self.ext.equil_lce([q, src, a0, m, out], self.equil_kfib, r, d)
            src = out
        return out

    def _equil(self, b, rounds, dt):
        if len(self.equil_log) < max(2, len(self.equil_schedule or ())):
            self.equil_log.append((rounds, dt))
        self.ext.equil_lce(b, self.equil_kfib, rounds, dt)   # KFIB_RUN by default (the ENGINE14_KFIB convention)

    def zero_flags(self):
        self.i["flags"].zero_()

    def adjoint(self, rec_h, a0, u, wq, wv):
        """One control step's backward (the adj14_control_step): the step's records rec_h [nsub, n, words], its inputs a0 / u
        [n, NM], the cotangents of (q_{t+1}, v_{t+1}) in the tangent chart [n, NV] -> (qbar, vbar) [n, NV] of (q_t, v_t), flags [n].
        Rigid only (the muscle_adj is adjoint_mus_raw's)."""
        qbar, vbar = torch.empty_like(wq), torch.empty_like(wv)
        flags = torch.zeros(wq.shape[0], dtype=torch.int32, device=wq.device)
        self.ext.adjoint([rec_h, a0, u, wq, wv, qbar, vbar, flags])
        return qbar, vbar, flags

    def adjoint_mus_raw(self, rec_h, a0, u, lce1, q, q1, gq1, gv1, glce1, ga1, obj=None, gread=None, qfrcbar=None):
        """The composed backward (the rigid adjoint and the muscle_adj per substep) in raw coordinates: the step's
        records, a0 / u / lce1 (its a, u and output lce), q / q1, the loss's cotangents (zeros where it has none) ->
        (gq, vbar, lcebar, actbar, ubar, flags [nsub, n]). The scratch is allocated once per n. obj (the objects build, and only there):
        (pk [K, 32] float64, obar [n, K, 12]), obar the cotangents of the objects' (q1's tangent, v1), replaced by those of (q's tangent, v).
        gread (the muscle read's build, and only there): the cotangent of the step's read [n, NM, 4], or None.
        qfrcbar (a body with torque actuators, and only there): [nsub, n, NV], written with the cotangent of each substep's applied
        force (control_step's qfrc)"""
        n = q.shape[0]
        if getattr(self, "_adj_scr", None) is None or self._adj_scr.numel() != int(self.ext.mus_scratch_elems(n)) \
                or self._adj_scr.dtype != q.dtype:
            self._adj_scr = torch.empty(int(self.ext.mus_scratch_elems(n)), dtype=q.dtype, device=q.device)
        gq, vbar = torch.empty_like(q), torch.empty_like(gv1)
        lbar, abar, ubar = torch.empty_like(a0), torch.empty_like(a0), torch.empty_like(a0)
        flags = torch.zeros(NSUB, n, dtype=torch.int32, device=q.device)
        assert (obj is None) == (self.objects is None), "obj= is the objects build's (Engine14(objects=K)), and that build needs it"
        b = [rec_h, a0, u, lce1, q, q1, gq1, gv1, glce1, ga1, gq, vbar, lbar, abar, ubar, flags, self._adj_scr]
        if obj is not None:
            b += [obj[0], obj[1]]
        assert gread is None or self.muscle_read, "gread: the muscle read's build (Engine14(muscle_read=True))"
        assert gread is None or (tuple(gread.shape) == (n, NM, MUSCLE_READ_N) and gread.dtype == q.dtype and gread.device == q.device), (
            f"gread: the read's cotangent [{n}, {NM}, {MUSCLE_READ_N}] in {q.dtype} on {q.device}, not {tuple(gread.shape)} "
            f"{gread.dtype} on {gread.device}")
        if self.muscle_read:
            b.append(gread.contiguous() if gread is not None else self.empty)
        assert (qfrcbar is None) != self.qfrc_build, "qfrcbar= is a body with torque actuators' (the law's motors), and that body needs it"
        if qfrcbar is not None:
            assert tuple(qfrcbar.shape) == (NSUB, n, NV) and qfrcbar.dtype == q.dtype and qfrcbar.is_contiguous(), (
                f"qfrcbar: a contiguous [{NSUB}, {n}, {NV}] {q.dtype} output, not {tuple(qfrcbar.shape)} {qfrcbar.dtype}")
            b.append(qfrcbar)
        self.ext.adjoint_mus_raw(b)
        return gq, vbar, lbar, abar, ubar, flags

    def adjoint_raw(self, rec_h, a0, u, q, q1, gq1, gv1):
        """The backward in raw coordinates (Step14's call): the boundary charts fused around the adjoint in the binding (two
        kernels), q / q1 the step's input / output, gq1 / gv1 the loss's cotangents -> (gq, vbar, flags)"""
        gq, vbar = torch.empty_like(q), torch.empty_like(gv1)
        flags = torch.zeros(q.shape[0], dtype=torch.int32, device=q.device)
        self.ext.adjoint_raw([rec_h, a0, u, q, q1, gq1, gv1, gq, vbar, flags])
        return gq, vbar, flags


# ---- the 14x tape ----
TAPE_FIELDS = ("words", "hdr", "flags", "min_nu", "clamp", "zone", "con", "qpos", "qvel", "qacc", "qadv", "LH", "LQ", "pose", "mus",
               "n_clamp", "n_zone", "n_con", "ctl_words", "ctl_u")
TAPE_BUDGET_BYTES = 16e9   # the default budget for the tape on a 24 GB card (decimal GB)


def tape_layout(npose=BODY.NPOSE, nmus=BODY.NM, nq=BODY.NQ, nv=BODY.NV, maxcon=CAPACITY[0], maxrows=CAPACITY[1], npair=BODY.NPR):
    """The 14x substep record and the per-control-step muscle record, from core/soft/tape.h itself (the CPU library's
    s14_tape_layout): Euler, so no L_Q block; POSE = kernel P's 66 bodies (0 to leave it out); MUS = lce_prev [356]. The defaults are the
    process's body and capacity (X14_CAPACITY)."""
    import ctypes
    from diffneusim.engine import soft14
    soft14.build()
    lib = ctypes.CDLL(str(soft14.LIB))
    out = np.zeros(len(TAPE_FIELDS), np.int32)
    if BODY.PHASE_B:   # a phase B record's layout names the limit count and the split words (tape.h; soft14_capi's s14_tape_layout_b)
        assert "-DD16_NV_GT64" in soft14.EXTRA, "a phase B body's CPU library is the D16_NV_GT64 variant (soft14 adds it from the body build)"
        from diffneusim.engine import gen_split
        _, _, wmap = gen_split.split_header(BODY.LAW)
        wm = np.ascontiguousarray(wmap, np.int32)
        lib.s14_set_split(wm.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(wm), max(wmap) + 1)
        assert max(wmap) + 1 == BODY.SPLIT_WORDS, (max(wmap) + 1, BODY.SPLIT_WORDS)
        lib.s14_tape_layout_b(nq, nv, maxcon, maxrows, npose, nmus, npair, BODY.NLIM, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    else:
        lib.s14_tape_layout(nq, nv, maxcon, maxrows, npose, nmus, npair, out.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
    return dict(zip(TAPE_FIELDS, (int(x) for x in out)))


def tape_budget_bytes():
    """The tape budget and where it came from: X14_TAPE_BUDGET_GB (decimal GB, diffneusim.options.set) when set, for a larger card
    (an H200 has 141 GB; 4,096 worlds x 128 steps take 18.8 GB), else TAPE_BUDGET_BYTES, the 24 GB card's 16 GB -> (bytes, source).
    The override is not checked against the device: a budget the card cannot hold fails at the tape's allocation."""
    v = options.value("X14_TAPE_BUDGET_GB")
    if v is None:
        return TAPE_BUDGET_BYTES, "default"
    assert re.fullmatch(r"[0-9]+(\.[0-9]+)?", v) and float(v) > 0, f"X14_TAPE_BUDGET_GB={v!r}: a positive number of GB, e.g. '70'"
    return float(v) * 1e9, "X14_TAPE_BUDGET_GB"


def tape_plan(n_worlds, horizon, nsub=None, npose=BODY.NPOSE, nmus=BODY.NM, word_bytes=4, budget_bytes=None, rec_words=None):
    """The tape policy's rule for the 14x: full records (every substep's record kept for the whole horizon) while
    n x H x nsub x words x word_bytes fits the budget (budget_bytes, else tape_budget_bytes()); above it the policy's option (a),
    checkpoints and a re-forward per control step, which is not built: refused (fail fast) rather than run without a tape. (No
    control record: the autograd Function keeps each step's a_0 and u, which the adjoint reads.) rec_words: the record's stride when it
    holds more than the body's (the engine's objects build: ext.rec_words(), the object block after the body's record); None: the body's"""
    nsub = NSUB if nsub is None else nsub   # the build's substeps (X14_NSUB, else the law's)
    if budget_bytes is None:
        budget_bytes, source = tape_budget_bytes()
    else:
        source = "budget_bytes"
    L = tape_layout(npose, nmus)
    rw = L["words"] if rec_words is None else int(rec_words)
    assert rw >= L["words"], (rw, L["words"])
    per_step = n_worlds * nsub * rw * word_bytes
    total = per_step * horizon
    mode = "full" if total <= budget_bytes else "checkpoint"
    return dict(mode=mode, bytes=int(total), bytes_per_control_step=int(per_step), layout=L, n_worlds=n_worlds, horizon=horizon,
                nsub=nsub, word_bytes=word_bytes, budget_bytes=budget_bytes, budget_source=source, rec_words=rw)


def alloc_tape(plan, device="cuda"):
    """The full tape for a plan: rec [H, nsub, n, words] in the record's word type (float32: the f32 production; float64: the f64
    build the dot test runs). Words are written by their kernels (k_post: the record but POSE / MUS; k_pre14: POSE; k_mus: MUS);
    nothing is zeroed here (tape.h: every word has one writer)."""
    assert plan["mode"] == "full", (f"tape {plan['bytes'] / 1e9:.1f} GB over the {plan['budget_bytes'] / 1e9:.0f} GB budget "
                                    f"({plan['budget_source']}): TAPE_POLICY option (a), checkpoints with a re-forward, is not built; "
                                    "a larger card's budget: diffneusim.options.set(X14_TAPE_BUDGET_GB=...)")
    dt = {4: torch.float32, 8: torch.float64}[plan["word_bytes"]]
    L = plan["layout"]
    return torch.empty(plan["horizon"], plan["nsub"], plan["n_worlds"], plan.get("rec_words", L["words"]), dtype=dt, device=device)
