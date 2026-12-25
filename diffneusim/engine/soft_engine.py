"""The soft law's GPU control step (bindings/soft_engine_ext.cu) behind soft_capi.py's API, on device tensors.
  eng = SoftEngine(n, bodies=None, dtype=torch.float32, fmad=True)
  out = eng.control_step_batch(qpos, qvel, warm, ctrl, foot_friction)   # dict(qpos, qvel, warm, stats, xpos, xquat, xvel, xangvel)
  eng.flags()   # the OR of every world's flag word since the last eng.zero_flags(); read once per iteration (a host sync)
All buffers are allocated once here; control_step_batch launches only (graph-capturable). The extension's name carries the model
header's hash and a hash of its nvcc flags."""
import hashlib
import os
from diffneusim.options import OPTIONS as _OPT
import pathlib

import numpy as np
import torch

from diffneusim._paths import ROOT as ROOT  # the package directory
from diffneusim.engine import hand_format  # noqa: E402
from diffneusim.engine import tape_format  # noqa: E402
from diffneusim.engine import soft_capi  # noqa: E402

MODEL_ID = "g1_soft_5db44fd45286"
NQ, NV, NU, NSUB = 36, 35, 29, 4
ROWS, IDENTITY, ALLBIG = 31, 15, 47   # control_step parts: the row-count order + big kernel (v10b's production dispatch); v0's
# identity; every world on the big kernel
ORDER_IT, TAIL_PAD = 16384, 32768   # v15 arms: k_order_it (rows x previous iterations); the padded heavy launch + fork-join
TA = ROWS | ORDER_IT | TAIL_PAD   # v15b's tail-aware dispatch (substeps 1-3; substep 0 keeps the row order): production
# wherever it is defined (f32, one chunk, n > the extension's K); its outputs, tape and adjoint
# are bitwise ROWS'
ROWS_ARCHS = {(9, 0)}   # the devices whose production dispatch is the row order although TA is defined: sm_90 (the H200), where
# the row order measured faster (4096 worlds, one process, A/B/A at 1,980 MHz: forward 2.047 vs
# 2.203 ms on c4096_long13 and 2.040 vs 2.271 on the held-out corpus, step + gradient 2.986 vs 3.152 and 3.076 vs 3.319); TA
# stays on sm_89 (the 4090, 1.200 vs 1.228 ms) and on every device not measured. The outputs, the tape and
# the adjoint are the same bits either way, so this choice moves the time only
_EXT = {}


_LAW = []   # the law file the extension's model handle holds (the first init): one per process


def load_ext(fmad=True, verbose=False, init=True, comdr=False, law_path=None):
    """build (once per flag set) and load the extension; init=False only builds (a CPU prebuild with CUDA hidden). comdr: the
    deck-only COMDR build (-DD16_G1_COMDR: a per-world CoM offset of the anchor body), set only by
    this argument (no environment variable), its own library name and cache key. law_path: the G1's law file, its model (None: the
    production law, soft_capi.LAW): another one that differs from it in its contact pairs only (a floor-only law, say), which the
    extension's model handle then holds for the process; a second law in one process is refused"""
    alt_law = pathlib.Path(law_path).resolve() if law_path is not None else soft_capi.LAW.resolve()
    assert not init or not _LAW or _LAW[0] == alt_law, (f"one G1 law per process: the extension's model handle holds {_LAW[0]}, and "
                                                         f"{alt_law} would replace it for every law made (start another process)")
    key = (bool(fmad), bool(comdr))
    if key in _EXT:
        return _EXT[key]
    law = ROOT / "models" / "derived" / "unitree_g1_soft_law.json"
    assert hashlib.sha256(law.read_bytes()).hexdigest()[:12] == MODEL_ID.split("_")[-1], "the law JSON is not the generated header's"
    if alt_law != law.resolve():   # the same G1 with other contact pairs (law_path). The header holds no pair or geom
        # data and L2 reads the pair table at run time (np <= kV2NP), so this build serves it if everything but the pairs is equal
        import json
        alt, prod = json.loads(alt_law.read_text()), json.loads(law.read_text())
        strip = lambda d: {k: v for k, v in d.items() if k not in ("pairs", "derived")}  # noqa: E731
        assert strip(alt) == strip(prod), f"{alt_law} differs from the production law beyond its pairs"
        assert len(alt["pairs"]) <= len(prod["pairs"]), "more pairs than the compiled capacity"
    # an engine cache: D16_ENGINE_SRC_ROOT names ONE canonical tree per engine source hash, so the
    # sources and include paths torch's JIT keys on are the same for every commit with this engine (built once, reused). Fail fast if its
    # engine sources differ from this tree's (bindings/, core/, byte for byte)
    src = pathlib.Path(_OPT["D16_ENGINE_SRC_ROOT"]).resolve() if _OPT.get("D16_ENGINE_SRC_ROOT") else ROOT
    if src != ROOT:
        for d in ("bindings", "core"):
            mine = sorted(q.relative_to(ROOT) for q in (ROOT / d).rglob("*") if q.is_file())
            theirs = sorted(q.relative_to(src) for q in (src / d).rglob("*") if q.is_file())
            assert mine == theirs and all((ROOT / q).read_bytes() == (src / q).read_bytes() for q in mine), \
                f"D16_ENGINE_SRC_ROOT={src}: its {d}/ differs from this tree's"
    from diffneusim.engine import torch_req
    torch_req.check()   # a torch whose headers need C++20 stops here with the install line, not in the compiler
    from diffneusim.engine.ext_load import load   # torch's load, its build lock waited on with a bound (ext_load.py)
    # the gate build (f64 correctness, -fmad=false) keeps the device asserts (JS_DEVICE_ASSERT, -DJS_DEVICE_ASSERTS); production drops them
    flags = ["-O3", "-std=c++17", "-lineinfo"] + ([] if fmad else ["-fmad=false", "-DJS_DEVICE_ASSERTS"]) + \
        os.environ.get("D16_ENGINE_EXTRA", "").split()
    assert "-DD16_G1_COMDR" not in flags, "D16_G1_COMDR is set by load_ext(comdr=True) only"
    if comdr:
        flags.append("-DD16_G1_COMDR")
    # the flags and every file the build reads (its include closure, every generated header): the flags alone reused a stale build
    # after any source edit. Hashed over src, the tree the build reads (D16_ENGINE_SRC_ROOT's bindings/
    # and core/ are asserted byte-identical to this tree's above, so the tag is the same either way)
    import importlib.util
    _s = importlib.util.spec_from_file_location("d16_build_tag", ROOT / "engine" / "build_tag.py")
    BT = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(BT)
    tag = BT.tag(src, [src / "bindings" / "soft_engine_ext.cu"], flags)
    ext = load(name=f"soft_engine_{MODEL_ID}_{tag}", sources=[str(src / "bindings" / "soft_engine_ext.cu")],
               extra_include_paths=[str(src / "core"), str(src / "core" / "include"), str(src / "bindings")],
               extra_cuda_cflags=flags, extra_cflags=["-O2", "-std=c++17"] + (["-DD16_G1_COMDR"] if comdr else []), verbose=verbose)
    assert hasattr(ext, "comdr") == bool(comdr), ("the loaded extension's COMDR build differs from the request", comdr)
    if not init:
        return ext, None
    # the CPU law's handle is built by soft_capi.cpp INSIDE this extension (the same Model the kernels read)
    soft_capi.LIB = pathlib.Path(ext.__file__)
    soft_capi.build = lambda: None
    s = soft_capi.Soft(alt_law)
    rb = torch.tensor([g["rbound"] for g in s.L["geoms"]], dtype=torch.float32)
    ext.init(int(s.h.value), rb)
    _LAW[:1] = [alt_law]
    _EXT[key] = (ext, s)
    return ext, s


class SoftEngine:
    def __init__(self, n, bodies=None, dtype=torch.float32, fmad=True, device="cuda", tape=False, dense=False, chunks=1):
        self.ext, self.soft = load_ext(fmad)
        # v8: the worlds' chunks per substep (k_pre .. tail run per chunk, so a chunk's hands stay in L2); 1 = one launch set
        assert chunks == 1 or (hasattr(self.ext, "max_chunks") and 1 <= chunks <= self.ext.max_chunks()), chunks
        self.chunks = int(chunks)
        # the production dispatch for this engine: TA where it is defined, else the row order (the padded launch is f32-only and
        # needs one chunk and more worlds than its K heavy slots); the row order on the ROWS_ARCHS devices
        K = int(self.ext.tail()[0])
        self.cc = tuple(torch.cuda.get_device_capability(torch.device(device)))
        self.prod = TA if (dtype == torch.float32 and self.chunks == 1 and n > K and self.cc not in ROWS_ARCHS) else ROWS
        self.n, self.dt = n, dtype
        f = lambda *shape: torch.zeros(*shape, dtype=dtype, device=device)  # noqa: E731
        i = lambda *shape, dt=torch.int32: torch.zeros(*shape, dtype=dt, device=device)  # noqa: E731
        # the hand's size from the extension's compiled layout (soft_hand_layout's output length changed with min_nu:
        # an 18-int buffer read at [17] overflowed and read rowmeta, a segfault on the laptop GPU)
        hw = int(self.ext.hand_words())
        # and the named C ABI agrees (hand_format.layout asserts the library's entry count and names, so a
        # reorder of the same length fails too); its words at the decoder's capacities must equal the compiled layout's
        h = hand_format.layout(self.soft.lib, NV)
        assert h["words"] == hw, ("the C ABI's hand layout is not the one the kernels are compiled with", h["words"], hw)
        self.b = dict(oq=f(n, NQ), ov=f(n, NV), ow=f(n, NV), sq=f(n, NQ), sv=f(n, NV), sw=f(n, NV), hand=f(n, hw), nefc=i(n),
                      a_adv=f(n, NV), qfrc_c=f(n, NV) if dense else f(0), LH=f(n, NV * (NV + 1) // 2) if dense else f(0),
                      LQ=f(n, NV * (NV + 1) // 2) if dense else f(0), zone=i(n, 6) if dense else i(0), niter=i(n),
                      kflags=i(n), nls=i(n), nfact=i(n), cycles=i(n, dt=torch.int64), flags=i(n), stats=i(n, NSUB, 6),
                      order=i(n), nbig=i(self.chunks))
        # the tape (tape=True): [n, NSUB, words] per control step, written by the forward (k_post: every word but POSE; k_pre: POSE)
        # and read by adjoint(); the words from the compiled layout, checked against the named ABI (count, names)
        tw = int(self.ext.tape_words())
        tl = tape_format.layout(self.soft.lib, NQ, NV, 64, 192, 32)
        assert tl["words"] == tw, ("the C ABI's tape layout is not the one the kernels are compiled with", tl["words"], tw)
        self.tape = f(n, NSUB, tw) if tape else f(0)
        self.adj = dict(q_bar=f(n, NV), v_bar=f(n, NV), u_bar=f(n, NU), aflags=i(n), foot=torch.zeros(n, dtype=torch.float64, device=device),
                        cycles=i(n, dt=torch.int64)) if tape else None
        self.empty = f(0)
        self.bodies = torch.tensor([] if bodies is None else list(bodies), dtype=torch.int32, device=device)
        nbt = len(self.bodies)
        self.b.update(xpos=f(n, nbt, 3), xquat=f(n, nbt, 4), xvel=f(n, nbt, 3), xangvel=f(n, nbt, 3))

    def control_step_batch(self, qpos, qvel, warm, ctrl, foot_friction, parts=None):
        """parts: 1 k_pre, 2 k_post, 4 the flag / stats tail, 8 the frames; 16 the row-count order with the big kernel for the
        worlds over 128 rows (production), 32 every world on the big kernel (its positive control); neither: identity order,
        all on the 128-row kernel (v0). A subset of 1-8 is for timing only. None: this engine's production dispatch (self.prod)."""
        if parts is None:
            parts = self.prod
        fr = foot_friction if torch.is_tensor(foot_friction) else torch.full((self.n,), float(foot_friction), dtype=self.dt,
                                                                             device=qpos.device)
        b = self.b
        self.ext.control_step(qpos, qvel, warm, ctrl, fr, b["oq"], b["ov"], b["ow"], b["sq"], b["sv"], b["sw"], b["hand"], b["nefc"],
                              b["a_adv"], b["qfrc_c"], b["LH"], b["LQ"], b["zone"], b["niter"], b["kflags"], b["nls"], b["nfact"],
                              b["cycles"], b["flags"], b["stats"], self.bodies, b["xpos"], b["xquat"], b["xvel"], b["xangvel"], b["order"], b["nbig"], self.tape, NSUB,
                              parts | (self.chunks << 8 if self.chunks > 1 else 0))
        if self.adj is not None:
            self.adj["foot"].copy_(fr)   # the adjoint reads the forward's foot friction in f64 (B's RowsBFactory)
        return dict(qpos=b["oq"], qvel=b["ov"], warm=b["ow"], stats=b["stats"], xpos=b["xpos"], xquat=b["xquat"], xvel=b["xvel"],
                    xangvel=b["xangvel"])

    def adjoint(self, wq, wv, xpos_bar=None, xrot_bar=None, vb_bar=None, wb_bar=None, cycles=False):
        """the last control step's VJP from its tape: wq [n, 35] (the output q's cotangent in the tangent at the output q), wv
        [n, 35], the output frames' cotangents [n, 32, 3] each (optional) -> dict(q_bar [n, 35] tangent at the input q, v_bar,
        u_bar [n, 29], aflags [n]); launches only (graph-capturable)"""
        assert self.adj is not None, "SoftEngine(tape=True) first"
        a, e = self.adj, self.empty
        self.ext.adjoint(self.tape, self.b["oq"], self.b["ov"], wq, wv, a["foot"], e if xpos_bar is None else xpos_bar,
                         e if xrot_bar is None else xrot_bar, e if vb_bar is None else vb_bar, e if wb_bar is None else wb_bar,
                         a["q_bar"], a["v_bar"], a["u_bar"], a["aflags"], a["cycles"] if cycles else e, NSUB)
        return dict(q_bar=a["q_bar"], v_bar=a["v_bar"], u_bar=a["u_bar"], aflags=a["aflags"])

    def zero_flags(self):
        self.b["flags"].zero_()

    def flags(self):
        return int(np.bitwise_or.reduce(self.b["flags"].cpu().numpy()))
