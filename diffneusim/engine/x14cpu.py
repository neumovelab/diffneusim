"""ctypes loader of the CPU engine prototype (x14_cpu.cpp: the GPU engine's own device code on the host through the fiber shim), and its
check (the 14x control step's time on the Mac against the 10 ms rule, and its agreement with the f64
oracle).
  python -m diffneusim.engine.x14cpu --case CASE_DIR --law-npz NPZ [--oracle C1_OUT.npz] [--variant e0|mm] [--rows N] [--steps S]
      [--out OUT.json]
--oracle: the f64 oracle's output for the same rows at --steps 1 (its law is the e0 variant): the CPU engine's f64 control step against it."""
import argparse
import ctypes
import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np

from diffneusim._paths import ROOT as ROOT  # the package directory
_s = importlib.util.spec_from_file_location("case_tables", ROOT / "engine" / "case_tables.py")
KG = importlib.util.module_from_spec(_s)
_s.loader.exec_module(KG)
from diffneusim import options  # noqa: E402

# the control step's substeps: the law's 5, or X14_NSUB's (the library's flags follow it: cpu_lib.build; read at import), and the fibre
# solve's fixed Newton count, ENGINE14_KFIB's (the model option fibre_newton_iters; 6 by default), as the GPU engine runs it
NSUB, KFIB = (options.substeps()[1] if options.substeps() is not None else 5), int(options.value("ENGINE14_KFIB"))
VP = ctypes.c_void_p


class X14Cpu:
    def __init__(self, lib, case_dir, prec):
        self.L = ctypes.CDLL(str(lib))
        self.L.x14cpu_new.restype = VP
        self.L.x14cpu_run.restype = ctypes.c_double
        self.has_flags = hasattr(self.L, "x14cpu_run_flags")   # an older library lacks it (run() still works)
        if self.has_flags:
            self.L.x14cpu_run_flags.restype = ctypes.c_double
        sz = (ctypes.c_int * 6)()
        self.L.x14cpu_sizes(sz)
        self.nq, self.nv, self.nm = sz[0], sz[1], sz[2]
        self.prec, self.ft = prec, (np.float32 if prec == 0 else np.float64)
        C = KG.load_case(case_dir)
        # the law: a Millard case runs on a Millard build only (build.sh TAG OUT -DD16_X14_MILLARD exports x14cpu_millard),
        # a Geyer case on a Geyer build only; the Millard case's eleven arrays follow the perm, in case_tables.MILLARD's order (the build's a[52 ..])
        self.millard = KG.is_millard(C)
        assert self.millard == hasattr(self.L, "x14cpu_millard"), (
            f"{lib} is a {'Millard' if hasattr(self.L, 'x14cpu_millard') else 'Geyer'} build and {case_dir} a "
            f"{'Millard' if self.millard else 'Geyer'} case: build the CPU engine with -DD16_X14_MILLARD for a Millard case, without it otherwise")
        if "perm" not in C:
            C["perm"] = np.arange(self.nm, dtype=np.int32)
        self.keep = [np.ascontiguousarray(C[k], dtype=self.ft if (k in KG.FLOATS or C[k].dtype.kind == "f") else np.int32)
                     for k in KG.TABLE + ["perm"]]
        assert len(self.keep) == 44, len(self.keep)
        self.keep += [np.ascontiguousarray(C[k], dtype=self.ft if C[k].dtype.kind == "f" else np.int32) for k in KG.law_names(C)]
        assert len(self.keep) == (55 if self.millard else 44), len(self.keep)
        tabs = (VP * len(self.keep))(*[a.ctypes.data for a in self.keep])
        self.dims = np.array(KG.bind_dims(C), np.int32)
        self.h = VP(self.L.x14cpu_new(prec, self.dims.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), tabs))

    def run(self, q, v, w, lce, a, u, steps=1, nsub=NSUB):
        """steps control steps of nsub substeps (2 ms each), u held; n worlds in rows, run together as the binding's grid. Returns (q, v, warm,
        lce, a), stats [n, steps, nsub, 6] (tail14's rows: ncon, nefc, niter, warm kept, nlim, cap), wall seconds"""
        n = q.shape[0]
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        st = np.zeros((n, steps, nsub, 6), np.int32)
        secs = self.L.x14cpu_run(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, steps,
                                 *[x.ctypes.data_as(VP) for x in outs], st.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        return outs, st, secs

    def run_flags(self, q, v, w, lce, a, u, steps=1, nsub=NSUB):
        """run() plus the engine's flag word per world (tail14's, as the binding's flags: kFlagOverflow 1, kFlagCap 4, kFlagRankLoss,
        kFlagHandOrder, kFlagHandOverflow 256), OR-ed over the steps: returns (outs, stats, wall seconds, flags uint32 [n])"""
        assert self.has_flags, "this CPU engine library predates x14cpu_run_flags: rebuild it with build.sh"
        n = q.shape[0]
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        st = np.zeros((n, steps, nsub, 6), np.int32)
        fl = np.zeros(n, np.uint32)
        secs = self.L.x14cpu_run_flags(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, steps,
                                       *[x.ctypes.data_as(VP) for x in outs], st.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                       fl.ctypes.data_as(VP))
        return outs, st, secs, fl

    def act(self, u, a_prev, dt=0.002):
        """k_act14: the engine's activation alone (k_mus's first stage), [n, nm] -> [n, nm]"""
        u, a_prev = (np.ascontiguousarray(x, dtype=self.ft) for x in (u, a_prev))
        out = np.zeros_like(a_prev)
        self.L.x14cpu_act(self.prec, self.h, u.shape[0], u.ctypes.data_as(VP), a_prev.ctypes.data_as(VP), ctypes.c_double(dt), out.ctypes.data_as(VP))
        return out

    def act_vjp(self, u, a_prev, a_bar, dt=0.002):
        """k_act14_vjp: (u_bar, a_prev_bar) for a cotangent a_bar of k_act14's output"""
        u, a_prev, a_bar = (np.ascontiguousarray(x, dtype=self.ft) for x in (u, a_prev, a_bar))
        ub, ab = np.zeros_like(u), np.zeros_like(u)
        self.L.x14cpu_act_vjp(self.prec, self.h, u.shape[0], u.ctypes.data_as(VP), a_prev.ctypes.data_as(VP), ctypes.c_double(dt),
                              a_bar.ctypes.data_as(VP), ub.ctypes.data_as(VP), ab.ctypes.data_as(VP))
        return ub, ab

    def step_rec(self, q, v, w, lce, a, u, nsub=NSUB):
        """one control step with the substeps' activations recorded: (q, v, warm, lce, a), rec_a [nsub, n, nm]"""
        n = q.shape[0]
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        rec = np.zeros((nsub, n, self.nm), self.ft)
        self.L.x14cpu_step_rec.restype = ctypes.c_double
        self.L.x14cpu_step_rec(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, *[x.ctypes.data_as(VP) for x in outs],
                               rec.ctypes.data_as(VP))
        return outs, rec

    def equil(self, q, lce, a0, outer=8, dt=0.002):
        """k_mus_equil: the fibres' isometric equilibrium at fixed q and a0 (engine14.equil_lce's Geyer path: outer rounds of KFIB Newton steps)"""
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, lce, a0)]
        out = np.zeros_like(ins[1])
        self.L.x14cpu_equil(self.prec, self.h, q.shape[0], *[x.ctypes.data_as(VP) for x in ins], KFIB, int(outer), ctypes.c_double(dt),
                            out.ctypes.data_as(VP))
        return out


def rel(x, ref):
    return float(np.max(np.abs(x - ref) / np.maximum(1.0, np.abs(ref))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", required=True)
    ap.add_argument("--law-npz", required=True)
    ap.add_argument("--oracle")
    ap.add_argument("--variant", choices=("e0", "mm"), default="e0")
    ap.add_argument("--rows", type=int, default=40)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    r = subprocess.run(["bash", str(ROOT / "core" / "cpu_engine" / "build.sh"), a.variant, a.build_dir], capture_output=True, text=True)
    assert r.returncode == 0, f"the CPU engine build failed (rc {r.returncode}):\n{r.stdout}{r.stderr}"
    lib = r.stdout.strip().splitlines()[-1]
    z = np.load(a.law_npz)
    m = a.rows
    st = dict(q=z["q"][:m], v=z["qd_law"][:m], w=z["warm"][:m], lce=z["lce"][:m], a=z["a"][:m], u=z["u"][:m])
    res = dict(variant=a.variant, lib=lib, rows=m, steps=a.steps, nsub=NSUB, kfib=KFIB)
    for prec, name in ((1, "f64"), (0, "f32")):
        E = X14Cpu(lib, a.case, prec)
        (q1, v1, w1, l1, a1), s1, _ = E.run(st["q"], st["v"], st["w"], st["lce"], st["a"], st["u"], steps=1)
        (q2, v2, _, l2, _), _, _ = E.run(st["q"], st["v"], st["w"], st["lce"], st["a"], st["u"], steps=1)
        det = bool(np.array_equal(q1, q2) and np.array_equal(v1, v2) and np.array_equal(l1, l2))
        fin = bool(all(np.isfinite(x).all() for x in (q1, v1, w1, l1, a1)))
        (qT, vT, _, lT, _), sT, secs = E.run(st["q"], st["v"], st["w"], st["lce"], st["a"], st["u"], steps=a.steps)
        r = dict(deterministic=det, finite_1step=fin, finite_run=bool(np.isfinite(qT).all() and np.isfinite(lT).all()),
                 seconds=round(secs, 4), ms_per_control_step=round(1e3 * secs / (m * a.steps), 3),
                 niter_hist=np.bincount(sT[..., 2].ravel(), minlength=5).tolist(), nefc_max=int(sT[..., 1].max()),
                 big_path_substeps=int((sT[..., 1] > 128).sum()), root_z_range=[round(float(qT[:, 2].min()), 3), round(float(qT[:, 2].max()), 3)])
        if a.oracle and prec == 1:
            o = np.load(a.oracle)
            k = o["q"].shape[0]
            assert k <= m and json.loads(str(o["meta"]))["steps"] == 1, "the oracle: c1_cpu --steps 1 on the first rows"
            r["vs_oracle_1step"] = dict(rows=k, q=rel(q1[:k], o["q"]), v=rel(v1[:k], o["v"]), lce=rel(l1[:k], o["lce"]), a=rel(a1[:k], o["a"]),
                                        warm=rel(w1[:k], o["warm"]))
        res[name] = r
        print(name, json.dumps(r), flush=True)
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
