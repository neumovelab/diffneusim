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

# the fibre solve's fixed Newton count, ENGINE14_KFIB's (the model option fibre_newton_iters; 6 by default), as the GPU engine runs it
# (read at import, so options.set refuses a change once this module, or cpu14's copy of it, is imported). The substeps are not read
# here: a run's default is the library's own count (X14Cpu.nsub(), its X14_NSUB flag's, else the law's), whatever was set when or after
# this module was imported
KFIB = int(options.value("ENGINE14_KFIB"))
VP = ctypes.c_void_p


class X14Cpu:
    def __init__(self, lib, case_dir, prec, threads=None):
        """threads: the OS threads a run spreads its worlds over, at most one per world (None: the option DN_CPU_THREADS, 1 by default); the
        results are the same bit for bit whatever the number"""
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
        KG.check_msite_range(C, hasattr(self.L, "x14cpu_msite_range"), f"{lib} with {case_dir}")
        KG.check_path_poly(C, (self.L.x14cpu_path_poly_nv(), self.L.x14cpu_path_poly_deg()) if hasattr(self.L, "x14cpu_path_poly_nv") else None,
                           f"{lib} with {case_dir}")
        KG.check_act_law(C, hasattr(self.L, "x14cpu_act_law"), f"{lib} with {case_dir}")
        KG.check_path_pieces(C, hasattr(self.L, "x14cpu_path_pieces"), f"{lib} with {case_dir}")
        if "perm" not in C:
            C["perm"] = np.arange(self.nm, dtype=np.int32)
        self.keep = [np.ascontiguousarray(C[k], dtype=self.ft if (k in KG.FLOATS or C[k].dtype.kind == "f") else np.int32)
                     for k in KG.TABLE + ["perm"]]
        assert len(self.keep) == 44, len(self.keep)
        self.keep += [np.ascontiguousarray(C[k], dtype=self.ft if (k in KG.FLOATS or (k not in KG.POLY + KG.PIECES and C[k].dtype.kind == "f")) else np.int32)
                      for k in KG.law_names(C)]   # the paths' own arrays are packed by name (KG.FLOATS), as transmission14._pack_case_numpy's
        assert len(self.keep) == 44 + len(KG.law_names(C)), len(self.keep)
        tabs = (VP * len(self.keep))(*[a.ctypes.data for a in self.keep])
        self.dims = np.array(KG.bind_dims(C), np.int32)
        self.h = VP(self.L.x14cpu_new(prec, self.dims.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), tabs))
        if hasattr(self.L, "x14cpu_error"):   # a build with polynomial paths or paths in pieces refuses bad tables with a message
            self.L.x14cpu_error.restype = ctypes.c_char_p
            assert self.h.value, self.L.x14cpu_error().decode()
        self.threads = int(options.value("DN_CPU_THREADS") if threads is None else threads)
        assert self.threads >= 1, f"{self.threads} threads: at least 1"
        self.L.x14cpu_set_threads(prec, self.h, self.threads)
        # a body with torque actuators (D16_BODY_QFRC): the next run adds the applied force set_qfrc gave, substep by substep; each
        # run consumes it (_qfrc_done), so a run without a new set_qfrc is refused instead of adding the previous run's force
        self.qfrc_build, self.qfrc, self.qfrc_fresh = hasattr(self.L, "x14cpu_set_qfrc"), None, False

    def set_qfrc(self, f, steps=1, nsub=None):
        """the applied generalized force [steps, nsub, n, nv] the next run adds to the muscles' force (the torque actuators' force,
        diffneusim.engine.motors14); kept here while the library holds its address, until that run ends (_qfrc_done). nsub None: the
        library's, nsub()"""
        nsub = self.nsub() if nsub is None else int(nsub)
        assert self.qfrc_build, "this CPU engine library's body has no torque actuators (x14cpu_set_qfrc)"
        f = np.ascontiguousarray(f, dtype=self.ft)
        assert f.ndim == 4 and f.shape[:2] == (steps, nsub) and f.shape[3] == self.nv, (f.shape, steps, nsub, self.nv)
        self.qfrc, self.qfrc_fresh = f, True
        self.L.x14cpu_set_qfrc(self.prec, self.h, f.ctypes.data_as(VP))

    def _qfrc_done(self):
        """a run has used set_qfrc's force: the next run needs a new one (the runs' asserts); the array stays referenced here, since the
        library still holds its address"""
        self.qfrc_fresh = False

    def run(self, q, v, w, lce, a, u, steps=1, nsub=None):
        """steps control steps of nsub substeps (each the library's substep, timestep(); nsub None: the library's count, nsub()), u held; n
        worlds in rows, run together as the binding's grid. Returns (q, v, warm, lce, a), stats [n, steps, nsub, 6] (tail14's rows: ncon,
        nefc, niter, warm kept, nlim, cap), wall seconds"""
        nsub = self.nsub() if nsub is None else int(nsub)
        n = q.shape[0]
        assert not self.qfrc_build or (self.qfrc_fresh and self.qfrc.shape[:3] == (steps, nsub, n)), (
            "a body with torque actuators: set_qfrc([steps, nsub, n, nv]) before the run")
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        st = np.zeros((n, steps, nsub, 6), np.int32)
        secs = self.L.x14cpu_run(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, steps,
                                 *[x.ctypes.data_as(VP) for x in outs], st.ctypes.data_as(ctypes.POINTER(ctypes.c_int)))
        self._qfrc_done()
        return outs, st, secs

    def run_read(self, q, v, w, lce, a, u, steps=1, nsub=None):
        """run() on the muscle read's build (-DD16_X14_MUSCLE_READ, which exports x14cpu_muscle_read): also the last control step's
        per-muscle read [n, nm, 4] (k_mus.cuh: tendon force, fibre force along the fibre, fibre length, fibre velocity, as the last
        substep's fibre solve ended). Returns (outs, read, stats, wall seconds)"""
        nsub = self.nsub() if nsub is None else int(nsub)
        assert hasattr(self.L, "x14cpu_muscle_read"), "this CPU engine library was built without -DD16_X14_MUSCLE_READ (the muscle read)"
        assert int(self.L.x14cpu_muscle_read()) == 4, int(self.L.x14cpu_muscle_read())
        self.L.x14cpu_run_read.restype = ctypes.c_double
        n = q.shape[0]
        for x, k, name in ((q, self.nq, "q"), (v, self.nv, "v"), (w, self.nv, "w"), (lce, self.nm, "lce"), (a, self.nm, "a"), (u, self.nm, "u")):
            assert np.ndim(x) == 2 and np.shape(x) == (n, k), f"{name} {np.shape(x)}: [n={n}, {k}]"
        assert int(steps) >= 1 and int(nsub) >= 1, (steps, nsub)
        assert not self.qfrc_build or (self.qfrc_fresh and self.qfrc.shape[:3] == (steps, nsub, n)), (
            "a body with torque actuators: set_qfrc([steps, nsub, n, nv]) before the run")
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        st = np.zeros((n, steps, nsub, 6), np.int32)
        rd = np.zeros((n, self.nm, 4), self.ft)
        secs = self.L.x14cpu_run_read(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, steps,
                                      *[x.ctypes.data_as(VP) for x in outs], st.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                      rd.ctypes.data_as(VP))
        self._qfrc_done()
        return outs, rd, st, secs

    def run_flags(self, q, v, w, lce, a, u, steps=1, nsub=None):
        """run() plus the engine's flag word per world (tail14's, as the binding's flags: kFlagOverflow 1, kFlagCap 4, kFlagRankLoss,
        kFlagHandOrder, kFlagHandOverflow 256), OR-ed over the steps: returns (outs, stats, wall seconds, flags uint32 [n])"""
        nsub = self.nsub() if nsub is None else int(nsub)
        assert self.has_flags, "this CPU engine library predates x14cpu_run_flags: rebuild it with build.sh"
        n = q.shape[0]
        assert not self.qfrc_build or (self.qfrc_fresh and self.qfrc.shape[:3] == (steps, nsub, n)), (
            "a body with torque actuators: set_qfrc([steps, nsub, n, nv]) before the run")
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        st = np.zeros((n, steps, nsub, 6), np.int32)
        fl = np.zeros(n, np.uint32)
        secs = self.L.x14cpu_run_flags(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, steps,
                                       *[x.ctypes.data_as(VP) for x in outs], st.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                                       fl.ctypes.data_as(VP))
        self._qfrc_done()
        return outs, st, secs, fl

    def step_obj(self, q, v, w, lce, a, u, oq, ov, ow, active, pk, goff, geoms, steps=1, nsub=None, parts=15, contact=False):
        """the objects build (x14cpu_step_obj): steps control steps with the scene's objects, their state oq [n, K, 7], ov, ow [n, K, 6]
        stepped (copies returned), active [n, K], pk [K, 32] (objects14_gpu.pack), each object's pair geoms geoms[goff[k]:goff[k + 1]].
        Returns (q, v, warm, lce, a), (oq, ov, ow), coupled [steps, nsub, n] (each substep's coupled-object mask), stats, flags; with
        contact=True a sixth, the last control step's contact output [n, K, nbody, 5] (api.Data's object_contact: the impulse on each
        object from each body, the largest and the last substep normal force)"""
        nsub = self.nsub() if nsub is None else int(nsub)
        assert hasattr(self.L, "x14cpu_step_obj"), "an objects build of the CPU engine (build.sh ... -DD16_X14_OBJ=<objects>)"
        n = q.shape[0]
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        obj = [np.array(x, dtype=self.ft, order="C", copy=True) for x in (oq, ov, ow)]
        act = np.ascontiguousarray(active, np.uint8)
        tabs = [np.ascontiguousarray(pk, np.float64), np.ascontiguousarray(goff, np.int32), np.ascontiguousarray(geoms, np.int32)]
        coupled = np.zeros((steps, nsub, n), np.int32)
        st = np.zeros((n, steps, nsub, 6), np.int32)
        flags = np.zeros(n, np.uint32)
        P = lambda x: x.ctypes.data_as(VP)
        cf = None
        if contact:
            shp = (ctypes.c_int * 3)()
            self.L.x14cpu_object_contact_shape(shp)
            cf = np.zeros((n, shp[0], shp[1], shp[2]), self.ft)
        self.L.x14cpu_step_obj.restype = ctypes.c_double
        self.L.x14cpu_step_obj(self.prec, self.h, n, *[P(x) for x in ins], nsub, KFIB, steps, *[P(x) for x in outs], *[P(x) for x in obj],
                               P(act), *[P(x) for x in tabs], P(coupled), P(flags), parts, P(st), P(cf) if contact else None)
        if contact:
            return outs, obj, coupled, st, flags, cf[..., :5]
        return outs, obj, coupled, st, flags

    def act(self, u, a_prev, dt=None):
        """k_act14: the engine's activation alone (k_mus's first stage), [n, nm] -> [n, nm], one activation step of dt seconds (None: the
        library's substep, timestep())"""
        dt = self.timestep() if dt is None else dt
        u, a_prev = (np.ascontiguousarray(x, dtype=self.ft) for x in (u, a_prev))
        out = np.zeros_like(a_prev)
        self.L.x14cpu_act(self.prec, self.h, u.shape[0], u.ctypes.data_as(VP), a_prev.ctypes.data_as(VP), ctypes.c_double(dt), out.ctypes.data_as(VP))
        return out

    def act_vjp(self, u, a_prev, a_bar, dt=None):
        """k_act14_vjp: (u_bar, a_prev_bar) for a cotangent a_bar of k_act14's output (dt None: the library's substep, timestep())"""
        dt = self.timestep() if dt is None else dt
        u, a_prev, a_bar = (np.ascontiguousarray(x, dtype=self.ft) for x in (u, a_prev, a_bar))
        ub, ab = np.zeros_like(u), np.zeros_like(u)
        self.L.x14cpu_act_vjp(self.prec, self.h, u.shape[0], u.ctypes.data_as(VP), a_prev.ctypes.data_as(VP), ctypes.c_double(dt),
                              a_bar.ctypes.data_as(VP), ub.ctypes.data_as(VP), ab.ctypes.data_as(VP))
        return ub, ab

    def step_rec(self, q, v, w, lce, a, u, nsub=None):
        """one control step with the substeps' activations recorded: (q, v, warm, lce, a), rec_a [nsub, n, nm] (nsub None: the library's)"""
        nsub = self.nsub() if nsub is None else int(nsub)
        n = q.shape[0]
        assert not self.qfrc_build or (self.qfrc_fresh and self.qfrc.shape[:3] == (1, nsub, n)), (
            "a body with torque actuators: set_qfrc([1, nsub, n, nv]) before the run")
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, self.nq), self.ft), np.zeros((n, self.nv), self.ft), np.zeros((n, self.nv), self.ft),
                np.zeros((n, self.nm), self.ft), np.zeros((n, self.nm), self.ft)]
        rec = np.zeros((nsub, n, self.nm), self.ft)
        self.L.x14cpu_step_rec.restype = ctypes.c_double
        self.L.x14cpu_step_rec(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, *[x.ctypes.data_as(VP) for x in outs],
                               rec.ctypes.data_as(VP))
        self._qfrc_done()
        return outs, rec

    def step_hand(self, q, v, w, lce, a, u, nsub=None):
        """one control step and the constraint rows of its last substep, at the state that substep starts from (core/soft/hand.h): (q, v, warm, lce, a) and
        a dict over the n worlds: ncon [n]; per contact pair, slot, condim, mu [n, C]; J [n, C, 3, D], the contact frame's rows (normal, two tangents) on
        the degrees of freedom dof [n, C, D] (255: none); aref, D [n, C, 4] of its 1 or 4 rows, C the most contacts a world has here. warm is the
        accelerations that substep ended with"""
        nsub = self.nsub() if nsub is None else int(nsub)
        n = q.shape[0]
        assert not self.qfrc_build or (self.qfrc_fresh and self.qfrc.shape[:3] == (1, nsub, n)), (
            "a body with torque actuators: set_qfrc([1, nsub, n, nv]) before the run")
        o = (ctypes.c_int * 13)()
        self.L.x14cpu_hand_layout(o)
        words, nc, nr, kd, _qacc, counts, conJ, condof, conmeta, conmu, aref, efcD, _rowmeta = list(o)
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, v, w, lce, a, u)]
        outs = [np.zeros((n, k), self.ft) for k in (self.nq, self.nv, self.nv, self.nm, self.nm)]
        rec = np.zeros((n, words), self.ft)
        self.L.x14cpu_step_hand.restype = ctypes.c_double
        self.L.x14cpu_step_hand(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], nsub, KFIB, *[x.ctypes.data_as(VP) for x in outs],
                                rec.ctypes.data_as(VP))
        self._qfrc_done()

        def ints(at, k):   # a 32-bit word in a float's bits, or in the low half of a double's
            return np.ascontiguousarray(rec[:, at:at + k]).view(np.uint32 if self.prec == 0 else np.uint64).astype(np.int64)
        ncon, _nefc, _nlim, over = ints(counts, 4).T
        assert not over.any(), f"{int((over != 0).sum())} of {n} states have more contacts or rows than this build holds ({nc}, {nr})"
        C = max(1, int(ncon.max()))
        m, there = ints(conmeta, nc)[:, :C], np.arange(C) < ncon[:, None]
        condim, row0 = np.where(there, m >> 12 & 3, 0), np.where(there, (m >> 16 & 255) | (m >> 29 & 3) << 8, 0)
        rows = np.minimum(row0[..., None] + np.arange(4), nr - 1)
        own = np.arange(4) < np.where(condim == 3, 4, condim)[..., None]
        take = lambda at: np.where(own, np.take_along_axis(rec[:, None, at:at + nr], rows, axis=2), 0.0)  # noqa: E731
        dof = (ints(condof, (nc * kd + 3) // 4)[:, :, None] >> (8 * np.arange(4)) & 255).reshape(n, -1)[:, :nc * kd].reshape(n, nc, kd)[:, :C]
        return outs, dict(ncon=ncon, pair=np.where(there, m & 511, -1), slot=m >> 9 & 7, condim=condim, mu=rec[:, conmu:conmu + C] * there,
                          J=rec[:, conJ:conJ + nc * 3 * kd].reshape(n, nc, 3, kd)[:, :C] * there[..., None, None],
                          dof=np.where(there[..., None], dof, 255), aref=take(aref), D=take(efcD))

    def equil(self, q, lce, a0, outer=8, dt=None):
        """k_mus_equil: outer rounds of KFIB Newton steps of the fibre solve at fixed q and a0, at dt. One launch of the reset's kernel, not
        dn.reset's reset. dt None is the Geyer law's reset (8 rounds at 2 ms); a Millard library refuses it, since those rounds leave a
        Millard body's activated fibres unconverged (a fibre whose tendon is slack at the seed moves about 0.014 l_opt a round, and stops
        near 0.89 l_opt with no force where the taut root lies lower): the model's reset, as dn.reset runs it on the GPU, is
        cpu14.reset_lce with cpu14.reset_launches' launches. A Millard caller that wants one launch at a given dt passes it."""
        if dt is None:
            assert not self.millard, ("X14Cpu.equil on a Millard library without dt: its default (8 rounds at 2 ms, the Geyer reset) leaves "
                                      "the fibres unconverged. For the model's reset call cpu14.reset_lce(E, q, lce, a0, launches, f64, E64) "
                                      "with cpu14.reset_launches' launches; for one launch at a chosen dt, pass dt")
            dt = 0.002
        ins = [np.ascontiguousarray(x, dtype=self.ft) for x in (q, lce, a0)]
        out = np.zeros_like(ins[1])
        self.L.x14cpu_equil(self.prec, self.h, q.shape[0], *[x.ctypes.data_as(VP) for x in ins], KFIB, int(outer), ctypes.c_double(dt),
                            out.ctypes.data_as(VP))
        return out

    def imbalance(self, q, lce, a0, bound32=False):
        """k_mus_imbalance, the reset's readout: each muscle's fibre-tendon force imbalance at (q, lce, a0) with its fibre at rest, in
        F_max units, [n, nm] (engine14.Engine14.imbalance's), at this engine's precision: q [n, nq] (the law chart), lce and a0
        [n, nm], each of that precision (no silent cast). bound32: the state was held in float32 (read on a float64 engine), so a fibre on
        its bound sits at float32(lce_min). Needs a library built with -DD16_X14_RESET_READ (cpu_lib.build's flags)."""
        assert hasattr(self.L, "x14cpu_imbalance"), "the readout is in a CPU engine built with -DD16_X14_RESET_READ (cpu_lib.build's flags)"
        assert all(np.asarray(x).dtype == self.ft for x in (q, lce, a0)), (f"the readout at {np.dtype(self.ft).name}: inputs "
                                                                           f"{[np.asarray(x).dtype.name for x in (q, lce, a0)]}")
        n = q.shape[0]
        assert q.ndim == 2 and lce.ndim == 2 and a0.ndim == 2 and q.shape[1] == self.nq and lce.shape == a0.shape == (n, self.nm), (
            f"q [n, {self.nq}], lce and a0 [n, {self.nm}]: {q.shape}, {lce.shape}, {a0.shape}")
        ins = [np.ascontiguousarray(x) for x in (q, lce, a0)]
        out = np.zeros_like(ins[1])
        self.L.x14cpu_imbalance(self.prec, self.h, n, *[x.ctypes.data_as(VP) for x in ins], out.ctypes.data_as(VP), int(bool(bound32)))
        return out

    def timestep(self):
        """the substep (s) the library runs: its X14_TIMESTEP flag's, else the law's"""
        self.L.x14cpu_timestep.restype = ctypes.c_double
        return float(self.L.x14cpu_timestep())

    def nsub(self):
        """the substeps of the library's control step: its X14_NSUB flag's, else the law's (a run's default)"""
        return int(self.L.x14cpu_nsub())

    def law_timestep(self):
        """the law's own substep (s), the Geyer reset's dt"""
        self.L.x14cpu_law_timestep.restype = ctypes.c_double
        return float(self.L.x14cpu_law_timestep())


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
    res = dict(variant=a.variant, lib=lib, rows=m, steps=a.steps, kfib=KFIB)
    for prec, name in ((1, "f64"), (0, "f32")):
        E = X14Cpu(lib, a.case, prec)
        res["nsub"] = E.nsub()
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
