"""A3's reader (PREREG_A3.md, Amendment 1, the review's decision for A0 / A2 / A3): the three crossing rules from a run's eval.jsonl, per
actor (ema = the primary actor, raw beside), plus the gradient health over the updates before each crossing from train.jsonl.
  primary    InstantMimic's frozen convergence_iteration: the earliest checkpoint meeting benchmark_protocol.meets_quality_threshold
             (vendored 947430ee: success_rate >= 0.96, mpkpe <= 0.120, r_mpkpe <= 0.033, ee_pos_error <= 0.052, ee_ori_error <= 0.180)
  secondary  the first checkpoint with mpkpe <= 0.107 AND success_rate >= 0.96
  third      their docs' figure rule, only beside their 7 min 48 s: the first checkpoint with mpkpe <= 0.107, its time interpolated
             linearly from the previous checkpoint's, FLAGGED when success_rate < 0.96 at that checkpoint
Never MPKPE alone: every row carries the checkpoint's success_rate.
usage: python tools/g1_seconds/read_a3.py RUN_DIR [RUN_DIR ...]   -> one JSON line per run and actor; writes RUN_DIR/read_a3.json"""
import json
import pathlib
import sys

# (3a) was: sys.path.insert(0, str(ROOT / "python"))
from diffneusim.rl import g1_bm_eval as E  # noqa: E402

MPKPE_FIG = 0.107
SUCCESS_MIN = E._P.QUALITY_THRESHOLDS["success_rate"]


def health(train, it_lo, it_hi):
    """The per-update gradient-health sums over updates it_lo < it <= it_hi (the review's prereg addition)."""
    rows = [r for r in train if it_lo < r["it"] <= it_hi]
    if not rows:
        return None
    s = lambda k: sum(r[k] for r in rows)  # noqa: E731
    return dict(updates=len(rows), windows=s("windows"), grad_rows=s("grad_rows"), grad_clipped=s("grad_clipped"),
                grad_nonfinite=s("grad_nonfinite"), clipped_frac=s("grad_clipped") / s("grad_rows"))


def read(run):
    run = pathlib.Path(run)
    ev = [json.loads(x) for x in (run / "eval.jsonl").read_text().splitlines() if x.strip()]
    tt = (run / "train.jsonl").read_text()
    lines = [x for x in tt.splitlines() if x.strip()]
    if tt and not tt.endswith("\n"):               # a run killed mid-write (its chain's cap): only the LAST line can be cut, and is dropped
        print(f"[read_a3] {run}: train.jsonl's last line is incomplete (killed mid-write); dropped: {lines[-1][:80]}")
        lines = lines[:-1]
    train = [json.loads(x) for x in lines]
    out = {}
    for w in sorted({r.get("which", "ema") for r in ev}):
        rows = sorted((r for r in ev if r.get("which", "ema") == w), key=lambda r: r["iteration"])
        assert len({r["iteration"] for r in rows}) == len(rows), f"{run}: duplicate checkpoints for {w}"
        res = dict(which=w, checkpoints=len(rows), last=dict(iteration=rows[-1]["iteration"], active_s=rows[-1]["active_s"],
                                                             success_rate=rows[-1]["success_rate"], mpkpe=rows[-1]["mpkpe"]))
        prev_it = 0
        hit = {}
        for k, r in enumerate(rows):
            m = {n: float(r[n]) for n in E._P.QUALITY_THRESHOLDS}
            if "primary" not in hit and E._P.meets_quality_threshold(m):
                hit["primary"] = (k, r)
            if "secondary" not in hit and m["mpkpe"] <= MPKPE_FIG and m["success_rate"] >= SUCCESS_MIN:
                hit["secondary"] = (k, r)
            if "third" not in hit and m["mpkpe"] <= MPKPE_FIG:
                hit["third"] = (k, r)
        for rule in ("primary", "secondary", "third"):
            if rule not in hit:
                res[rule] = dict(reached=False, censored_at_iteration=rows[-1]["iteration"])
                continue
            k, r = hit[rule]
            prev = rows[k - 1] if k > 0 else None
            d = dict(reached=True, iteration=r["iteration"], active_s=r["active_s"], success_rate=r["success_rate"], mpkpe=r["mpkpe"],
                     r_mpkpe=r["r_mpkpe"], ee_pos_error=r["ee_pos_error"], ee_ori_error=r["ee_ori_error"],
                     health=health(train, prev["iteration"] if prev else 0, r["iteration"]))
            if rule == "third":
                if prev is not None and prev["mpkpe"] > MPKPE_FIG:      # their figure's linear interpolation between the bracket
                    f = (prev["mpkpe"] - MPKPE_FIG) / (prev["mpkpe"] - r["mpkpe"])
                    d["active_s_interp"] = prev["active_s"] + f * (r["active_s"] - prev["active_s"])
                d["flag_success_below_gate"] = bool(r["success_rate"] < SUCCESS_MIN)
            res[rule] = d
        out[w] = res
    (run / "read_a3.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    for rd in sys.argv[1:]:
        for w, res in read(rd).items():
            print(json.dumps(dict(run=rd, **res)))
