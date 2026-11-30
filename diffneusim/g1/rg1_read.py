"""PREREG_RG1's reader (the reading rule, Amendments 1-2), on the pulled results (rg1_job.sh's tarballs, unpacked) and, if given, the
sim2sim JSON lines (rg1_sim2sim.py). Per run (learner, seed) and actor:
  primary       the first benchmark row with >= 29 / 32 complete AND MPKPE <= 80.5 mm (passed): update / iteration, active s, samples
                (n x steps per update x the updates), n_success, MPKPE, r-MPKPE, ee errors
  rate alone    the first row with >= 29 / 32 complete regardless of MPKPE (what binds: the rate or the bar)
  secondary     the first row with each secondary flag (mpkpe_107, primary_thresholds); past the primary pass these rows are every 50
  per step      s per update; the GPU's busy SM clock, power and peak memory from smi.csv; the training-path probe
Then the medians per learner, the zero control, and sim2sim per policy and backend. One JSON line per run, then "RG1 READ".
  python tools/g1_seconds/rg1_read.py RESULTS_DIR [--sim2sim s2s.jsonl]"""
import argparse
import csv
import json
import pathlib
import statistics


def first(rows, pred):
    return next((r for r in rows if pred(r)), None)


def brief(r, spu):
    if r is None:
        return None
    return dict(it=r["it"], active_s=round(r["active_s"], 2), samples=r["it"] * spu, n_success=r["n_success"],
                mpkpe_mm=round(1e3 * r["mpkpe"], 1), r_mpkpe_mm=round(1e3 * r["r_mpkpe"], 1), ee_pos_mm=round(1e3 * r["ee_pos_error"], 1),
                ee_ori_rad=round(r["ee_ori_error"], 3))


def smi(p):
    rows = [r for r in csv.reader(open(p)) if len(r) >= 5 and r[2].strip().isdigit()]
    busy = [r for r in rows if int(r[2]) >= 50]
    if not busy:
        return None
    return dict(busy_samples=len(busy), sm_mhz=statistics.median(float(r[1]) for r in busy),
                power_w=statistics.median(float(r[3]) for r in busy), peak_mem_mib=max(float(r[4]) for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--sim2sim", default=None)
    a = ap.parse_args()
    R = pathlib.Path(a.results)
    out = {}
    for d in sorted(p for p in R.iterdir() if p.is_dir() and (p / "meta.json").exists()):
        meta = json.loads((d / "meta.json").read_text())
        tr = [json.loads(x) for x in (d / "train.jsonl").read_text().splitlines() if x.strip()]
        ez = [json.loads(x) for x in (d / "easy.jsonl").read_text().splitlines() if x.strip()]
        learner = "sapo" if "H" in meta else "ppo"
        spu = meta["n"] * (meta["H"] if learner == "sapo" else meta["cfg"]["rollouts"])
        last = tr[-1]
        row = dict(run=d.name, learner=learner, seed=meta["seed"], residual=meta.get("residual"), ship=meta["ship"],
                   s_per_update=last["active_s"] / last["it"], updates=last["it"], samples_per_update=spu,
                   probe=[json.loads(p.read_text()) for p in sorted(d.glob("probe_it*.json"))],
                   gpu=smi(d / "smi.csv") if (d / "smi.csv").exists() else None, actors={})
        for w in sorted({r["which"] for r in ez}):
            rw = [r for r in ez if r["which"] == w]
            row["actors"][w] = dict(
                primary=brief(first(rw, lambda r: r["passed"]), spu),
                rate_alone=brief(first(rw, lambda r: r["n_success"] >= 29), spu),
                # the bar alone (MPKPE <= 80.5 mm regardless of the rate): note a failing policy's MPKPE covers only its steps alive, so the
                # bar alone is met trivially early (the zero control: 49.5 mm at 0 / 32)
                bar_alone=brief(first(rw, lambda r: r["mpkpe"] <= 0.0805), spu),
                binding=None,
                secondary={k: brief(first(rw, lambda r, _k=k: r.get("secondary", {}).get(_k)), spu) for k in ("mpkpe_107", "primary_thresholds")},
                benchmarks=len(rw))
        for w, v in row["actors"].items():                 # which condition bound at the primary crossing: the one met last
            p, ra = v["primary"], v["rate_alone"]
            if p is not None and ra is not None:
                v["binding"] = "the 80.5 mm bar" if ra["it"] < p["it"] else ("the 29 / 32 rate" if ra["it"] == p["it"] else "?")
        row["bench_interval"] = meta.get("easy", {}).get("every")
        out[d.name] = row
        print(json.dumps(row, default=float), flush=True)
    med = {}
    for learner, w in (("sapo", "ema"), ("sapo", "raw"), ("ppo", "current")):
        xs = [r["actors"][w]["primary"]["active_s"] for r in out.values() if r["learner"] == learner and w in r["actors"]
              and r["actors"][w]["primary"]]
        n = sum(1 for r in out.values() if r["learner"] == learner)
        med[f"{learner}_{w}"] = dict(crossed=len(xs), of=n, median_s=statistics.median(xs) if xs else None, draws=sorted(xs))
    zc = R / "zero_control.json"
    s2s = [json.loads(x) for x in open(a.sim2sim)] if a.sim2sim else []
    print("RG1 READ " + json.dumps(dict(medians=med, zero_control=json.loads(zc.read_text()) if zc.exists() else None,
                                       sim2sim=[{k: r.get(k) for k in ("run", "policy", "actor", "backend", "n_success", "mpkpe", "passed",
                                                                        "secondary", "drift", "ours_end_step", "mujoco_end_step")}
                                                for r in s2s]), default=float), flush=True)


if __name__ == "__main__":
    main()
