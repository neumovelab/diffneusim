"""Check 2 before any kernel change: every compiled configuration (tests/bitwise_builds.py: every body build and option variant of the
engine, the sensors, objects, timer and G1 extensions, the CPU law and the CPU engine) preprocesses to the same tokens in this tree
as in its base tree. Equal tokens mean the compiler is given the same input, so that configuration's machine code is the same and needs
no further check; a configuration whose tokens differ goes to tests/bitwise_sass.py and the rollouts.

How: each configuration's command is captured from its loader in each tree (tests/bitwise_builds.py). A CUDA unit's preprocessing is
nvcc's own: torch's build file for the unit is written (torch's private _write_ninja_file_to_build_library, as torch's load writes it;
torch 2.11 asserted) with TORCH_CUDA_ARCH_LIST set to ARCHS, `nvcc --dryrun` of its compile command lists the host compiler's
preprocessing runs (the host pass, and one device pass per architecture with its __CUDA_ARCH__), and those runs are made with -P. A host
library's command (the CPU law) is run with -E -P; the CPU engine's build script is run with a compiler stand-in that preprocesses its
library line. The output is compared with the tree's path replaced by a placeholder and whitespace collapsed. No GPU; it needs nvcc
(CUDA_HOME or PATH), the host compiler and torch's headers.

    python tests/bitwise_tokens.py --tree BASE [--only SUBSTRING] [--json OUT.json] [--workers N]
Exit 0 when every configuration is equal in every pass, 1 otherwise. A variant whose option the base does not have (a change that adds
the option) is listed as new and not compared; any other configuration found in one tree only fails. --this TREE checks another tree against BASE (default: this one).
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bitwise_builds as BB  # noqa: E402

ARCHS = ("8.0", "8.6", "8.9", "9.0")   # A100, RTX 30xx, RTX 40xx, H100 / H200: each a device pass of its own
CXX_STANDIN = """#!/bin/bash
# the token check's stand-in for the C++ compiler in core/cpu_engine/build.sh: the library line preprocesses (-E -P) to the library's path
for a in "$@"; do [ "$a" = -shared ] && exec {cxx} -E -P "$@"; done
exec {cxx} "$@"
"""


def ninja_vars(text):
    """the top-level `name = value` lines of a ninja file"""
    out = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*) = (.*)$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def cuda_passes(rec, work):
    """[(pass name, argv, output path)]: the preprocessing runs nvcc makes for a CUDA unit's compile (rec: a capture), with -P"""
    import torch
    import torch.utils.cpp_extension as TC
    assert torch.__version__.startswith("2.11."), f"torch {torch.__version__}: the build file writer is torch 2.11's (a private function)"
    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(ARCHS)   # read by the writer's architecture flags (the same value in every thread)
    d = pathlib.Path(work)
    d.mkdir(parents=True, exist_ok=True)
    TC._write_ninja_file_to_build_library(str(d / "build.ninja"), rec["name"], [rec["source"]], rec["cflags"], rec["cuda_flags"], [], [],
                                          rec["includes"], True, False, False)
    v = ninja_vars((d / "build.ninja").read_text())
    argv = ([v["nvcc"], "--dryrun"] + shlex.split(v["cuda_cflags"]) + ["-c", rec["source"], "-o", str(d / "unit.o")]
            + shlex.split(v.get("cuda_post_cflags", "")))
    r = subprocess.run(argv, capture_output=True, text=True, cwd=d)
    assert r.returncode == 0, f"{rec['label']}: nvcc --dryrun failed:\n{r.stderr[-3000:]}"
    out = []
    for line in (r.stdout + r.stderr).splitlines():
        if not line.startswith("#$ "):
            continue
        a = shlex.split(line[3:])
        if "-E" not in a or "-o" not in a:
            continue
        arch = next((x.split("=")[1] for x in a if x.startswith("-D__CUDA_ARCH__=")), None)
        name = f"device_sm{arch[:-1]}" if arch else "host"
        k = a.index("-o")
        o = str(d / f"{name}.ii")
        a = a[:k] + ["-o", o] + a[k + 2:]
        a.insert(a.index("-E") + 1, "-P")
        out.append((name, a, o))
    names = [n for n, _, _ in out]
    want = ["host"] + [f"device_sm{x.replace('.', '')}" for x in ARCHS]
    assert sorted(names) == sorted(want), f"{rec['label']}: nvcc's preprocessing runs {names}, expected {want}"
    return out


def host_passes(rec, work):
    """[(pass name, argv, output path, env)]: a host library's preprocessing (rec: a capture of kind host or cpu_engine)"""
    d = pathlib.Path(work)
    d.mkdir(parents=True, exist_ok=True)
    if rec["kind"] == "host":
        cmd = list(rec["cmd"])
        o = str(d / "host.ii")
        return [("host", [cmd[0], "-E", "-P"] + cmd[1:] + ["-o", o], o, None)]
    cmd = list(rec["cmd"])   # bash build.sh TAG OUT [--no-varinit] FLAGS...
    assert cmd[0] == "bash" and cmd[1].endswith("build.sh"), cmd
    out_dir = d / "out"
    cmd[3] = str(out_dir)
    standin = d / "cxx_standin.sh"
    standin.write_bytes(CXX_STANDIN.format(cxx=os.environ.get("CXX", "c++")).encode())
    standin.chmod(0o755)
    return [("host", cmd, str(out_dir / f"libx14cpu_{cmd[2]}.so"), dict(os.environ, CXX=str(standin)))]


_memo, _memo_lock = {}, threading.Lock()
_store = {}   # "dir": where the token texts go (check sets it); only their digests and paths stay in memory


def run_pass(tree, argv, out, name=None, env=None, cwd=None):
    """(sha256, token count, path) of one preprocessing run's normalized token text: the tree's path and the extension's name
    (TORCH_EXTENSION_NAME: it holds the build tag, a hash over every header, so any edit would rename every build) replaced by
    placeholders, whitespace collapsed. The text goes to a file (a CUDA pass is about 10 MB of it, and the run has hundreds; held in
    memory they reached 14 GB), read back only to show a difference. Memoized on the tree and the command, normalized alike: a
    float32 and a float64 build preprocess alike (nvcc's -fmad is a code generation flag)"""
    norm = (lambda a: a.replace(name, "<EXT>")) if name else (lambda a: a)
    key = (str(tree), tuple(norm(a) for a in argv if not a.startswith(str(pathlib.Path(out).parent))))
    with _memo_lock:
        if key in _memo:
            return _memo[key]
    r = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=cwd)
    assert r.returncode == 0, f"preprocessing failed ({' '.join(argv)[:300]}):\n{r.stderr[-3000:]}"
    text = norm(pathlib.Path(out).read_text(errors="replace").replace(str(tree), "<TREE>"))
    tok = " ".join(text.split())
    del text
    sha = hashlib.sha256(tok.encode()).hexdigest()
    path = pathlib.Path(_store["dir"]) / f"{sha}.tok"
    if not path.exists():
        path.write_text(tok)
    rec = (sha, tok.count(" ") + 1, str(path))
    with _memo_lock:
        _memo[key] = rec
    return rec


def tokens(tree, rec, work):
    """{pass name: (sha256, token count, path) of its normalized tokens} of one configuration in one tree"""
    if rec["kind"] == "cuda":
        return {n: run_pass(tree, a, o, name=rec["name"], cwd=work) for n, a, o in cuda_passes(rec, work)}
    return {n: run_pass(tree, a, o, env=e, cwd=work) for n, a, o, e in host_passes(rec, work)}


def first_difference(a, b, ctx=12):
    """the first differing token and its context, as a short string"""
    x, y = a.split(" "), b.split(" ")
    i = next((k for k in range(min(len(x), len(y))) if x[k] != y[k]), min(len(x), len(y)))
    return f"token {i}: base ...{' '.join(x[max(0, i - ctx):i + ctx])}... | this ...{' '.join(y[max(0, i - ctx):i + ctx])}..."


def check(base, this, only=None, workers=None):
    """every configuration's tokens in this against base -> (results: list of dicts, failures: list of strings)"""
    base, this = pathlib.Path(base).resolve(), pathlib.Path(this).resolve()
    assert base != this, "the base must be another checkout"
    workers = workers or os.cpu_count()
    import torch  # noqa: F401  (imported once, before the threads)
    cb, ct = BB.configs(base), BB.configs(this)
    if only:
        cb = [c for c in cb if any(s in c["label"] for s in only)]
        ct = [c for c in ct if any(s in c["label"] for s in only)]
    lb, lt = {c["label"] for c in cb}, {c["label"] for c in ct}
    kb = BB.option_keys(base)
    new = sorted(c["label"] for c in ct if c["label"] not in lb and not set(c["option"]) <= kb)   # an option the base does not have
    for x in new:
        print(f"new     {x}  (its option is not the base's: nothing to compare)", flush=True)
    bad = [f"{x}: only in the base" for x in sorted(lb - lt)] + [f"{x}: only in this tree" for x in sorted(lt - lb) if x not in new]
    common = [c for c in ct if c["label"] in lb]
    print(f"capturing {len(common)} configurations in both trees", flush=True)
    rb = BB.capture_all(base, [c for c in cb if c["label"] in lt], workers)
    rt = BB.capture_all(this, common, workers)
    results = []
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(workers) as ex:
        _store["dir"] = os.path.join(td, "tokens")
        os.makedirs(_store["dir"])

        def one(c):
            lab = c["label"]
            h = hashlib.sha256(lab.encode()).hexdigest()[:12]
            xb = tokens(base, rb[lab], os.path.join(td, "base", h))
            xt = tokens(this, rt[lab], os.path.join(td, "this", h))
            assert sorted(xb) == sorted(xt), (lab, sorted(xb), sorted(xt))
            res = dict(label=lab, kind=rt[lab]["kind"], passes={})
            for p in sorted(xt):
                same = xb[p][0] == xt[p][0]
                res["passes"][p] = dict(same=same, tokens=xt[p][1], sha256=xt[p][0][:16], **({} if same else dict(
                    first=first_difference(pathlib.Path(xb[p][2]).read_text(), pathlib.Path(xt[p][2]).read_text()))))
            return res
        results = list(ex.map(one, common))
    for r in results:
        diff = [p for p, v in r["passes"].items() if not v["same"]]
        print(("same    " if not diff else "DIFFERS ") + r["label"] + (f"  ({', '.join(diff)})" if diff else ""), flush=True)
        for p in diff:
            bad.append(f"{r['label']} {p}: {r['passes'][p]['first']}")
    npass = sum(len(r["passes"]) for r in results)
    print(f"{len(results)} configurations, {npass} preprocessing passes: {npass - sum(1 for r in results for v in r['passes'].values() if not v['same'])} "
          f"equal, {sum(1 for r in results for v in r['passes'].values() if not v['same'])} differing", flush=True)
    return results, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", required=True, help="the base tree (a checkout of the change's base)")
    ap.add_argument("--this", default=str(BB.ROOT), help="the tree under test (default: this checkout)")
    ap.add_argument("--only", action="append", help="only configurations whose label contains this (repeatable)")
    ap.add_argument("--json", help="write every configuration's result here")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    results, bad = check(a.tree, a.this, a.only, a.workers)
    if a.json:
        pathlib.Path(a.json).write_bytes((json.dumps(dict(results=results, failures=bad), indent=1) + "\n").encode())
    for b in bad:
        print("  " + b[:600])
    print("TOKENS_EQUAL" if not bad else f"TOKENS_DIFFER: {len(bad)}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
