"""Check 3 before a kernel change, for the configurations whose tokens differ (tests/bitwise_tokens.py): the device machine code of this
tree against its base tree's, per architecture and per function, and the device data the code reads.

Each configuration (tests/bitwise_builds.py) is compiled in each tree with its loader's own nvcc command (torch's build file for the
unit, as tests/bitwise_tokens.py writes it), once per architecture of ARCHS as a cubin (-cubin, that architecture's code only). Then:
  code   cuobjdump -sass of both cubins, function by function: each instruction with its encoding (the scheduling bits included), the
         address column dropped; function names with the anonymous namespace's per-file hash normalized (it is derived from the
         source's path, which differs between two checkouts)
  data   the cubin's .nv.constant* and .nv.global.init sections, byte for byte (the __constant__ and __device__ tables a kernel reads),
         their names normalized as the functions' are (a kernel's parameter bank is named after the kernel)
Host code (the extension's C++ side, the CPU law, the CPU engine) is not compared here: its tokens, and the rollouts, cover it.
No GPU; it needs nvcc and cuobjdump (CUDA_HOME or PATH) and torch's headers.

    python tests/bitwise_sass.py --tree BASE --only LABEL [--only LABEL ...] [--json OUT.json] [--workers N]
    python tests/bitwise_sass.py --tree BASE --from-tokens TOKENS.json      every configuration the token check found differing
Exit 0 when every compared configuration has the same code and data on every architecture, 1 otherwise. --this TREE: another tree.
"""
import argparse
import collections
import hashlib
import json
import os
import pathlib
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bitwise_builds as BB  # noqa: E402
import bitwise_tokens as BT  # noqa: E402

ARCHS = BT.ARCHS
ANON = re.compile(r"_GLOBAL__N__[0-9A-Za-z_]*?_[0-9a-f]{8}")   # the anonymous namespace's mangled name: <hash>_<len>_<file>_<hash>
DATA = re.compile(r"^\.nv\.(constant\d+(\..*)?|global\.init)$")


def cubin(tree, rec, arch, work):
    """compile rec (a CUDA capture) in tree for one architecture (its code only) -> the cubin's path"""
    import torch.utils.cpp_extension as TC
    d = pathlib.Path(work)
    d.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_CUDA_ARCH_LIST"] = ";".join(ARCHS)   # (the flags it writes are replaced below by this architecture's)
    TC._write_ninja_file_to_build_library(str(d / "build.ninja"), rec["name"], [rec["source"]], rec["cflags"], rec["cuda_flags"], [], [],
                                          rec["includes"], True, False, False)
    v = BT.ninja_vars((d / "build.ninja").read_text())
    flags = [a for a in shlex.split(v["cuda_cflags"]) + shlex.split(v.get("cuda_post_cflags", "")) if not a.startswith("-gencode")]
    sm = arch.replace(".", "")
    o = d / f"sm{sm}.cubin"
    argv = [v["nvcc"]] + flags + [f"-gencode=arch=compute_{sm},code=sm_{sm}", "-cubin", "-o", str(o), rec["source"]]
    r = subprocess.run(argv, capture_output=True, text=True, cwd=d)
    assert r.returncode == 0, f"{rec['label']} sm_{sm} in {tree}: nvcc failed:\n{r.stderr[-3000:]}"
    return o


def functions(cubin):
    """{normalized function name: [instruction with its encoding, ...]} from cuobjdump -sass"""
    r = subprocess.run(["cuobjdump", "-sass", str(cubin)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    fn, cur = {}, None
    for line in r.stdout.splitlines():
        m = re.match(r"^\s*Function : (\S+)", line)
        if m:
            cur = ANON.sub("_GLOBAL__N__<anon>", m.group(1))
            assert cur not in fn, f"{cubin}: two functions normalize to {cur}"
            fn[cur] = []
            continue
        if cur is None:
            continue
        m = re.match(r"^\s*/\*[0-9a-f]{4,}\*/\s+(.*?)\s*$", line)      # /*0040*/  INSTR ;  /* 0x... */
        if m:
            fn[cur].append(" ".join(m.group(1).split()))
            continue
        m = re.match(r"^\s*/\* (0x[0-9a-f]{16}) \*/\s*$", line)        # the second encoding word on its own line
        if m:
            fn[cur].append(m.group(1))
    assert fn, f"{cubin}: no functions"
    return fn


def data_sections(cubin):
    """{section name: bytes} for the cubin's constant and global-initializer sections (an ELF64 little-endian file)"""
    b = pathlib.Path(cubin).read_bytes()
    assert b[:4] == b"\x7fELF" and b[4] == 2 and b[5] == 1, f"{cubin}: not an ELF64 little-endian file"
    shoff, = struct.unpack_from("<Q", b, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    stroff, strsize = secs[shstrndx][4], secs[shstrndx][5]

    def name(off):
        e = b.index(b"\0", stroff + off)
        return b[stroff + off:e].decode()
    out = {}
    for s in secs:
        n = ANON.sub("_GLOBAL__N__<anon>", name(s[0]))   # a kernel's parameter bank is named after the kernel
        if DATA.match(n):
            assert n not in out, f"{cubin}: two sections named {n}"
            out[n] = b"" if s[1] == 8 else b[s[4]:s[4] + s[5]]   # SHT_NOBITS (8): no bytes, only a size
            out[n] += struct.pack("<Q", s[5])
    return out


def compare(a, b):
    """the differences between two cubins (base, this) as strings; empty: the same code and data"""
    fa, fb = functions(a), functions(b)
    bad = [f"function only in the base: {f}" for f in sorted(set(fa) - set(fb))] + [f"function only here: {f}" for f in sorted(set(fb) - set(fa))]
    for f in sorted(set(fa) & set(fb)):
        if fa[f] != fb[f]:
            i = next((k for k in range(min(len(fa[f]), len(fb[f]))) if fa[f][k] != fb[f][k]), min(len(fa[f]), len(fb[f])))
            bad.append(f"{f}: {len(fa[f])} -> {len(fb[f])} entries, first difference at {i}: "
                       f"{fa[f][i] if i < len(fa[f]) else '(end)'} -> {fb[f][i] if i < len(fb[f]) else '(end)'}")
    da, db = data_sections(a), data_sections(b)
    bad += [f"data section only in the base: {s}" for s in sorted(set(da) - set(db))] + [f"data section only here: {s}" for s in sorted(set(db) - set(da))]
    for s in sorted(set(da) & set(db)):
        if da[s] != db[s]:
            i = next((k for k in range(min(len(da[s]), len(db[s]))) if da[s][k] != db[s][k]), min(len(da[s]), len(db[s])))
            bad.append(f"data {s}: {len(da[s]) - 8} -> {len(db[s]) - 8} bytes, first difference at byte {i}")
    return bad, len(fa), sum(len(x) for x in fa.values())


def check(base, this, labels, workers=None):
    """labels' machine code in this against base -> (results, failures)"""
    import torch  # noqa: F401  (imported once, before the threads)
    base, this = pathlib.Path(base).resolve(), pathlib.Path(this).resolve()
    assert base != this, "the base must be another checkout"
    cb = {c["label"]: c for c in BB.configs(base)}
    ct = {c["label"]: c for c in BB.configs(this)}
    missing = [x for x in labels if x not in cb or x not in ct]
    assert not missing, f"configurations not in both trees: {missing}"
    rb = BB.capture_all(base, [cb[x] for x in labels])
    rt = BB.capture_all(this, [ct[x] for x in labels])
    not_cuda = [x for x in labels if rt[x]["kind"] != "cuda"]
    assert not not_cuda, f"host configurations have no device code to compare: {not_cuda}"
    results, bad = [], []
    with tempfile.TemporaryDirectory() as td, ThreadPoolExecutor(workers or max(1, (os.cpu_count() or 2) // 2)) as ex:
        def build(job):
            side, tree, rec, arch = job
            h = hashlib.sha256(rec["label"].encode()).hexdigest()[:12]
            return (side, rec["label"], arch), cubin(tree, rec, arch, os.path.join(td, side, h, arch))
        jobs = [(side, tree, recs[x], arch) for side, tree, recs in (("base", base, rb), ("this", this, rt)) for x in labels for arch in ARCHS]
        built = dict(ex.map(build, jobs))
        for x in labels:
            res = dict(label=x, archs={})
            for arch in ARCHS:
                diff, nf, ni = compare(built[("base", x, arch)], built[("this", x, arch)])
                res["archs"][arch] = dict(same=not diff, functions=nf, entries=ni, differences=diff[:20])
                print(("same    " if not diff else "DIFFERS ") + f"{x} sm_{arch.replace('.', '')}: {nf} functions, {ni} entries"
                      + (f"; {len(diff)} differences, first: {diff[0][:300]}" if diff else ""), flush=True)
                bad += [f"{x} sm_{arch.replace('.', '')}: {d}" for d in diff[:5]]
            results.append(res)
    return results, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", required=True, help="the base tree (a checkout of the change's base)")
    ap.add_argument("--this", default=str(BB.ROOT), help="the tree under test (default: this checkout)")
    ap.add_argument("--only", action="append", default=[], help="a configuration's full label (repeatable)")
    ap.add_argument("--from-tokens", help="a tests/bitwise_tokens.py --json file: its differing CUDA configurations")
    ap.add_argument("--json", help="write every configuration's result here")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    labels = list(a.only)
    if a.from_tokens:
        t = json.loads(pathlib.Path(a.from_tokens).read_text())
        labels += [r["label"] for r in t["results"] if r["kind"] == "cuda" and not all(v["same"] for v in r["passes"].values())]
    labels = list(collections.OrderedDict.fromkeys(labels))
    assert labels, "no configuration to compare: give --only LABEL or --from-tokens with differing configurations"
    results, bad = check(a.tree, a.this, labels, a.workers)
    if a.json:
        pathlib.Path(a.json).write_bytes((json.dumps(dict(results=results, failures=bad), indent=1) + "\n").encode())
    for b in bad:
        print("  " + b[:600])
    print("SASS_SAME" if not bad else f"SASS_DIFFERS: {len(bad)}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
