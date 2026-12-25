"""Loading a body from outside the package (Model.load, build_tag, d16_body, engine14, sensors, live14, cpu_lib).

Checks (CPU only, no GPU; torch's extension compiler is stubbed):
  1. Every shipped body's extension name (soft14_engine_<tag> and dn_sensor14_<tag>) is unchanged from the pre-external-loader rule, and
     existing callers passing two outside files with the same basename still get the exact same tag as origin/main (key-collision assert
     applies only when extra_headers is given).
  2. For every shipped build tag (including the shared a944653edd64_mmfloor_rampsb3l_n6t12), d16_body.MODEL matches origin/main exactly
     (from the header's // model: line); for an outside body, d16_body.MODEL comes from body.toml, never from a header comment.
  3. Outside body round trip (NV <= 32, 37, and > 64 with [build] levers): copy inputs into a folder outside the package, write body.toml,
     load via Model.load; generated headers match the shipped headers (except provenance comments) and live only in the build cache
     (XDG_CACHE_HOME), build tag inputs match the shipped body's (except header paths and unrelated shipped headers), a 1-byte edit to any
     cached header changes the tag, and zero files are written into the package tree.
  4. Outside body option copies, floor builds, and fail-fast refusals (bad body.toml, bad levers, mismatched model, mixing two bodies in
     one process, D16_BODY_DIR in environment, XDG_CACHE_HOME inside the package).
  5. LiveSim14 follows the loader for outside body directories and .dnmodel files inside them, passing the cached header_root and headers
     to cpu_lib.build.

    python -m pytest tests/test_external_body.py -q
"""
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "diffneusim"
GEN = PKG / "core" / "soft" / "gpu" / "generated"

sys.path.insert(0, str(ROOT))
from diffneusim.engine import build_tag as BT  # noqa: E402
from diffneusim.engine import gen_body  # noqa: E402
from diffneusim.engine.live14 import LiveSim14  # noqa: E402
from diffneusim.model import (  # noqa: E402
    BODY_FILE,
    bodies,
    body_info,
    body_path,
    parse_build,
    read_body_dir,
    read_law,
    read_model,
    resolve_body,
    resolve_body_spec,
    shipped_law,
)


def _legacy_files(root, files):
    """exact pre-external-loader file list (files + closure + every shipped core/soft/gpu/generated/*.cuh) in hash order"""
    root = pathlib.Path(root).resolve()
    gen = sorted((root / "core" / "soft" / "gpu" / "generated").glob("*.cuh"))
    fs, _ = BT.closure(root, list(files) + gen)
    fs |= {pathlib.Path(f).resolve() for f in files}
    name = lambda p: str(p.relative_to(root)) if p.is_relative_to(root) else "@" + p.name  # noqa: E731
    return sorted(((name(f), f) for f in fs), key=lambda x: x[0])


def _legacy_tag(root, files, flags, n=10, *, precomputed=None):
    """exact pre-external-loader build_tag.tag rule"""
    items = _legacy_files(root, files) if precomputed is None else precomputed
    h = hashlib.sha1(" ".join(flags).encode())
    for key, f in items:
        h.update(key.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:n]


def _shipped_tags():
    out = set()
    for name in bodies():
        b = body_info(name)
        if b.get("tag"):
            out.add(b["tag"])
            out.update(b.get("floors", []))
    return sorted(out)


def _stage_outside_body(dst, body_name, *, include_floors=False, model_filename=None, body_label=None):
    """copy a shipped body's inputs into an outside directory and write its body.toml"""
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    b = body_info(body_name)
    mname = model_filename or b["model"].name
    shutil.copy2(b["model"], dst / mname)
    law_src = shipped_law(b["tag"])
    shutil.copy2(law_src, dst / law_src.name)
    L = read_law(law_src)
    if int(L["nv"]) > 64:
        exp = law_src.parent / L["source"]["expanded_xml"]
        assert exp.is_file(), exp
        shutil.copy2(exp, dst / exp.name)
    shutil.copytree(b["case"], dst / "case")
    floor_names = []
    if include_floors:
        for ft in b.get("floors", []):
            fl = shipped_law(ft)
            shutil.copy2(fl, dst / fl.name)
            floor_names.append(fl.name)
    lines = [
        f'name = "{body_label or body_name}"',
        f'model = "{mname}"',
        f'law = "{law_src.name}"',
        'case = "case"',
    ]
    if floor_names:
        arr = ", ".join(f'"{x}"' for x in floor_names)
        lines.append(f"floors = [{arr}]")
    levers = b["build"]
    build_lines = []
    for k in ("row_cf", "mus_fill", "mus_w2", "up_sweep"):
        if levers[k]:
            build_lines.append(f"{k} = true")
    if levers["mus_split"] is not None:
        ns0, kd0 = levers["mus_split"]
        build_lines.append(f"mus_split = [{ns0}, {kd0}]")
    if build_lines:
        lines += ["", "[build]"] + build_lines
    (dst / BODY_FILE).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return dst


def _run_py(code, *, cache_dir=None, ok=True, extra_env=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(ROOT))
    if cache_dir is not None:
        env["XDG_CACHE_HOME"] = str(cache_dir)
    if extra_env:
        env.update(extra_env)
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    if not ok:
        assert r.returncode != 0, r.stdout
        return r.stderr
    assert r.returncode == 0, r.stderr[-4000:]
    return r.stdout


EXT_STUB = r'''
import json
import pathlib
import torch.utils.cpp_extension as ce
calls = []
class Ext:
    def __init__(self, k):
        fl = k["extra_cuda_cflags"]
        cap = [f.split("=", 1)[1] for f in fl if f.startswith("-DD16_X14_ITERATIONS=")]
        self.cap = int(cap[0]) if cap else 6
        ft = [f.split("=", 1)[1] for f in fl if f.startswith("-DD16_X14_FIBRE_TOL=")]
        fi = [f.split("=", 1)[1] for f in fl if f.startswith("-DD16_X14_FIBRE_ITERS=")]
        self.fibre = (float(ft[0]), int(fi[0])) if ft else (0.0, 0)
        ts = [f.split("=", 1)[1] for f in fl if f.startswith("-DD16_X14_TIMESTEP=")]
        ns = [f.split("=", 1)[1] for f in fl if f.startswith("-DD16_X14_NSUB=")]
        self.sub = (float(ts[0]), int(ns[0])) if ts else None
        nc = [int(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_NC=")]
        nr = [int(f.split("=", 1)[1]) for f in fl if f.startswith("-DD16_X14_NR=")]
        self.cap_cr = (nc[0], nr[0]) if nc else (64, 255)
    def capacity(self):
        return list(self.cap_cr)
    def newton_iterations(self):
        return self.cap
    def law_iterations(self):
        return 6
    def fibre_tolerance(self):
        return self.fibre[0]
    def fibre_iterations(self):
        return self.fibre[1]
    def timestep(self):   # the binding's readbacks: X14_TIMESTEP / X14_NSUB's, else the body's x14 header's (soft14_engine_ext.cu)
        return self.sub[0] if self.sub else _x14_value("TIMESTEP", float)
    def sizes(self):
        from diffneusim.engine import engine14 as E
        s = [0] * len(E.SIZE_FIELDS)
        s[E.SIZE_FIELDS.index("nsub")] = self.sub[1] if self.sub else _x14_value("NSUB", int)
        return s
def _x14_value(k, cast):
    import re
    from diffneusim.engine import d16_body as B
    v = re.findall(r"\b" + k + r" = ([0-9.e+-]+)", pathlib.Path(B.X14).read_text())   # no braces: callers format this stub
    assert len(set(v)) == 1, (k, v)
    return cast(v[0])
ce.load = lambda **k: calls.append(k) or Ext(k)
'''


def test_shipped_build_tags_unchanged():
    """every shipped body's extension name (soft14_engine_<tag> and dn_sensor14_<tag>) equals the pre-external-loader tag rule"""
    soft = PKG / "core" / "soft"
    base_eng = ([PKG / "bindings" / "soft14_engine_ext.cu"] + sorted((soft / "gpu").glob("*.cuh")) + sorted((soft / "gpu").glob("*.h"))
                + sorted(soft.glob("*.h")) + sorted(GEN.glob("x14_*.cuh")) + sorted((soft / "x14").glob("*.h"))
                + sorted((soft / "x14adj").glob("*.h")))
    base_sens = ([PKG / "bindings" / "sensor14_ext.cu"] + sorted(GEN.glob("x14_*.cuh"))
                 + sorted((soft / "x14adj").glob("*.h")) + [PKG / "core" / "include" / "diffneusim" / "macros.h"])
    # every shipped body_<tag>.cuh is already in GEN, so the legacy file list is shared across shipped builds of each extension
    legacy_eng = _legacy_files(PKG, base_eng)
    legacy_sens = _legacy_files(PKG, base_sens)
    assert BT.tag_files(PKG, base_eng) == legacy_eng
    assert BT.tag_files(PKG, base_sens) == legacy_sens
    for tag in _shipped_tags():
        h = GEN / f"body_{tag}.cuh"
        assert h.is_file(), h
        nv = int(next(line.split()[2] for line in h.read_text().splitlines() if line.startswith("#define D16_BODY_NV ")))
        flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG", "-DD16_X14_MILLARD",
                 f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""] + (["-DD16_NV_GT64"] if nv > 64 else [])
        assert BT.tag(PKG, base_eng + [h], flags) == _legacy_tag(PKG, base_eng + [h], flags, precomputed=legacy_eng), tag
        if nv <= 64:
            sflags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG", f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""]
            assert BT.tag(PKG, base_sens + [h], sflags) == _legacy_tag(PKG, base_sens + [h], sflags, precomputed=legacy_sens), (tag, "sensor")


@pytest.mark.parametrize("body_name", ["M290C-SRC", "M356C-SRC", "M416C-SRC"])
def test_shipped_load_ext_matches_legacy_name(body_name):
    """Model.load + load_ext for each shipped kernel shape (NV 23, 37, 77) emits the exact pre-external-loader extension name and args"""
    code = EXT_STUB + f"""
import diffneusim as dn
m = dn.Model.load({body_name!r})
from diffneusim.engine import engine14 as E
E.load_ext(fmad=True, millard=(m.law == "millard"), body=E.BODY.TAG)
k = calls[-1]
sens = None
if m.nv <= 64:
    from diffneusim import sensors as S
    S.load_ext(fmad=True)
    sens = calls[-1]
print("RESULT " + json.dumps(dict(eng=k, sens=sens, tag=m.build, nv=m.nv, millard=(m.law == "millard"))))
"""
    res = json.loads(_run_py(code).split("RESULT ", 1)[1])
    tag, nv, millard = res["tag"], res["nv"], res["millard"]
    soft = PKG / "core" / "soft"
    h = GEN / f"body_{tag}.cuh"
    flags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG"] + (["-DD16_X14_MILLARD"] if millard else [])
    flags += [f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""] + (["-DD16_NV_GT64"] if nv > 64 else [])
    srcs = ([PKG / "bindings" / "soft14_engine_ext.cu"] + sorted((soft / "gpu").glob("*.cuh")) + sorted((soft / "gpu").glob("*.h"))
            + sorted(soft.glob("*.h")) + sorted(GEN.glob("x14_*.cuh")) + sorted((soft / "x14").glob("*.h"))
            + sorted((soft / "x14adj").glob("*.h")) + [h])
    assert res["eng"]["name"] == "soft14_engine_" + _legacy_tag(PKG, srcs, flags)
    assert res["eng"]["extra_cuda_cflags"] == flags
    assert res["eng"]["extra_include_paths"] == [str(PKG / "core"), str(PKG / "core" / "include")]
    if nv <= 64:
        sflags = ["-O3", "-std=c++17", "-lineinfo", "-DNDEBUG", f"""'-DD16_BODY_HEADER="soft/gpu/generated/{h.name}"'"""]
        ssrcs = ([PKG / "bindings" / "sensor14_ext.cu", h] + sorted(GEN.glob("x14_*.cuh"))
                 + sorted((soft / "x14adj").glob("*.h")) + [PKG / "core" / "include" / "diffneusim" / "macros.h"])
        assert res["sens"]["name"] == "dn_sensor14_" + _legacy_tag(PKG, ssrcs, sflags)
        assert res["sens"]["extra_include_paths"] == [str(PKG / "core"), str(PKG / "core" / "include")]


def _git_show_origin_main(relpath):
    """file text at origin/main:relpath when origin/main is available in git, else None"""
    r = subprocess.run(["git", "rev-parse", "--verify", "--quiet", "origin/main"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return subprocess.run(["git", "show", f"origin/main:{relpath}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def test_build_tag_duplicate_outside_filenames_matches_origin_main(tmp_path):
    """an existing caller with two outside files of the same basename gets the exact same tag as origin/main; extra_headers still refuses collisions"""
    a = tmp_path / "a" / "same.cu"
    b = tmp_path / "b" / "same.cu"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_bytes(b"// outside file a\n")
    b.write_bytes(b"// outside file b\n")
    flags = ["-O3", "-std=c++17"]

    got = BT.tag(PKG, [a, b], flags)
    assert got == _legacy_tag(PKG, [a, b], flags)

    origin_src = _git_show_origin_main("diffneusim/engine/build_tag.py")
    if origin_src is not None:
        ns = {}
        exec(compile(origin_src, "origin/main:diffneusim/engine/build_tag.py", "exec"), ns)
        assert got == ns["tag"](PKG, [a, b], flags)

    # Both files' bytes enter the hash
    a.write_bytes(b"// outside file a changed\n")
    assert BT.tag(PKG, [a, b], flags) != got
    a.write_bytes(b"// outside file a\n")
    b.write_bytes(b"// outside file b changed\n")
    assert BT.tag(PKG, [a, b], flags) != got

    # The collision assert still guards explicit extra_headers (the outside-body path)
    with pytest.raises(AssertionError, match="colliding file keys"):
        BT.tag(PKG, [PKG / "bindings" / "soft14_engine_ext.cu"], flags, extra_headers=[a, b])


def test_shipped_d16_body_model_matches_origin_main():
    """for every shipped build tag (including shared a944653edd64_mmfloor_rampsb3l_n6t12), d16_body.MODEL equals origin/main's"""
    import re
    tags = _shipped_tags()
    assert "a944653edd64_mmfloor_rampsb3l_n6t12" in tags and "019e20820f86_mmfloor" in tags
    origin_src = _git_show_origin_main("diffneusim/engine/d16_body.py")
    for tag in tags:
        out = _run_py(f"""
import json
from diffneusim import options
options.set(D16_BODY={tag!r})
from diffneusim.engine import d16_body as B
print("RESULT " + json.dumps(dict(model=str(B.MODEL), law=str(B.LAW), external=B.EXTERNAL)))
""")
        got = json.loads(out.split("RESULT ", 1)[1])
        assert got["external"] is False, (tag, got)
        hdr_m = re.search(r"^// model: (\S+)$", (GEN / f"body_{tag}.cuh").read_text(), re.M)
        assert hdr_m is not None, tag
        want_model = str(PKG / "models" / hdr_m.group(1))
        assert got["model"] == want_model, (tag, got["model"], want_model)
        if tag == "a944653edd64_mmfloor_rampsb3l_n6t12":
            assert got["model"] == str(body_info("G356-SRC")["model"]), got["model"]
        if tag == "019e20820f86_mmfloor":
            assert got["model"].endswith("axfixlegs01.dnmodel"), got["model"]
        if origin_src is not None:
            orig_out = _run_py(f"""
import json
from diffneusim import options
options.set(D16_BODY={tag!r})
ns = {{}}
exec(compile({origin_src!r}, "origin/main:diffneusim/engine/d16_body.py", "exec"), ns)
print("RESULT " + json.dumps(dict(model=str(ns["MODEL"]), law=str(ns["LAW"]))))
""")
            orig = json.loads(orig_out.split("RESULT ", 1)[1])
            assert (got["model"], got["law"]) == (orig["model"], orig["law"]), (tag, got, orig)


def test_outside_d16_body_model_comes_from_build_description(tmp_path):
    """for an outside body, d16_body.MODEL comes from body.toml, never from the cached header's // model: comment"""
    ext_dir = _stage_outside_body(tmp_path / "ext_g290", "G290", model_filename="custom_model.dnmodel", body_label="EXT-G290")
    cache = tmp_path / "cache"
    out = _run_py(f"""
import json, diffneusim as dn
m = dn.Model.load({str(ext_dir)!r})
from diffneusim.engine import d16_body as B
print("RESULT " + json.dumps(dict(b_model=str(B.MODEL), m_path=str(m.model_path), header=str(B.HEADER), external=B.EXTERNAL)))
""", cache_dir=cache)
    res = json.loads(out.split("RESULT ", 1)[1])
    want_m = str((ext_dir / "custom_model.dnmodel").resolve())
    assert (res["b_model"], res["m_path"], res["external"]) == (want_m, want_m, True), res

    # Mutate // model: comment in cached header and reload: MODEL still comes from body.toml
    hp = pathlib.Path(res["header"])
    hp.write_bytes(hp.read_bytes().replace(b"// model: custom_model.dnmodel", b"// model: nonexistent_comment.dnmodel"))
    out2 = _run_py(f"""
import json, diffneusim as dn
m = dn.Model.load({str(ext_dir)!r})
from diffneusim.engine import d16_body as B
print("RESULT " + json.dumps(dict(b_model=str(B.MODEL), m_path=str(m.model_path))))
""", cache_dir=cache)
    res2 = json.loads(out2.split("RESULT ", 1)[1])
    assert (res2["b_model"], res2["m_path"]) == (want_m, want_m), res2


def _pkg_snapshot():
    """snapshot every non-pycache file under diffneusim/ so any write into the package tree (tracked or ignored) is caught"""
    out = {}
    for p in PKG.rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            st = p.stat()
            out[str(p.relative_to(PKG))] = (st.st_size, st.st_mtime_ns)
    return out


def _git_status_pkg():
    """git status --porcelain -- diffneusim when ROOT is a valid git worktree, else None"""
    r = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    return subprocess.run(["git", "status", "--porcelain", "--", "diffneusim"], cwd=ROOT, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("body_name", ["M290C-SRC", "M356C-SRC", "M416C-SRC"])
def test_outside_body_round_trip(tmp_path, body_name):
    """copy a shipped body's inputs outside the package, load it, compare generated headers and build-tag inputs, and assert zero writes to package"""
    ext_dir = _stage_outside_body(tmp_path / f"ext_{body_name}", body_name, body_label=f"OUT-{body_name}")
    cache = tmp_path / "cache"
    gen_before = {p.name: p.read_bytes() for p in GEN.iterdir()}
    pkg_before = _pkg_snapshot()
    git_before = _git_status_pkg()

    probe = EXT_STUB + """
import diffneusim as dn
m = dn.Model.load({target!r})
from diffneusim.engine import build_tag as BT, d16_body as B, engine14 as E
captured = []
_orig = E.BT.tag
def _wrap(root, files, flags, n=10, extra_headers=(), include_dirs=()):
    tf = BT.tag_files(root, files, extra_headers=extra_headers, include_dirs=include_dirs)
    captured.append(dict(
        flags=list(flags),
        keys=[k for k, _ in tf],
        paths=[str(p) for _, p in tf],
        extra_headers=[str(p) for p in extra_headers],
        include_dirs=[str(d) for d in include_dirs],
    ))
    return _orig(root, files, flags, n=n, extra_headers=extra_headers, include_dirs=include_dirs)
E.BT.tag = _wrap
E.load_ext(fmad=True, millard=(m.law == "millard"), body=B.TAG)
eng_call = calls[-1]
eng_tag_in = captured[-1]
sens_call = None
if m.nv <= 64:
    from diffneusim import sensors as S
    S.load_ext(fmad=True)
    sens_call = calls[-1]
print("RESULT " + json.dumps(dict(
    body=m.body,
    build=m.build,
    dims=[m.nq, m.nv, m.nmus],
    body_dir=None if m.body_dir is None else str(m.body_dir),
    external=B.EXTERNAL,
    header_root=None if B.HEADER_ROOT is None else str(B.HEADER_ROOT),
    headers=[str(p) for p in B.HEADERS],
    eng_call=eng_call,
    eng_tag_in=eng_tag_in,
    sens_call=sens_call,
)))
"""
    ship = json.loads(_run_py(probe.format(target=body_name), cache_dir=cache).split("RESULT ", 1)[1])
    ext = json.loads(_run_py(probe.format(target=str(ext_dir)), cache_dir=cache).split("RESULT ", 1)[1])

    # 1. Zero files written into the package tree
    gen_after = {p.name: p.read_bytes() for p in GEN.iterdir()}
    assert gen_after == gen_before, "package core/soft/gpu/generated/ changed"
    assert _pkg_snapshot() == pkg_before, "package tree changed"
    if git_before is not None:
        git_after = _git_status_pkg()
        assert git_after == git_before, f"package tree changed:\n{git_after}"

    # 2. Cached headers live inside XDG_CACHE_HOME, never inside ROOT
    assert ext["external"] is True and ext["dims"] == ship["dims"] and ext["build"] == ship["build"]
    assert ext["body_dir"] == str(ext_dir.resolve())
    hroot = pathlib.Path(ext["header_root"]).resolve()
    assert hroot.is_relative_to(cache.resolve()) and not hroot.is_relative_to(ROOT.resolve())
    ext_hdrs = {pathlib.Path(p).name: pathlib.Path(p) for p in ext["headers"]}
    ship_hdrs = {pathlib.Path(p).name: pathlib.Path(p) for p in ship["headers"]}
    assert set(ext_hdrs) == set(ship_hdrs)
    for name, ep in ext_hdrs.items():
        assert ep.is_relative_to(hroot)
        if name.startswith(("x14_soft_", "split_")):
            assert ep.read_bytes() == ship_hdrs[name].read_bytes(), f"{name} bytes differ from shipped"
        else:
            # body_<tag>.cuh: every line except provenance comment lines 2-3 (case.bin md5 / historical model note) is byte-for-byte identical
            el, sl = ep.read_text().splitlines(), ship_hdrs[name].read_text().splitlines()
            assert len(el) == len(sl), (name, len(el), len(sl))
            diffs = [i for i in range(len(el)) if el[i] != sl[i]]
            assert set(diffs) <= {1, 2}, f"{name}: unexpected diffs on lines {diffs}"

    # 3. Build tag inputs match shipped (flags identical; non-generated engine files identical; this body's headers at cache paths)
    assert ext["eng_call"]["extra_cuda_cflags"] == ship["eng_call"]["extra_cuda_cflags"]
    assert ext["eng_tag_in"]["flags"] == ship["eng_tag_in"]["flags"]
    assert ext["eng_call"]["extra_include_paths"] == [str(hroot), str(PKG / "core"), str(PKG / "core" / "include")]
    assert [pathlib.Path(p).resolve() for p in ext["eng_tag_in"]["extra_headers"]] == [pathlib.Path(p).resolve() for p in ext["headers"]]
    assert [pathlib.Path(d).resolve() for d in ext["eng_tag_in"]["include_dirs"]] == [hroot]

    is_shipped_gen = lambda k: k.replace("\\", "/").startswith("core/soft/gpu/generated/")  # noqa: E731
    ship_non_gen = [k for k in ship["eng_tag_in"]["keys"] if not is_shipped_gen(k)]
    ext_non_gen = [k for k in ext["eng_tag_in"]["keys"] if not k.startswith("@") and not is_shipped_gen(k)]
    assert ext_non_gen == ship_non_gen
    ext_at_names = sorted(k[1:] for k in ext["eng_tag_in"]["keys"] if k.startswith("@"))
    assert ext_at_names == sorted(ship_hdrs)
    if ext["dims"][1] <= 64:
        assert ext["sens_call"]["extra_cuda_cflags"] == ship["sens_call"]["extra_cuda_cflags"]
        assert ext["sens_call"]["extra_include_paths"] == [str(hroot), str(PKG / "core"), str(PKG / "core" / "include")]

    # 4. A 1-byte edit to any cached outside header changes the build tag immediately
    soft = PKG / "core" / "soft"
    srcs = ([PKG / "bindings" / "soft14_engine_ext.cu"] + sorted((soft / "gpu").glob("*.cuh")) + sorted((soft / "gpu").glob("*.h"))
            + sorted(soft.glob("*.h")) + sorted((soft / "x14").glob("*.h")) + sorted((soft / "x14adj").glob("*.h")))
    base_hdrs = [pathlib.Path(p) for p in ext["headers"]]
    base_tag = BT.tag(PKG, srcs, ext["eng_tag_in"]["flags"], extra_headers=base_hdrs, include_dirs=(hroot,))
    assert ext["eng_call"]["name"] == f"soft14_engine_{base_tag}"
    mut_root = tmp_path / f"mut_{body_name}"
    shutil.copytree(hroot, mut_root)
    mut_hdrs = [mut_root / p.relative_to(hroot) for p in base_hdrs]
    assert BT.tag(PKG, srcs, ext["eng_tag_in"]["flags"], extra_headers=mut_hdrs, include_dirs=(mut_root,)) == base_tag
    for hp in mut_hdrs:
        orig = hp.read_bytes()
        hp.write_bytes(orig + b"// touch\n")
        mutated = BT.tag(PKG, srcs, ext["eng_tag_in"]["flags"], extra_headers=mut_hdrs, include_dirs=(mut_root,))
        hp.write_bytes(orig)
        assert mutated != base_tag, f"editing {hp.name} did not change the build tag"


def test_outside_body_options_floors_and_refusals(tmp_path):
    """outside body .dnmodel copies, floor selection, process isolation, and fail-fast refusals"""
    ext_dir = _stage_outside_body(tmp_path / "ext_m290", "M290C-SRC", include_floors=True, body_label="EXT-M290")
    cache = tmp_path / "cache"
    spec = read_body_dir(ext_dir)
    assert spec["name"] == "EXT-M290" and len(spec["floors"]) == 3
    assert body_path(ext_dir) == spec["model"]
    assert resolve_body(ext_dir) == ("EXT-M290", spec["model"])
    assert resolve_body(spec["model"]) == ("EXT-M290", spec["model"])

    # Sibling .dnmodel copy with option block (iterations + floor) resolves and loads that floor's law
    d = read_model(spec["model"])
    d["option"] = {"iterations": 12, "floor": "rhlsdef_n6t12"}
    opt_copy = ext_dir / "opt_floor.dnmodel"
    opt_copy.write_bytes(json.dumps(d).encode("utf-8"))
    assert resolve_body(opt_copy) == ("EXT-M290", opt_copy)
    out = _run_py(f"""
import json, diffneusim as dn
m = dn.Model.load({str(opt_copy)!r})
print("RESULT " + json.dumps(dict(build=m.build, floor=m.floor, iterations=m.iterations, law=m.law_path.name, body=m.body)))
""", cache_dir=cache)
    res = json.loads(out.split("RESULT ", 1)[1])
    assert res["build"] == "8989b60e4486_mmfloor_rhlsdef_n6t12"
    assert res["floor"] == "rhlsdef_n6t12" and res["iterations"] == 12 and res["body"] == "EXT-M290"
    assert "rhlsdef_n6t12" in res["law"]

    # Sibling .dnmodel whose skeleton differs is refused
    d_bad = read_model(spec["model"])
    d_bad["bodies"][1]["mass"] = 1.0
    bad_copy = ext_dir / "bad_skel.dnmodel"
    bad_copy.write_bytes(json.dumps(d_bad).encode("utf-8"))
    with pytest.raises(AssertionError, match="differs only in its"):
        resolve_body_spec(bad_copy)

    # Malformed body.toml and bad [build] levers are refused fail-fast
    bad_dir = tmp_path / "bad_toml"
    bad_dir.mkdir()
    (bad_dir / BODY_FILE).write_bytes(b'model = "a.dnmodel"\nlaw = "a.json"\ncase = "c"\nextra = 1\n')
    with pytest.raises(AssertionError, match="unknown key"):
        read_body_dir(bad_dir)
    with pytest.raises(AssertionError, match="unknown build lever"):
        parse_build({"nope": True})
    with pytest.raises(AssertionError, match="mus_fill and mus_w2 go with mus_split"):
        parse_build({"mus_fill": True})
    with pytest.raises(AssertionError, match="two positive integers"):
        parse_build({"mus_split": [10, 0]})

    # Mixing shipped and outside body (even with the same build tag) in one process is refused
    err = _run_py(f"""
import diffneusim as dn
dn.Model.load("M290C-SRC")
dn.Model.load({str(ext_dir)!r})
""", cache_dir=cache, ok=False)
    assert "D16_BODY_DIR" in err, err[-2000:]

    err = _run_py(f"""
import diffneusim as dn
dn.Model.load({str(ext_dir)!r})
dn.Model.load("M290C-SRC")
""", cache_dir=cache, ok=False)
    assert "D16_BODY_DIR" in err, err[-2000:]

    # D16_BODY_DIR set in environment is refused
    err = _run_py('import diffneusim as dn; dn.Model.load("M290C-SRC")',
                  cache_dir=cache, ok=False, extra_env={"D16_BODY_DIR": str(ext_dir)})
    assert "D16_BODY_DIR" in err and "never reads" in err, err[-2000:]

    # XDG_CACHE_HOME inside the package tree is refused (never write headers into package)
    err = _run_py(f"""
from diffneusim.engine import gen_body
gen_body.ensure_headers({str(spec['law'])!r}, {str(spec['case'])!r}, {str(spec['model'])!r})
""", cache_dir=PKG, ok=False)
    assert "refusing to write generated body headers into the package tree" in err, err[-2000:]


def test_live14_outside_body(tmp_path, monkeypatch):
    """LiveSim14 accepts outside body directories and .dnmodel files inside them, caches headers, and passes header_root/headers to cpu_lib.build"""
    ext_dir = _stage_outside_body(tmp_path / "live_m290", "M290C-SRC", include_floors=True, body_label="LIVE-M290")
    spec = read_body_dir(ext_dir)
    assert LiveSim14.accepts(ext_dir)
    assert LiveSim14.accepts(spec["model"])
    assert LiveSim14.available(ext_dir) == (shutil.which(os.environ.get("CXX", "c++")) is not None)
    assert not LiveSim14.accepts(body_path("UNITREE-G1"))
    assert not LiveSim14.accepts(None)
    standalone = tmp_path / "standalone.dnmodel"
    d = read_model(spec["model"])
    d["bodies"][1]["mass"] = 1.0
    standalone.write_bytes(json.dumps(d).encode("utf-8"))
    assert not LiveSim14.accepts(standalone)

    # Verify LiveSim14.__init__ generates cached headers (never into package) and passes header_root/headers to cpu_lib.build
    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    gen_before = {p.name: p.read_bytes() for p in GEN.iterdir()}

    from diffneusim.engine import cpu_lib, x14cpu
    from diffneusim.viz.dnrec_io import muscle_l_opts
    import numpy as np

    build_calls = []

    def fake_build(tag, flags=(), no_varinit=False, header_root=None, headers=()):
        build_calls.append(dict(tag=tag, flags=list(flags), no_varinit=no_varinit, header_root=header_root, headers=tuple(headers)))
        return cache / f"libx14cpu_{tag}.so"

    class FakeX14Cpu:
        def __init__(self, lib, case, prec):
            self.ft = np.float64 if prec else np.float32
            self.nq, self.nv, self.nm, self.prec, self.millard = 26, 23, 290, prec, True
            self.keep = [None, np.asarray(muscle_l_opts(jm), np.float64)]

        def timestep(self):
            return 0.002

        law_timestep = timestep

        def equil(self, q, seed, a, outer=8, dt=None):
            return seed.copy()

        def law_timestep(self):
            return float(json.loads(pathlib.Path(spec["laws"][spec["tag"]]).read_text())["opt"]["timestep"])

        timestep = law_timestep

    jm = read_model(spec["model"])
    monkeypatch.setattr(cpu_lib, "build", fake_build)
    monkeypatch.setattr(x14cpu, "X14Cpu", FakeX14Cpu)

    q0 = np.zeros(26, np.float64)
    q0[3] = q0[10] = q0[18] = 1.0
    sim = LiveSim14(spec["model"], jm, q0)
    assert sim.label.startswith("D16 engine on the CPU") and "LIVE-M290" in sim.label
    assert len(build_calls) == 1
    bc = build_calls[0]
    assert bc["tag"] == spec["tag"] and bc["flags"] == ["-DD16_X14_MILLARD"]
    assert bc["header_root"] is not None and pathlib.Path(bc["header_root"]).is_relative_to(cache.resolve())
    assert {p.name for p in bc["headers"]} == {f"body_{spec['tag']}.cuh", f"x14_soft_{spec['tag']}.cuh"}
    assert {p.name: p.read_bytes() for p in GEN.iterdir()} == gen_before

    # Verify cpu_lib's tag inputs for an outside body include the cached headers and react to a 1-byte header change
    ce = PKG / "core" / "cpu_engine"
    csrc = [ce / "x14_cpu.cpp", ce / "fiber" / "cuda_runtime.h", ce / "build.sh"]
    t0 = BT.tag(PKG, csrc, [bc["tag"]] + bc["flags"], extra_headers=bc["headers"], include_dirs=(bc["header_root"],))
    mut_root = tmp_path / "live_mut"
    shutil.copytree(bc["header_root"], mut_root)
    mut_hdrs = [mut_root / p.relative_to(bc["header_root"]) for p in bc["headers"]]
    bh = mut_root / "soft" / "gpu" / "generated" / f"body_{bc['tag']}.cuh"
    bh.write_bytes(bh.read_bytes() + b"// touch\n")
    t1 = BT.tag(PKG, csrc, [bc["tag"]] + bc["flags"], extra_headers=mut_hdrs, include_dirs=(mut_root,))
    assert t1 != t0
