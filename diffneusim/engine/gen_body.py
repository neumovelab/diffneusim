"""A muscle body's build header: core/soft/gpu/generated/body_<tag>.cuh, the D16_BODY_ values core/soft/gpu/body14.cuh documents, for a
build with -DD16_BODY_HEADER. Nothing in it is typed by hand: the rigid sizes and the balls come from the body's generated x14 header
(gen14.py), the muscle sizes from its case (case.json + case.bin, diffneusim.model.read_case), the tape's values from core/soft/tape.h
itself, compiled with the host C++ compiler (CXX, default c++) and run here. A build then asserts them against the same sources. Every
shipped body header was written by this generator (tests/test_generated_headers.py regenerates each and compares bytes).

The header's first comment lines record its provenance: the case.bin's md5 (first 8 hex digits) and the model file. By default they are
the case and the model given; case_md5 and model_note set them explicitly (the test passes the values recorded in the shipped headers).

The levers a build may set (each a phase B body's unless noted):
  mus_split (NS0, KD0)  the muscle stage as two classes, narrow (at most NS0 sites and KD0 row entries) and wide (the rest, at the body's
                        NS / MKD): D16_BODY_MUS_SPLIT and each class's muscle count, widths and slot count (the bindings derive the same
                        classes at init, core/soft/gpu/k_mus_host.cuh, and check them against these)
  mus_fill              with mus_split: the narrow remainder past whole rounds of 32 joins the wide round when it has the lanes
                        (D16_BODY_MC_FILL; core/soft/gpu/mus_classes.h mus_class_vec)
  mus_w2                with mus_split: the narrow class at two warps per world (D16_BODY_MUS_W2)
  row_cf                (any body) the moment-arm row's group sums in closed form (D16_BODY_ROW_CF): every joint entry's site mask must be
                        a prefix or a suffix of its muscle's sites (core/soft/gpu/mus_row_cf.h), checked here on the case
  (any body, from its case, not a lever) D16_BODY_MSITE_RANGE when a moving site carries its fitted interval (site_moving 2),
                        D16_BODY_PATH_PIECES when a muscle's path is another one on each side of a coordinate's value (case_tables.PIECES)
  up_sweep              UP as one fused level sweep (D16_BODY_UP_SWEEP, core/soft/x14adj/sweep14.h): each body's children as generated
                        tables in the x14 namespace (constexpr kKidB14 for the host, __device__ const gKidB14 for the device), checked
                        here: NB <= 127, at most 8 children, a child one level below its parent, level 0 the root
  python -m diffneusim.engine.gen_body --x14 x14_soft_<tag> --case CASE_DIR --model MODEL.dnmodel [--mus-split NS0 KD0] [--mus-fill]
      [--mus-w2] [--row-cf] [--up-sweep] [--case-md5 HEX8] [--model-note NAME] [--gen DIR] [--out DIR]
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

from diffneusim._paths import ROOT
from diffneusim.engine.case_tables import act_law, msite_range, npath, path_pieces, path_poly, path_poly_dims
from diffneusim.model.case import read_case

GEN = ROOT / "core" / "soft" / "gpu" / "generated"
TAPE_MAIN = """#include <cstdio>
#include "soft/tape.h"
int main() {
  const js::soft::TapeLayout t = js::soft::tape_layout(%d, %d, 64, 255, %d, %d, false);
  const js::soft::TapeCtlLayout c = js::soft::tape_ctl_layout(%d);
  std::printf("%%d %%d %%d %%d %%d\\n", t.words, t.LH, t.pose, t.mus, c.words);
}
"""
# a phase B body (NV > 64): the record's layout with the limit count and the factors' split words, built under D16_NV_GT64 as the bindings are
TAPE_MAIN_B = TAPE_MAIN.replace("%d, false);", "%d, false, %d, %d);")


def read_x14(text):
    """the sizes and the balls of a generated x14 header"""
    def scalar(k):
        m = re.findall(rf"\b{k} = (\d+)\b", text)
        assert len(m) >= 1 and len(set(m)) == 1, f"{k}: {m}"
        return int(m[0])

    def arr(k):
        m = re.search(rf"constexpr int {k}\[(\d+)\] = \{{([^}}]*)\}};", text)
        assert m is not None, k
        v = [int(x) for x in m.group(2).split(",")]
        assert len(v) == int(m.group(1)), k
        return v

    s = {k: scalar(k) for k in ("NB", "NQ", "NV", "NTRI", "NROM", "NPR", "NLIM")}
    s["qadr"], s["dadr"] = arr("kRomQadr"), arr("kRomDadr")
    s["ball_tables"] = bool(re.search(r"^#define D16_BODY_BALLS\b", text, re.M))
    if s["ball_tables"]:
        s["NBALL"] = scalar("NBALL")
        s["ball_q"], s["ball_d"], s["rom_body"] = arr("kBallQ"), arr("kBallD"), arr("kRomBody")
    return s


def up_sweep_tables(text, ns):
    """up_sweep: each body's children (c >= 2 with kParent[c] = b) in body order, 4 signed bytes to a word, -1 bytes past the last, two
    words (at most 8); with the checks on the tree and its levels"""
    def arr(k):
        m = re.search(rf"constexpr int {k}\[(\d+)\] = \{{([^}}]*)\}};", text)
        assert m is not None, k
        v = [int(t) for t in m.group(2).split(",")]
        assert len(v) == int(m.group(1)), k
        return v

    par, loff, lbody = arr("kParent"), arr("kLevOff"), arr("kLevBody")
    nb = len(par)
    assert nb <= 127, f"a child is one signed byte: NB {nb}"
    assert par[0] == -1 and par[1] == 0 and all(0 <= par[c] < c for c in range(1, nb)), "kParent: a parent precedes its child"
    lev = [-1] * nb
    for lv in range(len(loff) - 1):
        for i in range(loff[lv], loff[lv + 1]):
            lev[lbody[i]] = lv
    assert loff[0] == 0 and loff[-1] == nb - 1 and sorted(lbody) == list(range(1, nb)), "the levels hold bodies 1 .. NB - 1 once each"
    assert loff[1] - loff[0] == 1 and lbody[0] == 1, "level 0 holds only the root"
    assert all(lev[c] == lev[par[c]] + 1 for c in range(2, nb)), "a child is one level below its parent"
    assert max(loff[i + 1] - loff[i] for i in range(len(loff) - 1)) <= 32, "a level's bodies fit one warp's lanes"
    kids = [[c for c in range(2, nb) if par[c] == b] for b in range(nb)]
    assert max(len(k) for k in kids) <= 8, "at most 8 children per body (two words)"

    def word(ks):
        u = 0
        for j in range(4):
            u |= ((ks[j] if j < len(ks) else 0xFF) & 0xFF) << (8 * j)
        return u - (1 << 32) if u >= 1 << 31 else u

    rows = ", ".join(f"{{{word(k[:4])}, {word(k[4:])}}}" for k in kids)
    return [f"namespace d16::{ns} {{",
            "// body b's children in body order, 4 signed bytes to a word, -1 bytes past the last (scan14.h's t14_dj reads them)",
            f"constexpr int kKidB14[{nb}][2] = {{{rows}}};",
            f"__device__ const int gKidB14[{nb}][2] = {{{rows}}};",
            "}"]


def tape_values(nq, nv, npose, nm, nlim=None, mwords=None, cxx=None):
    """the record's words, L_H, POSE, MUS and the control record's words, from tape.h itself (compiled with the host C++ compiler and run);
    a phase B body passes its limit count and split words"""
    cxx = cxx or os.environ.get("CXX", "c++")
    assert shutil.which(cxx) is not None, f"the body header's tape values come from core/soft/tape.h, compiled here: no C++ compiler {cxx!r} (set CXX)"
    b = mwords is not None
    assert b == (nv > 64) and (not b or nlim is not None), "a phase B body (NV > 64) and only it names nlim and the split words"
    with tempfile.TemporaryDirectory() as td:
        src, exe = pathlib.Path(td) / "t.cpp", pathlib.Path(td) / "t"
        src.write_bytes((TAPE_MAIN_B % (nq, nv, npose, nm, nlim, mwords, nm) if b else TAPE_MAIN % (nq, nv, npose, nm, nm)).encode())
        subprocess.run([cxx, "-std=c++17", *(["-DD16_NV_GT64"] if b else []), "-I", str(ROOT / "core"), "-I", str(ROOT / "core" / "include"),
                        str(src), "-o", str(exe)], check=True)
        return [int(x) for x in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.split()]


def code_of(mask, n):
    """row_cf: (k, sigma) of a contiguous non-empty non-full prefix or suffix mask over n sites (suffix [a, n): k = a - 1, sigma +1;
    prefix [0, b): k = b - 1, sigma -1); None otherwise"""
    bits = [(mask >> j) & 1 for j in range(n)]
    if any((mask >> j) & 1 for j in range(n, 32)):
        return None
    on = [j for j in range(n) if bits[j]]
    if not on or len(on) == n or on != list(range(on[0], on[-1] + 1)):
        return None
    a, b = on[0], on[-1] + 1
    if b == n:
        return (a - 1, 1)
    if a == 0:
        return (b - 1, -1)
    return None


def fill(C, wide):
    """mus_fill: the narrow muscles past the narrow class's whole rounds of 32, the last ones in perm order, join the wide class when its
    round has the lanes for them (core/soft/gpu/mus_classes.h mus_class_vec)"""
    w = wide.copy()
    n0 = int((~w).sum())
    rem = n0 % 32
    if rem == 0 or int(w.sum()) + rem > 32 or n0 == rem:
        return w
    last = [int(m) for m in C["perm"] if not w[m]][-rem:]
    w[last] = True
    return w


def _slots_of(C, m):
    """the case's slots muscle m's sites and joint entries reach, with their ancestors"""
    S, so, jo, par = set(), C["site_off"], C["jent_off"], C["slot_parent"]
    for s in list(C["site_body"][so[m]:so[m + 1]]) + list(C["jent_body"][jo[m]:jo[m + 1]]):
        s = int(s)
        while s > 0 and s not in S:
            S.add(s)
            s = int(par[s])
    return S


def class_sizes(C, mask):
    """one muscle class's sizes the header records: its muscles (in the case's perm order), its slot count (the slots its muscles reach
    with their ancestors, and the identity slot 0), and its widest muscle's sites and row entries; the bindings build the class's tables"""
    perm = [int(m) for m in C["perm"] if mask[m]]
    slots = set().union(*[_slots_of(C, m) for m in perm]) | {0}
    return dict(nm=len(perm), nslot=len(slots), ns_max=int(np.diff(C["site_off"])[perm].max()), kd_max=int(np.diff(C["row_off"])[perm].max()))


def body_header(x14, case, model, *, mus_split=None, mus_fill=False, mus_w2=False, row_cf=False, up_sweep=False, case_md5=None,
                model_note=None, gen_dir=GEN, out_dir=GEN, cxx=None):
    """write body_<tag>.cuh for the x14 header stem x14 (x14_soft_<tag>, read from gen_dir with its split header), the case directory case
    and the model file model (a .dnmodel path or filename under models/); returns (its path, the D16_BODY_ values)"""
    mp = pathlib.Path(model)
    if not mp.is_file():
        mp = ROOT / "models" / model
    assert mp.is_file(), model
    assert x14.startswith("x14_soft_"), x14
    assert not ((mus_fill or mus_w2) and not mus_split), "mus_fill and mus_w2 go with mus_split"
    gen_dir, out_dir, case = pathlib.Path(gen_dir), pathlib.Path(out_dir), pathlib.Path(case)
    text = (gen_dir / f"{x14}.cuh").read_text()
    x = read_x14(text)
    C = read_case(case)
    d = [int(v) for v in C["dims"]]
    assert (d[0], d[1]) == (x["NQ"], x["NV"]), f"the case's nq, nv {d[:2]} are not the law's ({x['NQ']}, {x['NV']})"
    if x["ball_tables"]:
        assert 0 <= x["NBALL"] <= 31 and 0 <= x["NROM"] <= 31 and x["NROM"] <= x["NBALL"], (x["NBALL"], x["NROM"])
        assert len(x["ball_q"]) == max(1, x["NBALL"]) and len(x["ball_d"]) == max(1, x["NBALL"])
        assert len(x["qadr"]) == max(1, x["NROM"]) and len(x["dadr"]) == max(1, x["NROM"]) and len(x["rom_body"]) == max(1, x["NROM"])
    else:
        assert x["NROM"] == 2 and len(x["qadr"]) == 2 and len(x["dadr"]) == 2, "the binding's two balls"
    assert x["NTRI"] == x["NV"] * (x["NV"] + 1) // 2
    nm, kd, ns, nslot = d[2], d[7], d[8], d[4]
    tag = x14[len("x14_soft_"):]
    mwords = None
    if x["NV"] > 64:   # a phase B record's factors are the body's split storage (its generated split header, gen_split.py)
        m = re.findall(r"\bWORDS = (\d+)\b", (gen_dir / f"split_{tag}.cuh").read_text())
        assert len(set(m)) == 1, m
        mwords = int(m[0])
    words, lh, pose, mus, ctl = tape_values(x["NQ"], x["NV"], x["NB"], nm, x["NLIM"] if mwords else None, mwords, cxx)
    if x["ball_tables"]:
        v = dict(NQ=x["NQ"], NV=x["NV"], NM=nm, NS=ns, MKD=kd, NSLOT=nslot, NPOSE=x["NB"], NBALL=x["NBALL"],
                 NPR=x["NPR"], NTRI=x["NTRI"], NTRI4=(x["NTRI"] + 3) // 4 * 4, TAPE_WORDS=words, TAPE_LH=lh, TAPE_POSE=pose, TAPE_MUS=mus, CTL_WORDS=ctl)
    else:
        v = dict(NQ=x["NQ"], NV=x["NV"], NM=nm, NS=ns, MKD=kd, NSLOT=nslot, NPOSE=x["NB"], NBALL=2, BQ0=x["qadr"][0], BQ1=x["qadr"][1], BD0=x["dadr"][0],
                 BD1=x["dadr"][1], NPR=x["NPR"], NTRI=x["NTRI"], NTRI4=(x["NTRI"] + 3) // 4 * 4, TAPE_WORDS=words, TAPE_LH=lh, TAPE_POSE=pose, TAPE_MUS=mus, CTL_WORDS=ctl)
    if case_md5 is None:
        case_md5 = hashlib.md5((case / "case.bin").read_bytes()).hexdigest()[:8]
    assert re.fullmatch(r"[0-9a-f]{8}", case_md5), case_md5
    lines = ["#pragma once", f"// Generated from {x14}.cuh and the case with case.bin md5 {case_md5}. Do not edit.", f"// model: {model_note or mp.name}"]
    if x["NV"] <= 32:
        lines += ["#ifndef D16_NV_LE32", "#define D16_NV_LE32", "#endif"]
    if x["ball_tables"]:
        lines += ["#ifndef D16_BODY_BALLS", "#define D16_BODY_BALLS", "#endif"]
    lines += [f'#include "soft/gpu/generated/{x14}.cuh"', f"#define D16_X14_NS d16::{x14}"] + [f"#define D16_BODY_{k} {val}" for k, val in v.items()]
    guard = ["#if defined(D16_KMUS_INCLUDED)", '#error "this body header comes before k_mus.cuh (its body macros select k_mus.cuh\'s code)"', "#endif"]
    if mus_split or row_cf:
        lines += guard
    if msite_range(C):   # a moving site with its fitted interval (core/soft/muscle.h msite_hold); a case without one gets no line
        lines += guard if not (mus_split or row_cf) else []
        lines += ["#define D16_BODY_MSITE_RANGE 1"]
    if path_poly(C):   # a muscle whose length is a polynomial (core/soft/muscle.h section 2p), with the case's widest one's widths
        lines += guard if not (mus_split or row_cf or msite_range(C)) else []
        pnv, pdeg = path_poly_dims(C)
        lines += ["#define D16_BODY_PATH_POLY 1", f"#define D16_BODY_PATH_POLY_NV {pnv}", f"#define D16_BODY_PATH_POLY_DEG {pdeg}"]
    if act_law(C):   # the activation's two numbers per muscle (core/soft/muscle.h act_min, act_vrest)
        assert not mus_split, "a muscle-split body's classes do not carry act_min and act_vrest yet"
        lines += guard if not (row_cf or msite_range(C) or path_poly(C)) else []
        lines += ["#define D16_BODY_ACT_LAW 1"]
    if path_pieces(C):   # a muscle with a path of its own on each side of a coordinate's value (core/soft/muscle.h section 2v)
        assert not mus_split, "a muscle-split body's classes do not carry paths in pieces yet"
        lines += guard if not (row_cf or msite_range(C) or path_poly(C) or act_law(C)) else []
        lines += ["#define D16_BODY_PATH_PIECES 1"]
    if row_cf:
        so_, jo_, jm_ = C["site_off"], C["jent_off"], C["jent_mask"]
        bad = [(m, e) for m in range(npath(C)) for e in range(jo_[m], jo_[m + 1]) if code_of(int(jm_[e]), int(so_[m + 1] - so_[m])) is None]
        assert not bad, f"row_cf: {len(bad)} entry masks are not a prefix or suffix of their muscle's sites, e.g. {bad[:3]}"
        lines += ["#define D16_BODY_ROW_CF 1"]
    if mus_split:
        assert x["NV"] > 64, "the muscle split is a phase B body's (D16_NV_GT64)"
        ns0, kd0 = mus_split
        wide = (np.diff(C["site_off"]) > ns0) | (np.diff(C["row_off"]) > kd0)
        if mus_fill:
            wide = fill(C, wide)
        N, W = class_sizes(C, ~wide), class_sizes(C, wide)
        assert N["ns_max"] <= ns0 and N["kd_max"] <= kd0 and W["ns_max"] <= ns and W["kd_max"] <= kd and N["nm"] + W["nm"] == nm and W["nm"] > 0
        lines += ["#if !defined(D16_NV_GT64)", '#error "a muscle-split body is a phase B body: build it with -DD16_NV_GT64"', "#endif",
                  "#define D16_BODY_MUS_SPLIT 1"] + (["#define D16_BODY_MC_FILL 1"] if mus_fill else []) + (["#define D16_BODY_MUS_W2 1"] if mus_w2 else [])
        lines += [f"#define D16_BODY_MC0_{k} {val}" for k, val in (("NM", N["nm"]), ("NS", ns0), ("KD", kd0), ("NSLOT", N["nslot"]))]
        lines += [f"#define D16_BODY_MC1_{k} {val}" for k, val in (("NM", W["nm"]), ("NS", ns), ("KD", kd), ("NSLOT", W["nslot"]))]
    if up_sweep:
        assert x["NV"] > 64, "the fused level sweep is a phase B body's (D16_NV_GT64)"
        lines += ["#if !defined(D16_NV_GT64)", '#error "the fused level sweep is a phase B body\'s UP: build it with -DD16_NV_GT64"', "#endif",
                  "#define D16_BODY_UP_SWEEP 1"] + up_sweep_tables(text, x14)
    out = out_dir / f"body_{tag}.cuh"
    out.write_bytes(("\n".join(lines) + "\n").encode())   # bytes: LF on every platform
    return out, v


def ensure_headers(law_path, case_dir, model_path, build=None, cxx=None, *, ball_tables=False, fan4=False):
    """generate an outside body's x14, optional split and body headers into the user's build cache ($XDG_CACHE_HOME/diffneusim/bodies/,
    never inside the package tree). Returns dict(tag, header_root, gen_dir, body, x14, split, headers); passing header_root ahead of
    core/ in the include path resolves soft/gpu/generated/{body,x14_soft,split}_<tag>.cuh to the cached files. ball_tables=True forces
    D16_BODY_BALLS tables even on a legacy 2-ball, 2-ROM law; fan4=True forces the x14 header's D16_BODY_FAN4 marker (gen14.x14_header;
    the tests' comparison of the 4-wide gather against the legacy one)."""
    from diffneusim import _cache
    from diffneusim.engine import gen14
    from diffneusim.model import parse_build
    law_path = pathlib.Path(law_path).resolve()
    case_dir = pathlib.Path(case_dir).resolve()
    model_path = pathlib.Path(model_path).resolve()
    assert law_path.is_file(), law_path
    assert (case_dir / "case.json").is_file() and (case_dir / "case.bin").is_file(), case_dir
    assert model_path.is_file(), model_path
    levers = parse_build(build or {}, f"{law_path.name} build")
    L = json.loads(law_path.read_text(encoding="utf-8"))
    ns = gen14.law_tag(L)
    tag = ns[len("x14_soft_"):]
    phase_b = int(L["nv"]) > 64
    exp_xml = (law_path.parent / L["source"]["expanded_xml"]) if phase_b else None
    if exp_xml is not None:
        assert exp_xml.is_file(), f"{law_path}: nv > 64 needs expanded XML {exp_xml} beside the law JSON"
    cxx_cmd = cxx or os.environ.get("CXX", "c++")
    h = hashlib.sha256()
    for p in ([law_path] + ([exp_xml] if exp_xml is not None else [])
              + [case_dir / "case.json", case_dir / "case.bin",
                 ROOT / "engine" / "gen14.py", ROOT / "engine" / "gen_body.py",
                 ROOT / "engine" / "gen_split.py", ROOT / "engine" / "phase_b_tree.py",
                 ROOT / "core" / "soft" / "tape.h"]):
        h.update(p.name.encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
    h.update(model_path.name.encode("utf-8") + b"\0")
    h.update(json.dumps(levers, sort_keys=True).encode("utf-8") + b"\0")
    if ball_tables:
        h.update(b"ball_tables=1\0")
    if fan4:
        h.update(b"fan4\0")
    h.update("\0".join(_cache.compiler(cxx_cmd)).encode("utf-8"))
    header_root = (_cache.root() / "bodies" / f"{tag}_{h.hexdigest()[:16]}").resolve()
    assert not header_root.is_relative_to(ROOT.resolve()), (
        f"refusing to write generated body headers into the package tree {ROOT}: set XDG_CACHE_HOME outside the package")
    gen_dir = header_root / "soft" / "gpu" / "generated"
    body_file = gen_dir / f"body_{tag}.cuh"
    x14_file = gen_dir / f"x14_soft_{tag}.cuh"
    split_file = (gen_dir / f"split_{tag}.cuh") if phase_b else None
    headers = (body_file, x14_file) + ((split_file,) if split_file is not None else ())
    if not all(p.is_file() for p in headers):
        header_root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=header_root.parent) as td:
            stage = pathlib.Path(td) / "soft" / "gpu" / "generated"
            stage.mkdir(parents=True)
            dst, _ = gen14.x14_header(law_path, stage, ball_tables=ball_tables, fan4=fan4)
            assert dst.name == f"x14_soft_{tag}.cuh", (law_path.name, dst.name)
            body_header(f"x14_soft_{tag}", case_dir, model_path, gen_dir=stage, out_dir=stage, cxx=cxx_cmd, **levers)
            gen_dir.mkdir(parents=True, exist_ok=True)
            for p in ([x14_file] + ([split_file] if split_file is not None else []) + [body_file]):
                os.replace(stage / p.name, p)
    return dict(tag=tag, header_root=header_root, gen_dir=gen_dir, body=body_file, x14=x14_file, split=split_file, headers=headers)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--x14", required=True, help="the generated x14 header's stem, x14_soft_<tag>")
    ap.add_argument("--case", required=True, help="the body's case directory (case.json + case.bin)")
    ap.add_argument("--model", required=True, help="the body's .dnmodel under models/")
    ap.add_argument("--mus-split", type=int, nargs=2, metavar=("NS0", "KD0"), help="two muscle classes: narrow at NS0 sites / KD0 row entries, wide the rest")
    ap.add_argument("--mus-fill", action="store_true", help="with --mus-split: the narrow remainder past whole rounds joins the wide round")
    ap.add_argument("--mus-w2", action="store_true", help="with --mus-split: the narrow class at two warps per world")
    ap.add_argument("--row-cf", action="store_true", help="the row's closed-form group sums (every entry mask a prefix or suffix of its muscle's sites)")
    ap.add_argument("--up-sweep", action="store_true", help="UP as one fused level sweep: the children tables")
    ap.add_argument("--case-md5", help="the provenance comment's case.bin md5 (default: the md5 of the case given)")
    ap.add_argument("--model-note", help="the provenance comment's model name (default: the model given)")
    ap.add_argument("--gen", default=str(GEN), help="where the x14 (and split) header is read (default: core/soft/gpu/generated)")
    ap.add_argument("--out", default=str(GEN), help="the output directory (default: core/soft/gpu/generated)")
    a = ap.parse_args()
    out, v = body_header(a.x14, a.case, a.model, mus_split=a.mus_split, mus_fill=a.mus_fill, mus_w2=a.mus_w2, row_cf=a.row_cf,
                         up_sweep=a.up_sweep, case_md5=a.case_md5, model_note=a.model_note, gen_dir=a.gen, out_dir=a.out)
    print(out.name, v)


if __name__ == "__main__":
    main()
