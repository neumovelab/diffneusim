"""Every shipped generated header (core/soft/gpu/generated/) regenerates byte for byte from its inputs with the package's generators: the
x14 and split headers (engine/gen14.py, engine/gen_split.py) from each build's law, the body headers (engine/gen_body.py) from the
regenerated x14 header, the body's case and model (models/BODIES.toml) and core/soft/tape.h, and the G1 header (engine/gen_g1.py) from
its law. Every file in the folder must be regenerated, so a header without a generator fails here; the terrain floors' headers are made
from these by model/terrain.py and are regenerated in tests/test_terrain.py. CPU, no GPU, no torch. The body
headers' tape values compile core/soft/tape.h with the host C++ compiler (CXX, default c++): the test needs one and fails without it,
as tests/test_obj14.py does.

    python -m pytest tests/test_generated_headers.py -q
"""
import hashlib
import json
import pathlib

import pytest

from diffneusim._paths import ROOT as PKG
from diffneusim.engine import gen14, gen_body, gen_g1
from diffneusim.model import bodies, body_info

GEN = PKG / "core" / "soft" / "gpu" / "generated"
DERIVED = PKG / "models" / "derived"

# Per shipped build, the historical provenance comments recorded when each shipped body header was first written (generator levers live in
# models/BODIES.toml [<body>.build], the same per-body build description an outside body carries in body.toml). case_md5 and model_note do
# not match the shipped inputs: no shipped case.bin has these md5s (the shipped cases have had their present bytes since the package's
# first release), G290's header names a duplicate model file rather than BODIES.toml's entry, and the two a944653edd64 builds name
# G356-SRC's model although M356C-SRC and M356R-SRC run them too. The likely cause, cases re-exported when the package was assembled, is
# unverified. They are comments only: every value line and every generator lever is read from the shipped inputs and BODIES.toml, and
# test_recorded_provenance_is_historical keeps the table honest.
G356_MODEL = body_info("G356-SRC")["model"].name
BUILDS = {
    "019e20820f86_mmfloor": dict(case_md5="8b8426c6",
                                 model_note="fullbody_contact_spinecoupled_armless_ball_lspine_osimeq_stickspin_wrapvia_mtp60k25_trunkfix_calf2_pe_toepair_flsrc_axfixlegs01.dnmodel"),
    "77dbb7213f26_mmfloor_rampsb3l_n6t12": dict(case_md5="fc1cd9c8"),
    "8989b60e4486_mmfloor_rampsb3l_n6t12": dict(case_md5="e6a318a0"),
    "8989b60e4486_mmfloor_rhlsd05_n6t12": dict(case_md5="e6a318a0"),
    "8989b60e4486_mmfloor_rhlsdef_n6t12": dict(case_md5="e6a318a0"),
    "8989b60e4486_mmfloor_rhlsmjd_n6t12": dict(case_md5="e6a318a0"),
    "a944653edd64_mmfloor": dict(case_md5="9d49a6f6"),
    "a944653edd64_mmfloor_rampsb3l_n6t12": dict(case_md5="9d49a6f6", model_note=G356_MODEL),
    "a1e8b196b2cd_mmfloor_rampsb3l_n6t12": dict(case_md5="32380ea1"),
    "62f77a4bb16b_mmfloor": dict(case_md5="6225913f"),
}


def muscle_bodies(terrain=False):
    """(body, build) for every shipped muscle body and each build it runs (its tag and its floors); terrain: the terrain floors
    instead (their law holds static boxes)"""
    out = []
    for name in bodies():
        b = body_info(name)
        if b.get("tag"):
            out += [(name, t) for t in [b["tag"]] + list(b.get("floors", [])) if ("terrain" in json.loads(law_of(t).read_text())) == terrain]
    return out


def law_of(tag):
    """a build's law JSON, by the rule engine/d16_body.py loads it with"""
    h, _, variant = tag.partition("_")
    laws = sorted(DERIVED.glob(f"d16_soft_law_{h}*{'_' + variant if variant else ''}.json"))
    if not variant:
        laws = [p for p in laws if "_mmfloor" not in p.name]
    assert len(laws) == 1, (tag, laws)
    return laws[0]


def first_difference(a, b):
    """None if the bytes are equal, else where they first differ"""
    if a == b:
        return None
    k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
    line = a[:k].count(b"\n") + 1
    return f"byte {k} (line {line}), lengths {len(a)} and {len(b)}"


@pytest.fixture(scope="module")
def regen(tmp_path_factory):
    """every header regenerated into a fresh folder: name -> bytes; a body header per (body, build) under its own key"""
    out = tmp_path_factory.mktemp("generated")
    builds = sorted({t for _, t in muscle_bodies()})
    assert sorted(BUILDS) == builds, f"the table's builds {sorted(BUILDS)} are not BODIES.toml's {builds}"
    for t in builds:
        law = law_of(t)
        dst, _ = gen14.x14_header(law, out)
        assert dst.name == f"x14_soft_{t}.cuh", (law.name, dst.name)
    gen_g1.g1_header(gen_g1.LAW, out)
    files = {p.name: p.read_bytes() for p in out.iterdir()}
    body = {}
    seen_build = {}
    for name, t in muscle_bodies():
        b = body_info(name)
        assert seen_build.setdefault(t, b["build"]) == b["build"], (t, name, b["build"], seen_build[t])
        opts = {**b["build"], **BUILDS[t]}
        d = tmp_path_factory.mktemp(f"body_{name}")
        p, _ = gen_body.body_header(f"x14_soft_{t}", b["case"], b["model"].name, gen_dir=out, out_dir=d, **opts)
        body[(name, t)] = p.read_bytes()
    return files, body


def test_x14_split_and_g1_headers(regen):
    files, _ = regen
    bad = {n: first_difference((GEN / n).read_bytes(), v) for n, v in files.items() if not (GEN / n).exists() or (GEN / n).read_bytes() != v}
    assert not bad, f"regenerated headers that differ from the shipped ones: {bad}"
    assert any(n.startswith("split_") for n in files) and any(n.startswith("g1_soft_") for n in files)


def test_body_headers(regen):
    _, body = regen
    bad = {k: first_difference((GEN / f"body_{k[1]}.cuh").read_bytes(), v) for k, v in body.items()
           if (GEN / f"body_{k[1]}.cuh").read_bytes() != v}
    assert not bad, f"regenerated body headers that differ from the shipped ones: {bad}"


def test_every_generated_header_is_regenerated(regen):
    files, body = regen
    made = set(files) | {f"body_{t}.cuh" for _, t in body}
    made |= {f"{kind}_{t}.cuh" for _, t in muscle_bodies(terrain=True) for kind in ("x14_soft", "body")}   # tests/test_terrain.py regenerates them
    shipped = {p.name for p in GEN.iterdir()}
    assert shipped == made, f"shipped but not regenerated: {sorted(shipped - made)}; regenerated but not shipped: {sorted(made - shipped)}"


def test_recorded_provenance_is_historical():
    """each recorded md5 differs from the case.bin of every body that runs the build; a recorded model differs from at least one of
    their models (a value equal to the true one belongs out of the table)"""
    for t, opts in BUILDS.items():
        users = [body_info(n) for n, tt in muscle_bodies() if tt == t]
        md5s = {hashlib.md5((b["case"] / "case.bin").read_bytes()).hexdigest()[:8] for b in users}
        assert opts["case_md5"] not in md5s, f"{t}: the recorded md5 is the shipped case's: drop it from BUILDS"
        if "model_note" in opts:
            assert any(b["model"].name != opts["model_note"] for b in users), f"{t}: the recorded model is every user's own: drop it"


def test_default_provenance_is_the_inputs(tmp_path):
    """without case_md5 and model_note the header records the case and the model it was given, and nothing else changes"""
    b = body_info("M290C-SRC")
    t = b["tag"]
    p, _ = gen_body.body_header(f"x14_soft_{t}", b["case"], b["model"].name, out_dir=tmp_path)
    new, ship = p.read_text().splitlines(), (GEN / f"body_{t}.cuh").read_text().splitlines()
    md5 = hashlib.md5((b["case"] / "case.bin").read_bytes()).hexdigest()[:8]
    assert new[1] == f"// Generated from x14_soft_{t}.cuh and the case with case.bin md5 {md5}. Do not edit." and new[2] == f"// model: {b['model'].name}"
    assert len(new) == len(ship) and [i for i in range(len(new)) if new[i] != ship[i]] == [1]


def test_comparison_sees_one_byte():
    """the comparison fails on a one-byte change (a planted fault)"""
    a = (GEN / f"body_{body_info('M290C-SRC')['tag']}.cuh").read_bytes()
    b = bytearray(a)
    b[len(b) // 2] ^= 1
    assert first_difference(a, a) is None and first_difference(a, bytes(b)) is not None
