"""Terrain: static world boxes (stairs, steps, platforms) on a shipped body, built as one of its contact floors.

    python -m diffneusim.model.terrain BODY SUFFIX --boxes TERRAIN.json [--label NAME]
    python -m diffneusim.model.terrain BODY SUFFIX --stairs RISE,RUN,N [--landing 2.0] [--width 1.6] [--x0 0.0] [--tread 0.06]
    path = write_model(PATH, BODY, {"floor": SUFFIX})          # a copy of the body's model file whose option floor is the terrain
    m = dn.Model.load(path)                                     # the body on that terrain (same muscle case)
    boxes = terrain.boxes(BODY, SUFFIX)                         # its boxes (a record of the copy carries them: diffneusim.viz.write_record)

TERRAIN.json: {"boxes": [{"center": [x, y, z], "half_size": [hx, hy, hz], "name": "step1"}, ...], "note": "..."}, in the world frame,
axis-aligned, z up; the floor plane z = 0 stays. --stairs builds an ascent along +x from x0: N steps of rise RISE and run RUN, then a
landing; solid steps by default, or open-riser treads of thickness --tread.

A terrain box is a world-static box (MuJoCo's geom type 6, body 0). It collides with the geoms that collide with the floor on the
pair bodies (by default each foot's calcaneus and toes and the tibia: the 14x bodies' foot and shank colliders), each new (box, geom)
pair a copy of that geom's floor pair: the same condim, friction, solref, solimp, margin and gap. The colliders are
core/soft/x14/collide14.h's sphere_box, capsule_box and ellipsoid_box, their reverse x14adj/collide14_adj.h's box_contact_vjp.

The build writes three files beside the base body's (models/derived/<law>_<SUFFIX>.json, core/soft/gpu/generated/
x14_soft_<...>_<SUFFIX>.cuh and body_<tag>_<SUFFIX>.cuh) and registers the new tag in the body's `floors` (models/BODIES.toml) and its
law in models/MANIFEST.toml. The x14 header is the base body's with its geom and pair tables extended (NG, NPR, GBody, GType, PG1, PG2,
PCondim, the pairs' support tables SupOff, SupDof, SentOff, SentE, SentSign: a new pair's support is its floor pair's, the box being
static like the floor), kValues's geom blocks (inserted at the end of O_GEOM) and pair blocks (appended, O_PAIR being the last
block) and the timestep option's kPairSol. The support tables' __constant__ copies are dropped: no device code reads them (the L2 reads the __device__ copies), and with
the extra pairs they would pass the 64 KB of constant memory. The header defines D16_BODY_BOXES, the only builds that compile the box
colliders (collide14.h D16_X14_BOXES): every other body's kernels are the original code.
"""
import argparse
import copy
import hashlib
import json
import pathlib
import re

from diffneusim._paths import ROOT

MODELS, GEN = ROOT / "models", ROOT / "core" / "soft" / "gpu" / "generated"
DEFAULT_PAIR_BODIES = ("calcn_r", "toes_r", "tibia_r", "calcn_l", "toes_l", "tibia_l")
GEOM_BOX = 6
GEOM_W, PAIR_W = 15, 10                     # kValues block widths: a geom (size 3, pos 3, R 9), a pair (mu, margin, gap, K, B, solimp 5)
SOL_W = 7                                   # kPairSol's row per pair: solref 2, solimp 5 (the timestep option's refsafe)
_NO_CONSTANT = ("SupOff", "SupDof", "SentOff", "SentE", "SentSign")


def staircase(rise, run, n, landing=2.0, width=1.6, x0=0.0, tread=None):
    """an ascent along +x: n steps (rise, run; the first nosing at x0) and a landing of length `landing` at height n * rise, centred
    on y = 0 and `width` wide. tread None: solid steps, each block down to the floor; else open-riser treads `tread` thick."""
    assert rise > 0 and run > 0 and n >= 1 and landing > 0 and width > 0, (rise, run, n, landing, width)
    out = []
    for k in range(n + 1):
        top, length = (k + 1) * rise, (run if k < n else landing)
        th = top if tread is None else min(float(tread), top)
        out.append(dict(name=f"step{k + 1}" if k < n else "landing", center=[x0 + k * run + length / 2, 0.0, top - th / 2],
                        half_size=[length / 2, width / 2, th / 2]))
    return out


def add_boxes(law, boxes, pair_bodies=DEFAULT_PAIR_BODIES, note=""):
    """the law with the boxes (dicts: center [3], half_size [3], optional name) appended as geoms, and one pair per (box, floor-pair
    geom on pair_bodies). Returns (law, clone): clone[i] = the base pair the i-th new pair copies."""
    L = copy.deepcopy(law)
    bn = [b["name"] for b in L["bodies"]]
    floor = [g for g, G in enumerate(L["geoms"]) if G["type"] == 0 and G["body"] == 0]
    assert floor == [0], f"one world floor plane, geom 0: {floor}"
    fpair = {p["g2"]: i for i, p in enumerate(L["pairs"]) if p["g1"] == 0}
    geoms = [g for g in sorted(fpair) if bn[L["geoms"][g]["body"]] in pair_bodies]
    assert geoms, f"no floor-pair geoms on the pair bodies {pair_bodies}"
    clone, ng0 = [], len(law["geoms"])
    for k, bx in enumerate(boxes):
        gi = len(L["geoms"])
        hs = [float(x) for x in bx["half_size"]]
        assert len(hs) == 3 and all(x > 0 for x in hs) and len(bx["center"]) == 3, bx
        L["geoms"].append(dict(name=bx.get("name", f"terrain_box{k}"), body=0, type=GEOM_BOX, size=hs,
                               pos=[float(x) for x in bx["center"]], quat=[1.0, 0.0, 0.0, 0.0]))
        for g in geoms:
            p = copy.deepcopy(L["pairs"][fpair[g]])
            p["g1"] = gi
            L["pairs"].append(p)
            clone.append(fpair[g])
    L["terrain"] = dict(boxes=[dict(name=G["name"], center=G["pos"], half_size=G["size"]) for G in L["geoms"][ng0:]],
                        pair_bodies=list(pair_bodies), pair_geoms=[L["geoms"][g]["name"] for g in geoms], base_pairs=len(law["pairs"]),
                        note=note)
    return L, clone


def _table(text, name):
    m = re.search(rf"constexpr int k{name}\[(\d+)\] = \{{(.*?)\}};", text, re.S)
    assert m, name
    v = [int(x) for x in m.group(2).split(",")]
    assert len(v) == int(m.group(1)), name
    return v


def _set_table(text, name, vals):
    s, n = ", ".join(str(int(v)) for v in vals), len(vals)
    for pre, nm in (("constexpr int ", "k"), ("__constant__ int ", "c"), ("__device__ const int ", "g")):
        pat = re.compile(rf"^{re.escape(pre)}{nm}{name}\[\d+\] = \{{.*?\}};\n", re.S | re.M)
        if nm == "c" and name in _NO_CONSTANT:
            text, k = pat.subn("", text)
        else:
            text, k = pat.subn(lambda _m: f"{pre}{nm}{name}[{n}] = {{{s}}};\n", text)
        assert k == 1, (name, nm, k)
    return text


def make_x14_terrain(base_text, base_law, law, clone, new_name, law_file):
    """the x14 header of `law` (= base_law + add_boxes) from the base body's x14 header text"""
    ng0, np0 = len(base_law["geoms"]), len(base_law["pairs"])
    ng, npr = len(law["geoms"]), len(law["pairs"])
    nbox = ng - ng0
    assert npr - np0 == len(clone)
    m = re.search(r"constexpr int NG = (\d+), NPR = (\d+), KDOF = (\d+);", base_text)
    assert m and int(m.group(1)) == ng0 and int(m.group(2)) == np0, (m and m.groups(), ng0, np0)
    t = base_text.replace(m.group(0), f"constexpr int NG = {ng}, NPR = {npr}, KDOF = {m.group(3)};")
    gb, gt = _table(t, "GBody"), _table(t, "GType")
    assert len(gb) == ng0
    t = _set_table(t, "GBody", gb + [0] * nbox)
    t = _set_table(t, "GType", gt + [GEOM_BOX] * nbox)
    pg1, pg2, pcd = _table(t, "PG1"), _table(t, "PG2"), _table(t, "PCondim")
    new = law["pairs"][np0:]
    t = _set_table(t, "PG1", pg1 + [p["g1"] for p in new])
    t = _set_table(t, "PG2", pg2 + [p["g2"] for p in new])
    t = _set_table(t, "PCondim", pcd + [pcd[c] for c in clone])
    for p, c in zip(new, clone):
        assert p["g2"] == pg2[c] and pg1[c] == 0, (p, c)
    so, sd, eo, ee, es = (_table(t, k) for k in ("SupOff", "SupDof", "SentOff", "SentE", "SentSign"))
    assert len(so) == np0 + 1 and so[-1] == len(sd) and len(eo) == len(sd) + 1 and eo[-1] == len(ee) == len(es)
    for c in clone:                         # each new pair's support = its floor pair's (the box is static)
        for s in range(so[c], so[c + 1]):
            sd.append(sd[s])
            for e in range(eo[s], eo[s + 1]):
                ee.append(ee[e])
                es.append(es[e])
            eo.append(len(ee))
        so.append(len(sd))
    for k, v in (("SupOff", so), ("SupDof", sd), ("SentOff", eo), ("SentE", ee), ("SentSign", es)):
        t = _set_table(t, k, v)
    mv = re.search(r"constexpr double kValues\[(\d+)\] = \{(.*?)\};", t, re.S)
    V = [x.strip() for x in mv.group(2).split(",")]
    O = {k: int(v) for k, v in re.findall(r"constexpr int (O_\w+) = (\d+);", t)}
    assert O["O_PAIR"] == O["O_GEOM"] + GEOM_W * ng0 and len(V) == O["O_PAIR"] + PAIR_W * np0 == int(mv.group(1)), "O_GEOM, O_PAIR last"
    assert max(O.values()) == O["O_PAIR"]
    gblk = []
    for G in law["geoms"][ng0:]:
        gblk += [repr(float(x)) for x in (*G["size"], *G["pos"], 1, 0, 0, 0, 1, 0, 0, 0, 1)]
    pblk = []
    for c in clone:
        pblk += V[O["O_PAIR"] + PAIR_W * c:O["O_PAIR"] + PAIR_W * (c + 1)]
    V2 = V[:O["O_PAIR"]] + gblk + V[O["O_PAIR"]:] + pblk
    t = t[:mv.start()] + f"constexpr double kValues[{len(V2)}] = {{" + ", ".join(V2) + "};" + t[mv.end():]
    t = re.sub(r"constexpr int O_PAIR = \d+;", f"constexpr int O_PAIR = {O['O_PAIR'] + GEOM_W * nbox};", t)
    t, k = re.subn(r"NVALS = \d+;", f"NVALS = {len(V2)};", t)
    assert k == 1
    ms = re.search(r"constexpr double kPairSol\[(\d+)\] = \{(.*?)\};", t, re.S)
    S = [x.strip() for x in ms.group(2).split(",")]
    assert len(S) == int(ms.group(1)) == SOL_W * np0, "kPairSol: solref 2 and solimp 5 per pair"
    S += [x for c in clone for x in S[SOL_W * c:SOL_W * (c + 1)]]
    t = t[:ms.start()] + f"constexpr double kPairSol[{len(S)}] = {{" + ", ".join(S) + "};" + t[ms.end():]
    old = re.search(r"namespace (x14_soft_\w+) \{", t).group(1)
    t = t.replace(old, new_name)
    t, k = re.subn(r"^// GENERATED from .*$", lambda _m: f"// GENERATED from {law_file} by diffneusim.model.terrain from the base header {old}.cuh "
                   f"(+{nbox} static terrain boxes, +{npr - np0} pairs copied from their geoms' floor pairs); do not edit.\n"
                   f"#ifndef D16_BODY_BOXES\n#define D16_BODY_BOXES {nbox}\n#endif", t, count=1, flags=re.M)
    assert k == 1
    return t


def make_body_header_terrain(base_body_text, base_x14_name, new_x14_name, npr):
    """the body header of the terrain build: the base body's, on the new x14 header, with its pair count"""
    t = base_body_text.replace(base_x14_name, new_x14_name)
    t, k = re.subn(r"^#define D16_BODY_NPR \d+$", f"#define D16_BODY_NPR {npr}", t, flags=re.M)
    assert k == 1
    return re.sub(r"^// Generated .*$", lambda m: m.group(0) + " Terrain boxes added by diffneusim.model.terrain.", t, count=1, flags=re.M)


def law_path(tag):
    """a build's law JSON (models/derived) from its tag"""
    h12, _, variant = tag.partition("_")
    laws = sorted((MODELS / "derived").glob(f"d16_soft_law_{h12}*{'_' + variant if variant else ''}.json"))
    if not variant:
        laws = [p for p in laws if "_mmfloor" not in p.name]
    assert len(laws) == 1, f"{tag}: the law JSON: {laws}"
    return laws[0]


def boxes(body, floor=None):
    """the terrain boxes of a body's build (floor None: the body's own build): [{name, center, half_size}], [] without terrain"""
    from diffneusim.model import body_info
    info = body_info(body)
    tags = [info["tag"], *info.get("floors", [])]
    tag = info["tag"] if floor is None else next((t for t in tags if t.endswith("_" + floor)), None)
    assert tag is not None, f"{body}: no floor {floor!r} among {tags}"
    return json.loads(law_path(tag).read_text(encoding="utf-8")).get("terrain", {}).get("boxes", [])


def build(body, suffix, terrain_boxes, label=None, pair_bodies=DEFAULT_PAIR_BODIES, note=""):
    """build and register the terrain floor `suffix` of `body`; returns its tag"""
    from diffneusim.model import body_info
    assert re.fullmatch(r"[a-z0-9]+", suffix), f"a floor suffix is lowercase letters and digits: {suffix!r}"
    info = body_info(body)
    tag = info["tag"]
    base_law_path = law_path(tag)
    base_law = json.loads(base_law_path.read_text(encoding="utf-8"))
    assert "terrain" not in base_law, f"{body}'s build already has terrain"
    law, clone = add_boxes(base_law, terrain_boxes, pair_bodies, note)
    new_tag = f"{tag}_{suffix}"
    law_name = base_law_path.name.replace(".json", f"_{suffix}.json")
    (MODELS / "derived" / law_name).write_text(json.dumps(law, indent=1), encoding="utf-8")
    body_h = (GEN / f"body_{tag}.cuh").read_text(encoding="utf-8")
    base_x14 = re.search(r'^#include "soft/gpu/generated/(x14_soft_\w+)\.cuh"$', body_h, re.M).group(1)
    new_x14 = f"{base_x14}_{suffix}"
    x14 = make_x14_terrain((GEN / f"{base_x14}.cuh").read_text(encoding="utf-8"), base_law, law, clone, new_x14, law_name)
    (GEN / f"{new_x14}.cuh").write_text(x14, encoding="utf-8")
    (GEN / f"body_{new_tag}.cuh").write_text(make_body_header_terrain(body_h, base_x14, new_x14, len(law["pairs"])), encoding="utf-8")
    _register(body, new_tag, law_name, label or f"{body} floor {suffix}")
    return new_tag


def _register(body, new_tag, law_name, label):
    """the tag as one of the body's contact floors (BODIES.toml), the law in MANIFEST.toml (and BODIES.toml's new hash)"""
    p = MODELS / "BODIES.toml"
    t = p.read_text(encoding="utf-8")
    m = re.search(rf"\n\[{re.escape(body)}\]\n((?:[^\[\n].*\n)*)", t)
    assert m, body
    blk = m.group(1)
    fm = re.search(r'^floors = \[(.*)\]$', blk, re.M)
    if fm:
        fl = [x.strip().strip('"') for x in fm.group(1).split(",") if x.strip()]
        fl += [] if new_tag in fl else [new_tag]
        blk2 = blk.replace(fm.group(0), "floors = [" + ", ".join(f'"{x}"' for x in fl) + "]")
    else:
        blk2 = re.sub(r'^(tag = ".*")$', lambda mm: mm.group(1) + f'\nfloors = ["{new_tag}"]', blk, count=1, flags=re.M)
    p.write_text(t[:m.start(1)] + blk2 + t[m.end(1):], encoding="utf-8")
    man = MODELS / "MANIFEST.toml"
    mt = man.read_text(encoding="utf-8")

    def sha(f):
        return hashlib.sha256((MODELS / f).read_bytes()).hexdigest()
    mt = re.sub(r'(path = "BODIES.toml"\nsha256 = ")[0-9a-f]+(")', lambda mm: mm.group(1) + sha("BODIES.toml") + mm.group(2), mt)
    f = f"derived/{law_name}"
    mt = re.sub(rf'\n\[\[file\]\]\nbody = "[^"]*"\nrole = "[^"]*"\npath = "{re.escape(f)}"\nsha256 = "[0-9a-f]+"\n', "\n", mt)
    mt = mt.rstrip("\n") + (f'\n\n[[file]]\nbody = "{body}"\nrole = "soft-contact law: terrain floor ({label}; diffneusim.model.terrain)"\n'
                            f'path = "{f}"\nsha256 = "{sha(f)}"\n')
    man.write_text(mt, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m diffneusim.model.terrain", description=__doc__.split("\n\n")[0])
    ap.add_argument("body"); ap.add_argument("suffix")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--boxes", help="a terrain JSON: {\"boxes\": [{\"center\", \"half_size\", \"name\"}, ...]}")
    src.add_argument("--stairs", help="RISE,RUN,N: an ascent along +x (staircase())")
    ap.add_argument("--landing", type=float, default=2.0); ap.add_argument("--width", type=float, default=1.6)
    ap.add_argument("--x0", type=float, default=0.0); ap.add_argument("--tread", type=float, default=None)
    ap.add_argument("--label", default=None)
    a = ap.parse_args(argv)
    if a.boxes:
        spec = json.loads(pathlib.Path(a.boxes).read_text(encoding="utf-8"))
        bx, note = spec["boxes"], f"{pathlib.Path(a.boxes).name}: {spec.get('note', '')}"
    else:
        rise, run, n = (float(x) for x in a.stairs.split(","))
        bx = staircase(rise, run, int(n), a.landing, a.width, a.x0, a.tread)
        note = f"staircase(rise={rise}, run={run}, n={int(n)}, landing={a.landing}, width={a.width}, x0={a.x0}, tread={a.tread})"
    tag = build(a.body, a.suffix, bx, a.label, note=note)
    print(json.dumps(dict(body=a.body, floor=a.suffix, tag=tag, boxes=len(bx), note=note)))


if __name__ == "__main__":
    main()
