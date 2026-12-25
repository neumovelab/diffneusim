"""The bit-for-bit checks' own logic (docs/bitwise-checks.md), on the CPU with no compiler: the configuration list covers every shipped
body build under each variant it takes, the plant changes one line of one variant's header, the machine-code comparison's name
normalization makes two checkouts' anonymous namespaces equal, and the rollouts' comparison finds a one-bit change.

    python -m pytest tests/test_bitwise_scripts.py -q
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bitwise_builds as BB  # noqa: E402
import bitwise_sass as BS  # noqa: E402
import bitwise_wide as BW  # noqa: E402


def test_configs_cover_every_build_and_variant():
    builds = BB.body_builds()
    cfgs = BB.configs()
    labels = {c["label"] for c in cfgs}
    assert len(labels) == len(cfgs)
    seen = set()
    for body, build, floor, nv, law in builds:
        if (build, law) in seen:
            continue
        seen.add((build, law))
        split = BB.split_muscles(BB.ROOT, build)
        assert split == (nv > 64), (build, nv, split)   # (the 416 builds split their muscle stage; the others do not)
        for v, _, which in BB.ENGINE_VARIANTS:
            want = BB.takes(which, nv, law, split)
            for dt in ("f32", "f64"):
                assert (f"engine/{build}/{law}/{v}/{dt}" in labels) == want, (build, law, v, dt)
        for unit in ("cpu_law", "cpu_engine"):
            assert f"{unit}/{build}/{law}" in labels
        assert (f"sensors/{build}/{law}/f32" in labels) == (nv <= 64)
    for x in ("objects/f32", "objects/f64", "g1/f32", "g1/f64", "timer", "g1_cpu_law"):
        assert x in labels
    # every build of every shipped muscle body, and the floor option that selects it
    tags = {b for _, b, _, _, _ in builds}
    gen = {p.name[len("body_"):-len(".cuh")] for p in (BB.ROOT / "diffneusim" / "core" / "soft" / "gpu" / "generated").glob("body_*.cuh")}
    assert tags == gen, (tags ^ gen)
    sys.path.insert(0, str(BB.ROOT))
    from diffneusim.model import body_info
    for body, b, f, _, _ in builds:   # the floor option selects the build as Model.load does: none for the body's own tag
        tag = body_info(body)["tag"]
        assert (f is None and b == tag) or (f is not None and b != tag and b.endswith("_" + f)), (body, b, f)


def test_plant_changes_one_line_of_one_variant(tmp_path):
    out = BW.plant_tree(tmp_path / "plant")
    changed = []
    for p in (BB.ROOT / "diffneusim").rglob("*"):
        if p.is_file() and "__pycache__" not in p.parts:
            q = out / p.relative_to(BB.ROOT)
            if p.read_bytes() != q.read_bytes():
                changed.append(p.relative_to(BB.ROOT).as_posix())
    assert changed == [BW.PLANT_FILE], changed
    a = (BB.ROOT / BW.PLANT_FILE).read_bytes().splitlines()
    b = (out / BW.PLANT_FILE).read_bytes().splitlines()
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def test_anonymous_namespace_names_normalize_alike():
    # the same kernel compiled in two checkouts (cuobjdump's names: the namespace's hashes come from the source's path)
    x = "_ZN45_GLOBAL__N__5ae4044d_12_timer_ext_cu_31584d9e7k_timerEPlii"
    y = "_ZN45_GLOBAL__N__8a9601aa_12_timer_ext_cu_31584d9e7k_timerEPlii"
    assert x != y and BS.ANON.sub("<anon>", x) == BS.ANON.sub("<anon>", y)
    assert BS.ANON.sub("<anon>", x) != BS.ANON.sub("<anon>", x.replace("k_timer", "k_other"))


def test_world_comparison_finds_one_bit():
    a = np.zeros((5, 7, 6), np.int64)
    b = a.copy()
    assert BW.first_world_diff(a, b) == (None, 0)
    b[3, 2, 4] ^= 1
    assert BW.first_world_diff(a, b) == (4, 1)
