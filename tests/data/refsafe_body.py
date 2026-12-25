"""An outside body directory (body.toml, model/__init__.py read_body_dir) staged from a shipped body for the substep option's refsafe
checks (tests/test_substep_refsafe.py, tests/test_substep_refsafe_gpu.py): the body's model with "option": {"timestep": h, "nsub": n}
and its keyframe beside it, its law with every positive limit and contact pair time constant set to tc, and its muscle case."""
import json
import pathlib
import shutil

from diffneusim.model import BODY_FILE, body_info, read_law, read_model, shipped_law


def stage_body(dst, body, h, nsub, tc):
    """write the body directory into dst (created) and return it"""
    assert h > 0 and nsub >= 1 and tc > 0, (h, nsub, tc)
    dst = pathlib.Path(dst)
    dst.mkdir(parents=True)
    b = body_info(body)
    d = read_model(b["model"])
    d["option"] = {"timestep": h, "nsub": nsub}
    (dst / "body.dnmodel").write_bytes(json.dumps(d).encode())
    qk = b["model"].with_name(b["model"].stem + "_qk.txt")
    assert qk.is_file(), qk
    shutil.copy2(qk, dst / "body_qk.txt")
    src = shipped_law(b["tag"])
    L = read_law(src)
    rows = [x for x in L["limits"] + L["pairs"] if x["solref"][0] > 0]
    assert rows, src
    for x in rows:
        x["solref"][0] = tc
    if int(L["nv"]) > 64:
        exp = src.parent / L["source"]["expanded_xml"]
        assert exp.is_file(), exp
        shutil.copy2(exp, dst / exp.name)
    (dst / src.name).write_text(json.dumps(L))
    shutil.copytree(b["case"], dst / "case")
    (dst / BODY_FILE).write_bytes(f'name = "refsafe"\nmodel = "body.dnmodel"\nlaw = "{src.name}"\ncase = "case"\n'.encode())
    return dst
