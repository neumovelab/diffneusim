"""Every tracked text file has LF line endings: a carriage return anywhere in one fails (a Windows edit that wrote CRLF rewrites whole
files in a diff). Text means git's own view: not marked binary in .gitattributes and without NUL bytes. CPU, no build.

    python -m pytest tests/test_line_endings.py -q      (skips outside a git checkout, e.g. an installed package)
"""
import pathlib
import shutil
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
NUL = bytes([0])


def tracked():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    if subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--is-inside-work-tree"], capture_output=True).returncode != 0:
        pytest.skip("git cannot read this checkout here (e.g. a Windows worktree seen from WSL)")
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout
    return [p.decode() for p in out.split(NUL) if p]


def binary(paths):
    """the paths .gitattributes marks binary (git check-attr: text unset), the paths given on stdin"""
    out = subprocess.run(["git", "-C", str(ROOT), "check-attr", "-z", "--stdin", "text"], input=NUL.join(p.encode() for p in paths) + NUL,
                         capture_output=True, check=True).stdout
    f = [x.decode() for x in out.split(NUL)]
    return {f[i] for i in range(0, len(f) - 2, 3) if f[i + 2] == "unset"}


def test_gitattributes_forces_lf():
    text = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in text, ".gitattributes must store and check out text with LF"


def test_no_carriage_return_in_tracked_text():
    paths = tracked()
    skip = binary(paths)
    assert any(p.lower().endswith(".stl") for p in skip), "check-attr must report the meshes as binary (the test reads git's view)"
    bad = []
    for p in paths:
        if p in skip:
            continue
        data = (ROOT / p).read_bytes()
        if NUL in data:   # binary content git would not convert
            continue
        if b"\r" in data:
            bad.append(p)
    assert not bad, f"tracked text files with a carriage return (CRLF): {bad}"
