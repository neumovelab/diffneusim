"""The D16 extensions' build-cache tag over every file the build reads.

torch's cpp_extension reuses a cached build by name, so the name's tag must change whenever any file the compiler reads changes. Before this,
engine14.load_ext hashed a fixed list of folders that missed core/soft/adj/*.h (adj/rows_adj.h is in the production closure),
generated/split_*.cuh and the four old-core headers the engine includes (macros.h, so3.h, dual.h, kinematic_tree.h); soft_engine.load_ext
hashed only its flags. An edit to any of those reused a stale extension with no error.
closure() follows every quoted #include (every #if branch: a superset), resolved as the builders resolve them (the including file's folder,
then any extra include directories, then core, core/include, tools/d16/muscle_ref, bindings). tag() hashes the flags and the bytes of the
union of the given files, their closure and either the explicit extra_headers (an outside body's cached generated headers, since closure()
follows only quoted includes and not #include D16_BODY_HEADER) or every shipped generated model header (a shipped build)."""
import hashlib
import pathlib
import re

INC = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def closure(root, roots, include_dirs=()):
    """(files, unresolved): the include closure of roots under root (and any extra include_dirs searched before core/), as resolved paths"""
    root = pathlib.Path(root).resolve()
    idirs = ([pathlib.Path(d).resolve() for d in include_dirs]
             + [root / "core", root / "core" / "include", root / "tools" / "d16" / "muscle_ref", root / "bindings"])

    def resolve(name, frm):
        for d in [frm.parent] + idirs:
            p = (d / name).resolve()
            if p.exists():
                return p
        return None
    seen, todo, missing = set(), [pathlib.Path(r).resolve() for r in roots], set()
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in INC.findall(f.read_text(errors="replace")):
            p = resolve(n, f)
            if p is None:
                missing.add((n, f.name))
            else:
                todo.append(p)
    return seen, missing


def tag_files(root, files, extra_headers=(), include_dirs=()):
    """[(key, path)] hashed by tag(), in hash order. When extra_headers is empty (shipped builds), hashes files + their closure + every
    shipped generated header; when extra_headers is given (an outside body's cached headers), hashes files + extra_headers + their closure
    resolved with include_dirs ahead of core/."""
    root = pathlib.Path(root).resolve()
    ext = [pathlib.Path(f).resolve() for f in extra_headers]
    assert all(p.is_file() for p in ext), f"build_tag: missing extra header(s): {[p for p in ext if not p.is_file()]}"
    if ext:
        roots = list(files) + ext
    else:
        gen = sorted((root / "core" / "soft" / "gpu" / "generated").glob("*.cuh"))
        roots = list(files) + gen
    fs, _ = closure(root, roots, include_dirs=include_dirs)
    fs |= {pathlib.Path(f).resolve() for f in files} | set(ext)
    # a file outside root (a learn-layer CUDA source or an outside body's cached generated header) is named by "@" + its file name; every
    # file under root keeps its relative path, so the engine's own tags are unchanged
    name = lambda p: str(p.relative_to(root)) if p.is_relative_to(root) else "@" + p.name  # noqa: E731
    out = sorted(((name(f), f) for f in fs), key=lambda x: x[0])
    if ext:
        keys = [k for k, _ in out]
        assert len(keys) == len(set(keys)), f"build_tag: colliding file keys {[k for k in keys if keys.count(k) > 1]}"
    return out


def tag(root, files, flags, n=10, extra_headers=(), include_dirs=()):
    """sha1 over the flags and the bytes of tag_files(...), in path order"""
    h = hashlib.sha1(" ".join(flags).encode())
    for key, f in tag_files(root, files, extra_headers=extra_headers, include_dirs=include_dirs):
        h.update(key.encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:n]
