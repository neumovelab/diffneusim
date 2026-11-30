"""The D16 extensions' build-cache tag over every file the build reads.

torch's cpp_extension reuses a cached build by name, so the name's tag must change whenever any file the compiler reads changes. Before this,
engine14.load_ext hashed a fixed list of folders that missed core/soft/adj/*.h (adj/rows_adj.h is in the production closure),
generated/split_*.cuh and the four old-core headers the engine includes (macros.h, so3.h, dual.h, kinematic_tree.h); soft_engine.load_ext
hashed only its flags. An edit to any of those reused a stale extension with no error.
closure() follows every quoted #include (every #if branch: a superset), resolved as the builders resolve them (the including file's folder,
then core, core/include, tools/d16/muscle_ref, bindings). tag() hashes the flags and the bytes of the union of the given files, their closure
and every generated model header (macros choose those: D16_BODY_HEADER, D16_HDR), so a superset of what the build reads."""
import hashlib
import pathlib
import re

INC = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.M)


def closure(root, roots):
    """(files, unresolved): the include closure of roots under root, as resolved paths"""
    root = pathlib.Path(root).resolve()
    idirs = [root / "core", root / "core" / "include", root / "tools" / "d16" / "muscle_ref", root / "bindings"]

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


def tag(root, files, flags, n=10):
    """sha1 over the flags and the bytes of files + their closure + every generated model header, in path order"""
    root = pathlib.Path(root).resolve()
    gen = sorted((root / "core" / "soft" / "gpu" / "generated").glob("*.cuh"))
    fs, _ = closure(root, list(files) + gen)
    fs |= {pathlib.Path(f).resolve() for f in files}
    h = hashlib.sha1(" ".join(flags).encode())
    # a file outside root (a learn-layer CUDA source that includes the engine's headers) is named by "@" + its file name; every file
    # under root keeps its relative path, so the engine's own tags are unchanged
    name = lambda p: str(p.relative_to(root)) if p.is_relative_to(root) else "@" + p.name  # noqa: E731
    for f in sorted(fs, key=name):
        h.update(name(f).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:n]
