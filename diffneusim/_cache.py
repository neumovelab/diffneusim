"""Where the package builds its CPU libraries: never inside the installed package (it may be read-only, or shared by several users).

The root is $XDG_CACHE_HOME/diffneusim, or ~/.cache/diffneusim when XDG_CACHE_HOME is unset. Each library goes in a folder named by a
content tag over its sources, its flags and the compiler (path and --version), so a change to any of them builds anew and a stale build
is never reused. torch's extensions follow TORCH_EXTENSIONS_DIR (torch's own default otherwise).
"""
import os
import pathlib
import shutil
import subprocess


def root():
    x = os.environ.get("XDG_CACHE_HOME")
    r = (pathlib.Path(x) if x else pathlib.Path.home() / ".cache") / "diffneusim"
    r.mkdir(parents=True, exist_ok=True)
    assert os.access(r, os.W_OK), (f"the build cache {r} is not writable: set XDG_CACHE_HOME to a writable folder "
                                   "(diffneusim builds its CPU libraries there, never inside the package)")
    return r


def compiler(cxx):
    """[path, first line of --version] of the C++ compiler, for the build tag"""
    path = shutil.which(cxx)
    assert path is not None, f"the C++ compiler {cxx!r} is not on PATH (diffneusim builds its CPU libraries with it once)"
    ver = subprocess.run([path, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    return [os.path.realpath(path), ver]


def publish(tmp, lib):
    """give the finished build tmp (on the same file system) the name lib, unless another process has named its own meanwhile. That one stays:
    a process may have it loaded, and where the cache is on a network file system, replacing a library that another machine has loaded ends
    the process there with a bus error."""
    try:
        os.link(tmp, lib)
    except FileExistsError:
        pass   # the same sources, flags and compiler: the other build is this one
    os.remove(tmp)


def build_lib(kind, name, sources, cmd):
    """build sources[0] (its includes in the tag) with cmd + ["-o", out] into <root>/<kind>/<tag>/<name> once; return the library path.
    cmd[0] is the compiler. The build lands under a temporary name first (publish), so parallel first runs never load a partial file."""
    from diffneusim._paths import ROOT
    from diffneusim.engine import build_tag as BT
    tag = BT.tag(ROOT, sources, list(cmd[1:]) + compiler(cmd[0]))
    lib = root() / kind / tag / name
    if not lib.exists():
        lib.parent.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_name(f"{name}.{os.getpid()}.tmp")
        subprocess.run(list(cmd) + ["-o", str(tmp)], check=True)
        publish(tmp, lib)
    return lib
