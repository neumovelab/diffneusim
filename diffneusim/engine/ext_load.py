"""The engine's extension loader: torch.utils.cpp_extension.load without an endless wait on a dead build's lock.

torch builds an extension under a file lock (FileBaton: <build directory>/lock, created when the build starts, removed when it ends)
and every other process that wants the same build spins on that file with no limit. A build killed part way (a job stopped, a
machine's memory limit) leaves the lock behind, and every later load of that build then waits forever without a word. Here the
builder renews its lock's time for as long as it builds: where machines share the build directory, that shows a live build on
another one, whose process cannot be seen. And:
  orphan   no live process holds the lock (FileBaton keeps the lock's file descriptor open while it builds; also a process working in
           the build directory, or a compiler naming it) and it was not renewed for DIFFNEUSIM_EXT_LOCK_ORPHAN_S (300 s): removed
           with a warning naming it before the lock is taken, so this load takes it and builds
  held     a live holder, or a lock that is being renewed: waited on for as long as it lives (a build on a CPU node takes up to about
           40 min), the holders on this machine named every DIFFNEUSIM_EXT_LOCK_LOG_S (180 s)
  unknown  no holder can be identified (no /proc, or a young lock with none) and the lock unchanged for DIFFNEUSIM_EXT_LOCK_WAIT_S
           (1800 s): RuntimeError naming the lock
Where processes cannot be listed (no /proc), a lock is never taken for an orphan. Nothing a build or a
result depends on changes: only how long a load can wait, and what it does with a dead build's lock.
"""
import os
import pathlib
import threading
import time
import warnings

COMPILERS = ("ninja", "nvcc", "cc1plus", "c++", "g++", "cicc", "ptxas", "cl.exe")


def holders(build_dir):
    """the live processes that hold the build's lock or work on its build: [(pid, why)]; None where processes cannot be listed"""
    proc = pathlib.Path("/proc")
    if not proc.is_dir():
        return None
    bd = os.path.realpath(build_dir)
    lock = os.path.join(bd, "lock")
    out = []
    for d in proc.glob("[0-9]*"):
        if int(d.name) == os.getpid():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            cwd = os.path.realpath(d / "cwd")
            fds = [os.readlink(f) for f in (d / "fd").iterdir()]
        except OSError:
            continue
        if lock in fds:
            out.append((int(d.name), f"holds the lock: {cmd[:80]}"))
        elif cwd == bd or cwd.startswith(bd + os.sep):
            out.append((int(d.name), f"works in the build: {cmd[:80]}"))
        elif cmd and os.path.basename(cmd.split()[0]) in COMPILERS and bd in cmd:
            out.append((int(d.name), f"builds it: {cmd[:80]}"))
    return out


def orphan_age():
    return float(os.environ.get("DIFFNEUSIM_EXT_LOCK_ORPHAN_S", 300))


def keep_fresh(lock, done):
    """renews the lock's time five times per orphan age until `done` is set"""
    while not done.wait(orphan_age() / 5):
        os.utime(lock)


def clear_orphan(lock):
    """removes the lock if it is an orphan (no live holder, not renewed for the orphan age), with a warning; True if it did"""
    orphan_s = orphan_age()
    try:
        age = time.time() - os.stat(lock).st_mtime
    except FileNotFoundError:
        return False
    if age < orphan_s or holders(os.path.dirname(lock)) != []:
        return False
    try:
        os.remove(lock)
    except FileNotFoundError:
        return False
    warnings.warn(f"diffneusim: removed an orphan extension build lock {lock} ({age / 60:.0f} min old, no live process holds it or "
                  f"builds there: a build stopped part way left it)", stacklevel=3)
    return True


def wait_for(lock, poll=0.1):
    """returns once the lock is gone. While a live process holds it the wait goes on (a build on a CPU node takes up to about 40 min),
    the holders named every DIFFNEUSIM_EXT_LOCK_LOG_S (180 s); RuntimeError only when no holder can be identified and the lock has
    not changed for DIFFNEUSIM_EXT_LOCK_WAIT_S (1800 s): where processes cannot be listed, or a young lock no live process holds"""
    wait_s = float(os.environ.get("DIFFNEUSIM_EXT_LOCK_WAIT_S", 1800))
    log_s = float(os.environ.get("DIFFNEUSIM_EXT_LOCK_LOG_S", 180))
    t0 = time.time()
    last_scan, last_log, quiet_since, seen = -1e18, t0, t0, None
    while os.path.exists(lock):
        now = time.time()
        if now - last_scan >= min(5.0, wait_s / 4):
            last_scan = now
            h = holders(os.path.dirname(lock))
            try:
                st = os.stat(lock)
            except FileNotFoundError:
                return
            sig = (st.st_mtime, st.st_ino)
            if h or sig != seen:                 # a live holder, or the lock changed: not stale
                quiet_since, seen = now, sig
            if h and now - last_log >= log_s:
                last_log = now
                warnings.warn(f"diffneusim: waiting {(now - t0) / 60:.0f} min on the extension build lock {lock}, held by "
                              + "; ".join(f"pid {p} ({w})" for p, w in h), stacklevel=3)
            if not h and now - quiet_since > wait_s:
                who = "no live holder" if h == [] else "holders unknown (no /proc)"
                raise RuntimeError(f"diffneusim: the extension build lock {lock} has not changed for {wait_s:.0f} s and no process "
                                   f"holding it can be identified ({who}). Remove it if no build of this extension is running.")
        time.sleep(poll)


def _bounded_baton():
    from torch.utils.file_baton import FileBaton

    class BoundedBaton(FileBaton):
        def try_acquire(self):
            # an orphan is cleared before torch's exclusive create, so this process takes the lock and builds (a wait would return
            # to an import of a build no process made)
            clear_orphan(self.lock_file_path)
            got = super().try_acquire()
            if got:
                self.done = threading.Event()
                self.beat = threading.Thread(target=keep_fresh, args=(self.lock_file_path, self.done), daemon=True)
                self.beat.start()
            return got

        def release(self):
            self.done.set()
            self.beat.join()
            super().release()

        def wait(self):
            wait_for(self.lock_file_path, self.wait_seconds)

    return BoundedBaton


def load(*args, **kwargs):
    """torch.utils.cpp_extension.load, its build lock waited on with the bound above"""
    import torch.utils.cpp_extension as ce
    orig = ce.FileBaton
    ce.FileBaton = _bounded_baton()
    try:
        return ce.load(*args, **kwargs)
    finally:
        ce.FileBaton = orig
