"""The run's execution environment, recorded and printed at start: what bitwise reproduction of a run depends on beyond its settings.

A paper-exact run is bit for bit with the paper's own only on the same GPU model, the same CPU thread count (CPU reductions chunk by
OMP_NUM_THREADS: 6 vs 8 threads changed an imitation run's trajectory in the release check), the same compile-cache state (two walking runs from
separate cold caches differed after one update) and the same library versions; elsewhere it agrees to rounding at first and then
diverges, as any rerun does. The cache state is not recorded here (its kernel choices are made once, partly by timing).

run_env() reads without changing the process: no CUDA context is created (the GPU name comes from nvidia-smi) and the thread count
is the environment's, as torch will read it.
"""
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess


def _version(dist):
    return importlib.metadata.version(dist) if importlib.util.find_spec(dist) is not None else "absent"


def run_env():
    """{name: value} of the execution environment (all strings)"""
    smi = shutil.which("nvidia-smi")
    gpu = (subprocess.run([smi, "--query-gpu=name,driver_version", "--format=csv,noheader", "--id=0"], capture_output=True, text=True,
                          check=True).stdout.strip() if smi else "none (no nvidia-smi)")
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
    cxx = os.environ.get("CXX")                      # a record (conda's compiler packages export it), not a task setting
    cxx_path = shutil.which(cxx or "c++")
    cxx_ver = (subprocess.run([cxx_path, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
               if cxx_path else "not found")
    import torch                         # import only: torch.version.cuda creates no CUDA context
    return {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset (torch's default: the core count)"),
        "gpu": gpu + ("" if cuda_env is None else f" (CUDA_VISIBLE_DEVICES={cuda_env}; the name is device 0's)"),
        "torch": _version("torch"),
        "triton": _version("triton"),
        "cuda": f"{torch.version.cuda} (torch's build); toolkit CUDA_HOME={os.environ.get('CUDA_HOME', 'unset')}",
        "python": platform.python_version(),
        "cxx": f"CXX={cxx if cxx is not None else 'unset'}; {cxx_path or (cxx or 'c++')} ({cxx_ver})",
    }


def describe(env):
    return "[run_env] " + ", ".join(f"{k}={v}" for k, v in env.items())
