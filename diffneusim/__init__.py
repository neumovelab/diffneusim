"""DiffNeuSim: a differentiable musculoskeletal simulator on the GPU (the engine). The API (diffneusim.api) loads on first use, so
importing the package reads no option: Model, Data, Options, reset, equilibrate, step, Tape, diff, kinematics, contact_query,
save_fibre_state, load_fibre_state, rom_excess, project_rom, compiled_options, settings."""

_API = ("Model", "Data", "Options", "reset", "equilibrate", "step", "Tape", "diff", "kinematics", "contact_query", "save_fibre_state",
        "load_fibre_state", "rom_excess", "project_rom", "compiled_options", "settings")


def get_include():
    """the include directories of the engine's extension interface (as MuJoCo ships mujoco.h): a CUDA extension outside the engine
    (the fused reward node of diffneusim-experiments, whose reward and observation headers are its own) builds against these and nothing
    else. The interface headers, relative to the first one: the body build's soft/gpu/generated/body_<build>.cuh and
    soft/gpu/generated/x14_soft_<build>.cuh (with what they include), and the kinematic tree's adjoint headers soft/x14adj/*.h. The
    engine holds no task or reward code."""
    from diffneusim._paths import ROOT
    return [str(ROOT / "core"), str(ROOT / "core" / "include")]


def __getattr__(name):
    if name in _API:
        from diffneusim import api
        return getattr(api, name)
    raise AttributeError(f"module 'diffneusim' has no attribute {name!r}")
