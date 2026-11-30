"""Task objects: one of the paper's runs as a named, validated set of settings, its trainer and the trainer's arguments. A task
file selects and configures the tasks this package implements (the paper's); a new task or reward needs a change to the package.

    from diffneusim.tasks import Task
    task = Task.load("walk_x016p1.toml")                      # or Task(name, trainer, settings, args)
    task.run(out="runs/walk_s3")                              # sets the settings, then runs the trainer in this process

A task file (TOML):

    name = "walk_x016p1"
    trainer = "walking"                   # "walking" (diffneusim.train.train_tw14) or "imitation" (diffneusim.train.train14)
    args = ["--tw1-e5", "--tw1-capture", ..., "train", "--envs", "fullbody", "--algos", "sapo", "--n-env", "512", "--seed", "3",
            "--epochs", "2000"]
    [settings]
    D16_BODY = "8989b60e4486_mmfloor_rampsb3l_n6t12"
    E0_MUSCLE_CASE = "{case}"
    ...

Settings are the names in diffneusim.tasks.settings.SETTINGS (every setting the package reads, with its code defaults and read sites).
A task refuses a name that is not there (a typo, or a setting the release removed), and the run refuses to start when the calling shell
already exports any of them, so a run's settings are exactly its task's. Values may name these placeholders, filled at run time:
  {root}  the package directory        {out}   the run directory        {case}  the muscle case directory
  {refs}  the reference clip list    {init}  a starting checkpoint
{case} defaults to the task body's shipped case (models/BODIES.toml: the body FULLBODY_DNMODEL names), and the task's D16_BODY must be
that body's engine build or one of its contact floors.
The run directory receives task.toml (the resolved task) beside the trainer's own records. The trainer runs with the package directory
as its working directory, as the paper's runs ran in their tree's root, so a task's data paths (data/...) resolve there; the paths given
to run() are made absolute first.
"""
import dataclasses
import os
import pathlib
import runpy
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:                                   # Python 3.10 (the GPU hosts' venvs): the same parser, as a package
    import tomli as tomllib

from diffneusim._paths import ROOT
from diffneusim.tasks.settings import SETTINGS, is_setting

TRAINERS = {"walking": "diffneusim.train.train_tw14", "imitation": "diffneusim.train.train14"}
PLACEHOLDERS = ("root", "out", "case", "refs", "init")


@dataclasses.dataclass(frozen=True)
class Task:
    name: str
    trainer: str
    settings: dict
    args: tuple = ()

    def __post_init__(self):
        assert self.trainer in TRAINERS, f"task {self.name}: trainer {self.trainer!r} is not one of {sorted(TRAINERS)}"
        unknown = sorted(k for k in self.settings if not is_setting(k))
        assert not unknown, f"task {self.name}: settings the package does not read: {unknown}"
        bad = sorted(k for k, v in self.settings.items() if not isinstance(v, str))
        assert not bad, f"task {self.name}: setting values are strings (as the environment holds them): {bad}"
        assert all(isinstance(a, str) for a in self.args), f"task {self.name}: args are strings"

    @classmethod
    def load(cls, path):
        d = tomllib.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        extra = sorted(set(d) - {"name", "trainer", "args", "settings", "run_env"})   # run_env: a run's record, not part of the task
        assert not extra, f"{path}: unknown task fields {extra}"
        return cls(d["name"], d["trainer"], dict(d.get("settings", {})), tuple(d.get("args", ())))

    def body(self):
        """the shipped body this task runs (FULLBODY_DNMODEL), checked against its engine build (D16_BODY); None if it names none"""
        from diffneusim.model import body_info, body_of
        f = self.settings.get("FULLBODY_DNMODEL")
        if f is None:
            return None
        name = body_of(ROOT / "models" / f)
        assert name is not None, f"task {self.name}: FULLBODY_DNMODEL {f} is not a shipped body (models/BODIES.toml)"
        b = body_info(name)
        tag = self.settings.get("D16_BODY")
        assert tag is None or tag == b["tag"] or tag in b.get("floors", []),             f"task {self.name}: D16_BODY {tag} is not {name}'s engine build ({b['tag']}) or one of its floors"
        return name

    def resolved(self, **paths):
        """the settings and args with the placeholders filled; a placeholder a value uses but no path gives is an error. {case}
        defaults to the task body's shipped case."""
        given = {"root": str(ROOT), **{k: str(v) for k, v in paths.items() if v is not None}}
        name = self.body()
        if "case" not in given and name is not None:
            from diffneusim.model import body_info
            given["case"] = str(body_info(name)["case"])
        assert set(given) <= set(PLACEHOLDERS), sorted(set(given) - set(PLACEHOLDERS))

        from diffneusim.tasks.paths import resolve
        base, base_args, _, _ = resolve(self.trainer, self.settings, self.args)   # DN_PATH: the fused set (default) or the task's own settings

        def fill(v):
            for p in PLACEHOLDERS:
                tok = "{" + p + "}"
                if tok in v:
                    assert p in given, f"task {self.name}: {v!r} needs the {p!r} path"
                    v = v.replace(tok, given[p])
            return v
        settings, args = {k: fill(v) for k, v in base.items()}, [fill(a) for a in base_args]
        uses = lambda p: any("{" + p + "}" in v for v in [*base.values(), *base_args])
        if "init" in given and not uses("init"):   # a task without {init} (the walking tasks): the warm start goes in as the setting itself
            assert "SUITE_INIT_CKPT" not in settings, f"task {self.name}: sets SUITE_INIT_CKPT itself and has no {{init}}"
            settings["SUITE_INIT_CKPT"] = given["init"]
        unused = [p for p in paths if paths[p] is not None and p not in ("init", "case", "out") and not uses(p)]
        assert not unused, f"task {self.name}: does not use the given {unused} path(s)"
        return settings, args

    def toml(self, settings, args, run_env=None):
        q = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'
        lines = [f"name = {q(self.name)}", f"trainer = {q(self.trainer)}", "args = [" + ", ".join(q(a) for a in args) + "]", "", "[settings]"]
        lines += [f"{k} = {q(v)}" for k, v in sorted(settings.items())]
        if run_env is not None:          # the execution environment the run started in (diffneusim.run_env); ignored when loaded as a task
            lines += ["", "[run_env]"] + [f"{k} = {q(v)}" for k, v in run_env.items()]
        return "\n".join(lines) + "\n"

    def with_settings(self, **overrides):
        """this task with some settings replaced or added (validated as any setting; recorded in the run's task.toml)"""
        return Task(self.name, self.trainer, {**self.settings, **overrides}, self.args)

    def run(self, out, **paths):
        """set this task's settings and run its trainer here (the process's environment is the task's from then on)"""
        inherited = sorted(k for k in os.environ if is_setting(k))
        assert not inherited, f"the shell already sets {inherited}: a task run takes its settings from the task only (unset them first)"
        out = pathlib.Path(out).resolve()
        out.mkdir(parents=True, exist_ok=True)
        paths = {k: (None if v is None else str(pathlib.Path(v).resolve())) for k, v in paths.items()}
        settings, args = self.resolved(out=out, **paths)
        os.environ.update(settings)
        from diffneusim.run_env import describe as env_line, run_env
        renv = run_env()                 # after the settings are set; it initializes no CUDA context (the GPU name comes from nvidia-smi)
        (out / "task.toml").write_text(self.toml(settings, args, renv), encoding="utf-8")
        print(env_line(renv), flush=True)
        hb = settings.get("LEARN_HEARTBEAT")
        if hb:
            pathlib.Path(hb).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(hb).touch()
        from diffneusim.tasks.paths import describe, resolve
        _, _, add, add_args = resolve(self.trainer, self.settings, self.args)
        print(describe(settings["DN_PATH"], add, add_args), flush=True)
        sys.argv = [TRAINERS[self.trainer].rsplit(".", 1)[1]] + args
        print(f"[task] {self.name}: {len(settings)} settings, trainer {TRAINERS[self.trainer]}, out {out}", flush=True)
        os.chdir(ROOT)
        runpy.run_module(TRAINERS[self.trainer], run_name="__main__", alter_sys=True)
