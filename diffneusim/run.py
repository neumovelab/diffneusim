"""Run a task file: python -m diffneusim.run TASK.toml --out DIR [--case DIR] [--refs FILE] [--init CKPT] [--set KEY=VALUE ...]"""
import argparse

from diffneusim.tasks import Task


def main():
    ap = argparse.ArgumentParser(description="run a DiffNeuSim task file (settings + trainer)")
    ap.add_argument("task", help="the task file (.toml)")
    ap.add_argument("--out", required=True, help="the run directory")
    ap.add_argument("--case", help="the muscle case directory ({case}); default: the task body's shipped case")
    ap.add_argument("--refs", help="the reference clip list ({refs})")
    ap.add_argument("--init", help="a starting checkpoint ({init})")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="replace or add one setting (e.g. a shorter stop for a check run); recorded in the run's task.toml")
    a = ap.parse_args()
    over = dict(kv.split("=", 1) for kv in a.set)
    assert all("=" in kv for kv in a.set), a.set
    Task.load(a.task).with_settings(**over).run(a.out, case=a.case, refs=a.refs, init=a.init)


if __name__ == "__main__":
    main()
