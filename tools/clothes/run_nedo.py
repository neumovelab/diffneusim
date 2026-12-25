"""Solve the clothes of a scene made by clothes.py. Runs in the environment of NeDO's own checkout, which it takes as it is:

    python run_nedo.py NEDO WORK [--iterations 20] [--weights FILE]

Hems are sewn double here: two layers bend 2^3 = 8 times harder than one and weigh twice as much."""
import argparse
import dataclasses
import os
import pathlib
import runpy
import sys

import numpy as np

STEP = 1.0 / 300.0                                     # [s] of NeDO's time step
SETTINGS = """base_config: {nedo}/config.yaml
sequence: {work}
material:
  cloth_friction: 0.6
solver:
  iterations: {iterations}
attachment_stiffness: 1000.0
deformable_body:
  target_stiffness: 100.0
  membrane_stiffness: 800.0
  regularization: membrane
  query_radius_scale: 1.2
save_stride: {stride}
check_stride: 60
"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nedo", type=pathlib.Path)
    ap.add_argument("work", type=pathlib.Path)
    ap.add_argument("--weights", default="checkpoints/2026-12-05.pt", help="NeDO's weights, from its folder; these are the ones tried here")
    ap.add_argument("--iterations", type=int, default=20)
    a = ap.parse_args()
    nedo, work = a.nedo.resolve(), a.work.resolve()
    with np.load(work / "body.npz") as z:
        dt = float(z["timestamps"][1] - z["timestamps"][0])
    stride = round(dt / STEP)
    assert abs(stride * STEP - dt) < 1e-6, f"the record's step of {dt} s is no multiple of the solver's 1/300 s"
    with np.load(work / "garment.npz") as z:
        hem = z["hem"]
    (work / "nedo.yaml").write_text(SETTINGS.format(nedo=nedo.as_posix(), work=work.as_posix(), iterations=a.iterations, stride=stride))
    os.chdir(nedo)
    sys.path.insert(0, str(nedo))
    import nedo.model as model
    import torch
    build = model.ModelBuilder.build

    def sewn(self, *args, **more):
        m = build(self, *args, **more)
        assert len(m.vertex_mass) == len(hem), (len(m.vertex_mass), len(hem))
        double = torch.as_tensor(hem, device=m.vertex_mass.device)
        bends = double[m.bending_indices.long()].all(dim=1)
        return dataclasses.replace(m, bending_weight=torch.where(bends, 8.0, 1.0) * m.bending_weight, vertex_mass=torch.where(double, 2.0, 1.0) * m.vertex_mass)

    model.ModelBuilder.build = sewn
    sys.argv = ["infer.py", "--config", str(work / "nedo.yaml"), "--weights", a.weights, "--output", str(work / "out")]
    runpy.run_path("infer.py", run_name="__main__")
