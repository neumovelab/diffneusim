"""Compile mjlab's own G1 entity (actuators, armature, collision cfg applied) and dump the per-joint values."""
import json
import sys

import mujoco
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_ACTION_SCALE, get_g1_robot_cfg
from mjlab.entity import Entity

ent = Entity(get_g1_robot_cfg())
m = ent.spec.compile()
out = {"mujoco": mujoco.__version__, "joints": {}, "geoms": {}, "action_scale": G1_ACTION_SCALE}
for a in range(m.nu):
    j = int(m.actuator_trnid[a][0])
    jn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
    out["joints"][jn] = {"armature": float(m.dof_armature[m.jnt_dofadr[j]]),
                         "gainprm0": float(m.actuator_gainprm[a][0]),
                         "biasprm": [float(x) for x in m.actuator_biasprm[a][:3]],
                         "forcerange": [float(x) for x in m.actuator_forcerange[a]],
                         "forcelimited": int(m.actuator_forcelimited[a]),
                         "damping": float(m.dof_damping[m.jnt_dofadr[j]]),
                         "frictionloss": float(m.dof_frictionloss[m.jnt_dofadr[j]])}
for g in range(m.ngeom):
    gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
    if gn and gn.endswith("_collision"):
        out["geoms"][gn] = {"friction": [float(x) for x in m.geom_friction[g]], "condim": int(m.geom_condim[g]),
                            "priority": int(m.geom_priority[g]), "contype": int(m.geom_contype[g]),
                            "conaffinity": int(m.geom_conaffinity[g])}
out["opt"] = {"timestep": m.opt.timestep, "integrator": int(m.opt.integrator), "cone": int(m.opt.cone)}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("dumped", len(out["joints"]), "actuated joints,", len(out["geoms"]), "collision geoms")
