"""Resolve a `.dnmodel` name to a path, with an `models/archive/` fallback.

One-off parameter-sweep variants live in `models/archive/` (see its README) so the live model set stays
legible. Every `run_config.json` and `env.sh` from a past experiment still names them bare, e.g.
`MYOLEG26_DNMODEL=myoleg26_3d_k500.dnmodel`, so archiving them must not break reproducing those cells --
hence this lookup rather than a bare `models/<name>` join.

Order is deliberate: `models/` wins, so archiving can never shadow a live model of the same name.
"""
from __future__ import annotations

import pathlib

from diffneusim._paths import ROOT as ROOT  # (3a) the repo root
# THE DEFAULT myoLeg26 model (decisions/0033, 2026-09-25): the imitation checkpoint's. Every myoLeg26 entry point that
# picks a model when none is given reads this name; it was myoleg26_3d_kneeexp_g14eq.dnmodel before.
MYOLEG26_DEFAULT = "myoleg26_3d_kneeexp_g14eq_trunkpose_spin_ank30_hip30.dnmodel"
MODELS = ROOT / "models"
ARCHIVE = MODELS / "archive"


def resolve_model(name) -> pathlib.Path:
    """`<name>` -> models/<name>, else models/archive/<name>. An absolute path passes through."""
    p = pathlib.Path(name)
    if p.is_absolute():
        return p
    live = MODELS / p
    if live.exists():
        return live
    arch = ARCHIVE / p
    if arch.exists():
        return arch
    raise FileNotFoundError(
        f"model {name!r} is in neither {MODELS} nor {ARCHIVE}. If a run config names it, the file was "
        "deleted rather than archived -- restore it from git history.")
