"""DiffNeuSim's records and viewer: write_record(body, states, out) turns simulated states into a record (.dnrec) and
view(path) opens a record or a body (see diffneusim.viz.record). The interactive viewer: python -m diffneusim.viz.viewer."""
from diffneusim.viz.record import view, write_record

__all__ = ["write_record", "view"]
