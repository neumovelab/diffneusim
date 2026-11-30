"""The handles the environment kept for the development tree's earlier CUDA engine, which is not part of DiffNeuSim. Every run steps the
engine env14 installs (E0_ENGINE14=1): its step, activation and fibre equilibrium replace these handles at install, and the walking tasks
assert at run time that nothing reaches them (E0_ENV14_NO_OLD=1). An Absent keeps the plain attributes it is given (the model path) and
stops any call with an error naming it, so a setting that would need the earlier engine fails at once instead of running something else."""


class Absent:
    def __init__(self, what, **attrs):
        self._what = what
        self.__dict__.update(attrs)

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        what = self._what

        def absent(*a, **kw):
            raise AssertionError(f"{what}.{name}: the earlier engine is not part of DiffNeuSim; every run steps the engine env14 installs "
                                 "(E0_ENGINE14=1), so a setting that reaches this has no engine to run on")
        return absent
