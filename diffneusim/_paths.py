"""The package directory: the engine's CUDA sources (core/, bindings/), the bodies (models/), the reference data (data/) and the vendored
code (third_party/) ship inside it, so an installed package and a clone read the same files."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
