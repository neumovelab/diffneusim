import sys

from unittest.mock import Mock

import pytest

from diffneusim.model import body_path
from diffneusim.viz import viewer


@pytest.mark.parametrize("selector", [["M356C-SRC"], ["--model", "M356C-SRC"]])
def test_viewer_accepts_shipped_body_name(monkeypatch, selector):
    run_window = Mock()
    monkeypatch.setattr(viewer, "_run_window", run_window)
    monkeypatch.setattr(sys, "argv", ["viewer", *selector, "--sim", "--hang"])

    viewer.main()

    run_window.assert_called_once()
    assert run_window.call_args.args[0] == str(body_path("M356C-SRC"))
    assert run_window.call_args.kwargs["start_sim"] is True
    assert run_window.call_args.kwargs["start_hang"] == 0.30


def test_viewer_lists_shipped_body_names_and_model_stems(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["viewer", "--list"])

    viewer.main()

    lines = capsys.readouterr().out.splitlines()
    assert "  M356C-SRC" in lines
    assert f"  {body_path('M356C-SRC').stem}" in lines
