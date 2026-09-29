"""Plot conversion: PNG and PDF must agree about which way is up.

LCModel writes landscape PostScript. ``-dAutoRotatePages=/None`` stops
Ghostscript guessing, but it does not say which orientation to use — without an
explicit ``Orientation`` the PDF comes out rotated 90 degrees anticlockwise
while the PNG (which had the directive) is upright. The two paths disagreeing
is the bug this pins.
"""

from __future__ import annotations

from pathlib import Path

from mrs_core.lcmodel import plots

ORIENTATION = "<</Orientation 1>> setpagedevice"


def _capture(monkeypatch) -> list[list[str]]:
    """Record the Ghostscript command lines instead of running Ghostscript."""
    calls: list[list[str]] = []

    def fake_run(args):
        calls.append(list(args))
        for arg in args:  # ps_to_png checks its output really appeared
            if arg.startswith("-sOutputFile="):
                Path(arg.split("=", 1)[1]).write_bytes(b"")

    monkeypatch.setattr(plots, "ghostscript", lambda: "/usr/bin/gs")
    monkeypatch.setattr(plots, "_run", fake_run)
    return calls


def test_pdf_and_png_use_the_same_orientation(tmp_path, monkeypatch):
    calls = _capture(monkeypatch)
    ps = tmp_path / "fit.PS"
    ps.write_text("%!PS\n")

    plots.ps_to_png(ps, tmp_path / "fit.png")
    plots.ps_to_pdf(ps, tmp_path / "fit.pdf")

    for args in calls:
        assert ORIENTATION in args
        assert "-dAutoRotatePages=/None" in args
        # The directive has to be inside a -c/-f pair or Ghostscript reads it as
        # a filename.
        assert args[args.index(ORIENTATION) - 1] == "-c"
        assert args[args.index(ORIENTATION) + 1] == "-f"


def test_portrait_is_reachable(tmp_path, monkeypatch):
    """A future LCModel could emit portrait; the override must exist."""
    calls = _capture(monkeypatch)
    ps = tmp_path / "fit.PS"
    ps.write_text("%!PS\n")

    plots.ps_to_pdf(ps, tmp_path / "fit.pdf", landscape=False)
    assert ORIENTATION not in calls[0]
