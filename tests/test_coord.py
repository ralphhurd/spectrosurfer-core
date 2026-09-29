"""The .COORD reader (SpectroSurfer's, with bruker-mrs's conveniences)."""

import numpy as np
import pytest

from mrs_core.lcmodel.coord import Coord, parse_coord, read_coord

NY = 6


def _synthetic_coord(tmp_path):
    """A minimal .COORD in LCModel's layout, with a known decomposition."""
    ppm = np.linspace(4.3, 0.1, NY)
    background = np.full(NY, 100.0)
    naa = np.array([0.0, 0.0, 50.0, 10.0, 0.0, 0.0])
    glu = np.array([0.0, 20.0, 5.0, 0.0, 0.0, 0.0])
    mm20 = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    fit = background + naa + glu + mm20

    def block(values):
        return "\n".join("  " + "  ".join(f"{v:.5E}" for v in values[i:i + 5])
                         for i in range(0, len(values), 5))

    text = "\n".join([
        " LCModel (Version 6.3-1N)",
        " title",
        f"  {NY} points on ppm-axis = NY",
        block(ppm),
        " NY phased data points follow",
        block(fit + 1.0),                 # data = fit plus a small residual
        " NY points of the fit to the data follow",
        block(fit),
        " NY background values follow",
        block(background),
        " NAA      Conc. = 2.00E+00",
        block(background + naa),          # curves are drawn ON the baseline
        " Glu      Conc. = 4.00E+00",
        block(background + glu),
        " MM20     Conc. = 7.00E+00",
        block(background + mm20),
        "",
    ])
    path = tmp_path / "t.COORD"
    path.write_text(text)
    return path, dict(ppm=ppm, background=background, naa=naa, glu=glu,
                      mm20=mm20, fit=fit)


def test_parses_axes_curves_and_concentrations(tmp_path):
    path, want = _synthetic_coord(tmp_path)
    c = read_coord(path)
    assert c.ppm == pytest.approx(want["ppm"])
    assert c.fit == pytest.approx(want["fit"])
    assert c.background == pytest.approx(want["background"])
    assert set(c.curves) == {"NAA", "Glu", "MM20"}
    assert c.concentrations["Glu"] == pytest.approx(4.0)
    assert c.metabolites == ["NAA", "Glu"]
    assert c.non_metabolites == ["MM20"]


def test_curves_are_drawn_on_the_baseline(tmp_path):
    """Taking a curve as-is would add one copy of the baseline per metabolite."""
    path, want = _synthetic_coord(tmp_path)
    c = read_coord(path)
    assert c.curves["NAA"] == pytest.approx(want["background"] + want["naa"])
    assert c.contribution("NAA") == pytest.approx(want["naa"])


def test_residual_is_a_property_and_the_bruker_names_work(tmp_path):
    path, want = _synthetic_coord(tmp_path)
    c = read_coord(path)
    assert c.residual == pytest.approx(np.ones(NY))          # data = fit + 1
    assert c.baseline is c.background
    assert c.metabolite_fit == pytest.approx(want["fit"] - want["background"])
    assert c.band(4.0, 1.0).sum() == ((want["ppm"] >= 1.0) & (want["ppm"] <= 4.0)).sum()
    assert c.residual_rms(0.0, 5.0) == pytest.approx(1.0)
    assert parse_coord is read_coord
