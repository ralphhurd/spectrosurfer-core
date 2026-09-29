"""HSVD residual-water removal: carrier water goes, off-carrier metabolites stay."""

from __future__ import annotations

import numpy as np
import pytest

from mrs_core.water import hsvd_water, remove_water


def _fid(sw=5000.0, n=2048):
    t = np.arange(n) / sw
    water = 100.0 * np.exp(-t / 0.02)                      # broad, at the carrier
    metab = 10.0 * np.exp(2j * np.pi * 200.0 * t) * np.exp(-t / 0.10)  # 200 Hz off
    return water + metab, water, metab, sw, n


def _peak(fid, sw, f0):
    n = len(fid)
    spec = np.fft.fftshift(np.fft.fft(fid))
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sw))
    return abs(spec[np.argmin(np.abs(freqs - f0))])


def test_removes_carrier_water_keeps_off_carrier_metabolite():
    fid, water, metab, sw, n = _fid()
    clean = remove_water(fid, sw)
    # water at the carrier is gone
    assert _peak(clean, sw, 0.0) < 0.05 * _peak(fid, sw, 0.0)
    # the 200 Hz metabolite is essentially untouched
    assert _peak(clean, sw, 200.0) > 0.9 * _peak(fid, sw, 200.0)


def test_water_estimate_is_the_carrier_component():
    fid, water, metab, sw, n = _fid()
    est = hsvd_water(fid, sw)
    # the estimate matches the true water far better than it matches the metab
    assert np.linalg.norm(est - water) < 0.1 * np.linalg.norm(water)


def test_grid_shape_is_preserved_and_rows_are_independent():
    fid, *_rest, sw, n = _fid()
    grid = np.stack([fid, 3.0 * fid, np.zeros(n, complex)])   # (3, n)
    out = remove_water(grid, sw)
    assert out.shape == grid.shape
    # scaling a row scales its cleaned output (linearity of the same fit)
    assert np.allclose(out[1], 3.0 * out[0], rtol=1e-6, atol=1e-6)


def test_all_zero_fid_is_returned_unchanged():
    z = np.zeros(2048, complex)
    assert np.allclose(remove_water(z, 5000.0), z)


def test_cutoff_controls_what_counts_as_water():
    fid, water, metab, sw, n = _fid()
    # a cutoff below the metabolite but above water keeps the metabolite;
    # a cutoff above it would (wrongly) eat it -- verify the knob bites.
    keep = remove_water(fid, sw, cutoff_hz=50.0)
    eat = remove_water(fid, sw, cutoff_hz=300.0)
    assert _peak(keep, sw, 200.0) > 0.9 * _peak(fid, sw, 200.0)
    assert _peak(eat, sw, 200.0) < 0.5 * _peak(fid, sw, 200.0)


def test_joint_fit_does_not_eat_a_line_next_to_the_water():
    """Real signal near the water (NAA's 4.38 ppm CH sits ~40 Hz upfield) must
    keep its own term. The old water-only ('kept') fit projected it onto the
    water basis and subtracted it -- the 4.2-4.4 ppm undershoot."""
    sw, n = 5000.0, 2048
    t = np.arange(n) / sw
    water = 100.0 * np.exp(-t / 0.03)
    near = 3.0 * np.exp(2j * np.pi * 42.0 * t) * np.exp(-t / 0.08)   # inside the 50 Hz band
    far = 10.0 * np.exp(2j * np.pi * 345.0 * t) * np.exp(-t / 0.10)
    fid = water + near + far
    joint = remove_water(fid, sw, fit="joint", cutoff_hz=30.0)
    kept = remove_water(fid, sw, fit="kept", cutoff_hz=30.0)
    # water goes either way, the far metabolite stays either way
    for clean in (joint, kept):
        assert _peak(clean, sw, 0.0) < 0.05 * _peak(fid, sw, 0.0)
        assert _peak(clean, sw, 345.0) > 0.9 * _peak(fid, sw, 345.0)
    # the near line survives the joint fit
    assert _peak(joint, sw, 42.0) > 0.8 * _peak(near, sw, 42.0)


def test_unknown_fit_is_rejected():
    fid, *_ = _fid()
    with pytest.raises(ValueError, match="unknown HSVD fit"):
        hsvd_water(fid, 5000.0, fit="wishful")
