"""The phantom's Voigt lineshape.

An analytic width formula that is never checked against an actual transform is
a formula, not a measurement — so the central test applies the apodisation to a
delta and measures the FWHM that comes out.
"""

from __future__ import annotations

import numpy as np
import pytest

from mrs_core import lineshape
from mrs_core.lineshape import (
    METABOLITE_T2_HZ,
    VOIGT_TARGETS_PPM,
    apodisation,
    gaussian_for_target,
    measured_fwhm,
    voigt_fwhm,
)

HZPPM = 127.798625  # testcsi53's measured field
DWELL = 2e-4
POINTS = 4096


def test_targets_bracket_the_observed_range():
    """0.04-0.06 were added because the data lives there.

    testcsi53 runs a median of 0.048 ppm and a centre voxel of 0.057; the
    original 0.02/0.03/0.07/0.09 stepped straight over both.
    """
    assert VOIGT_TARGETS_PPM == (0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.09)
    assert min(VOIGT_TARGETS_PPM) < 0.048 < max(VOIGT_TARGETS_PPM)
    # No gap wider than 0.02 ppm anywhere across the observed range, so the
    # curve is read off samples rather than interpolated where it is used.
    inner = [p for p in VOIGT_TARGETS_PPM if 0.02 <= p <= 0.09]
    assert max(np.diff(inner)) <= 0.02 + 1e-9


def test_gaussian_inverts_the_voigt_width():
    for target_ppm in VOIGT_TARGETS_PPM:
        target_hz = target_ppm * HZPPM
        gaussian = gaussian_for_target(target_hz)
        assert voigt_fwhm(METABOLITE_T2_HZ, gaussian) == pytest.approx(target_hz)


def test_a_target_narrower_than_the_lorentzian_is_refused():
    """No amount of Gaussian broadening makes a line narrower."""
    with pytest.raises(ValueError, match="unreachable"):
        gaussian_for_target(0.5 * METABOLITE_T2_HZ)


@pytest.mark.parametrize("target_ppm", VOIGT_TARGETS_PPM)
def test_apodisation_delivers_the_width_it_promises(target_ppm):
    """Apodise a delta and measure what comes back."""
    weights = apodisation(POINTS, DWELL, target_ppm=target_ppm, hzppm=HZPPM)
    # The real part: linewidth is defined on the absorption line, and the
    # magnitude spectrum of a one-sided FID is ~1.7x wider than its Gaussian.
    spectrum = np.fft.fftshift(np.fft.fft(weights)).real
    freqs = np.fft.fftshift(np.fft.fftfreq(POINTS, DWELL))
    got = measured_fwhm(spectrum, freqs)
    assert got == pytest.approx(target_ppm * HZPPM, rel=0.05)


def test_apodisation_is_monotonic_in_the_target():
    """A wider target must not produce a narrower line."""
    widths = []
    freqs = np.fft.fftshift(np.fft.fftfreq(POINTS, DWELL))
    for target_ppm in VOIGT_TARGETS_PPM:
        w = apodisation(POINTS, DWELL, target_ppm=target_ppm, hzppm=HZPPM)
        widths.append(measured_fwhm(np.fft.fftshift(np.fft.fft(w)).real, freqs))
    assert widths == sorted(widths)


def test_apodisation_starts_at_unity():
    """t=0 must be untouched, or the phantom's amplitudes are scaled."""
    w = apodisation(POINTS, DWELL, target_ppm=0.05, hzppm=HZPPM)
    assert w[0] == pytest.approx(1.0)
    assert np.all(np.diff(w) <= 0)  # decays monotonically


# --- T2* is shared between metabolites and the non-metabolite background ---
#
# RH: "MMs and Lips are chemical shift dispersions and T2. T2* is the constant
# between metabolites and MMs and Lips." So the swept Gaussian applies to
# everything in the voxel; the 1.25 Hz metabolite Lorentzian does not.

def test_gaussian_weights_carry_no_lorentzian():
    """The background must not be given metabolite T2 on top of its own."""
    n, dwell = 512, 2e-4
    g = lineshape.gaussian_weights(n, dwell, gaussian_hz=8.0)
    full = lineshape.apodisation(n, dwell, target_ppm=0.09, hzppm=127.8)
    assert g[0] == pytest.approx(1.0)
    # A pure Gaussian is flat to first order at t=0; a Lorentzian is not.
    assert g[1] > full[1]
    assert np.all(np.diff(g) <= 0)


def test_incremental_gaussian_reaches_the_target_when_measured():
    """Not just the formula — broaden a real line and measure what comes out."""
    n, dwell, hzppm = 4096, 2e-4, 127.8
    freqs = np.fft.fftshift(np.fft.fftfreq(n, dwell))
    t = np.arange(n) * dwell

    existing_ppm = 0.0565                      # the testcsi53 truth's own width
    g0 = lineshape.gaussian_for_target(existing_ppm * hzppm)
    start = (np.exp(-np.pi * lineshape.METABOLITE_T2_HZ * t)
             * np.exp(-((np.pi * g0 * t) ** 2) / (4.0 * np.log(2.0))))

    for target in (0.06, 0.07, 0.09):
        extra = lineshape.incremental_gaussian(existing_ppm, target, hzppm=hzppm)
        fid = start * lineshape.gaussian_weights(n, dwell, gaussian_hz=extra)
        got = lineshape.measured_fwhm(np.fft.fftshift(np.fft.fft(fid)).real,
                                      freqs) / hzppm
        assert got == pytest.approx(target, rel=0.02)


def test_a_target_narrower_than_the_truth_is_refused():
    """Apodisation only broadens. RH's 0.02-0.05 arm needs a narrower truth.

    The testcsi53 9x9 sum measures 0.0565 ppm, so five of the seven requested
    sweep points are unreachable from it — a fact that must surface as an error,
    not as a phantom quietly simulated at the wrong linewidth.
    """
    for target in (0.02, 0.03, 0.04, 0.05):
        with pytest.raises(ValueError, match="only broadens"):
            lineshape.incremental_gaussian(0.0565, target, hzppm=127.8)
