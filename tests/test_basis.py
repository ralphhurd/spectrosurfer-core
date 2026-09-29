"""Reading an LCModel ``.basis``.

The load-bearing fact is that the file stores **spectra, not FIDs**. Getting
that backwards does not raise — it produces a broad, structureless signal that
LCModel fits almost entirely to macromolecules and lipids, reporting the real
metabolite at a few percent of its amplitude. Plausible garbage is worse than a
crash, so the peak positions are asserted directly.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mrs_core.basis import read_basis, resample

BASIS = Path(os.environ.get(
    "MRSI_TEST_BASIS",
    Path.home() / "Desktop/local_lcmodel/basis-sets"
    / "slaser_30ms_37c_no_mm_pol_Oct_22.basis",
))

pytestmark = pytest.mark.skipif(
    not BASIS.exists(), reason=f"basis not found at {BASIS}"
)

#: Where the dominant peak of each metabolite sits, in ppm. Tolerances are loose
#: enough for multiplet structure and tight enough to catch a domain confusion,
#: which throws peaks by whole ppm.
KNOWN_PEAKS = {"NAA": 2.01, "Cre": 3.03, "GPC": 3.21, "Lac": 1.33, "MYO": 3.56}


@pytest.fixture(scope="module")
def basis():
    return read_basis(BASIS)


def _peak_ppm(spectrum, hzppm, badelt, water_ppm=4.7):
    freqs = np.fft.fftshift(np.fft.fftfreq(len(spectrum), badelt))
    ppm = water_ppm - freqs / hzppm
    mag = np.abs(np.fft.fftshift(spectrum))
    window = (ppm > 0.3) & (ppm < 4.3)
    return ppm[window][np.argmax(mag[window])]


def test_header_and_metabolite_set(basis):
    assert len(basis.metabolites) == 23  # the study's "23 measured metabolites"
    assert basis.ndatab == 16384
    assert basis.badelt == pytest.approx(1e-4)
    assert basis.hzppm == pytest.approx(127.765, abs=0.01)
    # -CrCH2, the MMs and the lipids are LCModel's own simulated components and
    # are deliberately NOT here — this basis is the "no_mm" one.
    assert "-CrCH2" not in basis.metabolites
    assert not any(m.startswith(("MM", "Lip")) for m in basis.metabolites)


def test_stored_array_is_a_spectrum_not_a_fid(basis):
    """The one that costs an afternoon if assumed the other way round."""
    for name, expected in KNOWN_PEAKS.items():
        got = _peak_ppm(basis.metabolites[name].spectrum, basis.hzppm, basis.badelt)
        assert got == pytest.approx(expected, abs=0.08), name

    # Treating it as a FID puts the signal on the wrong side of the carrier
    # entirely — the failure mode this test exists to catch.
    fid_reading = np.fft.fft(basis.metabolites["NAA"].spectrum)
    freqs = np.fft.fftshift(np.fft.fftfreq(basis.ndatab, basis.badelt))
    ppm = 4.7 - freqs / basis.hzppm
    mag = np.abs(np.fft.fftshift(fid_reading))
    assert mag[ppm > 4.7].sum() > 100 * mag[ppm < 4.7].sum()


def test_fid_round_trips_the_spectrum(basis):
    m = basis.metabolites["NAA"]
    assert np.fft.fft(m.fid) == pytest.approx(m.spectrum, rel=1e-9, abs=1e-6)


def test_resample_preserves_peak_position(basis):
    """Bandwidth by windowing, duration by truncation — peaks must not move."""
    fids = basis.resample(2e-4, 4096)
    for name, expected in KNOWN_PEAKS.items():
        got = _peak_ppm(np.fft.fft(fids[name]), basis.hzppm, 2e-4)
        assert got == pytest.approx(expected, abs=0.08), name
    assert fids["NAA"].shape == (4096,)


def test_resample_refuses_to_invent_bandwidth(basis):
    with pytest.raises(ValueError, match="invent bandwidth"):
        resample(basis.metabolites["NAA"].spectrum, 1e-4, 5e-5, 4096)


def test_resample_refuses_a_too_short_basis(basis):
    with pytest.raises(ValueError, match="too short"):
        resample(basis.metabolites["NAA"].spectrum, 1e-4, 2e-4, 16384)
