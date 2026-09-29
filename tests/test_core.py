"""ECC, alignment, PWS, QC and .RAW -- the array functions moved into the core."""

import numpy as np
import pytest

from mrs_core import __version__
from mrs_core.align import align_frames, align_frequency, align_phase, coherence, frame_frequencies
from mrs_core.ecc import phase_from_water, phase_model, water_hold_index, water_reference
from mrs_core.lcmodel.raw import read_raw, write_raw
from mrs_core.qc import lineshape_ratio, water_fwhm_ppm
from mrs_core.water import pure_water_subtraction, residual_fraction

SW = 5000.0
N = 2048
T = np.arange(N) / SW


def _fid(freq_hz=0.0, t2_s=0.05, amp=1.0, phase=0.0):
    return amp * np.exp(2j * np.pi * freq_hz * T - T / t2_s + 1j * phase)


def test_version():
    assert __version__ == "0.1.0"


class TestECC:
    def test_the_taper_does_not_ring_at_the_cutoff(self):
        # Brick-wall isolation of a line straddling the cutoff rings; the taper doesn't.
        fid = _fid(0.0, 0.02) + 0.3 * _fid(-400.0, 0.05)
        brick = np.abs(np.fft.fft(water_reference(fid, SW, 40.0, shape="brick")))
        taper = np.abs(np.fft.fft(water_reference(fid, SW, 40.0, shape="taper")))
        f = np.abs(np.fft.fftfreq(N, 1 / SW))
        assert taper[f > 70].max() < 1e-6 * taper.max()
        assert brick[f > 40].max() < 1e-10 * brick.max()      # zero to round-off

    def test_phase_model_is_smooth_and_follows_an_eddy_phase(self):
        true = 0.2 + 2 * np.pi * 2.0 * T + 0.5 * np.exp(-T / 0.01)
        water = np.exp(-T / 0.03 + 1j * true)
        model = phase_model(water, SW)
        ok = np.abs(water) > 0.05
        assert np.max(np.abs(model[ok] - true[ok])) < 1e-4

    def test_phase_model_is_nd(self):
        w = np.stack([_fid(1.0), _fid(-2.0)])
        assert phase_model(w, SW).shape == w.shape

    def test_linear_extrapolation_continues_the_slope(self):
        water = _fid(3.0, 0.01)
        ph = phase_from_water(water, extrapolation="linear")
        i = water_hold_index(water)
        assert i < N
        slope = np.diff(ph[-50:]).mean()
        assert slope == pytest.approx(2 * np.pi * 3.0 / SW, rel=1e-3)


class TestAlign:
    def test_phase_alignment_and_the_bruker_alias(self):
        frames = np.stack([_fid(phase=p) for p in (0.0, 0.8, -1.1, 2.0)])
        assert coherence(frames) < 0.9
        assert coherence(align_frames(frames)) == pytest.approx(1.0)
        assert align_phase is align_frames

    def test_frequency_offsets_are_recovered_about_the_median(self):
        offsets = np.array([-2.0, 0.0, 1.0, 3.0])
        frames = np.stack([_fid(f, 0.1) for f in offsets])
        est = frame_frequencies(frames, SW)
        # the lag-one estimator is slightly biased by the 40 Hz low-pass edge
        assert est - np.median(est) == pytest.approx(offsets - np.median(offsets), abs=0.15)
        aligned = align_frequency(frames, SW)
        est2 = frame_frequencies(aligned, SW)
        assert np.ptp(est2) < 0.1 * np.ptp(est)


class TestPWS:
    def _pair(self):
        metab = 0.02 * _fid(-800.0, 0.05)
        water = _fid(0.0, 0.04)
        return metab + 0.03 * water, water + metab

    def test_residual_fraction(self):
        s, w = self._pair()
        assert residual_fraction(s, w, SW) == pytest.approx(0.03, rel=0.05)

    def test_complex_and_closed_form_both_remove_the_water(self):
        s, w = self._pair()
        for band in (55.0, None):
            out, before, after = pure_water_subtraction(s, w, SW, band_hz=band)
            assert before == pytest.approx(0.03, rel=0.05)
            assert after < 0.002

    def test_closed_form_is_brukers_beta(self):
        s, w = self._pair()
        out, before, _ = pure_water_subtraction(s, w, SW, band_hz=None)
        beta = before / (1.0 - before)
        assert np.array_equal(out, s - beta * (w - s))


class TestQC:
    def test_water_fwhm_and_lineshape_ratio(self):
        hzppm = 127.76
        narrow, broad = _fid(0.0, 0.05), _fid(0.0, 0.025)
        # FWHM is read off the magnitude spectrum's bins (2.4 Hz here), so coarse
        fw, fb = water_fwhm_ppm(narrow, SW, hzppm), water_fwhm_ppm(broad, SW, hzppm)
        assert 0 < fw < fb < 0.2
        assert lineshape_ratio(broad, narrow, SW, hzppm) == pytest.approx(fb / fw)
        assert lineshape_ratio(broad, narrow, SW, hzppm) > 1.3


def test_raw_round_trip(tmp_path):
    fid = _fid(10.0) + 1j * 0.001
    path = write_raw(tmp_path / "x.RAW", fid, "test")
    back, header = read_raw(path)
    assert header.ident == "test"
    assert back == pytest.approx(fid, rel=1e-4, abs=2e-5)   # 5 significant figures on disk
