"""The dominant-water-pool split (ported from bruker-mrs)."""

import numpy as np
import pytest

from mrs_core.water import dominant_water

SW = 10000.0
N = 4096
T = np.arange(N) / SW


def _line(freq_hz, amp=1.0, t2_s=0.03, phase=0.0):
    return amp * np.exp(2j * np.pi * freq_hz * T - T / t2_s + 1j * phase)


def _peak(fid, freq_hz, halfwidth_hz=8.0):
    spec = np.abs(np.fft.fft(fid))
    f = np.fft.fftfreq(fid.size, 1.0 / SW)
    return spec[np.abs(f - freq_hz) < halfwidth_hz].max()


class TestTwoPools:
    def test_a_second_pool_is_found(self):
        water = _line(-4.0, 1.0, 0.02) + _line(-45.0, 0.55, 0.02)
        pools = dominant_water(water, SW)
        assert pools.two_pools
        assert pools.second_hz == pytest.approx(-45.0, abs=3.0)
        assert pools.second_fraction == pytest.approx(0.55, abs=0.1)
        # the dominant pool is the -4 Hz line alone
        assert np.max(np.abs(pools.dominant - _line(-4.0, 1.0, 0.02))) < 1e-3

    def test_one_distorted_pool_is_not_two(self):
        # A single eddy-distorted water needs several poles, all close to the peak.
        water = _line(1.0, 1.0, 0.03) + _line(-12.0, 0.6, 0.03) + _line(8.0, 0.4, 0.03)
        assert not dominant_water(water, SW).two_pools
