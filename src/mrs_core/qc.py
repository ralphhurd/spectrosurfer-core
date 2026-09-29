"""Array-level spectral QC: the water line's width and the residual/reference ratio.

Provenance: mrsi-lcmodel-pipeline ``svs/recon.py`` and ``recon/prewhiten.py``
(``ppm_axis``).
"""

from __future__ import annotations

import numpy as np

#: Water sits at 4.7 ppm on the axis :func:`ppm_axis` builds.
WATER_PPM = 4.7

#: ppm window the water line is measured in. Tight enough to exclude the 4.0-4.3
#: metabolite region; the measurement is insensitive to the exact bounds
#: (3.9-5.5 and 4.3-5.1 agree to the digit on both example voxels).
WATER_BAND_PPM = (4.3, 5.1)


def ppm_axis(n: int, sw: float, hzppm: float) -> np.ndarray:
    """The ppm axis of an ``fftshift``-ed spectrum, water at :data:`WATER_PPM`
    (GE / LCModel sense: frequency increases to the right, ppm to the left)."""
    freqs = np.fft.fftshift(np.fft.fftfreq(n, 1.0 / sw))
    return WATER_PPM - freqs / hzppm


def water_fwhm_ppm(fid: np.ndarray, sw: float, hzppm: float,
                   band: tuple[float, float] = WATER_BAND_PPM) -> float:
    """FWHM of the water resonance, in ppm, from the magnitude spectrum."""
    fid = np.asarray(fid)
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(fid)))
    ppm = ppm_axis(fid.shape[-1], sw, hzppm)
    mask = (ppm > min(band)) & (ppm < max(band))
    if not mask.any():
        return float("nan")
    segment, axis = spectrum[mask], ppm[mask]
    above = axis[segment >= segment.max() / 2.0]
    return float(abs(above.max() - above.min())) if above.size > 1 else float("nan")


def lineshape_ratio(residual: np.ndarray, water: np.ndarray, sw: float,
                    hzppm: float,
                    band: tuple[float, float] = WATER_BAND_PPM) -> float:
    """Residual water linewidth ÷ unsuppressed water linewidth.

    **1.0 means the residual is a scaled copy of the full water**, which is what
    :func:`pure_water_subtraction` assumes. Departure means suppression took one
    compartment preferentially, so the residual and the reference are different
    signals and subtracting one from the other removes the wrong lineshape.

    ⚠️ Measure on the **pre-subtraction** spectrum
    (:attr:`SVSResult.fid_before_pws`). Measuring after PWS would ask whether the
    subtraction worked on its own output.
    """
    reference = water_fwhm_ppm(water, sw, hzppm, band)
    got = water_fwhm_ppm(residual, sw, hzppm, band)
    return float(got / reference) if reference else float("nan")
