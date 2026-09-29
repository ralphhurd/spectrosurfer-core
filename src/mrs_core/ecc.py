"""Eddy-current correction from the voxel's own residual water.

Provenance: mrsi-lcmodel-pipeline ``recon/ecc.py`` (the array functions; the
MRSI grid gating -- ``ECCSettings``, ``reference_quality``, ``apply_ecc`` --
stays there). Defaults are SpectroSurfer's 3 T values; other field strengths
pass their own (bruker-mrs at 11.7 T does).

Klose/Webb internal water referencing: the residual water in each voxel carries
the same time-dependent phase that eddy currents and B0 drift impose on the
metabolites, so removing its phase removes theirs.

::

    W(t)      = lowpass(FID)              # residual water, at the carrier
    phi(t)    = unwrap(arg W)
    corrected = FID * exp(-i phi)

The correction is **phase-only** — unit modulus, so it cannot change the
envelope and therefore cannot change per-voxel linewidth. Verified against the
SAGE reference: ``|FID_ecc / FID_noecc| = 1.0000000`` to 3.6e-07.

**Step three is a free parameter, and it matters more than the rest.** Residual
water falls ~40x between 20 ms and 200 ms, so past that ``arg W`` is tracking
noise, not field. Whatever is done there — hold, extrapolate, or follow the
noise — is where the tail behaviour (and any denoising effect) comes from, which
is why it is exposed rather than hardcoded (``docs/recon-plan.md`` §3.4).

Applied on the **acquired grid**, after coil combination and before zero-filling:
that is the physical correction. The optional second pass on the zero-filled
array is a different thing entirely — it removes an interpolation artefact, not
a field effect — and stays off until the §3.11 bias study clears it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

#: Half-width of the water low-pass (Hz). Metabolites sit >300 Hz from water
#: (NAA is 2.69 ppm away, ~345 Hz at 3 T), so anything well under that isolates
#: water. 40 Hz is the measured optimum against the SAGE reference — swept over
#: 10-200 Hz, brick-wall and Gaussian, with and without zero-padding.
DEFAULT_LOWPASS_HZ = 40.0

#: Water is considered lost once its magnitude falls this far below its peak.
#: Past that point ``arg W`` is noise.
DEFAULT_WATER_FLOOR = 0.02

Extrapolation = Literal["hold", "linear", "none"]

#: How the reference phase is obtained.
#:
#: * ``"brick"`` -- **the default, for now.** Brick-wall low-pass at
#:   ``lowpass_hz`` and the raw ``unwrap(arg W)`` up to the hold point. This is
#:   the original implementation, tuned against SAGE.
#: * ``"smooth"`` -- raised-cosine low-pass (flat to 0.6x, zero by 1.5x
#:   ``lowpass_hz``) and a **smooth phase model** fitted to it (see
#:   :func:`phase_model`).
#: * ``"taper"`` -- the raised-cosine low-pass with the raw ``unwrap(arg W)``
#:   and the usual hold/extrapolation: brick-wall's behaviour minus the ringing.
#:   This is what the ``smooth`` recon uses for the **per-coil** stage.
#:
#: ⚠️ Why per-coil is ``taper`` and not ``smooth`` (RH, troy_3t2 8_2 voxels
#: (17,17) and (23,17), 2026-09-23). A single coil's residual water is noisy,
#: and in CSF-nulled voxels it beats (two compartments, a null ~55 ms in). The
#: phase model then misfits differently coil by coil, the coils are combined
#: carrying different phase trajectories, and the sum shows a high-frequency
#: ripple across 3.7-4.6 ppm -- the artefact first seen with CSF-null residual
#: water. Applying the model only to the COMBINED signal (post-zero-fill, or
#: acquired-grid) and the raw tapered phase per coil removes it: 0 of 315
#: sub-voxels flagged on either troy series, against 1 with ``smooth``
#: everywhere and ~50 with brick-wall (its +-40 Hz sidebands).
#:
#: ⚠️ Why ``smooth`` exists (RH/2026-09-23, troy_3t2 + testcsi35 + the SAGE
#: fixtures). The brick-wall edge rings: the reference phase carries a
#: ~0.05 rad oscillation AT the cutoff frequency, and applying ``exp(-i phi)``
#: stamps that onto every signal as phase modulation -- symmetric sidebands at
#: +-``lowpass_hz`` around water AND every metabolite, ~1.5-2 % each. Moving the
#: cutoff moves them (25/40/60/80 Hz -> 26/42/63/81 Hz); without ECC they are
#: absent. SAGE's own correction has ~0.003 rad there. They were first taken
#: for gradient-vibration sidebands and are what HSVD water removal was
#: over-fitting at 4.4 ppm. ``smooth`` removes them, tracks SAGE at least as
#: well (<20 ms 0.052 vs 0.056 rad; 20-80 ms 0.22 vs 0.27 on the zf fixture),
#: and decorrelates noise at least as much (fixture N_eff 80 vs 68 of 81).
ReferenceKind = Literal["brick", "taper", "smooth"]
DEFAULT_REFERENCE: ReferenceKind = "brick"
#: Raised-cosine edges, as fractions of ``lowpass_hz``.
TAPER_START, TAPER_STOP = 0.6, 1.5
#: Decay constants (ms) of the exponential terms in the phase model. Eddy
#: currents on a clinical system span roughly 1-100 ms; a fixed dictionary keeps
#: the fit linear, so it is fast and cannot fail to converge.
PHASE_MODEL_TAUS_MS = (1.0, 3.0, 10.0, 30.0, 100.0)


def water_reference(
    fid: np.ndarray, sw: float, lowpass_hz: float = DEFAULT_LOWPASS_HZ,
    shape: Literal["brick", "taper"] = "brick",
) -> np.ndarray:
    """Isolate residual water by low-passing about the carrier.

    ``fid`` may be any shape with time last. Residual water sits at the carrier
    in this acquisition (measured: +1.2 Hz), so no demodulation is needed.
    ``shape="taper"`` uses a raised-cosine edge instead of a brick wall, so the
    reference does not ring at the cutoff (see :data:`ReferenceKind`).
    """
    n = fid.shape[-1]
    freqs = np.abs(np.fft.fftfreq(n, 1.0 / sw))
    spectrum = np.fft.fft(fid, axis=-1)
    if shape == "brick":
        window = (freqs < lowpass_hz).astype(float)
    elif shape == "taper":
        lo, hi = TAPER_START * lowpass_hz, TAPER_STOP * lowpass_hz
        window = np.where(freqs <= lo, 1.0, np.where(
            freqs >= hi, 0.0, 0.5 * (1.0 + np.cos(np.pi * (freqs - lo) / (hi - lo)))))
    else:
        raise ValueError(f"unknown low-pass shape {shape!r}")
    return np.fft.ifft(spectrum * window, axis=-1)


def phase_model(
    water: np.ndarray,
    sw: float,
    *,
    floor: float = DEFAULT_WATER_FLOOR,
    taus_ms: tuple[float, ...] = PHASE_MODEL_TAUS_MS,
    extrapolation: Extrapolation = "linear",
) -> np.ndarray:
    """A smooth model of ``unwrap(arg W)``, per voxel, shaped like ``water``.

    ``phi(t) = a0 + a1*t + sum_k b_k exp(-t/tau_k)``, fitted by least squares
    weighted by ``|W|^2`` over each voxel's own reliable stretch (from its water
    peak until ``|W|`` falls below ``floor`` of that peak), then evaluated over
    the whole FID. The exponentials carry the eddy currents, ``a1`` the voxel's
    frequency offset, so past the data the model *is* a linear continuation.

    The model cannot represent an oscillation, so truncation ringing and noise in
    the reference do not reach the correction. ``extrapolation="hold"`` freezes
    the model at the end of the reliable stretch instead of continuing it.
    """
    water = np.asarray(water)
    shape = water.shape
    flat = water.reshape(-1, shape[-1])
    n = shape[-1]
    t = np.arange(n) / sw
    basis = np.column_stack(
        [np.ones(n), t] + [np.exp(-t / (tau / 1000.0)) for tau in taus_ms])
    phase = np.unwrap(np.angle(flat), axis=-1)
    magnitude = np.abs(flat)
    out = np.empty_like(phase)
    min_points = basis.shape[1] + 4
    for i in range(flat.shape[0]):
        m = magnitude[i]
        peak = m.max()
        if not peak > 0:
            out[i] = phase[i]
            continue
        start = int(np.argmax(m))
        below = np.flatnonzero(m[start:] < floor * peak)
        end = start + (int(below[0]) if below.size else n - start)
        end = int(np.clip(end, min_points, n))
        weights = m[:end] ** 2
        a = basis[:end] * weights[:, None]
        gram = a.T @ basis[:end]
        gram += 1e-12 * np.trace(gram) * np.eye(gram.shape[0])
        coef = np.linalg.solve(gram, a.T @ phase[i, :end])
        model = basis @ coef
        if extrapolation == "hold" and end < n:
            model[end:] = model[end - 1]
        out[i] = model
    return out.reshape(shape)


def water_hold_index(
    water: np.ndarray, floor: float = DEFAULT_WATER_FLOOR
) -> int:
    """First sample where the water magnitude has decayed below ``floor``.

    Measured from the peak rather than from ``t=0``: the water envelope often
    rises for the first millisecond or two.
    """
    magnitude = np.abs(water)
    if magnitude.ndim > 1:
        magnitude = magnitude.reshape(-1, magnitude.shape[-1]).mean(axis=0)
    peak = magnitude.max()
    if peak <= 0:
        return magnitude.size
    below = np.flatnonzero(magnitude < floor * peak)
    return int(below[0]) if below.size else magnitude.size


def ecc_phase(
    fid: np.ndarray,
    sw: float,
    *,
    lowpass_hz: float = DEFAULT_LOWPASS_HZ,
    extrapolation: Extrapolation = "linear",
    hold_index: int | None = None,
    floor: float = DEFAULT_WATER_FLOOR,
    reference: ReferenceKind = DEFAULT_REFERENCE,
) -> np.ndarray:
    """The phase to remove, shaped like ``fid``.

    ``reference`` selects the brick-wall + raw-phase original or the smooth
    taper + phase-model reference; see :data:`ReferenceKind`.

    ``extrapolation`` governs behaviour once water has decayed:

    * ``"hold"`` — freeze the phase at ``hold_index``. Conservative: adds no
      structure where there is no measurement.
    * ``"linear"`` — **the default.** Continue at the average slope measured over
      the reliable stretch, i.e. treat the residual as a constant frequency
      offset, which is what an off-resonance voxel actually does. Measured
      against the SAGE reference matrix this is decisively the best of the three
      (see the table below); ``hold`` under-delivers and ``none`` is worse than
      no correction at all.
    * ``"none"`` — follow ``arg W`` throughout, noise included. This is closest
      to what SAGE appears to do late in the FID, and is what produces the
      pseudo-random tail phase behind the decorrelation in §2.3.
    """
    if reference == "smooth":
        if extrapolation not in ("linear", "hold", "none"):
            raise ValueError(f"unknown extrapolation {extrapolation!r}")
        return phase_model(
            water_reference(fid, sw, lowpass_hz, shape="taper"), sw,
            floor=floor, extrapolation=extrapolation)
    if reference not in ("brick", "taper"):
        raise ValueError(f"unknown ECC reference {reference!r}")
    return phase_from_water(
        water_reference(fid, sw, lowpass_hz, shape=reference),
        extrapolation=extrapolation, hold_index=hold_index, floor=floor,
    )


def phase_from_water(
    water: np.ndarray,
    *,
    extrapolation: Extrapolation = "linear",
    hold_index: int | None = None,
    floor: float = DEFAULT_WATER_FLOOR,
) -> np.ndarray:
    """The phase to remove, given the water signal itself.

    Split out of :func:`ecc_phase` so the water can come from **an acquired
    unsuppressed reference** rather than from the metabolite FID's own residual.
    Single-voxel acquisitions collect that reference explicitly (8 unsuppressed
    frames ahead of the suppressed averages), and it is a far better estimate
    than residual water: it is ~40x larger and is not contaminated by the
    metabolites it is being used to correct.

    ⚠️ ``water`` must already be isolated. :func:`ecc_phase` low-passes the FID
    to get there; an acquired reference needs no isolation and must not be
    low-passed a second time on the assumption that it does.
    """
    phase = np.unwrap(np.angle(water), axis=-1)

    if extrapolation == "none":
        return phase

    index = water_hold_index(water, floor) if hold_index is None else hold_index
    index = int(np.clip(index, 1, phase.shape[-1]))
    if index >= phase.shape[-1]:
        return phase

    held = phase[..., index - 1][..., None]
    if extrapolation == "hold":
        tail = np.broadcast_to(held, phase[..., index:].shape)
    elif extrapolation == "linear":
        # Average slope over the reliable stretch, continued forward.
        span = max(index // 2, 1)
        slope = (
            (phase[..., index - 1] - phase[..., index - 1 - span]) / span
        )[..., None]
        steps = np.arange(1, phase.shape[-1] - index + 1, dtype=float)
        tail = held + slope * steps
    else:
        raise ValueError(f"unknown extrapolation {extrapolation!r}")

    return np.concatenate([phase[..., :index], tail], axis=-1)


