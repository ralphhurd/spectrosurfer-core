"""Per-shot (per-average) alignment and coherence.

Provenance: mrsi-lcmodel-pipeline ``svs/recon.py`` (bruker-mrs carried
near-verbatim copies; its ``align_phase`` is :func:`align_frames`).
"""

from __future__ import annotations

import numpy as np

from .ecc import DEFAULT_LOWPASS_HZ, water_reference


def align_frames(frames: np.ndarray) -> np.ndarray:
    """Rotate each repeat onto the first one's ``t=0`` phase.

    🔑 **The water reference is phase-cycled and cannot be averaged without
    this.** Measured on both example series: the 8 unsuppressed frames sit in
    two groups 180 degrees apart (0, -1, 168, 166, 3, 3, 170, 166), so a plain
    mean cancels them almost completely — coherence 0.149. That does not merely
    weaken the reference, it randomises it, and since the reference supplies
    every channel's phase and weight the *metabolite* combination collapses with
    it: the first working version produced a spectrum with no NAA at all.

    The suppressed averages are **not** cycled (195 of 196 within 60 degrees of
    the first) but do scatter by tens of degrees, so aligning them too recovers
    the residual incoherence — 0.942 to 1.000 — and absorbs phase drift across
    the acquisition.

    ⚠️ Alignment is to **frame 0 of this coil**, not to zero. Rotating every
    coil onto a common phase would erase the inter-coil phase difference that
    the combination exists to exploit.
    """
    frames = np.atleast_2d(np.asarray(frames))
    delta = np.angle(frames[:, 0]) - np.angle(frames[0, 0])
    return frames * np.exp(-1j * delta)[:, None]


def average_frames(frames: np.ndarray) -> np.ndarray:
    """Align repeats, then mean — ``(n_frames, points)`` to ``(points,)``.

    Per-average *frequency* alignment would also go here; only phase is
    corrected today. See :func:`align_frames`.
    """
    return align_frames(frames).mean(axis=0)


def coherence(frames: np.ndarray) -> float:
    """How much of the repeats survives averaging: 1.0 is perfectly in phase.

    A QC number worth recording rather than inferring. Phase cycling shows up
    here as ~0.15 and nothing else does, so it separates "this acquisition is
    cycled" from "this acquisition drifted".
    """
    frames = np.asarray(frames)
    scale = np.abs(frames[:, 0]).mean()
    return float(np.abs(frames.mean(axis=0)[0]) / scale) if scale else 0.0


#: Points used to estimate a frame's water frequency. Early FID only, where the
#: residual water dominates everything else and has not yet decayed into noise.
_FREQ_FIT_POINTS = 400


def frame_frequencies(frames: np.ndarray, sw: float,
                      lowpass_hz: float = DEFAULT_LOWPASS_HZ,
                      points: int = _FREQ_FIT_POINTS) -> np.ndarray:
    """Each frame's water offset in Hz, from its residual water.

    Lag-one autocorrelation: ``arg(sum(conj(w[n]) * w[n+1])) * sw / 2pi``.

    ⚠️ **Not a fit to the unwrapped phase.** That was the first implementation
    and it was unstable — ``np.unwrap`` over a few hundred noisy points takes
    different branches before and after a correction, so the estimator was not
    even idempotent: demodulating by its own estimate and re-measuring made the
    scatter *worse* (1.76 to 1.94 Hz on the corner voxel). The autocorrelation
    form needs no unwrapping and weights each point by its own amplitude, so the
    strong early FID dominates automatically.
    """
    frames = np.atleast_2d(np.asarray(frames))
    n = min(points, frames.shape[-1])
    water = water_reference(frames, sw, lowpass_hz)[..., :n]
    lag = np.sum(np.conj(water[..., :-1]) * water[..., 1:], axis=-1)
    return np.angle(lag) * sw / (2.0 * np.pi)


def align_frequency(frames: np.ndarray, sw: float,
                    lowpass_hz: float = DEFAULT_LOWPASS_HZ) -> np.ndarray:
    """Demodulate each frame onto a common water frequency.

    Frequency alignment is not a by-product of ECC: ECC removes each frame's
    water *phase function*, but its per-frame estimate is too noisy for the
    linear term to come out reliably, so the offset is corrected explicitly and
    first — the residual-water phase/frequency correction of Webb et al. 1994.

    ⚠️ **Measured on the example study, the effect is small.** Frame-to-frame
    scatter is ~1.3-1.6 Hz on *both* voxels and alignment reduces the total
    spread only slightly (0.051 to 0.046 ppm on one, and it is within noise on
    the other). An earlier version of this docstring claimed a two-fold
    difference between the two acquisitions and a 0.15 ppm spread; that came
    from an unwrap-based estimator that was itself unstable, and it is **not
    true**. Frequency drift does not explain a broad voxel in this data.

    Frames are aligned to their **median** frequency rather than to zero, so the
    voxel keeps its true offset — that shift against NAA is the temperature
    measurement, and zeroing it here would silently discard it.
    """
    frames = np.atleast_2d(np.asarray(frames))
    offsets = frame_frequencies(frames, sw, lowpass_hz)
    delta = offsets - np.median(offsets)
    t = np.arange(frames.shape[-1]) / sw
    return frames * np.exp(-2j * np.pi * delta[:, None] * t[None, :])


#: bruker-mrs's name for :func:`align_frames`.
align_phase = align_frames
