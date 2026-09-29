"""Residual water: HSVD removal, the dominant-pool split, and pure water subtraction.

Provenance: HSVD from mrsi-lcmodel-pipeline ``recon/water_removal.py``
(unchanged, defaults are its 3 T values -- order 32, 50 Hz, 1024 points; bruker-mrs
passes 64 / 130 Hz / 2048 at 11.7 T). :func:`dominant_water` from bruker-mrs
(2026-09-28). :func:`residual_fraction` / :func:`pure_water_subtraction` from
mrsi-lcmodel-pipeline ``svs/recon.py``; ``band_hz=None`` gives bruker-mrs's
closed-form scale.

Model-based residual-water removal (HSVD), for spectra with no water reference.

The single-voxel path can subtract water with its *acquired* unsuppressed
reference (:func:`mrsi_pipeline.svs.recon.pure_water_subtraction`). MRSI usually
has none -- there is no water-reference CSI -- so the residual water must be
modelled from the metabolite FID itself.

A one-sided FID makes the spectrum a Hilbert pair, so the residual water at the
carrier carries a **dispersive wing that falls off only as 1/delta-f**, reaching
into the metabolite band (myo-inositol, Glx, glucose at 3.4-4.0 ppm). LCModel
excludes the water *peak* (its fit window stops at 4.3 ppm) and its spline soaks
up the smooth part, but the sharp wing is left, and it scales with residual
amplitude -- worse the more water a suppression leaves.

HSVD (Hankel Singular Value Decomposition; Barkhuijsen 1987, Pijnappel 1992)
decomposes the early FID into a small set of damped complex exponentials, keeps
the ones **at the carrier** (``|frequency| < cutoff``), and subtracts their
*full complex* contribution -- absorptive base and dispersive wing together --
over the whole FID. Metabolites, which sit >100 Hz from the carrier, are left
untouched.

Pure numpy: SVD, an eigenvalue problem for the poles, and a least-squares fit for
the amplitudes. No new dependency, and per-voxel it is a fraction of a second.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .ecc import DEFAULT_LOWPASS_HZ, water_reference

#: HSVD model order -- how many damped exponentials the early FID is fit with.
#: A handful describe the water; the rest capture strong metabolites and are
#: discarded by the frequency filter. 32 is ample for a single water resonance
#: plus the metabolite lines that share the early FID.
DEFAULT_ORDER = 32

#: Keep components within this of the carrier (Hz) as "water". Water sits at the
#: carrier (measured +1.2 Hz here); the nearest metabolite that matters, the
#: 3.9 ppm creatine CH2, is ~100 Hz away, and myo-inositol (3.5 ppm) ~150 Hz, so
#: 50 Hz isolates water with a wide margin. Frequency, not linewidth: a broad
#: water component is a pole near 0 Hz with large damping, and is kept.
DEFAULT_CUTOFF_HZ = 50.0

#: Early-FID points used to estimate the poles. Water and metabolites are both
#: well inside this; more only adds noise-dominated tail to the Hankel matrix.
DEFAULT_NFIT = 1024

#: How the water components' amplitudes are estimated.
#:
#: * ``"joint"`` -- **the default.** Least squares over ALL the poles HSVD found,
#:   metabolites included, then keep the ones near water. Standard HSVD practice.
#: * ``"kept"`` -- least squares over the kept (near-water) poles only. The
#:   pre-2026-09-23 behaviour, kept to reproduce old runs. ⚠️ It over-subtracts:
#:   with no metabolite terms in the fit, real signal near the water (NAA's
#:   4.38 ppm CH, the ECC-induced +-40 Hz sidebands of the brick-wall reference)
#:   is projected onto the water basis and removed with it. Measured on
#:   troy_3t2 and testcsi35: the 4.2-4.4 ppm minimum after removal was
#:   -0.12 to -0.48 x NAA with ``kept``, noise level with ``joint``.
#:
#: Centring: the kept band is taken about the WATER's own frequency (the
#: amplitude-weighted centre of the poles within 25 Hz of the carrier), not
#: about 0 Hz, so a voxel whose water sits a few Hz off the carrier keeps a
#: symmetric band. ``kept`` retains the old carrier-centred band exactly.
DEFAULT_FIT = "joint"
_CENTRE_SEARCH_HZ = 25.0


def _hankel(x: np.ndarray, rows: int) -> np.ndarray:
    """``H[i, j] = x[i + j]``, shape ``(rows, len(x) - rows + 1)``."""
    cols = x.shape[-1] - rows + 1
    idx = np.arange(rows)[:, None] + np.arange(cols)[None, :]
    return x[idx]


def hsvd_water(
    fid: np.ndarray,
    sw: float,
    *,
    order: int = DEFAULT_ORDER,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    nfit: int = DEFAULT_NFIT,
    fit: str = DEFAULT_FIT,
) -> np.ndarray:
    """The residual-water estimate for one FID (complex, same length as ``fid``).

    Returns zeros if the model finds nothing at the carrier, so
    ``fid - hsvd_water(fid)`` is always well-defined. ``fit`` chooses how the
    water amplitudes are estimated -- see :data:`DEFAULT_FIT`.
    """
    if fit not in ("joint", "kept"):
        raise ValueError(f"unknown HSVD fit {fit!r} (expected 'joint' or 'kept')")
    fid = np.asarray(fid)
    n = fid.shape[-1]
    nfit = int(min(nfit, n))
    rows = nfit // 2
    if rows < 2 or nfit - rows < 2:
        return np.zeros_like(fid)

    x = fid[:nfit]
    H = _hankel(x, rows)
    # Signal subspace: the top `order` left singular vectors.
    u, _, _ = np.linalg.svd(H, full_matrices=False)
    k = int(min(order, u.shape[1] - 1))
    if k < 1:
        return np.zeros_like(fid)
    uk = u[:, :k]
    # Shift-invariance of the subspace gives the poles.
    top, bot = uk[:-1], uk[1:]
    z, *_ = np.linalg.lstsq(top, bot, rcond=None)
    poles = np.linalg.eigvals(z)

    dt = 1.0 / sw
    freq = np.angle(poles) / (2.0 * np.pi * dt)
    t = np.arange(n)[:, None]

    if fit == "kept":
        keep = (np.abs(freq) < cutoff_hz) & (np.abs(poles) <= 1.0)
        if not keep.any():
            return np.zeros_like(fid)
        # Amplitudes of the kept poles, by least squares over the FULL FID.
        vand = poles[keep][None, :] ** t
        amp, *_ = np.linalg.lstsq(vand, fid, rcond=None)
        return vand @ amp

    # "joint": every decaying pole in the model, metabolites included, so real
    # signal near the water has its own term and is not absorbed into it.
    stable = np.abs(poles) <= 1.0
    poles, freq = poles[stable], freq[stable]
    if poles.size == 0:
        return np.zeros_like(fid)
    vand = poles[None, :] ** t
    amp, *_ = np.linalg.lstsq(vand, fid, rcond=None)
    near = np.abs(freq) < min(_CENTRE_SEARCH_HZ, cutoff_hz)
    centre = 0.0
    if near.any():
        w = np.abs(amp[near])
        if w.sum() > 0:
            centre = float((freq[near] * w).sum() / w.sum())
    keep = np.abs(freq - centre) < cutoff_hz
    if not keep.any():
        return np.zeros_like(fid)
    return vand[:, keep] @ amp[keep]


def remove_water(
    fids: np.ndarray,
    sw: float,
    *,
    order: int = DEFAULT_ORDER,
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    nfit: int = DEFAULT_NFIT,
    fit: str = DEFAULT_FIT,
) -> np.ndarray:
    """Subtract the HSVD water estimate from each FID in ``fids``.

    ``fids`` is ``(..., n_points)``; any leading shape is preserved. A voxel the
    model cannot fit (degenerate SVD, all-zero FID) is returned unchanged rather
    than failing the run -- water removal is a cleanup, not a gate.
    """
    fids = np.asarray(fids)
    if fids.ndim == 1:
        return fids - hsvd_water(fids, sw, order=order, cutoff_hz=cutoff_hz,
                                 nfit=nfit, fit=fit)

    flat = fids.reshape(-1, fids.shape[-1])
    out = np.empty_like(flat)
    for i, fid in enumerate(flat):
        try:
            out[i] = fid - hsvd_water(fid, sw, order=order,
                                      cutoff_hz=cutoff_hz, nfit=nfit, fit=fit)
        except np.linalg.LinAlgError:
            out[i] = fid
    return out.reshape(fids.shape)


# --- the dominant water pool (bruker-mrs, 2026-09-28) ------------------------

#: A second water pool: a component at least this far from the dominant one...
SECOND_POOL_MIN_HZ = 35.0
#: ...and no further than this (beyond it, it is not water)...
SECOND_POOL_MAX_HZ = 150.0
#: ...carrying at least this fraction of the dominant component's amplitude.
#: Eddy-current distortion of a *single* pool also needs several poles, but they
#: sit within ~30 Hz of the peak (measured on C6WT D25: 1, -12, 8, -29 Hz at
#: 1.0/0.64/0.38/0.13); the two-pool D13 reference has -4 and -45 Hz at 1.0/0.55.
SECOND_POOL_MIN_FRACTION = 0.25

#: Model order for the pool split. Deliberately NOT :data:`DEFAULT_ORDER`:
#: measured over all 144 references (2026-09-28), orders 24 and 32 flag exactly
#: the two broadest waters (C6WT D13 animals 10 and 19, 50 and 40 Hz against a
#: 17 Hz median); 48 and 64 start splitting single pools (a 16 Hz normal voxel).
POOL_ORDER = 32

#: Components within this of the dominant pole form the dominant pool.
DOMINANT_BAND_HZ = 30.0


def _poles_and_amplitudes(fid: np.ndarray, sw: float, order: int, nfit: int
                          ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(poles, freq_hz, amplitudes)`` of the decaying components, or None."""
    fid = np.asarray(fid)
    n = fid.shape[-1]
    nfit = int(min(nfit, n))
    rows = nfit // 2
    if rows < 2 or nfit - rows < 2:
        return None
    u, _, _ = np.linalg.svd(_hankel(fid[:nfit], rows), full_matrices=False)
    k = int(min(order, u.shape[1] - 1))
    if k < 1:
        return None
    uk = u[:, :k]
    z, *_ = np.linalg.lstsq(uk[:-1], uk[1:], rcond=None)
    poles = np.linalg.eigvals(z)
    poles = poles[np.abs(poles) <= 1.0]
    if poles.size == 0:
        return None
    freq = np.angle(poles) * sw / (2.0 * np.pi)
    vand = poles[None, :] ** np.arange(n)[:, None]
    amp, *_ = np.linalg.lstsq(vand, fid, rcond=None)
    return poles, freq, amp


@dataclass
class WaterPools:
    """What the reference's decomposition says about its water."""

    dominant: np.ndarray            # the dominant pool's signal, same length as the input
    dominant_hz: float              # its frequency
    second_hz: Optional[float]      # a second pool's frequency, if there is one
    second_fraction: float          # its amplitude relative to the dominant pool

    @property
    def two_pools(self) -> bool:
        return self.second_hz is not None


def dominant_water(water: np.ndarray, sw: float, *, order: int = POOL_ORDER,
                   nfit: int = 2048, band_hz: float = DOMINANT_BAND_HZ
                   ) -> Optional[WaterPools]:
    """Split an isolated water signal into its dominant pool and the rest.

    ⚠️ Why (C6WT D13 E64, animal 10, 2026-09-28). ECC assumes the reference's
    phase is the eddy-current phase. That holds for one water pool. A tumor with
    hemorrhage or necrosis can hold two -- here -4 and -45 Hz, the second at 55 %
    -- and the phase of their sum carries their *beat* (a ~1.2 rad drop in the
    first 10 ms). Applied as ECC, the beat is stamped onto every signal and shows
    as a wiggle beside the water. A smooth phase model does not help: its fast
    exponential terms fit the beat. Taking the phase from the dominant pool alone
    removes it, and a single-pool reference is left effectively unchanged.

    Returns None if the decomposition fails (the caller keeps the full reference).
    """
    water = np.asarray(water)
    found = _poles_and_amplitudes(water, sw, order, nfit)
    if found is None:
        return None
    poles, freq, amp = found
    mag = np.abs(amp)
    candidates = np.abs(freq) < 60.0
    if not candidates.any():
        return None
    k0 = int(np.argmax(np.where(candidates, mag, -1.0)))
    f0, a0 = float(freq[k0]), float(mag[k0])
    sep = np.abs(freq - f0)
    second = (sep >= SECOND_POOL_MIN_HZ) & (sep <= SECOND_POOL_MAX_HZ) \
        & (mag >= SECOND_POOL_MIN_FRACTION * a0)
    second_hz, second_fraction = None, 0.0
    if second.any():
        k1 = int(np.argmax(np.where(second, mag, -1.0)))
        second_hz, second_fraction = float(freq[k1]), float(mag[k1] / a0)
    keep = sep < band_hz
    vand = poles[None, keep] ** np.arange(water.shape[-1])[:, None]
    return WaterPools(dominant=vand @ amp[keep], dominant_hz=f0,
                      second_hz=second_hz, second_fraction=second_fraction)


# --- pure water subtraction (mrsi-lcmodel-pipeline svs/recon.py) --------------

#: Residual water to leave behind, as a fraction of the unsuppressed reference.
#:
#: 🔑 **Zero, because this is the signal handed to LCModel.** "Residual water by
#: design" (ISMRM 2213) is a statement about the *acquisition* — leave 1-5 % so
#: the water exists to be measured, since it carries voxel temperature and
#: deoxy-Hb line shape. It is **not** a statement about what the fit should see,
#: where residual water only adds work to LCModel's spline. RH, 2026-08-14:
#: *"PWS should be run just prior to fitting. Residual water does not need to be
#: retained at this point."*
#:
#: The measurement and the fit are served separately: the water reference and the
#: **pre-subtraction** spectrum are both kept on :class:`SVSResult`, so removing
#: the residual here costs nothing that the residual was wanted for.
DEFAULT_TARGET_RESIDUAL = 0.0


def residual_fraction(metab: np.ndarray, water: np.ndarray, sw: float,
                      lowpass_hz: float = DEFAULT_LOWPASS_HZ) -> float:
    """Residual water in ``metab`` as a fraction of the unsuppressed ``water``.

    Measured on the low-passed signal at ``t=0``, i.e. the water integral, which
    is what "1-5 % residual" refers to — not a peak-height ratio, which would
    also be reading line width.
    """
    ref = np.abs(water_reference(np.asarray(water), sw, lowpass_hz)[..., 0])
    got = np.abs(water_reference(np.asarray(metab), sw, lowpass_hz)[..., 0])
    return float(got / ref) if ref else float("nan")


#: Half-width (Hz) of the water band the PWS scale is fitted over. ~0.43 ppm at
#: 3T, matching :data:`WATER_BAND_PPM`: wide enough for the water line and its
#: near wings, narrow enough to exclude every metabolite (the nearest, mI at
#: ~3.5 ppm, is >140 Hz from water).
WATER_LSQ_BAND_HZ = 55.0


def pure_water_subtraction(
    metab: np.ndarray,
    water: np.ndarray,
    sw: float,
    *,
    target_residual: float = DEFAULT_TARGET_RESIDUAL,
    lowpass_hz: float = DEFAULT_LOWPASS_HZ,
    band_hz: float | None = WATER_LSQ_BAND_HZ,
) -> tuple[np.ndarray, float, float]:
    """Figure 1's PWS. Returns ``(corrected, residual_before, residual_after)``.

    🔑 ``pure = water - metab`` is **water only**, because both carry the same
    metabolite signal and it cancels in the difference. That is what lets this
    remove the baseline artifacts which scale with the water resonance —
    information a metabolite-blind filter does not have.

    ⚠️ **The scale is complex, fitted by least squares over the water band, not
    the real ``(a - r) / (1 - a)`` from the t=0 magnitude ratio.** A real scale
    removes the water's *amplitude* but not a *phase* offset between the residual
    and the reference: where the two disagree (e.g. a CSF-null train, whose
    residual is a different water compartment than the unsuppressed reference —
    ``lineshape_ratio`` far from 1), a real subtraction leaves a **dispersive,
    non-decaying** residual whose truncation ringing LCModel then fits into the
    water-adjacent basis components (NAA, MYO look "corrupted"). SAGE's PWS
    leaves a small, well-behaved residual; ours did not until this fix. A complex
    ``c = <P, M> / <P, P>`` over the water band corrects amplitude and phase at
    once and, when the phases already match, is exactly the old ``beta``.

    ``pure`` scales with the water everywhere, so one ``c`` fitted at the main
    line also removes the gradient sidebands that ride on it. ``target_residual``
    leaves that fraction of the original residual behind, via ``(a - r) / a``.

    Requires ECC to have been applied to both first, so their water is close to a
    common phase; the complex fit absorbs the small offset ECC leaves.

    ``band_hz=None`` skips the complex fit and uses the real closed form
    ``beta = (a - r) / (1 - a)`` -- bruker-mrs's PWS, kept so its runs reproduce.
    """
    metab = np.asarray(metab)
    water = np.asarray(water)
    before = residual_fraction(metab, water, sw, lowpass_hz)
    if not np.isfinite(before) or before <= target_residual:
        # Already at or below target — subtracting would over-rotate, which is
        # exactly the baseline damage the method exists to avoid.
        return metab, before, before
    if before >= 1.0:
        raise ValueError(
            f"residual water is {before:.1%} of the reference, i.e. the "
            f"'suppressed' spectrum is not suppressed. Check that the water and "
            f"metabolite frames were not swapped."
        )
    if band_hz is None:
        beta = (before - target_residual) / (1.0 - before)
        corrected = metab - beta * (water - metab)
        return corrected, before, residual_fraction(corrected, water, sw, lowpass_hz)
    pure = water - metab  # water only: the metabolites are common and cancel
    n = metab.shape[-1]
    freq = np.fft.fftfreq(n, d=1.0 / sw)
    M = np.fft.fft(metab)
    P = np.fft.fft(pure)
    w0 = freq[int(np.argmax(np.abs(np.fft.fft(water))))]  # actual water line
    band = np.abs(freq - w0) <= band_hz
    denom = float(np.vdot(P[band], P[band]).real)
    # Complex LS scale that best removes the residual water over the band; falls
    # back to the real ratio if the band is degenerate (no water to fit).
    if denom > 0:
        c_full = np.vdot(P[band], M[band]) / denom
    else:
        c_full = complex(before / (1.0 - before))
    c = c_full * ((before - target_residual) / before)
    corrected = metab - c * pure
    return corrected, before, residual_fraction(corrected, water, sw, lowpass_hz)
