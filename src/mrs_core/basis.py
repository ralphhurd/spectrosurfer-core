"""Read an LCModel ``.basis`` file into per-metabolite FIDs.

Nothing else in the pipeline opens a basis — the path is handed to LCModel and
never read. The bias study has to read it, because the titration scales one
metabolite against the others and that is not expressible as a control-file
setting.

**Format.** Fortran namelists and fixed-format numbers::

    $SEQPAR  ... HZPPPM, ECHOT, SEQ ... $END
    $BASIS1  ... BADELT, NDATAB, FMTBAS ... $END
    $NMUSED  ... provenance for one metabolite ... $END
    $BASIS   ... METABO, CONC, TRAMP, ISHIFT ... $END
    <NDATAB complex points, real/imag interleaved, in FMTBAS>
    $NMUSED ... (the next metabolite)

**The stored array is a SPECTRUM, not an FID**, in numpy's unshifted FFT order
(bin 0 = the carrier). This costs an afternoon if you assume otherwise: treating
it as a time-domain signal and transforming gives a broad, structureless mess
that LCModel fits almost entirely to macromolecules and lipids, with the real
metabolite at a few percent of its true amplitude — plausible-looking garbage
rather than an obvious error. ``fftshift`` the stored array and NAA is at 2.01,
Cre at 3.02, GPC at 3.21, Lac at 1.35 ppm. :func:`read_basis` therefore exposes
``spectrum`` as stored and ``fid`` as its inverse transform.

**The MMs and lipids are not in here.** This basis is
``slaser_30ms_37c_no_mm_pol``: MM09/MM20/Lip13a and the rest are LCModel's own
simulated components (``NSIMUL``), so they cannot be rebuilt from the file. The
bias study gets them as part of a measured composite instead — see
:mod:`~mrsi_pipeline.sim.truth`.

**On absolute scaling.** ``CONC``/``TRAMP``/``ISHIFT`` are LCModel's internal
conventions for turning a fitted amplitude into a reported concentration, and
reproducing them exactly is fragile. The bias study does not need to: ground
truth is defined as *LCModel's own report on the noiseless phantom*, so any
constant scale error affects truth and measurement identically and cancels. What
must be right is the **shape** — peaks at the correct frequencies — which
:func:`resample` and the tests below pin.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: One ``KEY = value`` pair inside a namelist block.
_ASSIGN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")


def _scalar(text: str):
    """Fortran literal -> python. Quoted stays a string, numbers become float/int."""
    text = text.strip().rstrip(",").strip()
    if text.startswith("'"):
        return text.strip("'")
    if re.fullmatch(r"[-+]?\d+", text):
        return int(text)
    try:
        return float(text)
    except ValueError:
        return text


def _namelists(lines: list[str]) -> list[tuple[str, dict, int]]:
    """Every ``$NAME ... $END`` block: ``(name, values, line after $END)``."""
    blocks: list[tuple[str, dict, int]] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped.startswith("$") and not stripped.startswith("$END"):
            name = stripped[1:].split()[0]
            values: dict = {}
            key = None
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("$END"):
                match = _ASSIGN.match(lines[index].strip())
                if match:
                    key = match.group(1)
                    values[key] = _scalar(match.group(2))
                elif key is not None and lines[index].strip():
                    # A value continued onto its own line (FILRAW does this).
                    values[key] = _scalar(lines[index])
                index += 1
            blocks.append((name, values, index + 1))
        index += 1
    return blocks


@dataclass
class BasisMetabolite:
    """One metabolite's basis spectrum, plus LCModel's scaling fields."""

    name: str
    spectrum: np.ndarray  # complex, NDATAB bins, unshifted FFT order
    conc: float = 1.0
    tramp: float = 1.0
    ishift: int = 0

    @property
    def fid(self) -> np.ndarray:
        """The time-domain signal. The file stores the spectrum; this inverts it."""
        return np.fft.ifft(self.spectrum)


@dataclass
class BasisSet:
    """A parsed ``.basis``: the header fields plus every metabolite."""

    metabolites: dict[str, BasisMetabolite]
    hzppm: float
    badelt: float  # dwell time (s)
    ndatab: int
    echot: float = 0.0
    seq: str = ""
    source: Path | None = field(default=None, repr=False)

    @property
    def names(self) -> list[str]:
        return list(self.metabolites)

    @property
    def bandwidth(self) -> float:
        return 1.0 / self.badelt

    def resample(self, dwell: float, points: int) -> dict[str, np.ndarray]:
        """Every metabolite as a FID on a ``(dwell, points)`` grid."""
        return {
            name: resample(m.spectrum, self.badelt, dwell, points)
            for name, m in self.metabolites.items()
        }

    def linewidth_ppm(self, *, dwell: float, points: int, hzppm: float,
                      reference: str = "NAA") -> float:
        """The narrowest line this basis can produce on that grid, in ppm.

        The floor for a basis-built sweep, and mostly set by the **grid** rather
        than by the basis: truncating to ``points * dwell`` seconds imposes a
        ``1/T`` broadening. On the real acquisition (4096 at 5 kHz, 0.82 s) that
        is 1.22 Hz and the measured floor is 0.0187 ppm; halve the points and it
        doubles. Which is also why the sharpest observed sub-voxel sits at
        0.019 ppm — that is the grid, not the shim.
        """
        from .lineshape import measured_fwhm

        fid = resample(self.metabolites[reference].spectrum, self.badelt,
                       dwell, points)
        freqs = np.fft.fftshift(np.fft.fftfreq(points, dwell))
        spectrum = np.fft.fftshift(np.fft.fft(fid)).real
        return abs(measured_fwhm(spectrum, freqs)) / hzppm


def resample(spectrum: np.ndarray, badelt: float, dwell: float,
             points: int) -> np.ndarray:
    """Basis spectrum -> FID on the acquisition's ``(dwell, points)`` grid.

    Two separate steps, and conflating them is what goes wrong:

    * **Bandwidth** is set by taking the central part of the spectrum. The basis
      is sampled faster than the data (10 kHz vs 5 kHz here), and decimating in
      time instead would fold everything outside the data's bandwidth back on
      top of the metabolites.
    * **Duration** is set by truncating in time afterwards. That is exactly what
      a shorter acquisition would have recorded, which is what the phantom
      stands in for.
    """
    spectrum = np.asarray(spectrum)
    ratio = dwell / badelt
    if ratio < 1:
        raise ValueError(
            f"basis dwell {badelt} is coarser than the target {dwell}; "
            f"upsampling a basis would invent bandwidth it never had"
        )
    keep = int(round(len(spectrum) / ratio))
    if keep < points:
        raise ValueError(
            f"basis holds {keep} points at dwell {dwell} but {points} were asked "
            f"for; the basis is too short for this acquisition"
        )

    centred = np.fft.fftshift(spectrum)
    start = (len(centred) - keep) // 2
    band = np.fft.ifftshift(centred[start:start + keep])
    # numpy's ifft divides by the length, so a narrower band would otherwise
    # come back scaled up by exactly the bandwidth reduction.
    fid = np.fft.ifft(band) * (keep / len(spectrum))
    return fid[:points]


def read_basis(path: str | Path) -> BasisSet:
    """Parse an LCModel ``.basis`` file."""
    path = Path(path)
    lines = path.read_text(errors="replace").splitlines()
    blocks = _namelists(lines)

    header: dict = {}
    for name in ("SEQPAR", "BASIS1"):
        for block_name, values, _ in blocks:
            if block_name == name:
                header |= values
                break
    for required in ("HZPPPM", "BADELT", "NDATAB"):
        if required not in header:
            raise ValueError(f"{path.name}: no {required} in the basis header")
    ndatab = int(header["NDATAB"])

    metabolites: dict[str, BasisMetabolite] = {}
    starts = [(v, after) for n, v, after in blocks if n == "BASIS" and "METABO" in v]
    for index, (values, after) in enumerate(starts):
        stop = starts[index + 1][1] if index + 1 < len(starts) else len(lines)
        # Data runs from just after this $END to the next metabolite's block.
        numbers: list[float] = []
        for line in lines[after:stop]:
            if line.strip().startswith("$"):
                break
            numbers.extend(float(x) for x in line.split())
        if len(numbers) < 2 * ndatab:
            raise ValueError(
                f"{path.name}: {values['METABO']} has {len(numbers) // 2} complex "
                f"points, expected {ndatab}"
            )
        data = np.asarray(numbers[: 2 * ndatab], dtype=float)
        name = str(values["METABO"]).strip()
        metabolites[name] = BasisMetabolite(
            name=name,
            spectrum=data[0::2] + 1j * data[1::2],
            conc=float(values.get("CONC", 1.0)),
            tramp=float(values.get("TRAMP", 1.0)),
            ishift=int(values.get("ISHIFT", 0)),
        )

    if not metabolites:
        raise ValueError(f"{path.name}: no $BASIS blocks with a METABO name")
    return BasisSet(
        metabolites=metabolites,
        hzppm=float(header["HZPPPM"]),
        badelt=float(header["BADELT"]),
        ndatab=ndatab,
        echot=float(header.get("ECHOT", 0.0)),
        seq=str(header.get("SEQ", "")),
        source=path,
    )
