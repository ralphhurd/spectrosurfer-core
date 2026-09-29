"""Read and write LCModel ``.RAW`` files (one FID, time domain).

Layout is a Fortran namelist header followed by one complex point per line::

     $NMID
     ID='bench_base'
     FMTDAT='(2E30.5)'
     VOLUME=     4.500000
     TRAMP=            1
     $END
                 99576.54688                   9193.01758
                 ...

``FMTDAT`` declares how LCModel *reads* the data: two ``E30.5`` fields, i.e.
columns 1–30 and 31–60. It does **not** describe how the numbers are written —
the file is fixed-point, not E-notation, and Fortran's edit descriptor happily
reads that. What matters is only that each value lands wholly inside its
30-column field.

:data:`LINE_FORMAT` reproduces the layout of the reference files exactly
(4 + 20 + 9 + 20 = 53 columns): the real part occupies columns 5–24, the
imaginary part columns 34–53. Both sit inside their field with ~6 columns to
spare, which is why the format is safe but also why it must not be "tidied" —
widening either number by more than six characters would push the imaginary part
past column 60 and LCModel would silently read garbage. :func:`write_raw`
asserts the column count on every line rather than trusting that.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Per-point line layout. See the module docstring before changing this.
LINE_FORMAT = "    %20.5f         %20.5f\n"

#: Column count of a rendered data line, excluding the newline.
LINE_WIDTH = 53

#: What LCModel is told about the data format. Two E30.5 fields.
FMTDAT = "(2E30.5)"

#: Default excited volume (ml) and amplitude scaling, as used by the reference
#: files. TRAMP/VOLUME only scale the reported concentrations.
DEFAULT_VOLUME = 4.5
DEFAULT_TRAMP = 1


@dataclass
class RawHeader:
    """The ``$NMID`` namelist of a ``.RAW`` file."""

    ident: str
    volume: float = DEFAULT_VOLUME
    tramp: int = DEFAULT_TRAMP
    fmtdat: str = FMTDAT


def _render_header(header: RawHeader) -> str:
    return (
        " $NMID\n"
        f" ID='{header.ident}'\n"
        f" FMTDAT='{header.fmtdat}'\n"
        f" VOLUME={header.volume:13.6f}\n"
        f" TRAMP={header.tramp:>13d}\n"
        " $END\n"
    )


def write_raw(
    path: str | Path,
    fid: np.ndarray,
    ident: str,
    *,
    volume: float = DEFAULT_VOLUME,
    tramp: int = DEFAULT_TRAMP,
) -> Path:
    """Write a complex ``fid`` to ``path`` in LCModel ``.RAW`` form.

    Raises ``ValueError`` if any point renders wider than its 30-column field —
    silently mis-columned data would be read by LCModel as a different number,
    not as an error.
    """
    path = Path(path)
    fid = np.asarray(fid)
    if fid.ndim != 1:
        raise ValueError(f"fid must be 1-D; got shape {fid.shape}")
    if not np.iscomplexobj(fid):
        raise ValueError("fid must be complex (real + imaginary parts)")
    if not np.all(np.isfinite(fid)):
        raise ValueError("fid contains NaN or Inf; LCModel cannot read those")

    lines = [_render_header(RawHeader(ident, volume, tramp))]
    for point in fid:
        line = LINE_FORMAT % (point.real, point.imag)
        if len(line.rstrip("\n")) != LINE_WIDTH:
            raise ValueError(
                f"value {point!r} renders {len(line.rstrip(chr(10)))} columns, "
                f"expected {LINE_WIDTH}; it would fall outside its E30.5 field "
                f"and be misread"
            )
        lines.append(line)
    path.write_text("".join(lines))
    return path


_HEADER_END = re.compile(r"^\s*\$END\s*$")
_ID = re.compile(r"^\s*ID\s*=\s*'(?P<v>.*)'\s*$")
_FMTDAT = re.compile(r"^\s*FMTDAT\s*=\s*'(?P<v>.*)'\s*$")
_VOLUME = re.compile(r"^\s*VOLUME\s*=\s*(?P<v>\S+)\s*$")
_TRAMP = re.compile(r"^\s*TRAMP\s*=\s*(?P<v>\S+)\s*$")


def read_raw(path: str | Path) -> tuple[np.ndarray, RawHeader]:
    """Read a ``.RAW`` file back into ``(fid, header)``.

    Used to round-trip our own output in tests, and to re-run a saved regional
    fit without repeating the recon.
    """
    path = Path(path)
    lines = path.read_text().splitlines()

    ident, fmtdat = "", FMTDAT
    volume, tramp = DEFAULT_VOLUME, DEFAULT_TRAMP
    body_start = None
    for i, line in enumerate(lines):
        if _HEADER_END.match(line):
            body_start = i + 1
            break
        for pattern, setter in (
            (_ID, "ident"), (_FMTDAT, "fmtdat"),
            (_VOLUME, "volume"), (_TRAMP, "tramp"),
        ):
            m = pattern.match(line)
            if m:
                value = m.group("v")
                if setter == "ident":
                    ident = value
                elif setter == "fmtdat":
                    fmtdat = value
                elif setter == "volume":
                    volume = float(value)
                else:
                    tramp = int(float(value))
                break
    if body_start is None:
        raise ValueError(f"{path.name}: no '$END' terminating the $NMID header")

    points: list[complex] = []
    for lineno, line in enumerate(lines[body_start:], start=body_start + 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(
                f"{path.name}:{lineno}: expected 2 values, got {len(parts)}"
            )
        points.append(complex(float(parts[0]), float(parts[1])))

    return np.array(points, dtype=complex), RawHeader(ident, volume, tramp, fmtdat)
