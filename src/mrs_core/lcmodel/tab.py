"""Parse an LCModel ``.tab`` fit report.

Structure is a header followed by ``$$`` sections, each declaring its own line
count::

    LCModel (Version 6.3-1N)
    P88064.7_16_16.out Calib= 1.00

    $$CONC 43 lines in following concentration table = NCONC+1
        Conc.  %SD /Cre+PC  Metabolite
     3.50E-03 170% 3.4E-02 Ala
     ...
    $$MISC  6 lines in following misc. output table
      FWHM = 0.053 ppm    S/N =  19
      ...
    $$DIAG  4 lines in following diagnostic table:
       1 warning   MYBASI  8

Sections are located by their declared line counts rather than by scanning for
blank lines, and fields are matched by regex rather than by character offset.
The MATLAB implementation this replaces did the opposite — it sliced fixed
offsets (``lcm1(11:end)``) and hunted for ``'p'`` and ``'='`` to find the FWHM
and S/N (``reference/matlab/recon_slaser_csi_lcmodel_snr_fwhm.m``). That works
until a field width shifts, and then it mis-parses rather than failing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

#: ``$$CONC 43 lines in following concentration table = NCONC+1``
_SECTION = re.compile(r"^\$\$(?P<name>[A-Z]+)\s+(?P<count>\d+)\s+lines")

_NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"

#: `` 3.50E-03 170% 3.4E-02 Ala`` — metabolite names carry ``+`` but no spaces.
#:
#: The name is **not** reliably separated from the ratio. LCModel writes the
#: ratio right-justified in a fixed-width field, and a short value leaves that
#: field's last column holding a ``+`` which then abuts the name::
#:
#:     0.189 659% 1.6E-02 -CrCH2     <- 7-char ratio, space before the name
#:     3.276  16%   4.588+-CrCH2     <- 5-char ratio, no space at all
#:
#: Both rows name the same metabolite, ``-CrCH2``. Requiring whitespace there
#: aborted a whole study on the one sub-voxel where the basis's Cr-CH2
#: subtraction came out large. The optional ``\+`` absorbs it; a leading ``+`` is
#: never part of a name, since LCModel uses it only *between* components as in
#: ``NAA+NAAG``.
_CONC_ROW = re.compile(
    rf"^\s*(?P<conc>{_NUMBER})"
    rf"\s+(?P<sd>\d+)%"
    rf"\s+(?P<ratio>{_NUMBER})"
    rf"\+?\s*(?P<name>\S+)\s*$"
)

#: ``  FWHM = 0.053 ppm    S/N =  19``
#:
#: ``****`` is accepted for either field. Fortran fills a fixed-width field with
#: asterisks when the value does not fit, and a **noiseless** spectrum overflows
#: the S/N field — which is exactly what the bias study's null test feeds in.
#: Raising there would make the one case with no noise the one case that cannot
#: be parsed.
_FWHM_SNR = re.compile(
    r"FWHM\s*=\s*(?P<fwhm>[-+0-9.]+(?:[eE][-+]?\d+)?|NaN|\*+)\s*ppm"
    r"\s+S/N\s*=\s*(?P<snr>[-+0-9.]+(?:[eE][-+]?\d+)?|NaN|\*+)",
    re.IGNORECASE,
)

#: The rest of the ``$$MISC`` block. These describe the **baseline
#: parameterisation**, and they are not cosmetic: on `testcsi53`'s centre voxel a
#: 0.026 % change in HZPPPM flipped the fit between 29 and 28 spline knots, and
#: every concentration moved ~7 % with it. RH's single-voxel bias study found the
#: same — knot count was the key variable. A fit whose knot count is not recorded
#: cannot be compared with another, because a branch flip is indistinguishable
#: from a real effect.
#:
#: ``  Data shift = 0.029 ppm``
_DATA_SHIFT = re.compile(r"Data\s+shift\s*=\s*(" + _NUMBER + r")\s*ppm", re.I)
#: ``  Ph:   0 deg      -1.5 deg/ppm``
_PHASE = re.compile(r"Ph:\s*(" + _NUMBER + r")\s*deg\s+(" + _NUMBER + r")\s*deg/ppm", re.I)
#: ``  alphaB,S = 1.6E-02,   1.0E+02``
_ALPHA = re.compile(r"alphaB\s*,\s*S\s*=\s*(" + _NUMBER + r")\s*,\s*(" + _NUMBER + r")", re.I)
#: ``   29 spline knots.   Ns = 6(2)``
_KNOTS = re.compile(r"(\d+)\s+spline\s+knots\.?(?:\s*Ns\s*=\s*(\d+))?", re.I)

#: LCModel's "undefined fit" sentinel in the %SD column.
UNDEFINED_SD = 999.0


def _to_float(token: str) -> float:
    try:
        return float(token)
    except ValueError:
        return math.nan


@dataclass(frozen=True)
class Concentration:
    """One row of the ``$$CONC`` table."""

    metabolite: str
    concentration: float
    pct_sd: float  # CRLB; UNDEFINED_SD means LCModel could not determine it
    ratio: float  # to Cre+PCr

    @property
    def is_undefined(self) -> bool:
        return self.pct_sd >= UNDEFINED_SD


@dataclass
class TabResult:
    """A parsed ``.tab`` report."""

    concentrations: list[Concentration]
    fwhm_ppm: float
    snr: float
    version: str = ""
    title: str = ""
    diagnostics: list[str] = field(default_factory=list)
    misc: list[str] = field(default_factory=list)

    #: Baseline parameterisation, from ``$$MISC``. NaN/None when absent. See
    #: the module constants: these decide which solution branch a fit is on.
    n_knots: int | None = None
    ns: int | None = None
    alpha_b: float = math.nan
    alpha_s: float = math.nan
    data_shift_ppm: float = math.nan
    phase0_deg: float = math.nan
    phase1_deg_per_ppm: float = math.nan

    @property
    def metabolites(self) -> list[str]:
        return [c.metabolite for c in self.concentrations]

    def by_metabolite(self) -> dict[str, Concentration]:
        return {c.metabolite: c for c in self.concentrations}


def _sections(lines: list[str]) -> dict[str, list[str]]:
    """Split into ``{name: body_lines}`` using each section's declared count."""
    found: dict[str, list[str]] = {}
    for i, line in enumerate(lines):
        m = _SECTION.match(line)
        if not m:
            continue
        # The count includes the section's own header row where it has one, so
        # take the declared number of lines following the $$ marker and let the
        # per-section parser skip any column header.
        count = int(m.group("count"))
        found[m.group("name")] = lines[i + 1 : i + 1 + count]
    return found


class NoConcentrations(ValueError):
    """LCModel wrote a ``.tab`` but no concentrations.

    Not a format change and not a parsing failure: LCModel is reporting that it
    could not fit this voxel, and its diagnostics say so. Typed so a caller can
    tell "this one voxel failed" from "the file format moved under us" — the
    first is a voxel to exclude and carry on past, the second is a bug. Both
    used to raise a bare ``ValueError``, so one bad sub-voxel aborted a
    99-voxel study and discarded 98 good fits.
    """

    def __init__(self, path: Path, diagnostics: list[str]) -> None:
        self.path = path
        self.diagnostics = diagnostics
        detail = "; ".join(diagnostics) if diagnostics else "no FATAL diagnostic"
        super().__init__(f"{path.name}: LCModel produced no $$CONC ({detail})")


def _fatal_diagnostics(sections: dict[str, list[str]]) -> list[str]:
    """The FATAL rows of ``$$DIAG``, e.g. ``1 FATAL TWOREG 4``.

    Passed through verbatim rather than interpreted. The codes name LCModel's
    own internals (``TWOREG``; ``RFALSI`` is its regula-falsi root finder) and
    the manual is where to look them up — inventing an explanation here would
    be guessing at another program's failure.
    """
    return [" ".join(row.split())
            for row in sections.get("DIAG", []) if "FATAL" in row]


def parse_tab(path: str | Path) -> TabResult:
    """Parse a ``.tab`` file into a :class:`TabResult`.

    Raises ``ValueError`` when a required section is missing or a concentration
    row does not match the expected shape — a format change must surface as an
    error, not as silently dropped metabolites. The one case that is *not* a
    format problem raises :class:`NoConcentrations`: a fit LCModel abandoned.
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    sections = _sections(lines)

    if "CONC" not in sections:
        raise NoConcentrations(path, _fatal_diagnostics(sections))

    concentrations: list[Concentration] = []
    for row in sections["CONC"]:
        if not row.strip():
            continue
        m = _CONC_ROW.match(row)
        if not m:
            # The table's own column header is the one expected non-match.
            if "Metabolite" in row and "%SD" in row:
                continue
            raise ValueError(f"{path.name}: unparsable $$CONC row: {row!r}")
        concentrations.append(
            Concentration(
                metabolite=m.group("name"),
                concentration=_to_float(m.group("conc")),
                pct_sd=_to_float(m.group("sd")),
                ratio=_to_float(m.group("ratio")),
            )
        )
    if not concentrations:
        # Same situation as a missing section: LCModel wrote the table and put
        # nothing in it. Typed the same way so callers need one except clause.
        raise NoConcentrations(path, _fatal_diagnostics(sections))

    misc = [ln for ln in sections.get("MISC", []) if ln.strip()]
    fwhm, snr = math.nan, math.nan
    for line in misc:  # search the block, don't assume it is the first line
        m = _FWHM_SNR.search(line)
        if m:
            fwhm = _to_float(m.group("fwhm"))
            snr = _to_float(m.group("snr"))
            break
    else:
        if misc:
            raise ValueError(
                f"{path.name}: $$MISC has no 'FWHM = … ppm  S/N = …' line; "
                f"the report format may have changed"
            )

    extra: dict = {}
    for line in misc:
        if (m := _DATA_SHIFT.search(line)):
            extra["data_shift_ppm"] = _to_float(m.group(1))
        if (m := _PHASE.search(line)):
            extra["phase0_deg"] = _to_float(m.group(1))
            extra["phase1_deg_per_ppm"] = _to_float(m.group(2))
        if (m := _ALPHA.search(line)):
            extra["alpha_b"] = _to_float(m.group(1))
            extra["alpha_s"] = _to_float(m.group(2))
        if (m := _KNOTS.search(line)):
            extra["n_knots"] = int(m.group(1))
            if m.group(2):
                extra["ns"] = int(m.group(2))

    return TabResult(
        **extra,
        concentrations=concentrations,
        fwhm_ppm=fwhm,
        snr=snr,
        version=lines[0].strip() if lines else "",
        title=lines[1].strip() if len(lines) > 1 else "",
        diagnostics=[ln.strip() for ln in sections.get("DIAG", []) if ln.strip()],
        misc=misc,
    )
