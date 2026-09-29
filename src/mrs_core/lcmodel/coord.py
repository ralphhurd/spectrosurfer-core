"""Read an LCModel ``.COORD``: the fit as numbers rather than a picture.

The ``.PS`` plot is the artefact people look at; the ``.COORD`` is the same
information in a form that can be arithmetic. It carries, on a common ppm axis
over the fitted range:

* the **phased data** LCModel actually fitted,
* its **total fit**,
* the **spline background**,
* and **one curve per component** — including the macromolecules and lipids,
  which are LCModel's own simulated components and appear in no basis file.

That last point is what makes the §3.11 phantom tractable. The non-metabolite
composite RH asked for — "MM's and spline baseline" — is available directly,
with no need to reconstruct anything LCModel does internally, and each
metabolite's own contribution comes out separately so a titration is a scale
factor on one curve.

**Component curves are drawn on top of the baseline.** A metabolite's own
contribution is ``curve - background``; taking the curve as-is would add a copy
of the baseline per metabolite. :meth:`Coord.contribution` does the subtraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: ``  881 points on ppm-axis = NY``
_PPM_HEADER = re.compile(r"(\d+)\s+points on ppm-axis")
#: `` NY phased data points follow`` / `` NY points of the fit to the data follow``
_DATA_HEADER = re.compile(r"NY\s+phased data points follow", re.I)
_FIT_HEADER = re.compile(r"NY\s+points of the fit to the data follow", re.I)
_BACKGROUND_HEADER = re.compile(r"NY\s+background values follow", re.I)
#: `` Glu      Conc. = 3.78E+02``
_COMPONENT = re.compile(r"^\s*(?P<name>\S+)\s+Conc\.\s*=\s*(?P<conc>\S+)\s*$")

#: LCModel's simulated non-metabolite components. They are not in the basis —
#: this basis is the ``no_mm`` one — so the ``.COORD`` is the only place their
#: shapes can be obtained.
NON_METABOLITE_PREFIXES = ("MM", "Lip")


def _is_non_metabolite(name: str) -> bool:
    return name.startswith(NON_METABOLITE_PREFIXES)


@dataclass
class Coord:
    """A parsed ``.COORD``. All arrays share the ``ppm`` axis."""

    ppm: np.ndarray
    data: np.ndarray
    fit: np.ndarray
    background: np.ndarray
    #: name -> the curve as plotted, i.e. **including** the background.
    curves: dict[str, np.ndarray] = field(default_factory=dict)
    #: name -> the concentration LCModel reported for it.
    concentrations: dict[str, float] = field(default_factory=dict)
    source: Path | None = field(default=None, repr=False)

    def contribution(self, name: str) -> np.ndarray:
        """One component's own signal, with the baseline taken back off."""
        return self.curves[name] - self.background

    @property
    def metabolites(self) -> list[str]:
        return [n for n in self.curves if not _is_non_metabolite(n)]

    @property
    def non_metabolites(self) -> list[str]:
        return [n for n in self.curves if _is_non_metabolite(n)]

    def composite(self) -> np.ndarray:
        """Everything that is not a metabolite: baseline + MM + lipids.

        This is the term the phantom re-adds unchanged while the metabolites are
        titrated — RH's "convenient non-metabolite signal to add".
        """
        total = self.background.copy()
        for name in self.non_metabolites:
            total += self.contribution(name)
        return total

    def metabolite_signal(self) -> np.ndarray:
        """The summed metabolite contributions, baseline excluded."""
        total = np.zeros_like(self.background)
        for name in self.metabolites:
            total += self.contribution(name)
        return total

    @property
    def residual(self) -> np.ndarray:
        """``data - fit`` — what the model did not explain."""
        return self.data - self.fit

    # --- conveniences carried over from bruker-mrs ``lcmodel/coord.py`` ------
    @property
    def baseline(self) -> np.ndarray:
        """The spline background (bruker-mrs's name for :attr:`background`)."""
        return self.background

    @property
    def metabolite_fit(self) -> np.ndarray:
        """The fit with the spline baseline removed."""
        return self.fit - self.background

    def band(self, low: float, high: float) -> np.ndarray:
        """Index mask for a ppm window."""
        return (self.ppm >= min(low, high)) & (self.ppm <= max(low, high))

    def residual_rms(self, low: float, high: float) -> float:
        mask = self.band(low, high)
        return float(np.sqrt(np.mean(self.residual[mask] ** 2))) if mask.any() else float("nan")


def _read_block(lines: list[str], start: int, count: int) -> tuple[np.ndarray, int]:
    """Read ``count`` free-format floats from ``lines[start:]``."""
    values: list[float] = []
    index = start
    while index < len(lines) and len(values) < count:
        try:
            values.extend(float(tok) for tok in lines[index].split())
        except ValueError:
            break  # a header line: the block ended early
        index += 1
    if len(values) < count:
        raise ValueError(f"expected {count} values, found {len(values)}")
    return np.asarray(values[:count]), index


def read_coord(path: str | Path) -> Coord:
    """Parse an LCModel ``.COORD`` file."""
    path = Path(path)
    lines = path.read_text(errors="replace").splitlines()

    n = None
    for index, line in enumerate(lines):
        m = _PPM_HEADER.search(line)
        if m:
            n = int(m.group(1))
            ppm, index = _read_block(lines, index + 1, n)
            break
    if n is None:
        raise ValueError(f"{path.name}: no 'points on ppm-axis' header")

    sections: dict[str, np.ndarray] = {}
    curves: dict[str, np.ndarray] = {}
    concentrations: dict[str, float] = {}
    while index < len(lines):
        line = lines[index]
        if _DATA_HEADER.search(line):
            sections["data"], index = _read_block(lines, index + 1, n)
            continue
        if _FIT_HEADER.search(line):
            sections["fit"], index = _read_block(lines, index + 1, n)
            continue
        if _BACKGROUND_HEADER.search(line):
            sections["background"], index = _read_block(lines, index + 1, n)
            continue
        m = _COMPONENT.match(line)
        if m:
            name = m.group("name")
            try:
                curve, index = _read_block(lines, index + 1, n)
            except ValueError:
                index += 1
                continue
            curves[name] = curve
            concentrations[name] = float(m.group("conc"))
            continue
        index += 1

    missing = {"data", "fit", "background"} - set(sections)
    if missing:
        raise ValueError(f"{path.name}: .COORD has no {sorted(missing)} section")

    return Coord(
        ppm=ppm, data=sections["data"], fit=sections["fit"],
        background=sections["background"], curves=curves,
        concentrations=concentrations, source=path,
    )


#: bruker-mrs's name for :func:`read_coord`.
parse_coord = read_coord
