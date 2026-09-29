"""Convert LCModel's PostScript plots to PNG or PDF.

LCModel writes a ``.PS`` per fit — the spectrum, the fit, the residual and the
baseline, with the concentration table beside it. It is the primary artefact for
judging a fit; the numbers alone do not show a structured residual under a peak.

Conversion is deliberately a **post-step**: a missing Ghostscript leaves you with
the ``.PS`` files and no previews, rather than failing a run that has already
done the expensive part (``docs/recon-plan.md`` §3.7).

LCModel emits landscape pages. Ghostscript's page-rotation heuristics get this
wrong often enough that rotation is set explicitly here rather than left to
``-dAutoRotatePages``.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Sequence

#: Readable on screen without being enormous; override per call.
DEFAULT_DPI = 150

GHOSTSCRIPT_NAMES = ("gs", "gswin64c", "gswin32c")


class GhostscriptMissing(RuntimeError):
    """Ghostscript is not installed, so plots cannot be converted."""


def ghostscript() -> str | None:
    """Path to a Ghostscript binary, or ``None`` if there isn't one."""
    for name in GHOSTSCRIPT_NAMES:
        found = shutil.which(name)
        if found:
            return found
    return None


def _run(args: Sequence[str]) -> None:
    proc = subprocess.run(args, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"ghostscript failed ({proc.returncode})\n{proc.stdout}\n{proc.stderr}"
        )


def ps_to_png(
    ps: str | Path,
    out: str | Path | None = None,
    *,
    dpi: int = DEFAULT_DPI,
    landscape: bool = True,
) -> Path:
    """Render a ``.PS`` to a PNG. Returns the output path.

    ``landscape=True`` matches what LCModel writes; set it False only if a
    future version changes orientation.
    """
    ps = Path(ps)
    if not ps.exists():
        raise FileNotFoundError(ps)
    binary = ghostscript()
    if binary is None:
        raise GhostscriptMissing(
            "Ghostscript not found — install it (brew install ghostscript) or "
            "open the .PS directly. The fit itself is unaffected."
        )
    out = Path(out) if out else ps.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)

    args = [
        binary, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
        "-sDEVICE=png16m", f"-r{dpi}",
        "-dAutoRotatePages=/None",
        "-dUseCropBox",
        f"-sOutputFile={out}",
    ]
    if landscape:
        # LCModel's page is landscape. Orientation 1 is the one that comes out
        # the right way up — 3 is the same aspect but rotated 180 degrees, which
        # renders the whole plot and its concentration table upside down.
        args += ["-c", "<</Orientation 1>> setpagedevice", "-f"]
    args.append(str(ps))
    _run(args)
    if not out.exists():
        raise RuntimeError(f"ghostscript reported success but {out} is missing")
    return out


def ps_to_pdf(ps: str | Path, out: str | Path | None = None,
              *, landscape: bool = True) -> Path:
    """Render a ``.PS`` to PDF — the manuscript-facing form.

    Takes the same ``Orientation 1`` as :func:`ps_to_png`. Without it the page
    comes out rotated 90 degrees anticlockwise: ``-dAutoRotatePages=/None`` stops
    Ghostscript guessing, but LCModel's landscape page then needs telling which
    way is up, and the PNG and PDF paths must not disagree about that.
    """
    ps = Path(ps)
    binary = ghostscript()
    if binary is None:
        raise GhostscriptMissing("Ghostscript not found")
    out = Path(out) if out else ps.with_suffix(".pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    args = [
        binary, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
        "-sDEVICE=pdfwrite", "-dAutoRotatePages=/None",
        f"-sOutputFile={out}",
    ]
    if landscape:
        args += ["-c", "<</Orientation 1>> setpagedevice", "-f"]
    args.append(str(ps))
    _run(args)
    return out


def combine_pdfs(pdfs: Iterable[str | Path], out: str | Path) -> Path:
    """Assemble several PDFs into one multi-page file.

    Used to collect a study's regional fits into a single reviewable document.
    """
    binary = ghostscript()
    if binary is None:
        raise GhostscriptMissing("Ghostscript not found")
    pdfs = [str(Path(p)) for p in pdfs]
    if not pdfs:
        raise ValueError("no PDFs to combine")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _run([
        binary, "-q", "-dNOPAUSE", "-dBATCH", "-dSAFER",
        "-sDEVICE=pdfwrite", f"-sOutputFile={out}", *pdfs,
    ])
    return out
