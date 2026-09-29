"""Invoke the LCModel binary on a control file.

LCModel reads its control namelist from **standard input** (``LCModel.f``: "On
unit LCONTR (must be standard input)") and writes its outputs to the absolute
paths named inside that namelist.

Each run happens in its own scratch directory. LCModel is Fortran and drops
``fort.*`` unit files beside the working directory; concurrent runs sharing a cwd
would overwrite each other's, which is the kind of failure that shows up as one
voxel in eighty-one being subtly wrong.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from typing import Protocol


class LCModelControl(Protocol):
    """What the runner needs from a control: the paths it checks and ``write``.

    Each consumer keeps its own control class (SpectroSurfer's sLASER defaults,
    bruker-mrs's STEAM ones); anything with these attributes runs here.
    """

    basis: Path
    raw: Path
    tab: Path | None
    csv: Path | None
    ps: Path | None

    def write(self, path: Path) -> Path: ...
from .tab import TabResult, parse_tab

#: Overridable so a server install (or CI) can point elsewhere.
BINARY_ENV_VAR = "LCMODEL_BINARY"
DEFAULT_BINARY = Path.home() / "LCModel" / "LCModel"

#: Generous: a single voxel fit is seconds, but a loaded machine can stall.
DEFAULT_TIMEOUT_S = 300


class LCModelError(RuntimeError):
    """LCModel failed, or produced none of the outputs it was asked for."""


def default_binary() -> Path:
    """The configured LCModel binary: ``$LCMODEL_BINARY``, else the usual path."""
    env = os.environ.get(BINARY_ENV_VAR)
    return Path(env).expanduser() if env else DEFAULT_BINARY


@dataclass
class RunResult:
    """Outcome of one LCModel invocation."""

    control: Path
    returncode: int
    stdout: str
    stderr: str
    tab: Path | None = None
    csv: Path | None = None
    ps: Path | None = None


def run_control(
    control: LCModelControl,
    *,
    binary: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
    keep_scratch: bool = False,
) -> RunResult:
    """Run ``control`` through LCModel and return where its outputs landed.

    Raises :class:`LCModelError` on a missing binary, a non-zero exit, a timeout,
    or when a requested output file was not produced. That last check matters:
    LCModel can exit 0 having written nothing useful, and a silently absent
    ``.tab`` would otherwise surface much later as a missing voxel.
    """
    binary = Path(binary).expanduser() if binary else default_binary()
    if not binary.exists():
        raise LCModelError(
            f"LCModel binary not found at {binary}. Set ${BINARY_ENV_VAR} or pass "
            f"binary=..."
        )
    if not control.basis.exists():
        raise LCModelError(f"basis set not found: {control.basis}")
    if not control.raw.exists():
        raise LCModelError(f"input .RAW not found: {control.raw}")

    for path in (control.tab, control.csv, control.ps):
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    scratch = Path(tempfile.mkdtemp(prefix="lcmodel-"))
    control_path = scratch / "CONTROL"
    control.write(control_path)
    try:
        with open(control_path) as stdin:
            proc = subprocess.run(
                [str(binary)],
                stdin=stdin,
                capture_output=True,
                text=True,
                cwd=scratch,
                timeout=timeout,
            )
    except subprocess.TimeoutExpired as exc:
        raise LCModelError(
            f"LCModel timed out after {timeout}s on {control.raw.name}"
        ) from exc
    finally:
        if keep_scratch:
            kept = control.raw.with_suffix(".scratch")
            shutil.rmtree(kept, ignore_errors=True)
            shutil.move(str(scratch), str(kept))
        else:
            shutil.rmtree(scratch, ignore_errors=True)

    if proc.returncode != 0:
        raise LCModelError(
            f"LCModel exited {proc.returncode} on {control.raw.name}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )

    missing = [
        str(p) for p in (control.tab, control.csv, control.ps)
        if p is not None and not p.exists()
    ]
    if missing:
        raise LCModelError(
            f"LCModel exited 0 but did not write: {missing}\n"
            f"--- stdout ---\n{proc.stdout}"
        )

    return RunResult(
        control=control_path,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        tab=control.tab,
        csv=control.csv,
        ps=control.ps,
    )


def fit(
    control: LCModelControl,
    *,
    binary: str | Path | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> TabResult:
    """Run ``control`` and parse the resulting ``.tab``.

    The convenience the per-voxel loop actually wants. Requires ``control.tab``
    to be set — the ``.tab`` is what carries FWHM and S/N.
    """
    if control.tab is None:
        raise ValueError("control.tab must be set to parse a fit result")
    run_control(control, binary=binary, timeout=timeout)
    return parse_tab(control.tab)
