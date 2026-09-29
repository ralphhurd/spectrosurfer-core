# Changelog

## 0.1.0 — 2026-09-28

First version, extracted from mrsi-lcmodel-pipeline (SpectroSurfer) and bruker-mrs
so a recon fix lands once. Code is moved, not rewritten: each consumer must
reproduce its earlier outputs bit for bit.

- `ecc`: residual-water ECC (brick / taper low-pass, smooth phase model,
  hold / linear extrapolation).
- `water`: joint-fit HSVD water removal (`fit="kept"` for legacy runs), the
  dominant-water-pool split, pure water subtraction (`band_hz=None` = the real
  closed form).
- `align`: per-shot phase / frequency alignment, coherence.
- `qc`: water FWHM, residual/reference lineshape ratio.
- `lcmodel`: `.RAW` read/write, `.tab` and `.coord` parsers, the runner (any
  control object with `.write()`), PostScript → PDF/PNG.
- `basis`, `lineshape`: LCModel `.BASIS` reader and lineshape helpers.
