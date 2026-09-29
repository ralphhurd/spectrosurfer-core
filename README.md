# mrs-core

Vendor-neutral MR spectroscopy recon and LCModel plumbing, shared by
[SpectroSurfer](https://github.com/ralphhurd/mrsi-lcmodel-pipeline) (GE, 3 T),
bruker-mrs (Bruker, 11.7 T) and cpb-mrs (GE/Siemens, 3 T).

**Arrays in, arrays out.** No scanner file formats, no geometry, no study logic —
those stay in each consumer. What is here is what at least two of them use:

| module | what |
|---|---|
| `mrs_core.ecc` | residual-water eddy-current correction: `water_reference`, `phase_model`, `phase_from_water`, `ecc_phase` |
| `mrs_core.water` | `hsvd_water` / `remove_water`, `dominant_water`, `residual_fraction`, `pure_water_subtraction` |
| `mrs_core.align` | `align_frames`, `align_frequency`, `frame_frequencies`, `coherence` |
| `mrs_core.qc` | `water_fwhm_ppm`, `lineshape_ratio`, `ppm_axis` |
| `mrs_core.lcmodel` | `raw` (.RAW/.H2O), `tab`, `coord`, `runner`, `plots` |
| `mrs_core.basis`, `mrs_core.lineshape` | `.BASIS` reader, lineshape helpers |

## The constants rule

Field- and protocol-dependent numbers are **keyword arguments**. The defaults are
SpectroSurfer's 3 T values (ECC low-pass 40 Hz; HSVD order 32, 50 Hz, 1024
points); a consumer at another field passes its own and keeps them in its own
code (bruker-mrs passes HSVD 64 / 130 Hz / 2048 at 11.7 T). The water stop band
scales with field strength.

Legacy switches stay (`reference="brick"`, `fit="kept"`, `band_hz=None`) so every
consumer can reproduce its published numbers.

## Using it

Consumers depend on it as a local editable path, next to their own checkout:

```toml
[project]
dependencies = ["mrs-core"]

[tool.uv.sources]
mrs-core = { path = "../mrs-core", editable = true }
```

On svid3 it is rsynced to `~/mrs-core` alongside `~/mrsi-lcmodel-pipeline`.

```bash
uv run --extra dev pytest -q
```
