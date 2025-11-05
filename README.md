# cfdem-vtk

Companion analysis code for the manuscript “Multiphase heat transfer and design optimization of a particle heater for long-duration energy storage.”

This package extracts wall-focused metrics from MFIX CFD‑DEM outputs (VTU/VTP/VTK plus CSV time series) and produces the CSV/JSON/PNG artifacts used throughout the study: wall-average temperatures/HTC time series, particle outlet temperatures, reduced-order overall HTC, and spatial profiles/plots.

## Why this exists (paper context)

- Runs directly on MFIX CFD‑DEM case folders (e.g., `freeflowing`, `sen0.005`, `sen0.009`).
- Computes the wall-averaged quantities required to compare designs and perform overall HTC estimation from particle energetics.
- Generates reproducible figures/tables by writing to `<case_dir>/analysis` in a consistent, manuscript-friendly structure.

If you use these tools in derivative work, please cite both the manuscript and this toolkit (see “Cite” below).

## Install

Use your Python environment for the analysis and install in editable mode:

```powershell
python -m pip install -e .
```

Test that the CLI is available:

```powershell
cfdem-vtk --help
```

## Expected case layout

Point the commands at a single MFIX case directory containing, for example:

- `AIR.pvd`, `SAND.pvd`
- `FREEFLOW_boundary.vtk` (or equivalent boundary VTK)
- `VTK_OUTPUT/` with VTU/VTP frames and `VTU_FRAME_INDEX.TXT`
- Optional CSV time series such as `MASSINLET.csv`, `MASSOUTLET.csv`, `TEMP_OUT.csv`

Your repo already includes such cases, e.g. `freeflowing/`, `35/sen0.005/`, etc.

## Outputs location (default)

All generated artifacts are saved to a dedicated `analysis` subfolder inside your case directory. Even if you pass the case directory with `--output`, the tool will still write under `<case_dir>/analysis`.

Examples:
- `<case_dir>/analysis/wall_overall_timeseries.csv`
- `<case_dir>/analysis/overall_htc_reduced_order.json`
- `<case_dir>/analysis/comprehensive_analysis_t700.png`

## Quick start: reproduce key artifacts for a case

From within a case folder like `freeflowing`:

```powershell
# 1) Wall overall averages time series (CSV; optional plotting inside)
cfdem-vtk wall-timeseries . --start 0 --end 700

# 2) Particle outlet temperature time series (CSV)
cfdem-vtk particle-outlet . --start 0 --end 700 --axis y --position max

# 3) Overall HTC from particle energetics and wall mean temperature (JSON)
cfdem-vtk htc-from-particles . ^
	--start 500 --end 600 ^
	--particle-mdot 0.1 --particle-cp 1184.35 --particle-tin 300 ^
	--boundary-vtk .\FREEFLOW_boundary.vtk

# 4) Reduced-order overall HTC (uses mass flux per unit depth; JSON)
cfdem-vtk htc-reduced-order . ^
	--start 500 --end 600 ^
	--particle-cp 1184.35 --particle-tin 300 ^
	--boundary-vtk .\FREEFLOW_boundary.vtk

# 5) Spatial profiles at one timestep (CSV)
cfdem-vtk spatial-profile . --timestep 700 --axis y --bins 50

# 6) Comprehensive multi-panel spatial plot (PNG)
cfdem-vtk comprehensive-plot . ^
	--timestep 700 --axis y --bins 50 ^
	--boundary-vtk .\FREEFLOW_boundary.vtk ^
	--timeseries-csv .\analysis\wall_overall_timeseries.csv
```

Notes
- Pick `--axis` among `x|y|z` aligned with your outlet direction; `--position` can be `min|max|value` for a numeric coordinate.
- For the full-physics HTC (`htc-from-particles`), `--particle-mdot` is the solid mass flow rate (kg/s) for the simulation domain. If you report per-unit-depth values in the paper, use `htc-reduced-order` which relies on mass flux/geometry instead of total mdot.

## Filtering and bounds (wall HTC)

By default, wall HTC outliers are filtered and numeric bounds apply. You can customize:
- `--no-filter` disables outlier filtering
- `--htc-min/--htc-max` to set numeric bounds (defaults: -1000 to 50000 W/m²K)

## Python API

```python
from cfdem_vtk import VTKAnalyzer, WallAnalyzer

case = r"c:\\path\\to\\case"

# Wall time series
wa = WallAnalyzer(case)
df = wa.wall_time_series()  # writes <case>/analysis/wall_overall_timeseries.csv

# Reduced-order HTC
wa = WallAnalyzer(case)
res = wa.overall_htc_reduced_order()  # writes <case>/analysis/overall_htc_reduced_order.json

# Spatial profile (one timestep)
an = VTKAnalyzer(case)
wall_prof = an.extract_wall_spatial_profile(timestep=700, axis="y", n_bins=50)
```

See `README_SPATIAL_ANALYSIS.md` for details on spatial profiles and comprehensive plots.

## Reproducibility tips

- Keep raw MFIX outputs immutable; write all analysis to `<case>/analysis` (default behavior).
- Record the time window used for HTC estimation (`--start/--end`) alongside the JSON outputs when reporting results.
- If running multiple cases (e.g., different baffle designs), keep one analysis folder per case to simplify comparisons.

## Cite

If this toolkit supports your work, please cite the manuscript and this analysis package. Example BibTeX entries (fill in DOI and publication details when available):

```bibtex
@article{particle_heater_mfix_2025,
	title   = {Multiphase heat transfer and design optimization of a particle heater for long-duration energy storage},
	author  = {Author, First and Author, Second and Author, Third},
	journal = {Journal Name},
	year    = {2025},
	doi     = {10.XXXX/XXXX},
}

@software{cfdem_vtk_toolkit,
	title   = {cfdem-vtk: Wall-focused VTK analysis tools for MFIX CFD-DEM},
	author  = {Author, First},
	year    = {2025},
	url     = {https://github.com/your-org-or-user/your-repo},
}
```

## License

See `LICENSE` for details.
