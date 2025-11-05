from __future__ import annotations

import argparse
from pathlib import Path

from .analyzer import VTKAnalyzer
from .wall import WallAnalyzer, WallAnalysisConfig


def _cmd_wall_timeseries(args: argparse.Namespace) -> int:
	cfg = WallAnalysisConfig(
		start_time=args.start, 
		end_time=args.end, 
		output_dir=args.output,
		filter_outliers=not args.no_filter,
		htc_min=args.htc_min,
		htc_max=args.htc_max
	)
	w = WallAnalyzer(args.case_dir, cfg)
	df = w.wall_time_series()
	if args.plot:
		w.plots(df)
	return 0


def _cmd_particle_outlet(args: argparse.Namespace) -> int:
	cfg = WallAnalysisConfig(
		start_time=args.start,
		end_time=args.end,
		output_dir=args.output,
		particle_temp_field=args.temp_field,
		axis=args.axis,
		position=args.position,
		thickness_frac=args.thickness_frac,
		thickness_abs=args.thickness_abs,
	)
	w = WallAnalyzer(args.case_dir, cfg)
	df = w.particle_outlet_timeseries()
	print(df.tail(3))
	return 0


def _cmd_htc_from_particles(args: argparse.Namespace) -> int:
	cfg = WallAnalysisConfig(
		start_time=args.start,
		end_time=args.end,
		output_dir=args.output,
		particle_temp_field=args.temp_field,
		axis=args.axis,
		position=args.position,
		thickness_frac=args.thickness_frac,
		thickness_abs=args.thickness_abs,
		particle_mdot=args.particle_mdot,
		particle_cp=args.particle_cp,
		particle_tin=args.particle_tin,
		wall_area=args.wall_area,
		boundary_vtk_path=args.boundary_vtk,
		filter_outliers=not args.no_filter,
		htc_min=args.htc_min,
		htc_max=args.htc_max,
	)
	w = WallAnalyzer(args.case_dir, cfg)
	res = w.overall_htc_from_particles()
	print(res)
	return 0


def _cmd_htc_reduced_order(args: argparse.Namespace) -> int:
	cfg = WallAnalysisConfig(
		start_time=args.start,
		end_time=args.end,
		output_dir=args.output,
		particle_temp_field=args.temp_field,
		axis=args.axis,
		position=args.position,
		thickness_frac=args.thickness_frac,
		thickness_abs=args.thickness_abs,
		particle_cp=args.particle_cp,
		particle_tin=args.particle_tin,
		boundary_vtk_path=args.boundary_vtk,
		filter_outliers=not args.no_filter,
		htc_min=args.htc_min,
		htc_max=args.htc_max,
		mass_flow_rate=args.mass_flow_rate,
		depth_axis=args.depth_axis,
		flow_direction=args.flow_direction,
		massoutlet_csv=args.massoutlet_csv,
		massoutlet_column=args.massoutlet_column,
		massoutlet_strategy=args.massoutlet_strategy,
	)
	w = WallAnalyzer(args.case_dir, cfg)
	res = w.overall_htc_reduced_order()
	print(res)
	return 0


def _cmd_spatial_profile(args: argparse.Namespace) -> int:
	"""Generate wall and particle spatial profiles along an axis."""
	analyzer = VTKAnalyzer(args.case_dir)
	
	# Determine output directory: default to <case_dir>/analysis; if user passed case_dir, append 'analysis'
	case_dir = Path(args.case_dir)
	if args.output:
		requested = Path(args.output)
		output_dir = requested / "analysis" if requested.resolve() == case_dir.resolve() else requested
	else:
		output_dir = case_dir / "analysis"
	output_dir.mkdir(parents=True, exist_ok=True)

	print(f"\n📊 Extracting wall spatial profile...")
	wall_profile = analyzer.extract_wall_spatial_profile(
		timestep=args.timestep,
		axis=args.axis,
		n_bins=args.bins,
		boundary_vtk_path=args.boundary_vtk,
		filter_outliers=not args.no_filter,
		htc_min=args.htc_min,
		htc_max=args.htc_max,
	)
	
	if not wall_profile.empty:
		csv_path = output_dir / f"wall_profile_{args.axis}_t{args.timestep}.csv"
		wall_profile.to_csv(csv_path, index=False)
		print(f"✅ Wall profile saved to {csv_path}")
		print(wall_profile.head())
	
	print(f"\n📊 Extracting particle spatial profile...")
	particle_profile = analyzer.extract_particle_profile_along_axis(
		timestep=args.timestep,
		axis=args.axis,
		n_bins=args.bins,
		temp_field=args.temp_field,
	)
	
	if not particle_profile.empty:
		csv_path = output_dir / f"particle_profile_{args.axis}_t{args.timestep}.csv"
		particle_profile.to_csv(csv_path, index=False)
		print(f"✅ Particle profile saved to {csv_path}")
		print(particle_profile.head())
	
	return 0


def _cmd_comprehensive_plot(args: argparse.Namespace) -> int:
	"""Generate comprehensive multi-panel spatial analysis plot."""
	analyzer = VTKAnalyzer(args.case_dir)
	
	# Optionally load time series data for heat flux plot
	time_df = None
	if args.timeseries_csv:
		import pandas as pd
		time_df = pd.read_csv(args.timeseries_csv)
		print(f"✅ Loaded time series data from {args.timeseries_csv}")

	# Determine output directory as <case_dir>/analysis by default
	case_dir = Path(args.case_dir)
	if args.output:
		requested = Path(args.output)
		output_dir = requested / "analysis" if requested.resolve() == case_dir.resolve() else requested
	else:
		output_dir = case_dir / "analysis"
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"comprehensive_analysis_t{args.timestep}.png"
	
	analyzer.plot_comprehensive_spatial_analysis(
		timestep=args.timestep,
		time_df=time_df,
		axis=args.axis,
		n_bins=args.bins,
		temp_field=args.temp_field,
		save_path=str(output_path),
		boundary_vtk_path=args.boundary_vtk,
		filter_outliers=not args.no_filter,
		htc_min=args.htc_min,
		htc_max=args.htc_max,
		view_plane=args.plane,
	)
	
	return 0


def build_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(prog="cfdem-vtk", description="CFD-DEM VTK analysis utilities")
	sub = p.add_subparsers(dest="cmd", required=True)

	s2 = sub.add_parser("wall-timeseries", help="Compute wall overall averages time series")
	s2.add_argument("case_dir", type=str, help="Case directory containing VTK_OUTPUT")
	s2.add_argument("--start", type=int, default=0, help="Start timestep index")
	s2.add_argument("--end", type=int, default=None, help="End timestep index (inclusive)")
	s2.add_argument("--output", type=str, default=None, help="Output directory for CSVs/plots")
	s2.add_argument("--plot", action="store_true", help="Save plots after computing time series")
	s2.add_argument("--no-filter", action="store_true", help="Disable outlier filtering for HTC values")
	s2.add_argument("--htc-min", type=float, default=-1000.0, help="Minimum valid HTC value (W/m²K)")
	s2.add_argument("--htc-max", type=float, default=50000.0, help="Maximum valid HTC value (W/m²K)")
	s2.set_defaults(func=_cmd_wall_timeseries)

	s3 = sub.add_parser("particle-outlet", help="Compute particle outlet average temperature time series")
	s3.add_argument("case_dir", type=str, help="Case directory containing VTK_OUTPUT and SAND_*.vtp")
	s3.add_argument("--start", type=int, default=0, help="Start timestep index")
	s3.add_argument("--end", type=int, default=None, help="End timestep index (inclusive)")
	s3.add_argument("--output", type=str, default=None, help="Output directory for CSVs")
	s3.add_argument("--temp-field", type=str, default=None, help="Particle temperature field name (auto-detect if omitted)")
	s3.add_argument("--axis", type=str, default="y", choices=["x","y","z"], help="Axis used to locate outlet slab")
	s3.add_argument("--position", type=str, default="min", choices=["min","max"], help="Side of domain to treat as outlet along the axis")
	s3.add_argument("--thickness-frac", type=float, default=0.02, help="Outlet slab thickness as fraction of domain span")
	s3.add_argument("--thickness-abs", type=float, default=None, help="Outlet slab absolute thickness (overrides fraction) in same units as coordinates")
	s3.set_defaults(func=_cmd_particle_outlet)

	s4 = sub.add_parser("htc-from-particles", help="Compute overall HTC using particle outlet temperatures")
	s4.add_argument("case_dir", type=str, help="Case directory containing VTK_OUTPUT and SAND_*.vtp")
	s4.add_argument("--start", type=int, default=0, help="Start timestep index")
	s4.add_argument("--end", type=int, default=None, help="End timestep index (inclusive)")
	s4.add_argument("--output", type=str, default=None, help="Output directory for outputs")
	s4.add_argument("--temp-field", type=str, default=None, help="Particle temperature field name (auto-detect if omitted)")
	s4.add_argument("--axis", type=str, default="y", choices=["x","y","z"], help="Axis used to locate outlet slab")
	s4.add_argument("--position", type=str, default="min", choices=["min","max"], help="Side of domain to treat as outlet along the axis")
	s4.add_argument("--thickness-frac", type=float, default=0.02, help="Outlet slab thickness as fraction of domain span")
	s4.add_argument("--thickness-abs", type=float, default=None, help="Outlet slab absolute thickness (overrides fraction)")
	s4.add_argument("--particle-mdot", type=float, required=True, help="Particle mass flow rate [kg/s]")
	s4.add_argument("--particle-cp", type=float, required=True, help="Particle heat capacity [J/kg-K]")
	s4.add_argument("--particle-tin", type=float, required=True, help="Particle inlet temperature [K]")
	s4.add_argument("--wall-area", type=float, default=None, help="Wall area [m^2]; if omitted, computed from *boundary.vtk")
	s4.add_argument("--boundary-vtk", type=str, default=None, help="Path to boundary .vtk to compute wall area if --wall-area not given")
	s4.add_argument("--no-filter", action="store_true", help="Disable outlier filtering for wall HTC values when computing wall mean temp")
	s4.add_argument("--htc-min", type=float, default=-1000.0, help="Min valid HTC value (for wall data filtering)")
	s4.add_argument("--htc-max", type=float, default=50000.0, help="Max valid HTC value (for wall data filtering)")
	s4.set_defaults(func=_cmd_htc_from_particles)

	s5 = sub.add_parser("htc-reduced-order", help="Compute overall HTC using reduced-order model with mass flux per unit depth")
	s5.add_argument("case_dir", type=str, help="Case directory containing VTK_OUTPUT and SAND_*.vtp")
	s5.add_argument("--start", type=int, default=0, help="Start timestep index")
	s5.add_argument("--end", type=int, default=None, help="End timestep index (inclusive)")
	s5.add_argument("--output", type=str, default=None, help="Output directory for outputs")
	s5.add_argument("--temp-field", type=str, default=None, help="Particle temperature field name (auto-detect if omitted)")
	s5.add_argument("--axis", type=str, default="y", choices=["x","y","z"], help="Axis used to locate outlet slab and channel length")
	s5.add_argument("--position", type=str, default="min", choices=["min","max"], help="Side of domain to treat as outlet along the axis")
	s5.add_argument("--thickness-frac", type=float, default=0.02, help="Outlet slab thickness as fraction of domain span")
	s5.add_argument("--thickness-abs", type=float, default=None, help="Outlet slab absolute thickness (overrides fraction)")
	s5.add_argument("--particle-cp", type=float, required=True, help="Particle heat capacity [J/kg-K]")
	s5.add_argument("--particle-tin", type=float, required=True, help="Particle inlet temperature [K]")
	s5.add_argument("--boundary-vtk", type=str, default=None, help="Path to boundary .vtk to compute channel length if available")
	s5.add_argument("--mass-flow-rate", type=float, default=None, help="Total granular mass flow rate [kg/s]; if omitted and --massoutlet-csv provided, read from CSV; else estimate from VTP")
	s5.add_argument("--depth-axis", type=str, default=None, help="Axis for out-of-plane depth (default: 'z' if flow axis in {x,y} else 'y')")
	s5.add_argument("--flow-direction", type=str, default="positive", choices=["positive","negative"], help="Outward flow direction sign convention")
	s5.add_argument("--massoutlet-csv", type=str, default=None, help="Path to MASSOUTLET_tavg.csv (kg/s); used to derive mdot_per_depth if provided")
	s5.add_argument("--massoutlet-column", type=str, default=None, help="Column name in massoutlet CSV to use (auto-detect if omitted)")
	s5.add_argument("--massoutlet-strategy", type=str, default="mean", choices=["mean","last"], help="Reduce CSV column to scalar: mean over rows or last value")
	s5.add_argument("--no-filter", action="store_true", help="Disable outlier filtering for wall HTC values when computing wall mean temp")
	s5.add_argument("--htc-min", type=float, default=-1000.0, help="Min valid HTC value (for wall data filtering)")
	s5.add_argument("--htc-max", type=float, default=50000.0, help="Max valid HTC value (for wall data filtering)")
	s5.set_defaults(func=_cmd_htc_reduced_order)

	# Spatial profile extraction
	s6 = sub.add_parser("spatial-profile", help="Extract wall and particle spatial profiles along an axis")
	s6.add_argument("case_dir", type=str, help="Case directory containing VTK_OUTPUT")
	s6.add_argument("--timestep", type=int, required=True, help="Timestep index to analyze")
	s6.add_argument("--axis", type=str, default="y", choices=["x","y","z"], help="Axis to profile along")
	s6.add_argument("--bins", type=int, default=50, help="Number of bins for spatial averaging")
	s6.add_argument("--output", type=str, default=None, help="Output directory for CSV files")
	s6.add_argument("--temp-field", type=str, default=None, help="Particle temperature field name (auto-detect if omitted)")
	s6.add_argument("--boundary-vtk", type=str, default=None, help="Path to boundary .vtk file")
	s6.add_argument("--no-filter", action="store_true", help="Disable outlier filtering for HTC values")
	s6.add_argument("--htc-min", type=float, default=-1000.0, help="Minimum valid HTC value (W/m²K)")
	s6.add_argument("--htc-max", type=float, default=50000.0, help="Maximum valid HTC value (W/m²K)")
	s6.set_defaults(func=_cmd_spatial_profile)

	# Comprehensive spatial analysis plot
	s7 = sub.add_parser("comprehensive-plot", help="Generate comprehensive multi-panel spatial analysis plot")
	s7.add_argument("case_dir", type=str, help="Case directory containing VTK_OUTPUT")
	s7.add_argument("--timestep", type=int, required=True, help="Timestep index to analyze")
	s7.add_argument("--axis", type=str, default="y", choices=["x","y","z"], help="Primary analysis axis")
	s7.add_argument("--bins", type=int, default=50, help="Number of bins for profile plots")
	s7.add_argument("--output", type=str, default=None, help="Output directory for plot")
	s7.add_argument("--temp-field", type=str, default=None, help="Particle temperature field name (auto-detect if omitted)")
	s7.add_argument("--boundary-vtk", type=str, default=None, help="Path to boundary .vtk file")
	s7.add_argument("--timeseries-csv", type=str, default=None, help="Path to wall time series CSV for heat flux plot")
	s7.add_argument("--plane", type=str, default="xy", choices=["xy","xz","yz"], help="2D plane for particle scatter plots")
	s7.add_argument("--no-filter", action="store_true", help="Disable outlier filtering for HTC values")
	s7.add_argument("--htc-min", type=float, default=-1000.0, help="Minimum valid HTC value (W/m²K)")
	s7.add_argument("--htc-max", type=float, default=50000.0, help="Maximum valid HTC value (W/m²K)")
	s7.set_defaults(func=_cmd_comprehensive_plot)

	return p


def main(argv: list[str] | None = None) -> int:
	parser = build_parser()
	args = parser.parse_args(argv)
	return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
	raise SystemExit(main())
