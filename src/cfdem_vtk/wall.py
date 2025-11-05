from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .analyzer import VTKAnalyzer


@dataclass
class WallAnalysisConfig:
	start_time: int = 0
	end_time: Optional[int] = None
	output_dir: Optional[str] = None
	filter_outliers: bool = True
	htc_min: float = -1000.0
	htc_max: float = 50000.0
	# Particle outlet and HTC inputs
	particle_temp_field: Optional[str] = None
	axis: str = "y"
	position: str = "min"
	thickness_frac: float = 0.02
	thickness_abs: Optional[float] = None
	particle_mdot: float = 0.0
	particle_cp: float = 0.0
	particle_tin: float = 0.0
	wall_area: Optional[float] = None
	boundary_vtk_path: Optional[str] = None
	# Reduced-order model specific
	mass_flow_rate: Optional[float] = None  # Total mass flow rate in kg/s
	depth_axis: Optional[str] = None
	flow_direction: str = 'positive'
	# External mass flow source (e.g., MASSOUTLET_tavg.csv)
	massoutlet_csv: Optional[str] = None
	massoutlet_column: Optional[str] = None
	massoutlet_strategy: str = 'mean'  # 'mean' or 'last'


class WallAnalyzer:
	"""High-level workflows around VTKAnalyzer for wall-focused analysis."""

	def __init__(self, case_dir: str, config: Optional[WallAnalysisConfig] = None):
		self.case_dir = Path(case_dir)
		self.config = config or WallAnalysisConfig()
		self.vtk = VTKAnalyzer(str(self.case_dir))
		# Default all outputs into an 'analysis' subfolder under the case directory.
		# If user explicitly passes the case_dir itself as output, redirect to case_dir/analysis.
		if self.config.output_dir is None:
			self.output_dir = self.case_dir / "analysis"
		else:
			requested = Path(self.config.output_dir)
			self.output_dir = requested / "analysis" if requested.resolve() == self.case_dir.resolve() else requested
		self.output_dir.mkdir(parents=True, exist_ok=True)

	def wall_time_series(self) -> pd.DataFrame:
		start = self.config.start_time
		end = self.config.end_time
		df = self.vtk.compute_wall_overall_averages_over_time(
			start_time=start, end_time=end, 
			filter_outliers=self.config.filter_outliers,
			htc_min=self.config.htc_min, 
			htc_max=self.config.htc_max
		)
		out_csv = self.output_dir / "wall_overall_timeseries.csv"
		df.to_csv(out_csv, index=False)
		print(f"💾 Saved wall overall time series to {out_csv}")
		return df

	def wall_temporal_averages(self) -> pd.DataFrame:
		start = self.config.start_time
		end = self.config.end_time
		df = self.vtk.analyze_wall_temporal_average(
			start_time=start, end_time=end,
			filter_outliers=self.config.filter_outliers,
			htc_min=self.config.htc_min,
			htc_max=self.config.htc_max
		)
		out_csv = self.output_dir / "wall_temporal_averages.csv"
		df.to_csv(out_csv, index=False)
		print(f"💾 Saved wall temporal averages to {out_csv}")
		return df

	def plots(self, time_df: Optional[pd.DataFrame] = None) -> None:
		if time_df is None:
			time_df = self.vtk.compute_wall_overall_averages_over_time(
				start_time=self.config.start_time, end_time=self.config.end_time,
				filter_outliers=self.config.filter_outliers,
				htc_min=self.config.htc_min,
				htc_max=self.config.htc_max
			)
		p1 = self.output_dir / "wall_overall_timeseries.png"
		p2 = self.output_dir / "wall_overall_heatflux_components.png"
		p3 = self.output_dir / "wall_overall_temperature.png"
		self.vtk.plot_wall_overall_averages_timeseries(time_df, save_path=str(p1))
		self.vtk.plot_wall_overall_heatflux_combined(time_df, save_path=str(p2))
		self.vtk.plot_wall_overall_temperature(time_df, save_path=str(p3))
		print(f"🖼️ Saved plots: {p1.name}, {p2.name}, {p3.name}")

	def particle_outlet_timeseries(self) -> pd.DataFrame:
		"""Compute and save particle outlet average temperature time series."""
		df = self.vtk.compute_particle_outlet_avg_temp_over_time(
			start_time=self.config.start_time,
			end_time=self.config.end_time,
			temp_field=self.config.particle_temp_field,
			axis=self.config.axis,
			position=self.config.position,
			thickness_frac=self.config.thickness_frac,
			thickness_abs=self.config.thickness_abs,
		)
		out_csv = self.output_dir / "particle_outlet_timeseries.csv"
		df.to_csv(out_csv, index=False)
		print(f"💾 Saved particle outlet time series to {out_csv}")
		return df

	def overall_htc_from_particles(self) -> dict:
		"""Compute overall HTC using particle outlet temperature and wall mean temperature.

		Saves:
		- particle_outlet_timeseries.csv (if not already computed)
		- wall_overall_timeseries.csv (if not already computed)
		- overall_htc_from_particles.json (summary numbers)
		"""
		res = self.vtk.compute_overall_htc_from_particles(
			start_time=self.config.start_time,
			end_time=self.config.end_time,
			temp_field=self.config.particle_temp_field,
			axis=self.config.axis,
			position=self.config.position,
			thickness_frac=self.config.thickness_frac,
			thickness_abs=self.config.thickness_abs,
			particle_mdot=self.config.particle_mdot,
			particle_cp=self.config.particle_cp,
			particle_tin=self.config.particle_tin,
			wall_area=self.config.wall_area,
			boundary_vtk_path=self.config.boundary_vtk_path,
			filter_outliers=self.config.filter_outliers,
			htc_min=self.config.htc_min,
			htc_max=self.config.htc_max,
		)
		# persist dependent series if not present
		try:
			_ = (self.output_dir / "particle_outlet_timeseries.csv").exists() or self.particle_outlet_timeseries()
		except Exception:
			pass
		try:
			_ = (self.output_dir / "wall_overall_timeseries.csv").exists() or self.wall_time_series()
		except Exception:
			pass
		# save summary json
		import json
		out_json = self.output_dir / "overall_htc_from_particles.json"
		with open(out_json, "w", encoding="utf-8") as f:
			json.dump(res, f, indent=2)
		print(f"💾 Saved overall HTC summary to {out_json}")
		return res

	def save_delta_h(self, timestep: int) -> pd.DataFrame:
		raise NotImplementedError("Delta-h computation removed in minimal workflow")

	def save_wall_geometry(self, timestep: int = 0) -> pd.DataFrame:
		raise NotImplementedError("Wall geometry export removed in minimal workflow")

	# Removed wall_temperature_vs_y; minimal workflow focuses on overall averages and plots.

	def overall_htc_reduced_order(self) -> dict:
		"""Compute overall HTC using the reduced-order model (mass flux per unit depth).

		Saves overall_htc_reduced_order.json in the output directory.
		"""
		# Determine mass flow rate from config or massoutlet CSV
		mass_flow_rate = self.config.mass_flow_rate
		if mass_flow_rate is None and self.config.massoutlet_csv:
			csv_path = Path(self.config.massoutlet_csv)
			if not csv_path.exists():
				raise FileNotFoundError(f"massoutlet csv not found: {csv_path}")
			try:
				df = pd.read_csv(csv_path)
			except Exception as e:
				raise RuntimeError(f"Failed to read massoutlet CSV: {csv_path}\n{e}")
			# Choose the column
			series = None
			if self.config.massoutlet_column and self.config.massoutlet_column in df.columns:
				series = df[self.config.massoutlet_column]
			else:
				# Try to auto-detect: prefer columns containing 'mass', 'mdot', or 'outlet'
				candidates = [
					c for c in df.columns
					if isinstance(c, str) and (
						('mass' in c.lower()) or ('mdot' in c.lower()) or ('outlet' in c.lower())
					)
				]
				if not candidates:
					# Build list of numeric columns (by dtype)
					numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
					if not numeric_cols:
						raise ValueError("Could not find a numeric mass flow column in massoutlet CSV")
					# Heuristic:
					# - If exactly two numeric columns and the first is strictly increasing (time-like),
					#   assume the second is the mass flow column.
					# - Otherwise, prefer the last numeric column (often the signal column in headerless files).
					if len(numeric_cols) == 2:
						s0 = df[numeric_cols[0]].dropna()
						if s0.size > 2 and s0.is_monotonic_increasing:
							candidates = [numeric_cols[1]]
						else:
							candidates = [numeric_cols[-1]]
					else:
						candidates = [numeric_cols[-1]]
				series = df[candidates[0]]
			# Reduce to a scalar
			if self.config.massoutlet_strategy.lower() == 'last':
				mass_flow_rate = abs(float(series.dropna().iloc[-1]))
			else:
				mass_flow_rate = abs(float(series.dropna().mean()))
			print(f"[INFO] Using massoutlet CSV '{csv_path.name}': mass_flow_rate={mass_flow_rate:.6f} kg/s")
		
		# Convert mass_flow_rate to mdot_per_depth if provided
		mdot_per_depth = None
		if mass_flow_rate is not None:
			depth = self.vtk._compute_domain_depth(flow_axis=self.config.axis, depth_axis=self.config.depth_axis)
			mdot_per_depth = mass_flow_rate / depth
			print(f"[INFO] Domain depth ({self.config.depth_axis}): {depth:.6f} m")
			print(f"[INFO] Mass flow per unit depth: {mdot_per_depth:.6f} kg/(s·m)")

		res = self.vtk.compute_overall_htc_reduced_order(
			start_time=self.config.start_time,
			end_time=self.config.end_time,
			temp_field=self.config.particle_temp_field,
			axis=self.config.axis,
			position=self.config.position,
			thickness_frac=self.config.thickness_frac,
			thickness_abs=self.config.thickness_abs,
			particle_cp=self.config.particle_cp,
			particle_tin=self.config.particle_tin,
			boundary_vtk_path=self.config.boundary_vtk_path,
			wall_area=self.config.wall_area,
			filter_outliers=self.config.filter_outliers,
			htc_min=self.config.htc_min,
			htc_max=self.config.htc_max,
			mdot_per_depth=mdot_per_depth,
			depth_axis=self.config.depth_axis,
			flow_direction=self.config.flow_direction,
			mass_flow_rate=self.config.mass_flow_rate,
		)
		# persist dependent series if not present
		try:
			_ = (self.output_dir / "particle_outlet_timeseries.csv").exists() or self.particle_outlet_timeseries()
		except Exception:
			pass
		try:
			_ = (self.output_dir / "wall_overall_timeseries.csv").exists() or self.wall_time_series()
		except Exception:
			pass
		# save summary json
		import json
		out_json = self.output_dir / "overall_htc_reduced_order.json"
		with open(out_json, "w", encoding="utf-8") as f:
			json.dump(res, f, indent=2)
		print(f"💾 Saved reduced-order HTC summary to {out_json}")
		return res
