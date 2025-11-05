#!/usr/bin/env python3
"""
Core VTK analyzer for MFIX CFD-DEM simulation data.

Minimal, wall-focused workflow: read VTU/VTP, extract wall cells with filtering,
compute solid/gas/total heat flux, wall temperature, HTC, and compute overall
and temporal averages with CSVs and overall plots.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import vtk
try:
	import pyvista as pv  # Optional; used for robust geometric slicing
except Exception:  # pragma: no cover - optional dependency
	pv = None  # type: ignore


class VTKAnalyzer:
	"""Wall-focused VTK analyzer for CFD-DEM simulation data."""
	
	def __init__(self, case_dir: str):
		"""Initialize the VTK analyzer with a case directory.
		
		Args:
			case_dir: Path to the case directory containing VTK_OUTPUT folder
		"""
		self.case_dir = Path(case_dir)
		vtk_output = self.case_dir / "VTK_OUTPUT"
		if not vtk_output.exists():
			raise FileNotFoundError(f"VTK_OUTPUT directory not found in {self.case_dir}")
		
		# Find AIR and SAND VTK files
		self.air_files = sorted(vtk_output.glob("AIR_*.vtu"))
		self.sand_files = sorted(vtk_output.glob("SAND_*.vtp"))
		
		if not self.air_files:
			raise FileNotFoundError(f"No AIR_*.vtu files found in {vtk_output}")
		if not self.sand_files:
			print(f"[WARN] No SAND_*.vtp files found in {vtk_output}")
	
	def _axis_to_index(self, axis: str) -> int:
		"""Convert axis name to array index."""
		axis_map = {'x': 0, 'y': 1, 'z': 2}
		axis_lower = axis.lower()
		if axis_lower not in axis_map:
			raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'")
		return axis_map[axis_lower]
	
	def read_air_file(self, filepath: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
		"""Read AIR VTU file and return coordinates and cell data."""
		reader = vtk.vtkXMLUnstructuredGridReader()
		reader.SetFileName(filepath)
		reader.Update()
		mesh = reader.GetOutput()
		
		# Get cell centers as coordinates
		n_cells = mesh.GetNumberOfCells()
		coords = np.zeros((n_cells, 3))
		for i in range(n_cells):
			cell = mesh.GetCell(i)
			points = cell.GetPoints()
			# Calculate cell center
			center = [0.0, 0.0, 0.0]
			n_pts = points.GetNumberOfPoints()
			for j in range(n_pts):
				pt = points.GetPoint(j)
				center[0] += pt[0]
				center[1] += pt[1]
				center[2] += pt[2]
			coords[i] = [center[0]/n_pts, center[1]/n_pts, center[2]/n_pts]
		
		# Get cell data
		cell_data = {}
		cd = mesh.GetCellData()
		for i in range(cd.GetNumberOfArrays()):
			arr_name = cd.GetArrayName(i)
			arr = cd.GetArray(i)
			from vtk.util.numpy_support import vtk_to_numpy
			cell_data[arr_name] = vtk_to_numpy(arr)
		
		return coords, cell_data
	
	def read_sand_file(self, filepath: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
		"""Read SAND VTP file and return coordinates and point data."""
		reader = vtk.vtkXMLPolyDataReader()
		reader.SetFileName(filepath)
		reader.Update()
		poly = reader.GetOutput()
		
		# Get coordinates
		points = poly.GetPoints()
		if points is None:
			return np.array([]), {}
		
		from vtk.util.numpy_support import vtk_to_numpy
		coords = vtk_to_numpy(points.GetData())
		
		# Get point data
		point_data = {}
		pd = poly.GetPointData()
		for i in range(pd.GetNumberOfArrays()):
			arr_name = pd.GetArrayName(i)
			arr = pd.GetArray(i)
			point_data[arr_name] = vtk_to_numpy(arr)
		
		return coords, point_data
	
	def extract_particle_spatial_data(
		self,
		timestep: int,
		temp_field: Optional[str] = None,
		velocity_fields: Optional[List[str]] = None
	) -> pd.DataFrame:
		"""Extract 2D particle spatial distribution with temperature and velocity.
		
		Args:
			timestep: Timestep index to analyze
			temp_field: Name of temperature field (auto-detect if None)
			velocity_fields: List of velocity component fields (auto-detect if None)
		
		Returns:
			DataFrame with columns: x, y, z, temperature, vel_mag (if velocity available)
		"""
		if timestep >= len(self.sand_files):
			raise ValueError(f"Timestep {timestep} out of range (max: {len(self.sand_files)-1})")
		
		filepath = self.sand_files[timestep]
		coords, point_data = self.read_sand_file(str(filepath))
		
		if len(coords) == 0:
			return pd.DataFrame()
		
		# Create base DataFrame with coordinates
		df = pd.DataFrame(coords, columns=['x', 'y', 'z'])
		
		# Auto-detect temperature field
		if temp_field is None:
			for key in point_data.keys():
				if 'temp' in key.lower() or key.lower() in ['des_t_s', 't_s']:
					temp_field = key
					break
		
		# Add temperature if available
		if temp_field and temp_field in point_data:
			df['temperature'] = point_data[temp_field]
		
		# Auto-detect velocity fields
		if velocity_fields is None:
			# Look for vector velocity first
			if 'Velocity' in point_data:
				vel = point_data['Velocity']
				if vel.ndim == 2 and vel.shape[1] == 3:
					df['vel_mag'] = np.linalg.norm(vel, axis=1)
			# Otherwise look for component fields
			elif all(f'V{ax}' in point_data for ax in ['x', 'y', 'z']):
				vx = point_data['Vx']
				vy = point_data['Vy']
				vz = point_data['Vz']
				df['vel_mag'] = np.sqrt(vx**2 + vy**2 + vz**2)
			elif all(f'Des_Vel_{ax.upper()}' in point_data for ax in ['x', 'y', 'z']):
				vx = point_data['Des_Vel_X']
				vy = point_data['Des_Vel_Y']
				vz = point_data['Des_Vel_Z']
				df['vel_mag'] = np.sqrt(vx**2 + vy**2 + vz**2)
		
		return df
	
	def extract_particle_profile_along_axis(
		self,
		timestep: int,
		axis: str = "y",
		n_bins: int = 50,
		temp_field: Optional[str] = None
	) -> pd.DataFrame:
		"""Extract particle temperature profile binned along an axis.
		
		Args:
			timestep: Timestep index to analyze
			axis: Axis to bin along ('x', 'y', or 'z')
			n_bins: Number of bins
			temp_field: Name of temperature field (auto-detect if None)
		
		Returns:
			DataFrame with columns: bin_center, temp_mean, temp_std, n_particles
		"""
		particle_spatial = self.extract_particle_spatial_data(timestep, temp_field=temp_field)
		
		if particle_spatial.empty or 'temperature' not in particle_spatial.columns:
			return pd.DataFrame()
		
		axis_idx = self._axis_to_index(axis)
		axis_col = ['x', 'y', 'z'][axis_idx]
		
		# Bin particles along axis
		axis_values = particle_spatial[axis_col].values
		temps = particle_spatial['temperature'].values
		
		axis_min, axis_max = axis_values.min(), axis_values.max()
		bins = np.linspace(axis_min, axis_max, n_bins + 1)
		bin_centers = (bins[:-1] + bins[1:]) / 2
		
		results = []
		for i in range(n_bins):
			mask = (axis_values >= bins[i]) & (axis_values < bins[i+1])
			if not np.any(mask):
				continue
			
			bin_temps = temps[mask]
			results.append({
				'bin_center': bin_centers[i],
				'temp_mean': float(np.mean(bin_temps)),
				'temp_std': float(np.std(bin_temps)),
				'n_particles': int(np.sum(mask))
			})
		
		return pd.DataFrame(results)
	
	def extract_wall_spatial_profile(
		self,
		timestep: int,
		axis: str = "y",
		n_bins: int = 50,
		boundary_vtk_path: Optional[str] = None,
		filter_outliers: bool = True,
		htc_min: float = -1000.0,
		htc_max: float = 50000.0,
	) -> pd.DataFrame:
		"""Extract wall temperature and heat flux profile along an axis.
		
		Args:
			timestep: Timestep index to analyze
			axis: Axis to bin along
			n_bins: Number of bins
			boundary_vtk_path: Path to boundary VTK file
			filter_outliers: Whether to filter HTC outliers
			htc_min: Minimum valid HTC value
			htc_max: Maximum valid HTC value
		
		Returns:
			DataFrame with wall properties binned along axis
		"""
		axis_idx = self._axis_to_index(axis)
		
		if timestep >= len(self.air_files):
			raise ValueError(f"Timestep {timestep} out of range (max: {len(self.air_files)-1})")
		
		filepath = self.air_files[timestep]
		coords, _ = self.read_air_file(str(filepath))
		wall_indices, wall_data = self.extract_wall_cells(
			str(filepath),
			filter_outliers=filter_outliers,
			htc_min=htc_min,
			htc_max=htc_max
		)
		
		if len(wall_indices) == 0:
			return pd.DataFrame()
		
		wall_coords = coords[wall_indices]
		axis_values = wall_coords[:, axis_idx]
		
		# Calculate heat flux components
		q_solid = wall_data['DEBUG_1']
		q_gas = (wall_data['DEBUG_6'] - wall_data['DEBUG_7'] * wall_data['DEBUG_3']) * wall_data['DEBUG_5']
		q_total = q_solid + q_gas
		t_wall = wall_data['DEBUG_3']
		htc = wall_data['DEBUG_2']
		
		# Bin along axis
		axis_min, axis_max = axis_values.min(), axis_values.max()
		bins = np.linspace(axis_min, axis_max, n_bins + 1)
		bin_centers = (bins[:-1] + bins[1:]) / 2
		
		results = []
		for i in range(n_bins):
			mask = (axis_values >= bins[i]) & (axis_values < bins[i+1])
			if not np.any(mask):
				continue
			
			results.append({
				'bin_center': bin_centers[i],
				'wall_temp_mean': float(np.mean(t_wall[mask])),
				'wall_temp_std': float(np.std(t_wall[mask])),
				'heat_flux_mean': float(np.mean(q_total[mask])),
				'heat_flux_std': float(np.std(q_total[mask])),
				'htc_mean': float(np.mean(htc[mask])),
				'htc_std': float(np.std(htc[mask])),
				'n_cells': int(np.sum(mask))
			})
		
		return pd.DataFrame(results)
	
	def extract_wall_spatial_profile_split(
		self,
		timestep: int,
		axis: str = "y",
		split_axis: str = "x",
		n_bins: int = 50,
		channel_section: Optional[str] = None,  # 'upper', 'lower', or None for all
		boundary_vtk_path: Optional[str] = None,
		filter_outliers: bool = True,
		htc_min: float = -1000.0,
		htc_max: float = 50000.0,
		diamond_top_bottom: bool = False,
	) -> Tuple[pd.DataFrame, pd.DataFrame]:
		"""Extract wall temperature profiles split by wall position (left/right or top/bottom for diamond).
		If diamond_top_bottom is True, for each X bin, select wall cell with max Y (top wall) and min Y (bottom wall).
		"""
		axis_idx = self._axis_to_index(axis)
		split_idx = self._axis_to_index(split_axis)

		if timestep >= len(self.air_files):
			raise ValueError(f"Timestep {timestep} out of range (max: {len(self.air_files)-1})")
		filepath = self.air_files[timestep]
		coords, cell_data = self.read_air_file(str(filepath))
		wall_indices, wall_data = self.extract_wall_cells(
			str(filepath),
			filter_outliers=filter_outliers,
			htc_min=htc_min,
			htc_max=htc_max
		)
		if len(wall_indices) == 0:
			print("[WARN] No wall cells found")
			return pd.DataFrame(), pd.DataFrame()
		wall_coords = coords[wall_indices]
		# Filter by channel section if requested
		if channel_section:
			axis_values = wall_coords[:, axis_idx]
			axis_median = np.median(axis_values)
			if channel_section.lower() == 'upper':
				section_mask = axis_values > axis_median
			elif channel_section.lower() == 'lower':
				section_mask = axis_values <= axis_median
			else:
				section_mask = np.ones(len(wall_coords), dtype=bool)
			wall_coords = wall_coords[section_mask]
			wall_data = {k: v[section_mask] for k, v in wall_data.items()}
			wall_indices = wall_indices[section_mask]
		q_solid = wall_data['DEBUG_1']
		q_gas = (wall_data['DEBUG_6'] - wall_data['DEBUG_7'] * wall_data['DEBUG_3']) * wall_data['DEBUG_5']
		q_total = q_solid + q_gas
		t_wall = wall_data['DEBUG_3']
		htc = wall_data['DEBUG_2']
		if diamond_top_bottom:
			# Bin along the specified axis, for each bin select max split_axis (top wall) and min split_axis (bottom wall)
			axis_vals = wall_coords[:, axis_idx]
			split_vals = wall_coords[:, split_idx]
			axis_min, axis_max = axis_vals.min(), axis_vals.max()
			bins = np.linspace(axis_min, axis_max, n_bins + 1)
			bin_centers = (bins[:-1] + bins[1:]) / 2
			top_results = []
			bottom_results = []
			for i in range(n_bins):
				bin_mask = (axis_vals >= bins[i]) & (axis_vals < bins[i+1])
				if not np.any(bin_mask):
					continue
				# Top wall: max split_axis value in bin
				idxs = np.where(bin_mask)[0]
				top_idx = idxs[np.argmax(split_vals[idxs])]
				bottom_idx = idxs[np.argmin(split_vals[idxs])]
				for idx, results, side_name in [
					(top_idx, top_results, 'top'),
					(bottom_idx, bottom_results, 'bottom')]:
					results.append({
						'bin_center': bin_centers[i],
						'wall_temp_mean': float(t_wall[idx]),
						'wall_temp_std': 0.0,
						'heat_flux_mean': float(q_total[idx]),
						'heat_flux_std': 0.0,
						'htc_mean': float(htc[idx]),
						'htc_std': 0.0,
						'n_cells': 1,
						'side': side_name
					})
			return pd.DataFrame(bottom_results), pd.DataFrame(top_results)
		# Default: split by split_axis (left/right)
		split_values = wall_coords[:, split_idx]
		split_median = np.median(split_values)
		side1_mask = split_values <= split_median  # Left or bottom
		side2_mask = split_values > split_median   # Right or top
		def create_profile(mask, side_name):
			if not np.any(mask):
				return pd.DataFrame()
			side_coords = wall_coords[mask]
			axis_vals = side_coords[:, axis_idx]
			axis_min, axis_max = axis_vals.min(), axis_vals.max()
			bins = np.linspace(axis_min, axis_max, n_bins + 1)
			bin_centers = (bins[:-1] + bins[1:]) / 2
			results = []
			for i in range(n_bins):
				bin_mask = (axis_vals >= bins[i]) & (axis_vals < bins[i+1])
				n_in_bin = int(np.sum(bin_mask))
				if n_in_bin > 0:
					bin_indices = np.where(mask)[0][bin_mask]
					results.append({
						'bin_center': bin_centers[i],
						'wall_temp_mean': float(np.mean(t_wall[bin_indices])),
						'wall_temp_std': float(np.std(t_wall[bin_indices])),
						'heat_flux_mean': float(np.mean(q_total[bin_indices])),
						'heat_flux_std': float(np.std(q_total[bin_indices])),
						'htc_mean': float(np.mean(htc[bin_indices])),
						'htc_std': float(np.std(htc[bin_indices])),
						'n_cells': n_in_bin,
						'side': side_name
					})
			return pd.DataFrame(results)
		side1_profile = create_profile(side1_mask, 'side1')
		side2_profile = create_profile(side2_mask, 'side2')
		return side1_profile, side2_profile

	def compute_wall_area(self, boundary_vtk_path: Optional[str] = None) -> float:
		"""Compute wall area from a boundary .vtk file.

		If path is not provided, attempts to find a '*boundary.vtk' under base dir.
		Works for legacy VTK PolyData/UnstructuredGrid by extracting surface and
		triangulating before using vtkMassProperties to compute surface area.
		"""
		candidate = None
		if boundary_vtk_path is not None:
			candidate = Path(boundary_vtk_path)
			if not candidate.exists():
				raise FileNotFoundError(f"Boundary VTK not found: {boundary_vtk_path}")
		else:
			# Search common locations
			for pat in ["*boundary.vtk", "*BOUNDARY.vtk", "*Boundary.vtk"]:
				found = list(self.base_dir.glob(pat))
				if found:
					candidate = found[0]; break
			if candidate is None:
				raise FileNotFoundError("Could not locate a boundary .vtk file; please provide --boundary-vtk or --wall-area")
		# Read generically
		reader = vtk.vtkGenericDataObjectReader()
		reader.SetFileName(str(candidate))
		reader.Update()
		data_object = reader.GetOutput()
		if data_object is None:
			raise ValueError(f"Failed to read boundary VTK: {candidate}")
		# Convert to polydata surface
		if isinstance(data_object, vtk.vtkPolyData):
			poly = data_object
		else:
			surface = vtk.vtkDataSetSurfaceFilter()
			surface.SetInputData(data_object)
			surface.Update()
			poly = surface.GetOutput()
		# Triangulate
		tri = vtk.vtkTriangleFilter()
		tri.SetInputData(poly)
		tri.Update()
		tri_poly = tri.GetOutput()
		# Compute area
		mass = vtk.vtkMassProperties()
		mass.SetInputData(tri_poly)
		mass.Update()
		area = float(mass.GetSurfaceArea())
		if area <= 0:
			raise ValueError("Computed wall area is non-positive; boundary surface may be invalid")
		print(f"[INFO] Computed wall area from {candidate.name}: {area:.3f} m^2")
		return area

	def _compute_axis_span_from_boundary(self, boundary_vtk_path: Optional[str], axis: str) -> float:
		"""Compute effective flow path length along an axis using the boundary surface.

		Behavior:
		- If PyVista is available, attempt to extract a centerline by slicing the
		  boundary surface with planes perpendicular to the flow axis and linking the
		  centroids. If two distinct channels are detected in a slice, build left/right
		  paths and return the average of their arc lengths.
		- If this enhanced method is unavailable or fails, fall back to the simple
		  projection span (max-min) along the requested axis.

		Args:
			boundary_vtk_path: Path to boundary VTK file
			axis: Flow axis ('x', 'y', or 'z')

		Returns:
			Effective flow path length in meters
		"""
		axis_idx = self._axis_to_index(axis)
		span: Optional[float] = None
		candidate: Optional[Path] = None
		if boundary_vtk_path:
			candidate = Path(boundary_vtk_path)
			if not candidate.exists():
				candidate = None
		
		if candidate is not None:
			# Read generically
			reader = vtk.vtkGenericDataObjectReader()
			reader.SetFileName(str(candidate))
			reader.Update()
			data_object = reader.GetOutput()
			if data_object is None:
				raise ValueError(f"Failed to read boundary VTK: {candidate}")
			# Convert to polydata surface
			if isinstance(data_object, vtk.vtkPolyData):
				poly = data_object
			else:
				surface = vtk.vtkDataSetSurfaceFilter()
				surface.SetInputData(data_object)
				surface.Update()
				poly = surface.GetOutput()
			
			# Try enhanced centerline-based path if PyVista is available
			if pv is not None:
				try:
					pv_poly = pv.wrap(poly)
					bounds = pv_poly.bounds
					axis_mn = bounds[2 * axis_idx]
					axis_mx = bounds[2 * axis_idx + 1]
					# Helper: simple 1D k=2 means for splitting two channels by lateral coordinate
					def _two_means_1d(vals: np.ndarray) -> Optional[Tuple[float, float, np.ndarray]]:
						vals = np.asarray(vals).ravel()
						if vals.size < 4:
							return None
						span_v = np.ptp(vals)
						if span_v < 1e-8:
							return None
						m1, m2 = float(vals.min()), float(vals.max())
						for _ in range(30):
							d1 = np.abs(vals - m1); d2 = np.abs(vals - m2)
							labels = (d2 < d1).astype(int)
							if labels.sum() in (0, labels.size):
								m1 -= 0.1 * span_v; m2 += 0.1 * span_v; continue
							m1n = float(vals[labels == 0].mean()); m2n = float(vals[labels == 1].mean())
							if abs(m1n - m1) + abs(m2n - m2) < 1e-10:
								break
							m1, m2 = m1n, m2n
						if m1 > m2:
							m1, m2 = m2, m1
							labels = 1 - labels
						if (abs(m2 - m1) / (vals.std() + 1e-12)) < 0.5:
							return None
						return m1, m2, labels
					# Determine lateral axes relative to flow axis
					lat_axes = [0, 1, 2]
					lat_axes.remove(axis_idx)
					# Build centerlines by slicing
					n_slices = 400
					sample_positions = np.linspace(axis_mn, axis_mx, n_slices)
					left_pts: List[np.ndarray] = []
					right_pts: List[np.ndarray] = []
					last_left = None; last_right = None
					for pos in sample_positions:
						if axis_idx == 0:
							slice_mesh = pv_poly.slice(normal=(1,0,0), origin=(pos,0,0))
						elif axis_idx == 1:
							slice_mesh = pv_poly.slice(normal=(0,1,0), origin=(0,pos,0))
						else:
							slice_mesh = pv_poly.slice(normal=(0,0,1), origin=(0,0,pos))
						if slice_mesh.n_points < 10:
							continue
						pts = slice_mesh.points
						# Choose lateral coordinate to separate channels: pick the one with larger spread
						spread0 = np.ptp(pts[:, lat_axes[0]])
						spread1 = np.ptp(pts[:, lat_axes[1]])
						if spread0 >= spread1:
							vals = pts[:, lat_axes[0]]; other = lat_axes[1]
						else:
							vals = pts[:, lat_axes[1]]; other = lat_axes[0]
						res = _two_means_1d(vals)
						if res is None:
							# Single centroid; duplicate to maintain continuity
							c = pts.mean(axis=0)
							c[axis_idx] = pos
							left_pts.append(c); right_pts.append(c)
							last_left, last_right = c, c
						else:
							_, _, labels = res
							c1 = pts[labels==0].mean(axis=0); c2 = pts[labels==1].mean(axis=0)
							c1[axis_idx] = pos; c2[axis_idx] = pos
							# Order and continuity: keep assignment consistent slice-to-slice
							cL, cR = (c1, c2) if c1[other] <= c2[other] else (c2, c1)
							if last_left is not None and last_right is not None:
								# If swapped relative to previous, swap again
								dLL = np.linalg.norm(cL - last_left); dLR = np.linalg.norm(cL - last_right)
								dRL = np.linalg.norm(cR - last_left); dRR = np.linalg.norm(cR - last_right)
								if dLL + dRR > dLR + dRL:
									cL, cR = cR, cL
							left_pts.append(cL); right_pts.append(cR)
							last_left, last_right = cL, cR
					def _arc_len(arr: List[np.ndarray]) -> float:
						if len(arr) < 2:
							return 0.0
						pts = np.array(arr)
						return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
					L = _arc_len(left_pts); R = _arc_len(right_pts)
					if L > 0 and R > 0:
						avg_len = 0.5 * (L + R)
						print(f"[INFO] Flow path (centerline avg) along {axis}-axis: {avg_len:.6f} m (L={L:.6f}, R={R:.6f})")
						return avg_len
				except Exception as e:  # pragma: no cover - optional pathway
					print(f"[WARN] Enhanced flow path computation failed ({e}); falling back to span")
			# Fallback: simple projection span
			pts = poly.GetPoints()
			if pts is None or pts.GetNumberOfPoints() == 0:
				raise ValueError("Boundary VTK has no points to compute span")
			from vtk.util.numpy_support import vtk_to_numpy  # type: ignore
			coords = vtk_to_numpy(pts.GetData())
			min_v = float(np.min(coords[:, axis_idx])); max_v = float(np.max(coords[:, axis_idx]))
			span = max(0.0, max_v - min_v)
			print(f"[INFO] Flow path length (span) along {axis}-axis: {span:.6f} m")
		
		if span is None or span <= 0:
			# Fallback: use particles to estimate span along axis
			if not self.sand_files:
				raise ValueError("Cannot estimate axis span: boundary VTK invalid and no SAND files available")
			coords, _ = self.read_sand_file(str(self.sand_files[0]))
			if coords.size == 0:
				raise ValueError("Cannot estimate axis span: first SAND file has no points")
			min_v = float(np.min(coords[:, axis_idx]))
			max_v = float(np.max(coords[:, axis_idx]))
			span = max(0.0, max_v - min_v)
			print(f"[INFO] Flow path length from particles along {axis}-axis: {span:.6f} m")
		
		if span <= 0:
			raise ValueError("Computed axis span is non-positive; check inputs")
		return span

	def _compute_domain_depth(self, flow_axis: str, depth_axis: Optional[str] = None) -> float:
		"""Estimate the out-of-plane depth from particle coordinates.

		Depth axis defaults to 'z' when flow axis is 'x' or 'y', otherwise 'y'.
		"""
		if depth_axis is None:
			depth_axis = 'z' if flow_axis.lower() in {'x', 'y'} else 'y'
		axis_idx = self._axis_to_index(depth_axis)
		if not self.sand_files:
			raise ValueError("Cannot compute domain depth: no SAND files available")
		coords, _ = self.read_sand_file(str(self.sand_files[0]))
		if coords.size == 0:
			raise ValueError("Cannot compute domain depth: SAND file has no points")
		min_v = float(np.min(coords[:, axis_idx])); max_v = float(np.max(coords[:, axis_idx]))
		depth = max(0.0, max_v - min_v)
		if depth <= 0:
			raise ValueError("Computed domain depth is non-positive; check particle geometry")
		return depth

	def compute_mass_flux_per_unit_depth_from_particles(
		self,
		start_time: int = 0,
		end_time: Optional[int] = None,
		axis: str = 'y',
		position: str = 'min',
		thickness_frac: float = 0.02,
		thickness_abs: Optional[float] = None,
		depth_axis: Optional[str] = None,
		flow_direction: str = 'positive',
	) -> float:
		"""Estimate granular mass flow rate per unit depth (m_dot_z) from particle snapshots.

		Approach: use a thin outlet slab near domain extreme along `axis`. For each timestep in
		the specified window, sum m_i * v_axis over particles in the slab, divide by slab thickness
		to approximate mass flow rate (kg/s). Average across timesteps, then divide by domain depth
		(along `depth_axis`) to obtain m_dot_z in kg/(s·m).

		Notes:
		- Requires point arrays 'Mass' and either a vector 'Velocity' or component 'Vy'/'Vx'/'Vz'.
		- `flow_direction` determines sign convention ('positive' or 'negative'). Only flux in the
		  outward direction is counted; opposite-direction contributions are discarded.
		"""
		if not self.sand_files:
			raise ValueError("No SAND_*.vtp files available to compute mass flux")
		if end_time is None:
			end_time = len(self.sand_files) - 1
		axis_idx = self._axis_to_index(axis)
		position = position.lower()
		if position not in {"min", "max"}:
			raise ValueError("position must be 'min' or 'max'")
		depth = self._compute_domain_depth(flow_axis=axis, depth_axis=depth_axis)
		rows: List[float] = []
		for i, filepath in enumerate(self.sand_files[start_time:end_time + 1]):
			coords, pdata = self.read_sand_file(str(filepath))
			if coords.size == 0 or not pdata:
				continue
			# Required arrays
			mass_arr = None
			for key in pdata.keys():
				if key.lower() == 'mass':
					mass_arr = pdata[key]
					break
			if mass_arr is None:
				raise ValueError("Particle VTP missing 'Mass' array; cannot compute mass flux")
			# Velocity component along axis
			vel_comp = None
			# Look for vector 'Velocity'
			if 'Velocity' in pdata and pdata['Velocity'].ndim == 2 and pdata['Velocity'].shape[1] >= 3:
				vel_comp = pdata['Velocity'][:, axis_idx]
			else:
				comp_map = {0: 'Vx', 1: 'Vy', 2: 'Vz'}
				cand = comp_map[axis_idx]
				for k in pdata.keys():
					if k.lower() == cand.lower():
						vel_comp = pdata[k]
						break
			if vel_comp is None:
				raise ValueError("Particle VTP missing velocity data; expected 'Velocity' or component arrays")
			# Define outlet slab mask
			min_v = float(np.min(coords[:, axis_idx])); max_v = float(np.max(coords[:, axis_idx]))
			span = max(0.0, max_v - min_v)
			if span <= 0:
				continue
			thickness = thickness_abs if thickness_abs is not None else max(1e-12, thickness_frac * span)
			if position == 'max':
				cut_value = max_v - thickness
				mask = coords[:, axis_idx] >= cut_value
				outward_sign = +1.0 if flow_direction == 'positive' else -1.0
			else:
				cut_value = min_v + thickness
				mask = coords[:, axis_idx] <= cut_value
				outward_sign = -1.0 if flow_direction == 'positive' else +1.0
			if not np.any(mask):
				continue
			m = mass_arr[mask]
			v = vel_comp[mask]
			# Only count outward flow contributions
			flux_contrib = m * v
			flux_contrib = flux_contrib[flux_contrib * outward_sign > 0]
			if flux_contrib.size == 0:
				continue
			mdot_est = float(np.sum(flux_contrib) / thickness)  # kg/s
			rows.append(mdot_est)
		if not rows:
			raise ValueError("Unable to estimate mass flow from VTP; no valid particles or velocities in outlet slab")
		mdot_avg = float(np.mean(rows))
		direction = 'outward(+)' if mdot_avg > 0 else ('outward(-)' if mdot_avg < 0 else 'zero')
		mdot_per_depth_mag = abs(mdot_avg) / depth  # kg/(s·m), magnitude
		print(f"📦 Estimated mass flow rate: {mdot_avg:.6f} kg/s [{direction}]; depth = {depth:.6f} m; |m_dot_z| = {mdot_per_depth_mag:.6f} kg/(s·m)")
		return mdot_per_depth_mag

	def compute_overall_htc_reduced_order(
		self,
		start_time: int = 0,
		end_time: Optional[int] = None,
		temp_field: Optional[str] = None,
		axis: str = 'y',
		position: str = 'min',
		thickness_frac: float = 0.02,
		thickness_abs: Optional[float] = None,
		particle_cp: float = 0.0,
		particle_tin: float = 0.0,
		boundary_vtk_path: Optional[str] = None,
		wall_area: Optional[float] = None,  # unused here, kept for symmetry
		filter_outliers: bool = True,
		htc_min: float = -1000.0,
		htc_max: float = 50000.0,
		mdot_per_depth: Optional[float] = None,
		depth_axis: Optional[str] = None,
		flow_direction: str = 'positive',
		mass_flow_rate: Optional[float] = None,
	) -> Dict[str, float]:
		"""Compute overall HTC using the reduced-order model:

		    h_bar = - (m_dot_z * C_p / (2 L_w)) * ln( (T_w - T_p,out) / (T_w - T_p,in) )

		where m_dot_z is granular mass flow rate per unit depth (kg/(s·m)), L_w is the
		characteristic wall/channel length along `axis`. 
		
		Mass flow priority:
		1. If `mdot_per_depth` is provided explicitly, use its magnitude
		2. Else if `mass_flow_rate` (kg/s) is provided, divide by out-of-plane depth to get per-depth
		3. Else estimate from VTP particle data using velocities and masses
		"""
		if end_time is None:
			end_time = min(len(self.sand_files), len(self.air_files)) - 1
		# Particle outlet average temperature
		particle_df = self.compute_particle_outlet_avg_temp_over_time(
			start_time=start_time, end_time=end_time, temp_field=temp_field,
			axis=axis, position=position, thickness_frac=thickness_frac, thickness_abs=thickness_abs
		)
		valid_p = particle_df.dropna()
		if valid_p.empty:
			raise ValueError("No valid particle outlet temperatures were computed in the specified range")
		T_out = float(valid_p['particle_temp_avg'].mean())
		N_out_avg = float(valid_p['n_particles'].mean())
		# Wall mean temperature over same window
		time_df = self.compute_wall_overall_averages_over_time(
			start_time=start_time, end_time=end_time,
			filter_outliers=filter_outliers, htc_min=htc_min, htc_max=htc_max
		)
		valid_w = time_df[['wall_temp_avg']].dropna()
		if valid_w.empty:
			raise ValueError("No valid wall temperature averages found in the specified range")
		T_wall_mean = float(valid_w['wall_temp_avg'].mean())
		# Characteristic channel length along axis
		L_w = self._compute_axis_span_from_boundary(boundary_vtk_path, axis=axis)
		if L_w <= 0:
			raise ValueError("Computed channel length L_w is non-positive")
		
		# Mass flux per unit depth - priority order
		if mdot_per_depth is not None:
			# 1. Use explicitly provided value
			mdot_per_depth = abs(float(mdot_per_depth))
			print(f"[INFO] Using provided mdot_per_depth: {mdot_per_depth:.6f} kg/(s·m)")
		elif mass_flow_rate is not None:
			# 2. Convert provided total mass flow (kg/s) to per-depth using domain depth
			depth = self._compute_domain_depth(flow_axis=axis, depth_axis=depth_axis)
			if depth <= 0:
				raise ValueError("Computed domain depth is non-positive; cannot compute mdot_per_depth")
			mdot_per_depth = abs(float(mass_flow_rate)) / depth
			print(f"[INFO] Mass flow rate: {float(mass_flow_rate):.6f} kg/s; depth={depth:.6f} m -> mdot_per_depth={mdot_per_depth:.6f} kg/(s·m)")
		else:
			# 3. Compute from particle VTP data
			mdot_per_depth = self.compute_mass_flux_per_unit_depth_from_particles(
				start_time=start_time, end_time=end_time, axis=axis, position=position,
				thickness_frac=thickness_frac, thickness_abs=thickness_abs,
				depth_axis=depth_axis, flow_direction=flow_direction
			)
		if particle_cp <= 0:
			raise ValueError("particle_cp must be positive")
		# Reduced-order HTC
		# Protect against invalid log argument
		num = T_wall_mean - T_out
		den = T_wall_mean - float(particle_tin)
		if abs(den) < 1e-12 or num <= 0 or den <= 0:
			raise ValueError("Invalid temperatures for logarithm in reduced-order HTC: ensure T_w > T_p,out >= T_p,in")
		log_arg = num / den
		h_bar = - (mdot_per_depth * particle_cp / (2.0 * L_w)) * np.log(log_arg)
		return {
			"T_out_particle_avg": T_out,
			"N_out_region_avg": N_out_avg,
			"T_wall_mean_ss": T_wall_mean,
			"L_w_axis_span_m": L_w,
			"mdot_per_depth_kg_s_m": mdot_per_depth,
			"log_argument": log_arg,
			"htc_overall_W_m2K": float(h_bar),
		}

	def compute_overall_htc_from_particles(
		self,
		start_time: int = 0,
		end_time: Optional[int] = None,
		temp_field: Optional[str] = None,
		axis: str = "y",
		position: str = "min",
		thickness_frac: float = 0.02,
		thickness_abs: Optional[float] = None,
		particle_mdot: float = 0.0,
		particle_cp: float = 0.0,
		particle_tin: float = 0.0,
		wall_area: Optional[float] = None,
		boundary_vtk_path: Optional[str] = None,
		filter_outliers: bool = True,
		htc_min: float = -1000.0,
		htc_max: float = 50000.0,
	) -> Dict[str, float]:
		"""Compute overall HTC using outlet particle temperature and wall mean temperature.

		Q_total = mdot_p * Cp_p * (T_out_particle - T_in_particle)
		DeltaT_ref = T_wall_mean_ss - T_out_particle
		h_overall = Q_total / (A_wall * DeltaT_ref)
		"""
		if end_time is None:
			end_time = min(len(self.sand_files), len(self.air_files)) - 1
		# 1) Particle outlet average over time window
		particle_df = self.compute_particle_outlet_avg_temp_over_time(
			start_time=start_time, end_time=end_time, temp_field=temp_field,
			axis=axis, position=position, thickness_frac=thickness_frac, thickness_abs=thickness_abs
		)
		valid_p = particle_df.dropna()
		if valid_p.empty:
			raise ValueError("No valid particle outlet temperatures were computed in the specified range")
		T_out = float(valid_p['particle_temp_avg'].mean())
		N_out_avg = float(valid_p['n_particles'].mean())
		# 2) Wall mean temperature over same window
		time_df = self.compute_wall_overall_averages_over_time(
			start_time=start_time, end_time=end_time,
			filter_outliers=filter_outliers, htc_min=htc_min, htc_max=htc_max
		)
		valid_w = time_df[['wall_temp_avg']].dropna()
		if valid_w.empty:
			raise ValueError("No valid wall temperature averages found in the specified range")
		T_wall_mean = float(valid_w['wall_temp_avg'].mean())
		# 3) Wall area
		A_wall = wall_area if wall_area and wall_area > 0 else self.compute_wall_area(boundary_vtk_path)
		# 4) Total heat and HTC
		if particle_mdot <= 0 or particle_cp <= 0:
			raise ValueError("particle_mdot and particle_cp must be positive to compute heat transfer")
		Q_total = particle_mdot * particle_cp * (T_out - float(particle_tin))
		DeltaT = T_wall_mean - T_out
		if abs(DeltaT) < 1e-9:
			raise ValueError("Reference DeltaT is ~0; wall and outlet particle temperatures are nearly equal")
		h_overall = Q_total / (A_wall * DeltaT)
		return {
			"T_out_particle_avg": T_out,
			"N_out_region_avg": N_out_avg,
			"T_wall_mean_ss": T_wall_mean,
			"Q_total_W": Q_total,
			"wall_area_m2": A_wall,
			"DeltaT_ref_K": DeltaT,
			"htc_overall_W_m2K": h_overall,
		}
	
	def compute_particle_outlet_avg_temp_over_time(
		self,
		start_time: int = 0,
		end_time: Optional[int] = None,
		temp_field: Optional[str] = None,
		axis: str = 'y',
		position: str = 'min',
		thickness_frac: float = 0.02,
		thickness_abs: Optional[float] = None,
	) -> pd.DataFrame:
		"""Compute average particle temperature in outlet region over time.
		
		Extracts particles in a thin slab near the outlet (position='max' or 'min' along axis)
		and computes average temperature for each timestep.
		
		Args:
			start_time: Starting timestep index
			end_time: Ending timestep index (None = last available)
			temp_field: Name of temperature field (auto-detect if None)
			axis: Flow axis ('x', 'y', or 'z')
			position: Outlet position ('min' or 'max')
			thickness_frac: Outlet slab thickness as fraction of axis span
			thickness_abs: Absolute outlet slab thickness in meters (overrides thickness_frac)
		
		Returns:
			DataFrame with columns: timestep, time, particle_temp_avg, particle_temp_std, n_particles
		"""
		if not self.sand_files:
			raise ValueError("No SAND_*.vtp files available")
		
		if end_time is None:
			end_time = len(self.sand_files) - 1
		
		axis_idx = self._axis_to_index(axis)
		position = position.lower()
		if position not in {'min', 'max'}:
			raise ValueError("position must be 'min' or 'max'")
		
		results = []
		for i, filepath in enumerate(self.sand_files[start_time:end_time + 1]):
			timestep = start_time + i
			coords, pdata = self.read_sand_file(str(filepath))
			
			if coords.size == 0 or not pdata:
				results.append({
					'timestep': timestep,
					'time': float(timestep),  # Placeholder, can extract from filename if needed
					'particle_temp_avg': np.nan,
					'particle_temp_std': np.nan,
					'n_particles': 0
				})
				continue
			
			# Auto-detect temperature field
			temp_arr = None
			if temp_field is None:
				for key in pdata.keys():
					if 'temp' in key.lower() or key.lower() in ['des_t_s', 't_s']:
						temp_arr = pdata[key]
						break
			else:
				temp_arr = pdata.get(temp_field)
			
			if temp_arr is None:
				results.append({
					'timestep': timestep,
					'time': float(timestep),
					'particle_temp_avg': np.nan,
					'particle_temp_std': np.nan,
					'n_particles': 0
				})
				continue
			
			# Define outlet slab mask
			axis_values = coords[:, axis_idx]
			min_v = float(np.min(axis_values))
			max_v = float(np.max(axis_values))
			span = max(0.0, max_v - min_v)
			
			if span <= 0:
				results.append({
					'timestep': timestep,
					'time': float(timestep),
					'particle_temp_avg': np.nan,
					'particle_temp_std': np.nan,
					'n_particles': 0
				})
				continue
			
			thickness = thickness_abs if thickness_abs is not None else max(1e-12, thickness_frac * span)
			
			if position == 'max':
				cut_value = max_v - thickness
				mask = axis_values >= cut_value
			else:
				cut_value = min_v + thickness
				mask = axis_values <= cut_value
			
			if not np.any(mask):
				results.append({
					'timestep': timestep,
					'time': float(timestep),
					'particle_temp_avg': np.nan,
					'particle_temp_std': np.nan,
					'n_particles': 0
				})
				continue
			
			outlet_temps = temp_arr[mask]
			results.append({
				'timestep': timestep,
				'time': float(timestep),
				'particle_temp_avg': float(np.mean(outlet_temps)),
				'particle_temp_std': float(np.std(outlet_temps)),
				'n_particles': int(np.sum(mask))
			})
		
		return pd.DataFrame(results)
	
	def compute_wall_overall_averages_over_time(
		self,
		start_time: int = 0,
		end_time: Optional[int] = None,
		filter_outliers: bool = True,
		htc_min: float = -1000.0,
		htc_max: float = 50000.0,
	) -> pd.DataFrame:
		"""Compute overall wall averages (temperature, heat flux, HTC) over time.
		
		For each timestep, extracts all wall cells and computes spatially-averaged
		wall properties.
		
		Args:
			start_time: Starting timestep index
			end_time: Ending timestep index (None = last available)
			filter_outliers: Whether to filter HTC outliers
			htc_min: Minimum valid HTC value
			htc_max: Maximum valid HTC value
		
		Returns:
			DataFrame with columns: timestep, time, wall_temp_avg, solid_heat_flux_avg, 
			                        gas_heat_flux_avg, total_heat_flux_avg, htc_avg, n_cells
		"""
		if not self.air_files:
			raise ValueError("No AIR_*.vtu files available")
		
		if end_time is None:
			end_time = len(self.air_files) - 1
		
		results = []
		for i, filepath in enumerate(self.air_files[start_time:end_time + 1]):
			timestep = start_time + i
			
			try:
				wall_indices, wall_data = self.extract_wall_cells(
					str(filepath),
					filter_outliers=filter_outliers,
					htc_min=htc_min,
					htc_max=htc_max
				)
				
				if len(wall_indices) == 0:
					results.append({
						'timestep': timestep,
						'time': float(timestep),
						'wall_temp_avg': np.nan,
						'solid_heat_flux_avg': np.nan,
						'gas_heat_flux_avg': np.nan,
						'total_heat_flux_avg': np.nan,
						'htc_avg': np.nan,
						'n_cells': 0
					})
					continue
				
				# Calculate heat flux components
				q_solid = wall_data['DEBUG_1']  # Solid heat flux
				t_wall = wall_data['DEBUG_3']   # Wall temperature
				htc = wall_data['DEBUG_2']      # HTC
				
				# Gas heat flux: (DEBUG_6 - DEBUG_7 * DEBUG_3) * DEBUG_5
				q_gas = (wall_data['DEBUG_6'] - wall_data['DEBUG_7'] * wall_data['DEBUG_3']) * wall_data['DEBUG_5']
				q_total = q_solid + q_gas
				
				results.append({
					'timestep': timestep,
					'time': float(timestep),
					'wall_temp_avg': float(np.mean(t_wall)),
					'solid_heat_flux_avg': float(np.mean(q_solid)),
					'gas_heat_flux_avg': float(np.mean(q_gas)),
					'total_heat_flux_avg': float(np.mean(q_total)),
					'htc_avg': float(np.mean(htc)),
					'n_cells': len(wall_indices)
				})
			
			except Exception as e:
				print(f"[WARN] Error processing timestep {timestep}: {e}")
				results.append({
					'timestep': timestep,
					'time': float(timestep),
					'wall_temp_avg': np.nan,
					'solid_heat_flux_avg': np.nan,
					'gas_heat_flux_avg': np.nan,
					'total_heat_flux_avg': np.nan,
					'htc_avg': np.nan,
					'n_cells': 0
				})
		
		return pd.DataFrame(results)
	
	def analyze_wall_temporal_average(
		self,
		start_time: int = 0,
		end_time: Optional[int] = None,
		filter_outliers: bool = True,
		htc_min: float = -1000.0,
		htc_max: float = 50000.0,
	) -> pd.DataFrame:
		"""Compute temporal averages of wall properties over a time window.
		
		This computes the mean and standard deviation of wall properties
		across all timesteps in the specified range.
		
		Args:
			start_time: Starting timestep index
			end_time: Ending timestep index (None = last available)
			filter_outliers: Whether to filter HTC outliers
			htc_min: Minimum valid HTC value
			htc_max: Maximum valid HTC value
		
		Returns:
			DataFrame with one row containing temporal averages: 
			wall_temp_mean, wall_temp_std, htc_mean, htc_std, etc.
		"""
		time_df = self.compute_wall_overall_averages_over_time(
			start_time=start_time,
			end_time=end_time,
			filter_outliers=filter_outliers,
			htc_min=htc_min,
			htc_max=htc_max
		)
		
		# Compute temporal statistics
		valid_df = time_df.dropna()
		
		if valid_df.empty:
			return pd.DataFrame([{
				'wall_temp_mean': np.nan,
				'wall_temp_std': np.nan,
				'solid_heat_flux_mean': np.nan,
				'solid_heat_flux_std': np.nan,
				'gas_heat_flux_mean': np.nan,
				'gas_heat_flux_std': np.nan,
				'total_heat_flux_mean': np.nan,
				'total_heat_flux_std': np.nan,
				'htc_mean': np.nan,
				'htc_std': np.nan,
				'n_timesteps': 0
			}])
		
		result = {
			'wall_temp_mean': float(valid_df['wall_temp_avg'].mean()),
			'wall_temp_std': float(valid_df['wall_temp_avg'].std()),
			'solid_heat_flux_mean': float(valid_df['solid_heat_flux_avg'].mean()),
			'solid_heat_flux_std': float(valid_df['solid_heat_flux_avg'].std()),
			'gas_heat_flux_mean': float(valid_df['gas_heat_flux_avg'].mean()),
			'gas_heat_flux_std': float(valid_df['gas_heat_flux_avg'].std()),
			'total_heat_flux_mean': float(valid_df['total_heat_flux_avg'].mean()),
			'total_heat_flux_std': float(valid_df['total_heat_flux_avg'].std()),
			'htc_mean': float(valid_df['htc_avg'].mean()),
			'htc_std': float(valid_df['htc_avg'].std()),
			'n_timesteps': len(valid_df)
		}
		
		return pd.DataFrame([result])
	
	def plot_wall_overall_averages_timeseries(
		self,
		time_df: pd.DataFrame,
		save_path: Optional[str] = None
	):
		"""Plot wall overall averages time series (all properties in one plot)."""
		fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
		
		valid_df = time_df.dropna()
		if valid_df.empty:
			print("[WARN] No valid data to plot")
			plt.close(fig)
			return
		
		ts = valid_df['timestep'].values
		
		# Temperature
		axes[0].plot(ts, valid_df['wall_temp_avg'], 'b-', linewidth=2, label='Wall Temperature')
		axes[0].set_ylabel('Temperature (K)')
		axes[0].set_title('Wall Average Properties Over Time')
		axes[0].grid(True, alpha=0.3)
		axes[0].legend()
		
		# Heat flux
		axes[1].plot(ts, valid_df['total_heat_flux_avg'], 'r-', linewidth=2, label='Total')
		axes[1].plot(ts, valid_df['solid_heat_flux_avg'], 'orange', linewidth=1.5, label='Solid')
		axes[1].plot(ts, valid_df['gas_heat_flux_avg'], 'gold', linewidth=1.5, label='Gas')
		axes[1].set_ylabel('Heat Flux (W/m²)')
		axes[1].grid(True, alpha=0.3)
		axes[1].legend()
		
		# HTC
		axes[2].plot(ts, valid_df['htc_avg'], 'g-', linewidth=2, label='HTC')
		axes[2].set_xlabel('Timestep')
		axes[2].set_ylabel('HTC (W/m²K)')
		axes[2].grid(True, alpha=0.3)
		axes[2].legend()
		
		plt.tight_layout()
		
		if save_path:
			plt.savefig(save_path, dpi=300, bbox_inches='tight')
			print(f"[DONE] Saved wall overall timeseries plot to {save_path}")
			plt.close(fig)
		else:
			plt.show()
	
	def plot_wall_overall_heatflux_combined(
		self,
		time_df: pd.DataFrame,
		save_path: Optional[str] = None
	):
		"""Plot wall heat flux components (solid, gas, total) over time."""
		fig, ax = plt.subplots(figsize=(12, 6))
		
		valid_df = time_df.dropna()
		if valid_df.empty:
			print("[WARN] No valid data to plot")
			plt.close(fig)
			return
		
		ts = valid_df['timestep'].values
		
		ax.plot(ts, valid_df['total_heat_flux_avg'], 'r-', linewidth=2, label='Total Heat Flux', alpha=0.8)
		ax.plot(ts, valid_df['solid_heat_flux_avg'], 'orange', linewidth=1.5, label='Solid Heat Flux', alpha=0.8)
		ax.plot(ts, valid_df['gas_heat_flux_avg'], 'gold', linewidth=1.5, label='Gas Heat Flux', alpha=0.8)
		
		ax.set_xlabel('Timestep')
		ax.set_ylabel('Heat Flux (W/m²)')
		ax.set_title('Wall Heat Flux Components Over Time')
		ax.grid(True, alpha=0.3)
		ax.legend()
		
		plt.tight_layout()
		
		if save_path:
			plt.savefig(save_path, dpi=300, bbox_inches='tight')
			print(f"[DONE] Saved wall heat flux plot to {save_path}")
			plt.close(fig)
		else:
			plt.show()
	
	def plot_wall_overall_temperature(
		self,
		time_df: pd.DataFrame,
		save_path: Optional[str] = None
	):
		"""Plot wall average temperature over time."""
		fig, ax = plt.subplots(figsize=(12, 6))
		
		valid_df = time_df.dropna()
		if valid_df.empty:
			print("[WARN] No valid data to plot")
			plt.close(fig)
			return
		
		ts = valid_df['timestep'].values
		
		ax.plot(ts, valid_df['wall_temp_avg'], 'b-', linewidth=2, alpha=0.8)
		ax.set_xlabel('Timestep')
		ax.set_ylabel('Temperature (K)')
		ax.set_title('Wall Average Temperature Over Time')
		ax.grid(True, alpha=0.3)
		
		plt.tight_layout()
		
		if save_path:
			plt.savefig(save_path, dpi=300, bbox_inches='tight')
			print(f"[DONE] Saved wall temperature plot to {save_path}")
			plt.close(fig)
		else:
			plt.show()

	# Removed non-essential extraction utilities to keep wall-focused scope.

	# Particle analysis helpers removed; VTP reading remains available via read_sand_file.

	# Non-required plots removed (qs timeseries, spatial distributions).

	# Spatial distribution plot removed.

	def extract_wall_cells(self, filepath: str, filter_outliers: bool = True, htc_min: float = -1000.0, htc_max: float = 50000.0) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
		"""Extract wall cell indices and their data from VTK file with optional HTC filtering."""
		_, cell_data = self.read_air_file(filepath)
		if 'BC_ID' not in cell_data: 
			raise ValueError("BC_ID field not found in the VTK file")
		if 'DEBUG_3' not in cell_data: 
			raise ValueError("DEBUG_3 field not found in the VTK file")
		wall_mask = cell_data['BC_ID'] == 9
		nonzero_temp_mask = cell_data['DEBUG_3'] != 0
		final_mask = wall_mask & nonzero_temp_mask
		
		# Apply HTC filtering if requested
		if filter_outliers and 'DEBUG_2' in cell_data:
			htc_values = cell_data['DEBUG_2']
			htc_mask = (htc_values >= htc_min) & (htc_values <= htc_max)
			final_mask = final_mask & htc_mask
		
		wall_indices = np.where(final_mask)[0]
		wall_data = {key: val[final_mask] for key, val in cell_data.items()}
		return wall_indices, wall_data


	def plot_comprehensive_spatial_analysis(
		self,
		timestep: int,
		time_df: Optional[pd.DataFrame] = None,
		axis: str = "y",
		n_bins: int = 50,
		temp_field: Optional[str] = None,
		save_path: Optional[str] = None,
		boundary_vtk_path: Optional[str] = None,
		filter_outliers: bool = True,
		htc_min: float = -1000.0,
		htc_max: float = 50000.0,
		view_plane: str = "xy",  # Which 2D plane to show: 'xy', 'xz', 'yz'
	):
		"""
		Create comprehensive multi-panel plot similar to the reference image.
		
		Includes:
		- Steady-state wall temperature profile along axis
		- 2D particle temperature spatial distribution
		- Steady-state particle temperature profile along axis
		- 2D particle velocity magnitude spatial distribution
		- Average heat flux time series
		
		Args:
			timestep: Timestep to analyze for spatial data
			time_df: Time series dataframe for heat flux plot (optional)
			axis: Primary analysis axis ('x', 'y', or 'z')
			n_bins: Number of bins for profile plots
			temp_field: Particle temperature field name
			save_path: Path to save figure
			boundary_vtk_path: Path to boundary VTK file
			filter_outliers: Filter HTC outliers
			htc_min: Minimum valid HTC
			htc_max: Maximum valid HTC
			view_plane: Which 2D plane to show ('xy', 'xz', 'yz')
		"""
		print(f"\n[INFO] Creating comprehensive spatial analysis for timestep {timestep}...")
		# Extract data
		print("  Extracting wall spatial profiles (upper channel)...")
		upper_bottom, upper_top = self.extract_wall_spatial_profile_split(
			timestep,
			axis=axis,
			split_axis='x',
			n_bins=n_bins,
			channel_section='upper',
			boundary_vtk_path=boundary_vtk_path,
			filter_outliers=filter_outliers,
			htc_min=htc_min,
			htc_max=htc_max,
			diamond_top_bottom=True
		)
		print("  Extracting wall spatial profiles (lower channel)...")
		lower_bottom, lower_top = self.extract_wall_spatial_profile_split(
			timestep,
			axis=axis,
			split_axis='x',
			n_bins=n_bins,
			channel_section='lower',
			boundary_vtk_path=boundary_vtk_path,
			filter_outliers=filter_outliers,
			htc_min=htc_min,
			htc_max=htc_max,
			diamond_top_bottom=True
		)
		print("  Extracting particle spatial data...")
		particle_spatial = self.extract_particle_spatial_data(timestep, temp_field=temp_field)
		print("  Extracting particle profile...")
		particle_profile = self.extract_particle_profile_along_axis(
			timestep, axis=axis, n_bins=n_bins, temp_field=temp_field
		)
		
		# Extract wall HTC spatial data
		print("  Extracting wall HTC spatial data...")
		if timestep >= len(self.air_files):
			raise ValueError(f"Timestep {timestep} out of range (max: {len(self.air_files)-1})")
		filepath = self.air_files[timestep]
		wall_coords, _ = self.read_air_file(str(filepath))
		wall_indices, wall_data = self.extract_wall_cells(
			str(filepath),
			filter_outliers=filter_outliers,
			htc_min=htc_min,
			htc_max=htc_max
		)
		wall_htc_spatial = None
		if len(wall_indices) > 0:
			wall_cell_coords = wall_coords[wall_indices]
			wall_htc_values = wall_data['DEBUG_2']  # HTC field
			wall_temp_values = wall_data['DEBUG_3']  # Wall temperature field
			wall_flux_values = wall_data['DEBUG_1']  # Solid heat flux field
			wall_htc_spatial = pd.DataFrame({
				'x': wall_cell_coords[:, 0],
				'y': wall_cell_coords[:, 1],
				'z': wall_cell_coords[:, 2],
				'htc': wall_htc_values,
				'temperature': wall_temp_values,
				'heat_flux': wall_flux_values
			})
		
		# Determine plane indices
		plane_map = {
			'xy': (0, 1, 'X', 'Y'),
			'xz': (0, 2, 'X', 'Z'),
			'yz': (1, 2, 'Y', 'Z'),
		}
		idx1, idx2, label1, label2 = plane_map.get(view_plane.lower(), (0, 1, 'X', 'Y'))
		# Create figure with 9 subplots (3x3 grid)
		fig = plt.figure(figsize=(22, 14))
		gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
		# 1. Steady-state wall temperature profile - UPPER channel (top left)
		ax1 = fig.add_subplot(gs[0, 0])
		if not upper_bottom.empty or not upper_top.empty:
			if not upper_bottom.empty:
				ax1.plot(upper_bottom['wall_temp_mean'], upper_bottom['bin_center'], 
						 'b-', linewidth=2, label='Bottom Wall', alpha=0.8)
			if not upper_top.empty:
				ax1.plot(upper_top['wall_temp_mean'], upper_top['bin_center'], 
						 'r-', linewidth=2, label='Top Wall', alpha=0.8)
			ax1.set_xlabel('T (°C)')
			ax1.set_ylabel(f'{axis.upper()} (m)')
			ax1.set_title('Upper Channel - Wall Temperature (°C)')
			ax1.grid(True, alpha=0.3)
			ax1.legend()
		# 2. 2D Particle temperature (top center)
		ax2 = fig.add_subplot(gs[0, 1])
		if not particle_spatial.empty and 'temperature' in particle_spatial.columns:
			coords1 = particle_spatial.iloc[:, idx1].values
			coords2 = particle_spatial.iloc[:, idx2].values
			temps = particle_spatial['temperature'].values
			scatter = ax2.scatter(coords1, coords2, c=temps, s=1, cmap='hot', alpha=0.6)
			cbar = plt.colorbar(scatter, ax=ax2)
			cbar.set_label('Temperature (°C)', rotation=270, labelpad=15)
			ax2.set_xlabel(f'{label1} (m)')
			ax2.set_ylabel(f'{label2} (m)')
			ax2.set_title('Particle Temperature (°C)')
			ax2.set_aspect('equal', adjustable='box')
		# 3. Steady-state particle temperature profile (top right)
		ax3 = fig.add_subplot(gs[0, 2])
		if not particle_profile.empty:
			ax3.plot(particle_profile['temp_mean'], particle_profile['bin_center'], 
					'orange', linewidth=2, alpha=0.8)
			ax3.fill_betweenx(particle_profile['bin_center'],
							 particle_profile['temp_mean'] - particle_profile['temp_std'],
							 particle_profile['temp_mean'] + particle_profile['temp_std'],
							 alpha=0.2, color='orange')
			ax3.set_xlabel('T (°C)')
			ax3.set_ylabel(f'{axis} (m)')
			ax3.set_title('Steady state particle temperature (°C)')
			ax3.grid(True, alpha=0.3)
		# 4. Wall temperature profile - LOWER channel (bottom left)
		ax4 = fig.add_subplot(gs[1, 0])
		if not lower_bottom.empty or not lower_top.empty:
			if not lower_bottom.empty:
				ax4.plot(lower_bottom['wall_temp_mean'], lower_bottom['bin_center'], 
						 'b-', linewidth=2, label='Bottom Wall', alpha=0.8)
			if not lower_top.empty:
				ax4.plot(lower_top['wall_temp_mean'], lower_top['bin_center'], 
						 'r-', linewidth=2, label='Top Wall', alpha=0.8)
			ax4.set_xlabel('T (°C)')
			ax4.set_ylabel(f'{axis.upper()} (m)')
			ax4.set_title('Lower Channel - Wall Temperature (°C)')
			ax4.grid(True, alpha=0.3)
			ax4.legend()
		# 5. 2D Particle velocity magnitude (bottom center)
		ax5 = fig.add_subplot(gs[1, 1])
		if not particle_spatial.empty and 'vel_mag' in particle_spatial.columns:
			coords1 = particle_spatial.iloc[:, idx1].values
			coords2 = particle_spatial.iloc[:, idx2].values
			vel_mag = particle_spatial['vel_mag'].values
			# Calculate velocity statistics for better color scaling
			vel_min = np.min(vel_mag)
			vel_max = np.max(vel_mag)
			vel_mean = np.mean(vel_mag)
			vel_p95 = np.percentile(vel_mag, 95)
			print(f"  Velocity stats: min={vel_min:.4f}, max={vel_max:.4f}, mean={vel_mean:.4f}, 95th%={vel_p95:.4f} m/s")
			# Use adaptive color scale: clip at 95th percentile to improve contrast
			vmax_adaptive = max(vel_p95, vel_mean * 2)  # Ensure we don't clip too aggressively
			scatter = ax5.scatter(coords1, coords2, c=vel_mag, s=1, cmap='jet', 
								 alpha=0.6, vmin=vel_min, vmax=vmax_adaptive)
			cbar = plt.colorbar(scatter, ax=ax5)
			cbar.set_label('Velocity (m/s)', rotation=270, labelpad=15)
			ax5.set_xlabel(f'{label1} (m)')
			ax5.set_ylabel(f'{label2} (m)')
			ax5.set_title(f'Particle Velocity Magnitude m/s')
			ax5.set_aspect('equal', adjustable='box')
		# 6. Average heat flux time series (bottom right)
		ax6 = fig.add_subplot(gs[1, 2])
		if time_df is not None and not time_df.empty:
			valid_df = time_df.dropna(subset=['total_heat_flux_avg', 'solid_heat_flux_avg', 'gas_heat_flux_avg'])
			if not valid_df.empty:
				ts = valid_df['timestep'].values
				ax6.plot(ts, valid_df['total_heat_flux_avg'], 'r-', linewidth=1.5, 
						label="q''", alpha=0.8)
				ax6.plot(ts, valid_df['solid_heat_flux_avg'], 'orange', linewidth=1.5, 
						label="q'_s", alpha=0.8)
				ax6.plot(ts, valid_df['gas_heat_flux_avg'], 'gold', linewidth=1.5, 
						label="q'_g", alpha=0.8)
				ax6.set_xlabel('t (s)')
				ax6.set_ylabel('Average Heat Flux (W/m²)')
				ax6.set_title('Average Heat Flux (W/m²)')
				ax6.grid(True, alpha=0.3)
				ax6.legend(loc='best')
		
		# 7. 2D Wall Temperature Spatial Distribution (third row, left)
		ax7 = fig.add_subplot(gs[2, 0])
		if wall_htc_spatial is not None and not wall_htc_spatial.empty:
			coords1 = wall_htc_spatial.iloc[:, idx1].values
			coords2 = wall_htc_spatial.iloc[:, idx2].values
			# Get wall temperature from the spatial dataframe
			wall_temps = wall_htc_spatial['temperature'].values
			
			# Calculate temperature statistics for better color scaling
			temp_mean = np.mean(wall_temps)
			temp_p05 = np.percentile(wall_temps, 5)
			temp_p95 = np.percentile(wall_temps, 95)
			print(f"  Wall temp stats: mean={temp_mean:.1f}, 5th%={temp_p05:.1f}, 95th%={temp_p95:.1f} K")
			
			scatter = ax7.scatter(coords1, coords2, c=wall_temps, s=3, cmap='hot', 
								 alpha=0.7, vmin=temp_p05, vmax=temp_p95)
			cbar = plt.colorbar(scatter, ax=ax7)
			cbar.set_label('Temperature (K)', rotation=270, labelpad=15)
			ax7.set_xlabel(f'{label1} (m)')
			ax7.set_ylabel(f'{label2} (m)')
			ax7.set_title(f'Wall Temperature Spatial Distribution')
			ax7.set_aspect('equal', adjustable='box')
		
		# 8. 2D Wall HTC spatial distribution (third row, middle)
		ax8 = fig.add_subplot(gs[2, 1])
		if wall_htc_spatial is not None and not wall_htc_spatial.empty:
			coords1 = wall_htc_spatial.iloc[:, idx1].values
			coords2 = wall_htc_spatial.iloc[:, idx2].values
			htc_vals = wall_htc_spatial['htc'].values
			# Calculate HTC statistics for better color scaling
			htc_mean = np.mean(htc_vals)
			htc_p05 = np.percentile(htc_vals, 5)
			htc_p95 = np.percentile(htc_vals, 95)
			print(f"  HTC stats: mean={htc_mean:.1f}, 5th%={htc_p05:.1f}, 95th%={htc_p95:.1f} W/m²K")
			# Use adaptive color scale
			vmin_htc = max(htc_p05, htc_min)
			vmax_htc = min(htc_p95, htc_max)
			scatter = ax8.scatter(coords1, coords2, c=htc_vals, s=3, cmap='coolwarm', 
								 alpha=0.7, vmin=vmin_htc, vmax=vmax_htc)
			cbar = plt.colorbar(scatter, ax=ax8)
			cbar.set_label('HTC (W/m²K)', rotation=270, labelpad=15)
			ax8.set_xlabel(f'{label1} (m)')
			ax8.set_ylabel(f'{label2} (m)')
			ax8.set_title(f'Wall HTC Spatial Distribution (W/m²K)')
			ax8.set_aspect('equal', adjustable='box')
		
		# 9. 2D Wall Heat Flux Spatial Distribution (third row, right)
		ax9 = fig.add_subplot(gs[2, 2])
		if wall_htc_spatial is not None and not wall_htc_spatial.empty:
			coords1 = wall_htc_spatial.iloc[:, idx1].values
			coords2 = wall_htc_spatial.iloc[:, idx2].values
			# Get wall heat flux from the spatial dataframe
			wall_flux = wall_htc_spatial['heat_flux'].values
			
			# Calculate flux statistics for better color scaling
			flux_mean = np.mean(wall_flux)
			flux_p05 = np.percentile(wall_flux, 5)
			flux_p95 = np.percentile(wall_flux, 95)
			print(f"  Wall flux stats: mean={flux_mean:.1f}, 5th%={flux_p05:.1f}, 95th%={flux_p95:.1f} W/m²")
			
			scatter = ax9.scatter(coords1, coords2, c=wall_flux, s=3, cmap='RdYlBu_r', 
								 alpha=0.7, vmin=flux_p05, vmax=flux_p95)
			cbar = plt.colorbar(scatter, ax=ax9)
			cbar.set_label('Heat Flux (W/m²)', rotation=270, labelpad=15)
			ax9.set_xlabel(f'{label1} (m)')
			ax9.set_ylabel(f'{label2} (m)')
			ax9.set_title(f'Wall-Solid Heat Flux (W/m²)')
			ax9.set_aspect('equal', adjustable='box')
		
		fig.suptitle(f'Comprehensive Spatial Analysis - Timestep {timestep}', 
					fontsize=16, fontweight='bold', y=0.995)
		if save_path:
			plt.savefig(save_path, dpi=300, bbox_inches='tight')
			print(f"[DONE] Comprehensive spatial plot saved to {save_path}")
			plt.close(fig)
		else:
			plt.show()

