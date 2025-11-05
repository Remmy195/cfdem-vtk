#!/usr/bin/env python3
"""
Example script demonstrating the spatial analysis capabilities of cfdem-vtk.

This shows how to:
1. Extract wall and particle spatial profiles
2. Generate 2D particle spatial distributions
3. Create comprehensive multi-panel plots
"""
from pathlib import Path
import pandas as pd
from cfdem_vtk import VTKAnalyzer

# Configuration
CASE_DIR = r"c:\Remmy\NREL\Particule_Heater_Simulation\Shin_test\45\freeflowing"
TIMESTEP = 700  # Near steady-state
AXIS = "y"  # Primary flow axis
N_BINS = 50  # Spatial resolution for profiles
OUTPUT_DIR = Path(CASE_DIR) / "analysis"

def main():
    print("=" * 80)
    print("CFDEM-VTK Spatial Analysis Example")
    print("=" * 80)
    
    # Initialize analyzer
    print(f"\n📂 Loading case: {CASE_DIR}")
    analyzer = VTKAnalyzer(CASE_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # =====================================================================
    # 1. Extract Wall Spatial Profile
    # =====================================================================
    print(f"\n{'='*80}")
    print("1. WALL SPATIAL PROFILE")
    print("=" * 80)
    
    wall_profile = analyzer.extract_wall_spatial_profile(
        timestep=TIMESTEP,
        axis=AXIS,
        n_bins=N_BINS,
        boundary_vtk_path=str(OUTPUT_DIR / "45_FREEFLOW_boundary.vtk"),
        filter_outliers=True,
        htc_min=-1000.0,
        htc_max=50000.0,
    )
    
    if not wall_profile.empty:
        csv_path = OUTPUT_DIR / f"wall_profile_{AXIS}_t{TIMESTEP}.csv"
        wall_profile.to_csv(csv_path, index=False)
        print(f"✅ Wall profile saved to: {csv_path}")
        print(f"\nWall Profile Summary:")
        print(f"  Temperature range: {wall_profile['wall_temp_mean'].min():.2f} - {wall_profile['wall_temp_mean'].max():.2f} K")
        print(f"  Heat flux range: {wall_profile['heat_flux_mean'].min():.2f} - {wall_profile['heat_flux_mean'].max():.2f} W/m²")
        print(f"  Average HTC: {wall_profile['htc_mean'].mean():.2f} W/m²K")
        print(f"\nFirst few rows:")
        print(wall_profile.head())
    else:
        print("⚠️ No wall profile data extracted")
    
    # =====================================================================
    # 2. Extract Particle Spatial Profile
    # =====================================================================
    print(f"\n{'='*80}")
    print("2. PARTICLE SPATIAL PROFILE")
    print("=" * 80)
    
    particle_profile = analyzer.extract_particle_profile_along_axis(
        timestep=TIMESTEP,
        axis=AXIS,
        n_bins=N_BINS,
        temp_field=None,  # Auto-detect
    )
    
    if not particle_profile.empty:
        csv_path = OUTPUT_DIR / f"particle_profile_{AXIS}_t{TIMESTEP}.csv"
        particle_profile.to_csv(csv_path, index=False)
        print(f"✅ Particle profile saved to: {csv_path}")
        print(f"\nParticle Profile Summary:")
        print(f"  Temperature range: {particle_profile['temp_mean'].min():.2f} - {particle_profile['temp_mean'].max():.2f} K")
        print(f"  Total particles: {particle_profile['n_particles'].sum():.0f}")
        print(f"\nFirst few rows:")
        print(particle_profile.head())
    else:
        print("⚠️ No particle profile data extracted")
    
    # =====================================================================
    # 3. Extract 2D Particle Spatial Data
    # =====================================================================
    print(f"\n{'='*80}")
    print("3. 2D PARTICLE SPATIAL DATA")
    print("=" * 80)
    
    particle_spatial = analyzer.extract_particle_spatial_data(
        timestep=TIMESTEP,
        temp_field=None,  # Auto-detect
        velocity_fields=None,  # Auto-detect
    )
    
    if not particle_spatial.empty:
        print(f"✅ Extracted {len(particle_spatial)} particles")
        print(f"\nColumns available: {list(particle_spatial.columns)}")
        
        if 'temperature' in particle_spatial.columns:
            print(f"  Temperature: {particle_spatial['temperature'].min():.2f} - {particle_spatial['temperature'].max():.2f} K")
        
        if 'vel_mag' in particle_spatial.columns:
            print(f"  Velocity magnitude: {particle_spatial['vel_mag'].min():.4f} - {particle_spatial['vel_mag'].max():.4f} m/s")
            print(f"  Average velocity: {particle_spatial['vel_mag'].mean():.4f} m/s")
    else:
        print("⚠️ No particle spatial data extracted")
    
    # =====================================================================
    # 4. Generate Comprehensive Multi-Panel Plot
    # =====================================================================
    print(f"\n{'='*80}")
    print("4. COMPREHENSIVE SPATIAL ANALYSIS PLOT")
    print("=" * 80)
    
    # Load time series data if available
    time_df = None
    timeseries_path = OUTPUT_DIR / "wall_overall_timeseries.csv"
    if timeseries_path.exists():
        time_df = pd.read_csv(timeseries_path)
        print(f"✅ Loaded time series data: {len(time_df)} timesteps")
    else:
        print(f"⚠️ Time series CSV not found: {timeseries_path}")
        print("   (Run 'cfdem-vtk wall-timeseries' first to generate it)")
    
    plot_path = OUTPUT_DIR / f"comprehensive_analysis_t{TIMESTEP}.png"
    
    analyzer.plot_comprehensive_spatial_analysis(
        timestep=TIMESTEP,
        time_df=time_df,
        axis=AXIS,
        n_bins=N_BINS,
        temp_field=None,  # Auto-detect
        save_path=str(plot_path),
        boundary_vtk_path=str(OUTPUT_DIR / "45_FREEFLOW_boundary.vtk"),
        filter_outliers=True,
        htc_min=-1000.0,
        htc_max=50000.0,
        view_plane="xy",  # Options: 'xy', 'xz', 'yz'
    )
    
    print("=" * 80)
    print("✅ Analysis Complete!")
    print("=" * 80)
    print(f"\nOutput files in: {OUTPUT_DIR}")
    print(f"  - {plot_path.name}")
    print(f"  - wall_profile_{AXIS}_t{TIMESTEP}.csv")
    print(f"  - particle_profile_{AXIS}_t{TIMESTEP}.csv")


if __name__ == "__main__":
    main()
