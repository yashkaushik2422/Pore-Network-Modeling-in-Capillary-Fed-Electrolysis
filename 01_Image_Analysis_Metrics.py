import os
import tifffile as tiff
import numpy as np
import matplotlib.pyplot as plt
import porespy as ps
from skimage.filters import threshold_otsu

# -----------------------------------------------------------------------------
# 1. CONFIGURATION
# -----------------------------------------------------------------------------
IMAGE_FILES = ["image.tif"]  # Add more to the list for batch
VOXEL_SIZE = 1e-06 
VOXEL_SIZE_UM = VOXEL_SIZE * 1e6

# -----------------------------------------------------------------------------
# 2. ANALYSIS ENGINE
# -----------------------------------------------------------------------------
def run_comprehensive_analysis(img_path):
    base_name = os.path.splitext(img_path)[0]
    print(f"\n>>> Starting Tortuosity and Metrics Analysis: {img_path}")

    # Load and Segment (Void = True)
    img = tiff.imread(img_path)
    binary = img < threshold_otsu(img)
    
    report_path = f"{base_name}_FullMetrics_Report.txt"
    
    with open(report_path, "w") as f:
        f.write(f"ADVANCED PORE METRICS REPORT\nSource: {img_path}\n" + "="*40 + "\n")
        
        # --- Basic Porosity ---
        porosity = ps.metrics.porosity(binary)
        f.write(f"Global Porosity: {porosity:.4f}\n")

        # --- Directional Tortuosity (The "Physics" Calculation) ---
        f.write("\n# Tortuosity Analysis (Finite Difference Simulation)\n")
        print("Calculating Tortuosity (this may take a few minutes)...")
        
        # We calculate tortuosity for all three primary axes
        for axis in range(3):
            try:
                # tortuosity_fd simulates a diffusion-like process to find the path length factor
                results = ps.simulations.tortuosity_fd(im=binary, axis=axis)
                tau = results.tortuosity
                eff_porosity = results.effective_porosity
                
                f.write(f"Axis {axis} Tortuosity: {tau:.4f}\n")
                f.write(f"Axis {axis} Effective Porosity: {eff_porosity:.4f}\n")
                print(f" - Axis {axis}: {tau:.4f}")
            except Exception as e:
                f.write(f"Axis {axis} Tortuosity Error: {str(e)}\n")
                print(f" - Axis {axis} failed: Check if phase is percolating.")

        # --- Percolation Thresholds ---
        f.write("\n# Percolation & Connectivity\n")
        for axis in range(3):
            p_thick = ps.metrics.percolating_porosity(binary, axis=axis)
            f.write(f"Percolating Porosity (Axis {axis}): {p_thick:.4f}\n")

        # --- Surface Area ---
        try:
            mesh = ps.tools.mesh_region(region=binary)
            sa = ps.metrics.mesh_surface_area(mesh) * (VOXEL_SIZE**2)
            f.write(f"\nTotal Surface Area (m^2): {sa:.4e}\n")
        except:
            f.write("\nSurface Area: Calculation Failed\n")

    print(f">>> Finished {base_name}. Results saved to {report_path}")

# -----------------------------------------------------------------------------
# 3. EXECUTION
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    for file in IMAGE_FILES:
        if os.path.exists(file):
            run_comprehensive_analysis(file)