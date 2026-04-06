import openpnm as op
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. CONFIGURATION
# -----------------------------------------------------------------------------
# TOGGLE THIS: True to generate artificial Voronoi, False to load from CSV
USE_ARTIFICIAL_NETWORK = True

# If False, specify the CSV file here:
NETWORK_FILE = "images_orig_sample2_extracted_network.csv"

# Output base name
base_name = "Artificial_PTL" if USE_ARTIFICIAL_NETWORK else NETWORK_FILE.replace("_extracted_network.csv", "")

# -----------------------------------------------------------------------------
# 2. NETWORK GENERATION OR IMPORT
# -----------------------------------------------------------------------------
def generate_ptl_network(shape=[1e-3, 2e-3, 2e-3], points=1500, seed=0):
    """Generates an artificial Voronoi-Delaunay PTL network."""
    np.random.seed(seed)
    ptl = op.network.DelaunayVoronoiDual(shape=shape, points=points)
    op.topotools.label_faces(network=ptl, tol=0.0, label='surface')
    
    # Trim throats and isolated pores for realistic connectivity
    drop = np.random.randint(0, ptl.Nt, int(ptl.Nt * 0.25))
    op.topotools.trim(network=ptl, throats=drop)
    isolated = op.models.network.isolated_pores(ptl)
    op.topotools.trim(network=ptl, pores=isolated)
    
    # Apply geometry and sizing (Weibull distributions)
    ptl.add_model_collection(op.models.collections.geometry.cubes_and_cuboids)
    ptl.add_model(propname='pore.diameter', model=op.models.geometry.pore_size.weibull,
                  shape=2.1, scale=10.3e-6, loc=0)
    
    ptl.models['pore.seed']['num_range'] = [0.0, 0.99]
    ptl.add_model(propname='throat.seed', model=op.models.misc.from_neighbor_pores, prop='pore.seed', mode='min')
    ptl.add_model(propname='throat.diameter', model=op.models.geometry.throat_size.weibull,
                  shape=1.1, scale=3e-6, loc=0, seeds='throat.seed')
    ptl.regenerate_models()
    
    # Apply physical volumes
    ptl.add_model(propname='pore.volume', model=op.models.geometry.pore_volume.cube)
    ptl.add_model(propname='throat.length', model=op.models.geometry.throat_length.cubes_and_cuboids)
    ptl.add_model(propname='throat.volume', model=op.models.geometry.throat_volume.cuboid)
    ptl.regenerate_models()
    
    return ptl

# Load or Generate
if USE_ARTIFICIAL_NETWORK:
    print("Generating Artificial Voronoi Network...")
    pn = generate_ptl_network()
else:
    print(f"Loading Extracted Network from {NETWORK_FILE}...")
    pn = op.io.network_from_csv(NETWORK_FILE)
    # Standardize names for imported networks
    pn['pore.diameter'] = pn['pore.equivalent_diameter']
    pn['throat.diameter'] = pn['throat.equivalent_diameter']

inlet_pores = pn.pores('bottom')

# -----------------------------------------------------------------------------
# 3. PHASE & PHYSICS SETUP
# -----------------------------------------------------------------------------
# Define the invading phase (Electrolyte)
h2o = op.phase.Water(network=pn)
koh = op.phase.StandardLiquid(network=pn, species='KOH')
invading_phase = op.phase.StandardLiquidMixture(network=pn, components=[h2o, koh], name='electrolyte')
invading_phase.x(koh, 0.27)

# Capillary Pressure Parameters
invading_phase['pore.contact_angle'] = 70.0
invading_phase['throat.contact_angle'] = 70.0
invading_phase['throat.surface_tension'] = 0.0864  # N/m

# Add Washburn Capillary Pressure Model
# Note: Negative surface tension ensures pressure is positive for visualization
f_washburn = op.models.physics.capillary_pressure.washburn
invading_phase.add_model(propname='throat.entry_pressure',
                         model=f_washburn,
                         surface_tension=-1 * invading_phase['throat.surface_tension'],
                         contact_angle=invading_phase['throat.contact_angle'],
                         diameter='throat.diameter')

# -----------------------------------------------------------------------------
# 4. INVASION PERCOLATION (DRAINAGE)
# -----------------------------------------------------------------------------
print("Running Invasion Percolation...")
ip = op.algorithms.InvasionPercolation(network=pn, phase=invading_phase)
ip.set_inlet_BC(pores=inlet_pores)
ip.run()

# Extract the Capillary Pressure Curve data
pc_data = ip.pc_curve()

# Downsample the data for a cleaner CSV and Plot (e.g., taking every 200th point)
# This prevents CSVs with 50,000+ rows if the network is massive
step = max(1, len(pc_data.pc) // 200)
pc_ds = pc_data.pc[::step]
snwp_ds = pc_data.snwp[::step]

# Ensure the absolute final point (maximum saturation/pressure) is included
if pc_ds[-1] != pc_data.pc[-1]:
    pc_ds = np.append(pc_ds, pc_data.pc[-1])
    snwp_ds = np.append(snwp_ds, pc_data.snwp[-1])

# -----------------------------------------------------------------------------
# 5. EXPORT AND PLOTTING
# -----------------------------------------------------------------------------
# Save to CSV
csv_output_path = f"{base_name}_Pc_S_Curve.csv"
df_drainage = pd.DataFrame({
    'Capillary_Pressure_Pa': pc_ds,
    'Invading_Phase_Saturation': snwp_ds
})
df_drainage.to_csv(csv_output_path, index=False)
print(f"Drainage data saved to {csv_output_path}")

# Plotting
plt.figure(figsize=(7, 5))
plt.plot(snwp_ds, pc_ds, 'b-', linewidth=2, label='Drainage Curve')
plt.xlabel('Invading Phase Saturation ($S_{nwp}$)')
plt.ylabel('Capillary Pressure [Pa]')
plt.title('Capillary Pressure vs. Saturation')
plt.grid(True, alpha=0.4)
plt.legend()

# Save Plot
plot_output_path = f"{base_name}_Pc_S_Curve.png"
plt.savefig(plot_output_path, dpi=300, bbox_inches='tight')
print(f"Plot saved to {plot_output_path}")

# Optional: Show plot if running interactively
# plt.show()