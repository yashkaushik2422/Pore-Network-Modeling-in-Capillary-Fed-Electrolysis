import openpnm as op
import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# 1. CONFIGURATION
# -----------------------------------------------------------------------------
NETWORK_FILE = "images_orig_sample1_extracted_network.csv"
base = NETWORK_FILE.replace("_extracted_network.csv", "")

# Import the network
pn = op.io.network_from_csv(NETWORK_FILE)

# Ensure required geometric properties are present
pn['pore.diameter'] = pn['pore.equivalent_diameter']
pn['throat.diameter'] = pn['throat.equivalent_diameter']

# -----------------------------------------------------------------------------
# 2. PHASE & PHYSICS SETUP
# -----------------------------------------------------------------------------
# We use Air as the carrier gas for the diffusion simulation
air = op.phase.Air(network=pn, name='air')

# Add the diffusive conductance model
# This uses the diffusive_size_factors (calculated during extraction) and 
# the bulk diffusivity of Air to determine how easily molecules move.
air.add_model(propname='throat.diffusive_conductance',
              model=op.models.physics.diffusive_conductance.generic_diffusive)

# -----------------------------------------------------------------------------
# 3. DIRECTIONAL SIMULATION LOOP
# -----------------------------------------------------------------------------
# Calculate global porosity (Required for the Tortuosity formula: tau = eps * D_abs / D_eff)
V_void = pn['pore.volume'].sum() + pn['throat.volume'].sum()
# Note: Use your domain bulk volume if available, otherwise sum of volumes
# For this script, we calculate porosity based on the network's internal volume.
porosity = V_void / (op.topotools.get_domain_area(pn, inlets=pn.pores('left'), outlets=pn.pores('right')) * op.topotools.get_domain_length(pn, inlets=pn.pores('left'), outlets=pn.pores('right')))

results = {"Direction": [], "D_eff": [], "Tortuosity": []}
directions = [
    ('left', 'right', 'X'),
    ('front', 'back', 'Y'),
    ('bottom', 'top', 'Z')
]

print(f"Calculating Directional Tortuosity for {base}...")

for inlet_label, outlet_label, dim in directions:
    inlets = pn.pores(inlet_label)
    outlets = pn.pores(outlet_label)
    
    # Get domain dimensions
    A = op.topotools.get_domain_area(pn, inlets=inlets, outlets=outlets)
    L = op.topotools.get_domain_length(pn, inlets=inlets, outlets=outlets)
    
    # Setup Fickian Diffusion algorithm
    fd = op.algorithms.FickianDiffusion(network=pn, phase=air)
    C_in, C_out = [1.0, 0.0]
    fd.set_value_BC(pores=inlets, values=C_in)
    fd.set_value_BC(pores=outlets, values=C_out)
    fd.run()
    
    # Calculate Molar Flow Rate [mol/s]
    rate = fd.rate(pores=inlets)[0]
    
    # Calculate Effective Diffusivity (D_eff)
    # Fick's Law: Rate = D_eff * A * (dC/dL)
    D_eff = (rate * L) / (A * (C_in - C_out))
    
    # Calculate Tortuosity (tau)
    # Formula: tau = (Porosity * D_bulk) / D_eff
    D_bulk = air['pore.diffusivity'][0]
    tau = (porosity * D_bulk) / D_eff
    
    results["Direction"].append(dim)
    results["D_eff"].append(D_eff)
    results["Tortuosity"].append(tau)
    
    print(f" - {dim}-axis: D_eff = {D_eff:.4e}, Tau = {tau:.4f}")

# -----------------------------------------------------------------------------
# 4. EXPORT RESULTS
# -----------------------------------------------------------------------------
df = pd.DataFrame(results)
output_file = f"{base}_diffusion_tortuosity.csv"
df.to_csv(output_file, index=False)

print(f"\nAverage Tortuosity: {df['Tortuosity'].mean():.4f}")
print(f"Results saved to {output_file}")