import openpnm as op
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# 1. CONFIGURATION & NETWORK SETUP
# -----------------------------------------------------------------------------
NETWORK_FILE = "image_extracted_network.csv"
base = NETWORK_FILE.replace("_extracted_network.csv", "")
SAT_POINTS = 50  # Number of steps in the saturation curve

# Import the network extracted from your TIF
pn = op.io.network_from_csv(NETWORK_FILE)

# Standardize boundary labels and geometry names
pn['pore.diameter'] = pn['pore.equivalent_diameter']
pn['throat.diameter'] = pn['throat.equivalent_diameter']
inlet_pores = pn.pores('bottom')
outlet_pores = pn.pores('top')

# Get domain dimensions for flux calculations
A_domain = op.topotools.get_domain_area(pn, inlets=inlet_pores, outlets=outlet_pores)
L_domain = op.topotools.get_domain_length(pn, inlets=inlet_pores, outlets=outlet_pores)

# -----------------------------------------------------------------------------
# 2. PHASE & PHYSICS DEFINITION
# -----------------------------------------------------------------------------
# Define Electrolyte (KOH + Water Mixture)
h2o = op.phase.Water(network=pn)
koh = op.phase.StandardLiquid(network=pn, species='KOH')
electrolyte = op.phase.StandardLiquidMixture(network=pn, components=[h2o, koh], name='elec')
electrolyte.x(koh, 0.27)
electrolyte['pore.contact_angle'] = 70
electrolyte['throat.surface_tension'] = 0.0864

# Define Air
air = op.phase.Air(network=pn, name='air')

# Add Diffusion Models
# We use the generic_diffusive model which relies on the diffusive_size_factors
# created during the network extraction/modeling phase.
for phase in [electrolyte, air]:
    phase.add_model(propname='throat.diffusive_conductance',
                    model=op.models.physics.diffusive_conductance.generic_diffusive)
    
    # Multiphase model: This adjusts conductance based on phase occupancy (0 or 1)
    phase.add_model(propname='throat.conduit_diffusive_conductance',
                    model=op.models.physics.multiphase.conduit_conductance,
                    throat_conductance='throat.diffusive_conductance',
                    mode='medium')

# -----------------------------------------------------------------------------
# 3. SATURATION GENERATION (INVASION PERCOLATION)
# -----------------------------------------------------------------------------
ip = op.algorithms.InvasionPercolation(network=pn, phase=electrolyte)
ip.set_inlet_BC(pores=inlet_pores)
ip.run()

# -----------------------------------------------------------------------------
# 4. TRANSPORT SIMULATION LOOP
# -----------------------------------------------------------------------------
max_seq = ip['throat.invasion_sequence'].max()
steps = np.linspace(1, max_seq, SAT_POINTS, dtype=int)

results = {
    "Saturation": [],
    "RelDiff_Electrolyte": [],
    "RelDiff_Air": []
}

def calculate_rate(network, phase, conductance):
    phase.regenerate_models()
    fd = op.algorithms.FickianDiffusion(network=network, phase=phase)
    fd.settings['conductance'] = conductance
    fd.set_value_BC(pores=inlet_pores, values=1.0)
    fd.set_value_BC(pores=outlet_pores, values=0.0)
    fd.run()
    rate = np.abs(fd.rate(pores=inlet_pores, mode='group'))
    return rate

# Calculate Absolute Rates (at S=1 for each phase) to use as denominators
abs_rate_elec = calculate_rate(pn, electrolyte, 'throat.diffusive_conductance')
abs_rate_air = calculate_rate(pn, air, 'throat.diffusive_conductance')

print("Starting Relative Diffusivity Loop...")

for s in steps:
    # Update Occupancy based on invasion sequence
    electrolyte['pore.occupancy'] = ip['pore.invasion_sequence'] < s
    electrolyte['throat.occupancy'] = ip['throat.invasion_sequence'] < s
    air['pore.occupancy'] = ~electrolyte['pore.occupancy']
    air['throat.occupancy'] = ~electrolyte['throat.occupancy']
    
    # Calculate current Saturation
    v_total = pn['pore.volume'].sum() + pn['throat.volume'].sum()
    v_inv = pn['pore.volume'][electrolyte['pore.occupancy']].sum() + \
            pn['throat.volume'][electrolyte['throat.occupancy']].sum()
    sat = v_inv / v_total
    
    # Calculate Effective Rates (using conduit_diffusive_conductance)
    eff_rate_elec = calculate_rate(pn, electrolyte, 'throat.conduit_diffusive_conductance')
    eff_rate_air = calculate_rate(pn, air, 'throat.conduit_diffusive_conductance')
    
    results["Saturation"].append(sat)
    results["RelDiff_Electrolyte"].append(float(eff_rate_elec / abs_rate_elec))
    results["RelDiff_Air"].append(float(eff_rate_air / abs_rate_air))

# -----------------------------------------------------------------------------
# 5. EXPORT AND PLOTTING
# -----------------------------------------------------------------------------
df = pd.DataFrame(results)
output_csv = f"{base}_relative_diffusivity.csv"

with open(output_csv, "w") as f:
    f.write(f"# Invading: Electrolyte (D_bulk={electrolyte['pore.diffusivity'][0]:.4e})\n")
    f.write(f"# Defending: Air (D_bulk={air['pore.diffusivity'][0]:.4e})\n")
    df.to_csv(f, index=False)

plt.figure(figsize=(6, 5))
plt.plot(df["Saturation"], df["RelDiff_Electrolyte"], 'o-', label='D_rel (Electrolyte)')
plt.plot(df["Saturation"], df["RelDiff_Air"], 's-', label='D_rel (Air)')
plt.xlabel("Electrolyte Saturation")
plt.ylabel("Relative Diffusivity")
plt.title("Relative Diffusivity vs. Saturation")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig(f"{base}_RelDiff_Curve.png", dpi=300)
print(f"Analysis complete. Results saved to {output_csv}")