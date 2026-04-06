import openpnm as op
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os

op.visualization.set_mpl_style()

# Set global font sizes for plots
plt.rcParams.update({
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 12
})

np.random.seed(0)

# =============================================================================
# 1. NETWORK IMPORT & GEOMETRY
# =============================================================================
network_file = "image_extracted_network.csv"
base = network_file.replace("_extracted_network.csv", "")

print(f"Loading network: {network_file}...")
pn = op.io.network_from_csv(network_file)

# Add necessary geometric models for flux and reaction area
pn.add_model(propname='throat.cross_sectional_area', model=op.models.geometry.throat_cross_sectional_area.cuboid)
pn.add_model(propname='pore.area', model=op.models.geometry.pore_surface_area.sphere)
pn.regenerate_models()

# Define physical dimensions and boundaries
coords = pn['pore.coords']
x_coords, y_coords, z_coords = coords[:, 0], coords[:, 1], coords[:, 2]

# Thresholds for identifying boundary faces (10% margins)
x_min, x_max = x_coords.min(), x_coords.max()
xl_thresh = x_min + 0.1 * (x_max - x_min)
xr_thresh = x_max - 0.1 * (x_max - x_min)

z_min, z_max = z_coords.min(), z_coords.max()
z_threshold = z_min + 0.4 * (z_max - z_min) # Electrodes only in upper 60%

# Assign Electrodes
left_pores = pn.pores('all')[x_coords <= xl_thresh]
right_pores = pn.pores('all')[x_coords >= xr_thresh]

# Intersect Left/Right faces with the Z-height requirement, excluding the very top
cathode_interface = np.setdiff1d(left_pores[z_coords[left_pores] >= z_threshold], pn.pores('top'))
anode_interface   = np.setdiff1d(right_pores[z_coords[right_pores] >= z_threshold], pn.pores('top'))

pn.set_label('cathodeInterface', pores=cathode_interface)
pn.set_label('anodeInterface', pores=anode_interface)
pn.set_label('electrodePores', pores=np.hstack([cathode_interface, anode_interface]))

# =============================================================================
# 2. ELECTROLYTE PROPERTIES & PHASES
# =============================================================================
# Exact Electrolyte Composition (27 wt% KOH)
density_electrolyte = 1260  # kg/m^3
MOH, MK, MH2O = 17.008e-3, 39.0983e-3, 18.01528e-3 # kg/mol
MKOH = 56.1056e-3 

YKOH = 0.27
YH2O = 1 - YKOH
YK = YKOH / (1 + (MOH / MK))
YOH = YKOH - YK

# Molar Concentrations [mol/m^3]
Conc_h2o = YH2O * density_electrolyte / MH2O
Conc_oh = YOH * density_electrolyte / MOH
print(f"Calculated Background Concentrations -> H2O: {Conc_h2o:.1f} | OH-: {Conc_oh:.1f} mol/m^3")

# Initialize Phases
h2o = op.phase.Water(network=pn, name='water')
oh  = op.phase.Water(network=pn, name='hydroxide')  

h2o['pore.diffusivity'] = 2e-9
oh['pore.diffusivity']  = 2e-9

for phase in [h2o, oh]:
    phase.add_model_collection(op.models.collections.physics.basic)
    phase.regenerate_models()
    phase.add_model(propname='throat.ad_dif_conductance',
                    model=op.models.physics.ad_dif_conductance.ad_dif,
                    s_scheme='powerlaw')

# =============================================================================
# 3. BACKGROUND FLOW FIELD (STOKES)
# =============================================================================
L = op.topotools.get_domain_length(pn, inlets=pn.pores('bottom'), outlets=pn.pores('top'))
dP = h2o['pore.density'][0] * 9.81 * L  

sf = op.algorithms.StokesFlow(network=pn, phase=h2o)
sf.set_value_BC(pores=pn.pores('bottom'), values=101325 + dP)
sf.set_value_BC(pores=pn.pores('top'), values=101325, mode='overwrite') 
sf.run()

h2o['pore.pressure'] = sf['pore.pressure']
oh['pore.pressure']  = sf['pore.pressure'] 

# =============================================================================
# 4. BUTLER-VOLMER KINETICS SETUP
# =============================================================================
R_gas, T_temp, F = 8.314, 298.15, 96485.33
alpha_c, alpha_a = 0.5, 0.5
i0_cath, i0_anod = 10.0, 0.1

cath = pn.pores('cathodeInterface')
anod = pn.pores('anodeInterface')

# Symbolic Sinks (Self-Consumption)
for phase, k_prop in zip([h2o, oh], ['pore.k_cath', 'pore.k_anod']):
    phase.add_model(propname='pore.bv_sink', model=op.models.physics.source_terms.general_symbolic,
                    eqn='-1.0 * k * x', k=k_prop, x='pore.concentration', regen_mode='deferred')

# Linear Sources (Cross-Generation)
for phase in [h2o, oh]:
    phase['pore.A1'], phase['pore.A2'] = 0.0, 0.0
    phase.add_model(propname='pore.cross_source', model=op.models.physics.source_terms.linear,
                    A1='pore.A1', A2='pore.A2', X='pore.concentration', regen_mode='deferred')

# Assign Algorithms
ad_h2o = op.algorithms.AdvectionDiffusion(network=pn, phase=h2o)
ad_h2o.settings._update({'quantity': 'pore.concentration', 'conductance': 'throat.ad_dif_conductance'})
ad_h2o.set_value_BC(pores=pn.pores('bottom'), values=Conc_h2o)
ad_h2o.set_outflow_BC(pores=pn.pores('top'))

ad_oh = op.algorithms.AdvectionDiffusion(network=pn, phase=oh)
ad_oh.settings._update({'quantity': 'pore.concentration', 'conductance': 'throat.ad_dif_conductance'})
ad_oh.set_value_BC(pores=pn.pores('bottom'), values=Conc_oh)
ad_oh.set_outflow_BC(pores=pn.pores('top'))

# Map sinks and sources to the correct physical electrodes
ad_h2o.set_source(pores=cath, propname='pore.bv_sink')
ad_h2o.set_source(pores=anod, propname='pore.cross_source')

ad_oh.set_source(pores=anod, propname='pore.bv_sink')
ad_oh.set_source(pores=cath, propname='pore.cross_source')

# =============================================================================
# 5. IV CURVE VOLTAGE SWEEP
# =============================================================================
voltages = []
currents_anode = []  
currents_cathode = []  

E_rev = 1.23  
V_sweep = np.linspace(1.0, 4.0, 30)

print("\n--- Starting IV Curve Sweep ---")

for V_cell in V_sweep:
    total_eta = V_cell - E_rev
    
    if total_eta <= 0:
        voltages.append(V_cell)
        currents_anode.append(0.0)
        currents_cathode.append(0.0)
        print(f"V_cell: {V_cell:.2f} V -> Under E_rev. Current: 0.00 A/m^2")
        continue

    # Overpotentials
    eta_cath = -(total_eta / 2.0)
    eta_anod = (total_eta / 2.0)
    
    # Update Kinetics
    pn['pore.k_cath'] = (i0_cath * pn['pore.area']) / (F * Conc_h2o) * np.exp((-alpha_c * F * eta_cath) / (R_gas * T_temp))
    pn['pore.k_anod'] = (i0_anod * pn['pore.area']) / (F * Conc_oh) * np.exp((alpha_a * F * eta_anod) / (R_gas * T_temp))

    h2o.regenerate_models('pore.bv_sink')
    oh.regenerate_models('pore.bv_sink')

    # Iterative solver loop
    for iteration in range(25):
        current_h2o = h2o['pore.concentration']
        current_oh  = oh['pore.concentration']

        # Dynamic cross-generation
        oh['pore.A2'][cath]  = 1.0 * pn['pore.k_cath'][cath] * current_h2o[cath]
        h2o['pore.A2'][anod] = 0.5 * pn['pore.k_anod'][anod] * current_oh[anod]

        h2o.regenerate_models('pore.cross_source')
        ad_h2o.run()
        # Clip to prevent numerical divergence into negative concentrations
        h2o['pore.concentration'] = np.clip(ad_h2o['pore.concentration'], 1e-6, np.inf)

        oh.regenerate_models('pore.cross_source')
        ad_oh.run()
        oh['pore.concentration'] = np.clip(ad_oh['pore.concentration'], 1e-6, np.inf)

    # Extract Currents
    rate_anod = ad_oh.rate(pores=anod, mode='single')
    I_anode = np.sum(np.abs(rate_anod)) * 1.0 * F / pn['pore.area'][anod].sum()

    rate_cath = ad_h2o.rate(pores=cath, mode='single')
    I_cathode = np.sum(np.abs(rate_cath)) * 1.0 * F / pn['pore.area'][cath].sum()  

    voltages.append(V_cell)
    currents_anode.append(I_anode)
    currents_cathode.append(I_cathode)
    
    print(f"V_cell: {V_cell:.2f} V -> I_anode: {I_anode:.4e} A/m^2 | H2O_min: {h2o['pore.concentration'].min():.1f} | OH_max: {oh['pore.concentration'].max():.1f}")

# =============================================================================
# 6. EXPORT AND VISUALIZATION
# =============================================================================
# Convert to A/cm^2 for standard plotting
I_anode_cm2 = [c / 10000 for c in currents_anode]
I_cathode_cm2 = [c / 10000 for c in currents_cathode]

# --- IV Curve Plot ---
plt.figure(figsize=(7, 5))
plt.plot(I_anode_cm2, voltages, 'b-o', label='Anode (OH- limited)', linewidth=2, markersize=5)
plt.plot(I_cathode_cm2, voltages, 'r-s', label='Cathode (H2O limited)', linewidth=2, markersize=5)
plt.xlabel('Current Density [A/cm$^2$]')
plt.ylabel('Total Cell Voltage [V]')
plt.title('Polarization Curve')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(f'{base}_IV_Curve.png', dpi=300)

# --- Save Data ---
df_iv = pd.DataFrame({
    'Voltage_V': voltages,
    'Current_Anode_Am2': currents_anode,
    'Current_Cathode_Am2': currents_cathode
})
df_iv.to_csv(f'{base}_IV_Data.csv', index=False)

# --- 3D Concentration Plots ---
for phase_name, conc_data, cmap in [('H2O', h2o['pore.concentration'], 'viridis'), 
                                    ('OH', oh['pore.concentration'], 'plasma')]:
    fig, ax = plt.subplots(subplot_kw={'projection': '3d'}, figsize=(6, 6))
    fig.subplots_adjust(left=0, right=0.85, bottom=0, top=1)
    
    sc = op.visualization.plot_coordinates(pn, c=conc_data, cmap=cmap, ax=ax)
    ax.set_axis_off()
    ax.margins(0)
    ax.dist = 7 
    plt.colorbar(sc, ax=ax, label=f'Pore Concentration {phase_name} [mol/m$^3$]', shrink=0.6, pad=0.0)
    plt.savefig(f'{base}_Concentration_{phase_name}.png', dpi=300, bbox_inches='tight', pad_inches=0)

# Export for Paraview
pn['pore.H2O_conc'] = h2o['pore.concentration']
pn['pore.OH_conc']  = oh['pore.concentration']
op.io.project_to_vtk(project=pn.project, filename=f'{base}_ButlerVolmer_Final')

print("\nAll simulations complete. Data, Plots, and VTK exported successfully.")
# plt.show() # Uncomment to show all plots interactively