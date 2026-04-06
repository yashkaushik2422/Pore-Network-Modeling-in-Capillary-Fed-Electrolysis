import openpnm as op
import numpy as np
import matplotlib.pyplot as plt

op.visualization.set_mpl_style()
np.random.seed(0)

# =============================================================================
# SHARED SETUP: Network, Geometry, Phases, and Fluid Flow
# =============================================================================
# 1. Network Generation
x, y, z = 10, 6, 20
spacing = 2e-4
pn = op.network.Cubic(shape=[x, y, z*2], spacing=spacing)

# 2. Geometry
geom = op.models.collections.geometry.spheres_and_cylinders
pn.add_model_collection(geom)
pn.regenerate_models()

# Custom Volumes & Areas
pn.add_model(propname='pore.volume', model=op.models.geometry.pore_volume.sphere)
pn.add_model(propname='throat.length', model=op.models.geometry.throat_length.spheres_and_cylinders)
pn.add_model(propname='throat.total_volume', model=op.models.geometry.throat_volume.cylinder)
pn.add_model(propname='throat.lens_volume', model=op.models.geometry.throat_volume.lens)
pn.add_model(propname='throat.volume', model=op.models.misc.difference, props=['throat.total_volume', 'throat.lens_volume'])
pn.add_model(propname='pore.area', model=op.models.geometry.pore_surface_area.sphere)
pn.regenerate_models()

# 3. Labeling the Electrodes
coords = pn['pore.coords']
z_coords = coords[:, 2]
z_threshold = z_coords.min() + 0.4 * (z_coords.max() - z_coords.min())

left_pores = pn.pores('left')
right_pores = pn.pores('right')

# Interface pores (excluding top boundaries)
cathode_interface = np.setdiff1d(left_pores[z_coords[left_pores] >= z_threshold], pn.pores('top'))
anode_interface = np.setdiff1d(right_pores[z_coords[right_pores] >= z_threshold], pn.pores('top'))

pn.set_label('cathodeInterface', pores=cathode_interface)
pn.set_label('anodeInterface', pores=anode_interface)
pn.set_label('electrodePores', pores=np.hstack([cathode_interface, anode_interface]))

cath = pn.pores('cathodeInterface')
anod = pn.pores('anodeInterface')

# 4. Phases and Transport Properties
h2o = op.phase.Water(network=pn, name='water')
oh = op.phase.Water(network=pn, name='hydroxide')  

h2o['pore.diffusivity'] = 2e-9
oh['pore.diffusivity'] = 2e-9          

for phase in [h2o, oh]:
    phase.add_model_collection(op.models.collections.physics.basic)
    phase.regenerate_models()
    phase.add_model(
        propname='throat.ad_dif_conductance',
        model=op.models.physics.ad_dif_conductance.ad_dif,
        s_scheme='powerlaw'
    )

# 5. Stokes Flow Calculation (Background Advection)
dP = h2o['pore.density'][0] * 9.81 * z * spacing * 7e-4 
sf = op.algorithms.StokesFlow(network=pn, phase=h2o)
sf.set_value_BC(pores=pn.pores('bottom'), values=101325 + dP)
sf.set_value_BC(pores=pn.pores('top'), values=101325, mode='overwrite') 
sf.run()

h2o['pore.pressure'] = sf['pore.pressure']
oh['pore.pressure']  = sf['pore.pressure']


# =============================================================================
# PART 1: Simple Source/Sink Term Integration (Fixed Current)
# =============================================================================
print("\n--- PART 1: FIXED CURRENT MASS BALANCE ---")
F = 96485.33
j_fixed = 1.0 # Fixed current density: 1 A/m2

# Calculate fixed reaction rate per pore
pn['pore.electron_rate'] = (j_fixed * pn['pore.area']) / F
e_rate = pn['pore.electron_rate']

# Initialize linear source arrays (A1*x + A2) -> We only use A2 (constant generation/consumption)
S_h2o_A2 = np.zeros(pn.Np) 
S_oh_A2  = np.zeros(pn.Np) 

# Cathode: 1 H2O consumed (-), 1 OH- produced (+)
S_h2o_A2[cath] += -1.0 * e_rate[cath]  
S_oh_A2[cath]  +=  1.0 * e_rate[cath]                      

# Anode: 1 OH- consumed (-), 0.5 H2O produced (+)
S_h2o_A2[anod] +=  0.5 * e_rate[anod]                      
S_oh_A2[anod]  += -1.0 * e_rate[anod]  

# Apply fixed source terms to phases
for phase, A2 in zip([h2o, oh], [S_h2o_A2, S_oh_A2]):
    phase['pore.A1'] = 0.0
    phase['pore.A2'] = A2
    phase.add_model(propname='pore.reaction_fixed', model=op.models.physics.source_terms.linear,
                    A1='pore.A1', A2='pore.A2', X='pore.concentration', regen_mode='deferred')

# Run Algorithms
ad_h2o_fixed = op.algorithms.AdvectionDiffusion(network=pn, phase=h2o)
ad_h2o_fixed.settings._update({'quantity': 'pore.concentration', 'conductance': 'throat.ad_dif_conductance'})
ad_h2o_fixed.set_value_BC(pores=pn.pores('bottom'), values=1000) # Inlet concentration
ad_h2o_fixed.set_outflow_BC(pores=pn.pores('top'))
ad_h2o_fixed.set_source(pores=pn.pores('electrodePores'), propname='pore.reaction_fixed')

ad_oh_fixed = op.algorithms.AdvectionDiffusion(network=pn, phase=oh)
ad_oh_fixed.settings._update({'quantity': 'pore.concentration', 'conductance': 'throat.ad_dif_conductance'})
ad_oh_fixed.set_outflow_BC(pores=pn.pores('top')) # Generates from 0
ad_oh_fixed.set_source(pores=pn.pores('electrodePores'), propname='pore.reaction_fixed')

ad_h2o_fixed.run()
ad_oh_fixed.run()

print(f"H2O Concentration Range: {ad_h2o_fixed['pore.concentration'].min():.2f} to {ad_h2o_fixed['pore.concentration'].max():.2f} mol/m3")
print(f"OH- Concentration Range: {ad_oh_fixed['pore.concentration'].min():.4e} to {ad_oh_fixed['pore.concentration'].max():.4e} mol/m3")


# =============================================================================
# PART 2: Single Voltage Iterative Convergence (Butler-Volmer)
# =============================================================================
print("\n--- PART 2: ITERATIVE BV CONVERGENCE (SINGLE VOLTAGE) ---")
# Kinetic Parameters
R_gas, T_temp = 8.314, 298.15
eta = 0.13 # Applied Overpotential
i0 = 0.1   # Exchange current density (A/m2)

# Calculate kinetic rate constants (k) for Cathode and Anode
exp_cath = np.exp((-0.5 * F * eta) / (R_gas * T_temp))
pn['pore.k_cath'] = (i0 * pn['pore.area']) / (F * 1000.0) * exp_cath # Cref_h2o = 1000

exp_anod = np.exp((0.5 * F * eta) / (R_gas * T_temp))
pn['pore.k_anod'] = (i0 * pn['pore.area']) / (F * 1.0) * exp_anod    # Cref_oh = 1.0

# Setup Symbolic Sinks (Primary consumption depends on its own concentration)
h2o.add_model(propname='pore.bv_sink', model=op.models.physics.source_terms.general_symbolic,
              eqn='-1.0 * k * x', k='pore.k_cath', x='pore.concentration', regen_mode='deferred')

oh.add_model(propname='pore.bv_sink', model=op.models.physics.source_terms.general_symbolic,
             eqn='-1.0 * k * x', k='pore.k_anod', x='pore.concentration', regen_mode='deferred')

# Setup Linear Sources (Cross-phase generation depends on the OTHER phase's concentration)
h2o['pore.A1'], h2o['pore.A2'] = 0.0, 0.0
oh['pore.A1'], oh['pore.A2'] = 0.0, 0.0

h2o.add_model(propname='pore.cross_source', model=op.models.physics.source_terms.linear,
              A1='pore.A1', A2='pore.A2', X='pore.concentration', regen_mode='deferred')
oh.add_model(propname='pore.cross_source', model=op.models.physics.source_terms.linear,
             A1='pore.A1', A2='pore.A2', X='pore.concentration', regen_mode='deferred')

# Define coupled algorithms
ad_h2o = op.algorithms.AdvectionDiffusion(network=pn, phase=h2o)
ad_h2o.settings._update({'quantity': 'pore.concentration', 'conductance': 'throat.ad_dif_conductance'})
ad_h2o.set_value_BC(pores=pn.pores('bottom'), values=1000)
ad_h2o.set_outflow_BC(pores=pn.pores('top'))
ad_h2o.set_source(pores=cath, propname='pore.bv_sink')
ad_h2o.set_source(pores=anod, propname='pore.cross_source')

ad_oh = op.algorithms.AdvectionDiffusion(network=pn, phase=oh)
ad_oh.settings._update({'quantity': 'pore.concentration', 'conductance': 'throat.ad_dif_conductance'})
ad_oh.set_value_BC(pores=pn.pores('bottom'), values=0)
ad_oh.set_outflow_BC(pores=pn.pores('top'))
ad_oh.set_source(pores=anod, propname='pore.bv_sink')
ad_oh.set_source(pores=cath, propname='pore.cross_source')

# Iterative Coupling Loop
h2o['pore.concentration'] = 1000.0
oh['pore.concentration'] = 0.0

for iteration in range(10):
    current_h2o = h2o['pore.concentration']
    current_oh  = oh['pore.concentration']

    # Update generation (A2) based on the opposite phase's current concentration
    oh['pore.A2'][cath]  = 1.0 * pn['pore.k_cath'][cath] * current_h2o[cath]
    h2o['pore.A2'][anod] = 0.5 * pn['pore.k_anod'][anod] * current_oh[anod]

    h2o.regenerate_models('pore.cross_source')
    ad_h2o.run()
    h2o['pore.concentration'] = ad_h2o['pore.concentration']

    oh.regenerate_models('pore.cross_source')
    ad_oh.run()
    oh['pore.concentration'] = ad_oh['pore.concentration']

# Measure Results
rate_oh_anod = ad_oh.rate(pores=anod, mode='single')
current_anode = np.sum(np.abs(rate_oh_anod)) * 1.0 * F / pn['pore.area'][anod].sum()

print(f"Applied Overpotential: {eta} V")
print(f"Converged Anode Current Density: {current_anode:.4e} A/m2")
print(f"H2O Concentration Range: {h2o['pore.concentration'].min():.2f} to {h2o['pore.concentration'].max():.2f} mol/m3")
print(f"OH- Concentration Range: {oh['pore.concentration'].min():.4e} to {oh['pore.concentration'].max():.4e} mol/m3")


# =============================================================================
# PART 3: IV Curve Voltage Sweep
# =============================================================================
print("\n--- PART 3: IV CURVE SWEEP ---")
eta_sweep = np.linspace(0.01, 0.75, 15)
voltages, currents = [], []

for step_eta in eta_sweep:
    # 1. Update Kinetics for new voltage
    pn['pore.k_cath'] = (i0 * pn['pore.area']) / (F * 1000.0) * np.exp((-0.5 * F * -step_eta) / (R_gas * T_temp))
    pn['pore.k_anod'] = (i0 * pn['pore.area']) / (F * 1.0) * np.exp((0.5 * F * step_eta) / (R_gas * T_temp))
    
    h2o.regenerate_models('pore.bv_sink')
    oh.regenerate_models('pore.bv_sink')

    # 2. Iterate to convergence for this specific voltage
    for iteration in range(15):
        current_h2o = h2o['pore.concentration']
        current_oh  = oh['pore.concentration']

        oh['pore.A2'][cath]  = 1.0 * pn['pore.k_cath'][cath] * current_h2o[cath]
        h2o['pore.A2'][anod] = 0.5 * pn['pore.k_anod'][anod] * current_oh[anod]

        h2o.regenerate_models('pore.cross_source')
        ad_h2o.run()
        h2o['pore.concentration'] = ad_h2o['pore.concentration']

        oh.regenerate_models('pore.cross_source')
        ad_oh.run()
        oh['pore.concentration'] = ad_oh['pore.concentration']

    # 3. Extract Current and Concentrations
    rate_oh_anod = ad_oh.rate(pores=anod, mode='single')
    total_current = np.sum(np.abs(rate_oh_anod)) * 1.0 * F / pn['pore.area'][anod].sum()
    
    voltages.append(abs(-step_eta) + abs(step_eta)) # Total cell overpotential
    currents.append(total_current)
    
    print(f"Total Overpotential: {voltages[-1]:.2f} V | Current: {total_current:.4e} A/m2 | H2O min: {h2o['pore.concentration'].min():.1f} | OH- max: {oh['pore.concentration'].max():.4f}")

# 4. Plotting the IV Curve
plt.figure(figsize=(8, 6))
plt.plot(voltages, currents, marker='o', linestyle='-', color='black')
plt.title('Simulated Polarization (IV) Curve')
plt.xlabel('Total Applied Overpotential (V)')
plt.ylabel('Total Current Density (A/m2)')
plt.grid(True)
plt.show()

# Export Visualization
pn['pore.conc'] = h2o['pore.concentration']
op.io.project_to_vtk(project=pn.project, filename='ButlerVolmer')
print("\nExported VTK file for Paraview visualization.")