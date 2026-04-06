import openpnm as op
import numpy as np
import matplotlib.pyplot as plt

op.visualization.set_mpl_style()
plt.rcParams.update({'axes.labelsize': 14, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12})
np.random.seed(0)

# =============================================================================
# 1. GLOBAL CONFIGURATION & PARAMETERS
# =============================================================================
# Network Geometry
SPACING = 2e-4
MEMBRANE_SHAPE = [10, 6, 20]
CATHODE_SHAPE  = [10, 6, 10]
ANODE_SHAPE    = [10, 6, 10]
FIXED_REACTION_PORES = 6

# Fluid & Transport Properties
INLET_PRESSURE = 101325 # Pa
INLET_CONC_H2O = 1000   # mol/m^3
CURRENT_DENSITY = 1.0   # A/m^2
F_CONST = 96485.0       # Faraday constant

# =============================================================================
# 2. NETWORK GENERATION & STITCHING
# =============================================================================
print("Generating and assembling MEA networks...")

# Helper function to generate a standard sub-network
def create_subnetwork(shape, name_prefix):
    net = op.network.Cubic(shape=shape, spacing=SPACING, name=f'{name_prefix}_net')
    net.add_model_collection(op.models.collections.geometry.spheres_and_cylinders)
    net.regenerate_models()
    
    # Custom Volumes
    net.add_model(propname='pore.volume', model=op.models.geometry.pore_volume.sphere)
    net.add_model(propname='throat.length', model=op.models.geometry.throat_length.spheres_and_cylinders)
    net.add_model(propname='throat.total_volume', model=op.models.geometry.throat_volume.cylinder)
    net.add_model(propname='throat.lens_volume', model=op.models.geometry.throat_volume.lens)
    net.add_model(propname='throat.volume', model=op.models.misc.difference, props=['throat.total_volume', 'throat.lens_volume'])
    net.regenerate_models()
    return net

# 2a. Create the three distinct regions
pn_mem = create_subnetwork(MEMBRANE_SHAPE, 'membrane')
pn_cat = create_subnetwork(CATHODE_SHAPE, 'cathode')
pn_ano = create_subnetwork(ANODE_SHAPE, 'anode')

# Tag cathode and anode specific boundary faces before stitching
pn_cat.set_label(label='cat_right', pores=pn_cat.pores('right'))
pn_ano.set_label(label='ano_left', pores=pn_ano.pores('left'))

# 2b. Shift Coordinates for Stitching
# Shift Cathode to the Left of the Membrane
pn_cat['pore.coords'][:, 0] -= (MEMBRANE_SHAPE[0] * SPACING) * 1.03
pn_cat['pore.coords'][:, 2] += (MEMBRANE_SHAPE[2] - CATHODE_SHAPE[2]) * SPACING

# Shift Anode to the Right of the Membrane
pn_ano['pore.coords'][:, 0] += (MEMBRANE_SHAPE[0] * SPACING) * 1.03
pn_ano['pore.coords'][:, 2] += (MEMBRANE_SHAPE[2] - ANODE_SHAPE[2]) * SPACING

# 2c. Stitch them together (pn_mem becomes the master network 'pn')
op.topotools.stitch(network=pn_mem, donor=pn_cat, P_network=pn_mem.pores('left'), P_donor=pn_cat.pores('cat_right'), method='nearest', label_stitches='stitch_cat')
op.topotools.stitch(network=pn_mem, donor=pn_ano, P_network=pn_mem.pores('right'), P_donor=pn_ano.pores('ano_left'), method='nearest', label_stitches='stitch_ano')

pn = pn_mem # Rename for simplicity

# 2d. Re-apply geometric models to the newly created stitched throats
pn.add_model(propname='throat.length', model=op.models.geometry.throat_length.spheres_and_cylinders, domain=['throat.stitch_cat', 'throat.stitch_ano'])
pn.add_model(propname='throat.total_volume', model=op.models.geometry.throat_volume.cylinder, domain=['throat.stitch_cat', 'throat.stitch_ano'])
pn.add_model(propname='throat.lens_volume', model=op.models.geometry.throat_volume.lens, domain=['throat.stitch_cat', 'throat.stitch_ano'])
pn.add_model(propname='throat.volume', model=op.models.misc.difference, props=['throat.total_volume', 'throat.lens_volume'], domain=['throat.stitch_cat', 'throat.stitch_ano'])
pn.regenerate_models()

pn['throat.volume'] = pn['throat.total_volume']
pn['pore.area'] = np.pi * (pn['pore.diameter'] / 2) ** 2    

# =============================================================================
# 3. REGION LABELING & REACTION SITES
# =============================================================================
x_coords = pn['pore.coords'][:, 0]

# Isolate Cathode
pn.set_label(label='cathode_bulk', pores=np.where(x_coords < 0.0001)[0])
cat_interface = pn.pores(['cathode_bulk', 'cat_right'], mode='xor')
pn.set_label(label='cathode_rxn_zone', pores=cat_interface)

# Isolate Anode
pn.set_label(label='anode_bulk', pores=np.where(x_coords > 0.0019)[0])
ano_interface = pn.pores(['anode_bulk', 'ano_left'], mode='xor')
pn.set_label(label='anode_rxn_zone', pores=ano_interface)

# Randomly select a few specific reaction pores within the interfaces
pn.set_label(label='rxn_sites_H2', pores=np.random.choice(pn.pores('cat_right'), size=FIXED_REACTION_PORES, replace=False))
pn.set_label(label='rxn_sites_O2', pores=np.random.choice(pn.pores('ano_left'), size=FIXED_REACTION_PORES, replace=False))

# Membrane is whatever isn't cathode or anode
pn.set_label('membrane', pores=pn.pores('all')[~(pn['pore.anode_bulk'] | pn['pore.cathode_bulk'])]) 

# =============================================================================
# 4. PHASES & BACKGROUND FLOW
# =============================================================================
# Phase Initialization
h2o = op.phase.Water(network=pn, name='water')
h2  = op.phase.StandardGas(network=pn, species='H2', name='hydrogen')
o2  = op.phase.StandardGas(network=pn, species='O2', name='oxygen')

# Transport Properties
h2o['pore.diffusivity'] = 2.3e-9 
h2['pore.diffusivity']  = 5.27e-9 
o2['pore.diffusivity']  = 2.1e-9 

h2['pore.contact_angle'], h2['throat.contact_angle'] = 110, 110
o2['pore.contact_angle'], o2['throat.contact_angle'] = 110, 110
h2['throat.surface_tension'], o2['throat.surface_tension'] = 0.076, 0.076

for phase in [h2o, h2, o2]:
    phase.add_model_collection(op.models.collections.physics.basic)
    phase.add_model(propname='throat.ad_dif_conductance', model=op.models.physics.ad_dif_conductance.ad_dif, s_scheme='powerlaw')
    phase.regenerate_models()

# Stokes Flow (Water moving upward)
L_domain = op.topotools.get_domain_length(pn, inlets=pn.pores('bottom'), outlets=pn.pores('top'))  
dP = h2o['pore.density'][0] * 9.81 * L_domain * 1e-4 # Scaled down to keep flow weak

sf = op.algorithms.StokesFlow(network=pn, phase=h2o)
sf.set_value_BC(pores=pn.pores('bottom'), values=INLET_PRESSURE + dP)
sf.set_value_BC(pores=pn.pores('cathode_bulk'), values=INLET_PRESSURE, mode='overwrite')
sf.set_value_BC(pores=pn.pores('anode_bulk'), values=INLET_PRESSURE, mode='overwrite')  
sf.run()

for phase in [h2o, h2, o2]:
    phase['pore.pressure'] = sf['pore.pressure']

# =============================================================================
# 5. REACTIVE TRANSPORT (FARADAY'S LAW KINETICS)
# =============================================================================
print("Running Reactive Transport Algorithms...")

# Shared Faraday parameters
for phase in [h2o, h2, o2]:
    phase['pore.i'] = CURRENT_DENSITY * pn['pore.area']
    phase['pore.n'] = 2.0
    phase['pore.F'] = F_CONST
    phase['pore.V'] = pn['pore.volume']

# --- A. WATER CONSUMPTION ---
h2o['pore.nu'] = -1.0
h2o.add_model(propname='pore.water_sink', model=op.models.physics.source_terms.general_symbolic,
              eqn='nu * i / (n * F)', nu='pore.nu', i='pore.i', n='pore.n', F='pore.F', x='pore.x', regen_mode='deferred')

ad_h2o = op.algorithms.AdvectionDiffusion(network=pn, phase=h2o)
ad_h2o.settings._update({'quantity': 'pore.x'})
ad_h2o.set_value_BC(pores=pn.pores('bottom'), values=INLET_CONC_H2O, mode='overwrite')
ad_h2o.set_source(pores=pn.pores(['rxn_sites_H2', 'cathode_bulk'], mode='xor'), propname='pore.water_sink')
ad_h2o.set_rate_BC(pores=pn.pores('right'), rates=0, mode='overwrite')
ad_h2o.set_outflow_BC(pores=pn.pores('anode_bulk'), mode='overwrite')
ad_h2o.run()
conc_h2o_map = ad_h2o['pore.x']

# --- B. HYDROGEN GENERATION ---
h2['pore.nu'] = 0.5
h2.add_model(propname='pore.hydrogen_source', model=op.models.physics.source_terms.general_symbolic,
             eqn='nu * i / (n * F)', nu='pore.nu', i='pore.i', n='pore.n', F='pore.F', x='pore.x', regen_mode='deferred')

ad_h2 = op.algorithms.AdvectionDiffusion(network=pn, phase=h2)
ad_h2.settings._update({'quantity': 'pore.x', 'conductance': 'throat.ad_dif_conductance'})
# Boundary Condition coupled to local water depletion
bc_h2_val = np.mean(INLET_CONC_H2O - conc_h2o_map[pn.pores('cathode_bulk')])
ad_h2.set_value_BC(pores=pn.pores('rxn_sites_H2'), values=bc_h2_val, mode='overwrite')
ad_h2.set_source(pores=pn.pores(['rxn_sites_H2', 'cathode_bulk'], mode='xor'), propname='pore.hydrogen_source')
ad_h2.set_value_BC(pores=pn.pores('bottom'), values=0, mode='overwrite')
ad_h2.run()
conc_h2_map = ad_h2['pore.x']

# --- C. OXYGEN GENERATION ---
o2['pore.nu'] = 0.5
o2.add_model(propname='pore.oxygen_source', model=op.models.physics.source_terms.general_symbolic,
             eqn='nu * i / (n * F)', nu='pore.nu', i='pore.i', n='pore.n', F='pore.F', x='pore.x', regen_mode='deferred')

ad_o2 = op.algorithms.AdvectionDiffusion(network=pn, phase=o2)
ad_o2.settings._update({'quantity': 'pore.x', 'conductance': 'throat.ad_dif_conductance'})
bc_o2_val = (np.mean(INLET_CONC_H2O - conc_h2o_map[pn.pores('cathode_bulk')])) / 2.0
ad_o2.set_value_BC(pores=pn.pores('rxn_sites_O2'), values=bc_o2_val, mode='overwrite')
ad_o2.set_source(pores=pn.pores(['anode_bulk', 'rxn_sites_O2'], mode='xor'), propname='pore.oxygen_source')
ad_o2.set_value_BC(pores=pn.pores('bottom'), values=0, mode='overwrite')
ad_o2.run()
conc_o2_map = ad_o2['pore.x']

# =============================================================================
# 6. POST-PROCESSING & VALIDATION
# =============================================================================
print("\n--- MASS BALANCE & KINETICS ---")
water_rate = ad_h2o.rate(pores=pn.pores(['rxn_sites_H2', 'cathode_bulk'], mode='xor')).sum()
hydrogen_rate = ad_h2.rate(pores=pn.pores(['rxn_sites_H2', 'cathode_bulk'], mode='xor')).sum()
oxygen_rate = ad_o2.rate(pores=pn.pores(['anode_bulk', 'rxn_sites_O2'], mode='xor')).sum()

print(f"Water consumption:  {water_rate:.4e} mol/s")
print(f"Hydrogen production: {hydrogen_rate:.4e} mol/s")
print(f"Oxygen production:   {oxygen_rate:.4e} mol/s")
print(f"H2 / O2 Ratio (Expected ~2.0): {hydrogen_rate / oxygen_rate:.2f}")

# Visualization (Uncomment to view)
# fig, ax = plt.subplots(1, 3, figsize=(15, 5))
# op.visualization.plot_coordinates(pn, c=conc_h2o_map, ax=ax[0]).set_title('H2O')
# op.visualization.plot_coordinates(pn, c=conc_h2_map, ax=ax[1]).set_title('H2')
# op.visualization.plot_coordinates(pn, c=conc_o2_map, ax=ax[2]).set_title('O2')
# plt.show()