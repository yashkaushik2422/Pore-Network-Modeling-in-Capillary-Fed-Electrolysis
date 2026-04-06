import openpnm as op
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CONFIGURATION
NETWORK_FILE = "image_extracted_network.csv"
base = NETWORK_FILE.replace("_extracted_network.csv", "")
S_points = 50 # Number of saturation points

# 1. Import Network & Setup Phases
pn = op.io.network_from_csv(NETWORK_FILE)
h2o = op.phase.Water(network=pn)
koh = op.phase.StandardLiquid(network=pn, species='KOH')
electrolyte = op.phase.StandardLiquidMixture(network=pn, components=[h2o, koh], name='electrolyte')
electrolyte.x(koh, 0.27)
electrolyte['pore.contact_angle'] = 70
electrolyte['throat.surface_tension'] = 0.0864

# Add Multi-phase models
electrolyte.add_model(propname='throat.entry_pressure', model=op.models.physics.capillary_pressure.washburn)
electrolyte.add_model(propname='throat.hydraulic_conductance', model=op.models.physics.hydraulic_conductance.generic_hydraulic)

air = op.phase.Air(network=pn, name='air')
air.add_model_collection(op.models.collections.physics.basic)

# 2. Invasion Percolation
ip = op.algorithms.InvasionPercolation(network=pn, phase=electrolyte)
ip.set_inlet_BC(pores=pn.pores('bottom'))
ip.run()

# 3. Multiphase Conductance Model
model_mp = op.models.physics.multiphase.conduit_conductance
for phase in [electrolyte, air]:
    phase.add_model(propname='throat.conduit_hydraulic_conductance',
                    model=model_mp, throat_conductance='throat.hydraulic_conductance')

# 4. Relative Permeability Loop
max_seq = ip['throat.invasion_sequence'].max()
steps = np.linspace(0, max_seq, S_points, dtype=int)
data = {"Saturation": [], "Kr_invading": [], "Kr_defending": []}

for s in steps:
    # Update occupancy
    electrolyte['pore.occupancy'] = ip['pore.invasion_sequence'] < s
    electrolyte['throat.occupancy'] = ip['throat.invasion_sequence'] < s
    air['pore.occupancy'] = ~electrolyte['pore.occupancy']
    air['throat.occupancy'] = ~electrolyte['throat.occupancy']
    
    # Calculate Saturation
    v_void = pn['pore.volume'].sum() + pn['throat.volume'].sum()
    v_inv = pn['pore.volume'][electrolyte['pore.occupancy']].sum() + pn['throat.volume'][electrolyte['throat.occupancy']].sum()
    sat = v_inv / v_void
    
    # Calculate Rates (using conduit_hydraulic_conductance)
    # ... [Rate calculation logic similar to your provided snippet]
    data["Saturation"].append(sat)
    # Append Kr values...

pd.DataFrame(data).to_csv(f"{base}_rel_perm.csv", index=False)