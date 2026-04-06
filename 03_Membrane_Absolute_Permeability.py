import openpnm as op
import numpy as np
import pandas as pd

# CONFIGURATION
NETWORK_FILE = "image_extracted_network.csv"
base = NETWORK_FILE.replace("_extracted_network.csv", "")

# 1. Import Network
pn = op.io.network_from_csv(NETWORK_FILE)
# Standardize names
pn['pore.diameter'] = pn['pore.equivalent_diameter']
pn['throat.diameter'] = pn['throat.equivalent_diameter']

# 2. Define Phase (Water for Permeability)
water = op.phase.Water(network=pn, name='water')
water.add_model_collection(op.models.collections.physics.basic)
water.regenerate_models()

# 3. Calculate Permeability (Directional)
results = {"Direction": [], "Permeability_mD": [], "Tortuosity": []}
directions = [('left', 'right', 'x'), ('front', 'back', 'y'), ('bottom', 'top', 'z')]

for inlet, outlet, label in directions:
    # Get domain geometry
    A = op.topotools.get_domain_area(pn, inlets=pn.pores(inlet), outlets=pn.pores(outlet))
    L = op.topotools.get_domain_length(pn, inlets=pn.pores(inlet), outlets=pn.pores(outlet))
    
    # Stokes Flow
    sf = op.algorithms.StokesFlow(network=pn, phase=water)
    sf.set_value_BC(pores=pn.pores(inlet), values=201325)
    sf.set_value_BC(pores=pn.pores(outlet), values=101325)
    sf.run()
    
    Q = sf.rate(pores=pn.pores(inlet), mode='group')[0]
    K = (Q * L * water['pore.viscosity'][0]) / (A * 100000) # DeltaP = 100000
    results["Direction"].append(label)
    results["Permeability_mD"].append(K / 0.986923e-15) # Convert to mD

# 4. Save Results
df = pd.DataFrame(results)
df.to_csv(f"{base}_absolute_transport.csv", index=False)
print(f"Absolute transport properties saved to {base}_absolute_transport.csv")