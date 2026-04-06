import openpnm as op
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Paste the generate_ptl_network function here
# ... [def generate_ptl_network(...) from Script 1] ...

def sat_occ_update_with_latefilling(network, nwp, wp, ip, i, phase):
    """Calculates partial saturation smoothly using late-filling models."""
    phase['pore.pressure'] = i
    phase['throat.pressure'] = i
    phase.regenerate_models() 
    
    inv_pores = ip['pore.invasion_pressure'] <= i
    inv_throats = ip['throat.invasion_pressure'] <= i

    lf_p = phase['pore.late_filling']
    lf_t = phase['throat.late_filling']

    nwp['pore.occupancy'] = inv_pores.astype(float) * lf_p
    nwp['throat.occupancy'] = inv_throats.astype(float) * lf_t
    wp['pore.occupancy'] = 1.0 - nwp['pore.occupancy']
    wp['throat.occupancy'] = 1.0 - nwp['throat.occupancy']

    sat_now = (np.sum(network['pore.volume'] * nwp['pore.occupancy']) + 
               np.sum(network['throat.volume'] * nwp['throat.occupancy'])) / \
              (np.sum(network['pore.volume']) + np.sum(network['throat.volume']))
    return sat_now

def calc_flow_rate(network, phase, inlet, outlet, conductance):
    """Computes flow rate for permeability."""
    phase.regenerate_models()
    sf = op.algorithms.StokesFlow(network=network, phase=phase)
    sf.settings['conductance'] = conductance
    sf.set_value_BC(pores=inlet, values=201325)
    sf.set_value_BC(pores=outlet, values=101325)
    sf.run()
    return np.abs(sf.rate(pores=inlet, mode='group')[0])

if __name__ == "__main__":
    pn = generate_ptl_network(points=1500)
    inlet, outlet = pn.pores('bottom'), pn.pores('top')
    
    # Base Phases
    h2o = op.phase.Water(network=pn)
    koh = op.phase.StandardLiquid(network=pn, species='KOH')
    electrolyte = op.phase.StandardLiquidMixture(network=pn, components=[h2o, koh])
    electrolyte.x(koh, 0.27)
    
    # Proxy Phase for Late Filling
    nwp = op.phase.Phase(network=pn, name='nwp_proxy')
    nwp['pore.contact_angle'] = 70.0
    nwp['throat.contact_angle'] = 70.0
    nwp['throat.surface_tension'] = 0.076
    nwp['throat.entry_pressure'] = op.models.physics.capillary_pressure.washburn(
        target=nwp, surface_tension=-0.076, contact_angle=70.0, diameter='throat.diameter')
    
    nwp['pore.pc_star'] = op.models.misc.from_neighbor_throats(
        target=nwp, prop='throat.entry_pressure', mode='min')
    nwp['throat.pc_star'] = nwp['throat.entry_pressure']
    
    lf_model = op.models.physics.multiphase.late_filling
    nwp.add_model(propname='pore.late_filling', model=lf_model, pressure='pore.pressure', 
                  Pc_star='pore.pc_star', eta=2.5, Swp_star=0.25)
    nwp.add_model(propname='throat.late_filling', model=lf_model, pressure='throat.pressure', 
                  Pc_star='throat.pc_star', eta=2.5, Swp_star=0.25)
    
    nwp['throat.hydraulic_conductance'] = op.models.physics.hydraulic_conductance.generic_hydraulic(
        target=nwp, pore_viscosity=electrolyte['pore.viscosity'][0], throat_viscosity=electrolyte['pore.viscosity'][0], size_factors=pn['throat.hydraulic_size_factors'])
    
    # Defending Phase
    wp = op.phase.Air(network=pn)
    wp.add_model_collection(op.models.collections.physics.basic)
    
    # Multiphase Models
    cond_model = op.models.physics.multiphase.conduit_conductance
    nwp.add_model(propname='throat.conduit_hydraulic_conductance', model=cond_model, throat_conductance='throat.hydraulic_conductance')
    wp.add_model(propname='throat.conduit_hydraulic_conductance', model=cond_model, throat_conductance='throat.hydraulic_conductance')
    
    # Invasion
    ip = op.algorithms.InvasionPercolation(network=pn, phase=nwp)
    ip.set_inlet_BC(pores=inlet)
    ip.run()
    
    # Simulation Loop
    S_points = 25
    max_p = np.max([ip['pore.invasion_pressure'].max(), ip['throat.invasion_pressure'].max()])
    steps = np.linspace(max_p/S_points, max_p, S_points)
    
    results = {"Saturation": [], "Kr_NWP": [], "Kr_WP": []}
    
    abs_rate_nwp = calc_flow_rate(pn, nwp, inlet, outlet, 'throat.hydraulic_conductance')
    abs_rate_wp = calc_flow_rate(pn, wp, inlet, outlet, 'throat.hydraulic_conductance')
    
    for p in steps:
        sat = sat_occ_update_with_latefilling(pn, nwp, wp, ip, p, nwp)
        
        eff_rate_nwp = calc_flow_rate(pn, nwp, inlet, outlet, 'throat.conduit_hydraulic_conductance')
        eff_rate_wp = calc_flow_rate(pn, wp, inlet, outlet, 'throat.conduit_hydraulic_conductance')
        
        results["Saturation"].append(sat)
        results["Kr_NWP"].append(eff_rate_nwp / abs_rate_nwp)
        results["Kr_WP"].append(eff_rate_wp / abs_rate_wp)
        
    pd.DataFrame(results).to_csv("PTL_RelPerm.csv", index=False)
    print("Relative Permeability analysis complete.")