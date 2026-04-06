import openpnm as op
import numpy as np
import pandas as pd
import time

def generate_ptl_network(shape=[1e-3, 2e-3, 2e-3], points=1500, seed=0):
    """Generates an artificial Voronoi-Delaunay PTL network."""
    np.random.seed(seed)
    ptl = op.network.DelaunayVoronoiDual(shape=shape, points=points)
    op.topotools.label_faces(network=ptl, tol=0.0, label='surface')
    
    # Trim random 25% of throats to match realistic coordination numbers
    drop = np.random.randint(0, ptl.Nt, int(ptl.Nt * 0.25))
    op.topotools.trim(network=ptl, throats=drop)
    
    # Trim isolated pores
    isolated = op.models.network.isolated_pores(ptl)
    op.topotools.trim(network=ptl, pores=isolated)
    
    # Apply geometry and sizing
    ptl.add_model_collection(op.models.collections.geometry.cubes_and_cuboids)
    
    # Weibull Pore Size (Peak ~20um)
    ptl.add_model(propname='pore.diameter', model=op.models.geometry.pore_size.weibull,
                  shape=2.1, scale=10.3e-6, loc=0)
    
    # Seed throats based on neighbors
    ptl.models['pore.seed']['num_range'] = [0.0, 0.99]
    ptl.add_model(propname='throat.seed', model=op.models.misc.from_neighbor_pores, prop='pore.seed', mode='min')
    
    # Weibull Throat Size
    ptl.add_model(propname='throat.diameter', model=op.models.geometry.throat_size.weibull,
                  shape=1.1, scale=3e-6, loc=0, seeds='throat.seed')
    
    ptl.regenerate_models()
    
    # Apply physical volumes
    ptl.add_model(propname='pore.volume', model=op.models.geometry.pore_volume.cube)
    ptl.add_model(propname='throat.length', model=op.models.geometry.throat_length.cubes_and_cuboids)
    ptl.add_model(propname='throat.volume', model=op.models.geometry.throat_volume.cuboid)
    ptl.regenerate_models()
    
    return ptl

# -------------------------------------------------------------------
# Execute Analysis
# -------------------------------------------------------------------
if __name__ == "__main__":
    start_time = time.time()
    pn = generate_ptl_network(points=1500)
    
    inlet = pn.pores('top')
    outlet = pn.pores('bottom')
    A = op.topotools.get_domain_area(pn, inlets=inlet, outlets=outlet)
    L = op.topotools.get_domain_length(pn, inlets=inlet, outlets=outlet)
    
    vol_bulk = A * L
    vol_void = np.sum(pn['pore.volume']) + np.sum(pn['throat.volume'])
    porosity = vol_void / vol_bulk
    
    print(f"Network Generated. Porosity: {porosity*100:.2f}%")
    print(f"Mean Coordination: {op.models.network.coordination_number(pn).mean():.2f}")

    # Setup Phase
    water = op.phase.Water(network=pn, name='water')
    water.add_model_collection(op.models.collections.physics.basic)
    water.regenerate_models()

    # 1. Absolute Permeability
    flow = op.algorithms.StokesFlow(network=pn, phase=water)
    flow.set_value_BC(pores=inlet, values=201325)
    flow.set_value_BC(pores=outlet, values=101325)
    flow.run()
    
    Q = flow.rate(pores=inlet, mode='group')[0]
    mu = water['pore.viscosity'][0]
    K_abs = (Q * L * mu) / (A * 100000)
    
    # 2. Tortuosity (Fickian)
    fd = op.algorithms.FickianDiffusion(network=pn, phase=water)
    fd.set_value_BC(pores=inlet, values=1.0)
    fd.set_value_BC(pores=outlet, values=0.0)
    fd.run()
    
    rate = fd.rate(pores=inlet)[0]
    D_eff = (rate * L) / (A * 1.0)
    D_bulk = water['pore.diffusivity'][0]
    tau = (porosity * D_bulk) / D_eff

    print(f"Absolute Permeability (Z-axis): {K_abs / 0.986923e-15:.2f} mD")
    print(f"Tortuosity (Z-axis): {tau:.4f}")
    print(f"Execution Time: {time.time() - start_time:.2f}s")