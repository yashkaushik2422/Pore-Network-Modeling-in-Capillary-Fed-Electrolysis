import openpnm as op
import numpy as np
import matplotlib.pyplot as plt

op.visualization.set_mpl_style()

# =============================================================================
# 1. NETWORK STACKING FUNCTION
# =============================================================================
def stack_networks_z(network_file, n_layers):
    """
    Loads a base network and stacks it vertically n_layers times.
    Safely manages boundary labels to ensure 'bottom' and 'top' 
    only apply to the absolute ends of the newly stacked domain.
    """
    print(f"Building a {n_layers}-layer stack from {network_file}...")
    
    # Load the base layer
    pn = op.io.network_from_csv(network_file)
    
    # Standardize diameter names if needed
    if 'pore.equivalent_diameter' in pn.keys():
        pn['pore.diameter'] = pn['pore.equivalent_diameter']
        pn['throat.diameter'] = pn['throat.equivalent_diameter']
    
    zmin = pn['pore.coords'][:, 2].min()
    zmax = pn['pore.coords'][:, 2].max()
    offset_z = zmax - zmin
    
    for i in range(1, n_layers):
        # Load a fresh copy for the next layer
        rn = op.io.network_from_csv(network_file)
        if 'pore.equivalent_diameter' in rn.keys():
            rn['pore.diameter'] = rn['pore.equivalent_diameter']
            rn['throat.diameter'] = rn['throat.equivalent_diameter']
            
        # Shift the new layer's Z coordinates upward
        rn['pore.coords'][:, 2] += i * offset_z
        
        # Temporarily isolate the connecting faces to avoid label confusion
        rn.set_label('temp_bottom', pores=rn.pores('bottom'))
        rn.set_label('temp_top', pores=rn.pores('top'))
        
        # Stitch the current top of 'pn' to the bottom of the new 'rn'
        op.topotools.stitch(
            network=pn,
            donor=rn,
            P_network=pn.pores('top'),
            P_donor=rn.pores('temp_bottom'),
            method='nearest',
            label_stitches='stitched_throats',
            len_max=np.inf
        )
        
        # Clean up boundaries: 
        # The old 'top' is now buried inside the network, so we remove the label.
        pn.set_label('top', pores=pn.pores('top'), mode='remove')
        # The new 'top' is the top of the layer we just added.
        pn.set_label('top', pores=pn.pores('temp_top'))
        
        # Clean up temporary tags to keep the workspace tidy
        del pn['pore.temp_bottom']
        del pn['pore.temp_top']
        
        print(f" - Layer {i+1}/{n_layers} successfully stacked.")

    # Apply missing geometry to the newly stitched throats globally
    print("Regenerating geometry for stitched connections...")
    pn.add_model(propname='throat.length', model=op.models.geometry.throat_length.cubes_and_cuboids)
    pn.add_model(propname='throat.volume', model=op.models.geometry.throat_volume.cuboid)
    pn.add_model(propname='throat.hydraulic_size_factors', model=op.models.geometry.hydraulic_size_factors.cubes_and_cuboids)
    pn.add_model(propname='throat.diffusive_size_factors', model=op.models.geometry.diffusive_size_factors.cubes_and_cuboids)
    
    # Give the stitched throats a diameter (using the mean of the original network)
    mean_throat_dia = pn['throat.diameter'].mean()
    stitched_mask = pn.throats('stitched_throats')
    if len(stitched_mask) > 0:
        pn['throat.diameter'][stitched_mask] = mean_throat_dia

    pn.regenerate_models()
    
    total_height = pn['pore.coords'][:, 2].max() - pn['pore.coords'][:, 2].min()
    print(f"Stacking Complete! Total Domain Height: {total_height * 1000:.2f} mm")
    
    return pn

# =============================================================================
# 2. EXECUTE STACKING & SETUP PHYSICS
# =============================================================================
network_filename = "images_orig_sample1_extracted_network.csv"
LAYERS = 10 # Adjust this to 50 when you are ready for the massive run

pn = stack_networks_z(network_filename, n_layers=LAYERS)

# Setup Phase (Using your Electrolyte parameters)
electrolyte = op.phase.Phase(network=pn, name='electrolyte')
electrolyte['pore.contact_angle'] = 70.0
electrolyte['throat.contact_angle'] = 70.0
electrolyte['throat.surface_tension'] = 0.0864106 # N/m
electrolyte['pore.viscosity'] = 0.0022503 # Pa.s
electrolyte['pore.density'] = 1257.61 # kg/m^3

# Capillary Entry Pressure
f = op.models.physics.capillary_pressure.washburn
electrolyte.add_model(propname='throat.entry_pressure',
                      model=f,
                      surface_tension=-1 * electrolyte['throat.surface_tension'], 
                      contact_angle=electrolyte['throat.contact_angle'],
                      diameter='throat.diameter')

# =============================================================================
# 3. CAPILLARY RISE (INVASION PERCOLATION)
# =============================================================================
print("\nRunning Invasion Percolation (Capillary Rise)...")
ip = op.algorithms.InvasionPercolation(network=pn, phase=electrolyte)

# Inject from the bottom
inlets = pn.pores('bottom')
ip.set_inlet_BC(pores=inlets)
ip.run()

# =============================================================================
# 4. TIME CONVERSION & PLOTTING (LUCAS-WASHBURN)
# =============================================================================
print("Calculating rise times using Lucas-Washburn approximation...")
max_seq = int(np.nanmax(ip['pore.invasion_sequence']))

height_vs_step = []
for step in range(max_seq):
    invaded_pores = ip['pore.invasion_sequence'] <= step
    # Record the maximum Z-height reached at this invasion step
    current_max_z = pn['pore.coords'][invaded_pores, 2].max()
    height_vs_step.append(current_max_z)

# Lucas-Washburn Transformation
# t = h^2 / (r * gamma * cos(theta) / 2 * mu)
mu = electrolyte['pore.viscosity'][0]
sigma = electrolyte['throat.surface_tension'][0]
r = pn['throat.diameter'].mean() / 2.0
theta = np.radians(electrolyte['pore.contact_angle'][0]) # Ensure theta is in radians for numpy

C_factor = (r * sigma * np.cos(theta)) / (2 * mu)

# Calculate time in seconds, then convert to minutes
time_seconds = [(h**2) / C_factor for h in height_vs_step]
time_minutes = [t / 60.0 for t in time_seconds]

# Plotting
plt.figure(figsize=(7, 5))
plt.plot(time_minutes, height_vs_step, '-', color='teal', linewidth=2)
plt.xlabel('Time [min]')
plt.ylabel('Capillary Rise Height [m]')
plt.title(f'Capillary Rise over {LAYERS} Stacked Layers')
plt.grid(True, alpha=0.5)
plt.tight_layout()

output_plot = f"CapillaryRise_{LAYERS}Layers.png"
plt.savefig(output_plot, dpi=300)
print(f"Plot saved to {output_plot}")
plt.show()