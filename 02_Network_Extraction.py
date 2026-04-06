import os
import numpy as np
import tifffile as tiff
import openpnm as op
import porespy as ps
from skimage.filters import threshold_otsu

# -----------------------------------------------------------------------------
# 1. SETUP AND IMAGE PROCESSING
# -----------------------------------------------------------------------------
np.random.seed(0)
img_file = "image.tif"
voxel_size = 1e-06

# Load TIF image
img = tiff.imread(img_file)
im = img > 0 # Ensure we are working with a boolean mask
print(f"Original Shape: {im.shape}")

# Segment image using Otsu's thresholding
threshold = threshold_otsu(im)
binary = im < threshold # Invert if necessary 
porosity_img = ps.metrics.porosity(binary)
print(f"Binary Porosity (Porespy): {porosity_img:.4f}")

# -----------------------------------------------------------------------------
# 2. NETWORK EXTRACTION (SNOW2)
# -----------------------------------------------------------------------------
# Extract network using the SNOW2 algorithm
snow_output = ps.networks.snow2(binary, voxel_size=voxel_size)
pn = op.io.network_from_porespy(snow_output.network)

# Initial stats
mean_p_diam = pn['pore.equivalent_diameter'].mean()
mean_t_diam = pn['throat.equivalent_diameter'].mean()
print(f"Initial Mean Diameters - Pore: {mean_p_diam:.2e}, Throat: {mean_t_diam:.2e}")

# -----------------------------------------------------------------------------
# 3. NETWORK REFINEMENT (TRIMMING)
# -----------------------------------------------------------------------------
# Randomly trim a fraction of pores to adjust network density/porosity
fraction_to_trim = 0.485
n_trim = int(fraction_to_trim * pn.Np)
rng = np.random.default_rng(seed=0)

pores_to_trim = rng.choice(pn.pores(), size=n_trim, replace=False)
op.topotools.trim(network=pn, pores=pores_to_trim)
print(f"Trimmed {n_trim} pores from the network.")

# -----------------------------------------------------------------------------
# 4. TOPOLOGY CORRECTION (HEALING DISCONNECTED PORES)
# -----------------------------------------------------------------------------
def heal_disconnected_pores(network, max_reuse=1, label='new_conns'):
    """Finds disconnected pores and connects them to their nearest neighbors."""
    health = op.utils.check_network_health(network)
    disconnected = np.array(health['disconnected_pores'], dtype=int)
    
    if len(disconnected) == 0:
        return
    
    coords = network['pore.coords']
    target_use = np.zeros(network.Np, dtype=int)
    
    for p in disconnected:
        dists = np.linalg.norm(coords - coords[p], axis=1)
        dists[p] = np.inf # Don't connect to self
        
        # Avoid existing neighbors
        existing = network.find_neighbor_pores(pores=p, flatten=True)
        dists[existing] = np.inf
        
        # Limit how many times a target pore can be used for new connections
        dists[target_use >= max_reuse] = np.inf
        
        q = int(np.argmin(dists))
        if not np.isinf(dists[q]):
            op.topotools.connect_pores(network, pores1=[p], pores2=[q], labels=label)
            target_use[q] += 1

# Two passes of healing to ensure full connectivity
heal_disconnected_pores(pn, max_reuse=3, label='new_conns_pass1')
heal_disconnected_pores(pn, max_reuse=1, label='new_conns_pass2')

# Label surfaces for boundary conditions
op.topotools.label_faces(network=pn, tol=0.0)

# -----------------------------------------------------------------------------
# 5. DATA CLEANUP & GEOMETRY FIXING
# -----------------------------------------------------------------------------
# Define core properties to retain
props_to_keep = [
    'throat.conns', 'pore.coords', 'pore.equivalent_diameter',
    'throat.equivalent_diameter', 'throat.total_length',
    'pore.left', 'pore.right', 'pore.top', 'pore.bottom', 'pore.front', 'pore.back'
]

# Delete auxiliary Porespy properties to clean the object
for key in list(pn.keys()):
    if key not in props_to_keep and not key.startswith('throat.new_conns'):
        del pn[key]

# Fix "Bad Throats": Throats cannot be wider than the pores they connect
p1, p2 = pn['throat.conns'].T
td = pn['throat.equivalent_diameter']
pd = pn['pore.equivalent_diameter']

# Apply correction (35% of the smaller connected pore)
bad_mask = td > np.minimum(pd[p1], pd[p2])
pn['throat.equivalent_diameter'][bad_mask] = 0.35 * np.minimum(pd[p1[bad_mask]], pd[p2[bad_mask]])
print(f"Corrected {np.sum(bad_mask)} overlapping throat diameters.")

# Standardize names
pn['pore.diameter'] = pn['pore.equivalent_diameter']
pn['throat.diameter'] = pn['throat.equivalent_diameter']

# -----------------------------------------------------------------------------
# 6. GEOMETRIC MODELING
# -----------------------------------------------------------------------------
# Add physical models for transport simulation
pn.add_model(propname='pore.volume', model=op.models.geometry.pore_volume.cube)
pn.add_model(propname='throat.length', model=op.models.geometry.throat_length.cubes_and_cuboids)
pn.add_model(propname='throat.volume', model=op.models.geometry.throat_volume.cuboid)
pn.add_model(propname='throat.hydraulic_size_factors', model=op.models.geometry.hydraulic_size_factors.cubes_and_cuboids)
pn.add_model(propname='throat.diffusive_size_factors', model=op.models.geometry.diffusive_size_factors.cubes_and_cuboids)

pn.regenerate_models()

# -----------------------------------------------------------------------------
# 7. FINAL CALCULATIONS & EXPORT
# -----------------------------------------------------------------------------
# Calculate Network Porosity
A_domain = binary.shape[0] * binary.shape[1] * (voxel_size ** 2)
L_domain = binary.shape[2] * voxel_size
vol_bulk = A_domain * L_domain
vol_void = np.sum(pn['pore.volume']) + np.sum(pn['throat.volume'])
calc_porosity = vol_void / vol_bulk

print("-" * 30)
print(f"Final Porosity: {calc_porosity*100:.2f}%")
print(f"Pore Count: {pn.Np}")
print(f"Throat Count: {pn.Nt}")
print("-" * 30)

# Export finalized network to CSV
output_file = img_file.replace(".tif", "_extracted_network.csv")
op.io.network_to_csv(network=pn, filename=output_file)
print(f"Network exported to {output_file}")