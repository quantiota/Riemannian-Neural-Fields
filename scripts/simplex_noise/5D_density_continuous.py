"""
The continuous 5D neuron density: the formula of 5D_density.py at any point, not only at the nodes.

    n(r) = base_density * (1 + density_variation * snoise5(r)) * scale^5          neurons per cell

5D_density.py evaluates the same formula at the nodes linspace(0, 15 * scale, 15) mm of each axis; here r = (x, y, z, w, q)
can be any point, in mm (Paper III, 3.2: the neuron density rho(r) at position r). Same default parameters.
"""
from noise import snoise5


def continuous_density(x, y, z, w, q, base_density=10000000, density_variation=0.5, scale=0.1,
                       octaves=4, persistence=0.5, lacunarity=2.0):
    """Neurons per cell at the point (x, y, z, w, q) in mm (base_density in neurons per mm^5, scale: the cell side in mm)."""
    noise_val = snoise5(x, y, z, w, q, octaves=octaves, persistence=persistence, lacunarity=lacunarity)
    return base_density * (1 + density_variation * noise_val) * scale ** 5
