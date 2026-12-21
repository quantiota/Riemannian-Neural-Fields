"""
The continuous 4D neuron density: the formula of 4D_density.py at any point, not only at the nodes.

    n(r) = base_density * (1 + density_variation * snoise4(r)) * scale^4          neurons per cell

4D_density.py evaluates the same formula at the nodes linspace(0, 15 * scale, 15) mm of each axis; here r = (x, y, z, w)
can be any point, in mm (Paper III, 3.2: the neuron density rho(r) at position r). Same default parameters.
"""
from noise import snoise4


def continuous_density(x, y, z, w, base_density=1000000, density_variation=0.5, scale=0.1,
                       octaves=1, persistence=0.5, lacunarity=2.0):
    """Neurons per cell at the point (x, y, z, w) in mm (base_density in neurons per mm^4, scale: the cell side in mm)."""
    noise_val = snoise4(x, y, z, w, octaves=octaves, persistence=persistence, lacunarity=lacunarity)
    return base_density * (1 + density_variation * noise_val) * scale ** 4
