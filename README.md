# Structured Knowledge Accumulation (SKA): Riemannian Neural Fields


<p align="center">
  <img src="assets/manifold.png" alt="Riemannian Neural Field: the manifold as a mesh of triangles" width="100%">
</p>

<p align="center"><b>Foundations of Structured Knowledge Accumulation</b> — Parts I–IV on Kindle <a href="https://www.amazon.com/dp/B0HQJR3PY7?binding=kindle_edition&ref=clp_series&plpRedirect=mhFallback">See the series on Amazon</a></p>

### Overview
**Structured Knowledge Accumulation (SKA)** is a forward-only learning framework that models intelligence as the continuous organization of information over space and time.  
This repository introduces the **Riemannian Neural Field** architecture — a geometric extension of SKA — where learning is represented as smooth propagation across an information manifold driven by local entropy and neuron density. As the field evolves, the system continuously restructures its internal organization — discovering architecture dynamically rather than following a fixed network design.

The model extends the SKA Neural Network into a continuous field representation in which the **density of neurons is non-homogeneous**.  
This uneven distribution of neurons creates regions of varying informational activity across the manifold — areas of high density act as zones of complex processing, while lower-density regions provide diffusion and stabilization.  
Learning thus emerges as a structured flow through this non-uniform field, continuously adapting and organizing information in space and time.



### Riemannian Neural Fields Explained

Twenty-six short videos, from the foundations of SKA to the numerical computation of the Riemannian Neural Field: **[watch the videos](rnf_manim/)**.

<a href="rnf_manim/"><img src="https://quantiota.github.io/Riemannian-Neural-Fields/rnf_manim/thumbnails/SKATrilogyVideo.jpg" alt="Riemannian Neural Fields Explained" width="480"></a>



### Core Idea
SKA reformulates learning as a **physical process**: information flows through a structured field, adapting locally while preserving global consistency.  
The field’s geometry evolves with the data itself, allowing the model to self-organize and **discover architecture dynamically**.

This design leads to:
- **Forward-only dynamics** — knowledge is never unlearned, only refined.  
- **Intrinsic geometry** — the structure of learning emerges from the data’s entropy and neuron density, not from **predefined architectures**.  
- **Dimensional universality** — the same framework operates in 3D, 4D, or higher-dimensional information spaces without modification.



### Conceptual Highlights
- **Information Manifold:**  
  Each learning process unfolds on a manifold whose local geometry reflects the organization of knowledge.  
  The manifold evolves with entropy, and the **non-homogeneous neuron density** acts as an internal weighting mechanism that shapes the curvature of learning and the flow of information.

- **Geodesic Learning Paths:**  
  Instead of minimizing a loss function, the system follows the shortest information paths—geodesics—through the evolving knowledge field.  
  Their length is measured in bits, and they avoid the directions where the entropy and the density change fastest.

- **Entropy-Based Adaptation:**  
  Learning is guided by changes in entropy, producing self-regularizing models that remain stable and interpretable over time.

- **Dynamic Architecture Discovery:**
  The geometry of the field enables the spontaneous formation of new structural patterns.
  Network organization emerges naturally from the evolving information manifold, eliminating the need for manual design or layer definition.

- **Riemannian Field Architecture:**  
  Neural activations are treated as a continuous field.  
  Connectivity and structure arise naturally from the information landscape and neuron distribution rather than from manual design.

- **The Duality of Local and Spatial Learning Paths:**  
  The Riemannian Neural Field reveals a profound duality in how knowledge accumulates, governed by two complementary principles.  
  Locally, knowledge evolves **temporally** following the *first law of entropic least action* — minimizing entropy through time.  
  Globally, knowledge propagates **spatially** following the *second law of spatial least action* — optimizing the flow of information across entropy and density landscapes.  
  These dual principles operate in parallel, coupling time-based learning with space-based self-organization, uniting temporal cognition and spatial intelligence under a single formalism.


- **Scalability Across Dimensions:**  
  The same mechanism applies to spatial (3D), or higher-order cognitive fields (4D+), offering a unified view of learning across physical and informational domains.



### Why It Matters
SKA proposes a **continuous-time, geometry-aware alternative** that maintains stability and interpretability while adapting in real time.  
This could impact:
- **Autonomous reasoning systems**  
- **Financial and physical modeling**  
- **Dynamic cognitive simulations**  
- **Real-time learning agents**




###  **Python Libraries Used in the Paper**

| Library         | Role / Purpose                                                                                                                                                                                                                                            |
| --------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`pydec`**     | Core library for **Discrete Exterior Calculus (DEC)**. Builds the simplicial mesh, its nodes and edges, on which the **discrete geodesics** are computed with Dijkstra's algorithm. |
| **`FEniCS`**    | Computes the **entropy** as a scalar field on the mesh (**finite element method**), and its gradient ($\nabla h$), constant on each tetrahedron.                                                                 |
| **`noise`**     | Generates **Simplex noise** to create realistic neuron density fields ($\large \rho$), introducing biological variability.                                                                                                                                      |
| **`PyTorch`**   | Computes the **Riemannian metric** and performs **tensor computations** (elementwise ⊙, outer products ⊗, matrix operations) for SKA update equations like (Z⊙D′⊗X). Used for time-stepped entropy and weight updates.                                                                           |



#### **Key Insight**

 The implementation **requires all four libraries** — no single one can replace the others.

 * `pydec` provides discrete geometry (geodesic & mesh topology).
 * `FEniCS` provides continuous FEM interpolation and gradients.
 * `noise` generates spatial heterogeneity (ρ fields).
 * `torch` computes the Riemannian metric and handles numerical SKA tensor updates.



These libraries together bridge **information geometry**, **finite element simulation**, and **entropy-driven neural learning**.

#### **Environment**

The implementation scripts run in the [AI Agent Lab](https://github.com/quantiota/AI-Agent-Lab) (its code-server container), with two Pythons: the system Python for `FEniCS` and `pydec` (legacy FEniCS, dolfin 2019.2, runs only there), and `/opt/venv` for `noise`, `PyTorch`, NumPy and SciPy.

Add to `docker/vscode/Dockerfile`, before the Python virtual environment:

```dockerfile
# Install FEniCS
RUN apt-get update && apt-get install -y fenics \
    && rm -rf /var/lib/apt/lists/*

# RNF: the original pydec, for the system Python (legacy FEniCS runs only there, not in /opt/venv)
RUN /usr/bin/pip3 install --break-system-packages git+https://github.com/hirani/pydec
```

and to `docker/vscode/requirements.txt` (`torch`, `numpy` and `scipy` are already there):

```
# RNF: Simplex noise with the 5D extension (snoise5)
noise @ git+https://github.com/quantiota/noise.git@simplex5d
```

For the scalar field and its gradient in 4D to 7D, add also `getfem==5.6`: see [`high_dimension/`](high_dimension/).




### Repository Contents
This repository provides:
- Conceptual overview of the SKA Riemannian Neural Field paradigm  
- Implementation scripts for the mesh, the scalar field and the entropy gradient (`scripts/mesh/`): the pydec mesh, the FEniCS field and gradient in 3D, with their checks  
- Implementation scripts for the neuron density and its gradient (`scripts/simplex_noise/`): the continuous Simplex-noise density and the density gradient in 3D, 4D and 5D, with their checks  
- Implementation scripts for the metric and the edge weights (`scripts/metric/`): the Riemannian metric at every node of the 3D mesh, and the weight of each of its 21,014 edges (its length on the manifold, in bits), with their checks  
- Implementation scripts for the shortest path (`scripts/path/`): Dijkstra on the weighted 3D mesh, from the seed to the density maximum (14 nodes, 87.2 bits), with its checks; and the entropy and density profiles along the path  
- The learning run (`scripts/learning/`): one image enters the field, the geodesic is recomputed at every pass, and the architecture is discovered (digit 0: 7 architectures, 400 passes, 129.5 bits)  
- The metric along the geodesic (`scripts/metric_along_geodesic/`): the metric on each edge of the geodesic at every pass of the learning run, its space, density and entropy parts, and the entropy front  
- The implementation in high dimension (`high_dimension/`): the learning run in 4D, 5D, 6D and 7D, and the scalar field and its gradient with GetFEM, with their checks  
- Videos (`rnf_manim/`): twenty-six short videos, from the foundations of SKA to the numerical computation of the Riemannian Neural Field  
- Notes (`notes/`): the notes behind SKA (the entropy, the forward-only learning, the learning duality, the three laws of intelligence, the neuron density)  
- Reference documents (`doc/`): FEniCS, pydec and Riemannian geometry  
- The foundational papers (`foundational_papers/`)


> *Bouarfa Mahi (2026). “Structured Knowledge Accumulation: Geodesic Learning Paths and Architecture Discovery in Riemannian Neural Fields.”*



### Status
- **Phase 1:** Theoretical formulation [(completed)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7734302) 
- **Phase 2:** Implementation scripts: mesh, fields, metric and shortest path in 3D, density in 3D–7D, and the learning run in 3D–7D (completed)
- **Phase 3**  Framework validation with [Universal Language Manifold](https://github.com/quantiota/Universal-Language-Manifold) (planned for 2027)
- **Phase 4:** Cross-domain applications (planned for 2027)



### Contact
For collaboration or research inquiries:

**Bouarfa Mahi**  
Quantiota Research Lab  
📧 info@quantiota.org  
🌐 [https://hub.quantiota.org](https://hub.quantiota.org)



## License Notice

This repository is licensed under a **Creative Commons Attribution–NonCommercial–NoDerivatives 4.0 International License** (CC BY-NC-ND 4.0): https://creativecommons.org/licenses/by-nc-nd/4.0/

Files that carry their own licence, such as third-party code, remain under that licence.
Any use beyond this licence, including commercial use and modified versions, requires prior written consent from **Bouarfa Mahi | Quantiota**.


> *This repository represents a new direction in geometric AI: learning not as optimization, but as the natural flow of knowledge through structured information space with non-homogeneous neuron density and evolving geometry.*