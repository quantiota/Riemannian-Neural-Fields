# Note: which Python runs the RNF mesh scripts

**Decision (2026-12-04):** the scripts that use FEniCS run with the **system Python** (`/usr/bin/python3`), not the
AI Agent Lab venv (`/opt/venv`). pydec is installed in the system Python too.

## Why

1. **One script uses both libraries.** The mesh built by pydec is passed to FEniCS (dolfin) in the same program, so
   pydec and dolfin must be importable from the same Python.
2. **FEniCS comes from apt.** The Dockerfile installs `fenics`, which on Debian 13 is **legacy FEniCS**
   (dolfin 2019.2), built for the system Python. It is not a pip package: `requirements.txt` cannot put it in the venv.
3. **The venv cannot use it.** Tested: with the system packages made visible to the venv, dolfin fails on the venv's
   sympy (1.14, required by torch 2.11):

   ```
   File "/opt/venv/lib/python3.13/site-packages/sympy/core/function.py", line 1263, in __new__
   TypeError: Cannot represent derivative of <class 'list'>
   ```

   Legacy FEniCS was written for an older sympy; pinning an older sympy in the venv would conflict with torch.

## Setup (Dockerfile, right after the FEniCS block)

```dockerfile
# Install FEniCS
RUN apt-get update && apt-get install -y fenics \
    && rm -rf /var/lib/apt/lists/*

# RNF: the original pydec, for the system Python (legacy FEniCS runs only there, not in /opt/venv)
RUN /usr/bin/pip3 install --break-system-packages git+https://github.com/hirani/pydec
```

- **The original pydec:** `hirani/pydec` on GitHub (1.2.2, with the dual-sign fix of 2025-06-29). `pip install pydec`
  from PyPI is a different project.
- `--break-system-packages` is required: Debian 13 blocks plain pip installs in the system Python (PEP 668).
- The system Python already has numpy, scipy and matplotlib (Debian packages).

## Running

```bash
/usr/bin/python3 build_mesh.py
/usr/bin/python3 scalar_field.py
```

The venv stays for everything else: torch, manim, edge-tts, and the density scripts (`simplex_noise/`, which use torch
and `noise`; `noise` goes in `requirements.txt`).

Moving to FEniCSx (maintained, `fenicsx` on Debian) would reopen this choice.
