# pyWSME

[![CI](https://github.com/BioKT/pyWSME/actions/workflows/ci.yml/badge.svg)](https://github.com/BioKT/pyWSME/actions/workflows/ci.yml)

**pyWSME** is a pure-Python, vectorized implementation of the Wako–Saitô–Muñoz–Eaton (WSME) statistical-mechanical model of protein folding, structured in a modular, object-oriented style inspired by PyEMMA and MasterMSM.

## Architecture & Class Structure

`pyWSME` separates **structure/contact representation**, **model estimation**, and **ensemble analysis/visualization** into three clean layers:

| Layer | Class | Role & Key Methods |
| :--- | :--- | :--- |
| **Structure** (`pywsme.structure`) | `ProteinStructure` | Heavy-atom coordinates, sequence, pH-dependent partial charges (`ProteinStructure.from_file`) |
| | `ContactMap` | Residue- & block-level vdW contact matrices, Debye–Hückel electrostatic pairs, SS-preserving blocks (`.plot()`) |
| **Model** (`pywsme.model`) | `WSMEParameters` | Thermodynamic parameters ($\varepsilon_{\mathrm{vdW}}$, $\Delta S$, $\Delta\Delta S$, $\Delta C_p$, $I$, $\epsilon_{\mathrm{eff}}$) |
| | `WSMEModel` | Central statistical-mechanical estimator (`WSMEModel.from_pdb`, `.solve()`, `.solve_ssa()`, `.solve_dsa()`, `.solve_dsawl()`, `.solve_exact()`, `.find_melting_temperature()`, `.calibrate_vdw_energy()`, `.calibrate_to_stability()`, `.thermal_denaturation()`, `.simulate_transition_paths()`) |
| **Results** (`pywsme.model`, `pywsme.kinetics`) | `WSMEResult` | Solved equilibrium ensemble with built-in analysis & plotting (`.analyze()`, `.kramers_rate()`, `.plot_fes()`, `.plot_fes_2d()`, `.plot_pathway()`) |
| | `LandscapeMetrics` | Two-state classification, barriers ($\Delta G^\ddagger$), basin populations ($P_U, P_F$), $\Delta G_{U\to F}$ |
| | `TransitionPathResult` | Gillespie KMC transition-path ensemble (`.plot_summary()`) |

## Supported Solvers

Every solver runs at both **single-residue (non-block, `level="residue"`)** and **block (`level="block"`)** resolution:
- `ssa`: Single Sequence Approximation (0 or 1 native stretch)
- `dsa`: Double Sequence Approximation (`SSA + DSA`)
- `dsawl`: Double Sequence Approximation with Loop closure (`SSA + DSA + DSAw/L`, Gopi *et al.*, 2019)
- `exact`: Exact $2^N$ Bruscolini–Pelizzola (2002) transfer-matrix dynamic programming

## Installation

```bash
pip install -e ".[dssp,test]"
```

## Quick Start

```python
from pywsme import WSMEModel

model = WSMEModel.from_pdb("tests/data/CI2.pdb", stride_path="tests/data/CI2_stride.txt", block_size=2)

# Find Tm and inspect 1D/2D landscapes and folding pathway
t_m, res, metrics = model.find_melting_temperature(method="exact", level="residue")
print(f"Tm = {t_m:.2f} K, barrier = {metrics.barrier_kt:.2f} RT, ln(kf) = {res.kramers_rate():.2f}")

res.plot_fes()
res.plot_fes_2d()
res.plot_pathway()
```

## Tutorial Notebooks

Executed Jupyter notebooks with inline figures are available in [`examples/`](examples/):

1. [`01_quickstart_ci2.ipynb`](examples/01_quickstart_ci2.ipynb) — End-to-end walkthrough on CI2: contact map, 1D/2D free-energy landscapes, folding pathway $p_i(n)$, thermal denaturation & heat capacity $C_p(T)$, and calibration.
2. [`02_comparing_wsme_solvers.ipynb`](examples/02_comparing_wsme_solvers.ipynb) — Comparative analysis of all 8 solver configurations (`residue` vs `block` $\times$ `SSA`, `DSA`, `DSAw/L`, `Exact 2^N`) across CI2, FynSH3, and Adenylate Kinase.
3. [`03_multidomain_and_kinetics.ipynb`](examples/03_multidomain_and_kinetics.ipynb) — Transition-path kinetics and folding mechanisms on Villin HP35 (`2F4K`, 35 aa): 2D FES, temperature tilting, and Gillespie KMC transition-path analysis.

## License

GPL-2.0-or-later.
