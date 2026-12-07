# pyWSME

[![PyPI](https://img.shields.io/pypi/v/pywsme.svg)](https://pypi.org/project/pywsme/)
[![CI](https://github.com/BioKT/pyWSME/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BioKT/pyWSME/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/BioKT/pyWSME/branch/main/graph/badge.svg)](https://codecov.io/gh/BioKT/pyWSME)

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
# Core package from PyPI (numpy, scipy, matplotlib)
pip install pywsme

# With optional DSSP secondary-structure assignment (mdtraj)
# and missing-residue completion (pdbfixer / openmm):
pip install "pywsme[dssp,prep]"
```

For development (editable install from a local clone):

```bash
git clone https://github.com/BioKT/pyWSME.git
cd pyWSME
pip install -e ".[dssp,prep,test]"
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
3. [`03_multidomain_and_kinetics.ipynb`](examples/03_multidomain_and_kinetics.ipynb) — Transition-path kinetics and folding mechanisms on Villin HP35 (`2F4K`, 35 aa, single-residue): 2D FES, temperature tilting, and Gillespie KMC transition-path analysis with paths defined on the fraction of native contacts ($Q_U=0.09$, $Q_F=0.89$; Henry *et al.* 2013).
4. [`04_fitting_dsc_heat_capacity.ipynb`](examples/04_fitting_dsc_heat_capacity.ipynb) — Fitting experimental differential scanning calorimetry ($C_p(T)$) profiles directly from the partition function with one protocol (`pywsme.fit_dsc_cp`: block $L=2$, `dsawl` and `exact`, spline $C_p$, two-line baseline, 6 fitted parameters) plus residue folding pathways $p_i(n)$: Villin HP35 (HP35 N68H crystal structure (`1YRF`), used as structural template; pH 5.0, so His68 is charged; Henry *et al.* 2013; $R^2=0.999$) and pfACBP (`pfACBP16mod1`, Dani *et al.* 2023 `A16.dat`; $R^2=0.999$, $\chi^2_r=0.08$ against the measured errors).

## References & Citing

### Citing `pyWSME`

If you use `pyWSME` in your research, please cite the software package:

- De Sancho, D. & Naganathan, A. N. *pyWSME: a unified Python package for Wako–Saitô–Muñoz–Eaton statistical-mechanical modeling of protein folding* (manuscript in preparation; see [`CITATION.cff`](CITATION.cff)).

### Background Literature on the WSME Model

Please also cite the foundational papers for the specific WSME formulation and solvers you use:

**Foundational WSME model and exact $2^N$ solution**
- Wako, H. & Saitô, N. (1978). Statistical mechanical theory of the protein conformation. I. General considerations and the application to homopolymers. *J. Phys. Soc. Jpn.*, **44**(6), 1931–1938.
- Wako, H. & Saitô, N. (1978). Statistical mechanical theory of the protein conformation. II. Folding pathway for protein. *J. Phys. Soc. Jpn.*, **44**(6), 1939–1945.
- Muñoz, V., Henry, E. R., Hofrichter, J., & Eaton, W. A. (1998). A statistical mechanical model for $\beta$-hairpin kinetics. *Proc. Natl. Acad. Sci. USA*, **95**(11), 5872–5879.
- Muñoz, V. & Eaton, W. A. (1999). A simple model for calculating the kinetics of protein folding from three-dimensional structures. *Proc. Natl. Acad. Sci. USA*, **96**(20), 11311–11316.
- Bruscolini, P. & Pelizzola, A. (2002). Exact solution of the Muñoz–Eaton model for protein folding. *Phys. Rev. Lett.*, **88**(25), 258101.

**Electrostatics, loop closure (`DSAw/L`), block approximation, and kinetics**
- Naganathan, A. N. (2012). Predictions from an Ising-like statistical mechanical model on the dynamic and thermodynamic effects of protein surface electrostatics. *J. Chem. Theory Comput.*, **8**(11), 4646–4656.
- Henry, E. R., Best, R. B., & Eaton, W. A. (2013). Comparing a simple theoretical model for protein folding to all-atom molecular dynamics simulations. *Proc. Natl. Acad. Sci. USA*, **110**(44), 17880–17885.
- Gopi, S., Aranganathan, A., & Naganathan, A. N. (2019). Thermodynamics and folding landscapes of large proteins from a statistical mechanical model. *Curr. Res. Struct. Biol.*, **1**, 6–12.
- Madhan, H. & Naganathan, A. N. (2026). Hashi: Bridging statistical model-derived 1D microstate encodings and protein 3D structural ensembles. *J. Chem. Inf. Model.*, **66**(20), 13041–13049.

## License

GPL-2.0-or-later.
