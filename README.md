# pyWSME

**pyWSME** is a pure-Python, vectorized implementation of the Wako–Saitô–Muñoz–Eaton (WSME) statistical-mechanical model of protein folding.

## Features

- **All standard WSME solvers** at both **single-residue (non-block)** and **coarse-grained block** resolution:
  - `ssa`: Single Sequence Approximation (0 or 1 native stretch)
  - `dsa`: Double Sequence Approximation (`SSA + DSA`)
  - `dsawl`: Double Sequence Approximation with Loop closure (`SSA + DSA + DSAw/L`, Gopi *et al.*, 2019)
  - `exact`: Exact $2^N$ Bruscolini–Pelizzola (2002) transfer-matrix dynamic programming
- **Streaming $O(N^2)$-memory vectorized accumulation** with `np.bincount` and log-sum-exp arithmetic, preventing overflow/underflow and allowing single-residue calculations on >200-residue proteins.
- **Structure & energy pipeline**: PDB and mmCIF parsing, heavy-atom van der Waals contact maps, pH-dependent Debye–Hückel electrostatics, temperature-dependent heat capacity ($\Delta C_p$), and STRIDE or DSSP secondary-structure assignment.
- **Thermodynamic & kinetic observables**: 1D free-energy profiles $F(n)$, 2D $(n_N, n_C)$ surfaces, residue-resolved folding pathways $p_i(n)$, thermal denaturation curves ($T_m$, $C_p(T)$), 1D diffusive Kramers/Szabo folding rates $\ln k_f$, and Gillespie KMC transition-path sampling.
- **Command-line interface**: `pywsme run` and `pywsme compare`.

## Installation

```bash
pip install -e ".[dssp,test]"
```

## Quick Start

```python
from pywsme import WSMEModel, analyze_landscape, kramers_log_folding_rate

model = WSMEModel.from_pdb("tests/data/CI2.pdb", stride_path="tests/data/CI2_stride.txt", block_size=2)

# Compare all solvers at single-residue or block resolution
res_exact = model.solve("exact", level="residue", temperature=310.0)
res_dsawl = model.solve("dsawl", level="residue", temperature=310.0)
res_block = model.solve("dsawl", level="block", temperature=310.0)

metrics = analyze_landscape(res_exact)
ln_kf = kramers_log_folding_rate(res_exact, metrics=metrics)
```

## License

GPL-2.0-or-later.
