"""Generate and execute the 3 pyWSME tutorial Jupyter notebooks in examples/."""

from pathlib import Path
import subprocess
import sys

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
EX_DIR = ROOT / "examples"
EX_DIR.mkdir(exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def write_nb(name: str, cells: list):
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = EX_DIR / name
    with open(path, "w") as fh:
        nbf.write(nb, fh)
    print(f"Executing {path.name} ...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=300",
            str(path),
        ],
        check=True,
    )
    print(f"  OK: {path.name}")


# ---------------------------------------------------------------------------
# Notebook 1: Quickstart on CI2
# ---------------------------------------------------------------------------
nb1_cells = [
    md(
        """
# 1. Quickstart: Folding Landscape and Thermodynamics of CI2

This tutorial walks through a complete `pyWSME` workflow on **Chymotrypsin Inhibitor 2 (CI2, 65 aa)**, illustrating the object-oriented API:

1. Loading a structure (`WSMEModel.from_pdb`) and inspecting the heavy-atom contact map (`model.contact_map.plot()`).
2. Finding the folding midpoint $T_m$ and extracting thermodynamic & kinetic descriptors (`res.analyze()`, `res.kramers_rate()`).
3. Visualizing the 1D free-energy profile $F(n/N)$, 2D $(n_N, n_C)$ surface, and residue-resolved folding pathway $p_i(n)$.
4. Computing the thermal denaturation curve ($P_F(T)$, $\\langle n(T)\\rangle/N$, and excess heat capacity $C_p(T)$).
5. Calibrating $\\varepsilon_{\\mathrm{vdW}}$ to experimental stability ($\\Delta G_u$ at $298.15$~K).
"""
    ),
    code(
        """
import numpy as np
import matplotlib.pyplot as plt
from pywsme import WSMEModel, plot_thermal_melt

model = WSMEModel.from_pdb(
    "../tests/data/CI2.pdb",
    block_size=2,
)
print(f"Sequence ({model.structure.n_res} aa): {model.structure.sequence}")
print(f"Heavy atoms: {model.structure.n_atoms}, vdW contacts: {int(model.contact_map.sr_contacts.sum())}")
print(f"Electrostatic pairs: {len(model.contact_map.elec_pairs)}, Blocks (L=2): {model.contact_map.n_blocks}")
"""
    ),
    md("## 1.1 Heavy-Atom Contact Map (Residue vs. Block Resolution)"),
    code(
        """
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
model.contact_map.plot(level="residue", ax=ax1, title="CI2 Residue Contact Map (N=65)")
model.contact_map.plot(level="block", ax=ax2, title="CI2 Block Contact Map (L=2, N_b=31)")
plt.tight_layout()
plt.show()
"""
    ),
    md("## 1.2 Folding Midpoint $T_m$, 1D/2D Free-Energy Surfaces, and Pathway $p_i(n)$"),
    code(
        """
t_m, res_tm, met_tm = model.find_melting_temperature(method="exact", level="residue")
# Re-solve at Tm with 2D FES and residue folding pathway enabled
res_full = model.solve("exact", level="residue", temperature=t_m, compute_pathway=True, compute_2d=True)
ln_kf = res_full.kramers_rate()

print(f"Exact 2^N Tm = {t_m:.2f} K")
print(f"Two-state: {met_tm.is_two_state}, Barrier = {met_tm.barrier_kj:.2f} kJ/mol ({met_tm.barrier_kt:.2f} RT)")
print(f"P_F = {met_tm.p_folded:.3f}, Kramers ln(k_f) = {ln_kf:.2f}")

fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))
res_full.plot_fes(ax=axes[0], title=f"A  CI2 1D FES ($T_m={t_m:.1f}$ K)")
res_full.plot_fes_2d(ax=axes[1], vmax=28.0, title="B  CI2 2D FES $(n_N, n_C)$")
res_full.plot_pathway(ax=axes[2], title="C  CI2 Residue Pathway $p_i(n)$")
plt.tight_layout()
plt.show()
"""
    ),
    md("## 1.3 Thermal Denaturation Curve and Excess Heat Capacity $C_p(T)$"),
    code(
        """
temps = np.linspace(290.0, 410.0, 49)
melt = model.thermal_denaturation(temps, method="exact", level="residue")
fig = plot_thermal_melt(melt, title="CI2 Thermal Denaturation (Single-Residue Exact $2^N$)")
plt.show()
"""
    ),
    md("## 1.4 Calibrating $\\varepsilon_{\\mathrm{vdW}}$ to Experimental Stability at 298.15 K"),
    code(
        """
eps_cal, res_298, met_298 = model.calibrate_to_stability(
    target_dg_unfold_kj=32.5,
    temperature=298.15,
    method="exact",
    level="residue",
    update_params=False,
)
print(f"Calibrated vdw_energy = {eps_cal*1000:.2f} J/mol")
print(f"dG_UF = {met_298.delta_g_uf_kj:.2f} kJ/mol, Folding barrier = {met_298.barrier_fold_kj:.2f} kJ/mol")
print(f"Kramers ln(k_f) at 298.15 K = {res_298.kramers_rate():.2f}")

fig, ax = plt.subplots(figsize=(5.4, 3.4))
ax.plot(res_tm.rc_fraction, res_tm.fes_1d, label=f"Midpoint ($T_m={t_m:.1f}$ K)", color="#C0392B", lw=1.9)
ax.plot(res_298.rc_fraction, res_298.fes_1d, label="Native (298.15 K, $\\Delta G_u=32.5$ kJ/mol)", color="#1F77B4", lw=1.9)
ax.set_xlabel("Fraction of native residues ($n/N$)")
ax.set_ylabel(r"Free energy (kJ mol$^{-1}$)")
ax.set_title("CI2 Free-Energy Landscape: Midpoint vs. Native Conditions")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
"""
    ),
]

# ---------------------------------------------------------------------------
# Notebook 2: Comparing all 8 WSME solver configurations
# ---------------------------------------------------------------------------
nb2_cells = [
    md(
        """
# 2. Comparing All WSME Solvers: Non-Block vs. Block (`SSA`, `DSA`, `DSAw/L`, `Exact 2^N`)

`pyWSME` implements all four standard WSME statistical-mechanical solvers at both **single-residue (non-block)** and **coarse-grained block** resolution. Here we compare all 8 combinations on:
- **CI2** (65 aa, $\\alpha/\\beta$ two-state folder)
- **FynSH3** (`1NYF`, 58 aa, all-$\\beta$ barrel with an intermediate)
- **Adenylate Kinase** (`4AKE` chain A, 214 aa, 3-domain kinase)
"""
    ),
    code(
        """
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pywsme import WSMEModel, VALID_METHODS, METHOD_STYLES, apply_publication_style

apply_publication_style()

proteins = [
    ("CI2", "../tests/data/CI2.pdb", None, None, 2),
    ("FynSH3", "../tests/data/1NYF.pdb", None, None, 2),
    ("AdK", "../tests/data/4AKE.pdb", None, "A", 3),
]

results = {}
rows = []

for name, pdb, stride, chain, bsize in proteins:
    m = WSMEModel.from_pdb(pdb, chain=chain, stride_path=stride, block_size=bsize)
    results[name] = {"n_res": m.structure.n_res, "n_blocks": m.contact_map.n_blocks, "L": bsize, "residue": {}, "block": {}}
    for level in ("residue", "block"):
        prev_tm = None
        for method in VALID_METHODS:
            if name == "AdK" and level == "residue" and method == "dsawl" and prev_tm is not None:
                t_m, _, _ = m.find_melting_temperature(method=method, level=level, t_min=prev_tm-15, t_max=prev_tm+35, n_scan=6, tol=0.25)
            else:
                t_m, _, _ = m.find_melting_temperature(method=method, level=level, tol=0.1)
            prev_tm = t_m
            res = m.solve(method, level=level, temperature=t_m, compute_pathway=False, compute_2d=False)
            met = res.analyze()
            results[name][level][method] = res
            rows.append({
                "Protein": name,
                "Level": level,
                "Solver": method,
                "N_units": res.n_units,
                "Tm (K)": round(t_m, 2),
                "Barrier (RT)": round(met.barrier_kt, 2),
                "ln(kf)": round(res.kramers_rate(), 2),
                "Time (s)": round(res.wall_time_s, 4),
            })

df = pd.DataFrame(rows)
df
"""
    ),
    md("## 2.1 Comparative 1D Free-Energy Profiles (Residue vs. Block)"),
    code(
        """
fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.4), sharex=True)
for col, (name, _, _, _, _) in enumerate(proteins):
    info = results[name]
    for row, level in enumerate(("residue", "block")):
        ax = axes[row, col]
        for method in VALID_METHODS:
            res = info[level][method]
            st = METHOD_STYLES[method]
            ax.plot(res.rc_fraction, res.fes_1d, label=st["label"], color=st["color"], ls=st["ls"], lw=1.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1.5, 65 if name == "AdK" else 42)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        tag = f"Residue (N={info['n_res']})" if level == "residue" else f"Block (L={info['L']}, N_b={info['n_blocks']})"
        ax.set_title(f"{name} — {tag}", fontsize=9.2)
        if row == 1:
            ax.set_xlabel("Fraction of native units ($n / N$)")
        if col == 0:
            ax.set_ylabel(r"Free energy at $T_m$ (kJ mol$^{-1}$)")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.show()
"""
    ),
    md("## 2.2 Partition-Function Breakdown (SSA vs. DSA vs. DSAw/L) and Runtime Scaling"),
    code(
        """
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.5))

# Left: Partition function contributions for single-residue DSAw/L
names = ["CI2", "FynSH3", "AdK"]
x = np.arange(len(names))
f_ssa = [results[n]["residue"]["dsawl"].approximation_stats["frac_z_ssa"] for n in names]
f_dsa = [results[n]["residue"]["dsawl"].approximation_stats["frac_z_dsa"] for n in names]
f_wl = [results[n]["residue"]["dsawl"].approximation_stats["frac_z_dsawl"] for n in names]
ax1.bar(x, f_ssa, label="SSA", color="#7F8C8D")
ax1.bar(x, f_dsa, bottom=f_ssa, label="DSA", color="#E67E22")
ax1.bar(x, f_wl, bottom=np.array(f_ssa)+np.array(f_dsa), label="DSAw/L", color="#1F77B4")
ax1.set_xticks(x)
ax1.set_xticklabels(names)
ax1.set_ylabel("Partition function fraction")
ax1.set_title("A  Single-residue DSAw/L $Z$ decomposition")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=False)

# Right: Runtime scaling
w = 0.2
for idx, (lvl, meth, lbl, col) in enumerate([
    ("residue", "dsawl", "Res. DSAw/L", "#1F77B4"),
    ("block", "dsawl", "Blk. DSAw/L", "#7FB3D5"),
    ("residue", "exact", "Res. Exact $2^N$", "#C0392B"),
    ("block", "exact", "Blk. Exact $2^N$", "#E6B0AA"),
]):
    vals = [max(results[n][lvl][meth].wall_time_s, 1e-4) for n in names]
    ax2.bar(x + (idx - 1.5)*w, vals, width=w, label=lbl, color=col, edgecolor="k", lw=0.5)
ax2.set_yscale("log")
ax2.set_xticks(x)
ax2.set_xticklabels(["CI2 (65)", "FynSH3 (58)", "AdK (214)"])
ax2.set_ylabel("Wall-clock time (s)")
ax2.set_title("B  Solver runtime scaling")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(frameon=False, fontsize=7.5)
plt.tight_layout()
plt.show()
"""
    ),
]

# ---------------------------------------------------------------------------
# Notebook 3: Transition-Path Kinetics and Folding Mechanisms on Villin HP35
# ---------------------------------------------------------------------------
nb3_cells = [
    md(
        """
# 3. Transition-Path Kinetics and Folding Mechanisms: Villin HP35 (`2F4K`)

This notebook illustrates `pyWSME`'s kinetic and mechanistic analysis on the canonical fast-folding 3-helix bundle **Villin HP35** (PDB `2F4K`, 35 aa, $T_m^{\\mathrm{exp}} = 361$~K):

1. Calibrating $\\varepsilon_{\\mathrm{vdW}}$ to experimental $T_m^{\\mathrm{exp}} = 361$~K at single-residue resolution.
2. Inspecting the 2D $(n_N, n_C)$ free-energy surface, residue folding pathway $p_i(n)$, and temperature tilting.
3. Running continuous-time **Gillespie kinetic Monte Carlo (KMC)** transition-path sampling (`model.simulate_transition_paths()`) to compute:
   - Transition-path time distribution $P(t_{\\mathrm{TP}})$,
   - Secondary-structure helix formation order fractions (`123`, `132`, `213`, `231`, `312`, `321`),
   - Time-rescaled residue folding probabilities $P_i(t/t_{\\mathrm{TP}})$ along transition paths.

Transition paths are defined, following Henry, Best & Eaton (*PNAS*, 2013), on the fraction of native contacts $Q$: a path leaves $Q < Q_U = 0.09$ and reaches $Q \\ge Q_F = 0.89$ without returning below $Q_U$.

*Note:* this notebook uses the `2F4K` structure at single-residue resolution as a self-contained example. The paper (Fig. 2) instead uses the HP35 N68H crystal structure (`1YRF`) as structural template, at block level ($L=2$), with energetics fitted to DSC data (Notebook 4), so the numbers here differ from those in the paper.
"""
    ),
    code(
        """
import numpy as np
import matplotlib.pyplot as plt
from pywsme import WSMEModel, apply_publication_style, detect_ss_elements

apply_publication_style()
villin = WSMEModel.from_pdb("../tests/data/2F4K.pdb", chain="A", block_size=1)
eps_cal, res_tm, met_tm = villin.calibrate_vdw_energy(
    target_tm=361.0,
    method="dsawl",
    level="residue",
    tol=1e-4,
    update_params=True,
)
res_full = villin.solve("dsawl", level="residue", temperature=361.0, compute_pathway=True, compute_2d=True)
elems = detect_ss_elements(villin.contact_map.ss_mask, ss_codes=villin.contact_map.ss_codes, min_length=4)

print(f"Villin HP35 ({villin.structure.n_res} aa): eps_cal = {eps_cal*1000:.2f} J/mol")
print(f"Barrier at 361 K = {met_tm.barrier_kj:.2f} kJ/mol ({met_tm.barrier_kt:.2f} RT), ln(kf) = {res_full.kramers_rate():.2f}")
print("Detected helices:", [(e.index, e.ss_type, e.start+1, e.end+1) for e in elems])
"""
    ),
    md("## 3.1 Villin HP35 2D Free-Energy Surface, Equilibrium Pathway, and Temperature Tilting"),
    code(
        """
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))

res_full.plot_fes_2d(ax=axes[0], vmax=20.0, title="A  HP35 2D FES (361 K)")
res_full.plot_pathway(ax=axes[1], title="B  HP35 Equilibrium Pathway $p_i(n/N)$")
for e in elems:
    axes[1].axhline(e.start + 0.5, color="white", ls="--", lw=0.8)
    axes[1].axhline(e.end + 1.5, color="white", ls="--", lw=0.8)

for T_val, col in [(330.0, "#1F77B4"), (361.0, "#C0392B"), (390.0, "#7F8C8D")]:
    rT = villin.solve("dsawl", level="residue", temperature=T_val, compute_pathway=False, compute_2d=False)
    axes[2].plot(rT.rc_fraction, rT.fes_1d, label=f"T = {T_val:.0f} K", color=col, lw=1.8)
axes[2].set_xlim(0, 1)
axes[2].set_ylim(-0.5, 22)
axes[2].set_xlabel("Fraction of native residues ($n/N$)")
axes[2].set_ylabel(r"Free energy (kJ mol$^{-1}$)")
axes[2].set_title("C  Temperature Tilting of HP35 FES")
axes[2].spines["top"].set_visible(False)
axes[2].spines["right"].set_visible(False)
axes[2].legend(frameon=False)

plt.tight_layout()
plt.show()
"""
    ),
    md("## 3.2 Gillespie KMC Transition-Path Sampling (Henry, Best & Eaton Style)"),
    code(
        """
tp = villin.simulate_transition_paths(
    level="residue",
    temperature=361.0,
    n_paths=500,
    max_steps=5_000_000,
    q_unfolded=0.09,
    q_folded=0.89,
    elements=elems,
    seed=42,
)
print(f"Collected {tp.n_paths} transition paths at T = {tp.temperature:.1f} K")
print(f"Mean t_TP = {tp.tp_times.mean():.2f} {tp.time_unit}")
print("Helix formation order fractions:", {k: round(v, 3) for k, v in tp.mechanism_fractions.items()})
first = {h: sum(v for k, v in tp.mechanism_fractions.items() if k[0] == h) for h in "123"}
print("Fraction of TPs in which each helix forms first:", {f"H{h}": round(v, 3) for h, v in first.items()})

fig = tp.plot_summary(title=f"Villin HP35 (2F4K) Transition-Path Analysis ($N_{{TP}}={tp.n_paths}$, T = 361 K)")
plt.show()
"""
    ),
]

if __name__ == "__main__":
    write_nb("01_quickstart_ci2.ipynb", nb1_cells)
    write_nb("02_comparing_wsme_solvers.ipynb", nb2_cells)
    write_nb("03_multidomain_and_kinetics.ipynb", nb3_cells)
    print("All 3 notebooks built and executed successfully!")
