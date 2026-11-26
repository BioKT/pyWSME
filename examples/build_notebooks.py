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
    stride_path="../tests/data/CI2_stride.txt",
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
model.contact_map.plot(level="block", ax=ax2, title="CI2 Block Contact Map (L=2, N_b=30)")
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
    ("CI2", "../tests/data/CI2.pdb", "../tests/data/CI2_stride.txt", None, 2),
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
# Notebook 3: Multi-domain AdK + Gillespie KMC transition-path sampling
# ---------------------------------------------------------------------------
nb3_cells = [
    md(
        """
# 3. Multi-Domain Folding Mechanisms and Transition-Path Kinetics

This notebook demonstrates two advanced `pyWSME` capabilities:
1. **Multi-domain folding of *E. coli* Adenylate Kinase (`4AKE`, 214 aa)**: 2D $(n_N, n_C)$ free-energy landscape, sequential domain folding pathway $p_i(n)$, and temperature-dependent landscape tilting.
2. **Continuous-time Gillespie KMC transition-path sampling** on CI2: transition-path time distribution $P(t_{\\mathrm{TP}})$, secondary-structure formation order fractions, and time-rescaled residue folding profiles.
"""
    ),
    code(
        """
import numpy as np
import matplotlib.pyplot as plt
from pywsme import WSMEModel, apply_publication_style

apply_publication_style()
adk = WSMEModel.from_pdb("../tests/data/4AKE.pdb", chain="A", block_size="auto")
t_m_adk, _, _ = adk.find_melting_temperature(method="dsawl", level="block")
res_adk = adk.solve("dsawl", level="block", temperature=t_m_adk, compute_pathway=True, compute_2d=True)
print(f"Adenylate Kinase: {adk.structure.n_res} aa -> {adk.contact_map.n_blocks} blocks (L={adk.contact_map.block_size}), Tm = {t_m_adk:.2f} K")
"""
    ),
    md("## 3.1 Adenylate Kinase 2D Landscape, Domain Pathway, and Temperature Tilting"),
    code(
        """
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))

res_adk.plot_fes_2d(ax=axes[0], vmax=35.0, title=f"A  AdK 2D FES ($T_m={t_m_adk:.0f}$ K)")
res_adk.plot_pathway(ax=axes[1], title="B  AdK Pathway $p_i(n/N_b)$")
for y_bnd in (30, 59, 122, 159):
    axes[1].axhline(y_bnd, color="white", ls="--", lw=0.8, alpha=0.85)
axes[1].text(0.05, 44, "AMPbd", color="white", fontsize=8, fontweight="bold")
axes[1].text(0.05, 140, "LID", color="white", fontsize=8, fontweight="bold")

# Panel C: Temperature-dependent 1D FES tilting
for T_off, col in [(-15, "#1F77B4"), (0, "#C0392B"), (+15, "#7F8C8D")]:
    rT = adk.solve("dsawl", level="block", temperature=t_m_adk + T_off, compute_pathway=False, compute_2d=False)
    axes[2].plot(rT.rc_fraction, rT.fes_1d, label=f"T = {t_m_adk+T_off:.0f} K", color=col, lw=1.8)
axes[2].set_xlim(0, 1)
axes[2].set_ylim(-1, 60)
axes[2].set_xlabel("Fraction of native blocks ($n/N_b$)")
axes[2].set_ylabel(r"Free energy (kJ mol$^{-1}$)")
axes[2].set_title("C  Temperature Tilting of AdK FES")
axes[2].spines["top"].set_visible(False)
axes[2].spines["right"].set_visible(False)
axes[2].legend(frameon=False)

plt.tight_layout()
plt.show()
"""
    ),
    md("## 3.2 Gillespie KMC Transition-Path Sampling on CI2"),
    code(
        """
ci2 = WSMEModel.from_pdb("../tests/data/CI2.pdb", stride_path="../tests/data/CI2_stride.txt", block_size=3)
t_m_ci2, _, _ = ci2.find_melting_temperature(method="dsawl", level="block")

tp = ci2.simulate_transition_paths(
    level="block",
    temperature=t_m_ci2,
    n_paths=25,
    max_steps=120_000,
    seed=42,
)
print(f"Collected {tp.n_paths} transition paths at T = {tp.temperature:.1f} K")
print("Detected SS elements:", [(e.index, e.ss_type, e.start+1, e.end+1) for e in tp.elements])
print("Top folding mechanisms:", sorted(tp.mechanism_fractions.items(), key=lambda kv: -kv[1])[:5])

fig = tp.plot_summary(title=f"CI2 Gillespie KMC Transition Paths (N_TP = {tp.n_paths}, T = {t_m_ci2:.1f} K)")
plt.show()
"""
    ),
]

if __name__ == "__main__":
    write_nb("01_quickstart_ci2.ipynb", nb1_cells)
    write_nb("02_comparing_wsme_solvers.ipynb", nb2_cells)
    write_nb("03_multidomain_and_kinetics.ipynb", nb3_cells)
    print("All 3 notebooks built and executed successfully!")
