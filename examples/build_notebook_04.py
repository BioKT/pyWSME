"""Build and execute Notebook 4: Fitting Experimental DSC Heat Capacity Cp(T)."""

from pathlib import Path
import subprocess
import sys

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
EX_DIR = ROOT / "examples"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


cells = [
    md(
        """
# 4. Fitting Differential Scanning Calorimetry ($C_p$) with `pyWSME`

Differential scanning calorimetry (DSC) measures the excess molar heat capacity $C_p(T)$, which is uniquely connected directly to the statistical-mechanical partition function $Z(T)$ without requiring any auxiliary spectroscopic probe model:
$$C_p^{\\mathrm{ex}}(T) = T \\frac{\\partial^2 \\big(R T \\ln Z(T)\\big)}{\\partial T^2}.$$

In this tutorial, we demonstrate how to calibrate `pyWSME` energetics ($\\varepsilon_{\\mathrm{vdW}}$ and $\\Delta S$) directly against heat capacity profiles across **three contrasting folding regimes**:

1. **Villin HP35 (`1YRF`, 35 aa)** — Fast-folding, low-barrier three-helix bundle; experimental DSC digitized from Henry, Best & Eaton (*PNAS*, 2013, Fig. 2C).
2. **pfACBP (`pfACBP16mod1.pdb`, 90 aa)** — *"Quite two-state-like without being two-state"*; experimental DSC (`A16.dat`) with measurement uncertainties from Naganathan *et al.* (*Biochemistry*, 2023, `10.1021/acs.biochem.3c00449`).
3. **CI2 I76V (`CI2.pdb`, 65 aa)** — Canonical cooperative two-state folder; experimental baseline-subtracted DSC excess $C_p^{\\mathrm{ex}}(T)$ of the I76V mutant ($T_m = 65.2\\,^\\circ\\mathrm{C}$, $\\Delta H_{\\mathrm{cal}} = 61.9\\text{ kcal mol}^{-1}$) digitized from Jackson & Fersht (*Biochemistry*, 1993, Fig. 3B).
"""
    ),
    code(
        """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from pywsme import WSMEModel, WSMEParameters, apply_publication_style

apply_publication_style()


def fit_dsc_cp(
    model,
    T_exp,
    cp_exp_kj,
    cp_err_kj=None,
    *,
    method="exact",
    level="residue",
    baseline_mode="two_line",
    n_grid=39,
):
    '''Fit WSME (vdw_energy, delta_s) to experimental DSC Cp(T) via variable projection.

    Linear baseline terms are solved analytically at each step via weighted least
    squares, so scipy.optimize.least_squares only optimizes the 2 nonlinear WSME
    thermodynamic parameters (vdw_energy, delta_s).
    '''
    T_peak = float(T_exp[np.argmax(cp_exp_kj)])
    # Step 1: anchor vdw_energy so initial Tm sits right on the experimental DSC peak
    eps_init, _, _ = model.calibrate_vdw_energy(
        target_tm=T_peak, method=method, level=level, tol=1e-4
    )
    T_grid = np.linspace(float(T_exp.min()) - 3.0, float(T_exp.max()) + 3.0, n_grid)
    w = np.ones_like(cp_exp_kj) if cp_err_kj is None else 1.0 / np.asarray(cp_err_kj)
    T0 = 300.0

    def _eval(vdw, ds):
        model.params.vdw_energy = float(vdw)
        model.params.delta_s = float(ds)
        model.update_entropies()
        log_z = np.empty_like(T_grid)
        p_f = np.empty_like(T_grid)
        for i, T in enumerate(T_grid):
            res = model.solve(
                method, level=level, temperature=float(T), compute_pathway=False, compute_2d=False
            )
            log_z[i] = res.log_z
            p_f[i] = res.analyze(gas_constant=model.params.gas_constant).p_folded
        free_e = model.params.gas_constant * T_grid * log_z
        cp_ex = T_grid * np.gradient(np.gradient(free_e, T_grid), T_grid)

        cp_ex_e = np.interp(T_exp, T_grid, cp_ex)
        pf_e = np.interp(T_exp, T_grid, p_f)
        pu_e = 1.0 - pf_e
        if baseline_mode == "none":
            return cp_ex_e, cp_ex, np.array([])
        if baseline_mode == "step":
            X_e = np.column_stack([np.ones_like(pu_e), pu_e])
            X_g = np.column_stack([np.ones_like(p_f), 1.0 - p_f])
        else:
            dT_e = T_exp - T0
            dT_g = T_grid - T0
            X_e = np.column_stack([pf_e, pf_e * dT_e, pu_e, pu_e * dT_e])
            X_g = np.column_stack([p_f, p_f * dT_g, 1.0 - p_f, (1.0 - p_f) * dT_g])

        coef, _, _, _ = np.linalg.lstsq(X_e * w[:, None], (cp_exp_kj - cp_ex_e) * w, rcond=None)
        return cp_ex_e + X_e @ coef, cp_ex + X_g @ coef, coef

    opt = least_squares(
        lambda th: (_eval(th[0], th[1])[0] - cp_exp_kj) * w,
        x0=[eps_init, model.params.delta_s],
        bounds=([-0.25, -0.035], [-0.02, -0.004]),
        xtol=1e-4,
        ftol=1e-4,
    )
    cp_at_exp, cp_on_grid, coef = _eval(*opt.x)
    r2 = 1.0 - np.sum((cp_at_exp - cp_exp_kj) ** 2) / np.sum((cp_exp_kj - cp_exp_kj.mean()) ** 2)
    chi2 = float(np.mean(((cp_at_exp - cp_exp_kj) * w) ** 2))
    return {
        "vdw_J_mol": opt.x[0] * 1000.0,
        "ds_J_mol_K": opt.x[1] * 1000.0,
        "T_peak": T_peak,
        "T_grid": T_grid,
        "cp_grid": cp_on_grid,
        "r2": r2,
        "chi2_red": chi2,
        "baseline_coef": coef,
    }
"""
    ),
    md("## 4.1 Example 1: Villin HP35 (`1YRF`, Henry, Best & Eaton 2013)"),
    code(
        """
dsc_villin = pd.read_csv("data/henry2013_fig2c_dsc.csv")
T_vil = dsc_villin["T_K"].to_numpy()
cp_vil = dsc_villin["excess_Cp_kJ_mol_K"].to_numpy()

m_vil = WSMEModel.from_pdb(
    "../tests/data/1YRF.pdb", pH=5.0, block_size=1, params=WSMEParameters(delta_cp=0.0)
)
fit_vil = fit_dsc_cp(m_vil, T_vil, cp_vil, method="exact", level="residue", baseline_mode="step", n_grid=51)
res_vil_tm = m_vil.solve("exact", level="residue", temperature=fit_vil["T_peak"], compute_pathway=False, compute_2d=False)
met_vil = res_vil_tm.analyze()

print(f"Villin HP35 (1YRF, {m_vil.structure.n_res} aa): vdw = {fit_vil['vdw_J_mol']:.2f} J/mol, dS = {fit_vil['ds_J_mol_K']:.2f} J/(mol K)")
print(f"  DSC R^2 = {fit_vil['r2']:.4f}, barrier at {fit_vil['T_peak']:.1f} K = {met_vil.barrier_kj:.2f} kJ/mol ({met_vil.barrier_kt:.2f} RT)")
"""
    ),
    md("## 4.2 Example 2: pfACBP (`pfACBP16mod1.pdb`, *Biochemistry* 2023 `A16.dat`)"),
    code(
        """
dat_acbp = np.loadtxt("data/pfACBP_A16_dsc.dat")
T_acbp, cp_acbp, err_acbp = dat_acbp[:, 0], dat_acbp[:, 1], dat_acbp[:, 2]

# Block-WSME (L=2) with DSAw/L captures long-range N-C helix-1/helix-4 packing in pfACBP
m_acbp = WSMEModel.from_pdb(
    "../tests/data/pfACBP16mod1.pdb", chain="A", block_size=2, params=WSMEParameters(delta_cp=0.0)
)
fit_acbp = fit_dsc_cp(
    m_acbp, T_acbp, cp_acbp, err_acbp, method="dsawl", level="block", baseline_mode="two_line", n_grid=37
)
res_acbp_tm = m_acbp.solve("dsawl", level="block", temperature=fit_acbp["T_peak"], compute_pathway=False, compute_2d=False)
met_acbp = res_acbp_tm.analyze()

print(f"pfACBP ({m_acbp.structure.n_res} aa, N_b={m_acbp.contact_map.n_blocks}): vdw = {fit_acbp['vdw_J_mol']:.2f} J/mol, dS = {fit_acbp['ds_J_mol_K']:.2f} J/(mol K)")
print(f"  DSC R^2 = {fit_acbp['r2']:.4f}, reduced chi^2 = {fit_acbp['chi2_red']:.2f}")
print(f"  At Tm = {fit_acbp['T_peak']:.1f} K: barrier = {met_acbp.barrier_kj:.2f} kJ/mol ({met_acbp.barrier_kt:.2f} RT)")
"""
    ),
    md("## 4.3 Example 3: CI2 I76V (`CI2.pdb`, Jackson & Fersht 1993 Fig. 3B)"),
    code(
        """
dsc_ci2 = pd.read_csv("data/jackson1993_ci2_i76v_dsc.csv")
T_ci2 = dsc_ci2["T_K"].to_numpy()
cp_ci2 = dsc_ci2["excess_Cp_kJ_mol_K"].to_numpy()

# WT CI2 structure used as template for the conservative core mutant I76V (pH 3.0 -> protonated His)
m_ci2 = WSMEModel.from_pdb(
    "../tests/data/CI2.pdb",
    stride_path="../tests/data/CI2_stride.txt",
    pH=3.0,
    block_size=1,
    params=WSMEParameters(delta_cp=0.0),
)
# Subtract the unfolded-state heat-capacity step (matching Jackson & Fersht Fig. 3A interpolative baseline)
fit_ci2 = fit_dsc_cp(
    m_ci2, T_ci2, cp_ci2, method="exact", level="residue", baseline_mode="step", n_grid=51
)
res_ci2_tm = m_ci2.solve(
    "exact", level="residue", temperature=fit_ci2["T_peak"], compute_pathway=False, compute_2d=False
)
met_ci2 = res_ci2_tm.analyze()

print(f"CI2 I76V ({m_ci2.structure.n_res} aa): vdw = {fit_ci2['vdw_J_mol']:.2f} J/mol, dS = {fit_ci2['ds_J_mol_K']:.2f} J/(mol K)")
print(f"  DSC R^2 = {fit_ci2['r2']:.4f}, barrier at {fit_ci2['T_peak']:.1f} K = {met_ci2.barrier_kj:.2f} kJ/mol ({met_ci2.barrier_kt:.2f} RT)")
"""
    ),
    md("## 4.4 Side-by-Side Comparison: Calorimetric $C_p(T)$ Fits vs. Underlying 1D Free-Energy Landscapes"),
    code(
        """
fig, axes = plt.subplots(2, 3, figsize=(11.4, 6.2))

# --- Row 1: Experimental DSC Cp(T) fits ---
# A: Villin HP35
ax = axes[0, 0]
ax.scatter(T_vil, cp_vil, color="#C0392B", s=22, zorder=3, label="Experiment (Henry 2013)")
ax.plot(fit_vil["T_grid"], fit_vil["cp_grid"], color="black", lw=1.9, label=f"pyWSME ($R^2={fit_vil['r2']:.3f}$)")
ax.set_xlabel("Temperature (K)")
ax.set_ylabel(r"$C_p^{\mathrm{ex}}$ (kJ mol$^{-1}$ K$^{-1}$)")
ax.set_title("A  Villin HP35 (35 aa, low barrier)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=7.8)

# B: pfACBP
ax = axes[0, 1]
ax.errorbar(T_acbp, cp_acbp, yerr=err_acbp, fmt="o", color="#C0392B", ms=3.5, elinewidth=0.8, capsize=1.5, zorder=3, label="Experiment (A16.dat)")
ax.plot(fit_acbp["T_grid"], fit_acbp["cp_grid"], color="black", lw=1.9, zorder=4, label=f"pyWSME ($R^2={fit_acbp['r2']:.3f}$, $\\chi^2_r={fit_acbp['chi2_red']:.2f}$)")
ax.set_xlabel("Temperature (K)")
ax.set_ylabel(r"$C_p$ (kJ mol$^{-1}$ K$^{-1}$)")
ax.set_title("B  pfACBP (90 aa, two-state-like)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=7.8)

# C: CI2 I76V
ax = axes[0, 2]
ax.scatter(T_ci2, cp_ci2, color="#C0392B", s=20, zorder=3, label="Experiment (Jackson 1993)")
ax.plot(fit_ci2["T_grid"], fit_ci2["cp_grid"], color="black", lw=1.9, zorder=4, label=f"pyWSME ($R^2={fit_ci2['r2']:.3f}$)")
ax.set_xlabel("Temperature (K)")
ax.set_ylabel(r"$C_p^{\mathrm{ex}}$ (kJ mol$^{-1}$ K$^{-1}$)")
ax.set_title("C  CI2 I76V (65 aa, cooperative two-state)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=7.8)

# --- Row 2: Corresponding 1D FES at Tm ---
for col, (res_tm, met, lbl, colr) in enumerate([
    (res_vil_tm, met_vil, f"D  Villin FES at {fit_vil['T_peak']:.0f} K ($\\Delta G^\\ddagger={met_vil.barrier_kt:.1f}\\,RT$)", "#C0392B"),
    (res_acbp_tm, met_acbp, f"E  pfACBP FES at {fit_acbp['T_peak']:.0f} K ($\\Delta G^\\ddagger={met_acbp.barrier_kt:.1f}\\,RT$)", "#8E44AD"),
    (res_ci2_tm, met_ci2, f"F  CI2 I76V FES at {fit_ci2['T_peak']:.0f} K ($\\Delta G^\\ddagger={met_ci2.barrier_kt:.1f}\\,RT$)", "#1F77B4"),
]):
    ax = axes[1, col]
    ax.plot(res_tm.rc_fraction, res_tm.fes_1d, color=colr, lw=2.0)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=-0.5)
    ax.set_xlabel("Fraction of native units ($n / N$)")
    if col == 0:
        ax.set_ylabel(r"Free energy at $T_m$ (kJ mol$^{-1}$)")
    ax.set_title(lbl, loc="left", fontweight="bold", fontsize=9.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
"""
    ),
    md(
        """
## 4.5 Flavored vs. Uniform Entropic Costs (`entropy_mode`)

By default (`entropy_mode="flavored"`), `pyWSME` follows the sequence- and secondary-structure-dependent entropic scheme of Gopi *et al.* (2019): zero entropic penalty for Pro, $\\Delta S$ for structured helix/strand/$3_{10}$-helix residues (STRIDE/DSSP `H`/`E`/`G`), and $\\Delta S + \\Delta\\Delta S$ for Gly and coil/turn residues.

Users can also select a fixed entropic cost for all residues via `WSMEParameters(entropy_mode="uniform")`. Below we compare both entropy flavors when fitting the CI2 I76V DSC profile.
"""
    ),
    code(
        """
m_ci2_uni = WSMEModel.from_pdb(
    "../tests/data/CI2.pdb",
    stride_path="../tests/data/CI2_stride.txt",
    pH=3.0,
    block_size=1,
    params=WSMEParameters(delta_cp=0.0, entropy_mode="uniform"),
)
fit_ci2_uni = fit_dsc_cp(
    m_ci2_uni, T_ci2, cp_ci2, method="exact", level="residue", baseline_mode="step", n_grid=51
)
res_ci2_uni_tm = m_ci2_uni.solve(
    "exact", level="residue", temperature=fit_ci2_uni["T_peak"], compute_pathway=False, compute_2d=False
)
met_ci2_uni = res_ci2_uni_tm.analyze()

print(
    f"CI2 I76V flavored: vdw = {fit_ci2['vdw_J_mol']:.2f} J/mol, "
    f"dS = {fit_ci2['ds_J_mol_K']:.2f} J/(mol K), R^2 = {fit_ci2['r2']:.4f}, "
    f"barrier = {met_ci2.barrier_kt:.2f} RT"
)
print(
    f"CI2 I76V uniform : vdw = {fit_ci2_uni['vdw_J_mol']:.2f} J/mol, "
    f"dS = {fit_ci2_uni['ds_J_mol_K']:.2f} J/(mol K), R^2 = {fit_ci2_uni['r2']:.4f}, "
    f"barrier = {met_ci2_uni.barrier_kt:.2f} RT"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.4))
ax1.scatter(T_ci2, cp_ci2, color="#C0392B", s=20, zorder=3, label="Experiment (Jackson 1993)")
ax1.plot(
    fit_ci2["T_grid"],
    fit_ci2["cp_grid"],
    color="black",
    lw=1.9,
    label=f"Flavored ($R^2={fit_ci2['r2']:.3f}$)",
)
ax1.plot(
    fit_ci2_uni["T_grid"],
    fit_ci2_uni["cp_grid"],
    color="#1F77B4",
    ls="--",
    lw=1.9,
    label=f"Uniform ($R^2={fit_ci2_uni['r2']:.3f}$)",
)
ax1.set_xlabel("Temperature (K)")
ax1.set_ylabel(r"$C_p^{\\mathrm{ex}}$ (kJ mol$^{-1}$ K$^{-1}$)")
ax1.set_title("A  CI2 I76V DSC: Flavored vs. Uniform Entropy", loc="left", fontweight="bold", fontsize=9.2)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=False, fontsize=7.8)

ax2.plot(
    res_ci2_tm.rc_fraction,
    res_ci2_tm.fes_1d,
    color="black",
    lw=1.9,
    label=f"Flavored ($\\Delta G^\\ddagger={met_ci2.barrier_kt:.1f}\\,RT$)",
)
ax2.plot(
    res_ci2_uni_tm.rc_fraction,
    res_ci2_uni_tm.fes_1d,
    color="#1F77B4",
    ls="--",
    lw=1.9,
    label=f"Uniform ($\\Delta G^\\ddagger={met_ci2_uni.barrier_kt:.1f}\\,RT$)",
)
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(bottom=-0.5)
ax2.set_xlabel("Fraction of native residues ($n / N$)")
ax2.set_ylabel(r"Free energy at $T_m$ (kJ mol$^{-1}$)")
ax2.set_title(f"B  1D FES at {fit_ci2['T_peak']:.0f} K", loc="left", fontweight="bold", fontsize=9.2)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.legend(frameon=False, fontsize=7.8)

plt.tight_layout()
plt.show()
"""
    ),
]


if __name__ == "__main__":
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    out_path = EX_DIR / "04_fitting_dsc_heat_capacity.ipynb"
    with open(out_path, "w") as fh:
        nbf.write(nb, fh)
    print(f"Executing {out_path.name} ...")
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
            "--ExecutePreprocessor.timeout=240",
            str(out_path),
        ],
        check=True,
    )
    print("OK:", out_path.name)
