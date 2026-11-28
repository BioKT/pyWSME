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

Differential scanning calorimetry (DSC) measures the molar heat capacity $C_p(T)$, which is uniquely connected directly to the statistical-mechanical partition function $Z(T)$ without requiring any auxiliary spectroscopic probe model:
$$C_p^{\\mathrm{ex}}(T) = T \\frac{\\partial^2 \\big(R T \\ln Z(T)\\big)}{\\partial T^2}.$$

In this tutorial, we calibrate `pyWSME` energetics ($\\varepsilon_{\\mathrm{vdW}}$ and $\\Delta S$) directly against experimental heat capacity profiles (with unsubtracted physical $\\Delta C_p$ baselines where high-$T$ $C_p >$ low-$T$ $C_p$) across **two contrasting folding regimes** using a **single consistent protocol** — block-WSME ($L=2$, MDTraj DSSP secondary structure) solved with both the loop-closure approximation (**SSA+DSA+DSAw/L**, `method="dsawl"`) and the **Exact $2^N$** transfer-matrix solution (`method="exact"`):

1. **Villin HP35 (`1YRF`, 35 aa)** — Fast-folding, low-barrier three-helix bundle; experimental DSC digitized from Henry, Best & Eaton (*PNAS*, 2013, Fig. 2C).
2. **pfACBP (`pfACBP16mod1.pdb`, 90 aa)** — *"Quite two-state-like without being two-state"*; experimental DSC (`A16.dat`) with measurement uncertainties from Dani *et al.* (*Biochemistry*, 2023, `10.1021/acs.biochem.3c00449`).

Below each fitted heat-capacity profile and 1D free-energy surface, we also plot the residue-resolved folding probability map **$F_{\\mathrm{path}}$** ($p_i(n)$ as a function of the reaction coordinate $n/N_b$) so the folding mechanism can be read off directly.
"""
    ),
    code(
        """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from pywsme import WSMEModel, WSMEParameters, apply_publication_style
from pywsme.plotting import FOLDING_CMAP

apply_publication_style()


def fit_dsc_cp(
    model,
    T_exp,
    cp_exp_kj,
    cp_err_kj=None,
    *,
    method="dsawl",
    level="block",
    baseline_mode="two_line",
    t_pad=25.0,
    n_grid=55,
):
    '''Fit WSME (vdw_energy, delta_s) to experimental DSC Cp(T) via variable projection.

    The temperature grid is extended by ``t_pad`` K on both sides of the experimental
    range before taking the second derivative via CubicSpline to eliminate boundary
    extrapolation artifacts. Linear baseline terms are solved analytically at each
    step via weighted least squares, so scipy.optimize.least_squares only optimizes
    the 2 nonlinear WSME thermodynamic parameters (vdw_energy, delta_s).
    '''
    T_peak = float(T_exp[np.argmax(cp_exp_kj)])
    # Step 1: anchor vdw_energy so initial Tm sits right on the experimental DSC peak
    eps_init, _, _ = model.calibrate_vdw_energy(
        target_tm=T_peak, method=method, level=level, tol=1e-4
    )
    T_grid = np.linspace(
        max(220.0, float(T_exp.min()) - t_pad),
        float(T_exp.max()) + t_pad,
        n_grid,
    )
    T_plot_mask = (T_grid >= float(T_exp.min()) - 3.0) & (
        T_grid <= float(T_exp.max()) + 3.0
    )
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
        cp_ex = T_grid * CubicSpline(T_grid, free_e)(T_grid, 2)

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
    res_tm = model.solve(
        method, level=level, temperature=T_peak, compute_pathway=True, compute_2d=False
    )
    met_tm = res_tm.analyze(gas_constant=model.params.gas_constant)
    return {
        "method": method,
        "level": level,
        "vdw_J_mol": opt.x[0] * 1000.0,
        "ds_J_mol_K": opt.x[1] * 1000.0,
        "T_peak": T_peak,
        "T_grid": T_grid[T_plot_mask],
        "cp_grid": cp_on_grid[T_plot_mask],
        "r2": r2,
        "chi2_red": chi2,
        "baseline_coef": coef,
        "res_tm": res_tm,
        "met_tm": met_tm,
    }
"""
    ),
    md("## 4.1 Example 1: Villin HP35 (`1YRF`, Henry, Best & Eaton 2013)"),
    code(
        """
dsc_villin = pd.read_csv("data/henry2013_fig2c_dsc.csv")
T_vil = dsc_villin["T_K"].to_numpy()
cp_vil = dsc_villin["excess_Cp_kJ_mol_K"].to_numpy()

fits_vil = {}
for meth in ("dsawl", "exact"):
    m_vil = WSMEModel.from_pdb(
        "../tests/data/1YRF.pdb", pH=5.0, block_size=2
    )
    fits_vil[meth] = fit_dsc_cp(
        m_vil, T_vil, cp_vil, method=meth, level="block", baseline_mode="two_line"
    )
    f = fits_vil[meth]
    print(
        f"Villin HP35 [block L=2 | {meth:5s}]: vdw = {f['vdw_J_mol']:6.2f} J/mol, "
        f"dS = {f['ds_J_mol_K']:6.2f} J/(mol K), R^2 = {f['r2']:.4f}, "
        f"barrier = {f['met_tm'].barrier_kt:.2f} RT"
    )
"""
    ),
    md("## 4.2 Example 2: pfACBP (`pfACBP16mod1.pdb`, *Biochemistry* 2023 `A16.dat`)"),
    code(
        """
dat_acbp = np.loadtxt("data/pfACBP_A16_dsc.dat")
T_acbp, cp_acbp, err_acbp = dat_acbp[:, 0], dat_acbp[:, 1], dat_acbp[:, 2]

fits_acbp = {}
for meth in ("dsawl", "exact"):
    m_acbp = WSMEModel.from_pdb(
        "../tests/data/pfACBP16mod1.pdb", chain="A", block_size=2
    )
    fits_acbp[meth] = fit_dsc_cp(
        m_acbp, T_acbp, cp_acbp, err_acbp, method=meth, level="block", baseline_mode="two_line"
    )
    f = fits_acbp[meth]
    print(
        f"pfACBP      [block L=2 | {meth:5s}]: vdw = {f['vdw_J_mol']:6.2f} J/mol, "
        f"dS = {f['ds_J_mol_K']:6.2f} J/(mol K), R^2 = {f['r2']:.4f}, "
        f"chi^2_r = {f['chi2_red']:.2f}, barrier = {f['met_tm'].barrier_kt:.2f} RT"
    )
"""
    ),
    md("## 4.3 Side-by-Side Comparison: DSC Fits, 1D FES, and Residue Folding Pathways ($F_{\\mathrm{path}}$)"),
    code(
        """
summary_rows = []
for pname, fdict in [("Villin HP35", fits_vil), ("pfACBP", fits_acbp)]:
    for meth in ("dsawl", "exact"):
        f = fdict[meth]
        summary_rows.append({
            "Protein": pname,
            "Solver (L=2)": "SSA+DSA+DSAw/L" if meth == "dsawl" else "Exact 2^N",
            "vdW (J/mol)": round(f["vdw_J_mol"], 2),
            "dS (J/mol/K)": round(f["ds_J_mol_K"], 2),
            "R^2": round(f["r2"], 4),
            "Barrier (RT)": round(f["met_tm"].barrier_kt, 2),
        })
display(pd.DataFrame(summary_rows))

fig, axes = plt.subplots(3, 2, figsize=(8.8, 8.8), gridspec_kw={"height_ratios": [1.0, 1.0, 1.05]})

datasets = [
    ("A  Villin HP35 (35 aa, low barrier)", T_vil, cp_vil, None, fits_vil, r"$C_p^{\mathrm{ex}}$ (kJ mol$^{-1}$ K$^{-1}$)", "C", "E"),
    ("B  pfACBP (90 aa, two-state-like)", T_acbp, cp_acbp, err_acbp, fits_acbp, r"$C_p$ (kJ mol$^{-1}$ K$^{-1}$)", "D", "F"),
]

im_last = None
for col, (title, T_e, cp_e, err_e, fdict, ylabel, fes_tag, path_tag) in enumerate(datasets):
    # Row 1: DSC Cp(T) fit
    ax = axes[0, col]
    if err_e is not None:
        ax.errorbar(T_e, cp_e, yerr=err_e, fmt="o", color="#C0392B", ms=3.5, elinewidth=0.8, capsize=1.5, zorder=3, label="Experiment")
    else:
        ax.scatter(T_e, cp_e, color="#C0392B", s=20, zorder=3, label="Experiment")

    f_wl = fdict["dsawl"]
    f_ex = fdict["exact"]
    ax.plot(f_wl["T_grid"], f_wl["cp_grid"], color="black", lw=1.9, zorder=4, label=f"DSAw/L ($R^2={f_wl['r2']:.3f}$)")
    ax.plot(f_ex["T_grid"], f_ex["cp_grid"], color="#1F77B4", ls="--", lw=1.7, zorder=5, label=f"Exact $2^N$ ($R^2={f_ex['r2']:.3f}$)")
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=9.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=7.6)

    # Row 2: Corresponding 1D FES at Tm
    ax2 = axes[1, col]
    ax2.plot(
        f_wl["res_tm"].rc_fraction,
        f_wl["res_tm"].fes_1d,
        color="black",
        lw=2.0,
        label=f"DSAw/L ($\\Delta G^\\ddagger={f_wl['met_tm'].barrier_kt:.1f}\\,RT$)",
    )
    ax2.plot(
        f_ex["res_tm"].rc_fraction,
        f_ex["res_tm"].fes_1d,
        color="#1F77B4",
        ls="--",
        lw=1.8,
        label=f"Exact $2^N$ ($\\Delta G^\\ddagger={f_ex['met_tm'].barrier_kt:.1f}\\,RT$)",
    )
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(bottom=-0.5)
    ax2.set_xlabel("Fraction of native blocks ($n / N_b$)")
    if col == 0:
        ax2.set_ylabel(r"Free energy at $T_m$ (kJ mol$^{-1}$)")
    ax2.set_title(f"{fes_tag}  1D FES at {f_wl['T_peak']:.0f} K", loc="left", fontweight="bold", fontsize=9.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.6)

    # Row 3: Residue folding probability map F_path = p_i(n) at Tm (DSAw/L)
    ax3 = axes[2, col]
    fpath = f_wl["res_tm"].folding_pathway
    n_res = fpath.shape[0]
    im_last = ax3.imshow(
        fpath,
        origin="lower",
        aspect="auto",
        extent=[0.0, 1.0, 0.5, n_res + 0.5],
        cmap=FOLDING_CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax3.set_xlim(0.0, 1.0)
    ax3.set_xlabel("Fraction of native blocks ($n / N_b$)")
    if col == 0:
        ax3.set_ylabel("Residue index")
    ax3.set_title(f"{path_tag}  Folding pathway $p_i(n)$ (DSAw/L)", loc="left", fontweight="bold", fontsize=9.2)

fig.subplots_adjust(left=0.09, right=0.90, top=0.95, bottom=0.06, hspace=0.36, wspace=0.26)
cax = fig.add_axes([0.92, 0.06, 0.02, 0.25])
cb = fig.colorbar(im_last, cax=cax)
cb.set_ticks([0.0, 0.5, 1.0])
cb.set_label(r"$p_i(n)$")
plt.show()
"""
    ),
    md(
        """
## 4.4 Flavored vs. Uniform Entropic Costs (`entropy_mode`)

By default (`entropy_mode="flavored"`), `pyWSME` follows the sequence- and secondary-structure-dependent entropic scheme of Gopi *et al.* (2019): zero entropic penalty for Pro, $\\Delta S$ for structured helix/strand/$3_{10}$-helix residues (DSSP `H`/`E`/`G`), and $\\Delta S + \\Delta\\Delta S$ for Gly and coil/turn residues.

Users can also select a fixed entropic cost for all residues via `WSMEParameters(entropy_mode="uniform")`. Below we compare both entropy flavors when fitting the `pfACBP` DSC profile with block `dsawl` ($L=2$).
"""
    ),
    code(
        """
m_acbp_uni = WSMEModel.from_pdb(
    "../tests/data/pfACBP16mod1.pdb",
    chain="A",
    block_size=2,
    params=WSMEParameters(entropy_mode="uniform"),
)
fit_acbp_uni = fit_dsc_cp(
    m_acbp_uni, T_acbp, cp_acbp, err_acbp, method="dsawl", level="block", baseline_mode="two_line"
)
fit_acbp_flv = fits_acbp["dsawl"]

print(
    f"pfACBP flavored (block dsawl): vdw = {fit_acbp_flv['vdw_J_mol']:.2f} J/mol, "
    f"dS = {fit_acbp_flv['ds_J_mol_K']:.2f} J/(mol K), R^2 = {fit_acbp_flv['r2']:.4f}, "
    f"chi^2_r = {fit_acbp_flv['chi2_red']:.2f}, barrier = {fit_acbp_flv['met_tm'].barrier_kt:.2f} RT"
)
print(
    f"pfACBP uniform  (block dsawl): vdw = {fit_acbp_uni['vdw_J_mol']:.2f} J/mol, "
    f"dS = {fit_acbp_uni['ds_J_mol_K']:.2f} J/(mol K), R^2 = {fit_acbp_uni['r2']:.4f}, "
    f"chi^2_r = {fit_acbp_uni['chi2_red']:.2f}, barrier = {fit_acbp_uni['met_tm'].barrier_kt:.2f} RT"
)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.4))
ax1.errorbar(T_acbp, cp_acbp, yerr=err_acbp, fmt="o", color="#C0392B", ms=3.5, elinewidth=0.8, capsize=1.5, zorder=3, label="Experiment (Dani 2023)")
ax1.plot(
    fit_acbp_flv["T_grid"],
    fit_acbp_flv["cp_grid"],
    color="black",
    lw=1.9,
    label=f"Flavored ($R^2={fit_acbp_flv['r2']:.3f}$)",
)
ax1.plot(
    fit_acbp_uni["T_grid"],
    fit_acbp_uni["cp_grid"],
    color="#1F77B4",
    ls="--",
    lw=1.9,
    label=f"Uniform ($R^2={fit_acbp_uni['r2']:.3f}$)",
)
ax1.set_xlabel("Temperature (K)")
ax1.set_ylabel(r"$C_p$ (kJ mol$^{-1}$ K$^{-1}$)")
ax1.set_title("A  pfACBP DSC: Flavored vs. Uniform Entropy", loc="left", fontweight="bold", fontsize=9.2)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=False, fontsize=7.8)

ax2.plot(
    fit_acbp_flv["res_tm"].rc_fraction,
    fit_acbp_flv["res_tm"].fes_1d,
    color="black",
    lw=1.9,
    label=f"Flavored ($\\Delta G^\\ddagger={fit_acbp_flv['met_tm'].barrier_kt:.1f}\\,RT$)",
)
ax2.plot(
    fit_acbp_uni["res_tm"].rc_fraction,
    fit_acbp_uni["res_tm"].fes_1d,
    color="#1F77B4",
    ls="--",
    lw=1.9,
    label=f"Uniform ($\\Delta G^\\ddagger={fit_acbp_uni['met_tm'].barrier_kt:.1f}\\,RT$)",
)
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(bottom=-0.5)
ax2.set_xlabel("Fraction of native blocks ($n / N_b$)")
ax2.set_ylabel(r"Free energy at $T_m$ (kJ mol$^{-1}$)")
ax2.set_title(f"B  1D FES at {fit_acbp_flv['T_peak']:.0f} K", loc="left", fontweight="bold", fontsize=9.2)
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
            "--ExecutePreprocessor.timeout=300",
            str(out_path),
        ],
        check=True,
    )
    print("OK:", out_path.name)
