"""Build and execute Notebook 4: Fitting Experimental Data (Henry, Best & Eaton 2013)."""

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
# 4. Fitting Experimental Equilibrium and Kinetic Data: Villin HP35 (Henry, Best & Eaton, 2013)

A major strength of the WSME statistical-mechanical model is its ability to quantitatively explain heterogeneous experimental observables—differential scanning calorimetry (DSC), equilibrium fluorescence, and laser temperature-jump (T-jump) relaxation kinetics—using only a handful of physical parameters.

In this notebook, we use `pyWSME` together with `scipy.optimize` to fit the experimental dataset digitized directly from **Figure 2C, D, and E of Henry, Best & Eaton (*PNAS*, 2013, 110, 17880–17885)** for the wild-type villin headpiece subdomain (**PDB `1YRF`**, 35 aa):

1. **Differential Scanning Calorimetry (Fig. 2C):** Excess heat capacity $C_p^{\\mathrm{ex}}(T)$ across $288\\text{--}397\\text{ K}$.
2. **Equilibrium Tryptophan Fluorescence (Fig. 2D):** Quantum yield $\\Phi_{\\mathrm{Trp}}(T)$ monitoring native-state quenching of W23 by protonated H27 across $277\\text{--}357\\text{ K}$.
3. **Laser T-jump Relaxation Kinetics (Fig. 2E):** Observed relaxation rate $\\log_{10} k_{\\mathrm{relax}}(T) = \\log_{10}[k_f(T) + k_u(T)]$ across $297\\text{--}356\\text{ K}$.
"""
    ),
    code(
        """
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from pywsme import (
    WSMEModel,
    WSMEParameters,
    apply_publication_style,
    kramers_log_folding_rate,
)

apply_publication_style()

# Load digitized experimental datasets from Henry, Best & Eaton (2013) Fig. 2C, D, E
dsc_df = pd.read_csv("data/henry2013_fig2c_dsc.csv")
fluo_df = pd.read_csv("data/henry2013_fig2d_fluorescence.csv")
tjump_df = pd.read_csv("data/henry2013_fig2e_tjump.csv")

print(f"DSC:          {len(dsc_df)} pts, T = [{dsc_df['T_K'].min():.1f}, {dsc_df['T_K'].max():.1f}] K, peak Cp = {dsc_df['excess_Cp_kcal_mol_K'].max():.3f} kcal/(mol K)")
print(f"Fluorescence: {len(fluo_df)} pts, T = [{fluo_df['T_K'].min():.1f}, {fluo_df['T_K'].max():.1f}] K")
print(f"Laser T-jump: {len(tjump_df)} pts, T = [{tjump_df['T_K'].min():.1f}, {tjump_df['T_K'].max():.1f}] K")

# Build single-residue WSME model for WT Villin HP35 (PDB 1YRF, pH 5 as in fluorescence/DSC)
# Following Henry, Best & Eaton (2013), use temperature-independent contact energy (delta_cp = 0)
params = WSMEParameters(delta_cp=0.0)
model = WSMEModel.from_pdb("../tests/data/1YRF.pdb", pH=5.0, block_size=1, params=params)
print(f"Loaded 1YRF: {model.structure.n_res} residues, {int(model.contact_map.sr_contacts.sum())} heavy-atom contacts")
"""
    ),
    md(
        """
## 4.1 Joint Equilibrium Fit: DSC Excess Heat Capacity and Tryptophan Fluorescence

We simultaneously fit the two core WSME thermodynamic parameters—van der Waals contact energy $\\varepsilon_{\\mathrm{vdW}}$ and configurational entropy penalty $\\Delta S$ (keeping $\\Delta\\Delta S$ and $\\Delta C_p$ at their canonical values)—against:

- **DSC excess heat capacity** (Fig. 2C):
  $$C_p^{\\mathrm{ex}}(T) = T \\frac{\\partial^2 (RT \\ln Z)}{\\partial T^2} + \\Delta C_{p,\\mathrm{base}} \\, (1 - P_F(T))$$
  where the first term is the exact statistical-mechanical unfolding peak computed directly from `model.thermal_denaturation()` and $\\Delta C_{p,\\mathrm{base}}$ accounts for the post-transition native-to-unfolded heat-capacity step ($\\sim 0.3\\text{ kcal mol}^{-1}\\text{ K}^{-1}$ at 395 K).
- **Tryptophan fluorescence quantum yield** (Fig. 2D):
  $$\\Phi(T) = \\Phi_U(T) \\, \\big[1 - f_Q \\, p_{\\mathrm{W23}}(T)\\big], \\qquad \\Phi_U(T) = \\Phi_0 \\exp\\big(-a (T - 300)\\big)$$
  where $p_{\\mathrm{W23}}(T)$ is the equilibrium native folding probability of Trp23 (residue index 22) predicted directly by `pyWSME`!
"""
    ),
    code(
        """
KCAL_TO_KJ = 4.184

T_dsc = dsc_df["T_K"].to_numpy()
cp_exp_kcal = dsc_df["excess_Cp_kcal_mol_K"].to_numpy()

T_fluo = fluo_df["T_K"].to_numpy()
qy_exp = fluo_df["quantum_yield"].to_numpy()

# Fine temperature grid for smooth numerical differentiation of R*T*ln(Z)
T_grid = np.linspace(275.0, 405.0, 66)


def eval_equilibrium_model(vdw_energy, delta_s, dcp_base_kcal, phi0, a_slope, f_quench):
    model.params.vdw_energy = float(vdw_energy)
    model.params.delta_s = float(delta_s)
    model.log_z_res = model._compute_residue_entropies()

    log_z = np.empty_like(T_grid)
    p_f = np.empty_like(T_grid)
    p_w23 = np.empty_like(T_grid)

    for i, T in enumerate(T_grid):
        res = model.solve("exact", level="residue", temperature=float(T), compute_pathway=False, compute_2d=False)
        met = res.analyze(gas_constant=model.params.gas_constant)
        log_z[i] = res.log_z
        p_f[i] = met.p_folded
        # W23 is 0-based index 22 in 1YRF (residues 1..35)
        p_w23[i] = res.residue_prob[22]

    # Exact excess heat capacity from partition function: C_p = T * d^2(R T ln Z) / dT^2
    free_e = model.params.gas_constant * T_grid * log_z
    cp_peak_kj = T_grid * np.gradient(np.gradient(free_e, T_grid), T_grid)
    cp_pred_kcal = cp_peak_kj / KCAL_TO_KJ + dcp_base_kcal * (1.0 - p_f)

    # Fluorescence quantum yield using W23 native probability
    qy_pred = phi0 * np.exp(-a_slope * (T_grid - 300.0)) * (1.0 - f_quench * p_w23)
    return cp_pred_kcal, qy_pred, p_f, p_w23


def residuals_eq(theta):
    vdw, ds, dcp_b, phi0, a_s, f_q = theta
    cp_g, qy_g, _, _ = eval_equilibrium_model(vdw, ds, dcp_b, phi0, a_s, f_q)
    cp_at_exp = np.interp(T_dsc, T_grid, cp_g)
    qy_at_exp = np.interp(T_fluo, T_grid, qy_g)
    # Normalize residuals by experimental dynamic range so DSC and fluorescence contribute equally
    r_dsc = (cp_at_exp - cp_exp_kcal) / 0.10
    r_fluo = (qy_at_exp - qy_exp) / 0.0025
    return np.concatenate([r_dsc, r_fluo])


x0 = np.array([-0.095, -0.0155, 0.30, 0.045, 0.008, 0.30])
bounds = (
    [-0.25, -0.035, 0.0, 0.01, 0.0, 0.0],
    [-0.02, -0.005, 0.8, 0.15, 0.05, 0.9],
)
opt_eq = least_squares(residuals_eq, x0, bounds=bounds, xtol=1e-6, ftol=1e-6)
vdw_fit, ds_fit, dcp_b_fit, phi0_fit, a_fit, fq_fit = opt_eq.x

cp_fit_g, qy_fit_g, pf_fit_g, pw23_fit_g = eval_equilibrium_model(*opt_eq.x)

r2_dsc = 1.0 - np.sum((np.interp(T_dsc, T_grid, cp_fit_g) - cp_exp_kcal) ** 2) / np.sum((cp_exp_kcal - cp_exp_kcal.mean()) ** 2)
r2_fluo = 1.0 - np.sum((np.interp(T_fluo, T_grid, qy_fit_g) - qy_exp) ** 2) / np.sum((qy_exp - qy_exp.mean()) ** 2)

print("Fitted WSME thermodynamic parameters:")
print(f"  vdw_energy     = {vdw_fit*1000:.2f} J/mol per heavy-atom contact")
print(f"  delta_s        = {ds_fit*1000:.2f} J/(mol*K) per residue")
print(f"  dCp_baseline   = {dcp_b_fit:.3f} kcal/(mol*K)")
print(f"  Fluorescence   : phi0 = {phi0_fit:.4f}, a = {a_fit:.4f} K^-1, f_quench = {fq_fit:.3f}")
print(f"Goodness of fit: R^2(DSC) = {r2_dsc:.4f}, R^2(Fluorescence) = {r2_fluo:.4f}")
"""
    ),
    md(
        """
## 4.2 Kinetic Fit: Laser T-Jump Relaxation Rates (Fig. 2E)

Holding the thermodynamic parameters $(\\varepsilon_{\\mathrm{vdW}}, \\Delta S)$ **strictly fixed** from the equilibrium fit above, we compute the 1D diffusive Kramers/Szabo folding rate $k_f(T)$ and unfolding rate $k_u(T) = k_f(T) \\cdot P_U(T)/P_F(T)$ via `kramers_log_folding_rate()`. The observed relaxation rate is:
$$k_{\\mathrm{relax}}(T) = k_f(T) + k_u(T), \\qquad D_0(T) = D_{0,\\mathrm{ref}} \\exp\\!\\left[-\\frac{E_a}{R}\\left(\\frac{1}{T} - \\frac{1}{325}\\right)\\right]$$
fitting only the reference diffusion prefactor $\\log_{10} D_{0,\\mathrm{ref}}$ and Arrhenius activation energy $E_a$ (mirroring the single Arrhenius kinetic parameter $\\alpha(T)$ in Henry, Best & Eaton 2013 Fig. 2E).
"""
    ),
    code(
        """
T_kin = tjump_df["T_K"].to_numpy()
log10_k_exp = tjump_df["log10_k_relax_s_inv"].to_numpy()

# Lock fitted thermodynamic parameters
model.params.vdw_energy = float(vdw_fit)
model.params.delta_s = float(ds_fit)
model.log_z_res = model._compute_residue_entropies()

T_kin_grid = np.linspace(294.0, 360.0, 34)


def compute_unit_k_relax(temps):
    '''Compute dimensionless k_relax(T) / D0(T) from 1D Kramers diffusion on F(n).'''
    k_rel_unit = np.empty_like(temps)
    for i, T in enumerate(temps):
        res = model.solve("exact", level="residue", temperature=float(T), compute_pathway=False, compute_2d=False)
        met = res.analyze(gas_constant=model.params.gas_constant)
        ln_kf_unit = kramers_log_folding_rate(res, metrics=met, d0=1.0, gas_constant=model.params.gas_constant)
        kf_u = np.exp(ln_kf_unit)
        ku_u = kf_u * (met.p_unfolded / met.p_folded)
        k_rel_unit[i] = kf_u + ku_u
    return k_rel_unit


k_unit_exp = compute_unit_k_relax(T_kin)
k_unit_grid = compute_unit_k_relax(T_kin_grid)


def pred_log10_k(temps, k_unit, log10_d0_ref, ea_kj):
    R = model.params.gas_constant
    log10_d0 = log10_d0_ref - (ea_kj / (R * np.log(10.0))) * (1.0 / temps - 1.0 / 325.0)
    return log10_d0 + np.log10(k_unit)


opt_kin = least_squares(
    lambda th: pred_log10_k(T_kin, k_unit_exp, th[0], th[1]) - log10_k_exp,
    x0=[8.0, 20.0],
    bounds=([4.0, 0.0], [12.0, 120.0]),
)
log10_d0_fit, ea_fit = opt_kin.x
log10_k_fit_grid = pred_log10_k(T_kin_grid, k_unit_grid, log10_d0_fit, ea_fit)
log10_k_fit_exp = pred_log10_k(T_kin, k_unit_exp, log10_d0_fit, ea_fit)
rmse_kin = float(np.sqrt(np.mean((log10_k_fit_exp - log10_k_exp) ** 2)))

print(f"Fitted kinetic parameters: D0(325 K) = {10**log10_d0_fit:.2e} s^-1, Ea = {ea_fit:.1f} kJ/mol")
print(f"Kinetic RMSE = {rmse_kin:.3f} log10 units")
"""
    ),
    md("## 4.3 Comparison Against Experimental Data (Henry, Best & Eaton 2013 Fig. 2C–E) and Calibrated Free-Energy Profiles"),
    code(
        """
fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.2))

# Panel C: DSC excess heat capacity
ax = axes[0]
ax.scatter(T_dsc, cp_exp_kcal, color="#C0392B", s=22, zorder=3, label="Experiment (DSC)")
ax.plot(T_grid, cp_fit_g, color="black", lw=1.9, zorder=4, label=f"pyWSME ($R^2={r2_dsc:.3f}$)")
ax.set_xlim(280, 405)
ax.set_ylim(-0.05, 1.55)
ax.set_xlabel("T (K)")
ax.set_ylabel(r"Excess $C_p$ (kcal mol$^{-1}$ K$^{-1}$)")
ax.set_title("A  Calorimetry (Fig. 2C)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=7.5)

# Panel D: Tryptophan fluorescence
ax = axes[1]
ax.scatter(T_fluo, qy_exp, color="#C0392B", s=22, zorder=3, label="Experiment (Trp)")
ax.plot(T_grid, qy_fit_g, color="black", lw=1.9, zorder=4, label=f"pyWSME ($R^2={r2_fluo:.3f}$)")
ax.set_xlim(272, 362)
ax.set_ylim(0.019, 0.056)
ax.set_xlabel("T (K)")
ax.set_ylabel("Quantum yield")
ax.set_title("B  Fluorescence (Fig. 2D)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=7.5)

# Panel E: Laser T-jump relaxation rates
ax = axes[2]
ax.scatter(T_kin, log10_k_exp, color="#C0392B", s=24, zorder=3, label="Experiment (T-jump)")
ax.plot(T_kin_grid, log10_k_fit_grid, color="black", lw=1.9, zorder=4, label=f"pyWSME (RMSE={rmse_kin:.2f})")
ax.set_xlim(292, 362)
ax.set_ylim(4.7, 6.8)
ax.set_xlabel("T (K)")
ax.set_ylabel(r"$\log_{10}(k_{\mathrm{relax}} / \mathrm{s}^{-1})$")
ax.set_title("C  Laser T-jump (Fig. 2E)", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")

# Panel D (bonus): Calibrated 1D FES across temperatures
ax = axes[3]
for T_val, col in [(300.0, "#1F77B4"), (343.0, "#C0392B"), (365.0, "#7F8C8D")]:
    rT = model.solve("exact", level="residue", temperature=T_val, compute_pathway=False, compute_2d=False)
    ax.plot(rT.rc_fraction, rT.fes_1d / KCAL_TO_KJ, label=f"T = {T_val:.0f} K", color=col, lw=1.8)
ax.set_xlim(0.0, 1.0)
ax.set_ylim(-0.2, 6.5)
ax.set_xlabel("Fraction of native residues ($n/N$)")
ax.set_ylabel(r"Free energy (kcal mol$^{-1}$)")
ax.set_title("D  Calibrated 1D FES", loc="left", fontweight="bold", fontsize=9.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(frameon=False, fontsize=7.5)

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
    out_path = EX_DIR / "04_fitting_experimental_data_henry2013.ipynb"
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
            "--ExecutePreprocessor.timeout=180",
            str(out_path),
        ],
        check=True,
    )
    print("OK:", out_path.name)
