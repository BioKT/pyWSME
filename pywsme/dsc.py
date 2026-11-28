"""Fitting WSME energetics to differential scanning calorimetry (DSC) data.

This module holds the single DSC fitting protocol used by the tutorial
notebook ``examples/04_fitting_dsc_heat_capacity.ipynb`` and by the paper
figure builder ``benchmarks/make_paper_figures.py``.

Protocol
--------
* The excess heat capacity is computed from the partition function,
  :math:`C_p^{\\mathrm{ex}}(T) = T\\,\\partial^2 (RT \\ln Z)/\\partial T^2`, using
  the second derivative of a cubic spline through :math:`RT\\ln Z(T)` on a grid
  that extends ``t_pad`` K beyond both ends of the experimental range, so that
  spline end effects fall outside the data.
* Two nonlinear WSME parameters are optimized (``vdw_energy`` and
  ``delta_s``); the baseline is linear in its coefficients and is solved
  analytically at every step by (weighted) least squares (variable
  projection).
* ``baseline_mode="two_line"`` (default): independent linear native and
  unfolded baselines weighted by :math:`P_F(T)` and :math:`1-P_F(T)`
  (4 coefficients). ``"step"``: constant plus a step proportional to
  :math:`1-P_F(T)` (2 coefficients). ``"none"``: no baseline.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

__all__ = ["fit_dsc_cp", "BASELINE_N_COEF"]

#: Number of linear baseline coefficients for each ``baseline_mode``.
BASELINE_N_COEF = {"none": 0, "step": 2, "two_line": 4}


def fit_dsc_cp(
    model,
    T_exp,
    cp_exp_kj,
    cp_err_kj=None,
    *,
    method: str = "dsawl",
    level: str = "block",
    baseline_mode: str = "two_line",
    t_pad: float = 25.0,
    n_grid: int = 55,
    t_ref_baseline: float = 300.0,
    compute_pathway: bool = False,
) -> Dict[str, object]:
    """Fit WSME ``(vdw_energy, delta_s)`` to an experimental DSC :math:`C_p(T)`.

    Parameters
    ----------
    model : WSMEModel
        Model to fit. Its ``params.vdw_energy`` and ``params.delta_s`` are
        modified in place and hold the best-fit values on return.
    T_exp, cp_exp_kj : array_like
        Experimental temperatures (K) and heat capacities (kJ mol^-1 K^-1).
    cp_err_kj : array_like, optional
        Experimental standard errors; if given the fit is weighted by
        ``1/cp_err_kj`` and ``chi2_red`` is a true reduced chi-square.
    method, level : str
        Solver and resolution passed to :meth:`WSMEModel.solve`.
    baseline_mode : {"two_line", "step", "none"}
    t_pad : float
        Padding (K) of the model temperature grid beyond the data range.
    n_grid : int
        Number of temperatures in the model grid.
    t_ref_baseline : float
        Reference temperature (K) for the linear baseline slopes.
    compute_pathway : bool
        If True, ``res_tm`` also holds the residue folding pathway
        :math:`p_i(n)` at ``T_peak`` (does not affect the fit).

    Returns
    -------
    dict
        ``vdw_J_mol``, ``ds_J_mol_K`` (best fit), ``T_peak`` (temperature of
        the experimental maximum), ``T_grid``/``cp_grid`` (model curve within
        3 K of the data range), ``r2``, ``chi2_red`` (sum of squared weighted
        residuals divided by ``n_points - n_params``), ``chi2_per_point``,
        ``n_points``, ``n_params`` (2 + baseline coefficients),
        ``baseline_coef``, and ``res_tm``/``met_tm`` (solution and landscape
        metrics at ``T_peak`` with the fitted parameters).
    """
    if baseline_mode not in BASELINE_N_COEF:
        raise ValueError(f"baseline_mode must be one of {tuple(BASELINE_N_COEF)}")
    T_exp = np.asarray(T_exp, dtype=np.float64)
    cp_exp_kj = np.asarray(cp_exp_kj, dtype=np.float64)

    T_peak = float(T_exp[np.argmax(cp_exp_kj)])
    # Anchor vdw_energy so that the initial Tm sits on the experimental peak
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
    T0 = float(t_ref_baseline)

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
    resid_w = (cp_at_exp - cp_exp_kj) * w
    n_points = int(len(cp_exp_kj))
    n_params = 2 + BASELINE_N_COEF[baseline_mode]
    r2 = 1.0 - np.sum((cp_at_exp - cp_exp_kj) ** 2) / np.sum((cp_exp_kj - cp_exp_kj.mean()) ** 2)
    res_tm = model.solve(
        method, level=level, temperature=T_peak, compute_pathway=compute_pathway, compute_2d=False
    )
    met_tm = res_tm.analyze(gas_constant=model.params.gas_constant)
    return {
        "method": method,
        "level": level,
        "baseline_mode": baseline_mode,
        "vdw_J_mol": opt.x[0] * 1000.0,
        "ds_J_mol_K": opt.x[1] * 1000.0,
        "T_peak": T_peak,
        "T_grid": T_grid[T_plot_mask],
        "cp_grid": cp_on_grid[T_plot_mask],
        "r2": float(r2),
        "chi2_red": float(np.sum(resid_w**2) / max(n_points - n_params, 1)),
        "chi2_per_point": float(np.mean(resid_w**2)),
        "n_points": n_points,
        "n_params": n_params,
        "weighted": cp_err_kj is not None,
        "baseline_coef": coef,
        "res_tm": res_tm,
        "met_tm": met_tm,
    }
