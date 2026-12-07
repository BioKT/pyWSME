"""
Statistical-mechanical WSME model solvers.

Provides both **non-block (single-residue)** and **block** implementations of
all standard Wako-Saito-Munoz-Eaton (WSME) approximations and the exact
transfer-matrix solution:

1. ``"ssa"`` — Single Sequence Approximation (0 or 1 native stretch).
2. ``"dsa"`` — Double Sequence Approximation (SSA + up to 2 non-interacting
   native stretches).
3. ``"dsawl"`` — Double Sequence Approximation with Loop closure
   (SSA + DSA + DSAw/L, following Gopi et al., 2019).
4. ``"exact"`` — Exact Bruscolini-Pelizzola (2002) dynamic programming over
   all :math:`2^N` microstates in log-space.

All truncated solvers use streaming chunked log-sum-exp accumulation with
``np.bincount``, requiring only :math:`O(N^2)` memory even for large proteins
at single-residue resolution.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import logsumexp

from .structure import (
    ContactMap,
    ProteinStructure,
    compute_contact_map,
    compute_secondary_structure,
    parse_structure,
)

VALID_METHODS = ("ssa", "dsa", "dsawl", "exact")
VALID_LEVELS = ("residue", "block")
VALID_ENTROPY_MODES = ("flavored", "uniform")


@dataclass
class WSMEParameters:
    """Thermodynamic parameters for the WSME statistical-mechanical model.

    Default values follow Gopi et al. (2019) and Naganathan's
    ``FesCalc_Block.m`` parameterization.

    Attributes
    ----------
    vdw_energy : float, default=-0.098
        van der Waals interaction energy per native heavy-atom contact
        in kJ/mol at ``t_ref``.
    delta_s : float, default=-0.0145
        Configurational entropy penalty per structured helical or strand
        residue in kJ/(mol*K).
    delta_delta_s : float, default=-0.0060606
        Excess entropic penalty for glycine and coil/turn residues in
        kJ/(mol*K).
    delta_cp : float, default=-0.0003579
        Heat capacity change per native heavy-atom contact in kJ/(mol*K).
    t_ref : float, default=385.0
        Reference temperature for heat-capacity scaling in Kelvin.
    temperature : float, default=310.0
        Default simulation temperature in Kelvin.
    ionic_strength : float, default=0.1
        Solution ionic strength for Debye-Huckel screening in mol/L (M).
    dielectric : float, default=29.0
        Effective dielectric constant (29 for water-soluble proteins,
        4 for membrane proteins).
    gas_constant : float, default=0.008314
        Ideal gas constant :math:`R` in kJ/(mol*K).
    entropy_mode : {"flavored", "uniform"}, default="flavored"
        Entropic cost assignment scheme. ``"flavored"`` applies zero entropic
        penalty to proline, ``delta_s`` to structured helix/strand/:math:`3_{10}`-helix
        residues (STRIDE/DSSP ``H``/``E``/``G``), and ``delta_s + delta_delta_s``
        to glycine and coil/turn residues (Gopi et al., 2019). ``"uniform"``
        assigns a single fixed entropic penalty ``delta_s`` to every residue
        (and loop-closure residue) regardless of sequence or secondary structure.

    References
    ----------
    .. [1] Gopi, S., Aranganathan, A., & Naganathan, A. N. (2019).
       Thermodynamics and folding landscapes of large proteins from a
       statistical mechanical model. *Curr. Res. Struct. Biol.*, 1, 6-12.
    """

    vdw_energy: float = -0.098
    delta_s: float = -0.0145
    delta_delta_s: float = -0.0060606
    delta_cp: float = -0.0003579
    t_ref: float = 385.0
    temperature: float = 310.0
    ionic_strength: float = 0.1
    dielectric: float = 29.0
    gas_constant: float = 0.008314
    entropy_mode: str = "flavored"

    def __post_init__(self) -> None:
        mode = str(self.entropy_mode).lower()
        if mode not in VALID_ENTROPY_MODES:
            raise ValueError(
                f"entropy_mode must be one of {VALID_ENTROPY_MODES}, got {self.entropy_mode!r}"
            )
        self.entropy_mode = mode

    def loop_entropy_log_weight(self) -> float:
        """Return per-residue loop-closure entropic log-weight ``Delta S_loop / R``."""
        if self.entropy_mode == "uniform":
            return self.delta_s / self.gas_constant
        return (self.delta_s + self.delta_delta_s) / self.gas_constant

    def effective_contact_energy(self, temperature: Optional[float] = None) -> float:
        """Return temperature-dependent effective energy per native contact (kJ/mol).

        Parameters
        ----------
        temperature : float, optional
            Temperature in Kelvin. Defaults to ``self.temperature``.

        Returns
        -------
        float
            Effective free energy per heavy-atom contact in kJ/mol.
        """
        T = self.temperature if temperature is None else float(temperature)
        return (
            self.vdw_energy
            + self.delta_cp * (T - self.t_ref)
            - T * self.delta_cp * np.log(T / self.t_ref)
        )


@dataclass
class CouplingResult:
    """Pairwise thermodynamic coupling free energies from WSME.

    Matches Athi N. Naganathan's ``FesCalc_Block_full.m`` conventions (kJ/mol):

    - Positive coupling: :math:`\\Delta G_+(j, k) = RT \\ln [p(j_f, k_f) / p(j_u, k_f)]`,
      symmetrized as :math:`(\\Delta G_+ + \\Delta G_+^\\top) / 2`.
    - Negative coupling: :math:`\\Delta G_-(j, k) = RT \\ln [p(j_f, k_u) / p(j_u, k_u)]`,
      symmetrized as :math:`(\\Delta G_- + \\Delta G_-^\\top) / 2`.
    - Effective coupling: :math:`\\Delta G_c(j, k) = RT \\ln [(p(j_u, k_u) p(j_f, k_f)) / (p(j_f, k_u) p(j_u, k_f))] = \\Delta G_+ - \\Delta G_-`.
    """

    temperature: float
    p11: np.ndarray
    dg_plus: np.ndarray
    dg_minus: np.ndarray
    dg_eff: np.ndarray
    residue_dg_plus: np.ndarray
    residue_dg_minus: np.ndarray
    residue_dg_eff: np.ndarray
    mean_dg_plus: float
    mean_dg_minus: float
    mean_dg_eff: float


@dataclass
class WSMEResult:
    """Container for WSME folding landscape and mechanism predictions.

    Provides object-oriented analysis and plotting methods (``.analyze()``,
    ``.kramers_rate()``, ``.plot_fes()``, ``.plot_fes_2d()``,
    ``.plot_pathway()``) directly on the solved ensemble.

    Attributes
    ----------
    method : {"ssa", "dsa", "dsawl", "exact"}
        Solver identifier.
    level : {"residue", "block"}
        Resolution at which the ensemble was solved.
    block_size : int
        Target block size (1 for residue-level calculations).
    n_units : int
        Number of folding units (:math:`N_{\\mathrm{res}}` or
        :math:`N_{\\mathrm{blocks}}`).
    temperature : float
        Temperature in Kelvin.
    log_z : float
        Natural logarithm of the total partition function :math:`\\ln Z`.
    rc : np.ndarray
        Integer reaction coordinate values :math:`n \\in \\{0, \\dots, N\\}`.
    rc_fraction : np.ndarray
        Fractional nativeness :math:`n / N \\in [0, 1]`.
    fes_1d : np.ndarray
        1D free-energy profile :math:`F(n)` in kJ/mol shifted so ``min = 0``.
    residue_prob : np.ndarray
        Equilibrium native probability per residue, shape ``(n_res,)``.
    folding_pathway : np.ndarray, optional
        Residue native probability along the reaction coordinate
        :math:`p_i(n)`, shape ``(n_res, len(rc))``.
    fes_2d : np.ndarray, optional
        2D free-energy surface :math:`F(n_N, n_C)` in kJ/mol.
    approximation_stats : dict, optional
        Microstate counts and partition-function fractions by approximation
        class (unfolded, SSA, DSA, DSAw/L).
    wall_time_s : float
        Wall-clock solver runtime in seconds.
    """

    method: str
    level: str
    block_size: int
    n_units: int
    temperature: float
    log_z: float
    rc: np.ndarray
    rc_fraction: np.ndarray
    fes_1d: np.ndarray
    residue_prob: np.ndarray
    folding_pathway: Optional[np.ndarray] = None
    fes_2d: Optional[np.ndarray] = None
    approximation_stats: Optional[Dict[str, float]] = None
    wall_time_s: float = 0.0
    coupling: Optional[CouplingResult] = None

    def analyze(
        self, gas_constant: float = 0.008314, dividing_rc: Union[int, float, str] = "half"
    ) -> "LandscapeMetrics":
        """Extract two-state classification, barriers, and basin populations.

        Parameters
        ----------
        gas_constant : float, default=0.008314
            Ideal gas constant :math:`R` in kJ/(mol*K).
        dividing_rc : {"half"} or int or float, default="half"
            U/F dividing surface for ``delta_g_uf_kj`` (see
            :func:`analyze_landscape`).

        Returns
        -------
        LandscapeMetrics
            Quantitative thermodynamic and barrier descriptors.
        """
        return analyze_landscape(self, gas_constant=gas_constant, dividing_rc=dividing_rc)

    def kramers_rate(
        self, d0: float = 2.0e8, gas_constant: float = 0.008314
    ) -> float:
        """Compute the 1D diffusive Kramers/Szabo folding rate :math:`\\ln k_f`.

        Parameters
        ----------
        d0 : float, default=2.0e8
            Effective diffusion prefactor :math:`D_0` in :math:`\\mathrm{s}^{-1}`.
        gas_constant : float, default=0.008314
            Ideal gas constant :math:`R` in kJ/(mol*K).

        Returns
        -------
        float
            Natural logarithm of the folding rate :math:`\\ln(k_f / \\mathrm{s}^{-1})`.
        """
        return kramers_log_folding_rate(self, d0=d0, gas_constant=gas_constant)

    def plot_fes(self, **kwargs):
        """Plot the 1D free-energy profile :math:`F(n/N)`.

        Returns
        -------
        matplotlib.figure.Figure
            Generated 1D free-energy figure.
        """
        from .plotting import plot_fes_comparison

        label = f"{self.method.upper()} ({self.level}, N={self.n_units})"
        return plot_fes_comparison({label: self}, **kwargs)

    def plot_fes_2d(self, **kwargs):
        """Plot the 2D :math:`(n_N, n_C)` free-energy surface.

        Returns
        -------
        matplotlib.figure.Figure
            Generated 2D free-energy surface figure.
        """
        from .plotting import plot_fes_2d

        return plot_fes_2d(self, **kwargs)

    def plot_pathway(self, **kwargs):
        """Plot the residue-resolved folding probability map :math:`p_i(n/N)`.

        Returns
        -------
        matplotlib.figure.Figure
            Generated pathway heatmap figure.
        """
        from .plotting import plot_folding_pathway

        return plot_folding_pathway(self, **kwargs)


@dataclass
class LandscapeMetrics:
    """Quantitative descriptors extracted from a 1D WSME free-energy profile.

    Attributes
    ----------
    temperature : float
        Temperature in Kelvin.
    is_two_state : bool
        ``True`` if distinct unfolded/intermediate and folded minima separated
        by an interior barrier were detected.
    rc_unfolded : int
        Reaction coordinate of the unfolded (or intermediate) minimum.
    rc_ts : int
        Reaction coordinate of the main transition-state barrier.
    rc_folded : int
        Reaction coordinate of the folded minimum.
    barrier_kj : float
        Symmetrized barrier height in kJ/mol.
    barrier_kt : float
        Symmetrized barrier height in units of :math:`RT`.
    p_unfolded : float
        Equilibrium population in the unfolded basin.
    p_folded : float
        Equilibrium population in the folded basin.
    mean_nativeness : float
        Equilibrium mean fractional nativeness :math:`\\langle n \\rangle / N`.
    delta_g_uf_kj : float
        Folding free energy :math:`\\Delta G_{U\\to F} = -RT\\ln(P_F/P_U)` in kJ/mol,
        with U and F separated by the fixed dividing surface ``dividing_rc``
        (default :math:`n = N/2`). This is the quantity targeted by
        :meth:`WSMEModel.calibrate_to_stability`.
    barrier_fold_kj : float
        Directional folding barrier :math:`F(n^\\ddagger) - F(n_U)` in kJ/mol.
    barrier_unfold_kj : float
        Directional unfolding barrier :math:`F(n^\\ddagger) - F(n_F)` in kJ/mol.
    delta_g_uf_ts_kj : float
        :math:`-RT\\ln(p_{\\mathrm{folded}}/p_{\\mathrm{unfolded}})` with the basins split at
        the barrier top (or at the grid midpoint when there is no barrier), i.e.
        the split used for ``p_unfolded``/``p_folded`` and for :math:`T_m`.
    dividing_rc : float
        Dividing surface (in units of :math:`n`) used for ``delta_g_uf_kj``;
        states with :math:`n` below it count as U, above it as F, and a state
        exactly on it is split half and half.
    """

    temperature: float
    is_two_state: bool
    rc_unfolded: int
    rc_ts: int
    rc_folded: int
    barrier_kj: float
    barrier_kt: float
    p_unfolded: float
    p_folded: float
    mean_nativeness: float
    delta_g_uf_kj: float
    barrier_fold_kj: float = 0.0
    barrier_unfold_kj: float = 0.0
    delta_g_uf_ts_kj: float = 0.0
    dividing_rc: float = 0.0


def _resolve_dividing_rc(dividing_rc: Union[int, float, str], n_max: int) -> float:
    """Dividing surface in units of n: "half" -> N/2, float in (0, 1) -> fraction of N, int -> n."""
    if isinstance(dividing_rc, str):
        if dividing_rc != "half":
            raise ValueError('dividing_rc must be "half", an int n, or a float fraction of N')
        return 0.5 * n_max
    if isinstance(dividing_rc, (bool, np.bool_)):
        raise ValueError("dividing_rc must not be a bool")
    if isinstance(dividing_rc, (int, np.integer)):
        return float(dividing_rc)
    frac = float(dividing_rc)
    if not 0.0 < frac < 1.0:
        raise ValueError("a float dividing_rc is a fraction of N and must lie in (0, 1)")
    return frac * n_max


def _dg_uf_at_dividing_surface(rc, log_p, RT: float, div: float) -> float:
    """-RT ln(P_F/P_U) with U = {n < div}, F = {n > div}, a state at n == div split 50/50."""
    rc = np.asarray(rc, dtype=np.float64)
    on = np.isclose(rc, div)
    lo = (rc < div) & ~on
    hi = (rc > div) & ~on
    half = np.log(0.5)
    log_pu = logsumexp(np.concatenate([log_p[lo], log_p[on] + half]))
    log_pf = logsumexp(np.concatenate([log_p[hi], log_p[on] + half]))
    return float(-RT * (log_pf - log_pu))


def analyze_landscape(
    result: WSMEResult,
    gas_constant: float = 0.008314,
    dividing_rc: Union[int, float, str] = "half",
) -> LandscapeMetrics:
    """Extract barrier, basin populations, and nativeness from a 1D FES.

    ``dividing_rc`` fixes the U/F dividing surface for ``delta_g_uf_kj``
    (default ``"half"``: :math:`n = N/2`; a float is a fraction of :math:`N`,
    an int is :math:`n` itself). Basin populations ``p_unfolded``/``p_folded``
    are still split at the barrier top (see ``delta_g_uf_ts_kj``).
    """
    rc = np.asarray(result.rc, dtype=np.int32)
    fes = np.asarray(result.fes_1d, dtype=np.float64)
    RT = gas_constant * result.temperature

    finite = np.isfinite(fes)
    log_p = np.full_like(fes, -np.inf)
    log_p[finite] = -fes[finite] / RT
    log_p = log_p - logsumexp(log_p[finite])
    prob = np.exp(log_p)

    n_max = int(rc[-1]) if len(rc) > 0 else 1
    mean_nat = float(np.sum(prob * rc) / max(n_max, 1))

    n_pts = len(fes)
    minima = []
    for idx in range(n_pts):
        if not np.isfinite(fes[idx]):
            continue
        left_ok = idx == 0 or not np.isfinite(fes[idx - 1]) or fes[idx] <= fes[idx - 1]
        right_ok = (
            idx == n_pts - 1
            or not np.isfinite(fes[idx + 1])
            or fes[idx] <= fes[idx + 1]
        )
        if left_ok and right_ok:
            minima.append(idx)

    best_pair = None
    best_barrier = 0.0
    best_ts_idx = None

    mid_lo = 0.62 * n_max
    mid_hi = 0.45 * n_max
    for i_u in minima:
        if rc[i_u] > mid_lo:
            continue
        for i_f in minima:
            if i_f <= i_u + 1 or rc[i_f] < mid_hi:
                continue
            if rc[i_f] - rc[i_u] < max(2, int(0.25 * n_max)):
                continue
            seg = fes[i_u + 1 : i_f]
            if not np.any(np.isfinite(seg)):
                continue
            rel_ts = int(np.nanargmax(seg))
            ts_idx = i_u + 1 + rel_ts
            bar = float(fes[ts_idx] - max(fes[i_u], fes[i_f]))
            if bar > best_barrier:
                best_barrier = bar
                best_pair = (i_u, i_f)
                best_ts_idx = ts_idx

    if best_pair is not None and best_barrier > 1e-3:
        i_u, i_f = best_pair
        ts_idx = best_ts_idx
        p_u = float(np.sum(prob[:ts_idx]) + 0.5 * prob[ts_idx])
        p_f = float(np.sum(prob[ts_idx + 1 :]) + 0.5 * prob[ts_idx])
        barrier_kj = float(fes[ts_idx] - 0.5 * (fes[i_u] + fes[i_f]))
        barrier_fold_kj = float(fes[ts_idx] - fes[i_u])
        barrier_unfold_kj = float(fes[ts_idx] - fes[i_f])
        is_two_state = True
        rc_u, rc_ts, rc_f = int(rc[i_u]), int(rc[ts_idx]), int(rc[i_f])
    else:
        ts_idx = n_pts // 2
        p_u = float(np.sum(prob[:ts_idx]))
        p_f = float(np.sum(prob[ts_idx:]))
        barrier_kj = 0.0
        barrier_fold_kj = 0.0
        barrier_unfold_kj = 0.0
        is_two_state = False
        rc_u, rc_ts, rc_f = int(rc[0]), int(rc[ts_idx]), int(rc[-1])

    p_u = max(p_u, 1e-300)
    p_f = max(p_f, 1e-300)
    dg_uf_ts = float(-RT * np.log(p_f / p_u))
    div = _resolve_dividing_rc(dividing_rc, n_max)
    dg_uf = _dg_uf_at_dividing_surface(rc, log_p, RT, div)

    return LandscapeMetrics(
        temperature=float(result.temperature),
        is_two_state=is_two_state,
        rc_unfolded=rc_u,
        rc_ts=rc_ts,
        rc_folded=rc_f,
        barrier_kj=barrier_kj,
        barrier_kt=barrier_kj / RT,
        p_unfolded=p_u,
        p_folded=p_f,
        mean_nativeness=mean_nat,
        delta_g_uf_kj=dg_uf,
        barrier_fold_kj=barrier_fold_kj,
        barrier_unfold_kj=barrier_unfold_kj,
        delta_g_uf_ts_kj=dg_uf_ts,
        dividing_rc=div,
    )


def kramers_log_folding_rate(
    result: WSMEResult,
    metrics: Optional[LandscapeMetrics] = None,
    d0: float = 2.0e8,
    gas_constant: float = 0.008314,
) -> float:
    """Compute the 1D diffusive Kramers/Szabo folding rate :math:`\\ln k_f`."""
    if metrics is None:
        metrics = analyze_landscape(result, gas_constant=gas_constant)
    rc = np.asarray(result.rc, dtype=np.int32)
    fes = np.asarray(result.fes_1d, dtype=np.float64)
    RT = gas_constant * float(result.temperature)

    idx_u = int(np.searchsorted(rc, metrics.rc_unfolded))
    idx_f = int(np.searchsorted(rc, metrics.rc_folded))
    if idx_f <= idx_u:
        idx_u = 0
        idx_f = len(rc) - 1

    f_kt = fes / RT
    log_terms = []
    for n in range(idx_u, idx_f):
        if not np.isfinite(f_kt[n]):
            continue
        valid_m = np.isfinite(f_kt[: n + 1])
        if not np.any(valid_m):
            continue
        log_inner = float(logsumexp(-f_kt[: n + 1][valid_m]))
        log_terms.append(f_kt[n] + log_inner)

    if not log_terms:
        return float("nan")
    log_tau = float(logsumexp(log_terms)) - np.log(float(d0))
    return -log_tau


def _build_prefix_2d(mat: np.ndarray) -> np.ndarray:
    """Build a 2D prefix-sum table with a 0-padded top row and left column."""
    n = mat.shape[0]
    p = np.zeros((n + 1, n + 1), dtype=np.float64)
    p[1:, 1:] = np.cumsum(np.cumsum(mat, axis=0), axis=1)
    return p


def _build_interaction_prefix(cmap: np.ndarray, emap: np.ndarray) -> np.ndarray:
    """Integer 2D prefix sum of the "units interact" indicator.

    Two native islands interact (DSAw/L loop closure allowed) when any unit
    pair between them has a vdW contact or a nonzero electrostatic term.
    Counting the indicator in int64 makes the test exact; a floating-point
    prefix sum of ``|emap|`` leaves ~1e-14 round-off that turns
    non-interacting island pairs into spurious DSAw/L states.
    """
    ind = ((np.asarray(cmap) != 0) | (np.asarray(emap) != 0)).astype(np.int64)
    n = ind.shape[0]
    p = np.zeros((n + 1, n + 1), dtype=np.int64)
    p[1:, 1:] = np.cumsum(np.cumsum(ind, axis=0), axis=1)
    return p


def _rect_sum(
    prefix: np.ndarray,
    r0: np.ndarray | int,
    r1: np.ndarray | int,
    c0: np.ndarray | int,
    c1: np.ndarray | int,
) -> np.ndarray | float:
    """Query sum over inclusive rectangle ``[r0..r1, c0..c1]`` from 2D prefix."""
    return (
        prefix[r1 + 1, c1 + 1]
        - prefix[r0, c1 + 1]
        - prefix[r1 + 1, c0]
        + prefix[r0, c0]
    )


class WSMEModel:
    """Wako-Saito-Munoz-Eaton (WSME) statistical-mechanical folding model."""

    def __init__(
        self,
        structure: ProteinStructure,
        contact_map: ContactMap,
        params: Optional[WSMEParameters] = None,
    ):
        self.structure = structure
        self.contact_map = contact_map
        self.params = WSMEParameters() if params is None else params

        self.log_z_res = self._compute_residue_entropies()
        self.log_z_block = self._compute_block_entropies()

    @classmethod
    def from_pdb(
        cls,
        path: str | Path,
        *,
        chain: Optional[str] = None,
        res_range: Optional[Tuple[int, int]] = None,
        stride_path: Optional[str | Path] = None,
        pH: float = 7.0,
        vdw_cutoff: float = 5.0,
        elec_cutoff: float = 1000.0,
        block_size: int | str = 1,
        params: Optional[WSMEParameters] = None,
        complete_missing: bool = False,
        include_terminals: bool = False,
    ) -> "WSMEModel":
        """Build a ``WSMEModel`` directly from a PDB or mmCIF file.

        Set ``complete_missing=True`` to rebuild missing heavy atoms and
        internal missing residues with PDBFixer before contact-map and
        secondary-structure assignment (requires ``pip install "pywsme[prep]"``).
        """
        from .structure import complete_structure

        p = WSMEParameters() if params is None else params
        tmp_path: Optional[Path] = None
        use_path: str | Path = path
        if complete_missing:
            tmp_path = complete_structure(
                path, chain=chain, include_terminals=include_terminals
            )
            use_path = tmp_path
        try:
            structure = parse_structure(
                use_path, chain=chain, res_range=res_range, pH=pH
            )
            ss_mask, ss_codes = compute_secondary_structure(
                use_path,
                stride_path=stride_path,
                n_res_expected=structure.n_res,
                structure=structure,
                chain=chain,
            )
        finally:
            if tmp_path is not None and tmp_path.exists():
                tmp_path.unlink()
        cmap = compute_contact_map(
            structure,
            ss_mask,
            vdw_cutoff=vdw_cutoff,
            elec_cutoff=elec_cutoff,
            dielectric=p.dielectric,
            block_size=block_size,
            ss_codes=ss_codes,
        )
        return cls(structure, cmap, params=p)

    def _compute_residue_entropies(self) -> np.ndarray:
        """Compute per-residue entropic log-weights ``Delta S_i / R``."""
        p = self.params
        n_res = self.structure.n_res
        mode = str(p.entropy_mode).lower()
        if mode not in VALID_ENTROPY_MODES:
            raise ValueError(
                f"entropy_mode must be one of {VALID_ENTROPY_MODES}, got {p.entropy_mode!r}"
            )
        log_z_std = p.delta_s / p.gas_constant
        log_z = np.full(n_res, log_z_std, dtype=np.float64)
        if mode == "uniform":
            return log_z

        log_z_coil = (p.delta_s + p.delta_delta_s) / p.gas_constant
        for i in range(n_res):
            rname = self.structure.res_names[i]
            if rname == "PRO":
                log_z[i] = 0.0
            elif rname == "GLY" or self.contact_map.ss_mask[i] == 0:
                log_z[i] = log_z_coil
        return log_z

    def _compute_block_entropies(self) -> np.ndarray:
        """Aggregate residue entropic log-weights to block level."""
        n_blocks = self.contact_map.n_blocks
        log_z_block = np.zeros(n_blocks, dtype=np.float64)
        np.add.at(log_z_block, self.contact_map.block_ids, self.log_z_res)
        return log_z_block

    def update_entropies(self) -> None:
        """Recompute cached residue and block entropic log-weights from ``self.params``."""
        self.log_z_res = self._compute_residue_entropies()
        self.log_z_block = self._compute_block_entropies()

    def _screened_elec_matrix(
        self, temperature: float, level: str = "residue"
    ) -> np.ndarray:
        """Compute Debye-Huckel screened electrostatic energy matrix (kJ/mol)."""
        p = self.params
        is_fac = (
            5.66
            * np.sqrt(p.ionic_strength / temperature)
            * np.sqrt(80.0 / p.dielectric)
        )
        if level == "block":
            n = self.contact_map.n_blocks
            pairs = self.contact_map.block_elec_pairs
        elif level == "residue":
            n = self.contact_map.n_res
            pairs = self.contact_map.elec_pairs
        else:
            raise ValueError(f"level must be one of {VALID_LEVELS}, got {level!r}")

        emap = np.zeros((n, n), dtype=np.float64)
        if len(pairs) > 0:
            i_idx = pairs[:, 0].astype(np.int32)
            j_idx = pairs[:, 1].astype(np.int32)
            screened = pairs[:, 4] * np.exp(-is_fac * pairs[:, 2])
            np.add.at(emap, (i_idx, j_idx), screened)
        return emap

    def _effective_energy_matrix(
        self, temperature: float, level: str = "residue"
    ) -> np.ndarray:
        """Compute total interaction energy matrix ``eps[i, j]`` in kJ/mol."""
        e_vdw = self.params.effective_contact_energy(temperature)
        if level == "block":
            cmap = self.contact_map.block_contacts
        elif level == "residue":
            cmap = self.contact_map.sr_contacts
        else:
            raise ValueError(f"level must be one of {VALID_LEVELS}, got {level!r}")
        emap = self._screened_elec_matrix(temperature, level=level)
        return e_vdw * cmap + emap

    def _unit_metadata(self, level: str):
        """Return (N, log_z_unit, unit_res_counts, block_ids_map, eff_block_size)."""
        if level == "residue":
            n = self.structure.n_res
            return (
                n,
                self.log_z_res,
                np.ones(n, dtype=np.int32),
                np.arange(n, dtype=np.int32),
                1,
            )
        if level == "block":
            return (
                self.contact_map.n_blocks,
                self.log_z_block,
                self.contact_map.block_sizes,
                self.contact_map.block_ids,
                self.contact_map.block_size,
            )
        raise ValueError(f"level must be one of {VALID_LEVELS}, got {level!r}")

    def solve(
        self,
        method: str = "dsawl",
        *,
        level: str = "residue",
        temperature: Optional[float] = None,
        compute_pathway: bool = True,
        compute_2d: bool = True,
        include_unfolded: bool = True,
        compute_coupling: bool = False,
    ) -> WSMEResult:
        """Unified solver interface for all WSME approximations and levels.

        Parameters
        ----------
        method : {"ssa", "dsa", "dsawl", "exact"}, default="dsawl"
            Statistical-mechanical approximation or exact transfer-matrix DP.
        level : {"residue", "block"}, default="residue"
            Single-residue (non-block) or coarse-grained block resolution.
        temperature : float, optional
            Temperature in Kelvin. Defaults to ``self.params.temperature``.
        compute_pathway : bool, default=True
            Compute residue folding probabilities :math:`p_i(n)`.
        compute_2d : bool, default=True
            Compute 2D free-energy surface :math:`F(n_N, n_C)`.
        include_unfolded : bool, default=True
            Include the all-unfolded microstate (:math:`n=0`, weight 1) in
            SSA/DSA/DSAwL so ``rc`` spans ``0..N`` consistently with ``exact``.
        compute_coupling : bool, default=False
            Compute pairwise and per-residue thermodynamic coupling free
            energies (:math:`\\Delta G_+`, :math:`\\Delta G_-`,
            :math:`\\Delta G_c`) for SSA/DSA/DSAwL solvers.
        """
        m = method.lower()
        if m == "exact":
            if compute_coupling:
                raise NotImplementedError(
                    "compute_coupling=True is currently supported for truncated "
                    "solvers ('ssa', 'dsa', 'dsawl')."
                )
            return self.solve_exact(
                temperature=temperature,
                level=level,
                compute_pathway=compute_pathway,
                compute_2d=compute_2d,
            )
        if m == "ssa":
            return self.solve_ssa(
                temperature=temperature,
                level=level,
                compute_pathway=compute_pathway,
                compute_2d=compute_2d,
                include_unfolded=include_unfolded,
                compute_coupling=compute_coupling,
            )
        if m == "dsa":
            return self.solve_dsa(
                temperature=temperature,
                level=level,
                compute_pathway=compute_pathway,
                compute_2d=compute_2d,
                include_unfolded=include_unfolded,
                compute_coupling=compute_coupling,
            )
        if m in ("dsawl", "dsa_wl", "block_wsme"):
            return self.solve_dsawl(
                temperature=temperature,
                level=level,
                compute_pathway=compute_pathway,
                compute_2d=compute_2d,
                include_unfolded=include_unfolded,
                compute_coupling=compute_coupling,
            )
        raise ValueError(f"method must be one of {VALID_METHODS}, got {method!r}")

    def solve_ssa(
        self,
        temperature: Optional[float] = None,
        level: str = "residue",
        compute_pathway: bool = True,
        compute_2d: bool = True,
        include_unfolded: bool = True,
        compute_coupling: bool = False,
    ) -> WSMEResult:
        """Solve the Single Sequence Approximation (SSA)."""
        return self._solve_truncated(
            method_name="ssa",
            include_dsa=False,
            include_dsawl=False,
            temperature=temperature,
            level=level,
            compute_pathway=compute_pathway,
            compute_2d=compute_2d,
            include_unfolded=include_unfolded,
            compute_coupling=compute_coupling,
        )

    def solve_dsa(
        self,
        temperature: Optional[float] = None,
        level: str = "residue",
        compute_pathway: bool = True,
        compute_2d: bool = True,
        include_unfolded: bool = True,
        compute_coupling: bool = False,
    ) -> WSMEResult:
        """Solve the Double Sequence Approximation (SSA + DSA, no loop closure)."""
        return self._solve_truncated(
            method_name="dsa",
            include_dsa=True,
            include_dsawl=False,
            temperature=temperature,
            level=level,
            compute_pathway=compute_pathway,
            compute_2d=compute_2d,
            include_unfolded=include_unfolded,
            compute_coupling=compute_coupling,
        )

    def solve_dsawl(
        self,
        temperature: Optional[float] = None,
        level: str = "residue",
        compute_pathway: bool = True,
        compute_2d: bool = True,
        include_unfolded: bool = True,
        compute_coupling: bool = False,
    ) -> WSMEResult:
        """Solve the Double Sequence Approximation with Loop closure (SSA + DSA + DSAw/L)."""
        return self._solve_truncated(
            method_name="dsawl",
            include_dsa=True,
            include_dsawl=True,
            temperature=temperature,
            level=level,
            compute_pathway=compute_pathway,
            compute_2d=compute_2d,
            include_unfolded=include_unfolded,
            compute_coupling=compute_coupling,
        )

    def _solve_truncated(
        self,
        *,
        method_name: str,
        include_dsa: bool,
        include_dsawl: bool,
        temperature: Optional[float],
        level: str,
        compute_pathway: bool,
        compute_2d: bool,
        include_unfolded: bool,
        compute_coupling: bool = False,
    ) -> WSMEResult:
        """Streaming O(N^2)-memory vectorized engine for SSA, DSA, and DSAw/L."""
        t0 = time.perf_counter()
        T = self.params.temperature if temperature is None else float(temperature)
        p = self.params
        RT = p.gas_constant * T
        N, log_z_unit, unit_res_counts, unit_to_res, eff_block_size = (
            self._unit_metadata(level)
        )

        eps = self._effective_energy_matrix(T, level=level)
        cmap = (
            self.contact_map.block_contacts
            if level == "block"
            else self.contact_map.sr_contacts
        )
        emap = self._screened_elec_matrix(T, level=level)

        pref_e = _build_prefix_2d(eps)
        pref_int = _build_interaction_prefix(cmap, emap)
        pref_s = np.concatenate(([0.0], np.cumsum(log_z_unit)))
        pref_res = np.concatenate(([0], np.cumsum(unit_res_counts)))
        log_zvalc = p.loop_entropy_log_weight()

        # Precompute SSA log-weights: log_ssa[i, e] for 0 <= i <= e < N
        log_ssa = np.full((N, N), -np.inf, dtype=np.float64)
        for i in range(N):
            ends = np.arange(i, N)
            e_ie = _rect_sum(
                pref_e, np.full_like(ends, i), ends, np.full_like(ends, i), ends
            )
            s_ie = pref_s[ends + 1] - pref_s[i]
            log_ssa[i, i:] = -e_ie / RT + s_ie

        ssa_i, ssa_e = np.triu_indices(N)
        ssa_n = (ssa_e - ssa_i + 1).astype(np.int32)
        ssa_lw = log_ssa[ssa_i, ssa_e]

        hv = N // 2
        n_c_max = N - hv
        stride_2d = n_c_max + 1

        def _count_n_half(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.maximum(0, np.minimum(b, hv - 1) - a + 1)

        ssa_nN = _count_n_half(ssa_i, ssa_e).astype(np.int32)
        ssa_nC = (ssa_n - ssa_nN).astype(np.int32)

        # Precompute slice offsets into triu_indices for j1 >= j_min (O(1) slicing!)
        j_offsets = np.zeros(N + 1, dtype=np.int64)
        for j in range(1, N + 1):
            j_offsets[j] = j_offsets[j - 1] + (N - (j - 1))

        # Online shifted accumulator state: stores sum of exp(lw - scale)
        scale = float(np.max(ssa_lw)) if len(ssa_lw) else 0.0
        if include_unfolded:
            scale = max(scale, 0.0)

        z_by_n = np.zeros(N + 1, dtype=np.float64)
        diff_unit = (
            np.zeros((N + 1, N + 1), dtype=np.float64) if compute_pathway else None
        )
        unit_occ_1d = np.zeros(N + 1, dtype=np.float64)
        fes_2d_flat = (
            np.zeros((hv + 1) * stride_2d, dtype=np.float64) if compute_2d else None
        )
        diff_diag = (
            np.zeros((N + 1, N + 1), dtype=np.float64) if compute_coupling else None
        )
        diff_cross = (
            np.zeros((N + 1, N + 1), dtype=np.float64) if compute_coupling else None
        )

        def _add_rect_2d(
            arr: np.ndarray,
            r1: np.ndarray,
            r2: np.ndarray,
            c1: np.ndarray,
            c2: np.ndarray,
            w: np.ndarray,
        ) -> None:
            np.add.at(arr, (r1, c1), w)
            np.add.at(arr, (r1, c2 + 1), -w)
            np.add.at(arr, (r2 + 1, c1), -w)
            np.add.at(arr, (r2 + 1, c2 + 1), w)

        z_ssa_scaled = 0.0
        z_dsa_scaled = 0.0
        z_dsawl_scaled = 0.0
        z_unf_scaled = 0.0
        n_states_ssa = int(len(ssa_n))
        n_states_dsa = 0
        n_states_dsawl = 0

        def _rescale(new_scale: float) -> None:
            nonlocal scale, z_ssa_scaled, z_dsa_scaled, z_dsawl_scaled, z_unf_scaled
            factor = float(np.exp(scale - new_scale))
            z_by_n[:] *= factor
            unit_occ_1d[:] *= factor
            if diff_unit is not None:
                diff_unit[:] *= factor
            if fes_2d_flat is not None:
                fes_2d_flat[:] *= factor
            if diff_diag is not None:
                diff_diag[:] *= factor
                diff_cross[:] *= factor
            z_ssa_scaled *= factor
            z_dsa_scaled *= factor
            z_dsawl_scaled *= factor
            z_unf_scaled *= factor
            scale = new_scale

        # 0. Completely unfolded microstate (n = 0, weight = 1)
        if include_unfolded:
            w0 = float(np.exp(0.0 - scale))
            z_by_n[0] += w0
            z_unf_scaled += w0
            if fes_2d_flat is not None:
                fes_2d_flat[0] += w0

        # 1. SSA contribution
        w_ssa = np.exp(ssa_lw - scale)
        z_ssa_scaled = float(np.sum(w_ssa))
        z_by_n += np.bincount(ssa_n, weights=w_ssa, minlength=N + 1)
        unit_occ_1d += np.bincount(ssa_i, weights=w_ssa, minlength=N + 1)
        unit_occ_1d -= np.bincount(ssa_e + 1, weights=w_ssa, minlength=N + 1)
        if diff_unit is not None:
            np.add.at(diff_unit, (ssa_i, ssa_n), w_ssa)
            np.add.at(diff_unit, (ssa_e + 1, ssa_n), -w_ssa)
        if fes_2d_flat is not None:
            idx_2d = ssa_nN * stride_2d + ssa_nC
            fes_2d_flat += np.bincount(
                idx_2d, weights=w_ssa, minlength=(hv + 1) * stride_2d
            )
        if diff_diag is not None:
            _add_rect_2d(diff_diag, ssa_i, ssa_e, ssa_i, ssa_e, w_ssa)

        # 2. DSA and DSAw/L streaming chunks over (i1, e1)
        if include_dsa and N >= 3:
            for i1 in range(N - 2):
                for e1 in range(i1, N - 2):
                    j_min = e1 + 2
                    off = int(j_offsets[j_min])
                    j1 = ssa_i[off:]
                    e2 = ssa_e[off:]
                    if len(j1) == 0:
                        continue

                    len1 = e1 - i1 + 1
                    lw1 = float(log_ssa[i1, e1])
                    n_tot = len1 + ssa_n[off:]
                    lw_dsa = lw1 + ssa_lw[off:]

                    nN1 = max(0, min(e1, hv - 1) - i1 + 1)
                    nC1 = len1 - nN1

                    # Check DSAw/L states in this chunk
                    if include_dsawl:
                        has_inter = (
                            pref_int[e1 + 1, e2 + 1]
                            - pref_int[i1, e2 + 1]
                            - pref_int[e1 + 1, j1]
                            + pref_int[i1, j1]
                        ) > 0
                    else:
                        has_inter = None

                    chunk_max = float(np.max(lw_dsa))
                    if include_dsawl and np.any(has_inter):
                        j1_h = j1[has_inter]
                        e2_h = e2[has_inter]
                        e_inter = (
                            pref_e[e1 + 1, e2_h + 1]
                            - pref_e[i1, e2_h + 1]
                            - pref_e[e1 + 1, j1_h]
                            + pref_e[i1, j1_h]
                        )
                        # Exact number of intervening unfolded residues in the closed loop
                        loop_res = pref_res[j1_h] - pref_res[e1 + 1]
                        lw_wl = lw_dsa[has_inter] - e_inter / RT + loop_res * log_zvalc
                        wl_max = float(np.max(lw_wl))
                        if wl_max > chunk_max:
                            chunk_max = wl_max
                    else:
                        lw_wl = None

                    if chunk_max > scale:
                        _rescale(chunk_max)

                    # Accumulate DSA
                    w_dsa = np.exp(lw_dsa - scale)
                    sum_w_dsa = float(np.sum(w_dsa))
                    z_dsa_scaled += sum_w_dsa
                    n_states_dsa += len(j1)

                    b_n = np.bincount(n_tot, weights=w_dsa, minlength=N + 1)
                    b_j1_dsa = np.bincount(j1, weights=w_dsa, minlength=N + 1)
                    b_e2_dsa = np.bincount(e2 + 1, weights=w_dsa, minlength=N + 1)
                    z_by_n += b_n
                    unit_occ_1d[i1] += sum_w_dsa
                    unit_occ_1d[e1 + 1] -= sum_w_dsa
                    unit_occ_1d += b_j1_dsa
                    unit_occ_1d -= b_e2_dsa

                    if diff_unit is not None:
                        diff_unit[i1] += b_n
                        diff_unit[e1 + 1] -= b_n
                        np.add.at(diff_unit, (j1, n_tot), w_dsa)
                        np.add.at(diff_unit, (e2 + 1, n_tot), -w_dsa)

                    if fes_2d_flat is not None:
                        idx_2d = (nN1 + ssa_nN[off:]) * stride_2d + (nC1 + ssa_nC[off:])
                        fes_2d_flat += np.bincount(
                            idx_2d, weights=w_dsa, minlength=(hv + 1) * stride_2d
                        )

                    if diff_diag is not None:
                        diff_diag[i1, i1] += sum_w_dsa
                        diff_diag[i1, e1 + 1] -= sum_w_dsa
                        diff_diag[e1 + 1, i1] -= sum_w_dsa
                        diff_diag[e1 + 1, e1 + 1] += sum_w_dsa
                        _add_rect_2d(diff_diag, j1, e2, j1, e2, w_dsa)
                        delta_j = b_j1_dsa - b_e2_dsa
                        diff_cross[i1] += delta_j
                        diff_cross[e1 + 1] -= delta_j

                    # Accumulate DSAw/L
                    if lw_wl is not None:
                        w_wl = np.exp(lw_wl - scale)
                        sum_w_wl = float(np.sum(w_wl))
                        z_dsawl_scaled += sum_w_wl
                        n_states_dsawl += len(j1_h)

                        n_tot_h = n_tot[has_inter]
                        b_n_wl = np.bincount(n_tot_h, weights=w_wl, minlength=N + 1)
                        b_j1_wl = np.bincount(j1_h, weights=w_wl, minlength=N + 1)
                        b_e2_wl = np.bincount(e2_h + 1, weights=w_wl, minlength=N + 1)
                        z_by_n += b_n_wl
                        unit_occ_1d[i1] += sum_w_wl
                        unit_occ_1d[e1 + 1] -= sum_w_wl
                        unit_occ_1d += b_j1_wl
                        unit_occ_1d -= b_e2_wl

                        if diff_unit is not None:
                            diff_unit[i1] += b_n_wl
                            diff_unit[e1 + 1] -= b_n_wl
                            np.add.at(diff_unit, (j1_h, n_tot_h), w_wl)
                            np.add.at(diff_unit, (e2_h + 1, n_tot_h), -w_wl)

                        if fes_2d_flat is not None:
                            idx_2d_h = (nN1 + ssa_nN[off:][has_inter]) * stride_2d + (
                                nC1 + ssa_nC[off:][has_inter]
                            )
                            fes_2d_flat += np.bincount(
                                idx_2d_h, weights=w_wl, minlength=(hv + 1) * stride_2d
                            )

                        if diff_diag is not None:
                            diff_diag[i1, i1] += sum_w_wl
                            diff_diag[i1, e1 + 1] -= sum_w_wl
                            diff_diag[e1 + 1, i1] -= sum_w_wl
                            diff_diag[e1 + 1, e1 + 1] += sum_w_wl
                            _add_rect_2d(diff_diag, j1_h, e2_h, j1_h, e2_h, w_wl)
                            delta_j_wl = b_j1_wl - b_e2_wl
                            diff_cross[i1] += delta_j_wl
                            diff_cross[e1 + 1] -= delta_j_wl

        z_tot_scaled = float(np.sum(z_by_n))
        log_z_total = float(scale + np.log(z_tot_scaled))

        if include_unfolded:
            rc = np.arange(0, N + 1, dtype=np.int32)
            z_prof = z_by_n
        else:
            rc = np.arange(1, N + 1, dtype=np.int32)
            z_prof = z_by_n[1:]

        with np.errstate(divide="ignore"):
            fes_1d = -RT * np.log(z_prof / z_tot_scaled)
        finite_1d = np.isfinite(fes_1d)
        if np.any(finite_1d):
            fes_1d = fes_1d - np.min(fes_1d[finite_1d])

        unit_eq_prob = np.clip(
            np.cumsum(unit_occ_1d[:-1]) / z_tot_scaled, 0.0, 1.0
        )
        residue_prob = unit_eq_prob[unit_to_res]

        folding_pathway = None
        if diff_unit is not None:
            unit_occ = np.cumsum(diff_unit[:-1, :], axis=0)
            if not include_unfolded:
                unit_occ = unit_occ[:, 1:]
            with np.errstate(invalid="ignore", divide="ignore"):
                unit_path = np.clip(unit_occ / z_prof[np.newaxis, :], 0.0, 1.0)
            folding_pathway = unit_path[unit_to_res, :]

        fes_2d = None
        if fes_2d_flat is not None:
            fes_2d_z = fes_2d_flat.reshape((hv + 1, stride_2d))
            with np.errstate(divide="ignore"):
                fes_2d = -RT * np.log(fes_2d_z / z_tot_scaled)
            finite_2d = np.isfinite(fes_2d)
            if np.any(finite_2d):
                fes_2d = fes_2d - np.min(fes_2d[finite_2d])

        stats = {
            "n_states_unfolded": 1 if include_unfolded else 0,
            "n_states_ssa": n_states_ssa,
            "n_states_dsa": n_states_dsa,
            "n_states_dsawl": n_states_dsawl,
            "n_states_total": (1 if include_unfolded else 0)
            + n_states_ssa
            + n_states_dsa
            + n_states_dsawl,
            "frac_z_unfolded": float(z_unf_scaled / z_tot_scaled),
            "frac_z_ssa": float(z_ssa_scaled / z_tot_scaled),
            "frac_z_dsa": float(z_dsa_scaled / z_tot_scaled),
            "frac_z_dsawl": float(z_dsawl_scaled / z_tot_scaled),
        }

        coupling: Optional[CouplingResult] = None
        if diff_diag is not None:
            occ_diag = np.cumsum(np.cumsum(diff_diag, axis=0), axis=1)[:N, :N]
            occ_cross = np.cumsum(np.cumsum(diff_cross, axis=0), axis=1)[:N, :N]
            p11 = np.clip((occ_diag + occ_cross + occ_cross.T) / z_tot_scaled, 0.0, 1.0)

            p_f = unit_eq_prob
            p10 = np.clip(p_f[:, np.newaxis] - p11, 0.0, 1.0)
            p01 = np.clip(p_f[np.newaxis, :] - p11, 0.0, 1.0)
            p00 = np.clip(
                1.0 - p_f[:, np.newaxis] - p_f[np.newaxis, :] + p11, 0.0, 1.0
            )

            with np.errstate(divide="ignore", invalid="ignore"):
                chi_plus = RT * np.log(p11 / p01)
                chi_minus = RT * np.log(p10 / p00)
                dg_eff = RT * np.log((p00 * p11) / (p10 * p01))
                dg_plus = 0.5 * (chi_plus + chi_plus.T)
                dg_minus = 0.5 * (chi_minus + chi_minus.T)
            for mat in (dg_plus, dg_minus, dg_eff):
                np.fill_diagonal(mat, np.nan)
                mat[~np.isfinite(mat)] = np.nan

            with np.errstate(all="ignore"):
                unit_dg_plus = np.nanmean(dg_plus, axis=1)
                unit_dg_minus = np.nanmean(dg_minus, axis=1)
                unit_dg_eff = np.nanmean(dg_eff, axis=1)
                mean_dg_plus = float(np.nanmean(dg_plus))
                mean_dg_minus = float(np.nanmean(dg_minus))
                mean_dg_eff = float(np.nanmean(dg_eff))

            coupling = CouplingResult(
                temperature=T,
                p11=p11,
                dg_plus=dg_plus,
                dg_minus=dg_minus,
                dg_eff=dg_eff,
                residue_dg_plus=unit_dg_plus[unit_to_res],
                residue_dg_minus=unit_dg_minus[unit_to_res],
                residue_dg_eff=unit_dg_eff[unit_to_res],
                mean_dg_plus=mean_dg_plus,
                mean_dg_minus=mean_dg_minus,
                mean_dg_eff=mean_dg_eff,
            )

        return WSMEResult(
            method=method_name,
            level=level,
            block_size=eff_block_size,
            n_units=N,
            temperature=T,
            log_z=log_z_total,
            rc=rc,
            rc_fraction=rc.astype(np.float64) / float(N),
            fes_1d=fes_1d,
            residue_prob=residue_prob,
            folding_pathway=folding_pathway,
            fes_2d=fes_2d,
            approximation_stats=stats,
            wall_time_s=time.perf_counter() - t0,
            coupling=coupling,
        )

    def solve_exact(
        self,
        temperature: Optional[float] = None,
        level: str = "residue",
        compute_pathway: bool = False,
        compute_2d: bool = False,
    ) -> WSMEResult:
        """Exact WSME solution via Bruscolini-Pelizzola (2002) transfer DP.

        Sums over all :math:`2^N` microstates exactly in log-space without
        SSA/DSA truncation.
        """
        t0 = time.perf_counter()
        T = self.params.temperature if temperature is None else float(temperature)
        RT = self.params.gas_constant * T
        N, log_z_unit, _, unit_to_res, eff_block_size = self._unit_metadata(level)
        eps = self._effective_energy_matrix(T, level=level)

        pref_e = _build_prefix_2d(eps)
        pref_s = np.concatenate(([0.0], np.cumsum(log_z_unit)))

        log_w = np.full((N, N), -np.inf, dtype=np.float64)
        for a in range(N):
            b = np.arange(a, N)
            e_ab = _rect_sum(
                pref_e, np.full_like(b, a), b, np.full_like(b, a), b
            )
            s_ab = pref_s[b + 1] - pref_s[a]
            log_w[a, a:] = -e_ab / RT + s_ab

        log_fwd = np.full((N + 1, N + 1), -np.inf, dtype=np.float64)
        log_fwd[0, 0] = 0.0

        for k in range(1, N + 1):
            t0_arr = np.full(k + 1, -np.inf, dtype=np.float64)
            t0_arr[:k] = log_fwd[k - 1, :k]
            terms = [t0_arr]
            for a in range(k):
                L = k - a
                w_ak = log_w[a, k - 1]
                prev = np.full(k + 1, -np.inf, dtype=np.float64)
                if a == 0:
                    prev[L] = w_ak
                else:
                    prev[L : L + a] = log_fwd[a - 1, :a] + w_ak
                terms.append(prev)
            log_fwd[k, : k + 1] = logsumexp(np.vstack(terms), axis=0)

        log_z_n = log_fwd[N, :]
        log_z_total = float(logsumexp(log_z_n))
        fes_1d = -RT * (log_z_n - log_z_total)
        fes_1d = fes_1d - np.nanmin(fes_1d)

        # Unconstrained forward & backward DP for exact equilibrium p_i
        fwd_1d = np.full(N + 1, -np.inf, dtype=np.float64)
        fwd_1d[0] = 0.0
        for k in range(1, N + 1):
            vals = [fwd_1d[k - 1]]
            for a in range(k):
                base = 0.0 if a == 0 else fwd_1d[a - 1]
                vals.append(base + log_w[a, k - 1])
            fwd_1d[k] = float(logsumexp(vals))

        bwd_1d = np.full(N + 1, -np.inf, dtype=np.float64)
        bwd_1d[N] = 0.0
        for k in range(N - 1, -1, -1):
            vals = [bwd_1d[k + 1]]
            for b in range(k + 1, N):
                tail = 0.0 if b == N - 1 else bwd_1d[b + 1]
                vals.append(log_w[k + 1, b] + tail)
            bwd_1d[k] = float(logsumexp(vals))

        log_p_unfolded = fwd_1d[:N] + bwd_1d[:N] - log_z_total
        unit_prob = np.clip(1.0 - np.exp(log_p_unfolded), 0.0, 1.0)
        residue_prob = unit_prob[unit_to_res]

        pathway = None
        if compute_pathway:
            log_bwd = np.full((N, N + 1), -np.inf, dtype=np.float64)
            log_bwd[N - 1, 0] = 0.0
            for k in range(N - 2, -1, -1):
                rem = N - 1 - k
                t0_arr = np.full(rem + 1, -np.inf, dtype=np.float64)
                t0_arr[:rem] = log_bwd[k + 1, :rem]
                terms = [t0_arr]
                for b in range(k + 1, N):
                    L = b - k
                    w_kb = log_w[k + 1, b]
                    nxt = np.full(rem + 1, -np.inf, dtype=np.float64)
                    if b == N - 1:
                        nxt[L] = w_kb
                    else:
                        n_tail = N - 2 - b
                        nxt[L : L + n_tail + 1] = (
                            w_kb + log_bwd[b + 1, : n_tail + 1]
                        )
                    terms.append(nxt)
                log_bwd[k, : rem + 1] = logsumexp(np.vstack(terms), axis=0)

            unit_path = np.zeros((N, N + 1), dtype=np.float64)
            for i in range(N):
                for n in range(N + 1):
                    nl_min = max(0, n - (N - 1 - i))
                    nl_max = min(i, n)
                    if nl_min > nl_max:
                        log_p0_n = -np.inf
                    else:
                        nl = np.arange(nl_min, nl_max + 1)
                        nr = n - nl
                        log_p0_n = (
                            float(logsumexp(log_fwd[i, nl] + log_bwd[i, nr]))
                            - log_z_n[n]
                        )
                    unit_path[i, n] = np.clip(1.0 - np.exp(log_p0_n), 0.0, 1.0)
            pathway = unit_path[unit_to_res, :]

        fes_2d = None
        if compute_2d:
            M = N // 2
            N_N = M
            N_C = N - M
            log_2d = np.full(
                (N_C + 1, N_N + 1, N_C + 1), -np.inf, dtype=np.float64
            )
            log_2d[0, : M + 1, 0] = log_fwd[M, : M + 1]
            for k in range(M + 1, N + 1):
                kc = k - M
                cur = log_2d[kc - 1].copy()
                for a in range(k):
                    w_ak = log_w[a, k - 1]
                    if not np.isfinite(w_ak):
                        continue
                    dn_n = max(0, M - a)
                    dn_c = k - max(a, M)
                    if a == 0:
                        cur[dn_n, dn_c] = np.logaddexp(cur[dn_n, dn_c], w_ak)
                    elif a <= M:
                        cur[dn_n : dn_n + a, dn_c] = np.logaddexp(
                            cur[dn_n : dn_n + a, dn_c],
                            log_fwd[a - 1, :a] + w_ak,
                        )
                    else:
                        prev_kc = a - 1 - M
                        c_lim = prev_kc + 1
                        cur[:, dn_c : dn_c + c_lim] = np.logaddexp(
                            cur[:, dn_c : dn_c + c_lim],
                            log_2d[prev_kc, :, :c_lim] + w_ak,
                        )
                log_2d[kc] = cur
            log_z_2d = log_2d[N_C]
            fes_2d = -RT * (log_z_2d - log_z_total)
            fes_2d = fes_2d - np.nanmin(fes_2d)

        rc = np.arange(N + 1, dtype=np.int32)
        return WSMEResult(
            method="exact",
            level=level,
            block_size=eff_block_size,
            n_units=N,
            temperature=T,
            log_z=log_z_total,
            rc=rc,
            rc_fraction=rc.astype(np.float64) / float(N),
            fes_1d=fes_1d,
            residue_prob=residue_prob,
            folding_pathway=pathway,
            fes_2d=fes_2d,
            approximation_stats={"n_states_total": float(2.0**N) if N < 1024 else np.inf},
            wall_time_s=time.perf_counter() - t0,
        )

    def thermal_denaturation(
        self,
        temperatures: Sequence[float],
        *,
        method: str = "exact",
        level: str = "residue",
    ) -> Dict[str, np.ndarray]:
        """Compute thermal unfolding curve (:math:`\\langle n(T)\\rangle/N`, :math:`P_F(T)`, :math:`C_p(T)`)."""
        temps = np.asarray(temperatures, dtype=np.float64)
        log_zs = np.zeros_like(temps)
        mean_nat = np.zeros_like(temps)
        p_folded = np.zeros_like(temps)

        for idx, T in enumerate(temps):
            res = self.solve(
                method=method,
                level=level,
                temperature=float(T),
                compute_pathway=False,
                compute_2d=False,
            )
            met = analyze_landscape(res, gas_constant=self.params.gas_constant)
            log_zs[idx] = res.log_z
            mean_nat[idx] = met.mean_nativeness
            p_folded[idx] = met.p_folded

        # Excess heat capacity C_p(T) = T * d^2(R T ln Z) / dT^2 (kJ/(mol*K))
        free_e = self.params.gas_constant * temps * log_zs
        # A cubic spline through 3 points is a parabola (constant second
        # derivative), so at least 4 distinct temperatures are required.
        cp = np.full_like(temps, np.nan)
        order = np.argsort(temps)
        t_sorted = temps[order]
        if len(temps) < 4:
            warnings.warn(
                "heat_capacity needs >= 4 temperatures; returning NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
        elif not np.all(np.diff(t_sorted) > 0.0):
            warnings.warn(
                "heat_capacity requires distinct temperatures "
                "(repeated values found); returning NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            cs = CubicSpline(t_sorted, free_e[order])
            cp = temps * cs(temps, 2)

        return {
            "temperatures": temps,
            "log_z": log_zs,
            "mean_nativeness": mean_nat,
            "p_folded": p_folded,
            "heat_capacity": cp,
        }

    def find_melting_temperature(
        self,
        method: str = "dsawl",
        level: str = "residue",
        t_min: float = 250.0,
        t_max: float = 650.0,
        n_scan: int = 25,
        tol: float = 0.05,
    ) -> Tuple[float, WSMEResult, LandscapeMetrics]:
        """Tune temperature to the thermal folding midpoint :math:`T_m`."""
        def _eval_full(T: float) -> Tuple[WSMEResult, LandscapeMetrics]:
            res = self.solve(
                method=method,
                level=level,
                temperature=T,
                compute_pathway=False,
                compute_2d=False,
            )
            met = analyze_landscape(res, gas_constant=self.params.gas_constant)
            return res, met

        def _p_folded_at_div(res: WSMEResult, div_rc: int) -> float:
            RT = self.params.gas_constant * res.temperature
            fes = res.fes_1d
            finite = np.isfinite(fes)
            lp = np.full_like(fes, -np.inf)
            lp[finite] = -fes[finite] / RT
            lp -= logsumexp(lp[finite])
            prob = np.exp(lp)
            idx = int(np.searchsorted(res.rc, div_rc))
            idx = min(max(idx, 0), len(prob) - 1)
            return float(np.sum(prob[idx + 1 :]) + 0.5 * prob[idx])

        def _bracket_and_solve(obj_fn) -> float:
            t_grid = np.linspace(t_min, t_max, n_scan)
            objs = np.array([obj_fn(float(t)) for t in t_grid])
            bracket = None
            for idx in range(len(t_grid) - 1, 0, -1):
                if objs[idx - 1] >= 0.0 and objs[idx] <= 0.0:
                    bracket = (float(t_grid[idx - 1]), float(t_grid[idx]))
                    break
            if bracket is None and objs[-1] > 0.0:
                extra = np.linspace(t_max, t_max + 400.0, 15)
                eobjs = np.array([obj_fn(float(t)) for t in extra])
                for idx in range(len(extra) - 1, 0, -1):
                    if eobjs[idx - 1] >= 0.0 and eobjs[idx] <= 0.0:
                        bracket = (float(extra[idx - 1]), float(extra[idx]))
                        break
            elif bracket is None and objs[0] < 0.0:
                extra = np.linspace(max(100.0, t_min - 150.0), t_min, 15)
                eobjs = np.array([obj_fn(float(t)) for t in extra])
                for idx in range(len(extra) - 1, 0, -1):
                    if eobjs[idx - 1] >= 0.0 and eobjs[idx] <= 0.0:
                        bracket = (float(extra[idx - 1]), float(extra[idx]))
                        break
            if bracket is None:
                raise RuntimeError(
                    f"Could not bracket Tm in [{t_min}, {t_max}] K "
                    f"(obj range: [{objs.min():.3f}, {objs.max():.3f}])."
                )
            return float(brentq(obj_fn, bracket[0], bracket[1], xtol=tol))

        t_stage1 = _bracket_and_solve(lambda T: _eval_full(T)[1].mean_nativeness - 0.5)
        res_stage1, met_stage1 = _eval_full(t_stage1)

        t_m, res_tm, met_tm = t_stage1, res_stage1, met_stage1
        for _ in range(3):
            if not met_tm.is_two_state or abs(met_tm.p_folded - 0.5) < 0.005:
                break
            div_rc = met_tm.rc_ts
            t_cand = _bracket_and_solve(
                lambda T: _p_folded_at_div(_eval_full(T)[0], div_rc) - 0.5
            )
            res_cand, met_cand = _eval_full(t_cand)
            if (
                not met_cand.is_two_state
                or not (0.2 < met_cand.mean_nativeness < 0.8)
                or abs(met_cand.p_folded - 0.5) >= abs(met_tm.p_folded - 0.5)
            ):
                break
            t_m, res_tm, met_tm = t_cand, res_cand, met_cand

        if not met_tm.is_two_state or abs(met_tm.p_folded - 0.5) >= 0.05:
            t_m, res_tm, met_tm = t_stage1, res_stage1, met_stage1

        res_final = self.solve(method=method, level=level, temperature=t_m)
        met_final = analyze_landscape(res_final, gas_constant=self.params.gas_constant)
        return t_m, res_final, met_final

    def calibrate_vdw_energy(
        self,
        target_tm: float,
        method: str = "dsawl",
        level: str = "residue",
        eps_min: float = -0.30,
        eps_max: float = -0.01,
        n_scan: int = 20,
        tol: float = 1e-5,
        update_params: bool = True,
    ) -> Tuple[float, WSMEResult, LandscapeMetrics]:
        """Calibrate ``vdw_energy`` to match an experimental melting temperature."""
        orig_eps = self.params.vdw_energy
        orig_T = self.params.temperature

        def _eval_full(eps_val: float) -> Tuple[WSMEResult, LandscapeMetrics]:
            self.params.vdw_energy = float(eps_val)
            res = self.solve(
                method=method,
                level=level,
                temperature=target_tm,
                compute_pathway=False,
                compute_2d=False,
            )
            met = analyze_landscape(res, gas_constant=self.params.gas_constant)
            return res, met

        def _p_folded_at_div(res: WSMEResult, div_rc: int) -> float:
            RT = self.params.gas_constant * res.temperature
            fes = res.fes_1d
            finite = np.isfinite(fes)
            lp = np.full_like(fes, -np.inf)
            lp[finite] = -fes[finite] / RT
            lp -= logsumexp(lp[finite])
            prob = np.exp(lp)
            idx = int(np.searchsorted(res.rc, div_rc))
            idx = min(max(idx, 0), len(prob) - 1)
            return float(np.sum(prob[idx + 1 :]) + 0.5 * prob[idx])

        def _bracket_and_solve(obj_fn) -> float:
            eps_grid = np.linspace(eps_min, eps_max, n_scan)
            objs = np.array([obj_fn(float(e)) for e in eps_grid])
            bracket = None
            for idx in range(len(eps_grid) - 1):
                if objs[idx] >= 0.0 and objs[idx + 1] <= 0.0:
                    bracket = (float(eps_grid[idx]), float(eps_grid[idx + 1]))
                    break
            if bracket is None:
                raise RuntimeError(
                    f"Could not bracket vdw_energy in [{eps_min}, {eps_max}] kJ/mol "
                    f"at Tm={target_tm} K (obj range: [{objs.min():.3f}, {objs.max():.3f}])."
                )
            return float(brentq(obj_fn, bracket[0], bracket[1], xtol=tol))

        try:
            eps_stage1 = _bracket_and_solve(
                lambda e: _eval_full(e)[1].mean_nativeness - 0.5
            )
            res_stage1, met_stage1 = _eval_full(eps_stage1)

            eps_cal, res_cal, met_cal = eps_stage1, res_stage1, met_stage1
            for _ in range(3):
                if not met_cal.is_two_state or abs(met_cal.p_folded - 0.5) < 0.005:
                    break
                div_rc = met_cal.rc_ts
                eps_cand = _bracket_and_solve(
                    lambda e: _p_folded_at_div(_eval_full(e)[0], div_rc) - 0.5
                )
                res_cand, met_cand = _eval_full(eps_cand)
                if (
                    not met_cand.is_two_state
                    or not (0.2 < met_cand.mean_nativeness < 0.8)
                    or abs(met_cand.p_folded - 0.5) >= abs(met_cal.p_folded - 0.5)
                ):
                    break
                eps_cal, res_cal, met_cal = eps_cand, res_cand, met_cand

            if not met_cal.is_two_state or abs(met_cal.p_folded - 0.5) >= 0.05:
                eps_cal, res_cal, met_cal = eps_stage1, res_stage1, met_stage1

            self.params.vdw_energy = eps_cal
            res_cal = self.solve(method=method, level=level, temperature=target_tm)
            met_cal = analyze_landscape(res_cal, gas_constant=self.params.gas_constant)
        finally:
            if not update_params:
                self.params.vdw_energy = orig_eps
                self.params.temperature = orig_T

        if update_params:
            self.params.vdw_energy = eps_cal
            self.params.temperature = float(target_tm)
        return eps_cal, res_cal, met_cal

    def calibrate_to_stability(
        self,
        target_dg_unfold_kj: float,
        temperature: float = 298.15,
        method: str = "dsawl",
        level: str = "residue",
        eps_min: float = -0.30,
        eps_max: float = -0.01,
        n_scan: int = 24,
        tol: float = 1e-5,
        update_params: bool = True,
        dividing_rc: Union[int, float, str] = "half",
    ) -> Tuple[float, WSMEResult, LandscapeMetrics]:
        """Calibrate ``vdw_energy`` to match experimental stability at ``temperature``.

        The stability is :math:`\\Delta G_u = -\\Delta G_{U\\to F} = RT\\ln(P_F/P_U)`
        with U and F separated by the fixed dividing surface ``dividing_rc``
        (default ``"half"``: :math:`n = N/2`; see :func:`analyze_landscape`).
        The same surface is used for the returned metrics, so
        ``-met.delta_g_uf_kj`` equals ``target_dg_unfold_kj`` to within the
        root-finding tolerance, whether or not the landscape has a barrier.
        """
        orig_eps = self.params.vdw_energy
        orig_T = self.params.temperature
        target_dg_uf = -float(target_dg_unfold_kj)

        def _eval_full(eps_val: float) -> Tuple[WSMEResult, LandscapeMetrics]:
            self.params.vdw_energy = float(eps_val)
            res = self.solve(
                method=method,
                level=level,
                temperature=temperature,
                compute_pathway=False,
                compute_2d=False,
            )
            met = analyze_landscape(
                res, gas_constant=self.params.gas_constant, dividing_rc=dividing_rc
            )
            return res, met

        def _obj(eps_val: float) -> float:
            return _eval_full(eps_val)[1].delta_g_uf_kj - target_dg_uf

        try:
            # More negative vdw_energy -> more stable -> lower dG_UF: objective
            # decreases with |eps|, so bracket a sign change on a grid.
            eps_grid = np.linspace(eps_min, eps_max, n_scan)
            objs = np.array([_obj(float(e)) for e in eps_grid])
            bracket = None
            for idx in range(len(eps_grid) - 1):
                if objs[idx] <= 0.0 and objs[idx + 1] >= 0.0:
                    bracket = (float(eps_grid[idx]), float(eps_grid[idx + 1]))
                    break
            if bracket is None:
                raise RuntimeError(
                    f"Could not bracket vdw_energy in [{eps_min}, {eps_max}] kJ/mol "
                    f"for dG_u={target_dg_unfold_kj} kJ/mol at {temperature} K."
                )
            eps_cal = float(brentq(_obj, bracket[0], bracket[1], xtol=tol))
            self.params.vdw_energy = eps_cal
            res_cal = self.solve(method=method, level=level, temperature=temperature)
            met_cal = analyze_landscape(
                res_cal, gas_constant=self.params.gas_constant, dividing_rc=dividing_rc
            )
        finally:
            if not update_params:
                self.params.vdw_energy = orig_eps
                self.params.temperature = orig_T

        if update_params:
            self.params.vdw_energy = eps_cal
            self.params.temperature = float(temperature)
        return eps_cal, res_cal, met_cal

    def simulate_transition_paths(self, **kwargs):
        """Sample folding transition paths via Gillespie KMC on this WSME model.

        Convenience wrapper around :func:`pywsme.kinetics.simulate_transition_paths`.

        Parameters
        ----------
        **kwargs
            Keyword arguments forwarded to
            :func:`pywsme.kinetics.simulate_transition_paths` (e.g., ``level``,
            ``temperature``, ``n_paths``, ``max_steps``, ``seed``).

        Returns
        -------
        TransitionPathResult
            Transition-path time distribution, mechanism formation orders, and
            time-rescaled residue folding profiles.
        """
        from .kinetics import simulate_transition_paths

        return simulate_transition_paths(self, **kwargs)
