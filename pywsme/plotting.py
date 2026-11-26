"""
Publication-quality plotting helpers for pyWSME.

Provides visualization functions for heavy-atom contact maps, 1D free-energy
profile comparisons, 2D ``(n_N, n_C)`` free-energy surfaces, residue-resolved
folding probability maps :math:`p_i(n)`, thermal denaturation curves
(:math:`P_F(T)`, :math:`\\langle n(T)\\rangle/N`, :math:`C_p(T)`), and
Gillespie KMC transition-path summaries.
"""

from pathlib import Path
from typing import Dict, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .model import WSMEResult

FOLDING_CMAP = "rainbow_r"

METHOD_STYLES = {
    "ssa": {"label": "SSA", "color": "#7F8C8D", "ls": ":"},
    "dsa": {"label": "SSA+DSA", "color": "#E67E22", "ls": "--"},
    "dsawl": {"label": "SSA+DSA+DSAw/L", "color": "#1F77B4", "ls": "-"},
    "exact": {"label": "Exact $2^N$", "color": "#C0392B", "ls": "-"},
}


def apply_publication_style() -> None:
    """Configure Matplotlib rcParams for crisp publication figures."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 9.5,
            "axes.titlesize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "axes.linewidth": 0.9,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def plot_contact_map(
    contact_map,
    *,
    level: str = "residue",
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    out_prefix: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot heavy-atom van der Waals contact map at residue or block resolution.

    Parameters
    ----------
    contact_map : ContactMap
        Contact map computed by :func:`pywsme.compute_contact_map`.
    level : {"residue", "block"}, default="residue"
        Whether to plot the residue-level or block-level contact matrix.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into.
    title : str, optional
        Panel title.
    out_prefix : str or Path, optional
        If provided, saves ``<out_prefix>.png`` and ``<out_prefix>.pdf``.

    Returns
    -------
    matplotlib.figure.Figure
        Generated contact-map figure.
    """
    apply_publication_style()
    mat = (
        contact_map.block_contacts
        if level == "block"
        else contact_map.sr_contacts
    )
    sym = mat + mat.T
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(4.4, 3.9))
    else:
        fig = ax.figure

    im = ax.imshow(
        np.log1p(sym),
        origin="lower",
        cmap="Blues",
        aspect="equal",
        interpolation="nearest",
    )
    unit = "Block index" if level == "block" else "Residue index"
    ax.set_xlabel(unit)
    ax.set_ylabel(unit)
    ax.set_title(title or f"Heavy-atom contact map ({level}, N={sym.shape[0]})")
    cb = fig.colorbar(im, ax=ax, shrink=0.84)
    cb.set_label(r"$\ln(1 + n_{\mathrm{contacts}})$")

    if out_prefix is not None:
        prefix = Path(out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(f"{prefix}.png", dpi=300)
        fig.savefig(f"{prefix}.pdf")
    return fig


def plot_fes_comparison(
    results: Dict[str, WSMEResult],
    *,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    units: str = "kj",
    gas_constant: float = 0.008314,
    out_prefix: Optional[str | Path] = None,
) -> plt.Figure:
    """Overlay 1D free-energy profiles from multiple WSME solvers on ``n / N``.

    Parameters
    ----------
    results : dict of str to WSMEResult
        Mapping from label or method key to :class:`pywsme.WSMEResult`.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into.
    title : str, optional
        Panel title.
    units : {"kj", "kt"}, default="kj"
        Free-energy units (``"kj"`` for kJ/mol or ``"kt"`` for :math:`RT`).
    gas_constant : float, default=0.008314
        Ideal gas constant :math:`R` in kJ/(mol*K).
    out_prefix : str or Path, optional
        If provided, saves ``<out_prefix>.png`` and ``<out_prefix>.pdf``.

    Returns
    -------
    matplotlib.figure.Figure
        Generated 1D free-energy comparison figure.
    """
    apply_publication_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(5.2, 3.6))
    else:
        fig = ax.figure

    for key, res in results.items():
        style = METHOD_STYLES.get(res.method, {"label": key, "color": "k", "ls": "-"})
        label = key if key not in METHOD_STYLES else style["label"]
        y = res.fes_1d / (gas_constant * res.temperature) if units == "kt" else res.fes_1d
        ax.plot(
            res.rc_fraction,
            y,
            label=label,
            color=style["color"],
            ls=style["ls"],
            lw=1.7,
        )

    ax.set_xlabel("Fraction of native units ($n / N$)")
    ax.set_ylabel(
        "Free energy ($RT$)" if units == "kt" else r"Free energy (kJ mol$^{-1}$)"
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(bottom=-0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if title:
        ax.set_title(title)
    ax.legend(frameon=False)

    if out_prefix is not None:
        prefix = Path(out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(f"{prefix}.png", dpi=300)
        fig.savefig(f"{prefix}.pdf")
    return fig


def plot_fes_2d(
    result: WSMEResult,
    *,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    vmax: Optional[float] = 25.0,
    out_prefix: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 2D ``(n_N, n_C)`` WSME free-energy surface.

    Parameters
    ----------
    result : WSMEResult
        Solved WSME ensemble containing ``fes_2d``.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into.
    title : str, optional
        Panel title.
    vmax : float, default=25.0
        Upper color scale limit in kJ/mol.
    out_prefix : str or Path, optional
        If provided, saves ``<out_prefix>.png`` and ``<out_prefix>.pdf``.

    Returns
    -------
    matplotlib.figure.Figure
        Generated 2D free-energy surface figure.
    """
    if result.fes_2d is None:
        raise ValueError("WSMEResult does not contain fes_2d (run with compute_2d=True).")
    apply_publication_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(4.4, 3.8))
    else:
        fig = ax.figure

    fes = result.fes_2d
    n_n, n_c = fes.shape[0] - 1, fes.shape[1] - 1
    im = ax.imshow(
        fes.T,
        origin="lower",
        aspect="auto",
        extent=[0, n_n, 0, n_c],
        cmap="viridis_r",
        vmin=0.0,
        vmax=vmax,
    )
    ax.set_xlabel(r"$n_N$ (N-terminal native units)")
    ax.set_ylabel(r"$n_C$ (C-terminal native units)")
    if title:
        ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, shrink=0.88)
    cb.set_label(r"Free energy (kJ mol$^{-1}$)")

    if out_prefix is not None:
        prefix = Path(out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(f"{prefix}.png", dpi=300)
        fig.savefig(f"{prefix}.pdf")
    return fig


def plot_folding_pathway(
    result: WSMEResult,
    *,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    out_prefix: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot residue folding probability map :math:`p_i(n)`.

    Parameters
    ----------
    result : WSMEResult
        Solved WSME ensemble containing ``folding_pathway``.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw into.
    title : str, optional
        Panel title.
    out_prefix : str or Path, optional
        If provided, saves ``<out_prefix>.png`` and ``<out_prefix>.pdf``.

    Returns
    -------
    matplotlib.figure.Figure
        Generated folding-pathway figure.
    """
    if result.folding_pathway is None:
        raise ValueError(
            "WSMEResult does not contain folding_pathway (run with compute_pathway=True)."
        )
    apply_publication_style()
    created_fig = ax is None
    if created_fig:
        fig, ax = plt.subplots(figsize=(5.0, 3.8))
    else:
        fig = ax.figure

    n_res = result.folding_pathway.shape[0]
    im = ax.imshow(
        result.folding_pathway,
        origin="lower",
        aspect="auto",
        extent=[0.0, 1.0, 0.5, n_res + 0.5],
        cmap=FOLDING_CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax.set_xlabel("Fraction of native units ($n / N$)")
    ax.set_ylabel("Residue index")
    if title:
        ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, shrink=0.88)
    cb.set_label(r"$p_i(n)$")

    if out_prefix is not None:
        prefix = Path(out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(f"{prefix}.png", dpi=300)
        fig.savefig(f"{prefix}.pdf")
    return fig


def plot_thermal_melt(
    melt: Dict[str, np.ndarray],
    *,
    title: Optional[str] = None,
    out_prefix: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot thermal denaturation curve (mean nativeness, :math:`P_F`, and :math:`C_p(T)`).

    Parameters
    ----------
    melt : dict of str to np.ndarray
        Output dictionary from :meth:`pywsme.WSMEModel.thermal_denaturation`.
    title : str, optional
        Figure title.
    out_prefix : str or Path, optional
        If provided, saves ``<out_prefix>.png`` and ``<out_prefix>.pdf``.

    Returns
    -------
    matplotlib.figure.Figure
        Two-panel thermal denaturation figure.
    """
    apply_publication_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.2))
    T = melt["temperatures"]

    ax1.plot(T, melt["p_folded"], color="#1F77B4", lw=1.9, label=r"$P_F(T)$")
    ax1.plot(
        T,
        melt["mean_nativeness"],
        color="#C0392B",
        ls="--",
        lw=1.6,
        label=r"$\langle n \rangle / N$",
    )
    ax1.axhline(0.5, color="0.6", ls=":", lw=0.9)
    ax1.set_xlabel("Temperature (K)")
    ax1.set_ylabel("Folded fraction")
    ax1.set_ylim(-0.03, 1.05)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False)
    ax1.set_title("A  Thermal unfolding", loc="left", fontweight="bold", fontsize=9.2)

    ax2.plot(T, melt["heat_capacity"], color="#8E44AD", lw=1.9)
    ax2.set_xlabel("Temperature (K)")
    ax2.set_ylabel(r"Excess $C_p$ (kJ mol$^{-1}$ K$^{-1}$)")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B  Heat capacity profile", loc="left", fontweight="bold", fontsize=9.2)

    if title:
        fig.suptitle(title, fontsize=10, y=1.02)
    fig.tight_layout()
    if out_prefix is not None:
        prefix = Path(out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{prefix}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{prefix}.pdf", bbox_inches="tight")
    return fig


def plot_transition_paths(
    tp_result,
    *,
    title: Optional[str] = None,
    out_prefix: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot a 3-panel transition-path summary (Henry, Best & Eaton 2013 style).

    Parameters
    ----------
    tp_result : TransitionPathResult
        Output of :func:`pywsme.simulate_transition_paths`.
    title : str, optional
        Overall figure title.
    out_prefix : str or Path, optional
        If provided, saves ``<out_prefix>.png`` and ``<out_prefix>.pdf``.

    Returns
    -------
    matplotlib.figure.Figure
        Three-panel transition-path summary figure.
    """
    apply_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.1))

    ax0 = axes[0]
    times = tp_result.tp_times
    if len(times) > 1:
        t_hi = float(np.percentile(times, 98.0))
        bins = np.linspace(0.0, max(t_hi, 1e-9), 24)
        hist, edges = np.histogram(times, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax0.plot(centers, hist, color="#1F77B4", lw=1.6)
        ax0.fill_between(centers, 0, hist, color="#1F77B4", alpha=0.15)
        ax0.set_xlim(0.0, t_hi)
        ax0.set_ylim(bottom=0.0)
    ax0.set_xlabel(f"Transition-path time ({tp_result.time_unit})")
    ax0.set_ylabel(r"$P(t_{\mathrm{TP}})$")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.set_title("A  TP time distribution", loc="left", fontweight="bold", fontsize=8.8)

    ax1 = axes[1]
    labels = list(tp_result.mechanism_fractions.keys())[:8]
    fracs = [tp_result.mechanism_fractions[k] for k in labels]
    x = np.arange(len(labels))
    ax1.bar(x, fracs, color="#C0392B", width=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45 if len(labels) > 4 else 0, fontsize=7.5)
    ax1.set_ylim(0.0, max(0.5, (max(fracs) * 1.15) if fracs else 0.5))
    ax1.set_xlabel("SS formation order")
    ax1.set_ylabel("Fraction of TPs")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("B  Folding pathways", loc="left", fontweight="bold", fontsize=8.8)

    ax2 = axes[2]
    n_res, _ = tp_result.tp_profile.shape
    im = ax2.imshow(
        tp_result.tp_profile,
        origin="lower",
        aspect="auto",
        extent=[0.0, 1.0, 1, n_res],
        cmap=FOLDING_CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    for elem in tp_result.elements:
        ax2.axhline(elem.start + 1, color="white", ls="--", lw=0.7, alpha=0.8)
        ax2.axhline(elem.end + 1, color="white", ls="--", lw=0.7, alpha=0.8)
    ax2.set_xlabel(r"Rescaled TP time ($t / t_{\mathrm{TP}}$)")
    ax2.set_ylabel("Residue index")
    ax2.set_title("C  TP residue folding", loc="left", fontweight="bold", fontsize=8.8)
    cb = fig.colorbar(im, ax=ax2, shrink=0.86, pad=0.02)
    cb.set_label(r"$P_i(t/t_{\mathrm{TP}})$", fontsize=8)

    if title:
        fig.suptitle(title, fontsize=9.8, y=1.02)
    fig.tight_layout()
    if out_prefix is not None:
        prefix = Path(out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{prefix}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{prefix}.pdf", bbox_inches="tight")
    return fig
