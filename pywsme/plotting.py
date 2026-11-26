"""
Publication-quality plotting helpers for pyWSME.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence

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


def plot_fes_comparison(
    results: Dict[str, WSMEResult],
    *,
    ax: Optional[plt.Axes] = None,
    title: Optional[str] = None,
    units: str = "kj",
    gas_constant: float = 0.008314,
    out_prefix: Optional[str | Path] = None,
) -> plt.Figure:
    """Overlay 1D free-energy profiles from multiple WSME solvers on ``n / N``."""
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
    ax.set_ylabel("Free energy ($RT$)" if units == "kt" else r"Free energy (kJ mol$^{-1}$)")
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
    """Plot 2D ``(n_N, n_C)`` WSME free-energy surface."""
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
    """Plot residue folding probability map :math:`p_i(n)`."""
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
