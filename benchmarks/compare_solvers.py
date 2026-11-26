"""
Comparative benchmark of all pyWSME solvers (non-block and block versions of
SSA, SSA+DSA, SSA+DSA+DSAw/L, and Exact 2^N) on three model proteins:
  1. CI2 (Chymotrypsin Inhibitor 2, 65 aa, alpha/beta)
  2. FynSH3 (1NYF, 58 aa, all-beta)
  3. Adenylate Kinase (4AKE chain A, 214 aa, 3-domain alpha/beta kinase)

Each solver is evaluated at its own thermal folding midpoint Tm (at canonical
vdW energy -98 J/mol) so 1D/2D free-energy landscapes and barriers are compared
on an equal-stability footing, while recording the Tm shift and runtime scaling.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pywsme import (
    METHOD_STYLES,
    VALID_METHODS,
    WSMEModel,
    WSMEParameters,
    analyze_landscape,
    apply_publication_style,
    kramers_log_folding_rate,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "tests" / "data"
OUT_DIR = ROOT / "benchmarks" / "output"
MANUSCRIPT_FIG_DIR = ROOT / "manuscript" / "figures"

PROTEINS = [
    {
        "id": "CI2",
        "name": "CI2",
        "fold": r"$\alpha/\beta$",
        "pdb": DATA_DIR / "CI2.pdb",
        "stride": DATA_DIR / "CI2_stride.txt",
        "chain": None,
        "block_size": 2,
    },
    {
        "id": "FynSH3",
        "name": "FynSH3 (1NYF)",
        "fold": r"all-$\beta$",
        "pdb": DATA_DIR / "1NYF.pdb",
        "stride": None,
        "chain": None,
        "block_size": 2,
    },
    {
        "id": "AdK",
        "name": "Adenylate Kinase (4AKE)",
        "fold": "3-domain",
        "pdb": DATA_DIR / "4AKE.pdb",
        "stride": None,
        "chain": "A",
        "block_size": 3,
    },
]


def run_benchmarks():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    summary = []
    all_results = {}

    for prot in PROTEINS:
        pid = prot["id"]
        print(f"\n=== {prot['name']} ===")
        params = WSMEParameters()
        model = WSMEModel.from_pdb(
            prot["pdb"],
            chain=prot["chain"],
            stride_path=prot["stride"],
            block_size=prot["block_size"],
            params=params,
        )
        n_res = model.structure.n_res
        n_blk = model.contact_map.n_blocks
        bsize = model.contact_map.block_size
        print(f"  N_res={n_res}, block_size={bsize} -> N_blocks={n_blk}")

        all_results[pid] = {
            "meta": {
                "name": prot["name"],
                "fold": prot["fold"],
                "n_res": n_res,
                "n_blocks": n_blk,
                "block_size": bsize,
            },
            "model": model,
            "residue": {},
            "block": {},
            "tm": {},
        }

        for level in ("residue", "block"):
            prev_tm = None
            for method in VALID_METHODS:
                # Tight bracket for slow large-N single-residue DSAw/L around DSA Tm
                if pid == "AdK" and level == "residue" and method == "dsawl" and prev_tm is not None:
                    t_m, _, _ = model.find_melting_temperature(
                        method=method,
                        level=level,
                        t_min=prev_tm - 15.0,
                        t_max=prev_tm + 35.0,
                        n_scan=6,
                        tol=0.25,
                    )
                else:
                    t_m, _, _ = model.find_melting_temperature(
                        method=method, level=level, tol=0.1
                    )
                prev_tm = t_m

                # Clean single-shot solve at Tm for exact 1D timing + metrics
                res = model.solve(
                    method=method,
                    level=level,
                    temperature=t_m,
                    compute_pathway=False,
                    compute_2d=False,
                )
                met = analyze_landscape(res, gas_constant=params.gas_constant)
                ln_kf = kramers_log_folding_rate(
                    res, metrics=met, gas_constant=params.gas_constant
                )
                all_results[pid][level][method] = res
                all_results[pid]["tm"][(level, method)] = t_m

                row = {
                    "protein": pid,
                    "n_res": n_res,
                    "level": level,
                    "block_size": res.block_size,
                    "n_units": res.n_units,
                    "method": method,
                    "tm_K": round(t_m, 2),
                    "log_z": round(res.log_z, 3),
                    "is_two_state": met.is_two_state,
                    "barrier_kj": round(met.barrier_kj, 2),
                    "barrier_kt": round(met.barrier_kt, 2),
                    "delta_g_uf_kj": round(met.delta_g_uf_kj, 2),
                    "p_folded": round(met.p_folded, 3),
                    "mean_nativeness": round(met.mean_nativeness, 3),
                    "kramers_ln_kf": round(ln_kf, 2),
                    "wall_time_s": round(res.wall_time_s, 4),
                }
                summary.append(row)
                print(
                    f"  [{level:7s} | {method:5s}] N={res.n_units:3d}  "
                    f"Tm={t_m:6.2f} K  dG‡={met.barrier_kj:5.2f} kJ/mol ({met.barrier_kt:4.2f} RT)  "
                    f"ln(kf)={ln_kf:5.2f}  t={res.wall_time_s:6.3f} s"
                )

    (OUT_DIR / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    make_fig1_fes_comparison(all_results)
    make_fig2_adk_and_scaling(all_results, summary)
    print("\nSaved figures and benchmark_summary.json.")


def make_fig1_fes_comparison(all_results: dict) -> None:
    """Figure 1: 2x3 grid of 1D FES at each solver's folding midpoint Tm."""
    apply_publication_style()
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.1), sharex=True)

    panel_labels = [["A", "B", "C"], ["D", "E", "F"]]
    prot_order = ["CI2", "FynSH3", "AdK"]

    for col, pid in enumerate(prot_order):
        meta = all_results[pid]["meta"]
        for row, level in enumerate(("residue", "block")):
            ax = axes[row, col]
            y_tops = []
            for method in VALID_METHODS:
                res = all_results[pid][level][method]
                st = METHOD_STYLES[method]
                lw = 1.9 if method in ("dsawl", "exact") else 1.4
                ax.plot(
                    res.rc_fraction,
                    res.fes_1d,
                    label=st["label"],
                    color=st["color"],
                    ls=st["ls"],
                    lw=lw,
                )
                # Ignore extreme n=0 spike when picking y_max
                interior = res.fes_1d[1:]
                finite = interior[np.isfinite(interior)]
                if len(finite):
                    y_tops.append(float(np.percentile(finite, 96)))

            ymax = max(25.0, min(max(y_tops) * 1.25, 75.0))
            ax.set_ylim(-1.5, ymax)
            ax.set_xlim(0.0, 1.0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            tag = (
                f"Residue ($N={meta['n_res']}$)"
                if level == "residue"
                else f"Block ($L={meta['block_size']}, N_b={meta['n_blocks']}$)"
            )
            ax.text(
                0.03,
                0.95,
                f"{panel_labels[row][col]}  {tag}",
                transform=ax.transAxes,
                fontsize=8.3,
                fontweight="bold",
                va="top",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
            )
            if row == 0:
                ax.set_title(
                    f"{meta['name']} ({meta['n_res']} aa, {meta['fold']})",
                    fontsize=9.2,
                )
            if row == 1:
                ax.set_xlabel("Fraction of native units ($n / N$)")
            if col == 0:
                ax.set_ylabel(r"Free energy at $T_m$ (kJ mol$^{-1}$)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig1_fes_comparison.pdf")
        fig.savefig(dest / "fig1_fes_comparison.png", dpi=300)
    plt.close(fig)


def make_fig2_adk_and_scaling(all_results: dict, summary: list) -> None:
    """Figure 2: AdK 2D FES (block DSAw/L at its Tm), AdK pathway p_i(n), and runtime scaling."""
    apply_publication_style()
    adk_model = all_results["AdK"]["model"]
    tm_adk_blk = all_results["AdK"]["tm"][("block", "dsawl")]

    res_adk_2d = adk_model.solve(
        "dsawl", level="block", temperature=tm_adk_blk, compute_pathway=True, compute_2d=True
    )

    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.15))

    # Panel A: 2D FES (n_N, n_C) at block DSAw/L Tm
    ax0 = axes[0]
    fes2d = res_adk_2d.fes_2d
    n_n, n_c = fes2d.shape[0] - 1, fes2d.shape[1] - 1
    im0 = ax0.imshow(
        fes2d.T,
        origin="lower",
        aspect="auto",
        extent=[0, n_n, 0, n_c],
        cmap="viridis_r",
        vmin=0.0,
        vmax=35.0,
    )
    ax0.set_xlabel(r"$n_N$ (N-terminal blocks)")
    ax0.set_ylabel(r"$n_C$ (C-terminal blocks)")
    ax0.set_title(
        f"A  AdK 2D FES ($T_m={tm_adk_blk:.0f}$ K)",
        fontsize=8.8,
        loc="left",
        fontweight="bold",
    )
    cb0 = fig.colorbar(im0, ax=ax0, shrink=0.86, pad=0.02)
    cb0.set_label(r"$F$ (kJ mol$^{-1}$)", fontsize=8)

    # Panel B: Residue folding probability map p_i(n/N)
    ax1 = axes[1]
    n_res = adk_model.structure.n_res
    im1 = ax1.imshow(
        res_adk_2d.folding_pathway,
        origin="lower",
        aspect="auto",
        extent=[0.0, 1.0, 1, n_res],
        cmap="rainbow_r",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    for y_bnd in (30, 59, 122, 159):
        ax1.axhline(y_bnd, color="white", ls="--", lw=0.75, alpha=0.85)
    ax1.text(0.04, 44, "AMPbd", color="white", fontsize=7.2, fontweight="bold")
    ax1.text(0.04, 140, "LID", color="white", fontsize=7.2, fontweight="bold")
    ax1.set_xlabel("Fraction of native blocks ($n / N_b$)")
    ax1.set_ylabel("Residue index")
    ax1.set_title("B  AdK Folding Pathway $p_i(n)$", fontsize=8.8, loc="left", fontweight="bold")
    cb1 = fig.colorbar(im1, ax=ax1, shrink=0.86, pad=0.02)
    cb1.set_label(r"$p_i(n)$", fontsize=8)

    # Panel C: Runtime comparison (residue vs block across CI2, FynSH3, AdK)
    ax2 = axes[2]
    prots = ["CI2", "FynSH3", "AdK"]
    x = np.arange(len(prots))
    width = 0.18
    series = [
        ("residue", "dsawl", "Res. DSAw/L", "#1F77B4", None),
        ("block", "dsawl", "Blk. DSAw/L", "#7FB3D5", "//"),
        ("residue", "exact", "Res. Exact $2^N$", "#C0392B", None),
        ("block", "exact", "Blk. Exact $2^N$", "#E6B0AA", "//"),
    ]
    lookup = {(r["protein"], r["level"], r["method"]): r["wall_time_s"] for r in summary}

    for idx, (lvl, meth, lbl, col, hatch) in enumerate(series):
        vals = [max(lookup[(p, lvl, meth)], 1e-4) for p in prots]
        ax2.bar(
            x + (idx - 1.5) * width,
            vals,
            width=width,
            label=lbl,
            color=col,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.5,
        )

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["CI2\n(65 aa)", "FynSH3\n(58 aa)", "AdK\n(214 aa)"])
    ax2.set_ylabel("Wall-clock time (s)")
    ax2.set_title("C  Solver Runtime Scaling", fontsize=8.8, loc="left", fontweight="bold")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=7.0, loc="upper left")

    fig.tight_layout()
    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig2_adk_and_scaling.pdf")
        fig.savefig(dest / "fig2_adk_and_scaling.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    run_benchmarks()
