"""
Generate the two publication figures for the pyWSME Bioinformatics Applications Note:

- Figure 1 (fig1_fes_comparison.pdf):
    Unified 3-column layout (CI2, FynSH3, Adenylate Kinase) with:
      * Row 1: small VMD/Tachyon cartoon + small split residue/block contact map
      * Row 2: single-residue (L=1) 1D FES for SSA, DSA, DSAw/L, Exact 2^N
      * Row 3: block-WSME (L=2, 2, 3) 1D FES for SSA, DSA, DSAw/L, Exact 2^N

- Figure 2 (fig2_villin_tp_mechanisms.pdf):
    Transition-path (TP) analysis and folding mechanisms on Villin HP35
    (2F4K, 35 aa, calibrated to Tm_exp = 361 K) using pyWSME Gillespie KMC:
      * Panel A: VMD cartoon of Villin HP35 + 2D FES (n_N, n_C)
      * Panel B: Transition-path time distribution P(t_TP)
      * Panel C: Secondary-structure helix formation order fractions
      * Panel D: Time-rescaled residue folding profile P_i(t/t_TP) with
                 pre-TP unfolded baseline and VMD-colored SS sidebar
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread

from pywsme import (
    METHOD_STYLES,
    VALID_METHODS,
    WSMEModel,
    WSMEParameters,
    apply_publication_style,
    detect_ss_elements,
)

from render_vmd_cartoons import _render_vmd_protein, _write_pca_aligned_pdb

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "tests" / "data"
OUT_DIR = ROOT / "benchmarks" / "output"
VMD_DIR = OUT_DIR / "vmd"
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


def build_unified_fig1() -> None:
    """Build unified Figure 1: small VMD cartoon + contact map above 1D FES."""
    apply_publication_style()
    summary = json.loads((OUT_DIR / "benchmark_summary.json").read_text())
    tm_lookup = {
        (r["protein"], r["level"], r["method"]): r["tm_K"] for r in summary
    }

    fig = plt.figure(figsize=(9.8, 6.4))
    outer = gridspec.GridSpec(
        3,
        3,
        figure=fig,
        height_ratios=[0.72, 1.0, 1.0],
        hspace=0.26,
        wspace=0.24,
        left=0.07,
        right=0.985,
        top=0.90,
        bottom=0.075,
    )

    row_labels = [["A", "B", "C"], ["D", "E", "F"], ["G", "H", "I"]]
    legend_handles = None
    legend_labels = None

    for col, prot in enumerate(PROTEINS):
        pid = prot["id"]
        model = WSMEModel.from_pdb(
            prot["pdb"],
            chain=prot["chain"],
            stride_path=prot["stride"],
            block_size=prot["block_size"],
        )
        cmap = model.contact_map
        n_res = cmap.n_res
        n_blk = cmap.n_blocks
        bsize = cmap.block_size

        # --- Row 0: mini VMD cartoon (left) + mini split contact map (right) ---
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[0, col], width_ratios=[1.05, 1.0], wspace=0.06
        )
        ax_img = fig.add_subplot(inner[0, 0])
        img = imread(VMD_DIR / f"{pid}.png")
        ax_img.imshow(img)
        ax_img.axis("off")

        ax_cm = fig.add_subplot(inner[0, 1])
        res_mat = cmap.sr_contacts
        b_ids = cmap.block_ids
        blk_sym = cmap.block_contacts + cmap.block_contacts.T
        blk_res = blk_sym[np.ix_(b_ids, b_ids)] / (
            cmap.block_sizes[b_ids][:, None] * cmap.block_sizes[b_ids][None, :]
        )
        combined = np.zeros((n_res, n_res), dtype=np.float64)
        iu, ju = np.triu_indices(n_res, k=1)
        combined[ju, iu] = np.log1p(res_mat[iu, ju])
        combined[iu, ju] = np.log1p(blk_res[iu, ju] * (bsize**2))

        ax_cm.imshow(
            combined,
            origin="lower",
            cmap="Blues",
            aspect="equal",
            extent=[1, n_res, 1, n_res],
            interpolation="nearest",
        )
        ax_cm.plot([1, n_res], [1, n_res], color="0.4", ls="--", lw=0.6)
        ax_cm.set_xticks([])
        ax_cm.set_yticks([])
        for sp in ax_cm.spines.values():
            sp.set_linewidth(0.6)
            sp.set_color("0.45")
        ax_cm.text(
            0.05,
            0.94,
            "Res",
            transform=ax_cm.transAxes,
            fontsize=6.5,
            color="#154360",
            fontweight="bold",
            va="top",
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.6},
        )
        ax_cm.text(
            0.95,
            0.06,
            f"Blk $L={bsize}$",
            transform=ax_cm.transAxes,
            fontsize=6.5,
            color="#154360",
            fontweight="bold",
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 0.6},
        )

        # Column title spanning the cartoon + contact map pair
        pos_l = ax_img.get_position()
        pos_r = ax_cm.get_position()
        x_mid = 0.5 * (pos_l.x0 + pos_r.x1)
        fig.text(
            x_mid,
            pos_l.y1 + 0.012,
            f"{row_labels[0][col]}  {prot['name']} ({n_res} aa, {prot['fold']})",
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
        )

        # --- Rows 1 & 2: single-residue and block 1D FES ---
        for row_idx, level in enumerate(("residue", "block"), start=1):
            ax = fig.add_subplot(outer[row_idx, col])
            y_tops = []
            for method in VALID_METHODS:
                t_m = tm_lookup[(pid, level, method)]
                res = model.solve(
                    method,
                    level=level,
                    temperature=t_m,
                    compute_pathway=False,
                    compute_2d=False,
                )
                st = METHOD_STYLES[method]
                lw = 1.85 if method in ("dsawl", "exact") else 1.35
                ax.plot(
                    res.rc_fraction,
                    res.fes_1d,
                    label=st["label"],
                    color=st["color"],
                    ls=st["ls"],
                    lw=lw,
                )
                interior = res.fes_1d[1:]
                finite = interior[np.isfinite(interior)]
                if len(finite):
                    y_tops.append(float(np.percentile(finite, 96)))

            if legend_handles is None:
                legend_handles, legend_labels = ax.get_legend_handles_labels()

            ymax = max(25.0, min(max(y_tops) * 1.25, 72.0))
            ax.set_ylim(-1.5, ymax)
            ax.set_xlim(0.0, 1.0)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            tag = (
                f"Residue ($N={n_res}$)"
                if level == "residue"
                else f"Block ($L={bsize}, N_b={n_blk}$)"
            )
            ax.text(
                0.03,
                0.95,
                f"{row_labels[row_idx][col]}  {tag}",
                transform=ax.transAxes,
                fontsize=8.0,
                fontweight="bold",
                va="top",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.2},
            )
            if row_idx == 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel("Fraction of native units ($n / N$)")
            if col == 0:
                ax.set_ylabel(r"Free energy at $T_m$ (kJ mol$^{-1}$)")

    fig.legend(
        legend_handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=4,
        frameon=False,
        fontsize=8.8,
    )

    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig1_fes_comparison.pdf")
        fig.savefig(dest / "fig1_fes_comparison.png", dpi=300)
    plt.close(fig)
    print("Saved unified fig1_fes_comparison.pdf/.png")


def build_villin_tp_fig2() -> None:
    """Build Figure 2: Villin HP35 (2F4K) transition-path analysis & folding mechanisms."""
    apply_publication_style()
    VMD_DIR.mkdir(parents=True, exist_ok=True)

    villin_pdb = DATA_DIR / "2F4K.pdb"
    aligned_pdb = VMD_DIR / "2F4K_aligned.pdb"
    _write_pca_aligned_pdb(villin_pdb, aligned_pdb, chain="A")
    villin_png = _render_vmd_protein(aligned_pdb, VMD_DIR / "2F4K", zoom=1.30)
    print(f"Rendered VMD cartoon: {villin_png.name}")

    # Calibrate Villin HP35 to experimental Tm = 361.0 K (Lindorff-Larsen 2011)
    model = WSMEModel.from_pdb(villin_pdb, chain="A", block_size=1)
    eps_cal, res_tm, met_tm = model.calibrate_vdw_energy(
        target_tm=361.0,
        method="dsawl",
        level="residue",
        tol=1e-4,
        update_params=True,
    )
    res_2d = model.solve(
        "dsawl", level="residue", temperature=361.0, compute_pathway=True, compute_2d=True
    )
    elems = detect_ss_elements(
        model.contact_map.ss_mask, ss_codes=model.contact_map.ss_codes, min_length=4
    )
    print(
        f"Villin HP35 (2F4K, {model.structure.n_res} aa): eps_cal={eps_cal*1000:.2f} J/mol, "
        f"barrier={met_tm.barrier_kj:.2f} kJ/mol ({met_tm.barrier_kt:.2f} RT), "
        f"elements={[(e.index, e.ss_type, e.start+1, e.end+1) for e in elems]}"
    )

    tp = model.simulate_transition_paths(
        level="residue",
        temperature=361.0,
        n_paths=1000,
        max_steps=4_000_000,
        rc_unfolded=max(5, met_tm.rc_unfolded),
        rc_folded=min(29, met_tm.rc_folded),
        elements=elems,
        seed=42,
    )
    print(
        f"Collected {tp.n_paths} TPs; top mechanisms: "
        + ", ".join(
            f"{k}:{v:.2f}"
            for k, v in sorted(tp.mechanism_fractions.items(), key=lambda kv: -kv[1])[:4]
        )
    )

    # Save Villin summary metrics for manuscript text
    villin_stats = {
        "n_res": model.structure.n_res,
        "tm_exp_K": 361.0,
        "eps_cal_J_mol": round(eps_cal * 1000.0, 2),
        "barrier_kj": round(met_tm.barrier_kj, 2),
        "barrier_kt": round(met_tm.barrier_kt, 2),
        "n_paths": tp.n_paths,
        "mean_t_tp": round(float(np.mean(tp.tp_times)), 2),
        "median_t_tp": round(float(np.median(tp.tp_times)), 2),
        "mechanisms": {k: round(v, 3) for k, v in tp.mechanism_fractions.items()},
    }
    (OUT_DIR / "villin_tp_summary.json").write_text(
        json.dumps(villin_stats, indent=2) + "\n"
    )

    # Compose 1x4 horizontal figure: A (VMD + 2D FES), B (P(t_TP)), C (Mechanisms), D (P_i(t/t_TP) + SS sidebar)
    fig = plt.figure(figsize=(9.8, 2.85))
    gs = gridspec.GridSpec(
        1,
        4,
        figure=fig,
        width_ratios=[1.08, 0.92, 0.95, 1.32],
        wspace=0.44,
        left=0.055,
        right=0.925,
        top=0.87,
        bottom=0.18,
    )

    # Panel A: 2D FES with VMD cartoon inset
    ax_a = fig.add_subplot(gs[0, 0])
    fes2d = res_2d.fes_2d
    n_n, n_c = fes2d.shape[0] - 1, fes2d.shape[1] - 1
    im_a = ax_a.imshow(
        fes2d.T,
        origin="lower",
        aspect="auto",
        extent=[0, n_n, 0, n_c],
        cmap="viridis_r",
        vmin=0.0,
        vmax=20.0,
    )
    ax_a.set_xlabel(r"$n_N$ (N-term. res.)")
    ax_a.set_ylabel(r"$n_C$ (C-term. res.)")
    ax_a.set_title("A  HP35 2D FES (361 K)", loc="left", fontsize=8.5, fontweight="bold")
    cb_a = fig.colorbar(im_a, ax=ax_a, shrink=0.85, pad=0.03)
    cb_a.ax.set_title(r"$F$", fontsize=7.5, pad=2)
    cb_a.ax.tick_params(labelsize=7.0)

    # Small VMD cartoon inset in lower-right corner of 2D FES
    ax_in = ax_a.inset_axes([0.48, 0.04, 0.48, 0.46])
    ax_in.imshow(imread(villin_png))
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    for sp in ax_in.spines.values():
        sp.set_edgecolor("white")
        sp.set_linewidth(1.0)

    # Panel B: P(t_TP)
    ax_b = fig.add_subplot(gs[0, 1])
    times = tp.tp_times
    t_hi = float(np.percentile(times, 98.5))
    bins = np.linspace(0.0, max(t_hi, 1e-9), 22)
    hist, edges = np.histogram(times, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax_b.plot(centers, hist, color="#1F2C75", lw=1.6)
    ax_b.fill_between(centers, 0, hist, color="#1F2C75", alpha=0.14)
    ax_b.set_xlim(0.0, t_hi)
    ax_b.set_ylim(bottom=0.0)
    ax_b.set_xlabel(r"$t_{\mathrm{TP}}$ ($1/k_0$)")
    ax_b.set_ylabel(r"$P(t_{\mathrm{TP}})$")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_title(
        f"B  TP time ($N_{{\\mathrm{{TP}}}}={tp.n_paths}$)",
        loc="left",
        fontsize=8.5,
        fontweight="bold",
    )

    # Panel C: Order of helix formation
    ax_c = fig.add_subplot(gs[0, 2])
    labels = list(tp.mechanism_fractions.keys())
    fracs = [tp.mechanism_fractions[k] for k in labels]
    x = np.arange(len(labels))
    ax_c.bar(x, fracs, width=0.58, color="#C0392B", edgecolor="none")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(labels, fontsize=7.5)
    ax_c.set_ylim(0.0, max(0.55, max(fracs) * 1.15))
    ax_c.set_xlabel("Helix formation order")
    ax_c.set_ylabel("Fraction of TPs")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title("C  Folding mechanisms", loc="left", fontsize=8.5, fontweight="bold")

    # Panel D: Time-rescaled residue folding profile P_i(t/t_TP) with U baseline & SS sidebar
    ax_d = fig.add_subplot(gs[0, 3])
    n_res, n_bins = tp.tp_profile.shape
    n_pre = max(6, n_bins // 5)
    pre_block = np.repeat(tp.pre_tp_profile[:, np.newaxis], n_pre, axis=1)
    combined = np.hstack([pre_block, tp.tp_profile])
    x_min = -n_pre / n_bins
    im_d = ax_d.imshow(
        combined,
        origin="lower",
        aspect="auto",
        extent=[x_min, 1.0, 0.5, n_res + 0.5],
        cmap="rainbow_r",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax_d.axvline(0.0, color="white", ls="--", lw=0.9)
    for elem in elems:
        ax_d.axhline(elem.start + 0.5, color="white", ls="--", lw=0.75)
        ax_d.axhline(elem.end + 1.5, color="white", ls="--", lw=0.75)
    ax_d.set_xlim(x_min, 1.0)
    ax_d.set_ylim(0.5, n_res + 0.5)
    ax_d.set_xticks([x_min * 0.5, 0.0, 0.5, 1.0])
    ax_d.set_xticklabels(["U", "0", "0.5", "1"])
    ax_d.set_xlabel(r"Rescaled TP time ($t/t_{\mathrm{TP}}$)")
    ax_d.set_ylabel("Residue")
    ax_d.set_title("D  TP residue profile", loc="left", fontsize=8.5, fontweight="bold")

    # VMD-colored helix sidebar
    ax_ss = ax_d.inset_axes([1.02, 0.0, 0.09, 1.0], transform=ax_d.transAxes)
    ax_ss.set_xlim(0.0, 1.0)
    ax_ss.set_ylim(0.5, n_res + 0.5)
    ax_ss.axis("off")
    ax_ss.plot([0.5, 0.5], [1.0, float(n_res)], color="0.7", lw=1.0, zorder=1)
    for elem in elems:
        y0 = elem.start + 0.65
        y1 = elem.end + 1.35
        patch = mpl.patches.FancyBboxPatch(
            (0.12, y0),
            0.76,
            y1 - y0,
            boxstyle="round,pad=0.0,rounding_size=0.22",
            facecolor="#8E44AD",
            edgecolor="#4A235A",
            lw=0.75,
            zorder=3,
        )
        ax_ss.add_patch(patch)
        ax_ss.text(
            0.5,
            0.5 * (y0 + y1),
            str(elem.index),
            color="white",
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            zorder=4,
        )
    ax_ss.set_title("SS", fontsize=7.2, pad=2)

    cax = ax_d.inset_axes([1.16, 0.04, 0.055, 0.92], transform=ax_d.transAxes)
    cb_d = fig.colorbar(im_d, cax=cax)
    cb_d.set_ticks([0.1, 0.5, 0.9])
    cb_d.ax.tick_params(labelsize=7.0)
    cb_d.ax.set_title(r"$P_i$", fontsize=7.5, pad=2)

    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig2_villin_tp_mechanisms.pdf")
        fig.savefig(dest / "fig2_villin_tp_mechanisms.png", dpi=300)
    plt.close(fig)
    print("Saved fig2_villin_tp_mechanisms.pdf/.png")


if __name__ == "__main__":
    build_unified_fig1()
    build_villin_tp_fig2()
