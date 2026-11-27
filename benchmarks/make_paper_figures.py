"""
Generate the two publication figures for the pyWSME Bioinformatics Applications Note:

- Figure 1 (fig1_fes_comparison.pdf):
    Unified 3-column layout (CI2, FynSH3, Adenylate Kinase) with:
      * Row 1: small VMD/Tachyon cartoon (extending left of the PMF y-axis) +
               small split residue/block contact map
      * Row 2: single-residue (L=1) 1D FES for SSA, DSA, DSAw/L, Exact 2^N
      * Row 3: block-WSME (L=2, 2, 3) 1D FES for SSA, DSA, DSAw/L, Exact 2^N

- Figure 2 (fig2_villin_tp_mechanisms.pdf):
    Vertical 2x2 + full-width bottom row layout on Villin HP35 (2F4K, 35 aa,
    calibrated to Tm_exp = 361 K, N_TP = 1000):
      * (A) VMD/Tachyon cartoon of Villin HP35
      * (B) Representative Gillespie KMC folding trajectory n(t)/N
      * (C) Transition-path time distribution P(t_TP)
      * (D) Fraction of TPs by helix formation order
      * (E) Full-width time-rescaled residue folding profile P_i(t/t_TP) with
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
    """Build unified Figure 1 with larger PMF fonts and cartoons reaching left of y-axis."""
    apply_publication_style()
    mpl.rcParams.update(
        {
            "axes.labelsize": 11.2,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 10.5,
        }
    )

    summary = json.loads((OUT_DIR / "benchmark_summary.json").read_text())
    tm_lookup = {
        (r["protein"], r["level"], r["method"]): r["tm_K"] for r in summary
    }

    fig = plt.figure(figsize=(10.2, 6.7))
    outer = gridspec.GridSpec(
        3,
        3,
        figure=fig,
        height_ratios=[0.74, 1.0, 1.0],
        hspace=0.26,
        wspace=0.25,
        left=0.075,
        right=0.985,
        top=0.895,
        bottom=0.08,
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

        # --- Row 0: VMD cartoon (reaching left of PMF y-axis) + split contact map ---
        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[0, col], width_ratios=[1.12, 0.98], wspace=0.04
        )
        ax_img = fig.add_subplot(inner[0, 0])
        img = imread(VMD_DIR / f"{pid}.png")
        ax_img.imshow(img)
        ax_img.axis("off")

        # Shift cartoon left so it extends slightly beyond the PMF y-axis
        pos_img = ax_img.get_position()
        shift_l = 0.032
        ax_img.set_position(
            [pos_img.x0 - shift_l, pos_img.y0 - 0.005, pos_img.width + shift_l, pos_img.height + 0.01]
        )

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
        ax_cm.plot([1, n_res], [1, n_res], color="0.4", ls="--", lw=0.65)
        ax_cm.set_xticks([])
        ax_cm.set_yticks([])
        for sp in ax_cm.spines.values():
            sp.set_linewidth(0.7)
            sp.set_color("0.45")
        ax_cm.text(
            0.05,
            0.94,
            "Res",
            transform=ax_cm.transAxes,
            fontsize=7.6,
            color="#154360",
            fontweight="bold",
            va="top",
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 0.8},
        )
        ax_cm.text(
            0.95,
            0.06,
            f"Blk $L={bsize}$",
            transform=ax_cm.transAxes,
            fontsize=7.6,
            color="#154360",
            fontweight="bold",
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 0.8},
        )

        pos_l = ax_img.get_position()
        pos_r = ax_cm.get_position()
        x_mid = 0.5 * (pos_l.x0 + pos_r.x1)
        fig.text(
            x_mid,
            pos_r.y1 + 0.015,
            f"{row_labels[0][col]}  {prot['name']} ({n_res} aa, {prot['fold']})",
            ha="center",
            va="bottom",
            fontsize=10.2,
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
                lw = 2.0 if method in ("dsawl", "exact") else 1.5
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
                fontsize=9.4,
                fontweight="bold",
                va="top",
                bbox={"facecolor": "white", "alpha": 0.80, "edgecolor": "none", "pad": 1.4},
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
        fontsize=10.5,
    )

    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig1_fes_comparison.pdf")
        fig.savefig(dest / "fig1_fes_comparison.png", dpi=300)
    plt.close(fig)
    print("Saved unified fig1_fes_comparison.pdf/.png")


def build_villin_tp_fig2(force_rerun: bool = False) -> None:
    """Build vertical 2x2 + full-width bottom row Figure 2 on Villin HP35 (2F4K)."""
    apply_publication_style()
    mpl.rcParams.update(
        {
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 8.5,
        }
    )
    VMD_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = OUT_DIR / "villin_tp_1000_cache.npz"

    villin_pdb = DATA_DIR / "2F4K.pdb"
    villin_png = VMD_DIR / "2F4K.png"
    if not villin_png.exists():
        aligned_pdb = VMD_DIR / "2F4K_aligned.pdb"
        _write_pca_aligned_pdb(villin_pdb, aligned_pdb, chain="A")
        _render_vmd_protein(aligned_pdb, VMD_DIR / "2F4K", zoom=1.30)

    model = WSMEModel.from_pdb(villin_pdb, chain="A", block_size=1)
    eps_cal, _, met_tm = model.calibrate_vdw_energy(
        target_tm=361.0,
        method="dsawl",
        level="residue",
        tol=1e-4,
        update_params=True,
    )
    elems = detect_ss_elements(
        model.contact_map.ss_mask, ss_codes=model.contact_map.ss_codes, min_length=4
    )

    if cache_npz.exists() and not force_rerun:
        data = np.load(cache_npz, allow_pickle=True)
        tp_times = data["tp_times"]
        tp_profile = data["tp_profile"]
        pre_tp_profile = data["pre_tp_profile"]
        traj_time = data["traj_time"]
        traj_rc = data["traj_rc"]
        rc_u = int(data["rc_u"])
        rc_f = int(data["rc_f"])
        mech_keys = list(data["mech_keys"])
        mech_vals = list(data["mech_vals"])
        n_paths = int(len(tp_times))
    else:
        rc_u = max(5, met_tm.rc_unfolded)
        rc_f = min(29, met_tm.rc_folded)
        tp = model.simulate_transition_paths(
            level="residue",
            temperature=361.0,
            n_paths=1000,
            max_steps=4_000_000,
            rc_unfolded=rc_u,
            rc_folded=rc_f,
            elements=elems,
            max_traj_points=6000,
            seed=42,
        )
        tp_times = tp.tp_times
        tp_profile = tp.tp_profile
        pre_tp_profile = tp.pre_tp_profile
        traj_time = tp.traj_time
        traj_rc = tp.traj_rc
        mech_keys = list(tp.mechanism_fractions.keys())
        mech_vals = [tp.mechanism_fractions[k] for k in mech_keys]
        n_paths = tp.n_paths
        np.savez(
            cache_npz,
            tp_times=tp_times,
            tp_profile=tp_profile,
            pre_tp_profile=pre_tp_profile,
            traj_time=traj_time,
            traj_rc=traj_rc,
            rc_u=rc_u,
            rc_f=rc_f,
            mech_keys=np.array(mech_keys),
            mech_vals=np.array(mech_vals),
        )
        villin_stats = {
            "n_res": model.structure.n_res,
            "tm_exp_K": 361.0,
            "eps_cal_J_mol": round(eps_cal * 1000.0, 2),
            "barrier_kj": round(met_tm.barrier_kj, 2),
            "barrier_kt": round(met_tm.barrier_kt, 2),
            "n_paths": n_paths,
            "mean_t_tp": round(float(np.mean(tp_times)), 2),
            "median_t_tp": round(float(np.median(tp_times)), 2),
            "mechanisms": {k: round(float(v), 3) for k, v in zip(mech_keys, mech_vals)},
        }
        (OUT_DIR / "villin_tp_summary.json").write_text(
            json.dumps(villin_stats, indent=2) + "\n"
        )

    n_res = model.structure.n_res

    # Fit WT Villin HP35 (1YRF) DSC excess heat capacity (Henry, Best & Eaton 2013 Fig. 2C)
    from scipy.optimize import least_squares
    from pywsme import WSMEParameters

    dsc_csv = ROOT / "examples" / "data" / "henry2013_fig2c_dsc.csv"
    dsc_arr = np.loadtxt(dsc_csv, delimiter=",", skiprows=1)
    T_dsc = dsc_arr[:, 0]
    cp_exp_kj = dsc_arr[:, 2]
    m_1yrf = WSMEModel.from_pdb(
        DATA_DIR / "1YRF.pdb", pH=5.0, block_size=1, params=WSMEParameters(delta_cp=0.0)
    )
    T_dsc_grid = np.linspace(280.0, 405.0, 55)

    def _eval_villin_cp(vdw, ds):
        m_1yrf.params.vdw_energy = float(vdw)
        m_1yrf.params.delta_s = float(ds)
        m_1yrf.log_z_res = m_1yrf._compute_residue_entropies()
        lz = np.empty_like(T_dsc_grid)
        pf = np.empty_like(T_dsc_grid)
        for ii, TT in enumerate(T_dsc_grid):
            rr = m_1yrf.solve("exact", level="residue", temperature=float(TT), compute_pathway=False, compute_2d=False)
            lz[ii] = rr.log_z
            pf[ii] = rr.analyze(gas_constant=m_1yrf.params.gas_constant).p_folded
        fe = m_1yrf.params.gas_constant * T_dsc_grid * lz
        cp_ex = T_dsc_grid * np.gradient(np.gradient(fe, T_dsc_grid), T_dsc_grid)
        # Linear baseline step c0 + c1*(1 - P_F) via variable projection
        cp_ex_e = np.interp(T_dsc, T_dsc_grid, cp_ex)
        pu_e = 1.0 - np.interp(T_dsc, T_dsc_grid, pf)
        X = np.column_stack([np.ones_like(pu_e), pu_e])
        coef, _, _, _ = np.linalg.lstsq(X, cp_exp_kj - cp_ex_e, rcond=None)
        cp_pred_e = cp_ex_e + X @ coef
        cp_pred_g = cp_ex + coef[0] + coef[1] * (1.0 - pf)
        return cp_pred_e, cp_pred_g

    opt_dsc = least_squares(
        lambda th: _eval_villin_cp(th[0], th[1])[0] - cp_exp_kj,
        x0=[-0.111, -0.018],
        bounds=([-0.25, -0.035], [-0.02, -0.005]),
        xtol=1e-5,
        ftol=1e-5,
    )
    cp_pred_e, cp_pred_g = _eval_villin_cp(*opt_dsc.x)
    r2_dsc = 1.0 - np.sum((cp_pred_e - cp_exp_kj) ** 2) / np.sum((cp_exp_kj - cp_exp_kj.mean()) ** 2)
    print(f"Villin 1YRF DSC fit: vdw={opt_dsc.x[0]*1000:.2f} J/mol, dS={opt_dsc.x[1]*1000:.2f} J/(mol K), R^2={r2_dsc:.4f}")

    # Vertical layout: 3x2 top + 1 full-width panel on bottom
    fig = plt.figure(figsize=(5.6, 8.2))
    gs = gridspec.GridSpec(
        4,
        2,
        figure=fig,
        height_ratios=[0.92, 0.95, 0.95, 1.18],
        hspace=0.44,
        wspace=0.35,
        left=0.13,
        right=0.835,
        top=0.965,
        bottom=0.06,
    )

    # --- (A) Nice VMD/Tachyon cartoon of Villin HP35 ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(imread(villin_png))
    ax_a.axis("off")
    ax_a.set_title("A  Villin HP35", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (B) Experimental DSC excess heat capacity fit (1YRF, Henry 2013) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(T_dsc, cp_exp_kj, color="#C0392B", s=16, zorder=3, label="DSC exp.")
    ax_b.plot(T_dsc_grid, cp_pred_g, color="black", lw=1.7, zorder=4, label=f"$R^2={r2_dsc:.3f}$")
    ax_b.set_xlim(280, 405)
    ax_b.set_ylim(-0.2, 7.2)
    ax_b.set_xlabel("Temperature (K)")
    ax_b.set_ylabel(r"$C_p^{\mathrm{ex}}$ (kJ mol$^{-1}$ K$^{-1}$)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=False, fontsize=7.2, loc="upper left", handlelength=1.4)
    ax_b.set_title("B  DSC heat capacity", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (C) Representative KMC folding time series ---
    ax_c = fig.add_subplot(gs[1, 0])
    n_show = len(traj_time)
    t_seg = traj_time[:n_show]
    q_seg = traj_rc[:n_show] / float(n_res)
    ax_c.plot(t_seg, q_seg, color="#1F2C75", lw=0.6)
    ax_c.axhline(rc_u / float(n_res), color="#C0392B", ls="--", lw=1.0)
    ax_c.axhline(rc_f / float(n_res), color="#1F77B4", ls="--", lw=1.0)
    ax_c.set_xlim(t_seg[0], t_seg[-1])
    ax_c.set_ylim(-0.02, 1.05)
    ax_c.set_xlabel(r"Time ($1/k_0$)")
    ax_c.set_ylabel(r"Nativeness ($n/N$)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title("C  KMC trajectory (361 K)", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (D) P(t_TP) ---
    ax_d = fig.add_subplot(gs[1, 1])
    t_hi = float(np.percentile(tp_times, 98.5))
    bins = np.linspace(0.0, max(t_hi, 1e-9), 26)
    hist, edges = np.histogram(tp_times, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax_d.plot(centers, hist, color="#1F2C75", lw=1.7)
    ax_d.fill_between(centers, 0, hist, color="#1F2C75", alpha=0.14)
    ax_d.set_xlim(0.0, t_hi)
    ax_d.set_ylim(bottom=0.0)
    ax_d.set_xlabel(r"$t_{\mathrm{TP}}$ ($1/k_0$)")
    ax_d.set_ylabel(r"$P(t_{\mathrm{TP}})$")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title(
        f"D  TP time ($N_{{\\mathrm{{TP}}}}={n_paths}$)",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=4,
    )

    # --- (E) Fraction of TPs by helix formation order ---
    ax_e = fig.add_subplot(gs[2, :])
    x = np.arange(len(mech_keys))
    ax_e.bar(x, mech_vals, width=0.52, color="#C0392B", edgecolor="none")
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(mech_keys, fontsize=9.2)
    ax_e.set_ylim(0.0, max(0.50, max(mech_vals) * 1.15))
    ax_e.set_xlabel("Helix formation order")
    ax_e.set_ylabel("Fraction of TPs")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.set_title("E  Folding mechanisms", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (F) Full-width time-rescaled residue folding profile + VMD SS sidebar ---
    ax_f = fig.add_subplot(gs[3, :])
    n_bins = tp_profile.shape[1]
    n_pre = max(6, n_bins // 5)
    pre_block = np.repeat(pre_tp_profile[:, np.newaxis], n_pre, axis=1)
    combined = np.hstack([pre_block, tp_profile])
    x_min = -n_pre / n_bins
    im_e = ax_f.imshow(
        combined,
        origin="lower",
        aspect="auto",
        extent=[x_min, 1.0, 0.5, n_res + 0.5],
        cmap="rainbow_r",
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax_f.axvline(0.0, color="white", ls="--", lw=1.0)
    for elem in elems:
        ax_f.axhline(elem.start + 0.5, color="white", ls="--", lw=0.85)
        ax_f.axhline(elem.end + 1.5, color="white", ls="--", lw=0.85)
    ax_f.set_xlim(x_min, 1.0)
    ax_f.set_ylim(0.5, n_res + 0.5)
    ax_f.set_xticks([x_min * 0.5, 0.0, 0.5, 1.0])
    ax_f.set_xticklabels(["U", "0", "0.5", "1"])
    ax_f.set_xlabel(r"Fraction of transition path ($t / t_{\mathrm{TP}}$)")
    ax_f.set_ylabel("Residue number")
    ax_f.set_title("F  Residue folding along transition paths", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # VMD-colored helix sidebar
    ax_ss = ax_f.inset_axes([1.02, 0.0, 0.055, 1.0], transform=ax_f.transAxes)
    ax_ss.set_xlim(0.0, 1.0)
    ax_ss.set_ylim(0.5, n_res + 0.5)
    ax_ss.axis("off")
    ax_ss.plot([0.5, 0.5], [1.0, float(n_res)], color="0.7", lw=1.1, zorder=1)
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
            lw=0.8,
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
            fontsize=8.2,
            fontweight="bold",
            zorder=4,
        )
    ax_ss.set_title("SS", fontsize=8.5, pad=3)

    cax = ax_f.inset_axes([1.105, 0.04, 0.035, 0.92], transform=ax_f.transAxes)
    cb_e = fig.colorbar(im_e, cax=cax)
    cb_e.set_ticks([0.1, 0.5, 0.9])
    cb_e.ax.tick_params(labelsize=8.5)
    cb_e.ax.set_title(r"$P_i$", fontsize=9.0, pad=3)

    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig2_villin_tp_mechanisms.pdf")
        fig.savefig(dest / "fig2_villin_tp_mechanisms.png", dpi=300)
    plt.close(fig)
    print("Saved vertical 2x2+1 fig2_villin_tp_mechanisms.pdf/.png")


if __name__ == "__main__":
    build_unified_fig1()
    build_villin_tp_fig2(force_rerun=False)
