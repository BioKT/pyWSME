"""
Generate the two publication figures for the pyWSME Bioinformatics Applications Note:

- Figure 1 (fig1_fes_comparison.pdf):
    3-column layout (CI2, FynSH3, Adenylate Kinase), all residue level (L=1):
      * Row 1: VMD/Tachyon cartoon + residue contact map
      * Row 2: 1D FES for SSA, DSA, DSAw/L, Exact 2^N (each at its own Tm)
      * Row 3: folding pathway p_i(n), exact solver at its Tm

- Supplementary Figure S1 (figS1_block_fes.pdf):
    Same layout at block level (L=2, 2, 3); built by build_fes_figure("block")

- Figure 2 (fig2_villin_tp_mechanisms.pdf; analysis copy benchmarks/output/villin_tp_mechanisms_v2.pdf):
    Villin HP35 with ONE parameter set, from the Notebook 4 DSC fit
    (pywsme.fit_dsc_cp; 1YRF, pH 5.0, block L=2, dsawl, two-line baseline):
      * (A) VMD/Tachyon cartoon of 1YRF
      * (B) DSC excess heat capacity fit (Henry et al. 2013 Fig. 2C data)
      * (C) Representative block-level Gillespie KMC trajectory n(t)/N_b at the model Tm
      * (D) Transition-path time distribution P(t_TP), mean with 95% bootstrap CI
      * (E) Fraction of TPs by helix formation order with 95% bootstrap CI
      * (F) Time-rescaled residue folding profile P_i(t/t_TP) with pre-TP baseline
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
    fit_dsc_cp,
)
from pywsme.plotting import FOLDING_CMAP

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
        "stride": None,
        "chain": None,
        "block_size": 2,
        "zoom": 1.25,
        "rot_xyz": (-35.0, 30.0, 0.0),
    },
    {
        "id": "FynSH3",
        "name": "FynSH3 (1NYF)",
        "fold": r"all-$\beta$",
        "pdb": DATA_DIR / "1NYF.pdb",
        "stride": None,
        "chain": None,
        "block_size": 2,
        "zoom": 1.25,
        "rot_xyz": (0.0, 180.0, 0.0),
    },
    {
        "id": "AdK",
        "name": "Adenylate Kinase (4AKE)",
        "fold": "3-domain",
        "pdb": DATA_DIR / "4AKE.pdb",
        "stride": None,
        "chain": "A",
        "block_size": 3,
        "zoom": 1.20,
        "rot_xyz": (0.0, 180.0, 0.0),
    },
]


def _plot_fes_panel(ax, model, pid, level, tm_lookup, label):
    """Plot the 1D FES of all solvers at their own Tm; return legend handles."""
    cmap = model.contact_map
    y_tops = []
    for method in VALID_METHODS:
        res = model.solve(
            method,
            level=level,
            temperature=tm_lookup[(pid, level, method)],
            compute_pathway=False,
            compute_2d=False,
        )
        st = METHOD_STYLES[method]
        lw = 2.0 if method in ("dsawl", "exact") else 1.5
        ax.plot(res.rc_fraction, res.fes_1d, label=st["label"],
                color=st["color"], ls=st["ls"], lw=lw)
        interior = res.fes_1d[1:]
        finite = interior[np.isfinite(interior)]
        if len(finite):
            y_tops.append(float(np.percentile(finite, 96)))

    ymax = max(25.0, min(max(y_tops) * 1.25, 72.0))
    ax.set_ylim(-1.5, ymax)
    ax.set_xlim(0.0, 1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    tag = (
        f"Residue ($N={cmap.n_res}$)"
        if level == "residue"
        else f"Block ($L={cmap.block_size}, N_b={cmap.n_blocks}$)"
    )
    ax.set_title(f"{label}  {tag}", loc="left", fontsize=12.2,
                 fontweight="bold", pad=6)
    return ax.get_legend_handles_labels()


def _load_tm_lookup():
    summary = json.loads((OUT_DIR / "benchmark_summary.json").read_text())
    return {(r["protein"], r["level"], r["method"]): r["tm_K"] for r in summary}


def _contact_image(cmap, level):
    """Full symmetric log(1+contacts) map at residue or block level."""
    if level == "residue":
        mat = np.triu(cmap.sr_contacts, k=1)
    else:
        # Block diagonal holds intra-block contacts; keep it.
        mat = np.triu(cmap.block_contacts)
    mat = mat + np.triu(mat, k=1).T
    return np.log1p(mat)


FIG_SPECS = {
    "residue": {"stem": "fig1_fes_comparison"},
    "block": {"stem": "figS1_block_fes"},
}


def build_fes_figure(level: str = "residue", rerender_vmd: bool = False) -> None:
    """Build Fig. 1 (level='residue') or its block-level twin Fig. S1 (level='block').

    Columns: CI2, FynSH3, AdK. Rows: (A-C) cartoon + contact map at ``level``;
    (D-F) 1D FES of all four solvers, each at its own Tm; (G-I) folding
    pathway p_i(n) from the exact transfer-matrix solution at its ``level`` Tm.
    """
    if level not in FIG_SPECS:
        raise ValueError(f"level must be one of {tuple(FIG_SPECS)}, got {level!r}")
    apply_publication_style()
    mpl.rcParams.update(
        {
            "axes.labelsize": 13.0,
            "xtick.labelsize": 11.4,
            "ytick.labelsize": 11.4,
            "legend.fontsize": 12.2,
        }
    )

    tm_lookup = _load_tm_lookup()

    fig = plt.figure(figsize=(10.6, 7.2))
    # Top GridSpec: cartoons + contact maps; bottom GridSpec: FES + pathway,
    # leaving room for the solver legend in between.
    gs_top = gridspec.GridSpec(
        1, 3, figure=fig, wspace=0.27,
        left=0.082, right=0.912, top=0.925, bottom=0.715,
    )
    gs_bot = gridspec.GridSpec(
        2, 3, figure=fig, height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.27,
        left=0.082, right=0.912, top=0.610, bottom=0.090,
    )

    row_labels = [["A", "B", "C"], ["D", "E", "F"], ["G", "H", "I"]]
    legend_handles = None
    legend_labels = None
    im_fpath = None
    ax_fpath_last = None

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
        n_units = n_res if level == "residue" else cmap.n_blocks

        # --- Row 0: VMD cartoon (reaching left of PMF y-axis) + contact map ---
        vmd_png = VMD_DIR / f"{pid}.png"
        if rerender_vmd or not vmd_png.exists():
            VMD_DIR.mkdir(parents=True, exist_ok=True)
            aligned_pdb = VMD_DIR / f"{pid}_aligned.pdb"
            _write_pca_aligned_pdb(prot["pdb"], aligned_pdb, chain=prot["chain"])
            _render_vmd_protein(
                aligned_pdb,
                VMD_DIR / pid,
                zoom=prot["zoom"],
                rot_xyz=prot["rot_xyz"],
            )

        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=gs_top[0, col], width_ratios=[1.12, 0.98], wspace=0.04
        )
        ax_img = fig.add_subplot(inner[0, 0])
        ax_img.imshow(imread(vmd_png), interpolation="antialiased")
        ax_img.axis("off")
        pos_img = ax_img.get_position()
        shift_l = 0.032
        ax_img.set_position(
            [pos_img.x0 - shift_l, pos_img.y0 - 0.005,
             pos_img.width + shift_l, pos_img.height + 0.01]
        )

        ax_cm = fig.add_subplot(inner[0, 1])
        ax_cm.imshow(
            _contact_image(cmap, level),
            origin="lower",
            cmap="Blues",
            aspect="equal",
            extent=[0.5, n_units + 0.5, 0.5, n_units + 0.5],
            interpolation="nearest",
        )
        ax_cm.set_xticks([])
        ax_cm.set_yticks([])
        for sp in ax_cm.spines.values():
            sp.set_linewidth(0.7)
            sp.set_color("0.45")

        pos_r = ax_cm.get_position()
        col_x0 = gs_bot[0, col].get_position(fig).x0
        header_txt = (
            f"{row_labels[0][col]}  Adenylate Kinase (4AKE, {n_res} aa)"
            if pid == "AdK"
            else f"{row_labels[0][col]}  {prot['name']} ({n_res} aa, {prot['fold']})"
        )
        fig.text(col_x0, pos_r.y1 + 0.014, header_txt, ha="left", va="bottom",
                 fontsize=12.2, fontweight="bold")

        # --- Row 1: 1D FES of all solvers at their own Tm ---
        ax = fig.add_subplot(gs_bot[0, col])
        handles = _plot_fes_panel(ax, model, pid, level, tm_lookup,
                                  row_labels[1][col])
        if legend_handles is None:
            legend_handles, legend_labels = handles
        ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel(r"Free energy (kJ mol$^{-1}$)")

        # --- Row 2: folding pathway p_i(n), exact solver at its Tm ---
        ax_fp = fig.add_subplot(gs_bot[1, col])
        res_fp = model.solve(
            "exact",
            level=level,
            temperature=tm_lookup[(pid, level, "exact")],
            compute_pathway=True,
            compute_2d=False,
        )
        im_fpath = ax_fp.imshow(
            res_fp.folding_pathway,
            origin="lower",
            aspect="auto",
            extent=[0.0, 1.0, 0.5, n_res + 0.5],
            cmap=FOLDING_CMAP,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        ax_fp.set_xlim(0.0, 1.0)
        ax_fp.set_ylim(0.5, n_res + 0.5)
        ax_fp.set_xlabel("Fraction of native units ($n / N$)")
        if col == 0:
            ax_fp.set_ylabel("Residue index")
        ax_fp.set_title(
            f"{row_labels[2][col]}  " + r"Folding pathway $p_i(n)$",
            loc="left", fontsize=12.2, fontweight="bold", pad=6,
        )
        ax_fpath_last = ax_fp

    # Shared colorbar alongside the pathway row
    pos_fp = ax_fpath_last.get_position()
    cax_fp = fig.add_axes([pos_fp.x1 + 0.012, pos_fp.y0, 0.014, pos_fp.height])
    cb_fp = fig.colorbar(im_fpath, cax=cax_fp)
    cb_fp.set_ticks([0.0, 0.5, 1.0])
    cb_fp.ax.tick_params(labelsize=11.0)
    cb_fp.ax.set_title(r"$p_i(n)$", fontsize=11.8, pad=6)

    fig.legend(legend_handles, legend_labels, loc="center",
               bbox_to_anchor=(0.50, 0.668), ncol=4, frameon=False,
               fontsize=12.2)

    stem = FIG_SPECS[level]["stem"]
    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / f"{stem}.pdf")
        fig.savefig(dest / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png")


def _bootstrap_tp_stats(tp_times, mech_counts, n_boot=2000, seed=0):
    """95% bootstrap intervals for mean t_TP and the formation-order fractions.

    Transition paths are treated as independent draws: t_TP is resampled with
    replacement and the order counts are resampled multinomially, which is the
    same as resampling paths.
    """
    rng = np.random.default_rng(seed)
    tp_times = np.asarray(tp_times, dtype=np.float64)
    n = len(tp_times)
    means = np.array([rng.choice(tp_times, n, replace=True).mean() for _ in range(n_boot)])
    keys = list(mech_counts.keys())
    counts = np.array([mech_counts[k] for k in keys], dtype=np.float64)
    frac = counts / counts.sum()
    boot = rng.multinomial(int(counts.sum()), frac, size=n_boot) / counts.sum()
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    # Fraction of TPs in which each helix forms first (same bootstrap samples)
    helices = sorted({k[0] for k in keys})
    first = {h: np.array([k[0] == h for k in keys], dtype=np.float64) for h in helices}
    first_boot = {h: boot @ m for h, m in first.items()}
    return {
        "mean_t_tp": float(tp_times.mean()),
        "mean_t_tp_ci95": [float(x) for x in np.percentile(means, [2.5, 97.5])],
        "order_fraction": {k: float(f) for k, f in zip(keys, frac)},
        "order_ci95": {k: [float(a), float(b)] for k, a, b in zip(keys, lo, hi)},
        "first_helix_fraction": {h: float(frac @ m) for h, m in first.items()},
        "first_helix_ci95": {
            h: [float(x) for x in np.percentile(first_boot[h], [2.5, 97.5])] for h in helices
        },
    }


def _tp_dwell_stats(traj_time, traj_rc, traj_q, q_u, q_f, n_q_bins=20):
    """Fraction of transition-path time per Q bin and per n, from a full trajectory.

    TP segments are re-extracted with the rule used by
    :func:`pywsme.kinetics.simulate_transition_paths` (leave Q < q_u, reach
    Q >= q_f without returning below q_u). State i dwells for
    ``traj_time[i+1] - traj_time[i]``.
    """
    dt = np.diff(traj_time)
    rc, q = np.asarray(traj_rc)[:-1], np.asarray(traj_q)[:-1]
    in_tp = np.zeros(len(q), dtype=bool)
    start, from_u = None, True
    for i in range(len(q)):
        if q[i] < q_u:
            start, from_u = None, True
        elif q[i] >= q_f:
            if start is not None:
                in_tp[start:i] = True
            start, from_u = None, False
        elif from_u and start is None:
            start = i
    w = dt[in_tp]
    q_tp = q[in_tp]
    q_hist = np.bincount(np.minimum((q_tp * n_q_bins).astype(int), n_q_bins - 1),
                         weights=w, minlength=n_q_bins) / w.sum()
    n_hist = np.bincount(rc[in_tp], weights=w, minlength=int(rc.max()) + 1) / w.sum()
    m6 = rc == 6
    return {
        "q_bin_edges": np.linspace(0.0, 1.0, n_q_bins + 1).round(3).tolist(),
        "tp_time_fraction_by_q_bin": q_hist.round(4).tolist(),
        "tp_time_fraction_by_n": n_hist.round(4).tolist(),
        "tp_time_fraction_q_0.30_0.35": float(q_hist[6]),
        "tp_time_fraction_q_0.80_qf": float(w[(q_tp >= 0.80) & (q_tp < q_f)].sum() / w.sum()),
        "tp_time_fraction_n6": float(n_hist[6]) if len(n_hist) > 6 else 0.0,
        "q_at_n6_mean": float(np.average(q[m6], weights=dt[m6])),
        "q_at_n6_sd": float(np.sqrt(np.cov(q[m6], aweights=dt[m6]))),
        "p_eq_n_le_6": float(dt[rc <= 6].sum() / dt.sum()),
        "n_tp_segments_reextracted": int(np.sum(np.diff(in_tp.astype(int)) == 1) + int(in_tp[0])),
    }


def build_villin_tp_fig2(
    force_rerun: bool = False,
    rerender_vmd: bool = False,
    q_unfolded: float = 0.09,
    q_folded: float = 0.89,
    n_paths: int = 1000,
    seed: int = 42,
) -> None:
    """Figure 2 on Villin HP35 with ONE parameter set (the nb04 DSC fit).

    HP35 N68H crystal structure (1YRF), used as structural template; pH 5.0
    (low-pH charge set, so His68 is charged),
    block L=2, ``dsawl``. Panel B is the DSC fit from
    :func:`pywsme.fit_dsc_cp` (same call as Notebook 4); panels C-F are block-
    level Gillespie KMC at the fitted model's Tm with those parameters.
    Transition paths are defined on the fraction of native contacts Q with
    boundaries ``q_unfolded``/``q_folded`` (default 0.09/0.89, following
    Henry et al. 2013).
    """
    from pywsme import fit_dsc_cp

    apply_publication_style()
    mpl.rcParams.update(
        {
            "font.size": 9.4,
            "axes.labelsize": 9.6,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.titlesize": 10.2,
        }
    )

    tag = f"qu{q_unfolded}_qf{q_folded}_n{n_paths}_s{seed}"
    cache_npz = OUT_DIR / f"villin_tp_v2_{tag}_cache.npz"
    summary_json = OUT_DIR / "villin_tp_summary_v2.json"

    villin_pdb = DATA_DIR / "1YRF.pdb"
    villin_png = VMD_DIR / "1YRF.png"
    if rerender_vmd or not villin_png.exists():
        VMD_DIR.mkdir(parents=True, exist_ok=True)
        aligned_pdb = VMD_DIR / "1YRF_aligned.pdb"
        _write_pca_aligned_pdb(villin_pdb, aligned_pdb, chain="A")
        _render_vmd_protein(aligned_pdb, VMD_DIR / "1YRF", zoom=1.22, rot_xyz=(180.0, 20.0, 0.0))

    # --- DSC fit: identical call to Notebook 4, Example 1 ---
    dsc = np.loadtxt(ROOT / "examples" / "data" / "henry2013_fig2c_dsc.csv", delimiter=",", skiprows=1)
    T_dsc, cp_exp_kj = dsc[:, 0], dsc[:, 2]
    model = WSMEModel.from_pdb(villin_pdb, pH=5.0, block_size=2)
    fit = fit_dsc_cp(model, T_dsc, cp_exp_kj, method="dsawl", level="block", baseline_mode="two_line")
    print(
        f"Villin 1YRF DSC fit (block L=2, dsawl): vdw={fit['vdw_J_mol']:.2f} J/mol, "
        f"dS={fit['ds_J_mol_K']:.2f} J/(mol K), R^2={fit['r2']:.4f}, n_params={fit['n_params']}"
    )
    # model.params now hold the fitted values
    t_m, _, met_tm = model.find_melting_temperature(method="dsawl", level="block", tol=0.01)
    elems = detect_ss_elements(model.contact_map.ss_mask, ss_codes=model.contact_map.ss_codes, min_length=4)
    n_res = model.structure.n_res

    if cache_npz.exists() and not force_rerun:
        data = np.load(cache_npz, allow_pickle=True)
        tp_times = data["tp_times"]
        tp_profile = data["tp_profile"]
        pre_tp_profile = data["pre_tp_profile"]
        traj_time = data["traj_time"]
        traj_q = data["traj_q"]
        n_units = int(data["n_units"])
        mech_counts = dict(zip(list(data["mech_keys"]), [int(v) for v in data["mech_counts"]]))
        dwell = json.loads(str(data["dwell_json"]))
    else:
        tp = model.simulate_transition_paths(
            level="block",
            temperature=t_m,
            n_paths=n_paths,
            max_steps=20_000_000,
            q_unfolded=q_unfolded,
            q_folded=q_folded,
            elements=elems,
            max_traj_points=20_000_000,  # whole run, for the dwell statistics
            seed=seed,
        )
        if tp.n_paths < n_paths:
            raise RuntimeError(f"only {tp.n_paths}/{n_paths} TPs within max_steps")
        tp_times, tp_profile, pre_tp_profile = tp.tp_times, tp.tp_profile, tp.pre_tp_profile
        dwell = _tp_dwell_stats(tp.traj_time, tp.traj_rc, tp.traj_q, q_unfolded, q_folded)
        dwell["kmc_steps"] = int(len(tp.traj_time) - 1)
        dwell["total_time_k0inv"] = float(tp.traj_time[-1])
        # keep only the first 6000 points for panel C
        traj_time, traj_q = tp.traj_time[:6000], tp.traj_q[:6000]
        n_units = tp.n_units
        mech_counts = dict(tp.mechanism_counts)
        np.savez(
            cache_npz, tp_times=tp_times, tp_profile=tp_profile, pre_tp_profile=pre_tp_profile,
            traj_time=traj_time, traj_q=traj_q, n_units=n_units,
            mech_keys=np.array(list(mech_counts.keys())), mech_counts=np.array(list(mech_counts.values())),
            dwell_json=json.dumps(dwell),
        )

    n_paths = int(len(tp_times))
    boot = _bootstrap_tp_stats(tp_times, mech_counts)
    first_keys = sorted(boot["first_helix_fraction"])
    first_vals = [boot["first_helix_fraction"][h] for h in first_keys]
    first_err = np.array([[first_vals[i] - boot["first_helix_ci95"][h][0],
                           boot["first_helix_ci95"][h][1] - first_vals[i]]
                          for i, h in enumerate(first_keys)]).T
    stats = {
        "structure": "HP35 N68H crystal structure (1YRF), used as structural template",
        "his68_charged_at_fit_pH": True,
        "pH": 5.0,
        "ionic_strength_M": model.params.ionic_strength,
        "level": "block",
        "block_size": 2,
        "n_units": n_units,
        "method": "dsawl",
        "dsc_fit": {k: fit[k] for k in ("vdw_J_mol", "ds_J_mol_K", "r2", "chi2_red", "n_points", "n_params", "T_peak")},
        "tm_model_K": round(float(t_m), 2),
        "barrier_kt_at_tm": round(float(met_tm.barrier_kt), 2),
        "fes_minima_default_n": [met_tm.rc_unfolded, met_tm.rc_ts, met_tm.rc_folded],
        "tp_coordinate": "Q (fraction of native contacts, block_contacts weights)",
        "q_unfolded": q_unfolded,
        "q_folded": q_folded,
        "tp_rule": "leave Q < q_unfolded, reach Q >= q_folded without returning below q_unfolded",
        "n_paths": n_paths,
        "seed": seed,
        "dwell": dwell,
        "median_t_tp": round(float(np.median(tp_times)), 2),
        "elements": [(e.index, e.start + 1, e.end + 1) for e in elems],
        "helix_criterion": "element formed when >= max(1, len-2) consecutive residues native; "
                           "formation time = first time after which it stays formed for the rest of the TP; ties broken at random",
        **boot,
    }
    summary_json.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ("tm_model_K", "barrier_kt_at_tm", "q_unfolded", "q_folded", "mean_t_tp", "mean_t_tp_ci95", "first_helix_fraction", "first_helix_ci95")}))
    print(json.dumps({k: v for k, v in dwell.items() if not isinstance(v, list)}))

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

    # --- (A) Publication VMD/Tachyon cartoon of Villin HP35 ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(imread(villin_png), interpolation="antialiased")
    ax_a.axis("off")
    # Clean helix & termini annotations matching Panels E and F
    # Label positions checked against the CA projection of 1YRF_aligned.pdb with the VMD rotation
    ax_a.text(-0.06, 0.55, "H1", transform=ax_a.transAxes, fontsize=8.8, fontweight="bold", color="#4A235A")
    ax_a.text(0.20, 0.03, "H2", transform=ax_a.transAxes, fontsize=8.8, fontweight="bold", color="#4A235A")
    ax_a.text(0.93, 0.62, "H3", transform=ax_a.transAxes, fontsize=8.8, fontweight="bold", color="#4A235A")
    ax_a.text(0.25, 0.75, "N", transform=ax_a.transAxes, fontsize=7.8, fontweight="bold", color="#555555")
    ax_a.text(0.39, 0.90, "C", transform=ax_a.transAxes, fontsize=7.8, fontweight="bold", color="#555555")
    ax_a.set_title("A  HP35 N68H (1YRF)", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (B) Experimental DSC excess heat capacity fit (shared fit_dsc_cp protocol) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(T_dsc, cp_exp_kj, color="#C0392B", s=16, zorder=3, label="DSC exp.")
    ax_b.plot(
        fit["T_grid"],
        fit["cp_grid"],
        color="black",
        lw=1.7,
        zorder=4,
        label=f"$R^2={fit['r2']:.3f}$",
    )
    ax_b.set_xlim(280, 405)
    ax_b.set_ylim(-0.2, 7.6)
    ax_b.set_xlabel("Temperature (K)")
    ax_b.set_ylabel(r"$C_p^{\mathrm{ex}}$ (kJ mol$^{-1}$ K$^{-1}$)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=False, fontsize=7.2, loc="upper right", bbox_to_anchor=(1.02, 1.02), handlelength=1.4)
    ax_b.set_title("B  DSC heat capacity", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (C) Representative KMC folding time series ---
    ax_c = fig.add_subplot(gs[1, 0])
    n_show = len(traj_time)
    t_seg = traj_time[:n_show]
    q_seg = traj_q[:n_show]
    ax_c.plot(t_seg, q_seg, color="#1F2C75", lw=0.6)
    ax_c.axhline(q_unfolded, color="#C0392B", ls="--", lw=1.0)
    ax_c.axhline(q_folded, color="#1F77B4", ls="--", lw=1.0)
    ax_c.set_xlim(t_seg[0], t_seg[-1])
    ax_c.set_ylim(-0.02, 1.05)
    ax_c.set_xlabel(r"Time ($1/k_0$)")
    ax_c.set_ylabel(r"Native contacts $Q$")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title(f"C  KMC trajectory ({t_m:.0f} K)", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (D) P(t_TP) ---
    ax_d = fig.add_subplot(gs[1, 1])
    t_hi = float(np.percentile(tp_times, 98.5))
    bins = np.linspace(0.0, max(t_hi, 1e-9), 26)
    hist, edges = np.histogram(tp_times, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax_d.plot(centers, 100 * hist, color="#1F2C75", lw=1.7)
    ax_d.fill_between(centers, 0, 100 * hist, color="#1F2C75", alpha=0.14)
    ax_d.set_xlim(0.0, t_hi)
    ax_d.set_ylim(bottom=0.0)
    lo_t, hi_t = boot["mean_t_tp_ci95"]
    ax_d.axvline(boot["mean_t_tp"], color="#C0392B", ls="--", lw=1.0)
    ax_d.text(0.97, 0.95, f"mean {boot['mean_t_tp']:.1f}\n[{lo_t:.1f}, {hi_t:.1f}]", transform=ax_d.transAxes,
              ha="right", va="top", fontsize=7.6)
    ax_d.set_xlabel(r"$t_{\mathrm{TP}}$ ($1/k_0$)")
    ax_d.set_ylabel(r"$P(t_{\mathrm{TP}})$ ($10^{-2}\,k_0$)")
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
    x = np.arange(len(first_keys))
    ax_e.bar(x, first_vals, width=0.45, color="#8E44AD", edgecolor="none", yerr=first_err, capsize=3.0,
             error_kw={"lw": 0.9})
    ax_e.axhline(1.0 / len(first_keys), color="0.5", ls=":", lw=1.0)
    ax_e.set_xticks(x)
    ax_e.set_xticklabels([f"H{h}" for h in first_keys], fontsize=9.2)
    ax_e.set_ylim(0.0, max(0.6, float(np.max(np.array(first_vals) + first_err[1])) * 1.15))
    ax_e.set_xlabel("Helix that forms first")
    ax_e.set_ylabel("Fraction of TPs")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.set_title("E  First helix to form", loc="left", fontsize=10.2, fontweight="bold", pad=4)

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

    fig.savefig(MANUSCRIPT_FIG_DIR / "fig2_villin_tp_mechanisms.pdf")
    fig.savefig(MANUSCRIPT_FIG_DIR / "fig2_villin_tp_mechanisms.png", dpi=300)
    # traceable analysis copies
    fig.savefig(OUT_DIR / "villin_tp_mechanisms_v2.pdf")
    fig.savefig(OUT_DIR / "villin_tp_mechanisms_v2.png", dpi=300)
    plt.close(fig)
    print("Saved fig2_villin_tp_mechanisms.pdf/.png and villin_tp_mechanisms_v2.pdf/.png")


def build_pfacbp_dsc_figure():
    """Build Supplementary Figure S2: pfACBP DSC fit, 1D FES, and pathway (1x3)."""
    apply_publication_style()
    mpl.rcParams.update({
        "font.size": 10.0,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })

    dsc_path = ROOT / "examples" / "data" / "pfACBP_A16_dsc.dat"
    pdb_path = DATA_DIR / "pfACBP16mod1.pdb"
    dat = np.loadtxt(dsc_path)
    T_exp, cp_exp, cp_err = dat[:, 0], dat[:, 1], dat[:, 2]

    fits = {}
    summary = {}
    for meth in ("dsawl", "exact"):
        model = WSMEModel.from_pdb(str(pdb_path), chain="A", block_size=2)
        f = fit_dsc_cp(
            model,
            T_exp,
            cp_exp,
            cp_err,
            method=meth,
            level="block",
            baseline_mode="two_line",
            compute_pathway=True,
        )
        fits[meth] = f
        summary[meth] = {
            "vdw_J_mol": round(float(f["vdw_J_mol"]), 2),
            "ds_J_mol_K": round(float(f["ds_J_mol_K"]), 2),
            "T_peak": float(f["T_peak"]),
            "r2": round(float(f["r2"]), 4),
            "chi2_red": round(float(f["chi2_red"]), 3),
            "barrier_kt": round(float(f["met_tm"].barrier_kt), 2),
            "n_points": int(f["n_points"]),
            "n_params": int(f["n_params"]),
            "n_res": int(model.contact_map.n_res),
            "n_blocks": int(model.contact_map.n_blocks),
        }
        s = summary[meth]
        print(
            f"pfACBP [block L=2 | {meth:5s}]: vdw = {s['vdw_J_mol']:.2f} J/mol, "
            f"dS = {s['ds_J_mol_K']:.2f} J/(mol K), R^2 = {s['r2']:.4f}, "
            f"chi^2_r = {s['chi2_red']:.3f}, barrier = {s['barrier_kt']:.2f} RT"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "pfacbp_dsc_fits.json").write_text(json.dumps(summary, indent=2))

    f_wl = fits["dsawl"]
    f_ex = fits["exact"]
    c_wl = METHOD_STYLES["dsawl"]["color"]
    c_ex = METHOD_STYLES["exact"]["color"]

    fig = plt.figure(figsize=(11.2, 3.35))
    gs = gridspec.GridSpec(
        1, 3, left=0.068, right=0.918, top=0.87, bottom=0.175,
        wspace=0.28, width_ratios=[1.0, 1.0, 1.05],
    )

    # --- (A) Experimental DSC and WSME fits ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.errorbar(
        T_exp,
        cp_exp,
        yerr=cp_err,
        fmt="o",
        color="0.22",
        mfc="white",
        mec="0.22",
        mew=0.9,
        ms=3.6,
        elinewidth=0.8,
        capsize=1.5,
        zorder=3,
        label="Experiment",
    )
    ax_a.plot(
        f_wl["T_grid"],
        f_wl["cp_grid"],
        color=c_wl,
        lw=2.0,
        zorder=4,
        label=rf"DSAw/L ($R^2={f_wl['r2']:.3f}$)",
    )
    ax_a.plot(
        f_ex["T_grid"],
        f_ex["cp_grid"],
        color=c_ex,
        ls="--",
        lw=1.7,
        zorder=5,
        label=rf"Exact $2^N$ ($R^2={f_ex['r2']:.3f}$)",
    )
    ax_a.set_xlim(275.0, 378.0)
    ax_a.set_ylim(13.5, 54.0)
    ax_a.set_xlabel("Temperature (K)")
    ax_a.set_ylabel(r"$C_p$ (kJ mol$^{-1}$ K$^{-1}$)")
    ax_a.set_title("A  pfACBP DSC fit ($L=2$)", loc="left", fontsize=11.0, fontweight="bold", pad=6)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(
        frameon=False,
        fontsize=7.8,
        loc="upper right",
        bbox_to_anchor=(1.03, 1.0),
        handlelength=1.4,
        handletextpad=0.45,
    )

    # --- (B) 1D FES at T_peak ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.plot(
        f_wl["res_tm"].rc_fraction,
        f_wl["res_tm"].fes_1d,
        color=c_wl,
        lw=2.0,
        label=rf"DSAw/L ($\Delta G^\ddagger={f_wl['met_tm'].barrier_kt:.2f}\,RT$)",
    )
    ax_b.plot(
        f_ex["res_tm"].rc_fraction,
        f_ex["res_tm"].fes_1d,
        color=c_ex,
        ls="--",
        lw=1.8,
        label=rf"Exact $2^N$ ($\Delta G^\ddagger={f_ex['met_tm'].barrier_kt:.2f}\,RT$)",
    )
    # Mark intermediate region around n/N_b ~ 0.65
    rc_wl = f_wl["res_tm"].rc_fraction
    fes_wl = f_wl["res_tm"].fes_1d
    int_mask = (rc_wl >= 0.55) & (rc_wl <= 0.78)
    idx_int = np.where(int_mask)[0][int(np.argmin(fes_wl[int_mask]))]
    x_int, y_int = float(rc_wl[idx_int]), float(fes_wl[idx_int])
    ax_b.annotate(
        "I",
        xy=(x_int, y_int + 0.6),
        xytext=(x_int, y_int + 5.0),
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color="0.25",
        arrowprops=dict(arrowstyle="->", color="0.35", lw=1.0, shrinkA=0, shrinkB=2),
    )
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_ylim(-1.0, max(20.0, float(np.nanmax(fes_wl[1:])) * 1.12))
    ax_b.set_xlabel(r"Fraction of native blocks ($n / N_b$)")
    ax_b.set_ylabel(r"Free energy (kJ mol$^{-1}$)")
    ax_b.set_title(
        f"B  1D FES at {f_wl['T_peak']:.0f} K",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        pad=6,
    )
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=False, fontsize=8.4, loc="upper left")

    # --- (C) Residue folding pathway p_i(n) (DSAw/L) ---
    ax_c = fig.add_subplot(gs[0, 2])
    fpath = f_wl["res_tm"].folding_pathway
    n_res = fpath.shape[0]
    im_c = ax_c.imshow(
        fpath,
        origin="lower",
        aspect="auto",
        extent=[0.0, 1.0, 0.5, n_res + 0.5],
        cmap=FOLDING_CMAP,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )
    ax_c.axvline(x_int, color="white", ls=":", lw=1.1, alpha=0.85)
    ax_c.set_xlim(0.0, 1.0)
    ax_c.set_ylim(0.5, n_res + 0.5)
    ax_c.set_xlabel(r"Fraction of native blocks ($n / N_b$)")
    ax_c.set_ylabel("Residue index")
    ax_c.set_title(
        r"C  Folding pathway $p_i(n)$ (DSAw/L)",
        loc="left",
        fontsize=11.0,
        fontweight="bold",
        pad=6,
    )

    pos_c = ax_c.get_position()
    cax = fig.add_axes([pos_c.x1 + 0.014, pos_c.y0, 0.014, pos_c.height])
    cb = fig.colorbar(im_c, cax=cax)
    cb.set_ticks([0.0, 0.5, 1.0])
    cb.ax.tick_params(labelsize=9.5)
    cb.ax.set_title(r"$p_i(n)$", fontsize=10.2, pad=5)

    for dest, stem in (
        (MANUSCRIPT_FIG_DIR, "figS2_pfacbp_dsc"),
        (OUT_DIR, "pfacbp_dsc_v1"),
    ):
        fig.savefig(dest / f"{stem}.pdf")
        fig.savefig(dest / f"{stem}.png", dpi=300)
    plt.close(fig)
    print("Saved figS2_pfacbp_dsc.pdf/.png and pfacbp_dsc_v1.pdf/.png")


if __name__ == "__main__":
    build_fes_figure("residue")
    build_fes_figure("block")
    build_pfacbp_dsc_figure()
