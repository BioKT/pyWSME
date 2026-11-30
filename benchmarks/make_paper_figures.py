"""
Generate the two publication figures for the pyWSME Bioinformatics Applications Note:

- Figure 1 (fig1_fes_comparison.pdf):
    Unified 3-column layout (CI2, FynSH3, Adenylate Kinase) with:
      * Row 1: small VMD/Tachyon cartoon (extending left of the PMF y-axis) +
               small split residue/block contact map
      * Row 2: single-residue (L=1) 1D FES for SSA, DSA, DSAw/L, Exact 2^N
      * Row 3: residue folding pathway p_i(n) (block dsawl at Tm)

- Supplementary Figure S1 (figS1_block_fes.pdf):
    block-WSME (L=2, 2, 3) 1D FES for SSA, DSA, DSAw/L, Exact 2^N

- Figure 2 (fig2_villin_tp_mechanisms.pdf; analysis copy benchmarks/output/villin_tp_mechanisms_v3.pdf):
    Villin HP35 (1YRF). Panel B: Notebook 4 DSC fit (pywsme.fit_dsc_cp; pyWSME
    Hamiltonian, pH 5.0, block L=2, dsawl, two-line baseline). Panels C-F replicate
    Henry, Best & Eaton (2013) Fig. 5 with their Hamiltonian (binary CA 8 A map,
    |i-j| >= 3, 0.62 kcal/mol, -3.74 eu; residue level, dsawl) at the model Tm:
      * (A) VMD/Tachyon cartoon of 1YRF
      * (B) DSC excess heat capacity fit (Henry et al. 2013 Fig. 2C data)
      * (C) Representative residue-level Gillespie KMC trajectory Q(t)
      * (D) Transition-path time distribution P(t_TP), mean with 95% bootstrap CI
      * (E) Distribution of helix formation orders with 95% bootstrap CI (Henry 2013 Fig. 5D)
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
)
from pywsme.model import WSMEParameters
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


def build_unified_fig1(rerender_vmd: bool = False) -> None:
    """Build unified Figure 1 with larger PMF fonts and cartoons reaching left of y-axis."""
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

    # Block-level FES are in Supplementary Fig. S1 (build_block_fes_si).
    fig = plt.figure(figsize=(10.6, 7.2))
    # Separate top GridSpec (Row 0: cartoons + contact maps) and bottom GridSpec
    # (Rows 1-3: Residue FES, Block FES, Folding pathway) so the solver legend sits
    # cleanly between the structures and the free-energy panels.
    gs_top = gridspec.GridSpec(
        1,
        3,
        figure=fig,
        wspace=0.27,
        left=0.082,
        right=0.912,
        top=0.925,
        bottom=0.715,
    )
    gs_bot = gridspec.GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.0, 1.0],
        hspace=0.38,
        wspace=0.27,
        left=0.082,
        right=0.912,
        top=0.610,
        bottom=0.090,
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
        n_blk = cmap.n_blocks
        bsize = cmap.block_size

        # --- Row 0: VMD cartoon (reaching left of PMF y-axis) + split contact map ---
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
        img = imread(vmd_png)
        ax_img.imshow(img, interpolation="antialiased")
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
            fontsize=8.8,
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
            fontsize=8.8,
            color="#154360",
            fontweight="bold",
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 0.8},
        )

        pos_r = ax_cm.get_position()
        col_x0 = gs_bot[0, col].get_position(fig).x0
        header_txt = (
            f"{row_labels[0][col]}  Adenylate Kinase (4AKE, {n_res} aa)"
            if pid == "AdK"
            else f"{row_labels[0][col]}  {prot['name']} ({n_res} aa, {prot['fold']})"
        )
        fig.text(
            col_x0,
            pos_r.y1 + 0.014,
            header_txt,
            ha="left",
            va="bottom",
            fontsize=12.2,
            fontweight="bold",
        )

        # --- Row 1 (gs_bot row 0): single-residue 1D FES ---
        ax = fig.add_subplot(gs_bot[0, col])
        handles = _plot_fes_panel(ax, model, pid, "residue", tm_lookup,
                                  row_labels[1][col])
        if legend_handles is None:
            legend_handles, legend_labels = handles
        ax.set_xticklabels([])
        if col == 0:
            ax.set_ylabel(r"Free energy (kJ mol$^{-1}$)")

        # --- Row 2 (gs_bot row 1): Residue folding probability map F_path = p_i(n) ---
        ax_fp = fig.add_subplot(gs_bot[1, col])
        t_m_blk = tm_lookup[(pid, "block", "dsawl")]
        res_fp = model.solve(
            "dsawl",
            level="block",
            temperature=t_m_blk,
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
            loc="left",
            fontsize=12.2,
            fontweight="bold",
            pad=6,
        )
        ax_fpath_last = ax_fp

    # Shared colorbar alongside Row 3 (F_path)
    pos_fp = ax_fpath_last.get_position()
    cax_fp = fig.add_axes([pos_fp.x1 + 0.012, pos_fp.y0, 0.014, pos_fp.height])
    cb_fp = fig.colorbar(im_fpath, cax=cax_fp)
    cb_fp.set_ticks([0.0, 0.5, 1.0])
    cb_fp.ax.tick_params(labelsize=11.0)
    cb_fp.ax.set_title(r"$p_i(n)$", fontsize=11.8, pad=6)

    # Solver legend placed below cartoons/contact maps and above FES panels
    fig.legend(
        legend_handles,
        legend_labels,
        loc="center",
        bbox_to_anchor=(0.50, 0.668),
        ncol=4,
        frameon=False,
        fontsize=12.2,
    )

    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig1_fes_comparison.pdf")
        fig.savefig(dest / "fig1_fes_comparison.png", dpi=300)
    plt.close(fig)
    print("Saved unified fig1_fes_comparison.pdf/.png")


def build_block_fes_si() -> None:
    """Supplementary Fig. S1: block-WSME 1D FES (moved from main Fig. 1)."""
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
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4))
    fig.subplots_adjust(left=0.082, right=0.985, top=0.78, bottom=0.17,
                        wspace=0.27)
    for col, (prot, ax) in enumerate(zip(PROTEINS, axes)):
        model = WSMEModel.from_pdb(
            prot["pdb"],
            chain=prot["chain"],
            stride_path=prot["stride"],
            block_size=prot["block_size"],
        )
        short = {"CI2": "CI2", "FynSH3": "FynSH3", "AdK": "AdK"}[prot["id"]]
        handles = _plot_fes_panel(ax, model, prot["id"], "block", tm_lookup,
                                  f"{'ABC'[col]}  {short}:")
        ax.set_xlabel("Fraction of native units ($n / N$)")
        if col == 0:
            ax.set_ylabel(r"Free energy (kJ mol$^{-1}$)")
    fig.legend(*handles, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=4, frameon=False, fontsize=12.2)
    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "figS1_block_fes.pdf")
        fig.savefig(dest / "figS1_block_fes.png", dpi=300)
    plt.close(fig)
    print("Saved figS1_block_fes.pdf/.png")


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


HENRY2013_EPS_KCAL = 0.62  # contact energy, Henry et al. 2013 Fig. 2 caption
HENRY2013_DS_EU = -3.74  # conformational entropy per native residue (cal mol^-1 K^-1)


def _henry2013_model(pdb_path, ca_cutoff=8.0, min_sep=3):
    """Residue-level WSME model with the Henry, Best & Eaton (2013) Hamiltonian.

    Binary alpha-carbon contact map (CA-CA < ``ca_cutoff`` A, ``|i-j| >= min_sep``),
    one energy per contact (0.62 kcal/mol) and a uniform entropy per native residue
    (-3.74 eu), with no electrostatics and no heat-capacity term. ``min_sep = 3`` is
    the only separation consistent with the published parameters (model Tm 331 K;
    2 gives 487 K, 4 gives 216 K). Secondary structure is taken from DSSP as for
    the other figures.
    """
    from dataclasses import replace

    params = WSMEParameters(
        vdw_energy=-HENRY2013_EPS_KCAL * 4.184,
        delta_s=HENRY2013_DS_EU * 4.184 / 1000.0,
        delta_cp=0.0,
        entropy_mode="uniform",
    )
    base = WSMEModel.from_pdb(pdb_path, pH=5.0, block_size=1, params=params)
    st, cm = base.structure, base.contact_map
    names = np.asarray(st.atom_names)
    ca = np.array([st.coords[(st.res_indices == i) & (names == "CA")][0] for i in range(st.n_res)])
    dist = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    ii, jj = np.indices(dist.shape)
    contacts = ((dist < ca_cutoff) & (jj - ii >= min_sep)).astype(np.float64)
    no_elec = np.zeros((0, 5), dtype=np.float64)
    cm_henry = replace(cm, sr_contacts=contacts, block_contacts=contacts.copy(),
                       elec_pairs=no_elec, block_elec_pairs=no_elec)
    return WSMEModel(st, cm_henry, params=params)


def _panel_c_window(traj_time, traj_q, q_u, q_f, n_tp_show=2, max_points=6000):
    """Trajectory stretch from t=0 to just after the ``n_tp_show``-th completed TP.

    A TP completes when Q reaches ``q_f`` having last been below ``q_u`` (same
    rule as the sampler). The stretch is thinned to ``max_points`` for plotting.
    """
    t, q = np.asarray(traj_time), np.asarray(traj_q)
    from_u, n_done, i_end = True, 0, len(q) - 1
    for i, qi in enumerate(q):
        if qi < q_u:
            from_u = True
        elif qi >= q_f:
            if from_u:
                n_done += 1
                if n_done == n_tp_show:
                    i_end = i
                    break
            from_u = False
    t_end = t[i_end] + 0.15 * (t[i_end] - t[0])
    i_end = int(np.searchsorted(t, t_end, side="right"))
    stride = max(1, i_end // max_points)
    return t[:i_end:stride], q[:i_end:stride]


def build_villin_tp_fig2(
    force_rerun: bool = False,
    rerender_vmd: bool = False,
    q_unfolded: float = 0.05,
    q_folded: float = 0.93,
    n_paths: int = 1000,
    seed: int = 42,
) -> None:
    """Figure 2 on Villin HP35 (1YRF): DSC calibration + replicate of Henry et al. 2013.

    Panel B is the DSC fit from :func:`pywsme.fit_dsc_cp` (same call as
    Notebook 4: pyWSME heavy-atom Hamiltonian, pH 5.0, block L=2, ``dsawl``).
    Panels C-F replicate Henry, Best & Eaton (2013) Fig. 5: residue-level
    Gillespie KMC with the Henry Hamiltonian (:func:`_henry2013_model`,
    ``dsawl``) at that model's Tm. Transition paths are defined on Q with
    boundaries ``q_unfolded``/``q_folded`` (default 0.05/0.93, read from the red
    dashed lines of Henry et al. 2013 Fig. 2F); panel E is the distribution of
    helix formation orders (their Fig. 5D).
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
    cache_npz = OUT_DIR / f"villin_tp_v3_henry_{tag}_cache.npz"
    summary_json = OUT_DIR / "villin_tp_summary_v3.json"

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

    # --- Panels C-F: Henry et al. 2013 Hamiltonian, residue level ---
    hmodel = _henry2013_model(villin_pdb)
    t_m, _, met_tm = hmodel.find_melting_temperature(method="dsawl", level="residue", tol=0.01)
    elems = detect_ss_elements(hmodel.contact_map.ss_mask, ss_codes=hmodel.contact_map.ss_codes, min_length=4)
    n_res = hmodel.structure.n_res

    if cache_npz.exists() and not force_rerun:
        data = np.load(cache_npz, allow_pickle=True)
        tp_times = data["tp_times"]
        tp_profile = data["tp_profile"]
        pre_tp_profile = data["pre_tp_profile"]
        traj_time = data["traj_time"]
        traj_q = data["traj_q"]
        n_units = int(data["n_units"])
        mech_counts = dict(zip(list(data["mech_keys"]), [int(v) for v in data["mech_counts"]]))
    else:
        tp = hmodel.simulate_transition_paths(
            level="residue",
            temperature=t_m,
            n_paths=n_paths,
            max_steps=100_000_000,
            q_unfolded=q_unfolded,
            q_folded=q_folded,
            elements=elems,
            max_traj_points=500_000,  # enough to contain a few TPs for panel C
            seed=seed,
        )
        if tp.n_paths < n_paths:
            raise RuntimeError(f"only {tp.n_paths}/{n_paths} TPs within max_steps")
        tp_times, tp_profile, pre_tp_profile = tp.tp_times, tp.tp_profile, tp.pre_tp_profile
        traj_time, traj_q = _panel_c_window(tp.traj_time, tp.traj_q, q_unfolded, q_folded)
        n_units = tp.n_units
        mech_counts = dict(tp.mechanism_counts)
        np.savez(
            cache_npz, tp_times=tp_times, tp_profile=tp_profile, pre_tp_profile=pre_tp_profile,
            traj_time=traj_time, traj_q=traj_q, n_units=n_units,
            mech_keys=np.array(list(mech_counts.keys())), mech_counts=np.array(list(mech_counts.values())),
        )

    n_paths = int(len(tp_times))
    boot = _bootstrap_tp_stats(tp_times, mech_counts)
    order_keys = ["123", "132", "213", "231", "312", "321"]
    order_vals = np.array([boot["order_fraction"].get(k, 0.0) for k in order_keys])
    order_ci = np.array([boot["order_ci95"].get(k, [0.0, 0.0]) for k in order_keys])
    order_err = np.vstack([order_vals - order_ci[:, 0], order_ci[:, 1] - order_vals]).clip(min=0.0)
    stats = {
        "structure": "HP35 N68H crystal structure (1YRF), used as structural template",
        "panel_b_dsc_fit": {
            "hamiltonian": "pyWSME heavy-atom 5 A + Debye-Huckel, pH 5.0, I 0.1 M",
            "level": "block", "block_size": 2, "method": "dsawl",
            **{k: fit[k] for k in ("vdw_J_mol", "ds_J_mol_K", "r2", "chi2_red", "n_points", "n_params", "T_peak")},
        },
        "hamiltonian": "Henry et al. 2013: binary CA-CA < 8 A contacts, |i-j| >= 3, "
                       "eps 0.62 kcal/mol per contact, dS -3.74 eu per native residue (uniform), "
                       "no electrostatics, no dCp",
        "n_contacts": int(hmodel.contact_map.sr_contacts.sum()),
        "level": "residue",
        "n_units": n_units,
        "method": "dsawl",
        "tm_model_K": round(float(t_m), 2),
        "barrier_kt_at_tm": round(float(met_tm.barrier_kt), 2),
        "fes_minima_default_n": [met_tm.rc_unfolded, met_tm.rc_ts, met_tm.rc_folded],
        "tp_coordinate": "Q (fraction of native contacts, Henry binary map)",
        "q_unfolded": q_unfolded,
        "q_folded": q_folded,
        "tp_rule": "leave Q < q_unfolded, reach Q >= q_folded without returning below q_unfolded",
        "n_paths": n_paths,
        "seed": seed,
        "median_t_tp": round(float(np.median(tp_times)), 2),
        "elements": [(e.index, e.start + 1, e.end + 1) for e in elems],
        "helix_criterion": "element formed when >= max(1, len-2) consecutive residues native; "
                           "formation time = first time after which it stays formed for the rest of the TP; ties broken at random",
        **boot,
    }
    summary_json.write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: stats[k] for k in ("tm_model_K", "barrier_kt_at_tm", "n_contacts", "q_unfolded", "q_folded", "mean_t_tp", "mean_t_tp_ci95", "order_fraction", "order_ci95")}))

    # Vertical layout: 3x2 top + 1 full-width panel on bottom
    # Printed at 0.78\columnwidth (~2.6 in): canvas 1.5x smaller than the
    # original 5.6 x 8.2 in so labels print ~1.5x larger (~6.6 pt)
    fig = plt.figure(figsize=(5.6 / 1.5, 8.2 / 1.5))
    gs = gridspec.GridSpec(
        4,
        2,
        figure=fig,
        height_ratios=[0.92, 0.95, 0.95, 1.18],
        hspace=0.78,
        wspace=0.72,
        left=0.16,
        right=0.80,
        top=0.965,
        bottom=0.075,
    )

    # --- (A) Publication VMD/Tachyon cartoon of Villin HP35 ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(imread(villin_png), interpolation="antialiased")
    ax_a.axis("off")
    # Clean helix & termini annotations matching Panels E and F
    # Label positions checked against the CA projection of 1YRF_aligned.pdb with the VMD rotation
    ax_a.text(-0.16, 0.55, "H1", transform=ax_a.transAxes, fontsize=8.8, fontweight="bold", color="#4A235A")
    ax_a.text(0.20, 0.03, "H2", transform=ax_a.transAxes, fontsize=8.8, fontweight="bold", color="#4A235A")
    ax_a.text(0.93, 0.62, "H3", transform=ax_a.transAxes, fontsize=8.8, fontweight="bold", color="#4A235A")
    ax_a.text(0.25, 0.75, "N", transform=ax_a.transAxes, fontsize=7.8, fontweight="bold", color="#555555")
    ax_a.text(0.39, 0.90, "C", transform=ax_a.transAxes, fontsize=7.8, fontweight="bold", color="#555555")
    ax_a.set_title("A  HP35 (1YRF)", loc="left", fontsize=10.2, fontweight="bold", pad=4)

    # --- (B) Experimental DSC excess heat capacity fit (shared fit_dsc_cp protocol) ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.scatter(T_dsc, cp_exp_kj, color="#C0392B", s=8, zorder=3, label="exp.")
    ax_b.plot(
        fit["T_grid"],
        fit["cp_grid"],
        color="black",
        lw=1.4,
        zorder=4,
        label="fit",
    )
    ax_b.set_xlim(280, 405)
    ax_b.set_ylim(-0.2, 7.6)
    ax_b.set_xlabel("Temperature (K)")
    ax_b.set_ylabel(r"$C_p^{\mathrm{ex}}$ (kJ/mol/K)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=False, fontsize=7.2, loc="upper left", borderaxespad=0.1, handlelength=1.0)
    ax_b.set_title("B  DSC", loc="left", fontsize=10.2, fontweight="bold", pad=4)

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
    ax_c.set_ylabel(r"$Q$")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.set_title(f"C  KMC, {t_m:.0f} K", loc="left", fontsize=10.2, fontweight="bold", pad=4)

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
    ax_d.text(0.97, 0.95, f"mean {boot['mean_t_tp']:.0f}\n[{lo_t:.0f}, {hi_t:.0f}]", transform=ax_d.transAxes,
              ha="right", va="top", fontsize=7.6)
    ax_d.set_xlabel(r"$t_{\mathrm{TP}}$ ($1/k_0$)")
    ax_d.set_ylabel(r"$10^2\,P(t_{\mathrm{TP}})$")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.set_title(
        "D  TP times",
        loc="left",
        fontsize=10.2,
        fontweight="bold",
        pad=4,
    )

    # --- (E) Distribution of helix formation orders (Henry et al. 2013 Fig. 5D) ---
    ax_e = fig.add_subplot(gs[2, :])
    x = np.arange(len(order_keys))
    ax_e.bar(x, order_vals, width=0.55, color="#C0392B", edgecolor="none", yerr=order_err, capsize=3.0,
             error_kw={"lw": 0.9})
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(order_keys, fontsize=9.2)
    ax_e.set_ylim(0.0, max(0.5, float(np.max(order_vals + order_err[1])) * 1.15))
    ax_e.set_xlabel("Order of helix formation")
    ax_e.set_ylabel("Fraction of TPs")
    ax_e.spines["top"].set_visible(False)
    ax_e.spines["right"].set_visible(False)
    ax_e.set_title("E", loc="left", fontsize=10.2, fontweight="bold", pad=4)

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
    ax_f.set_title("F", loc="left", fontsize=10.2, fontweight="bold", pad=4)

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
    fig.savefig(OUT_DIR / "villin_tp_mechanisms_v3.pdf")
    fig.savefig(OUT_DIR / "villin_tp_mechanisms_v3.png", dpi=300)
    plt.close(fig)
    print("Saved fig2_villin_tp_mechanisms.pdf/.png and villin_tp_mechanisms_v3.pdf/.png")


def _henry_tp_row(args):
    """One sensitivity row: Henry-model TPs at (q_u, q_f, T); T=None means model Tm."""
    q_u, q_f, temperature, n_paths, seed = args
    hmodel = _henry2013_model(DATA_DIR / "1YRF.pdb")
    t_m, _, _ = hmodel.find_melting_temperature(method="dsawl", level="residue", tol=0.01)
    T = t_m if temperature is None else temperature
    elems = detect_ss_elements(hmodel.contact_map.ss_mask, ss_codes=hmodel.contact_map.ss_codes, min_length=4)
    tp = hmodel.simulate_transition_paths(
        level="residue", temperature=T, n_paths=n_paths, max_steps=200_000_000,
        q_unfolded=q_u, q_folded=q_f, elements=elems, max_traj_points=1, seed=seed,
    )
    boot = _bootstrap_tp_stats(tp.tp_times, dict(tp.mechanism_counts))
    frac = boot["order_fraction"]
    return {
        "q_unfolded": q_u, "q_folded": q_f, "temperature_K": round(float(T), 2),
        "at_model_tm": temperature is None, "n_paths": int(tp.n_paths),
        "h3_last": round(frac.get("123", 0.0) + frac.get("213", 0.0), 3),
        **boot,
    }


def villin_tp_sensitivity(n_paths: int = 1000, seed: int = 42) -> None:
    """Supplementary Table S4: Henry-model TP statistics vs. Q boundaries and T.

    Rows vary Q_U (0.05, 0.10, 0.20) at Q_F = 0.93 and Q_F (0.89, 0.97) at
    Q_U = 0.05 at the model Tm, plus the main-text boundaries at 354 K, the
    temperature of Henry et al. (2013) Fig. 5. Writes
    ``benchmarks/output/villin_tp_sensitivity_v3.json``.
    """
    from multiprocessing import Pool

    grid = [
        (0.05, 0.93, None), (0.10, 0.93, None), (0.20, 0.93, None),
        (0.05, 0.89, None), (0.05, 0.97, None), (0.05, 0.93, 354.0),
    ]
    with Pool(len(grid)) as pool:
        rows = pool.map(_henry_tp_row, [(qu, qf, T, n_paths, seed) for qu, qf, T in grid])
    out = OUT_DIR / "villin_tp_sensitivity_v3.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    for r in rows:
        print(r["q_unfolded"], r["q_folded"], r["temperature_K"], round(r["mean_t_tp"], 1),
              {k: round(v, 3) for k, v in r["order_fraction"].items()}, "H3 last", r["h3_last"])


if __name__ == "__main__":
    build_unified_fig1()
    build_block_fes_si()
    build_villin_tp_fig2(q_unfolded=0.05, q_folded=0.93, n_paths=1000, seed=42)
