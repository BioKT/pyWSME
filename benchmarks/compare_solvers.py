"""
Comparative benchmark of all pyWSME solvers (non-block and block versions of
SSA, SSA+DSA, SSA+DSA+DSAw/L, and Exact 2^N) on three model proteins:
  1. CI2 (Chymotrypsin Inhibitor 2, 65 aa, alpha/beta)
  2. FynSH3 (1NYF, 58 aa, all-beta)
  3. Adenylate Kinase (4AKE chain A, 214 aa, 3-domain alpha/beta kinase)

Each solver is evaluated at its own thermal folding midpoint Tm (at canonical
vdW energy -98 J/mol) so 1D/2D free-energy landscapes and barriers are compared
on an equal-stability footing, while recording the Tm shift and runtime scaling.

``--scaling`` runs a separate runtime-vs-problem-size benchmark on the 14
proteins of Naganathan et al. (2021) J. Mol. Biol. 433:167325, Table 1, at the
paper's conditions (310 K, pH 7, 0.1 M, Table-1 epsilon and block length L,
STRIDE secondary structure as in the original WSMEmodel code), cross-checking
N, N_b and the number of microstates against Table 1. ``--scaling-plot`` redraws
the figure from the saved CSV.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
import urllib.request
from math import comb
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
from pywsme.structure import compute_contact_map, parse_structure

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
        "stride": None,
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


# ---------------------------------------------------------------------------
# Scaling benchmark on the protein database of Naganathan et al. (2021),
# J. Mol. Biol. 433:167325, Table 1.
# ---------------------------------------------------------------------------

PDB_DIR = ROOT / "benchmarks" / "data" / "pdb"
PDB_COMPLETED_DIR = ROOT / "benchmarks" / "data" / "pdb_completed"
SCALING_TAG = "nag21_scaling_v2"
RCSB_URL = "https://files.rcsb.org/download/{}.pdb"
# STRIDE binary shipped with VMD; override with --stride-bin or $PYWSME_STRIDE.
DEFAULT_STRIDE = os.environ.get(
    "PYWSME_STRIDE",
    "/Applications/VMD 1.9.4a57-arm64-Rev12.app/Contents/vmd/stride_MACOSXARM64",
)

# Table 1 of Naganathan et al. (2021), verified against the PDF: name, PDB id,
# N, block length L, N_b, number of microstates, eps (J/mol per native contact).
# chain / res_range: our selection (Table 1 gives no chains). `resolution`
# records how the selection reproduces (or why it cannot reproduce) Table 1.
NAG21_TABLE1 = [
    dict(name="CI2", pdb="2CI2", n=65, L=1, nb=65, micro=1372804, eps=94.0,
         chain="I", res_range=None,
         resolution="exact match (chain I, 19-83)"),
    dict(name="gpW", pdb="2L6Q", n=56, L=1, nb=56, micro=738189, eps=101.0,
         chain="A", res_range=(1, 56),
         resolution="exact match with residues 1-56 of model 1 (62-res construct; "
                    "C-terminal 57-62 dropped); other 56-res windows do not match"),
    dict(name="grLBD", pdb="1M2Z", n=253, L=3, nb=83, micro=3796156, eps=71.0,
         chain="D", res_range=None,
         resolution="exact match with chain D (525-777); chain A has 255 res"),
    dict(name="Puf", pdb="1IB2", n=322, L=5, nb=86, micro=4384627, eps=67.0,
         chain="A", res_range=None,
         resolution="N matches; N_b 87 vs 86 from secondary-structure segment "
                    "parity (our STRIDE vs the authors'); unresolved"),
    dict(name="p53 DBD", pdb="1T4W", n=194, L=2, nb=91, micro=5450903, eps=79.0,
         chain="A", res_range=None,
         resolution="1T4W is C. elegans CEP-1 (196 res, 223-418), not human p53 "
                    "(text cites K120); no trim or human p53 DBD chain tested "
                    "reproduces N_b=91; unresolved"),
    dict(name="RBD", pdb="6M0J", n=194, L=3, nb=64, micro=1310190, eps=81.5,
         chain="E", res_range=None,
         resolution="exact match (chain E, 333-526)"),
    dict(name="NQO1", pdb="2F1O", n=271, L=3, nb=89, micro=5002535, eps=77.0,
         chain="C", res_range=(2, 272),
         resolution="N, N_b match with chain C 2-272; microstates differ by 3 "
                    "(best of 8 chains x 3 trims)"),
    dict(name="p38", pdb="1W82", n=352, L=5, nb=79, micro=3132726, eps=74.5,
         chain="A", res_range=None,
         resolution="Q355 has only its N atom: STRIDE skips it; padded as coil "
                    "(as WSMEmodel's h=[h;0] does)"),
    dict(name="Mpro", pdb="6LU7", n=306, L=4, nb=86, micro=4341997, eps=80.1,
         chain="A", res_range=None,
         resolution="exact match (chain A, 1-306)"),
    dict(name="Aldolase", pdb="1B57", n=358, L=5, nb=81, micro=3445271, eps=74.5,
         chain="A", res_range=None, complete_missing=True,
         resolution="missing loop 183-194 (12 res) rebuilt with PDBFixer "
                    "(N=358 matches; N_b=82 vs 81 from rebuilt loop SS)"),
    dict(name="RpiB", pdb="2VVP", n=158, L=2, nb=72, micro=2115757, eps=81.0,
         chain="E", res_range=None,
         resolution="exact match with chain E (3-160); chains A-D do not match"),
    dict(name="Acs", pdb="2P20", n=652, L=6, nb=139, micro=30451149, eps=70.0,
         chain="A", res_range=None, complete_missing=True,
         resolution="missing 1-4, 626-627, 648-652 (11 res) rebuilt with PDBFixer "
                    "(N=652, N_b=139 match; M within 0.03%)"),
    dict(name="Actin", pdb="6C1D", n=375, L=3, nb=127, micro=20977574, eps=77.0,
         chain="A", res_range=None,
         resolution="exact match (chain A, 1-375)"),
    dict(name="RecO", pdb="1U5K", n=244, L=3, nb=81, micro=3397796, eps=78.0,
         chain="A", res_range=None, complete_missing=True,
         resolution="missing M1 and N66 rebuilt with PDBFixer "
                    "(N=244, N_b=81 match; M within 0.02%)"),
]

SCALING_SOLVERS = [
    ("block", "dsawl"),
    ("block", "dsa"),
    ("block", "exact"),
    ("residue", "exact"),
    ("residue", "dsawl"),
]


def fetch_pdb(pdb_id: str, dest: Path = PDB_DIR) -> Path:
    """Download ``<pdb_id>.pdb`` from RCSB into ``dest`` unless already there."""
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{pdb_id}.pdb"
    if not path.exists() or path.stat().st_size == 0:
        with urllib.request.urlopen(RCSB_URL.format(pdb_id), timeout=60) as r:
            path.write_bytes(r.read())
    return path


def stride_secondary_structure(pdb_path, chain, res_numbers, stride_bin):
    """STRIDE codes for ``res_numbers`` of ``chain``; residues STRIDE skips
    (e.g. incomplete backbone) are returned as coil and reported."""
    out = subprocess.run(
        [stride_bin, f"-r{chain}", str(pdb_path)],
        capture_output=True, text=True,
    ).stdout  # STRIDE exits with status 1 even on success; check output instead
    by_num = {
        int(line[10:15]): line[24]
        for line in out.splitlines()
        if line.startswith("ASG")
    }
    if not by_num:
        raise RuntimeError(f"STRIDE produced no ASG records for {pdb_path} chain {chain}")
    padded = [int(r) for r in res_numbers if int(r) not in by_num]
    codes = np.array([by_num.get(int(r), "C") for r in res_numbers], dtype=object)
    mask = np.isin(codes, ["H", "E", "G"]).astype(np.int32)
    return mask, codes, padded


def complete_pdb_with_pdbfixer(
    pdb_path: Path, chain: str, dest: Path = PDB_COMPLETED_DIR
) -> Path:
    """Rebuild missing residues/atoms on ``chain`` via ``pywsme.complete_structure``, cached on disk."""
    from pywsme import complete_structure

    out_path = dest / f"{pdb_path.stem}_{chain}_pdbfixer.pdb"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path
    return complete_structure(
        pdb_path, chain=chain, output_path=out_path, include_terminals=True
    )


def build_nag21_model(entry: dict, ss: str = "stride", stride_bin: str = DEFAULT_STRIDE):
    """WSMEModel for a Table-1 entry at the paper's conditions."""
    path = fetch_pdb(entry["pdb"])
    if entry.get("complete_missing", False):
        path = complete_pdb_with_pdbfixer(path, entry["chain"])
    params = WSMEParameters(
        vdw_energy=-entry["eps"] / 1000.0, temperature=310.0, ionic_strength=0.1
    )
    structure = parse_structure(path, chain=entry["chain"],
                                res_range=entry["res_range"], pH=7.0)
    if ss == "stride":
        mask, codes, padded = stride_secondary_structure(
            path, entry["chain"], structure.res_numbers, stride_bin
        )
    else:
        from pywsme.structure import compute_secondary_structure

        mask, codes = compute_secondary_structure(
            path, n_res_expected=structure.n_res, structure=structure,
            chain=entry["chain"],
        )
        padded = []
    cmap = compute_contact_map(
        structure, mask, vdw_cutoff=5.0, elec_cutoff=1000.0,
        dielectric=params.dielectric, block_size=entry["L"], ss_codes=codes,
    )
    return WSMEModel(structure, cmap, params=params), padded


def interaction_indicator(model: WSMEModel, level: str = "block") -> np.ndarray:
    """Upper-triangular boolean map: unit pair has a vdW contact or a charged pair."""
    cm = model.contact_map
    if level == "block":
        ind = cm.block_contacts > 0
        pairs = cm.block_elec_pairs
    else:
        ind = cm.sr_contacts > 0
        pairs = cm.elec_pairs
    ind = ind.copy()
    if len(pairs):
        ind[pairs[:, 0].astype(int), pairs[:, 1].astype(int)] = True
    return np.triu(ind, k=1)


def count_microstates(ind: np.ndarray) -> dict:
    """Exact SSA/DSA/DSAw/L microstate counts in the WSMEmodel convention.

    SSA = N(N+1)/2 single islands, DSA = C(N+1, 4) pairs of islands separated
    by >= 1 unfolded unit, DSAw/L = DSA pairs with >= 1 vdW contact or charged
    pair between the islands (integer test, no floating point). The fully
    unfolded state is not counted (as in FesCalc_Block.m).
    """
    n = len(ind)
    pref = np.zeros((n + 1, n + 1), dtype=np.int64)
    pref[1:, 1:] = ind.astype(np.int64).cumsum(0).cumsum(1)
    ti, te = np.triu_indices(n)
    n_wl = 0
    for i1 in range(n - 2):
        for e1 in range(i1, n - 2):
            sel = ti >= e1 + 2
            j1, e2 = ti[sel], te[sel]
            rect = pref[e1 + 1, e2 + 1] - pref[i1, e2 + 1] - pref[e1 + 1, j1] + pref[i1, j1]
            n_wl += int(np.count_nonzero(rect))
    ssa, dsa = n * (n + 1) // 2, comb(n + 1, 4)
    return {"ssa": ssa, "dsa": dsa, "dsawl": n_wl, "total": ssa + dsa + n_wl}


def apparent_stability(res) -> float:
    """F(unfolded well) - F(native well) of the 1D profile, n >= 1 (no n = 0
    state, as in WSMEmodel): min F over 1 <= n <= N/2 minus min F over n > N/2."""
    rc, fes = np.asarray(res.rc), np.asarray(res.fes_1d)
    n_max = rc[-1]
    lo = (rc >= 1) & (rc <= n_max / 2) & np.isfinite(fes)
    hi = (rc > n_max / 2) & np.isfinite(fes)
    return float(np.min(fes[lo]) - np.min(fes[hi]))


def end_to_native_gap(res) -> float:
    """F(n = 1) - min F over n >= 1: height of the unfolded end of the profile
    above its global minimum (no n = 0 state, as in WSMEmodel)."""
    rc, fes = np.asarray(res.rc), np.asarray(res.fes_1d)
    ok = (rc >= 1) & np.isfinite(fes)
    return float(fes[rc == 1][0] - np.min(fes[ok]))


class _PerBlockLoopModel(WSMEModel):
    """Diagnostic only: DSAw/L loop-closure entropy charged per intervening
    *block* (as FesCalc_Block.m does, zvalc^(j - (i + iin)) in block units)
    instead of per intervening residue (pyWSME). Identical at L = 1."""

    def _unit_metadata(self, level):
        n, log_z, counts, ids, bs = super()._unit_metadata(level)
        return n, log_z, np.ones_like(counts), ids, bs


def stability_diagnostic(ss: str = "stride", stride_bin: str = DEFAULT_STRIDE) -> Path:
    """Block DSAw/L stability at 310 K with pyWSME's per-residue loop entropy
    and with WSMEmodel's per-block loop entropy (no recalibration of eps)."""
    rows = []
    for e in NAG21_TABLE1:
        model, _ = build_nag21_model(e, ss=ss, stride_bin=stride_bin)
        alt = _PerBlockLoopModel(model.structure, model.contact_map, params=model.params)
        row = {"protein": e["name"], "L": e["L"], "eps_jmol": e["eps"]}
        for tag, m in (("per_residue_loop", model), ("per_block_loop", alt)):
            res = m.solve("dsawl", level="block", temperature=310.0,
                          compute_pathway=False, compute_2d=False)
            row[f"dG_end_{tag}_kj"] = round(end_to_native_gap(res), 2)
            row[f"dG_app_{tag}_kj"] = round(apparent_stability(res), 2)
            row[f"argmin_n_{tag}"] = int(np.nanargmin(res.fes_1d[1:])) + 1
        row["nb"] = model.contact_map.n_blocks
        rows.append(row)
        print(row, flush=True)
    path = OUT_DIR / f"{SCALING_TAG}_stability.csv"
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _time_solve(model, method, level, repeats, temperature=310.0):
    """One warm-up solve, then ``repeats`` timed full solves (1D + 2D + pathway)."""
    t0 = time.perf_counter()
    res = model.solve(method, level=level, temperature=temperature)
    warm = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = model.solve(method, level=level, temperature=temperature)
        times.append(time.perf_counter() - t0)
    return res, warm, times


def fit_power_law(x, y):
    """OLS fit of log10 y = a + b log10 x; returns (b, se_b, a, n)."""
    lx, ly = np.log10(np.asarray(x, float)), np.log10(np.asarray(y, float))
    A = np.vstack([np.ones_like(lx), lx]).T
    coef, *_ = np.linalg.lstsq(A, ly, rcond=None)
    resid = ly - A @ coef
    dof = len(lx) - 2
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    return float(coef[1]), float(np.sqrt(cov[1, 1])), float(coef[0]), len(lx)


def _power_state() -> str:
    """macOS power source and Low Power Mode flag (timings differ ~2x)."""
    try:
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True,
                              text=True).stdout
        cfg = subprocess.run(["pmset", "-g"], capture_output=True, text=True).stdout
    except OSError:
        return "unknown"
    src = "AC" if "AC Power" in batt else ("battery" if "Battery Power" in batt else "?")
    lpm = [ln.split()[-1] for ln in cfg.splitlines() if "lowpowermode" in ln]
    return f"{src}/lowpowermode={lpm[0] if lpm else '?'}"


def _system_info() -> dict:
    def _sysctl(key):
        try:
            return subprocess.run(["sysctl", "-n", key], capture_output=True,
                                  text=True).stdout.strip()
        except OSError:
            return ""

    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain",
                                "pywsme"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit, dirty = "", ""
    import scipy

    mem = _sysctl("hw.memsize")
    return {
        "cpu": _sysctl("machdep.cpu.brand_string"),
        "logical_cpus": _sysctl("hw.ncpu"),
        "perf_cores": _sysctl("hw.perflevel0.physicalcpu"),
        "efficiency_cores": _sysctl("hw.perflevel1.physicalcpu"),
        "ram_gb": round(int(mem) / 2**30, 1) if mem else None,
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threads_env": {k: os.environ.get(k) for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS")},
        "pywsme_commit": commit,
        "pywsme_library_dirty": bool(dirty),
        "load_avg_start": os.getloadavg(),
        "power_start": _power_state(),
    }


def run_scaling(repeats: int = 3, res_dsawl_max_n: int = 700, ss: str = "stride",
                stride_bin: str = DEFAULT_STRIDE, only=None) -> Path:
    """Time all solvers on the Table-1 proteins and write CSV + metadata JSON."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = _system_info()
    meta.update({"repeats": repeats, "res_dsawl_max_n": res_dsawl_max_n,
                 "secondary_structure": ss, "stride_bin": stride_bin if ss == "stride" else None,
                 "conditions": "310 K, pH 7, I = 0.1 M, Table-1 eps and L; "
                               "full solve = 1D FES + 2D FES + pathway"})
    rows = []
    entries = [e for e in NAG21_TABLE1 if only is None or e["name"] in only]
    for e in entries:
        t0 = time.perf_counter()
        model, padded = build_nag21_model(e, ss=ss, stride_bin=stride_bin)
        t_setup = time.perf_counter() - t0
        n_res, nb = model.structure.n_res, model.contact_map.n_blocks
        counts = count_microstates(interaction_indicator(model, "block"))
        print(f"\n=== {e['name']} ({e['pdb']} {e['chain']}) N={n_res}/{e['n']} "
              f"Nb={nb}/{e['nb']} micro={counts['total']}/{e['micro']} "
              f"setup={t_setup:.2f}s padded_ss={padded}", flush=True)

        try:
            t_m, _, _ = model.find_melting_temperature(method="dsawl", level="block")
        except RuntimeError as exc:
            print(f"  Tm failed: {exc}")
            t_m = float("nan")

        base = {
            "protein": e["name"], "pdb": e["pdb"], "chain": e["chain"],
            "res_range": "" if e["res_range"] is None else f"{e['res_range'][0]}-{e['res_range'][1]}",
            "first_res": int(model.structure.res_numbers[0]),
            "last_res": int(model.structure.res_numbers[-1]),
            "eps_jmol": e["eps"], "L": e["L"],
            "n_res": n_res, "n_res_table": e["n"],
            "nb": nb, "nb_table": e["nb"],
            "micro_ssa": counts["ssa"], "micro_dsa": counts["dsa"],
            "micro_dsawl": counts["dsawl"], "micro_total": counts["total"],
            "micro_table": e["micro"],
            "micro_match": counts["total"] == e["micro"],
            "ss_padded_res": " ".join(map(str, padded)),
            "t_setup_s": round(t_setup, 4),
            "tm_block_dsawl_K": round(t_m, 2),
            "resolution": e["resolution"],
        }
        for level, method in SCALING_SOLVERS:
            if level == "residue" and method == "dsawl" and n_res > res_dsawl_max_n:
                print(f"  [residue | dsawl] skipped (N={n_res} > {res_dsawl_max_n})")
                continue
            power_before = _power_state()
            res, warm, times = _time_solve(model, method, level, repeats)
            power_after = _power_state()
            stats = res.approximation_stats or {}
            row = dict(base)
            row.update({
                "level": level, "method": method, "n_units": res.n_units,
                # states the solver enumerated (incl. the n = 0 state); 2^N for exact
                "states_enumerated": (int(stats["n_states_total"])
                                      if method != "exact" else ""),
                "log10_states_exact": (round(res.n_units * np.log10(2.0), 3)
                                       if method == "exact" else ""),
                "t_warmup_s": round(warm, 4),
                "t_median_s": round(float(np.median(times)), 4),
                "t_min_s": round(float(np.min(times)), 4),
                "t_max_s": round(float(np.max(times)), 4),
                "t_all_s": " ".join(f"{t:.4f}" for t in times),
                "power": (power_before if power_before == power_after
                          else f"{power_before}->{power_after}"),
                "load_avg_1min": round(os.getloadavg()[0], 2),
                "log_z": round(res.log_z, 4),
                "dG_app_310_kj": round(apparent_stability(res), 2),
                "dG_end_310_kj": round(end_to_native_gap(res), 2),
                "dG_uf_half_310_kj": round(
                    analyze_landscape(res, gas_constant=model.params.gas_constant).delta_g_uf_kj, 2),
                "fes_finite": bool(np.all(np.isfinite(res.fes_1d[1:]))),
            })
            rows.append(row)
            print(f"  [{level:7s} | {method:5s}] n_units={res.n_units:4d} "
                  f"t_med={row['t_median_s']:9.3f}s (warm {warm:.3f}s) "
                  f"states={row['states_enumerated']} dG_app={row['dG_app_310_kj']} "
                  f"dG_half={row['dG_uf_half_310_kj']}", flush=True)
        # checkpoint after each protein so an interrupted run keeps its rows
        with open(OUT_DIR / f"{SCALING_TAG}_partial.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    meta["load_avg_end"] = os.getloadavg()
    meta["power_end"] = _power_state()
    csv_path = OUT_DIR / f"{SCALING_TAG}.csv"
    meta_path = OUT_DIR / f"{SCALING_TAG}_meta.json"
    if only is not None and csv_path.exists():
        # Partial re-run: replace only the re-run proteins, keep the rest.
        with open(csv_path) as fh:
            kept = [r for r in csv.DictReader(fh) if r["protein"] not in only]
        rows = kept + rows
        order = [e["name"] for e in NAG21_TABLE1]
        rows.sort(key=lambda r: order.index(r["protein"]))
        if meta_path.exists():
            old_meta = json.loads(meta_path.read_text())
            reruns = old_meta.get("partial_reruns", [])
            reruns.append({"proteins": list(only), "load_avg_start": meta["load_avg_start"],
                           "load_avg_end": meta["load_avg_end"],
                           "pywsme_commit": meta["pywsme_commit"]})
            old_meta["partial_reruns"] = reruns
            meta = old_meta
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    fits = scaling_fits(rows)
    meta["fits"] = fits
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(fits, indent=2))
    return csv_path


def _read_scaling_csv(path: Path) -> list:
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("n_res", "nb", "n_units", "L"):
            r[k] = int(r[k])
        for k in ("t_median_s",):
            r[k] = float(r[k])
        r["states_enumerated"] = int(r["states_enumerated"]) if r["states_enumerated"] else None
    return rows


def scaling_fits(rows) -> dict:
    """Power-law exponents t ~ states^alpha and t ~ N^beta (N = residues)."""
    fits = {}
    for level, method in SCALING_SOLVERS:
        sub = [r for r in rows if r["level"] == level and r["method"] == method]
        if len(sub) < 3:
            continue
        t = [float(r["t_median_s"]) for r in sub]
        key = f"{level}_{method}"
        b, se, a, n = fit_power_law([int(r["n_res"]) for r in sub], t)
        fits[key] = {"beta_vs_N": round(b, 3), "beta_se": round(se, 3), "n": n}
        b2, se2, _, _ = fit_power_law([int(r["n_units"]) for r in sub], t)
        fits[key].update({"exp_vs_units": round(b2, 3), "exp_vs_units_se": round(se2, 3)})
        if method != "exact":
            al, se_al, _, _ = fit_power_law([int(r["states_enumerated"]) for r in sub], t)
            fits[key].update({"alpha_vs_states": round(al, 3), "alpha_se": round(se_al, 3)})
    return fits


# Ordinal length bins (one blue hue, light -> dark; validated as an ordinal ramp
# with the dataviz palette validator). Upper bounds in residues.
LENGTH_BINS = [
    (100, r"$\leq$100", "#84b9f3"),
    (200, "101–200", "#519ced"),
    (300, "201–300", "#2370cd"),
    (400, "301–400", "#1757ac"),
    (10**6, ">500", "#0e3d7e"),
]
SOLVER_MARKERS = {
    ("block", "dsawl"): ("o", "Block DSAw/L"),
    ("block", "dsa"): ("s", "Block DSA"),
    ("residue", "dsawl"): ("^", "Residue DSAw/L"),
    ("block", "exact"): ("D", r"Block exact ($2^{N_b}$)"),
    ("residue", "exact"): ("v", r"Residue exact ($2^{N}$)"),
}


def _bin_color(n_res: int) -> str:
    for upper, _, col in LENGTH_BINS:
        if n_res <= upper:
            return col
    return LENGTH_BINS[-1][2]


# Panel-B solver colours: categorical slots 1-3 (validated all-pairs with the
# dataviz palette validator; contrast relief = distinct markers + direct labels).
PANEL_B_SOLVERS = [
    (("block", "dsawl"), "#257de0"),
    (("residue", "dsawl"), "#f47230"),
    (("residue", "exact"), "#00b894"),
]


def make_scaling_figure(csv_path: Path, copy_to_manuscript: bool = True,
                        panels: str = "AB") -> None:
    """Single-column figure.

    (A) wall time vs number of enumerated microstates for the truncated
    solvers, coloured by protein-length bin, marker = solver, with the
    block DSAw/L power-law fit. (B) wall time vs protein length N for block
    DSAw/L, residue DSAw/L and residue exact (2^N), each with its power-law
    fit. Block DSA and block exact are in the CSV (and block DSA in A).
    panels="A" draws panel A alone, unlabelled, saved with suffix "_A".
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator

    apply_publication_style()
    plt.rcParams.update({"font.size": 7, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6})
    rows = _read_scaling_csv(csv_path)
    ink, muted, grid = "#191919", "#666666", "#e3e3e3"
    if panels == "A":
        fig, ax_a = plt.subplots(1, 1, figsize=(3.3, 2.15))
        ax_b = None
    else:
        fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(3.3, 4.7))

    def _sel(key):
        return [r for r in rows if (r["level"], r["method"]) == key]

    def _fit(x, y):
        b, se, a, _ = fit_power_law(x, y)
        xs = np.logspace(np.log10(min(x)), np.log10(max(x)), 50)
        return b, se, xs, 10**a * xs**b

    # ---- Panel A ----------------------------------------------------------
    for key in (("block", "dsa"), ("residue", "dsawl"), ("block", "dsawl")):
        for r in _sel(key):
            ax_a.scatter(r["states_enumerated"], r["t_median_s"],
                         marker=SOLVER_MARKERS[key][0], s=20,
                         c=_bin_color(r["n_res"]), edgecolors="white",
                         linewidths=0.6, zorder=3)
    blk = _sel(("block", "dsawl"))
    b, se, xs, ys = _fit([r["states_enumerated"] for r in blk],
                         [r["t_median_s"] for r in blk])
    ax_a.plot(xs, ys, color=muted, lw=0.9, ls="--", zorder=2)
    ax_a.text(0.03, 0.97, f"Block DSAw/L fit: $t \\propto M^{{{b:.2f}\\pm{se:.2f}}}$",
              transform=ax_a.transAxes, fontsize=6.3, color=ink, va="top")
    ax_a.set_xlabel("Microstates enumerated, $M$")

    present = sorted({r["n_res"] for r in rows})
    bin_handles = [Line2D([], [], ls="", marker="o", ms=4.5, mfc=col, mec="white",
                          label=lab)
                   for upper, lab, col in LENGTH_BINS
                   if any(_bin_color(n) == col for n in present)]
    leg_bins = ax_a.legend(handles=bin_handles, title="Residues", loc="lower right",
                           frameon=False, title_fontsize=6, handletextpad=0.1,
                           borderaxespad=0.2, labelspacing=0.25)
    ax_a.add_artist(leg_bins)
    solver_a = [Line2D([], [], ls="", marker=SOLVER_MARKERS[k][0], ms=4.5,
                       mfc="#9c9c9c", mec="white", label=SOLVER_MARKERS[k][1])
                for k in (("block", "dsawl"), ("block", "dsa"), ("residue", "dsawl"))]
    ax_a.legend(handles=solver_a, loc="upper left", bbox_to_anchor=(0.0, 0.66),
                frameon=False, handletextpad=0.1, borderaxespad=0.2, labelspacing=0.25)

    # ---- Panel B ----------------------------------------------------------
    label_pos = {}
    for key, col in (PANEL_B_SOLVERS if ax_b is not None else []):
        sub = _sel(key)
        x = [r["n_res"] for r in sub]
        y = [r["t_median_s"] for r in sub]
        ax_b.scatter(x, y, marker=SOLVER_MARKERS[key][0], s=20, c=col,
                     edgecolors="white", linewidths=0.6, zorder=3)
        b, se, xs, ys = _fit(x, y)
        ax_b.plot(xs, ys, color=col, lw=0.9, ls="--", zorder=2)
        label_pos[key] = (xs[-1], ys[-1], b, se)
    for key, col in (PANEL_B_SOLVERS if ax_b is not None else []):
        x_end, y_end, b, se = label_pos[key]
        name = SOLVER_MARKERS[key][1].replace(" ($2^{N}$)", "")
        ax_b.annotate(f"{name}\n$\\beta={b:.2f}\\pm{se:.2f}$", (x_end, y_end),
                      xytext=(4, 0), textcoords="offset points", fontsize=5.8,
                      color=ink, va="center", ha="left")
    if ax_b is not None:
        ax_b.set_xlabel("Protein length, $N$ (residues)")
        b_handles = [Line2D([], [], ls="", marker=SOLVER_MARKERS[k][0], ms=4.5,
                            mfc=c, mec="white", label=SOLVER_MARKERS[k][1])
                     for k, c in PANEL_B_SOLVERS]
        ax_b.legend(handles=b_handles, loc="upper left", frameon=False,
                    handletextpad=0.1, borderaxespad=0.2, labelspacing=0.25)

    axes_labels = [(ax_a, "A"), (ax_b, "B")] if ax_b is not None else [(ax_a, "")]
    for ax, lab in axes_labels:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylabel("Wall time (s)")
        ax.grid(True, which="major", color=grid, lw=0.4, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if lab:
            ax.text(-0.17, 1.0, lab, transform=ax.transAxes, fontsize=9,
                    fontweight="bold", va="bottom")
        ax.axhline(60.0, color="#9c9c9c", lw=0.6, ls=":", zorder=1)
        ax.text(0.01, 60.0 / 1.2, "1 min", transform=ax.get_yaxis_transform(),
                ha="left", va="top", fontsize=5.8, color=muted)
    if ax_b is not None:
        # explicit N ticks (set after set_xscale, which resets locators)
        ax_b.set_xlim(45, 1500)
        ax_b.xaxis.set_major_locator(FixedLocator([50, 100, 200, 400, 650]))
        ax_b.xaxis.set_minor_locator(NullLocator())
        ax_b.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax_b.xaxis.set_minor_formatter(NullFormatter())

    fig.tight_layout(h_pad=1.0)
    stem = SCALING_TAG if panels == "AB" else f"{SCALING_TAG}_{panels}"
    fig.savefig(OUT_DIR / f"{stem}.pdf")
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)
    if copy_to_manuscript:
        import shutil

        MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            shutil.copyfile(OUT_DIR / f"{stem}.{ext}",
                            MANUSCRIPT_FIG_DIR / f"fig2_scaling.{ext}")


def _parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scaling", action="store_true",
                    help="run the Naganathan 2021 Table-1 scaling benchmark")
    ap.add_argument("--scaling-plot", action="store_true",
                    help="redraw the scaling figure from the saved CSV")
    ap.add_argument("--repeats", type=int, default=3,
                    help="timed repeats after one warm-up (median reported)")
    ap.add_argument("--res-dsawl-max-n", type=int, default=700,
                    help="skip residue-level DSAw/L above this many residues")
    ap.add_argument("--ss", choices=("stride", "dssp"), default="stride",
                    help="secondary structure for block placement")
    ap.add_argument("--stride-bin", default=DEFAULT_STRIDE)
    ap.add_argument("--stability-diagnostic", action="store_true",
                    help="block DSAw/L stability at 310 K, per-residue vs "
                         "per-block loop entropy")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict --scaling to these Table-1 protein names")
    ap.add_argument("--scaling-panels", choices=("AB", "A"), default="AB",
                    help="scaling figure layout: both panels, or panel A only")
    ap.add_argument("--no-manuscript-copy", action="store_true",
                    help="do not copy the scaling figure into manuscript/figures")
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.scaling:
        path = run_scaling(repeats=args.repeats, res_dsawl_max_n=args.res_dsawl_max_n,
                           ss=args.ss, stride_bin=args.stride_bin, only=args.only)
        make_scaling_figure(path, copy_to_manuscript=False)
    elif args.stability_diagnostic:
        stability_diagnostic(ss=args.ss, stride_bin=args.stride_bin)
    elif args.scaling_plot:
        make_scaling_figure(OUT_DIR / f"{SCALING_TAG}.csv",
                            copy_to_manuscript=not args.no_manuscript_copy,
                            panels=args.scaling_panels)
    else:
        run_benchmarks()

