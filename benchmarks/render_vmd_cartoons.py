"""
Render ray-traced VMD NewCartoon images (via Tachyon with ambient occlusion)
and split residue/block heavy-atom contact maps for CI2, FynSH3, and Adenylate
Kinase (4AKE chain A), assembling Figure 1 for the pyWSME Bioinformatics paper.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread

from pywsme import WSMEModel, apply_publication_style

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "tests" / "data"
OUT_DIR = ROOT / "benchmarks" / "output"
VMD_DIR = OUT_DIR / "vmd"
MANUSCRIPT_FIG_DIR = ROOT / "manuscript" / "figures"

VMD_APP = Path("/Applications/VMD 1.9.4a57-arm64-Rev12.app/Contents/vmd")
VMD_BIN = VMD_APP / "vmd_MACOSXARM64"
TACHYON_BIN = VMD_APP / "tachyon_MACOSXARM64"

PROTEINS = [
    {
        "id": "CI2",
        "title": r"CI2 (65 aa, $\alpha/\beta$)",
        "pdb": DATA_DIR / "CI2.pdb",
        "stride": DATA_DIR / "CI2_stride.txt",
        "chain": None,
        "block_size": 2,
        "zoom": 1.25,
    },
    {
        "id": "FynSH3",
        "title": r"FynSH3 (1NYF, 58 aa, all-$\beta$)",
        "pdb": DATA_DIR / "1NYF.pdb",
        "stride": None,
        "chain": None,
        "block_size": 2,
        "zoom": 1.25,
    },
    {
        "id": "AdK",
        "title": "Adenylate Kinase (4AKE, 214 aa)",
        "pdb": DATA_DIR / "4AKE.pdb",
        "stride": None,
        "chain": "A",
        "block_size": 3,
        "zoom": 1.20,
    },
]


def _write_pca_aligned_pdb(src_pdb: Path, dst_pdb: Path, chain: str | None = None) -> None:
    """Extract selected chain and align principal axes (spread along X, Y, smallest Z)."""
    lines = []
    coords = []
    seen_chain = None
    with open(src_pdb, "r") as fh:
        for line in fh:
            if line.startswith("ENDMDL") and lines:
                break
            if line.startswith("TER") and lines:
                break
            if not line.startswith("ATOM"):
                continue
            ch = line[21]
            if chain is not None:
                if ch != chain:
                    continue
            else:
                if seen_chain is None:
                    seen_chain = ch
                elif ch != seen_chain:
                    break
            alt = line[16]
            if alt not in (" ", "A", "1"):
                continue
            lines.append(line)
            coords.append(
                [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            )

    xyz = np.asarray(coords, dtype=np.float64)
    center = xyz.mean(axis=0)
    xyz_c = xyz - center
    cov = xyz_c.T @ xyz_c
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending: principal axis 0 -> X, 1 -> Y, 2 -> Z
    order = np.argsort(eigvals)[::-1]
    R = eigvecs[:, order]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0
    xyz_rot = xyz_c @ R

    with open(dst_pdb, "w") as out:
        for line, (x, y, z) in zip(lines, xyz_rot):
            out.write(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}")
        out.write("END\n")


def _render_vmd_protein(pdb_path: Path, prefix: Path, zoom: float = 1.25) -> Path:
    """Run headless VMD + Tachyon to render an AOChalky NewCartoon PNG."""
    tcl_path = prefix.with_suffix(".tcl")
    dat_path = prefix.with_suffix(".dat")
    tga_path = prefix.with_suffix(".tga")
    png_path = prefix.with_suffix(".png")

    tcl = f"""
display projection Orthographic
display depthcue off
display rendermode Normal
display shadows on
display ambientocclusion on
display aoambient 0.80
display aodirect 0.35
color Display Background white
axes location off

mol new {{{pdb_path}}} type pdb waitfor all
mol delrep 0 top
mol representation NewCartoon 0.32 24.0 4.2 0
mol color Structure
mol selection {{protein}}
mol material AOChalky
mol addrep top

display resetview
scale by {zoom:.2f}
render Tachyon {{{dat_path}}}
quit
"""
    tcl_path.write_text(tcl)

    env = {"VMDDIR": str(VMD_APP), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    subprocess.run(
        [str(VMD_BIN), "-dispdev", "text", "-e", str(tcl_path)],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            str(TACHYON_BIN),
            "-aasamples",
            "12",
            str(dat_path),
            "-format",
            "TARGA",
            "-res",
            "1200",
            "900",
            "-o",
            str(tga_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Convert TGA -> tightly cropped PNG using Pillow/matplotlib
    from PIL import Image

    img = Image.open(tga_path).convert("RGB")
    arr = np.asarray(img)
    # Find non-white bounding box
    mask = np.any(arr < 248, axis=2)
    ys, xs = np.where(mask)
    if len(ys) > 0:
        pad = 24
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(arr.shape[0], int(ys.max()) + pad)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(arr.shape[1], int(xs.max()) + pad)
        img = img.crop((x0, y0, x1, y1))
    img.save(png_path)
    return png_path


def build_fig1_cartoons_and_cmaps() -> None:
    VMD_DIR.mkdir(parents=True, exist_ok=True)
    MANUSCRIPT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    apply_publication_style()
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(9.6, 5.4),
        gridspec_kw={"height_ratios": [1.0, 1.18], "hspace": 0.24, "wspace": 0.24},
    )
    panel_top = ["A", "B", "C"]
    panel_bot = ["D", "E", "F"]

    for col, prot in enumerate(PROTEINS):
        pid = prot["id"]
        aligned_pdb = VMD_DIR / f"{pid}_aligned.pdb"
        _write_pca_aligned_pdb(prot["pdb"], aligned_pdb, chain=prot["chain"])
        png_path = _render_vmd_protein(aligned_pdb, VMD_DIR / pid, zoom=prot["zoom"])
        print(f"Rendered VMD cartoon: {png_path.name}")

        # Top panel: VMD NewCartoon
        ax_top = axes[0, col]
        img = imread(png_path)
        ax_top.imshow(img)
        ax_top.axis("off")
        ax_top.set_title(
            f"{panel_top[col]}  {prot['title']}",
            fontsize=9.0,
            fontweight="bold",
            loc="left",
            pad=4,
        )

        # Bottom panel: split contact map (upper-left = residue, lower-right = block)
        model = WSMEModel.from_pdb(
            prot["pdb"],
            chain=prot["chain"],
            stride_path=prot["stride"],
            block_size=prot["block_size"],
        )
        cmap = model.contact_map
        n_res = cmap.n_res
        res_mat = cmap.sr_contacts  # upper-triangular (i < j)
        # Project block contact map onto residue grid for lower-right triangle
        b_ids = cmap.block_ids
        blk_sym = cmap.block_contacts + cmap.block_contacts.T
        blk_res = blk_sym[np.ix_(b_ids, b_ids)] / (
            cmap.block_sizes[b_ids][:, None] * cmap.block_sizes[b_ids][None, :]
        )
        # Combine: upper-left (y > x) = residue contacts, lower-right (y < x) = block contacts
        combined = np.zeros((n_res, n_res), dtype=np.float64)
        iu, ju = np.triu_indices(n_res, k=1)
        combined[ju, iu] = np.log1p(res_mat[iu, ju])  # y > x -> upper-left
        combined[iu, ju] = np.log1p(blk_res[iu, ju] * (prot["block_size"] ** 2))  # y < x -> lower-right

        ax_bot = axes[1, col]
        im = ax_bot.imshow(
            combined,
            origin="lower",
            cmap="Blues",
            aspect="equal",
            extent=[1, n_res, 1, n_res],
            interpolation="nearest",
        )
        ax_bot.plot([1, n_res], [1, n_res], color="0.35", ls="--", lw=0.7)
        ax_bot.text(
            0.04,
            0.94,
            f"Residue ($N={n_res}$)",
            transform=ax_bot.transAxes,
            fontsize=7.3,
            color="#154360",
            fontweight="bold",
            va="top",
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.2},
        )
        ax_bot.text(
            0.96,
            0.05,
            f"Block ($L={cmap.block_size}, N_b={cmap.n_blocks}$)",
            transform=ax_bot.transAxes,
            fontsize=7.3,
            color="#154360",
            fontweight="bold",
            ha="right",
            va="bottom",
            bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none", "pad": 1.2},
        )
        ax_bot.set_xlabel("Residue index")
        if col == 0:
            ax_bot.set_ylabel("Residue index")
        ax_bot.set_title(
            f"{panel_bot[col]}  Contact map ({int(res_mat.sum())} contacts)",
            fontsize=8.6,
            fontweight="bold",
            loc="left",
            pad=3,
        )
        ax_bot.spines["top"].set_visible(False)
        ax_bot.spines["right"].set_visible(False)

    # Shared colorbar on the right of bottom row
    cbar_ax = fig.add_axes([0.925, 0.10, 0.014, 0.40])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label(r"$\ln(1 + n_{\mathrm{contacts}})$", fontsize=8.2)
    fig.subplots_adjust(left=0.07, right=0.91, top=0.94, bottom=0.10)

    for dest in (OUT_DIR, MANUSCRIPT_FIG_DIR):
        fig.savefig(dest / "fig1_proteins_cmaps.pdf")
        fig.savefig(dest / "fig1_proteins_cmaps.png", dpi=300)
    plt.close(fig)
    print("Saved fig1_proteins_cmaps.pdf/.png")


if __name__ == "__main__":
    build_fig1_cartoons_and_cmaps()
