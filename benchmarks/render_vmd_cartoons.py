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
        "rot_xyz": (-35.0, 30.0, 0.0),
    },
    {
        "id": "FynSH3",
        "title": r"FynSH3 (1NYF, 58 aa, all-$\beta$)",
        "pdb": DATA_DIR / "1NYF.pdb",
        "stride": None,
        "chain": None,
        "block_size": 2,
        "zoom": 1.25,
        "rot_xyz": (0.0, 180.0, 0.0),
    },
    {
        "id": "AdK",
        "title": "Adenylate Kinase (4AKE, 214 aa)",
        "pdb": DATA_DIR / "4AKE.pdb",
        "stride": None,
        "chain": "A",
        "block_size": 3,
        "zoom": 1.20,
        "rot_xyz": (0.0, 180.0, 0.0),
    },
]

MODRES_FALLBACK = {
    "NLE": "LEU",
    "MSE": "MET",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
    "CSO": "CYS",
    "HYP": "PRO",
    "MLY": "LYS",
    "KCX": "LYS",
}


def _write_pca_aligned_pdb(src_pdb: Path, dst_pdb: Path, chain: str | None = None) -> None:
    """Extract selected polymer chain (including MODRES HETATMs like NLE) and PCA-align."""
    modres_map = dict(MODRES_FALLBACK)
    with open(src_pdb, "r") as fh:
        for line in fh:
            if line.startswith("MODRES"):
                mod = line[12:15].strip()
                std = line[24:27].strip()
                if mod and std:
                    modres_map[mod] = std

    lines = []
    coords = []
    seen_chain = None
    with open(src_pdb, "r") as fh:
        for line in fh:
            if line.startswith("ENDMDL") and lines:
                break
            if line.startswith("TER") and lines:
                break
            is_atom = line.startswith("ATOM  ")
            is_het = line.startswith("HETATM")
            if not (is_atom or is_het):
                continue
            resname = line[17:20].strip()
            if is_het:
                if resname not in modres_map:
                    continue
                std_res = modres_map[resname]
                line = "ATOM  " + line[6:17] + f"{std_res:>3s}" + line[20:]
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


def _render_vmd_protein(
    pdb_path: Path,
    prefix: Path,
    zoom: float = 1.25,
    rot_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    res: int = 2000,
    aasamples: int = 16,
) -> Path:
    """Run headless VMD + Tachyon to render a publication-grade NewCartoon PNG."""
    rx, ry, rz = rot_xyz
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
display aoambient 0.78
display aodirect 0.42
light 0 on
light 1 on
light 2 off
light 3 off
color Display Background white
axes location off

# Refined publication secondary-structure palette (white untouched for bg)
color change rgb purple  0.48 0.22 0.62
color change rgb blue2   0.36 0.34 0.72
color change rgb violet  0.60 0.26 0.56
color change rgb ochre   0.85 0.62 0.16
color change rgb tan     0.82 0.66 0.28
color change rgb iceblue 0.30 0.60 0.68
color change rgb silver  0.68 0.71 0.75

color Structure Alpha_Helix   purple
color Structure 3_10_Helix    blue2
color Structure Pi_Helix      violet
color Structure Extended_Beta ochre
color Structure Bridge_Beta   tan
color Structure Turn          iceblue
color Structure Coil          silver

material add PubCartoon copy AOShiny
material change ambient   PubCartoon 0.06
material change diffuse   PubCartoon 0.76
material change specular  PubCartoon 0.20
material change shininess PubCartoon 0.45
material change opacity   PubCartoon 1.00

mol new {{{pdb_path}}} type pdb waitfor all
mol delrep 0 top
mol representation NewCartoon 0.35 48.0 4.6 0
mol color Structure
mol selection {{protein}}
mol material PubCartoon
mol addrep top

display resetview
rotate x by {rx:.1f}
rotate y by {ry:.1f}
rotate z by {rz:.1f}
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
            str(aasamples),
            str(dat_path),
            "-format",
            "TARGA",
            "-res",
            str(res),
            str(res),
            "-o",
            str(tga_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Convert TGA -> tightly cropped PNG using Pillow
    from PIL import Image

    img = Image.open(tga_path).convert("RGB")
    arr = np.asarray(img)
    # Find non-white bounding box
    mask = np.any(arr < 248, axis=2)
    ys, xs = np.where(mask)
    if len(ys) > 0:
        pad = max(24, int(0.03 * max(ys.max() - ys.min(), xs.max() - xs.min())))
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
        png_path = _render_vmd_protein(
            aligned_pdb,
            VMD_DIR / pid,
            zoom=prot["zoom"],
            rot_xyz=prot["rot_xyz"],
        )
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
