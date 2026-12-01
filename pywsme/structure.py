"""
Structure parsing (PDB and mmCIF), heavy-atom contact map calculation,
pH-dependent Debye-Huckel electrostatics, and secondary-structure-preserving
block coarse-graining for the WSME model.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


AA3_TO_AA1 = {
    "GLY": "G", "ALA": "A", "VAL": "V", "LEU": "L", "ILE": "I",
    "MET": "M", "PHE": "F", "TYR": "Y", "TRP": "W", "SER": "S",
    "ASP": "D", "ASN": "N", "THR": "T", "GLU": "E", "GLN": "Q",
    "HIS": "H", "LYS": "K", "ARG": "R", "PRO": "P", "CYS": "C",
}

MODIFIED_AA3_TO_STD = {
    "MSE": "MET",
    "NLE": "LEU",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
}

CHARGED_RESIDUES = {"HIS", "LYS", "ARG", "GLU", "ASP"}

ATOM_CHARGES_PH7 = {
    "NE": 0.33, "NH1": 0.33, "NH2": 0.33,
    "NZ": 1.0,
    "OD1": -0.5, "OD2": -0.5,
    "OE1": -0.5, "OE2": -0.5,
    "ND1": 0.0, "NE2": 0.0,
}

ATOM_CHARGES_PH5 = {
    **ATOM_CHARGES_PH7,
    "ND1": 0.5,
    "NE2": 0.5,
}

# Coulomb constant in kJ * A / (mol * e^2): 332 kcal/mol * 4.184 kJ/kcal
COULOMB_KJ_A = 332.0 * 4.184


@dataclass
class ProteinStructure:
    """Heavy-atom protein structure representation for WSME calculations.

    Encapsulates parsed atomic coordinates, residue metadata, pH-dependent
    partial charges, and per-residue B-factors (or AlphaFold2 pLDDT scores).

    Attributes
    ----------
    atom_names : np.ndarray
        Stripped PDB/mmCIF atom names, shape ``(n_atoms,)``.
    res_indices : np.ndarray
        Contiguous 0-based residue index for each heavy atom, shape ``(n_atoms,)``.
    res_numbers : np.ndarray
        Original PDB/mmCIF residue sequence numbers, shape ``(n_res,)``.
    res_names : np.ndarray
        Standard 3-letter amino acid names, shape ``(n_res,)``.
    sequence : str
        1-letter amino acid sequence of length ``n_res``.
    coords : np.ndarray
        Heavy-atom Cartesian coordinates in Angstroms, shape ``(n_atoms, 3)``.
    charges : np.ndarray
        Partial atomic charges assigned at the chosen solution pH, shape ``(n_atoms,)``.
    bfactors : np.ndarray
        Per-residue mean B-factor (or AlphaFold2 pLDDT), shape ``(n_res,)``.

    Examples
    --------
    >>> from pywsme import ProteinStructure
    >>> struct = ProteinStructure.from_file("tests/data/CI2.pdb", pH=7.0)
    >>> struct.n_res
    65
    """

    atom_names: np.ndarray
    res_indices: np.ndarray
    res_numbers: np.ndarray
    res_names: np.ndarray
    sequence: str
    coords: np.ndarray
    charges: np.ndarray
    bfactors: np.ndarray

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        chain: Optional[str] = None,
        res_range: Optional[Tuple[int, int]] = None,
        pH: float = 7.0,
    ) -> "ProteinStructure":
        """Load a heavy-atom structure from a PDB or mmCIF file.

        Parameters
        ----------
        path : str or Path
            Path to a ``.pdb``, ``.cif``, or ``.mmcif`` structure file.
        chain : str, optional
            Chain identifier to extract. If ``None``, reads the first chain.
        res_range : tuple of (int, int), optional
            Inclusive ``(start, stop)`` residue sequence numbers to retain.
        pH : float, default=7.0
            Solution pH for side-chain charge assignment (histidine protonated
            when ``pH <= 5.5``).

        Returns
        -------
        ProteinStructure
            Parsed heavy-atom structure container.
        """
        return parse_structure(path, chain=chain, res_range=res_range, pH=pH)

    @property
    def n_res(self) -> int:
        """int : Number of residues in the structure."""
        return len(self.res_numbers)

    @property
    def n_atoms(self) -> int:
        """int : Number of heavy atoms in the structure."""
        return len(self.atom_names)


@dataclass
class ContactMap:
    """Short-range van der Waals contact map and Debye-Huckel electrostatic table.

    Stores both single-residue (non-block) and coarse-grained block interaction
    matrices so any WSME solver can operate at either resolution without
    recomputing heavy-atom distances.

    Attributes
    ----------
    sr_contacts : np.ndarray
        Upper-triangular residue-level heavy-atom contact count matrix,
        shape ``(n_res, n_res)``.
    elec_pairs : np.ndarray
        Electrostatic interaction table of shape ``(n_pairs, 5)`` with columns
        ``[res_i, res_j, dist_A, seq_sep, unscreened_energy_kJ_mol]``.
    block_contacts : np.ndarray
        Upper-triangular block-level heavy-atom contact count matrix,
        shape ``(n_blocks, n_blocks)``.
    block_elec_pairs : np.ndarray
        Electrostatic table mapped to 0-based block indices, shape ``(n_pairs, 5)``.
    block_ids : np.ndarray
        0-based block index assigned to each residue, shape ``(n_res,)``.
    block_sizes : np.ndarray
        Exact number of residues contained in each block, shape ``(n_blocks,)``.
    block_size : int
        Target block size parameter used for coarse-graining.
    ss_mask : np.ndarray
        Binary secondary-structure mask (1 for H/E/G, 0 for coil/turn),
        shape ``(n_res,)``.
    ss_codes : np.ndarray, optional
        1-character STRIDE/DSSP secondary-structure code per residue.
    """

    sr_contacts: np.ndarray
    elec_pairs: np.ndarray
    block_contacts: np.ndarray
    block_elec_pairs: np.ndarray
    block_ids: np.ndarray
    block_sizes: np.ndarray
    block_size: int
    ss_mask: np.ndarray
    ss_codes: Optional[np.ndarray] = None

    @property
    def n_res(self) -> int:
        """int : Number of residues."""
        return self.sr_contacts.shape[0]

    @property
    def n_blocks(self) -> int:
        """int : Number of coarse-grained blocks."""
        return self.block_contacts.shape[0]

    def plot(self, level: str = "residue", **kwargs):
        """Plot the heavy-atom van der Waals contact map.

        Parameters
        ----------
        level : {"residue", "block"}, default="residue"
            Resolution of the contact map to display.
        **kwargs
            Additional keyword arguments forwarded to
            :func:`pywsme.plotting.plot_contact_map`.

        Returns
        -------
        matplotlib.figure.Figure
            Generated contact-map figure.
        """
        from .plotting import plot_contact_map

        return plot_contact_map(self, level=level, **kwargs)


def _finalize_structure(
    atom_names: list,
    res_nums_per_atom: list,
    res_names_per_atom: list,
    coords: list,
    charges: list,
    bfactors_per_atom: list,
    source_path: str | Path,
) -> ProteinStructure:
    """Assemble contiguous 0-based residue indices and ProteinStructure."""
    if not atom_names:
        raise ValueError(f"No valid heavy ATOM records found in {source_path}")

    unique_res_nums = []
    unique_res_names = []
    res_indices = []
    bfac_sums = []
    bfac_counts = []
    prev_res = None
    idx = -1

    for rnum, rname, bfac in zip(
        res_nums_per_atom, res_names_per_atom, bfactors_per_atom
    ):
        if rnum != prev_res:
            idx += 1
            unique_res_nums.append(rnum)
            unique_res_names.append(rname)
            bfac_sums.append(0.0)
            bfac_counts.append(0)
            prev_res = rnum
        res_indices.append(idx)
        bfac_sums[idx] += bfac
        bfac_counts[idx] += 1

    mean_bfactors = np.array(
        [s / c for s, c in zip(bfac_sums, bfac_counts)], dtype=np.float64
    )
    sequence = "".join(AA3_TO_AA1[r] for r in unique_res_names)

    return ProteinStructure(
        atom_names=np.array(atom_names, dtype=object),
        res_indices=np.array(res_indices, dtype=np.int32),
        res_numbers=np.array(unique_res_nums, dtype=np.int32),
        res_names=np.array(unique_res_names, dtype=object),
        sequence=sequence,
        coords=np.array(coords, dtype=np.float64),
        charges=np.array(charges, dtype=np.float64),
        bfactors=mean_bfactors,
    )


def parse_pdb(
    pdb_path: str | Path,
    chain: Optional[str] = None,
    res_range: Optional[Tuple[int, int]] = None,
    pH: float = 7.0,
) -> ProteinStructure:
    """Parse heavy atoms from a PDB file following WSMEmodel conventions."""
    charge_table = ATOM_CHARGES_PH5 if pH <= 5.5 else ATOM_CHARGES_PH7

    atom_names = []
    res_nums_per_atom = []
    res_names_per_atom = []
    coords = []
    charges = []
    bfactors_per_atom = []

    seen_chain = None
    with open(pdb_path, "r") as fh:
        for line in fh:
            if line.startswith("ENDMDL"):
                if atom_names:
                    break
                continue
            if line.startswith("TER"):
                if atom_names:
                    break
                continue
            is_atom = line.startswith("ATOM")
            is_het = line.startswith("HETATM")
            if not (is_atom or is_het) or len(line) < 54:
                continue

            resname_raw = line[17:20].strip()
            if is_het:
                if resname_raw not in MODIFIED_AA3_TO_STD:
                    continue
                resname = MODIFIED_AA3_TO_STD[resname_raw]
            else:
                resname = MODIFIED_AA3_TO_STD.get(resname_raw, resname_raw)
                if resname not in AA3_TO_AA1:
                    continue

            c13, c14 = line[12], line[13]
            if c13 in ("H", "Q") or c14 == "H":
                continue

            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue

            line_chain = line[21]
            if chain is not None:
                if line_chain != chain:
                    continue
            else:
                if seen_chain is None:
                    seen_chain = line_chain
                elif line_chain != seen_chain:
                    break

            resnum = int(line[22:26])
            if res_range is not None and not (res_range[0] <= resnum <= res_range[1]):
                continue

            aname = line[12:16].strip()
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            bfac = (
                float(line[60:66])
                if len(line) >= 66 and line[60:66].strip()
                else 0.0
            )
            q = charge_table.get(aname, 0.0) if resname in CHARGED_RESIDUES else 0.0

            atom_names.append(aname)
            res_nums_per_atom.append(resnum)
            res_names_per_atom.append(resname)
            coords.append((x, y, z))
            charges.append(q)
            bfactors_per_atom.append(bfac)

    return _finalize_structure(
        atom_names,
        res_nums_per_atom,
        res_names_per_atom,
        coords,
        charges,
        bfactors_per_atom,
        pdb_path,
    )


def parse_cif(
    cif_path: str | Path,
    chain: Optional[str] = None,
    res_range: Optional[Tuple[int, int]] = None,
    pH: float = 7.0,
) -> ProteinStructure:
    """Parse heavy atoms from an mmCIF (`.cif`/`.mmcif`) file."""
    charge_table = ATOM_CHARGES_PH5 if pH <= 5.5 else ATOM_CHARGES_PH7

    atom_names = []
    res_nums_per_atom = []
    res_names_per_atom = []
    coords = []
    charges = []
    bfactors_per_atom = []

    cols: list[str] = []
    in_atom_loop = False
    seen_chain = None
    seen_model = None

    with open(cif_path, "r") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                if in_atom_loop and atom_names:
                    break
                continue
            if line == "loop_":
                cols = []
                in_atom_loop = False
                continue
            if line.startswith("_atom_site."):
                cols.append(line.split()[0])
                in_atom_loop = True
                continue
            if line.startswith("_"):
                if in_atom_loop and atom_names:
                    break
                in_atom_loop = False
                continue
            if not in_atom_loop:
                continue

            parts = line.split()
            if len(parts) < len(cols):
                continue
            row = dict(zip(cols, parts))

            group = row.get("_atom_site.group_PDB", "ATOM")
            if group not in ("ATOM", "HETATM"):
                continue

            model_num = row.get("_atom_site.pdbx_PDB_model_num", "1")
            if seen_model is None:
                seen_model = model_num
            elif model_num != seen_model:
                break

            resname_raw = row.get("_atom_site.label_comp_id", "")
            if group == "HETATM":
                if resname_raw not in MODIFIED_AA3_TO_STD:
                    continue
                resname = MODIFIED_AA3_TO_STD[resname_raw]
            else:
                resname = MODIFIED_AA3_TO_STD.get(resname_raw, resname_raw)
                if resname not in AA3_TO_AA1:
                    continue

            elem = row.get("_atom_site.type_symbol", "")
            aname = row.get("_atom_site.label_atom_id", "").strip('"')
            if elem == "H" or aname.startswith(("H", "Q")):
                continue

            altloc = row.get("_atom_site.label_alt_id", ".")
            if altloc not in (".", "?", "A", "1"):
                continue

            line_chain = row.get(
                "_atom_site.auth_asym_id", row.get("_atom_site.label_asym_id", "A")
            )
            if chain is not None:
                if line_chain != chain:
                    continue
            else:
                if seen_chain is None:
                    seen_chain = line_chain
                elif line_chain != seen_chain:
                    break

            seq_str = row.get(
                "_atom_site.auth_seq_id", row.get("_atom_site.label_seq_id", "")
            )
            try:
                resnum = int(seq_str)
            except ValueError:
                continue
            if res_range is not None and not (res_range[0] <= resnum <= res_range[1]):
                continue

            x = float(row["_atom_site.Cartn_x"])
            y = float(row["_atom_site.Cartn_y"])
            z = float(row["_atom_site.Cartn_z"])
            bfac_str = row.get("_atom_site.B_iso_or_equiv", "0.0")
            bfac = float(bfac_str) if bfac_str not in (".", "?") else 0.0
            q = charge_table.get(aname, 0.0) if resname in CHARGED_RESIDUES else 0.0

            atom_names.append(aname)
            res_nums_per_atom.append(resnum)
            res_names_per_atom.append(resname)
            coords.append((x, y, z))
            charges.append(q)
            bfactors_per_atom.append(bfac)

    return _finalize_structure(
        atom_names,
        res_nums_per_atom,
        res_names_per_atom,
        coords,
        charges,
        bfactors_per_atom,
        cif_path,
    )


def parse_structure(
    path: str | Path,
    chain: Optional[str] = None,
    res_range: Optional[Tuple[int, int]] = None,
    pH: float = 7.0,
) -> ProteinStructure:
    """Parse heavy atoms from a PDB or mmCIF structure file."""
    p = Path(path)
    if p.suffix.lower() in (".cif", ".mmcif"):
        return parse_cif(p, chain=chain, res_range=res_range, pH=pH)
    return parse_pdb(p, chain=chain, res_range=res_range, pH=pH)


def complete_structure(
    path: str | Path,
    *,
    chain: Optional[str] = None,
    output_path: Optional[str | Path] = None,
    include_terminals: bool = False,
) -> Path:
    """Rebuild missing heavy atoms and missing residues with PDBFixer.

    Requires the optional ``prep`` dependencies (``pdbfixer`` and ``openmm``):
    ``pip install "pywsme[prep]"``.

    Parameters
    ----------
    path : str or Path
        Input PDB or mmCIF structure file.
    chain : str, optional
        Chain identifier to retain. If ``None``, keeps the first chain.
    output_path : str or Path, optional
        Destination PDB file. If ``None``, writes to a temporary file that
        the caller is responsible for removing.
    include_terminals : bool, default=False
        If ``False`` (default), rebuild only internal missing loops/residues
        and missing heavy atoms, leaving unresolved N/C-terminal ``SEQRES``
        overhangs untouched. If ``True``, rebuild all missing ``SEQRES``
        residues including terminal tails.

    Returns
    -------
    Path
        Path to the completed PDB file.
    """
    try:
        from openmm.app import PDBFile
        from pdbfixer import PDBFixer
    except ImportError as exc:
        raise ImportError(
            "Structure completion requires pdbfixer and openmm. "
            'Install them with: pip install "pywsme[prep]"'
        ) from exc

    import tempfile

    src = Path(path)
    fixer = PDBFixer(filename=str(src))
    fixer.removeHeterogens(keepWater=False)
    chains = list(fixer.topology.chains())
    if chains:
        target_chain = chains[0].id if chain is None else chain
        to_remove = [c.id for c in chains if c.id != target_chain]
        if to_remove:
            fixer.removeChains(chainIds=to_remove)
    fixer.findMissingResidues()
    if not include_terminals:
        chains_after = list(fixer.topology.chains())
        chain_lens = {i: sum(1 for _ in c.residues()) for i, c in enumerate(chains_after)}
        fixer.missingResidues = {
            key: val
            for key, val in fixer.missingResidues.items()
            if 0 < key[1] < chain_lens.get(key[0], 0)
        }
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    if output_path is None:
        fd, tmp = tempfile.mkstemp(prefix=f"{src.stem}_completed_", suffix=".pdb")
        import os

        os.close(fd)
        dest = Path(tmp)
    else:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "w") as fh:
        PDBFile.writeFile(fixer.topology, fixer.positions, fh, keepIds=True)
    return dest


def parse_stride(stride_path: str | Path) -> Tuple[np.ndarray, np.ndarray]:
    """Parse a STRIDE output file (``ASG`` records) as in WSMEmodel."""
    ss_mask = []
    ss_codes = []
    with open(stride_path, "r") as fh:
        for line in fh:
            if len(line) > 25 and line.startswith("ASG"):
                code = line[24]
                ss_codes.append(code)
                ss_mask.append(1 if code in ("H", "E", "G") else 0)
    if not ss_mask:
        raise ValueError(f"No ASG records found in STRIDE file {stride_path}")
    return np.array(ss_mask, dtype=np.int32), np.array(ss_codes, dtype=object)


def compute_secondary_structure(
    structure_path: str | Path,
    stride_path: Optional[str | Path] = None,
    n_res_expected: Optional[int] = None,
    structure: Optional[ProteinStructure] = None,
    chain: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Determine per-residue secondary structure via STRIDE or MDTraj DSSP."""
    if stride_path is not None:
        ss_mask, ss_codes = parse_stride(stride_path)
    else:
        try:
            import mdtraj as md
        except ImportError as exc:
            raise ImportError(
                "mdtraj is required for automatic DSSP secondary structure assignment "
                "when stride_path is not provided. Install with `pip install pywsme[dssp]`."
            ) from exc

        traj = md.load(str(structure_path))
        dssp = md.compute_dssp(traj, simplified=False)[0]
        if structure is not None:
            dssp_by_resseq = {}
            target_chain_idx = None
            if chain is not None:
                for ch in traj.topology.chains:
                    if getattr(ch, "chain_id", None) == chain:
                        target_chain_idx = ch.index
                        break
            for res, code in zip(traj.topology.residues, dssp):
                if res.is_water:
                    continue
                if target_chain_idx is not None and res.chain.index != target_chain_idx:
                    continue
                if res.resSeq not in dssp_by_resseq:
                    dssp_by_resseq[res.resSeq] = str(code)
            ss_codes = np.array(
                [dssp_by_resseq.get(int(rn), "C") for rn in structure.res_numbers],
                dtype=object,
            )
        else:
            prot_codes = [
                str(code)
                for res, code in zip(traj.topology.residues, dssp)
                if not res.is_water
            ]
            ss_codes = np.array(prot_codes, dtype=object)
        ss_mask = np.isin(ss_codes, ["H", "E", "G"]).astype(np.int32)

    if n_res_expected is not None and len(ss_mask) != n_res_expected:
        raise ValueError(
            f"Secondary structure length ({len(ss_mask)}) does not match "
            f"structure residue count ({n_res_expected})."
        )
    return ss_mask, ss_codes


def recommend_block_size(n_res: int) -> int:
    """Return the Gopi et al. (2019) heuristic block size for a protein of length ``n_res``."""
    if n_res <= 300:
        return max(1, int(np.ceil(n_res / 100.0)))
    if n_res < 600:
        return 5
    return 6


def build_blocks(
    n_res: int,
    ss_mask: np.ndarray,
    block_size: int = 1,
) -> np.ndarray:
    """Partition residues into secondary-structure-respecting blocks.

    Direct port of ``cmapCalcElecBlock.m`` (Gopi et al., 2019).
    When ``block_size <= 1``, each residue forms its own block.
    """
    if block_size <= 1:
        return np.arange(n_res, dtype=np.int32)

    h = np.asarray(ss_mask, dtype=np.int32)
    padded_prev = np.concatenate(([0], h))
    padded_curr = np.concatenate((h, [0]))
    hbeg = np.where((padded_prev == 0) & (padded_curr == 1))[0]
    hend = np.where((padded_prev == 1) & (padded_curr == 0))[0]

    boundaries = [0]
    for b, e in zip(hbeg, hend):
        boundaries.append(int(b))
        boundaries.append(int(e))
    boundaries.append(n_res)

    block_ids = np.zeros(n_res, dtype=np.int32)
    k = 0
    block_id = -1
    flag = False

    for seg_idx in range(1, len(boundaries)):
        seg_len = boundaries[seg_idx] - boundaries[seg_idx - 1]
        n_full = seg_len // block_size
        rem = seg_len % block_size

        for _ in range(n_full):
            block_id += 1
            block_ids[k : k + block_size] = block_id
            k += block_size
            flag = True

        if rem == 1:
            if not flag:
                block_id += 1
            block_ids[k] = block_id
            k += 1
        elif rem > 1:
            block_id += 1
            block_ids[k : k + rem] = block_id
            k += rem

    return block_ids


def compute_contact_map(
    structure: ProteinStructure,
    ss_mask: np.ndarray,
    vdw_cutoff: float = 5.0,
    elec_cutoff: float = 1000.0,
    dielectric: float = 29.0,
    block_size: int | str = 1,
    ss_codes: Optional[np.ndarray] = None,
) -> ContactMap:
    """Compute residue- and block-level heavy-atom contact and electrostatic maps.

    Parameters
    ----------
    structure : ProteinStructure
        Parsed heavy-atom protein structure.
    ss_mask : np.ndarray
        Binary secondary-structure mask of shape ``(n_res,)``.
    vdw_cutoff : float, default=5.0
        Heavy-atom distance cutoff in Angstroms for van der Waals contacts.
    elec_cutoff : float, default=1000.0
        Distance cutoff in Angstroms for electrostatic pairs.
    dielectric : float, default=29.0
        Effective dielectric constant (29 for water-soluble proteins,
        4 for membrane proteins).
    block_size : int or "auto", default=1
        Target number of residues per block. Pass ``1`` for single-residue
        resolution or ``"auto"`` to use ``recommend_block_size(n_res)``.
    ss_codes : np.ndarray, optional
        1-character secondary-structure codes per residue.
    """
    coords = structure.coords
    res_idx = structure.res_indices
    charges = structure.charges
    n_res = structure.n_res

    if isinstance(block_size, str):
        if block_size.lower() == "auto":
            resolved_block_size = recommend_block_size(n_res)
        else:
            raise ValueError(f"Unsupported block_size string: {block_size!r}")
    else:
        resolved_block_size = int(block_size)

    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dists = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))

    ri = res_idx[:, np.newaxis]
    rj = res_idx[np.newaxis, :]
    valid_res = rj > ri

    uncharged_pair = (charges[:, np.newaxis] == 0.0) | (charges[np.newaxis, :] == 0.0)
    sr_mask = valid_res & uncharged_pair & (dists <= vdw_cutoff)
    ai, aj = np.where(sr_mask)

    sr_contacts = np.zeros((n_res, n_res), dtype=np.float64)
    np.add.at(sr_contacts, (res_idx[ai], res_idx[aj]), 1.0)

    charged_pair = (charges[:, np.newaxis] != 0.0) & (charges[np.newaxis, :] != 0.0)
    el_mask = valid_res & charged_pair & (dists <= elec_cutoff)
    ei, ej = np.where(el_mask)

    if len(ei) > 0:
        r_e = dists[ei, ej]
        q_prod = charges[ei] * charges[ej]
        int_ene = COULOMB_KJ_A * q_prod / (dielectric * r_e)
        elec_pairs = np.column_stack(
            [
                res_idx[ei].astype(np.float64),
                res_idx[ej].astype(np.float64),
                r_e,
                np.abs(res_idx[ej] - res_idx[ei]).astype(np.float64),
                int_ene,
            ]
        )
    else:
        elec_pairs = np.zeros((0, 5), dtype=np.float64)

    block_ids = build_blocks(n_res, ss_mask, block_size=resolved_block_size)
    n_blocks = int(block_ids[-1]) + 1
    block_sizes = np.bincount(block_ids, minlength=n_blocks).astype(np.int32)

    block_contacts = np.zeros((n_blocks, n_blocks), dtype=np.float64)
    rr_i, rr_j = np.triu_indices(n_res, k=1)
    np.add.at(
        block_contacts,
        (block_ids[rr_i], block_ids[rr_j]),
        sr_contacts[rr_i, rr_j],
    )

    if len(elec_pairs) > 0:
        b_i = block_ids[elec_pairs[:, 0].astype(np.int32)]
        b_j = block_ids[elec_pairs[:, 1].astype(np.int32)]
        block_elec_pairs = np.column_stack(
            [b_i.astype(np.float64), b_j.astype(np.float64), elec_pairs[:, 2:]]
        )
    else:
        block_elec_pairs = np.zeros((0, 5), dtype=np.float64)

    return ContactMap(
        sr_contacts=sr_contacts,
        elec_pairs=elec_pairs,
        block_contacts=block_contacts,
        block_elec_pairs=block_elec_pairs,
        block_ids=block_ids,
        block_sizes=block_sizes,
        block_size=resolved_block_size,
        ss_mask=np.asarray(ss_mask, dtype=np.int32),
        ss_codes=ss_codes,
    )
