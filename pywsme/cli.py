"""
Command-line interface for pyWSME.

Examples
--------
Run a single WSME calculation::

    pywsme run protein.pdb --method exact --level residue --temperature 310

Compare all solvers (SSA, DSA, DSAw/L, Exact) on a protein::

    pywsme compare protein.pdb --block-size auto --out-dir results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .model import (
    VALID_ENTROPY_MODES,
    VALID_LEVELS,
    VALID_METHODS,
    WSMEModel,
    WSMEParameters,
    analyze_landscape,
    kramers_log_folding_rate,
)
from .plotting import plot_fes_comparison


def _parse_block_size(value: str) -> int | str:
    if value.lower() == "auto":
        return "auto"
    return int(value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pywsme",
        description="Python implementation of the Wako-Saito-Munoz-Eaton (WSME) folding model.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    p_run = sub.add_parser("run", help="Run a single WSME folding landscape calculation.")
    p_run.add_argument("structure", help="Input PDB or mmCIF structure file.")
    p_run.add_argument("--chain", default=None, help="Chain ID to extract.")
    p_run.add_argument("--stride", default=None, help="Optional STRIDE output file.")
    p_run.add_argument(
        "--method",
        choices=VALID_METHODS,
        default="dsawl",
        help="WSME solver approximation (default: dsawl).",
    )
    p_run.add_argument(
        "--level",
        choices=VALID_LEVELS,
        default="residue",
        help="Resolution: single-residue (non-block) or block (default: residue).",
    )
    p_run.add_argument(
        "--block-size",
        default="1",
        help="Target block size (integer or 'auto', default: 1).",
    )
    p_run.add_argument("--temperature", type=float, default=310.0, help="Temperature (K).")
    p_run.add_argument("--vdw-energy", type=float, default=-0.098, help="vdW contact energy (kJ/mol).")
    p_run.add_argument("--ph", type=float, default=7.0, help="Solution pH (default: 7.0).")
    p_run.add_argument(
        "--ionic-strength", type=float, default=0.1, help="Ionic strength in M (default: 0.1)."
    )
    p_run.add_argument(
        "--entropy-mode",
        choices=VALID_ENTROPY_MODES,
        default="flavored",
        help="Residue entropic cost scheme: 'flavored' (Pro/Gly/SS-dependent) or 'uniform' (default: flavored).",
    )
    p_run.add_argument(
        "--find-tm",
        action="store_true",
        help="Tune temperature to the folding midpoint Tm before reporting.",
    )
    p_run.add_argument("--out-json", default=None, help="Optional path to save summary JSON.")
    p_run.add_argument("--out-csv", default=None, help="Optional path to save 1D FES CSV.")

    # --- compare ---
    p_cmp = sub.add_parser(
        "compare",
        help="Compare SSA, DSA, DSAw/L, and Exact 2^N solvers (non-block and/or block).",
    )
    p_cmp.add_argument("structure", help="Input PDB or mmCIF structure file.")
    p_cmp.add_argument("--chain", default=None, help="Chain ID to extract.")
    p_cmp.add_argument("--stride", default=None, help="Optional STRIDE output file.")
    p_cmp.add_argument(
        "--block-size",
        default="auto",
        help="Block size for block-WSME comparison (integer or 'auto', default: auto).",
    )
    p_cmp.add_argument("--temperature", type=float, default=310.0, help="Temperature (K).")
    p_cmp.add_argument("--vdw-energy", type=float, default=-0.098, help="vdW contact energy (kJ/mol).")
    p_cmp.add_argument(
        "--entropy-mode",
        choices=VALID_ENTROPY_MODES,
        default="flavored",
        help="Residue entropic cost scheme: 'flavored' or 'uniform' (default: flavored).",
    )
    p_cmp.add_argument("--out-dir", default=None, help="Directory to write comparison plots & JSON.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        params = WSMEParameters(
            vdw_energy=args.vdw_energy,
            temperature=args.temperature,
            ionic_strength=args.ionic_strength,
            entropy_mode=args.entropy_mode,
        )
        bsize = _parse_block_size(args.block_size)
        if args.level == "block" and bsize == 1:
            bsize = "auto"
        model = WSMEModel.from_pdb(
            args.structure,
            chain=args.chain,
            stride_path=args.stride,
            pH=args.ph,
            block_size=bsize,
            params=params,
        )
        if args.find_tm:
            t_m, res, met = model.find_melting_temperature(
                method=args.method, level=args.level
            )
            T_used = t_m
        else:
            res = model.solve(
                method=args.method,
                level=args.level,
                temperature=args.temperature,
                compute_pathway=False,
                compute_2d=False,
            )
            met = analyze_landscape(res, gas_constant=params.gas_constant)
            T_used = args.temperature

        ln_kf = kramers_log_folding_rate(res, metrics=met, gas_constant=params.gas_constant)
        summary = {
            "structure": str(args.structure),
            "n_res": model.structure.n_res,
            "n_units": res.n_units,
            "method": res.method,
            "level": res.level,
            "entropy_mode": params.entropy_mode,
            "block_size": res.block_size,
            "temperature_K": round(T_used, 3),
            "log_z": round(res.log_z, 6),
            "is_two_state": met.is_two_state,
            "barrier_kj": round(met.barrier_kj, 4),
            "barrier_kt": round(met.barrier_kt, 4),
            "delta_g_uf_kj": round(met.delta_g_uf_kj, 4),
            "p_folded": round(met.p_folded, 4),
            "mean_nativeness": round(met.mean_nativeness, 4),
            "kramers_ln_kf": round(ln_kf, 4),
            "wall_time_s": round(res.wall_time_s, 4),
        }
        print(json.dumps(summary, indent=2))

        if args.out_json:
            Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
        if args.out_csv:
            arr = np.column_stack([res.rc, res.rc_fraction, res.fes_1d])
            np.savetxt(
                args.out_csv,
                arr,
                delimiter=",",
                header="rc,rc_fraction,fes_kj_mol",
                comments="",
            )
        return 0

    if args.command == "compare":
        params = WSMEParameters(
            vdw_energy=args.vdw_energy,
            temperature=args.temperature,
            entropy_mode=args.entropy_mode,
        )
        model = WSMEModel.from_pdb(
            args.structure,
            chain=args.chain,
            stride_path=args.stride,
            block_size=_parse_block_size(args.block_size),
            params=params,
        )
        rows = []
        results_res = {}
        results_blk = {}
        for level in ("residue", "block"):
            for method in VALID_METHODS:
                res = model.solve(
                    method=method,
                    level=level,
                    temperature=args.temperature,
                    compute_pathway=False,
                    compute_2d=False,
                )
                met = analyze_landscape(res, gas_constant=params.gas_constant)
                ln_kf = kramers_log_folding_rate(
                    res, metrics=met, gas_constant=params.gas_constant
                )
                if level == "residue":
                    results_res[method] = res
                else:
                    results_blk[method] = res
                rows.append(
                    {
                        "level": level,
                        "method": method,
                        "n_units": res.n_units,
                        "block_size": res.block_size,
                        "barrier_kj": round(met.barrier_kj, 3),
                        "barrier_kt": round(met.barrier_kt, 3),
                        "delta_g_uf_kj": round(met.delta_g_uf_kj, 3),
                        "kramers_ln_kf": round(ln_kf, 3),
                        "wall_time_s": round(res.wall_time_s, 4),
                    }
                )

        print(json.dumps(rows, indent=2))
        if args.out_dir:
            out = Path(args.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n")
            plot_fes_comparison(
                results_res,
                title=f"{Path(args.structure).stem} — Residue-level (N={model.structure.n_res})",
                out_prefix=out / "fes_residue",
            )
            plot_fes_comparison(
                results_blk,
                title=(
                    f"{Path(args.structure).stem} — Block-level "
                    f"(L={model.contact_map.block_size}, N_b={model.contact_map.n_blocks})"
                ),
                out_prefix=out / "fes_block",
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
