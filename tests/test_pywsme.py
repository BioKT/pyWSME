"""Comprehensive unit and regression tests for pyWSME."""

from pathlib import Path

import numpy as np
import pytest

from pywsme import (
    WSMEModel,
    WSMEParameters,
    analyze_landscape,
    build_blocks,
    compute_contact_map,
    compute_secondary_structure,
    detect_ss_elements,
    kramers_log_folding_rate,
    parse_pdb,
    simulate_transition_paths,
)
from pywsme.cli import main as cli_main
from pywsme.structure import ContactMap, ProteinStructure

DATA_DIR = Path(__file__).parent / "data"


def _make_synthetic_system(n_res: int = 8, block_size: int = 1, seed: int = 42):
    """Create a small synthetic protein for brute-force verification."""
    rng = np.random.default_rng(seed)
    res_names = np.array(["ALA"] * n_res, dtype=object)
    res_names[0] = "GLY"
    res_names[-1] = "PRO"
    struct = ProteinStructure(
        atom_names=np.array(["CA"] * n_res, dtype=object),
        res_indices=np.arange(n_res, dtype=np.int32),
        res_numbers=np.arange(1, n_res + 1, dtype=np.int32),
        res_names=res_names,
        sequence="G" + "A" * (n_res - 2) + "P",
        coords=np.zeros((n_res, 3)),
        charges=np.zeros(n_res),
        bfactors=np.full(n_res, 95.0),
    )
    sr = np.triu(rng.integers(0, 6, size=(n_res, n_res)).astype(float), k=1)
    ss_mask = np.ones(n_res, dtype=np.int32)
    ss_mask[0] = 0
    block_ids = build_blocks(n_res, ss_mask, block_size=block_size)
    n_blocks = int(block_ids[-1]) + 1
    block_sizes = np.bincount(block_ids, minlength=n_blocks).astype(np.int32)
    block_contacts = np.zeros((n_blocks, n_blocks), dtype=np.float64)
    rr_i, rr_j = np.triu_indices(n_res, k=1)
    np.add.at(block_contacts, (block_ids[rr_i], block_ids[rr_j]), sr[rr_i, rr_j])

    cmap = ContactMap(
        sr_contacts=sr,
        elec_pairs=np.zeros((0, 5)),
        block_contacts=block_contacts,
        block_elec_pairs=np.zeros((0, 5)),
        block_ids=block_ids,
        block_sizes=block_sizes,
        block_size=block_size,
        ss_mask=ss_mask,
    )
    return struct, cmap


def test_exact_dp_matches_bruteforce_2_to_N():
    """Bruscolini-Pelizzola exact DP must match brute-force 2^N enumeration (1D, 2D, pathway)."""
    n_res = 8
    struct, cmap = _make_synthetic_system(n_res=n_res)
    params = WSMEParameters(temperature=310.0)
    model = WSMEModel(struct, cmap, params=params)

    res = model.solve_exact(compute_pathway=True, compute_2d=True)

    RT = params.gas_constant * params.temperature
    eps = model._effective_energy_matrix(params.temperature, level="residue")
    log_z_res = model.log_z_res

    M = n_res // 2
    z_by_n = np.zeros(n_res + 1)
    z_2d = np.zeros((M + 1, n_res - M + 1))
    p_res = np.zeros(n_res)
    p_path = np.zeros((n_res, n_res + 1))

    for state in range(1 << n_res):
        m = np.array([(state >> k) & 1 for k in range(n_res)], dtype=int)
        n_nat = int(m.sum())
        n_n = int(m[:M].sum())
        n_c = int(m[M:].sum())
        e_tot = 0.0
        for i in range(n_res):
            if m[i] == 0:
                continue
            for j in range(i, n_res):
                if m[j] == 0:
                    break
                e_tot += eps[i, j]
        s_tot = float(np.dot(m, log_z_res))
        w = np.exp(-e_tot / RT + s_tot)
        z_by_n[n_nat] += w
        z_2d[n_n, n_c] += w
        p_res += w * m
        p_path[:, n_nat] += w * m

    z_tot = z_by_n.sum()
    fes_bf = -RT * np.log(z_by_n / z_tot)
    fes_bf -= fes_bf.min()
    fes_2d_bf = -RT * np.log(z_2d / z_tot)
    fes_2d_bf -= fes_2d_bf.min()
    p_res /= z_tot
    p_path /= z_by_n[np.newaxis, :]

    assert np.isclose(res.log_z, np.log(z_tot), rtol=1e-10, atol=1e-10)
    assert np.allclose(res.fes_1d, fes_bf, rtol=1e-8, atol=1e-8)
    assert np.allclose(res.fes_2d, fes_2d_bf, rtol=1e-8, atol=1e-8)
    assert np.allclose(res.residue_prob, p_res, rtol=1e-8, atol=1e-8)
    assert np.allclose(res.folding_pathway, p_path, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("block_size,level", [(1, "residue"), (2, "block")])
def test_truncated_solvers_match_bruteforce(block_size, level):
    """Streaming SSA, DSA, and DSAw/L must match explicit brute-force microstate enumeration."""
    n_res = 8
    struct, cmap = _make_synthetic_system(n_res=n_res, block_size=block_size, seed=99)
    params = WSMEParameters(temperature=310.0)
    model = WSMEModel(struct, cmap, params=params)

    RT = params.gas_constant * params.temperature
    N, log_z_u, unit_res, unit_to_res, _ = model._unit_metadata(level)
    eps = model._effective_energy_matrix(params.temperature, level=level)
    cmat = cmap.block_contacts if level == "block" else cmap.sr_contacts
    log_zvalc = (params.delta_s + params.delta_delta_s) / params.gas_constant

    # Brute-force enumerate all 0-island, 1-island, and 2-island states
    z_ssa = np.zeros(N + 1)
    z_dsa = np.zeros(N + 1)
    z_dsawl = np.zeros(N + 1)
    z_ssa[0] = z_dsa[0] = z_dsawl[0] = 1.0

    # SSA
    for i in range(N):
        for e in range(i, N):
            en = eps[i : e + 1, i : e + 1].sum()
            sn = log_z_u[i : e + 1].sum()
            w = np.exp(-en / RT + sn)
            L = e - i + 1
            z_ssa[L] += w
            z_dsa[L] += w
            z_dsawl[L] += w

    # DSA and DSAw/L
    for i1 in range(N):
        for e1 in range(i1, N - 2):
            en1 = eps[i1 : e1 + 1, i1 : e1 + 1].sum()
            sn1 = log_z_u[i1 : e1 + 1].sum()
            for j1 in range(e1 + 2, N):
                for e2 in range(j1, N):
                    en2 = eps[j1 : e2 + 1, j1 : e2 + 1].sum()
                    sn2 = log_z_u[j1 : e2 + 1].sum()
                    w_d = np.exp(-(en1 + en2) / RT + sn1 + sn2)
                    L = (e1 - i1 + 1) + (e2 - j1 + 1)
                    z_dsa[L] += w_d
                    z_dsawl[L] += w_d

                    if cmat[i1 : e1 + 1, j1 : e2 + 1].sum() > 0:
                        e_int = eps[i1 : e1 + 1, j1 : e2 + 1].sum()
                        loop_res = int(unit_res[e1 + 1 : j1].sum())
                        w_wl = np.exp(
                            -(en1 + en2 + e_int) / RT + sn1 + sn2 + loop_res * log_zvalc
                        )
                        z_dsawl[L] += w_wl

    for method, z_ref in (("ssa", z_ssa), ("dsa", z_dsa), ("dsawl", z_dsawl)):
        res = model.solve(method, level=level, temperature=310.0)
        z_tot = z_ref.sum()
        fes_ref = -RT * np.log(z_ref / z_tot)
        fes_ref -= np.nanmin(fes_ref)
        assert np.isclose(res.log_z, np.log(z_tot), rtol=1e-10, atol=1e-10)
        assert np.allclose(res.fes_1d, fes_ref, rtol=1e-8, atol=1e-8)

    # Monotonic partition-function inequalities
    r_ssa = model.solve("ssa", level=level)
    r_dsa = model.solve("dsa", level=level)
    r_wl = model.solve("dsawl", level=level)
    r_ex = model.solve("exact", level=level)
    assert r_ssa.log_z <= r_dsa.log_z + 1e-12
    assert r_dsa.log_z <= r_ex.log_z + 1e-12
    assert r_dsa.log_z <= r_wl.log_z + 1e-12


def test_ci2_all_solvers_and_calibration():
    """Verify all 4 solvers (residue + block) and calibration on CI2."""
    model = WSMEModel.from_pdb(
        DATA_DIR / "CI2.pdb",
        stride_path=DATA_DIR / "CI2_stride.txt",
        block_size=2,
    )
    assert model.structure.n_res == 65
    assert model.contact_map.n_blocks < 65

    for level in ("residue", "block"):
        for method in ("ssa", "dsa", "dsawl", "exact"):
            res = model.solve(
                method, level=level, temperature=310.0, compute_pathway=True, compute_2d=True
            )
            assert np.isfinite(res.log_z)
            assert res.fes_1d.shape == (res.n_units + 1,)
            assert res.folding_pathway.shape == (65, res.n_units + 1)
            assert np.all((res.residue_prob >= 0.0) & (res.residue_prob <= 1.0))

    t_m, res_tm, met_tm = model.find_melting_temperature(method="exact", level="residue", tol=0.2)
    assert 250.0 < t_m < 500.0
    assert met_tm.is_two_state
    assert np.isclose(met_tm.p_folded, 0.5, atol=0.02)
    ln_kf = kramers_log_folding_rate(res_tm, metrics=met_tm)
    assert np.isfinite(ln_kf)

    eps_cal, _, met_cal = model.calibrate_vdw_energy(
        target_tm=345.0, method="exact", level="residue", tol=1e-4, update_params=False
    )
    assert -0.25 < eps_cal < -0.02
    assert np.isclose(met_cal.p_folded, 0.5, atol=0.02)


def test_ci2_dsawl_microstate_count_matches_naganathan2021():
    """Residue-level SSA+DSA+DSAw/L count for CI2 equals Naganathan et al.
    (2021) J. Mol. Biol. 433:167325, Table 1 (1,372,804, unfolded state
    excluded). Guards the exact integer island-interaction test: a float
    prefix sum of |emap| added 236 spurious DSAw/L states here.
    """
    model = WSMEModel.from_pdb(
        DATA_DIR / "CI2.pdb",
        stride_path=DATA_DIR / "CI2_stride.txt",
        block_size=1,
    )
    res = model.solve("dsawl", level="residue", temperature=310.0)
    st = res.approximation_stats
    assert st["n_states_total"] - st["n_states_unfolded"] == 1_372_804


def test_fynsh3_and_adenylate_kinase():
    """Verify FynSH3 (1NYF) and Adenylate Kinase (4AKE, 214 aa) solve cleanly."""
    m_sh3 = WSMEModel.from_pdb(DATA_DIR / "1NYF.pdb", block_size=2)
    assert m_sh3.structure.n_res >= 55
    res_sh3 = m_sh3.solve("dsawl", level="residue", temperature=310.0)
    assert np.isfinite(res_sh3.log_z)

    m_adk = WSMEModel.from_pdb(DATA_DIR / "4AKE.pdb", chain="A", block_size="auto")
    assert m_adk.structure.n_res == 214
    assert m_adk.contact_map.block_size == 3
    res_adk_ex = m_adk.solve("exact", level="residue", temperature=310.0, compute_pathway=False, compute_2d=False)
    res_adk_blk = m_adk.solve("dsawl", level="block", temperature=310.0, compute_pathway=False, compute_2d=False)
    assert np.isfinite(res_adk_ex.log_z)
    assert np.isfinite(res_adk_blk.log_z)


def test_thermal_denaturation_and_kinetics_and_cli(tmp_path):
    """Verify thermal_denaturation, Gillespie KMC, and CLI."""
    struct, cmap = _make_synthetic_system(n_res=10, block_size=1, seed=7)
    cmap.ss_mask[:] = np.array([0, 1, 1, 1, 1, 0, 1, 1, 1, 1], dtype=np.int32)
    elems = detect_ss_elements(cmap.ss_mask, min_length=4)
    assert len(elems) == 2

    model = WSMEModel(struct, cmap)
    melt = model.thermal_denaturation([280.0, 310.0, 340.0, 370.0], method="exact", level="residue")
    assert melt["heat_capacity"].shape == (4,)

    tp = simulate_transition_paths(
        model,
        level="residue",
        temperature=310.0,
        n_paths=10,
        max_steps=50_000,
        rc_unfolded=1,
        rc_folded=8,
        elements=elems,
        seed=123,
    )
    assert tp.n_paths > 0
    assert np.isclose(sum(tp.mechanism_fractions.values()), 1.0, atol=1e-8)

    out_json = tmp_path / "ci2.json"
    out_csv = tmp_path / "ci2.csv"
    rc = cli_main(
        [
            "run",
            str(DATA_DIR / "CI2.pdb"),
            "--stride",
            str(DATA_DIR / "CI2_stride.txt"),
            "--method",
            "exact",
            "--level",
            "residue",
            "--out-json",
            str(out_json),
            "--out-csv",
            str(out_csv),
        ]
    )
    assert rc == 0
    assert out_json.exists() and out_csv.exists()


@pytest.mark.parametrize("block_size,level,include_unfolded", [
    (1, "residue", True),
    (1, "residue", False),
    (2, "block", True),
    (2, "block", False),
])
def test_coupling_matches_bruteforce(block_size, level, include_unfolded):
    """Streaming 2D-diff coupling matrices must match explicit microstate enumeration."""
    n_res = 8
    struct, cmap = _make_synthetic_system(n_res=n_res, block_size=block_size, seed=11)
    params = WSMEParameters(temperature=310.0)
    model = WSMEModel(struct, cmap, params=params)
    res = model.solve(
        "dsawl",
        level=level,
        temperature=310.0,
        include_unfolded=include_unfolded,
        compute_coupling=True,
    )
    assert res.coupling is not None
    c = res.coupling

    RT = params.gas_constant * params.temperature
    N, log_z_u, unit_res, unit_to_res, _ = model._unit_metadata(level)
    eps = model._effective_energy_matrix(params.temperature, level=level)
    cm = cmap.block_contacts if level == "block" else cmap.sr_contacts
    log_zvalc = (params.delta_s + params.delta_delta_s) / params.gas_constant

    states = []
    weights = []
    if include_unfolded:
        states.append(np.zeros(N, dtype=int))
        weights.append(1.0)
    for i in range(N):
        for e in range(i, N):
            m = np.zeros(N, dtype=int)
            m[i : e + 1] = 1
            E = eps[i : e + 1, i : e + 1].sum()
            S = log_z_u[i : e + 1].sum()
            states.append(m)
            weights.append(np.exp(-E / RT + S))
    for i1 in range(N):
        for e1 in range(i1, N - 2):
            for j1 in range(e1 + 2, N):
                for e2 in range(j1, N):
                    m = np.zeros(N, dtype=int)
                    m[i1 : e1 + 1] = 1
                    m[j1 : e2 + 1] = 1
                    E1 = eps[i1 : e1 + 1, i1 : e1 + 1].sum()
                    E2 = eps[j1 : e2 + 1, j1 : e2 + 1].sum()
                    S = log_z_u[i1 : e1 + 1].sum() + log_z_u[j1 : e2 + 1].sum()
                    states.append(m)
                    weights.append(np.exp(-(E1 + E2) / RT + S))
                    if cm[i1 : e1 + 1, j1 : e2 + 1].sum() != 0.0:
                        E_inter = eps[i1 : e1 + 1, j1 : e2 + 1].sum()
                        loop_res = int(unit_res[e1 + 1 : j1].sum())
                        states.append(m)
                        weights.append(
                            np.exp(-(E1 + E2 + E_inter) / RT + S + loop_res * log_zvalc)
                        )

    M = np.array(states, dtype=float)
    w = np.array(weights, dtype=float)
    w /= w.sum()

    p11_bf = (M * w[:, None]).T @ M
    p_f = M.T @ w
    p10_bf = p_f[:, None] - p11_bf
    p01_bf = p_f[None, :] - p11_bf
    p00_bf = 1.0 - p_f[:, None] - p_f[None, :] + p11_bf

    with np.errstate(divide="ignore", invalid="ignore"):
        chi_p = RT * np.log(p11_bf / p01_bf)
        chi_m = RT * np.log(p10_bf / p00_bf)
        dgc_bf = RT * np.log((p00_bf * p11_bf) / (p10_bf * p01_bf))
    dgp_bf = 0.5 * (chi_p + chi_p.T)
    dgm_bf = 0.5 * (chi_m + chi_m.T)
    for mat in (dgp_bf, dgm_bf, dgc_bf):
        np.fill_diagonal(mat, np.nan)
        mat[~np.isfinite(mat)] = np.nan

    assert np.allclose(c.p11, p11_bf, rtol=1e-10, atol=1e-12)
    assert np.allclose(c.dg_plus, dgp_bf, rtol=1e-8, atol=1e-8, equal_nan=True)
    assert np.allclose(c.dg_minus, dgm_bf, rtol=1e-8, atol=1e-8, equal_nan=True)
    assert np.allclose(c.dg_eff, dgc_bf, rtol=1e-8, atol=1e-8, equal_nan=True)
    assert np.isclose(c.mean_dg_plus, np.nanmean(dgp_bf), rtol=1e-8)
    assert c.residue_dg_plus.shape == (n_res,)
    assert np.allclose(c.residue_dg_plus, np.nanmean(dgp_bf, axis=1)[unit_to_res], equal_nan=True)


def test_ci2_coupling_free_energy():
    """CI2 coupling free energies at 310 K must be finite and symmetric."""
    model = WSMEModel.from_pdb(
        DATA_DIR / "CI2.pdb",
        stride_path=DATA_DIR / "CI2_stride.txt",
        block_size=2,
    )
    res = model.solve("dsawl", level="block", temperature=310.0, compute_coupling=True)
    c = res.coupling
    assert c is not None
    assert c.dg_plus.shape == (res.n_units, res.n_units)
    assert c.residue_dg_plus.shape == (65,)
    assert np.allclose(c.dg_plus, c.dg_plus.T, equal_nan=True)
    assert np.isfinite(c.mean_dg_plus)
    assert np.isfinite(c.mean_dg_eff)


def test_entropy_modes_flavored_vs_uniform(tmp_path):
    """Verify flavored (Pro/Gly/SS-dependent) and uniform (fixed) entropic schemes."""
    n_res = 8
    struct, cmap = _make_synthetic_system(n_res=n_res, block_size=1, seed=21)
    # Residue 0 = GLY (ss_mask=0), residues 1..6 = ALA (ss_mask=1), residue 7 = PRO (ss_mask=1)
    cmap.ss_mask[3] = 0  # Make residue 3 a non-H/E/G coil ALA

    p_flav = WSMEParameters(temperature=310.0, entropy_mode="flavored")
    m_flav = WSMEModel(struct, cmap, params=p_flav)
    log_std = p_flav.delta_s / p_flav.gas_constant
    log_coil = (p_flav.delta_s + p_flav.delta_delta_s) / p_flav.gas_constant

    assert np.isclose(m_flav.log_z_res[0], log_coil)   # GLY
    assert np.isclose(m_flav.log_z_res[1], log_std)    # structured ALA
    assert np.isclose(m_flav.log_z_res[3], log_coil)   # coil ALA
    assert np.isclose(m_flav.log_z_res[-1], 0.0)       # PRO
    assert np.isclose(p_flav.loop_entropy_log_weight(), log_coil)

    p_uni = WSMEParameters(temperature=310.0, entropy_mode="uniform")
    m_uni = WSMEModel(struct, cmap, params=p_uni)
    assert np.allclose(m_uni.log_z_res, log_std)
    assert np.isclose(p_uni.loop_entropy_log_weight(), log_std)

    # Brute-force verification of uniform DSAw/L loop closure
    res_uni_wl = m_uni.solve("dsawl", level="residue", temperature=310.0)
    res_flav_wl = m_flav.solve("dsawl", level="residue", temperature=310.0)
    assert np.isfinite(res_uni_wl.log_z)
    assert not np.isclose(res_uni_wl.log_z, res_flav_wl.log_z)

    # Switching mode via update_entropies() updates cached weights consistently
    m_flav.params.entropy_mode = "uniform"
    m_flav.update_entropies()
    assert np.allclose(m_flav.log_z_res, m_uni.log_z_res)
    assert np.isclose(
        m_flav.solve("exact", level="residue", temperature=310.0).log_z,
        m_uni.solve("exact", level="residue", temperature=310.0).log_z,
    )

    with pytest.raises(ValueError, match="entropy_mode"):
        WSMEParameters(entropy_mode="invalid")

    # CLI --entropy-mode uniform
    out_json = tmp_path / "ci2_uniform.json"
    rc = cli_main(
        [
            "run",
            str(DATA_DIR / "CI2.pdb"),
            "--stride",
            str(DATA_DIR / "CI2_stride.txt"),
            "--method",
            "exact",
            "--level",
            "residue",
            "--entropy-mode",
            "uniform",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert '"entropy_mode": "uniform"' in out_json.read_text()


def test_heat_capacity_values_and_degenerate_grids():
    """C_p(T) matches a fine finite-difference reference; degenerate grids warn."""
    struct, cmap = _make_synthetic_system(n_res=10, block_size=1, seed=7)
    model = WSMEModel(struct, cmap)
    R = model.params.gas_constant

    temps = np.linspace(280.0, 380.0, 51)
    melt = model.thermal_denaturation(temps, method="exact", level="residue")

    # Reference: central second difference of R*T*ln Z with h = 0.01 K
    h = 0.01
    for T in temps[5:-5:5]:
        f = [
            R * t * model.solve(
                method="exact", level="residue", temperature=t,
                compute_pathway=False, compute_2d=False,
            ).log_z
            for t in (T - h, T, T + h)
        ]
        ref = T * (f[0] - 2.0 * f[1] + f[2]) / h**2
        got = melt["heat_capacity"][np.argmin(np.abs(temps - T))]
        assert got == pytest.approx(ref, rel=2e-2, abs=1e-3)

    with pytest.warns(RuntimeWarning, match=">= 4"):
        out = model.thermal_denaturation([300.0, 320.0, 340.0], method="exact")
    assert np.all(np.isnan(out["heat_capacity"]))

    with pytest.warns(RuntimeWarning, match="distinct"):
        out = model.thermal_denaturation(
            [300.0, 320.0, 320.0, 340.0], method="exact"
        )
    assert np.all(np.isnan(out["heat_capacity"]))


def test_fit_dsc_cp_recovers_synthetic_parameters():
    """fit_dsc_cp recovers (vdw_energy, delta_s) from model-generated Cp + baseline."""
    from scipy.interpolate import CubicSpline

    from pywsme import WSMEModel, fit_dsc_cp

    true_vdw, true_ds = -0.112, -0.0190
    gen = WSMEModel.from_pdb(DATA_DIR / "1YRF.pdb", pH=5.0, block_size=2)
    gen.params.vdw_energy, gen.params.delta_s = true_vdw, true_ds
    gen.update_entropies()
    t_dense = np.linspace(270.0, 420.0, 151)
    log_z = np.array(
        [gen.solve("dsawl", level="block", temperature=t, compute_pathway=False).log_z for t in t_dense]
    )
    cp_dense = t_dense * CubicSpline(t_dense, gen.params.gas_constant * t_dense * log_z)(t_dense, 2)
    t_exp = np.linspace(300.0, 390.0, 31)
    cp_exp = np.interp(t_exp, t_dense, cp_dense) + 0.5 + 0.004 * (t_exp - 300.0)

    fit_model = WSMEModel.from_pdb(DATA_DIR / "1YRF.pdb", pH=5.0, block_size=2)
    fit = fit_dsc_cp(fit_model, t_exp, cp_exp, cp_err_kj=np.full_like(t_exp, 0.05), n_grid=41)
    assert fit["n_params"] == 6 and fit["n_points"] == 31
    assert fit["r2"] > 0.999
    assert abs(fit["vdw_J_mol"] - 1000 * true_vdw) < 2.0
    assert abs(fit["ds_J_mol_K"] - 1000 * true_ds) < 0.4
    with pytest.raises(ValueError):
        fit_dsc_cp(fit_model, t_exp, cp_exp, baseline_mode="cubic")


def test_native_contact_fraction_q_and_q_boundaries():
    """Q from island/loop state matches a direct count; Q-defined TPs run."""
    from pywsme.kinetics import _build_prefix_2d, _state_q_fast

    model = WSMEModel.from_pdb(DATA_DIR / "1YRF.pdb", pH=5.0, block_size=2)
    cmap = np.asarray(model.contact_map.block_contacts)
    n = cmap.shape[0]
    pc = _build_prefix_2d(cmap).tolist()
    inv_tot = 1.0 / cmap.sum()
    assert np.isclose(_state_q_fast([(0, n - 1)], False, pc, inv_tot), 1.0)
    assert _state_q_fast([], False, pc, inv_tot) == 0.0

    rng = np.random.default_rng(0)
    for _ in range(50):
        a1, b1, a2, b2 = np.sort(rng.choice(n, 4, replace=False))
        for closed in (False, True):
            formed = np.zeros((n, n), dtype=bool)
            for a, b in ((a1, b1), (a2, b2)):
                formed[a : b + 1, a : b + 1] = True
            if closed:
                formed[a1 : b1 + 1, a2 : b2 + 1] = True
            ref = cmap[formed].sum() * inv_tot
            got = _state_q_fast([(a1, b1), (a2, b2)], closed, pc, inv_tot)
            assert np.isclose(got, ref)

    tp = model.simulate_transition_paths(
        level="block", temperature=341.0, n_paths=5, max_steps=2_000_000,
        q_unfolded=0.09, q_folded=0.89, seed=1,
    )
    assert tp.n_paths == 5
    assert tp.q_unfolded == 0.09 and tp.q_folded == 0.89
    assert tp.rc_unfolded is None
    assert np.all((tp.traj_q >= 0.0) & (tp.traj_q <= 1.0 + 1e-12))
    with pytest.raises(ValueError):
        model.simulate_transition_paths(
            level="block", n_paths=1, q_unfolded=0.09, q_folded=0.89, rc_folded=14
        )


def _dg_uf_half_reference(res, RT):
    """Independent -RT ln(P_F/P_U) with the dividing surface at n = N/2."""
    fes = np.asarray(res.fes_1d)
    rc = np.asarray(res.rc, dtype=float)
    w = np.exp(-(fes - np.nanmin(fes)) / RT)
    half = 0.5 * rc[-1]
    p_u = w[rc < half].sum() + 0.5 * w[rc == half].sum()
    p_f = w[rc > half].sum() + 0.5 * w[rc == half].sum()
    return -RT * np.log(p_f / p_u)


@pytest.mark.parametrize(
    "pdb, kwargs, target, expect_barrier",
    [
        ("1YRF.pdb", {"pH": 5.0}, 20.0, False),  # no barrier at 298 K
        ("CI2.pdb", {}, 8.0, True),  # two-state
    ],
)
def test_calibrate_to_stability_fixed_dividing_surface(pdb, kwargs, target, expect_barrier):
    """Calibrated and reported dG_u use the same n = N/2 surface, with or without a barrier."""
    model = WSMEModel.from_pdb(DATA_DIR / pdb, block_size=2, **kwargs)
    eps, res, met = model.calibrate_to_stability(
        target, temperature=298.15, method="dsawl", level="block", update_params=False
    )
    assert met.is_two_state is expect_barrier
    assert abs(-met.delta_g_uf_kj - target) < 0.1
    assert met.dividing_rc == 0.5 * res.rc[-1]
    RT = model.params.gas_constant * 298.15
    assert np.isclose(met.delta_g_uf_kj, _dg_uf_half_reference(res, RT), atol=1e-6)
    # update_params=False leaves the model untouched
    assert model.params.vdw_energy != eps


def test_dividing_rc_options():
    model = WSMEModel.from_pdb(DATA_DIR / "CI2.pdb", block_size=2)
    res = model.solve("exact", level="block", temperature=330.0)
    n_max = res.rc[-1]
    assert res.analyze().dividing_rc == 0.5 * n_max
    assert res.analyze(dividing_rc=10).dividing_rc == 10.0
    assert np.isclose(res.analyze(dividing_rc=0.25).dividing_rc, 0.25 * n_max)
    # a lower surface counts more states as folded
    assert res.analyze(dividing_rc=0.25).delta_g_uf_kj < res.analyze(dividing_rc=0.75).delta_g_uf_kj
    for bad in ("mid", 1.5, True):
        with pytest.raises(ValueError):
            res.analyze(dividing_rc=bad)


def test_complete_structure_and_from_pdb(tmp_path):
    """complete_structure rebuilds a deleted internal residue and integrates with from_pdb."""
    pytest.importorskip("pdbfixer")
    from pywsme import complete_structure

    # Build a synthetic PDB with SEQRES and one missing internal residue (res 40)
    ci2_lines = (DATA_DIR / "CI2.pdb").read_text().splitlines()
    # Extract chain-I residue 3-letter names in order for SEQRES
    seen = {}
    for line in ci2_lines:
        if line.startswith("ATOM"):
            rnum = int(line[22:26])
            if rnum not in seen:
                seen[rnum] = line[17:20].strip()
    ordered = [seen[k] for k in sorted(seen)]
    seqres_lines = []
    for idx in range(0, len(ordered), 13):
        chunk = " ".join(ordered[idx : idx + 13])
        seqres_lines.append(f"SEQRES {idx // 13 + 1:3d} I {len(ordered):4d}  {chunk}")
    atom_lines = [
        line for line in ci2_lines
        if not (line.startswith("ATOM") and int(line[22:26]) == 40)
    ]
    gapped_pdb = tmp_path / "ci2_gap.pdb"
    gapped_pdb.write_text("\n".join(seqres_lines + atom_lines) + "\n")

    # Without completion, residue 40 is absent (64 residues)
    s_gap = WSMEModel.from_pdb(gapped_pdb, chain="I", block_size=2)
    assert s_gap.structure.n_res == 64

    # complete_structure restores all 65 residues
    fixed = complete_structure(gapped_pdb, chain="I", output_path=tmp_path / "ci2_fixed.pdb")
    assert fixed.exists()
    m_fixed = WSMEModel.from_pdb(gapped_pdb, chain="I", block_size=2, complete_missing=True)
    assert m_fixed.structure.n_res == 65
