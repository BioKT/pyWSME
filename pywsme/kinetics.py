"""
Continuous-time Gillespie kinetic Monte Carlo (KMC) transition-path sampling
and secondary-structure element detection for the WSME model.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from typing import Dict, List, Optional, Tuple

import numpy as np

from .model import WSMEModel, _build_prefix_2d, _rect_sum, analyze_landscape


@dataclass(frozen=True)
class SecondaryStructureElement:
    """Contiguous secondary-structure element (helix or strand)."""

    index: int
    start: int
    end: int
    ss_type: str

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class TransitionPathResult:
    """Results from Gillespie transition-path sampling on the WSME landscape.

    Attributes
    ----------
    temperature : float
        Simulation temperature in Kelvin.
    n_paths : int
        Number of folding transition paths collected.
    rc_unfolded : int
        Unfolded-state reaction coordinate boundary :math:`n_U`.
    rc_folded : int
        Folded-state reaction coordinate boundary :math:`n_F`.
    tp_times : np.ndarray
        Transition-path durations :math:`t_{\\mathrm{TP}}`.
    elements : list of SecondaryStructureElement
        Secondary-structure elements tracked for formation order.
    mechanism_counts : dict of str to int
        Transition-path counts per secondary-structure formation order.
    mechanism_fractions : dict of str to float
        Normalized fraction of transition paths per formation order.
    rescaled_time : np.ndarray
        Bin centers along rescaled transition-path time in ``[0, 1]``.
    tp_profile : np.ndarray
        Average residue native probability along rescaled transition-path
        time, shape ``(n_res, n_bins)``.
    pre_tp_profile : np.ndarray
        Unfolded-basin residue native probability baseline, shape ``(n_res,)``.
    time_unit : str
        Time unit label (``"a.u. (1/k0)"`` or ``"us"``).
    n_units : int
        Total number of folding units (residues or blocks).
    q_unfolded, q_folded : float or None
        Boundaries on the fraction of native contacts :math:`Q` when the
        transition paths were defined on :math:`Q` (``None`` when defined on
        :math:`n`; ``rc_unfolded``/``rc_folded`` are then ``None``).
    traj_q : np.ndarray or None
        :math:`Q(t)` along the stored trajectory.
    """

    temperature: float
    n_paths: int
    rc_unfolded: Optional[int]
    rc_folded: Optional[int]
    tp_times: np.ndarray
    elements: List[SecondaryStructureElement]
    mechanism_counts: Dict[str, int]
    mechanism_fractions: Dict[str, float]
    rescaled_time: np.ndarray
    tp_profile: np.ndarray
    pre_tp_profile: np.ndarray
    time_unit: str
    n_units: int = 1
    traj_time: Optional[np.ndarray] = None
    traj_rc: Optional[np.ndarray] = None
    q_unfolded: Optional[float] = None
    q_folded: Optional[float] = None
    traj_q: Optional[np.ndarray] = None

    def plot_summary(self, **kwargs):
        """Plot the 3-panel transition-path summary figure.

        Returns
        -------
        matplotlib.figure.Figure
            Generated 3-panel figure.
        """
        from .plotting import plot_transition_paths

        return plot_transition_paths(self, **kwargs)


def detect_ss_elements(
    ss_mask: np.ndarray,
    ss_codes: Optional[np.ndarray] = None,
    min_length: int = 4,
) -> List[SecondaryStructureElement]:
    """Identify contiguous secondary-structure elements from ``ss_mask``."""
    mask = np.asarray(ss_mask, dtype=np.int32)
    n = len(mask)
    elements: List[SecondaryStructureElement] = []
    idx = 0
    elem_num = 0
    while idx < n:
        if mask[idx] == 1:
            start = idx
            while idx < n and mask[idx] == 1:
                idx += 1
            end = idx - 1
            if end - start + 1 >= min_length:
                elem_num += 1
                if ss_codes is not None:
                    seg = list(ss_codes[start : end + 1])
                    ss_type = Counter(seg).most_common(1)[0][0]
                else:
                    ss_type = "H"
                elements.append(
                    SecondaryStructureElement(
                        index=elem_num, start=start, end=end, ss_type=str(ss_type)
                    )
                )
        else:
            idx += 1
    return elements


def _extract_islands(state: np.ndarray) -> List[Tuple[int, int]]:
    islands: List[Tuple[int, int]] = []
    n = len(state)
    i = 0
    while i < n:
        if state[i] == 1:
            start = i
            while i < n and state[i] == 1:
                i += 1
            islands.append((start, i - 1))
        else:
            i += 1
    return islands


def _flip_islands_fast(
    islands: List[Tuple[int, int]], pos: int, old_val: int
) -> Optional[List[Tuple[int, int]]]:
    """Update the list of <=2 native islands in O(1) when flipping ``pos``.

    Returns ``None`` if the flip would create 3 islands (illegal in SSA+DSA).
    """
    n_isl = len(islands)
    if old_val == 0:
        # 0 -> 1: extend, merge, or create a new island
        if n_isl == 0:
            return [(pos, pos)]
        if n_isl == 1:
            a, b = islands[0]
            if pos == a - 1:
                return [(pos, b)]
            if pos == b + 1:
                return [(a, pos)]
            if pos < a - 1:
                return [(pos, pos), (a, b)]
            return [(a, b), (pos, pos)]
        # n_isl == 2
        (a1, b1), (a2, b2) = islands[0], islands[1]
        if pos == b1 + 1 and pos == a2 - 1:
            return [(a1, b2)]
        if pos == a1 - 1:
            return [(pos, b1), (a2, b2)]
        if pos == b1 + 1:
            return [(a1, pos), (a2, b2)]
        if pos == a2 - 1:
            return [(a1, b1), (pos, b2)]
        if pos == b2 + 1:
            return [(a1, b1), (a2, pos)]
        return None  # Would create a 3rd island

    # old_val == 1: 1 -> 0: shrink, delete, or split an island
    if n_isl == 1:
        a, b = islands[0]
        if a == b:
            return []
        if pos == a:
            return [(a + 1, b)]
        if pos == b:
            return [(a, b - 1)]
        return [(a, pos - 1), (pos + 1, b)]

    # n_isl == 2
    (a1, b1), (a2, b2) = islands[0], islands[1]
    if pos <= b1:
        if a1 == b1:
            return [(a2, b2)]
        if pos == a1:
            return [(a1 + 1, b1), (a2, b2)]
        if pos == b1:
            return [(a1, b1 - 1), (a2, b2)]
        return None  # Splitting one of 2 islands creates 3 islands
    if a2 == b2:
        return [(a1, b1)]
    if pos == a2:
        return [(a1, b1), (a2 + 1, b2)]
    if pos == b2:
        return [(a1, b1), (a2, b2 - 1)]
    return None  # Splitting one of 2 islands creates 3 islands


def _state_log_weight_fast(
    islands: List[Tuple[int, int]],
    loop_closed: bool,
    pe: list,
    ps: list,
    pr: list,
    inv_RT: float,
    log_zvalc: float,
) -> float:
    if not islands:
        return 0.0
    if len(islands) == 1:
        a, b = islands[0]
        b1 = b + 1
        e = pe[b1][b1] - pe[a][b1] - pe[b1][a] + pe[a][a]
        return -e * inv_RT + (ps[b1] - ps[a])
    (a1, b1), (a2, b2) = islands[0], islands[1]
    b1p, b2p = b1 + 1, b2 + 1
    e1 = pe[b1p][b1p] - pe[a1][b1p] - pe[b1p][a1] + pe[a1][a1]
    e2 = pe[b2p][b2p] - pe[a2][b2p] - pe[b2p][a2] + pe[a2][a2]
    lw = -(e1 + e2) * inv_RT + (ps[b1p] - ps[a1]) + (ps[b2p] - ps[a2])
    if loop_closed:
        e_inter = pe[b1p][b2p] - pe[a1][b2p] - pe[b1p][a2] + pe[a1][a2]
        lw += -e_inter * inv_RT + (pr[a2] - pr[b1p]) * log_zvalc
    return lw


def _element_formed(res_state: np.ndarray, elem: SecondaryStructureElement) -> bool:
    seg = res_state[elem.start : elem.end + 1]
    req = max(1, elem.length - 2)
    run = 0
    for v in seg:
        if v:
            run += 1
            if run >= req:
                return True
        else:
            run = 0
    return False

def _state_q_fast(
    islands: List[Tuple[int, int]],
    loop_closed: bool,
    pc: list,
    inv_total: float,
) -> float:
    """Fraction of native contacts :math:`Q` formed in a WSME microstate.

    Uses the same (upper-triangular, diagonal-inclusive) contact map and the
    same island/loop rules as the energy in :func:`_state_log_weight_fast`:
    contacts within each native island are formed, and contacts between the
    two islands are formed only when the loop between them is closed.
    """
    q = 0.0
    for a, b in islands:
        b1 = b + 1
        q += pc[b1][b1] - pc[a][b1] - pc[b1][a] + pc[a][a]
    if loop_closed and len(islands) == 2:
        (a1, b1), (a2, b2) = islands[0], islands[1]
        b1p, b2p = b1 + 1, b2 + 1
        q += pc[b1p][b2p] - pc[a1][b2p] - pc[b1p][a2] + pc[a1][a2]
    return q * inv_total


def simulate_transition_paths(
    model: WSMEModel,
    *,
    level: str = "block",
    temperature: Optional[float] = None,
    n_paths: int = 200,
    max_steps: int = 5_000_000,
    n_bins: int = 50,
    rc_unfolded: Optional[int] = None,
    rc_folded: Optional[int] = None,
    q_unfolded: Optional[float] = None,
    q_folded: Optional[float] = None,
    elements: Optional[List[SecondaryStructureElement]] = None,
    k0_per_us: Optional[float] = None,
    max_traj_points: int = 8000,
    seed: int = 42,
) -> TransitionPathResult:
    """Sample folding transition paths via Gillespie KMC on the WSME graph.

    Transition paths are defined on the number of native units :math:`n`
    (``rc_unfolded``/``rc_folded``; unfolded :math:`n \\le n_U`, folded
    :math:`n \\ge n_F`) or, when both ``q_unfolded`` and ``q_folded`` are
    given, on the fraction of native contacts :math:`Q` (unfolded
    :math:`Q < Q_U`, folded :math:`Q \\ge Q_F`). A transition path is a
    segment that leaves the unfolded region and reaches the folded region
    without returning to the unfolded region.
    """
    use_q = q_unfolded is not None or q_folded is not None
    if use_q:
        if q_unfolded is None or q_folded is None:
            raise ValueError("give both q_unfolded and q_folded")
        if not 0.0 < float(q_unfolded) < float(q_folded) <= 1.0:
            raise ValueError("need 0 < q_unfolded < q_folded <= 1")
        if rc_unfolded is not None or rc_folded is not None:
            raise ValueError("give either rc_* or q_* boundaries, not both")
        q_unfolded, q_folded = float(q_unfolded), float(q_folded)
    T = model.params.temperature if temperature is None else float(temperature)
    p = model.params
    RT = p.gas_constant * T
    N, log_z_unit, unit_res_counts, unit_to_res, _ = model._unit_metadata(level)
    n_res = model.structure.n_res

    if not use_q and (rc_unfolded is None or rc_folded is None):
        res_eq = model.solve_dsawl(
            temperature=T, level=level, compute_pathway=False, compute_2d=False
        )
        met = analyze_landscape(res_eq, gas_constant=p.gas_constant)
        if rc_unfolded is None:
            rc_unfolded = max(1, met.rc_unfolded)
        if rc_folded is None:
            rc_folded = min(N - 1, max(met.rc_folded, int(0.85 * N)))
        if rc_folded <= rc_unfolded + 1:
            rc_unfolded = max(1, int(0.15 * N))
            rc_folded = min(N - 1, int(0.85 * N))

    if elements is None:
        elements = detect_ss_elements(
            model.contact_map.ss_mask,
            ss_codes=model.contact_map.ss_codes,
            min_length=4,
        )

    eps = model._effective_energy_matrix(T, level=level)
    cmap = (
        model.contact_map.block_contacts
        if level == "block"
        else model.contact_map.sr_contacts
    )
    emap = model._screened_elec_matrix(T, level=level)
    pe = _build_prefix_2d(eps).tolist()
    pc = _build_prefix_2d(cmap).tolist()
    pel = _build_prefix_2d(np.abs(emap)).tolist()
    q_total = float(np.sum(cmap))
    inv_q_total = 1.0 / q_total if q_total > 0.0 else 0.0
    ps = np.concatenate(([0.0], np.cumsum(log_z_unit))).tolist()
    pr = np.concatenate(([0], np.cumsum(unit_res_counts))).tolist()
    inv_RT = 1.0 / RT
    log_zvalc = p.loop_entropy_log_weight()

    rng = np.random.default_rng(seed)
    from math import exp as exp_fn

    state = np.zeros(N, dtype=np.int8)
    state_list = [0] * N
    islands: List[Tuple[int, int]] = []
    loop_closed = False
    curr_lw = 0.0
    curr_rc = 0
    curr_q = 0.0

    def _in_unfolded(rc, q):
        return q < q_unfolded if use_q else rc <= rc_unfolded

    def _in_folded(rc, q):
        return q >= q_folded if use_q else rc >= rc_folded

    curr_in_u = _in_unfolded(curr_rc, curr_q)
    from_unfolded = curr_in_u
    in_tp = False
    tp_states: List[np.ndarray] = []
    tp_dts: List[float] = []

    tp_times: List[float] = []
    mech_counter: Counter = Counter()
    tp_profile_acc = np.zeros((n_res, n_bins), dtype=np.float64)
    pre_tp_acc = np.zeros(n_res, dtype=np.float64)
    pre_tp_time = 0.0

    k_scale = 1.0 if k0_per_us is None else float(k0_per_us)
    time_unit = "a.u. (1/k0)" if k0_per_us is None else "us"

    elapsed_time = 0.0
    traj_time_list: List[float] = [0.0]
    traj_rc_list: List[int] = [0]
    traj_q_list: List[float] = [0.0]

    for _ in range(max_steps):
        if len(tp_times) >= n_paths:
            break

        neigh_moves = []
        neigh_rates = []
        total_rate = 0.0

        for pos in range(N):
            old_val = state_list[pos]
            new_islands = _flip_islands_fast(islands, pos, old_val)
            if new_islands is None:
                continue

            new_loop = loop_closed
            if len(new_islands) < 2:
                new_loop = False
            elif new_loop:
                (a1, b1), (a2, b2) = new_islands[0], new_islands[1]
                b1p, b2p = b1 + 1, b2 + 1
                has_inter = (
                    (pc[b1p][b2p] - pc[a1][b2p] - pc[b1p][a2] + pc[a1][a2]) != 0.0
                    or (pel[b1p][b2p] - pel[a1][b2p] - pel[b1p][a2] + pel[a1][a2]) != 0.0
                )
                if not has_inter:
                    new_loop = False

            new_lw = _state_log_weight_fast(
                new_islands, new_loop, pe, ps, pr, inv_RT, log_zvalc
            )
            dlw = new_lw - curr_lw
            rate = 1.0 if dlw >= 0.0 else exp_fn(dlw)
            neigh_moves.append((pos, new_islands, new_loop, new_lw))
            neigh_rates.append(rate)
            total_rate += rate

        if len(islands) == 2:
            (a1, b1), (a2, b2) = islands[0], islands[1]
            b1p, b2p = b1 + 1, b2 + 1
            has_inter = (
                (pc[b1p][b2p] - pc[a1][b2p] - pc[b1p][a2] + pc[a1][a2]) != 0.0
                or (pel[b1p][b2p] - pel[a1][b2p] - pel[b1p][a2] + pel[a1][a2]) != 0.0
            )
            if has_inter:
                new_loop = not loop_closed
                new_lw = _state_log_weight_fast(
                    islands, new_loop, pe, ps, pr, inv_RT, log_zvalc
                )
                dlw = new_lw - curr_lw
                rate = 1.0 if dlw >= 0.0 else exp_fn(dlw)
                neigh_moves.append((-1, islands, new_loop, new_lw))
                neigh_rates.append(rate)
                total_rate += rate

        dt = float(rng.exponential(1.0 / total_rate)) / k_scale

        if curr_in_u:
            pre_tp_acc += state[unit_to_res] * dt
            pre_tp_time += dt

        if in_tp:
            tp_states.append(state.copy())
            tp_dts.append(dt)

        u = rng.random() * total_rate
        acc_r = 0.0
        chosen = len(neigh_moves) - 1
        for idx_m, r_m in enumerate(neigh_rates):
            acc_r += r_m
            if acc_r >= u:
                chosen = idx_m
                break

        move_pos, new_islands, new_loop, new_lw = neigh_moves[chosen]
        elapsed_time += dt
        if move_pos >= 0:
            nv = 1 - state_list[move_pos]
            state_list[move_pos] = nv
            state[move_pos] = nv
            curr_rc += 1 if nv == 1 else -1
        islands = new_islands
        loop_closed = new_loop
        curr_lw = new_lw
        curr_q = _state_q_fast(islands, loop_closed, pc, inv_q_total)
        curr_in_u = _in_unfolded(curr_rc, curr_q)

        if len(traj_time_list) < max_traj_points:
            traj_time_list.append(elapsed_time)
            traj_rc_list.append(curr_rc)
            traj_q_list.append(curr_q)

        if curr_in_u:
            in_tp = False
            from_unfolded = True
            tp_states.clear()
            tp_dts.clear()
        elif _in_folded(curr_rc, curr_q):
            if in_tp and tp_dts:
                dts_arr = np.asarray(tp_dts, dtype=np.float64)
                t_tot = float(dts_arr.sum())
                if t_tot > 0.0:
                    tp_times.append(t_tot)
                    cum_t = np.concatenate(([0.0], np.cumsum(dts_arr))) / t_tot
                    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
                    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
                    step_idx = np.clip(
                        np.searchsorted(cum_t, bin_centers, side="right") - 1,
                        0,
                        len(tp_states) - 1,
                    )
                    for b_i, s_i in enumerate(step_idx):
                        tp_profile_acc[:, b_i] += tp_states[s_i][unit_to_res]

                    if elements:
                        form_times = []
                        n_st = len(tp_states)
                        for elem in elements:
                            last_unformed = -1
                            for s_i in range(n_st - 1, -1, -1):
                                if not _element_formed(
                                    tp_states[s_i][unit_to_res], elem
                                ):
                                    last_unformed = s_i
                                    break
                            t_form = (
                                cum_t[last_unformed + 1]
                                if last_unformed + 1 < len(cum_t)
                                else 1.0
                            )
                            form_times.append((t_form, float(rng.random()), elem.index))
                        form_times.sort(key=lambda x: (x[0], x[1]))
                        order_str = "".join(str(idx) for _, _, idx in form_times)
                        mech_counter[order_str] += 1

            in_tp = False
            from_unfolded = False
            tp_states.clear()
            tp_dts.clear()
        elif not in_tp and from_unfolded:
            # First step out of the unfolded region; excursions that start
            # from the folded side are not transition paths.
            in_tp = True

    n_collected = len(tp_times)
    tp_profile = (
        tp_profile_acc / n_collected
        if n_collected > 0
        else np.zeros((n_res, n_bins), dtype=np.float64)
    )
    pre_tp_profile = (
        pre_tp_acc / pre_tp_time
        if pre_tp_time > 0.0
        else np.zeros(n_res, dtype=np.float64)
    )

    mech_counts: Dict[str, int] = {}
    if 1 <= len(elements) <= 4:
        for perm in permutations([e.index for e in elements]):
            key = "".join(str(x) for x in perm)
            mech_counts[key] = mech_counter.get(key, 0)
    else:
        for key, cnt in mech_counter.most_common(12):
            mech_counts[key] = cnt

    mech_fractions = {
        k: (v / n_collected if n_collected > 0 else 0.0)
        for k, v in mech_counts.items()
    }
    rescaled_time = np.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins)

    return TransitionPathResult(
        temperature=T,
        n_paths=n_collected,
        rc_unfolded=rc_unfolded,
        rc_folded=rc_folded,
        tp_times=np.asarray(tp_times, dtype=np.float64),
        elements=elements,
        mechanism_counts=mech_counts,
        mechanism_fractions=mech_fractions,
        rescaled_time=rescaled_time,
        tp_profile=tp_profile,
        pre_tp_profile=pre_tp_profile,
        time_unit=time_unit,
        n_units=N,
        traj_time=np.asarray(traj_time_list, dtype=np.float64),
        traj_rc=np.asarray(traj_rc_list, dtype=np.int32),
        q_unfolded=q_unfolded if use_q else None,
        q_folded=q_folded if use_q else None,
        traj_q=np.asarray(traj_q_list, dtype=np.float64),
    )
