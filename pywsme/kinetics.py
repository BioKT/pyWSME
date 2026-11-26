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
    """

    temperature: float
    n_paths: int
    rc_unfolded: int
    rc_folded: int
    tp_times: np.ndarray
    elements: List[SecondaryStructureElement]
    mechanism_counts: Dict[str, int]
    mechanism_fractions: Dict[str, float]
    rescaled_time: np.ndarray
    tp_profile: np.ndarray
    pre_tp_profile: np.ndarray
    time_unit: str
    n_units: int = 1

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


def _state_log_weight(
    islands: List[Tuple[int, int]],
    loop_closed: bool,
    pref_e: np.ndarray,
    pref_s: np.ndarray,
    pref_res: np.ndarray,
    RT: float,
    log_zvalc: float,
) -> float:
    if not islands:
        return 0.0
    if len(islands) == 1:
        a, b = islands[0]
        e = float(_rect_sum(pref_e, a, b, a, b))
        s = float(pref_s[b + 1] - pref_s[a])
        return -e / RT + s
    (a1, b1), (a2, b2) = islands[0], islands[1]
    e1 = float(_rect_sum(pref_e, a1, b1, a1, b1))
    e2 = float(_rect_sum(pref_e, a2, b2, a2, b2))
    s1 = float(pref_s[b1 + 1] - pref_s[a1])
    s2 = float(pref_s[b2 + 1] - pref_s[a2])
    lw = -(e1 + e2) / RT + s1 + s2
    if loop_closed:
        e_inter = float(_rect_sum(pref_e, a1, b1, a2, b2))
        loop_res = int(pref_res[a2] - pref_res[b1 + 1])
        lw += -e_inter / RT + loop_res * log_zvalc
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
    elements: Optional[List[SecondaryStructureElement]] = None,
    k0_per_us: Optional[float] = None,
    seed: int = 42,
) -> TransitionPathResult:
    """Sample folding transition paths via Gillespie KMC on the WSME graph."""
    T = model.params.temperature if temperature is None else float(temperature)
    p = model.params
    RT = p.gas_constant * T
    N, log_z_unit, unit_res_counts, unit_to_res, _ = model._unit_metadata(level)
    n_res = model.structure.n_res

    if rc_unfolded is None or rc_folded is None:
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
    pref_e = _build_prefix_2d(eps)
    pref_c = _build_prefix_2d(cmap)
    pref_el = _build_prefix_2d(np.abs(emap))
    pref_s = np.concatenate(([0.0], np.cumsum(log_z_unit)))
    pref_res = np.concatenate(([0], np.cumsum(unit_res_counts)))
    log_zvalc = (p.delta_s + p.delta_delta_s) / p.gas_constant

    rng = np.random.default_rng(seed)

    state = np.zeros(N, dtype=np.int8)
    islands: List[Tuple[int, int]] = []
    loop_closed = False
    curr_lw = 0.0
    curr_rc = 0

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

    for _ in range(max_steps):
        if len(tp_times) >= n_paths:
            break

        neigh_moves = []
        neigh_rates = []

        for pos in range(N):
            old_val = state[pos]
            state[pos] = 1 - old_val
            new_islands = _extract_islands(state)
            state[pos] = old_val

            if len(new_islands) > 2:
                continue

            new_loop = loop_closed
            if len(new_islands) < 2:
                new_loop = False
            elif new_loop:
                (a1, b1), (a2, b2) = new_islands[0], new_islands[1]
                has_inter = (
                    _rect_sum(pref_c, a1, b1, a2, b2) != 0.0
                    or _rect_sum(pref_el, a1, b1, a2, b2) != 0.0
                )
                if not has_inter:
                    new_loop = False

            new_lw = _state_log_weight(
                new_islands, new_loop, pref_e, pref_s, pref_res, RT, log_zvalc
            )
            dlw = new_lw - curr_lw
            rate = 1.0 if dlw >= 0.0 else float(np.exp(dlw))
            neigh_moves.append((pos, new_islands, new_loop, new_lw))
            neigh_rates.append(rate)

        if len(islands) == 2:
            (a1, b1), (a2, b2) = islands[0], islands[1]
            has_inter = (
                _rect_sum(pref_c, a1, b1, a2, b2) != 0.0
                or _rect_sum(pref_el, a1, b1, a2, b2) != 0.0
            )
            if has_inter:
                new_loop = not loop_closed
                new_lw = _state_log_weight(
                    islands, new_loop, pref_e, pref_s, pref_res, RT, log_zvalc
                )
                dlw = new_lw - curr_lw
                rate = 1.0 if dlw >= 0.0 else float(np.exp(dlw))
                neigh_moves.append((-1, islands, new_loop, new_lw))
                neigh_rates.append(rate)

        rates_arr = np.asarray(neigh_rates, dtype=np.float64)
        total_rate = float(rates_arr.sum())
        dt = float(rng.exponential(1.0 / total_rate)) / k_scale

        if curr_rc <= rc_unfolded:
            pre_tp_acc += state[unit_to_res] * dt
            pre_tp_time += dt

        if in_tp:
            tp_states.append(state.copy())
            tp_dts.append(dt)

        u = rng.random() * total_rate
        chosen = min(
            int(np.searchsorted(np.cumsum(rates_arr), u)), len(neigh_moves) - 1
        )
        move_pos, new_islands, new_loop, new_lw = neigh_moves[chosen]
        if move_pos >= 0:
            state[move_pos] = 1 - state[move_pos]
            curr_rc += 1 if state[move_pos] == 1 else -1
        islands = new_islands
        loop_closed = new_loop
        curr_lw = new_lw

        if curr_rc <= rc_unfolded:
            in_tp = False
            tp_states.clear()
            tp_dts.clear()
        elif curr_rc >= rc_folded:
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
            tp_states.clear()
            tp_dts.clear()
        else:
            if not in_tp and len(tp_states) == 0 and curr_rc == rc_unfolded + 1:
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
    )
