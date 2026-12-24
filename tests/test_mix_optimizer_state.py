"""Unit tests for `mix_alchemist.engine.mix_optimizer_state` and `mix_soup`."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from mix_alchemist.engine.mix_graph import DiffMixGraph
from mix_alchemist.engine.mix_optimizer_state import (
    aggregate_j_info,
    apply_physical_ema,
    build_optimizer_param_groups,
    build_stratified_full_chunks,
    compute_stem_energy_weights,
    score_from_judge_metrics,
    snapshot_physical_state,
    split_curriculum_master_group,
    update_physical_ema,
    zero_pruned_adam_state,
)
from mix_alchemist.engine.mix_soup import (
    apply_archetype_seed_delta,
    build_archetype_seed_deltas,
    greedy_real_oracle_soup,
    log_spaced_freqs,
    reaeq_log_mag_db,
    refit_reaeq_bands_safe,
    run_two_rung_asha_soup,
    soup_recipes_safe,
)
from mix_alchemist.engine.track_topology import TrackTopology, stem_specs_from_names

SR = 44100


def _make_graph() -> DiffMixGraph:
    specs = stem_specs_from_names(
        ["Drums Bus", "Kick", "Bass"],
        roles=["drums", "kick", "bass"],
        track_idxs=[1, 2, 3],
        parent_map={1: None, 2: 1, 3: None},
    )
    topo = TrackTopology.from_stem_specs(specs)
    return DiffMixGraph(
        specs,
        topology=topo,
        sr=SR,
        use_bus_fx=False,
        use_fdn=False,
        use_unmask=False,
        use_lfo_stabilizer=False,
        use_bleed_expander=False,
        device="cpu",
    )


def test_optimizer_param_groups_and_master_split() -> None:
    g = _make_graph()
    base_lr = 1e-2
    groups = build_optimizer_param_groups(g, base_lr)
    by_name = {grp["name"]: grp for grp in groups}
    assert "fader" in by_name and "eq_block" in by_name
    assert math.isclose(by_name["fader"]["lr"], base_lr * 2.0)
    assert math.isclose(by_name["eq_block"]["lr"], base_lr * 0.45)

    seen_ids: set[int] = set()
    for grp in groups:
        for p in grp["params"]:
            assert id(p) not in seen_ids
            seen_ids.add(id(p))

    split_groups = split_curriculum_master_group(g, groups, base_lr)
    split_names = {grp["name"] for grp in split_groups}
    if any(
        n.startswith(("master_rack.", "master_glue.", "master_mb."))
        for n, p in g.named_parameters()
        if p.requires_grad
    ):
        assert "master_rack" in split_names
        mr_grp = next(grp for grp in split_groups if grp["name"] == "master_rack")
        assert math.isclose(mr_grp["lr"], base_lr * 1.6)


def test_energy_weights_and_zero_pruned_adam_state() -> None:
    g = _make_graph()
    stems = torch.zeros(g.K, 2, 2, 256)
    stems[1] = 0.25  # Kick child feeds Drums Bus (idx 0)
    stems[2] = 0.10  # Bass
    w = compute_stem_energy_weights(g, stems)
    assert w.shape == (g.K,)
    assert torch.isfinite(w).all()
    assert float(w[0].item()) > 0.0  # Bus aggregated energy from child kick
    assert float(w[0].item()) >= float(w[2].item())

    # Seed non-zero params + AdamW state buffers and verify pruned entries zero cleanly
    with torch.no_grad():
        g.eq_block.data.fill_(0.25)
        g.fader_db.data.fill_(0.5)
        g.lpf_gate.data.fill_(0.3)
    opt = torch.optim.AdamW([g.eq_block, g.fader_db, g.lpf_gate], lr=1e-2)
    (g.eq_block.pow(2).sum() + g.fader_db.pow(2).sum() + g.lpf_gate.pow(2).sum()).backward()
    opt.step()

    masks = {
        "eq": torch.tensor([[1.0], [0.0], [1.0]]),
        "fader": torch.tensor([1.0, 0.0, 1.0]),
    }
    zero_pruned_adam_state(g, opt, masks, zero_hpf=True)
    eq_avg = opt.state[g.eq_block]["exp_avg"]
    assert torch.all(eq_avg[1] == 0.0)
    assert torch.all(eq_avg[:, 0] == 0.0)
    assert torch.any(eq_avg[0, 1:] != 0.0)
    assert float(opt.state[g.fader_db]["exp_avg"][1].item()) == 0.0
    assert torch.all(opt.state[g.lpf_gate]["exp_avg"] == 0.0)


def test_physical_ema_snapshot_and_restore_roundtrip() -> None:
    g = _make_graph()
    with torch.no_grad():
        g.fader_db.data.copy_(torch.tensor([1.0, -0.5, 0.5]))
        g.eq_block.data[:, 1:].fill_(0.2)
    snap0 = snapshot_physical_state(g)
    ema = update_physical_ema(g, None, beta=0.5)
    assert set(ema.keys()) == set(snap0.keys())

    with torch.no_grad():
        g.fader_db.data.copy_(torch.tensor([3.0, 1.5, -1.5]))
        g.eq_block.data[:, 1:].fill_(0.6)
    ema = update_physical_ema(g, ema, beta=0.5)
    assert torch.allclose(ema["fader_db"], torch.tensor([2.0, 0.5, -0.5]), atol=1e-5)

    # Restore mutated graph from physical EMA snapshot
    with torch.no_grad():
        g.fader_db.data.fill_(-4.0)
        g.eq_block.data[:, 1:].fill_(-0.9)
    apply_physical_ema(g, ema)
    assert torch.allclose(g.fader_db.data, torch.tensor([2.0, 0.5, -0.5]), atol=1e-5)
    assert torch.allclose(
        g.eq_block.data[:, 1:], torch.full_like(g.eq_block[:, 1:], 0.4), atol=1e-5
    )


def test_stratified_chunks_aggregate_and_score_penalties() -> None:
    # Single chunk when S <= b_micro
    lm = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert build_stratified_full_chunks(4, 4, lm[:4]) == [None]

    # Disjoint full-song partition pairing quiet + loud
    chunks = build_stratified_full_chunks(6, 2, lm, crop_lufs_0=[-20, -18, -9, -10, -11, -12])
    flat = sorted(i for ch in chunks if ch is not None for i in ch)
    assert flat == [0, 1, 2, 3, 4, 5]
    # First chunk pairs quietest (0) with loudest (2)
    assert 0 in chunks[0] and 2 in chunks[0]

    # aggregate_j_info semantics
    assert aggregate_j_info([], [], device=torch.device("cpu")) == {}
    agg = aggregate_j_info(
        [
            {"max_tp": -1.5, "min_msw": -4.0, "lufs": -12.0, "_loss_terms": {"a": 1.0}},
            {"max_tp": -0.8, "min_msw": -5.2, "lufs": -10.0, "_loss_terms": {"a": 3.0}},
        ],
        [1.0, 3.0],
        device=torch.device("cpu"),
    )
    assert math.isclose(float(agg["max_tp"].item()), -0.8, abs_tol=1e-5)
    assert math.isclose(float(agg["min_msw"].item()), -5.2, abs_tol=1e-5)
    assert math.isclose(float(agg["lufs"].item()), -10.5, abs_tol=1e-5)
    assert math.isclose(float(agg["_loss_terms"]["a"].item()), 2.5, abs_tol=1e-5)

    # score_from_judge_metrics clean vs penalized
    clean = {"max_kp5": 1.5, "max_dgtr": 0.5, "min_dms": 0.0, "min_msw": -4.0, "max_tp": -1.5}
    assert math.isclose(score_from_judge_metrics(10.0, clean, None, sc=1), 10.0)
    bad = {"max_kp5": 3.3, "max_dgtr": 2.15, "min_dms": -2.45, "min_msw": -5.9, "max_tp": -0.06}
    assert math.isclose(score_from_judge_metrics(10.0, bad, None, sc=1), 10.0 + 500.0, abs_tol=1e-4)


def test_soup_recipes_safe_invariants_and_eq_refit() -> None:
    r0 = [
        {"op": "set_track_vol", "track": 1, "vol_db": -2.0},
        {"op": "set_track_pan", "track": 1, "pan_db": -1.0},
        {"op": "set_track_phase", "track": 1, "phase": 1},
        {"op": "set_track_delay", "track": 1, "delay_ms": 0.10},
        {"op": "set_track_delay", "track": 2, "delay_ms": 0.10},
        {
            "op": "insert_reaeq",
            "track": 1,
            "bands": [{"type": "Band", "freq_hz": 1000.0, "gain_db": 4.0, "bw_oct": 1.0}],
        },
    ]
    r1 = [
        {"op": "set_track_vol", "track": 1, "vol_db": 2.0},
        {"op": "set_track_pan", "track": 1, "pan_db": 1.0},
        {"op": "set_track_phase", "track": 1, "phase": 1},
        {"op": "set_track_delay", "track": 1, "delay_ms": 0.20},  # coherent (<= 0.20 ms)
        {"op": "set_track_delay", "track": 2, "delay_ms": 1.50},  # incoherent (> 0.20 ms)
        {
            "op": "insert_reaeq",
            "track": 1,
            "bands": [{"type": "Band", "freq_hz": 1000.0, "gain_db": 2.0, "bw_oct": 1.0}],
        },
    ]
    r2 = [
        {"op": "set_track_vol", "track": 1, "vol_db": 0.0},
        {"op": "set_track_pan", "track": 1, "pan_db": 0.0},
        {"op": "set_track_phase", "track": 1, "phase": 0},
        {"op": "set_track_delay", "track": 1, "delay_ms": 0.15},
        {"op": "set_track_delay", "track": 2, "delay_ms": 1.50},
    ]
    # Single-recipe fast path returns deep copy
    assert soup_recipes_safe([r0]) == r0

    merged = soup_recipes_safe([r0, r1, r2], weights=[2.0, 1.0, 1.0], max_eq=1)
    by_op = {(o["op"], o.get("track")): o for o in merged}
    # Weighted mean vol: (2*-2 + 1*2 + 1*0)/4 = -0.5
    assert math.isclose(by_op[("set_track_vol", 1)]["vol_db"], -0.5, abs_tol=1e-3)
    # Weighted mean pan: (2*-1 + 1*1 + 1*0)/4 = -0.25
    assert math.isclose(by_op[("set_track_pan", 1)]["pan_db"], -0.25, abs_tol=1e-3)
    # Majority vote phase: 1 has weight 3/4 -> int 1
    assert by_op[("set_track_phase", 1)]["phase"] == 1
    # Coherent delay averaged: (2*0.1 + 1*0.2 + 1*0.15)/4 = 0.1375 -> 0.138
    assert math.isclose(by_op[("set_track_delay", 1)]["delay_ms"], 0.138, abs_tol=1e-3)
    # Incoherent delay keeps top-weighted donor r0 (0.10)
    assert math.isclose(by_op[("set_track_delay", 2)]["delay_ms"], 0.10, abs_tol=1e-3)

    # Non-aligned EQ log-magnitude refit matches weighted target curve accurately
    b_a = [{"type": "Band", "freq_hz": 400.0, "gain_db": 4.0, "bw_oct": 1.0}]
    b_b = [{"type": "Band", "freq_hz": 600.0, "gain_db": 3.0, "bw_oct": 1.0}]
    fitted, meta = refit_reaeq_bands_safe([b_a, b_b], [0.5, 0.5], sr=SR, max_bands=3)
    assert len(fitted) >= 1
    assert meta["rmse_db"] < 0.35
    freqs = log_spaced_freqs(sr=SR)
    tgt_db = 0.5 * reaeq_log_mag_db(b_a, freqs, sr=SR) + 0.5 * reaeq_log_mag_db(b_b, freqs, sr=SR)
    fit_db = reaeq_log_mag_db(fitted, freqs, sr=SR)
    assert float(np.sqrt(np.mean((fit_db - tgt_db) ** 2))) < 0.35


def test_greedy_soup_archetypes_and_asha_schedule() -> None:
    c0 = [{"op": "set_track_vol", "track": 1, "vol_db": -2.0}]
    c1 = [{"op": "set_track_vol", "track": 1, "vol_db": 2.0}]
    c2 = [{"op": "set_track_vol", "track": 1, "vol_db": 10.0}]

    # Oracle peaks at vol_db == 0.0 -> soup(c0, c1) strictly beats best single
    def oracle(ops: list[dict]) -> tuple[bool, float]:
        v = float(ops[0]["vol_db"])
        return (abs(v) <= 5.0), 100.0 - abs(v)

    res = greedy_real_oracle_soup([c0, c1, c2], oracle)
    assert res.feasible is True
    assert res.score >= res.best_individual_score
    assert math.isclose(res.score, 100.0, abs_tol=1e-4)
    assert res.improved_over_best_single is True
    assert sorted(res.selected_indices) == [0, 1]

    # Deterministic archetype seeds extending beyond 4 templates
    g = _make_graph()
    s1 = build_archetype_seed_deltas(g.specs, n_starts=6)
    s2 = build_archetype_seed_deltas(g.specs, n_starts=6)
    assert len(s1) == 6 and s1 == s2
    assert apply_archetype_seed_delta(g, s1[2]) is True
    assert torch.all(g.fader_db >= g.fader_lo - 1e-6)
    assert torch.all(g.fader_db <= g.fader_lim + 1e-6)

    # 2-rung ASHA schedule: all M run rung 0 at rung0_sr, only promote_k run rung 1 at sr
    calls: list[tuple[str, int, int, bool]] = []

    def run_start(sd: dict, *, rung: int, sr: int, prev_result=None):
        calls.append((sd["name"], rung, sr, prev_result is not None))
        val = {"neutral": 0.0, "a": 1.0, "b": 4.0, "c": -1.0}.get(sd["name"], 2.0)
        return {"ops": [{"op": "set_track_vol", "track": 1, "vol_db": val}]}

    seeds = [{"name": "neutral"}, {"name": "a"}, {"name": "b"}, {"name": "c"}]
    asha = run_two_rung_asha_soup(seeds, run_start, oracle, promote_k=2, sr=44100, rung0_sr=24000)
    r0_calls = [c for c in calls if c[1] == 0]
    r1_calls = [c for c in calls if c[1] == 1]
    assert len(r0_calls) == 4 and all(c[2] == 24000 and not c[3] for c in r0_calls)
    assert len(r1_calls) == 2 and all(c[2] == 44100 and c[3] for c in r1_calls)
    assert set(asha.promoted_names) == {"neutral", "a"}
    assert asha.winner_score >= asha.soup_result.best_individual_score

    with pytest.raises(ValueError, match="at least 1"):
        run_two_rung_asha_soup([], run_start, oracle)
