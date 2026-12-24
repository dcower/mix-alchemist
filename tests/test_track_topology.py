"""Standalone unit tests for immutable TrackTopology (Pillar 1, runs via run_py.sh)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from mix_alchemist.engine.track_topology import (  # noqa: E402
    HARD_PAN_LOCK_DB,
    SCHEMA_VERSION,
    SPARSE_MIN_DUTY_CYCLE,
    StemSpec,
    TrackTopology,
    _dedup_nested_tids,
    _detect_native_room_families,
    _role_family,
    compute_stem_activity_stats,
    default_max_eq_for_nodes,
    default_max_unmask_edges_for_nodes,
    is_center_anchor_stem,
    is_featured_lead_solo_guitar,
    is_hard_panned_name,
    is_mono_or_hard_panned_leaf,
    is_pan_locked_stem,
    stem_specs_from_names,
)


def _tone(
    sr: int, dur_s: float, freq: float, amp_l: float, amp_r: float, active_frac: float = 1.0
) -> torch.Tensor:
    n = int(round(sr * dur_s))
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    w = torch.sin(2.0 * np.pi * freq * t)
    gate = (torch.arange(n) < int(round(n * active_frac))).float()
    return torch.stack([w * amp_l * gate, w * amp_r * gate], dim=0)


def test_split_lr_rhythm_guitars_and_unmask() -> None:
    specs = [
        StemSpec(10, "Drum Bus", "drums", None, True),
        StemSpec(11, "Kick", "kick", 10, False, pan_ok=False),
        StemSpec(12, "Snare", "snare", 10, False, pan_ok=False),
        StemSpec(20, "Bass Bus", "bass", None, True),
        StemSpec(160, "Guitars Bus", "guitar", None, True),
        StemSpec(163, "Rhythm Guitars", "rhythm_gtr", 160, True),
        StemSpec(10037, "Rhythm L", "rhythm_gtr", 163, False, pan_ok=False),
        StemSpec(10038, "Rhythm R", "rhythm_gtr", 163, False, pan_ok=False),
        StemSpec(168, "Lead Solo Guitar", "lead_guitar", 160, False),
    ]
    topo = TrackTopology.from_stem_specs(specs)
    assert topo.lr_sibling_pairs() == ((10037, 10038),), f"got {topo.lr_sibling_pairs()}"
    assert topo.is_mono_or_hard_panned(10037) and topo.is_mono_or_hard_panned(10038)
    assert not topo.is_mono_or_hard_panned(163)
    assert topo.promote_to_stereo_parent(10037) == 163
    assert topo.promote_to_stereo_parent(10038) == 163
    assert topo.rhythm_guitar_target() == 163, f"expected 163, got {topo.rhythm_guitar_target()}"
    assert topo.gtr_ms_target() == 163, f"expected 163, got {topo.gtr_ms_target()}"

    # Lead solo should never be masked by snare or promoted into an ancestor containing lead solo
    plan = {
        "unmasking_edges": [
            {
                "src_track": 12,
                "dst_track": 10037,
                "band_hz": [150.0, 4500.0],
                "transient_trig_pct": 100.0,
            },
            {
                "src_track": 12,
                "dst_track": 160,
                "band_hz": [150.0, 4500.0],
                "transient_trig_pct": 100.0,
            },
            {"src_track": 168, "dst_track": 10038, "band_hz": [1200.0, 3800.0]},
        ]
    }
    edges = topo.eligible_unmask_pairs(plan)
    g_tracks = topo.graph_tracks
    assert len(edges) > 0
    for e in edges:
        assert not topo.is_mono_or_hard_panned(g_tracks[e.src_idx].tid), f"mono leaf src in {e}"
        assert not topo.is_mono_or_hard_panned(g_tracks[e.dst_idx].tid), f"mono leaf dst in {e}"
        if g_tracks[e.src_idx].role == "snare":
            assert g_tracks[e.dst_idx].tid == 163, (
                f"snare should reroute to 163, got {g_tracks[e.dst_idx]}"
            )
        assert g_tracks[e.dst_idx].tid != 168, f"lead solo must never be unmask victim: {e}"
    # Verify promote rejects ancestor containing lead_guitar when forbid_lead_descendants=True
    mono_under_gtr = [
        StemSpec(160, "Guitars Bus", "guitar", None, True),
        StemSpec(165, "Gtr Mono L", "guitar", 160, False),
        StemSpec(168, "Lead Solo", "lead_guitar", 160, False),
    ]
    t_lead = TrackTopology.from_stem_specs(mono_under_gtr)
    assert t_lead.promote_to_stereo_parent(165, forbid_lead_descendants=True) is None
    assert t_lead.promote_to_stereo_parent(165, forbid_lead_descendants=False) == 160


def test_audio_lr_sibling_detection_without_name_suffix() -> None:
    sr = 44100
    specs = [
        StemSpec(163, "Rhythm Bus", "rhythm_gtr", None, True),
        StemSpec(501, "Wall Chug A", "rhythm_gtr", 163, False),
        StemSpec(502, "Wall Chug B", "rhythm_gtr", 163, False),
    ]
    stems = torch.stack(
        [
            torch.zeros(2, sr),
            _tone(sr, 1.0, 220.0, 0.30, 0.01),
            _tone(sr, 1.0, 220.0, 0.01, 0.30),
        ],
        dim=0,
    )[:, None, :, :]
    topo_no_audio = TrackTopology.from_stem_specs(specs)
    assert not topo_no_audio.is_mono_or_hard_panned(501)
    assert topo_no_audio.lr_sibling_pairs() == ()

    topo = topo_no_audio.with_audio_stats(stems, sr=sr)
    assert not topo_no_audio.audio_scanned and topo.audio_scanned
    assert topo.is_mono_or_hard_panned(501) and topo.is_mono_or_hard_panned(502)
    assert topo.lr_sibling_pairs() == ((501, 502),)
    assert (topo.by_tid[501].lr_diff_db or 0.0) > HARD_PAN_LOCK_DB
    assert (topo.by_tid[502].lr_diff_db or 0.0) < -HARD_PAN_LOCK_DB


def test_sparse_cymbal_deharsh_target() -> None:
    sr = 44100
    specs = [
        StemSpec(10, "Drum Bus", "drums", None, True),
        StemSpec(97, "Splash Cymbal", "cymbals", 10, False),
        StemSpec(98, "Overhead Main", "overheads", 10, False),
        StemSpec(99, "Ride Cymbal", "cymbals", 10, False),
    ]
    stems = torch.stack(
        [
            torch.zeros(2, sr * 2),
            _tone(sr, 2.0, 8000.0, 0.02, 0.02, active_frac=0.05),  # sparse & quiet
            _tone(sr, 2.0, 5000.0, 0.25, 0.25, active_frac=0.80),  # active loud OH
            _tone(sr, 2.0, 6000.0, 0.12, 0.12, active_frac=0.60),  # active quieter ride
        ],
        dim=0,
    )[:, None, :, :]
    topo = TrackTopology.from_stem_specs(specs, stems=stems, sr=sr)
    assert (
        topo.by_tid[97].is_sparse_quiet
        and (topo.by_tid[97].active_frac or 0.0) < SPARSE_MIN_DUTY_CYCLE
    )
    assert not topo.by_tid[98].is_sparse_quiet
    assert topo.cymbal_deharsh_target() == 98, f"expected 98, got {topo.cymbal_deharsh_target()}"
    stats = compute_stem_activity_stats(stems, specs, sr=sr)
    assert stats[97]["sparse_or_quiet"] is True and stats[98]["sparse_or_quiet"] is False


def test_lead_bus_vs_synth_bus_never_collide() -> None:
    specs = [
        StemSpec(1, "Synth Lead", "synth_lead", None, True),
        StemSpec(14, "Synths: Pads", "synth", None, True),
        StemSpec(20, "Guitars Bus", "guitar", None, True),
        StemSpec(30, "Drum Bus", "drums", None, True),
        StemSpec(40, "Bass Bus", "bass", None, True),
    ]
    topo = TrackTopology.from_stem_specs(specs)
    lb, sb = topo.lead_bus(), topo.synth_bus()
    assert lb == 1 and sb == 14 and lb != sb, f"lb={lb}, sb={sb}"

    # Separate vocal bus + lead_vocal (even if lead_vocal appears first): lead_bus picks 5, synth_bus picks 14
    specs2 = [
        StemSpec(5, "Lead Vocal", "lead_vocal", None, True),
        StemSpec(4, "Vocal Bus", "vocal", None, True),
        *specs,
    ]
    topo2 = TrackTopology.from_stem_specs(specs2)
    assert topo2.lead_bus() == 5 and topo2.synth_bus() == 14, (
        f"lb={topo2.lead_bus()}, sb={topo2.synth_bus()}"
    )

    # Lead guitar bus beats synth_lead; synth_bus still picks T14
    specs3 = [StemSpec(6, "Lead Guitar", "lead_guitar", None, True), *specs]
    topo3 = TrackTopology.from_stem_specs(specs3)
    assert topo3.lead_bus() == 6 and topo3.synth_bus() == 14

    # When NO vocal bus exists and lead_vocal is taken as vocal_bus, lead_bus falls back to synth_lead (no double-mount)
    specs4 = [StemSpec(5, "Lead Vocal", "lead_vocal", None, True), *specs]
    topo4 = TrackTopology.from_stem_specs(specs4)
    assert topo4.lead_bus() == 1 and topo4.synth_bus() == 14


def test_synth_bus_prefers_graph_folder_bus_over_frozen_leaf_and_never_ghosts() -> None:
    """Verify folder bus in graph_tracks -> synth_bus() returns folder bus; absent from graph -> no ghost bus."""
    base_graph = SimpleNamespace(
        tracks={
            1: {"name": "Synths: Leads", "parent": 0, "isbus": False, "muted": False},
            2: {"name": "[FROZEN] synths_leads", "parent": 1, "isbus": False, "muted": False},
            3: {"name": "Synths: Pads", "parent": 0, "isbus": False, "muted": False},
            4: {"name": "[FROZEN] synths_sub_drones", "parent": 3, "isbus": False, "muted": False},
            5: {"name": "[FROZEN] synths_pads_upper", "parent": 3, "isbus": False, "muted": False},
            6: {"name": "synth for quiet bit", "parent": 3, "isbus": False, "muted": False},
            36: {"name": "Guitar", "parent": 0, "isbus": False, "muted": False},
            37: {"name": "[FROZEN] gtr_rhythm_l", "parent": 36, "isbus": False, "muted": False},
            38: {"name": "[FROZEN] gtr_rhythm_r", "parent": 36, "isbus": False, "muted": False},
        },
        orig_to_tid={
            1: 1,
            10002: 2,
            14: 3,
            10004: 4,
            10005: 5,
            33: 6,
            163: 36,
            10037: 37,
            10038: 38,
        },
    )
    sess = SimpleNamespace(
        role_map={
            1: "synths",
            14: "synths_pads",
            33: "synths_pads",
            163: "rhythm_guitars",
            10002: "synths",
            10004: "synths",
            10005: "synths_pads",
            10037: "rhythm_guitars",
            10038: "rhythm_guitars",
        },
        protected_fx=[],
    )
    leaves = [
        {
            "orig": 10002,
            "tid": 2,
            "name": "[FROZEN] synths_leads",
            "role": "synths",
            "is_bus": False,
        },
        {
            "orig": 10004,
            "tid": 4,
            "name": "[FROZEN] synths_sub_drones",
            "role": "synths",
            "is_bus": False,
        },
        {
            "orig": 10005,
            "tid": 5,
            "name": "[FROZEN] synths_pads_upper",
            "role": "synths_pads",
            "is_bus": False,
        },
        {
            "orig": 33,
            "tid": 6,
            "name": "synth for quiet bit",
            "role": "synths_pads",
            "is_bus": False,
        },
        {
            "orig": 10037,
            "tid": 37,
            "name": "[FROZEN] gtr_rhythm_l",
            "role": "rhythm_guitars",
            "is_bus": False,
        },
        {
            "orig": 10038,
            "tid": 38,
            "name": "[FROZEN] gtr_rhythm_r",
            "role": "rhythm_guitars",
            "is_bus": False,
        },
    ]
    buses = [
        {"orig": 1, "tid": 1, "name": "Synths: Leads", "role": "synths", "is_bus": True},
        {"orig": 14, "tid": 3, "name": "Synths: Pads", "role": "synths_pads", "is_bus": True},
        {"orig": 163, "tid": 36, "name": "Guitar", "role": "rhythm_guitars", "is_bus": True},
    ]
    # Hierarchical graph (both dry_run=True and dry_run=False): folder buses are in graph_tracks.
    topo_hier = TrackTopology.from_stage1(
        base_graph,
        sess,
        buses + leaves,
        parent_map={
            1: None,
            14: None,
            163: None,
            10002: 1,
            10004: 14,
            10005: 14,
            33: 14,
            10037: 163,
            10038: 163,
        },
    )
    assert topo_hier.by_tid[14].is_bus and topo_hier.by_tid[14].in_mix_graph
    assert topo_hier.synth_bus() == 14, f"expected folder bus 14, got {topo_hier.synth_bus()}"
    assert topo_hier.rhythm_guitar_target() == 163

    # Leaf-only topology: synth_bus() stays strictly inside graph_tracks (never returns non-graph ghost bus T14).
    topo_leaf = TrackTopology.from_stage1(base_graph, sess, leaves, parent_map={})
    assert topo_leaf.by_tid[14].is_bus and not topo_leaf.by_tid[14].in_mix_graph
    sb_leaf = topo_leaf.synth_bus()
    assert sb_leaf is not None and topo_leaf.by_tid[sb_leaf].in_mix_graph
    assert sb_leaf != 14

    # DiffMixGraph must never retain any bus_slot absent from idx_by_tid (no ghost FX modules).
    from mix_alchemist.engine import diff_mix_graph as dmg

    g_leaf = dmg.DiffMixGraph(
        topo_leaf.to_stem_specs(), sr=44100, topology=topo_leaf, use_bus_fx=True, device="cpu"
    )
    missing_slots = {
        k: v for k, v in g_leaf.bus_slots.items() if v is not None and v not in g_leaf.idx_by_tid
    }
    assert not missing_slots, f"ghost bus_slots not in idx_by_tid: {missing_slots}"


def test_top_level_aux_candidates_rejects_nested_drum_reverb() -> None:
    base_graph = SimpleNamespace(
        tracks={
            10: {"name": "Drum Bus", "parent": None, "isbus": True, "muted": False},
            87: {"name": "Reverb Drum Bus", "parent": 10, "isbus": False, "muted": False},
            88: {"name": "Drum Room Aux", "parent": None, "isbus": False, "muted": False},
            89: {"name": "Reverb Aux", "parent": None, "isbus": False, "muted": False},
            90: {"name": "Protected Room Aux", "parent": None, "isbus": False, "muted": False},
            91: {"name": "Muted Reverb Aux", "parent": None, "isbus": False, "muted": True},
        },
        orig_to_tid={10: 10, 87: 87, 88: 88, 89: 89, 90: 90, 91: 91},
    )
    sess = SimpleNamespace(role_map={10: "drums"}, protected_fx=[{"track": 90, "slot": 1}])
    topo = TrackTopology.from_stage1(
        base_graph,
        sess,
        [{"orig": 10, "tid": 10, "name": "Drum Bus", "role": "drums", "is_bus": True}],
    )
    assert topo.top_level_aux_candidates() == (89,), f"got {topo.top_level_aux_candidates()}"
    assert topo.by_tid[10].in_mix_graph and not topo.by_tid[89].in_mix_graph
    assert [t.tid for t in topo.graph_tracks] == [10]


def test_volenv2_sibling_protection_and_lead_priority() -> None:
    base_graph = SimpleNamespace(
        tracks={
            126: {
                "name": "Bass Bus",
                "parent": None,
                "isbus": True,
                "muted": False,
                "volenv": {"pts": [1]},
            },
            127: {"name": "Bass DI", "parent": 126, "isbus": False, "muted": False},
            128: {"name": "Bass Amp", "parent": 126, "isbus": False, "muted": False},
            1: {"name": "Synth Lead", "parent": None, "isbus": True, "muted": False},
            5: {"name": "Lead Guitar", "parent": None, "isbus": False, "muted": False},
            20: {"name": "Drum Bus", "parent": None, "isbus": True, "muted": False},
            21: {"name": "Kick", "parent": 20, "isbus": False, "muted": False},
        },
        orig_to_tid={k: k for k in (126, 127, 128, 1, 5, 20, 21)},
    )
    sess = SimpleNamespace(
        role_map={
            126: "bass",
            127: "bass_di",
            128: "bass_amp",
            1: "synth_lead",
            5: "lead_guitar",
            20: "drums",
            21: "kick",
        },
        protected_fx=[],
    )
    items = [
        {"orig": k, "tid": k, "name": v["name"], "role": sess.role_map[k], "is_bus": v["isbus"]}
        for k, v in base_graph.tracks.items()
    ]
    topo = TrackTopology.from_stage1(base_graph, sess, items)
    # T126 is protected with 2 active leaf siblings -> T127 and T128 MUST both be blocked!
    assert topo.volenv2_target_for("bass") is None, f"got {topo.volenv2_target_for('bass')}"
    # With only 1 active sibling, leaf fallback IS permitted
    base_graph.tracks[128]["muted"] = True
    topo_1sib = TrackTopology.from_stage1(base_graph, sess, items)
    assert topo_1sib.volenv2_target_for("bass") == 127
    # Guitar lead beats synth_lead even when synth_lead is a bus
    assert topo.volenv2_target_for("lead") == 5, (
        f"expected 5, got {topo.volenv2_target_for('lead')}"
    )
    # Protected flag passed at query time also blocks
    assert topo.volenv2_target_for("drums", protected_vol_tids=(20,)) is None


def test_serial_ancestor_pairs_bus_and_leaf() -> None:
    specs = [
        StemSpec(1, "Root Drum Bus", "drums", None, True),
        StemSpec(2, "Shells Bus", "drums", 1, True),
        StemSpec(3, "Kick", "kick", 2, False),
        StemSpec(4, "Snare", "snare", 2, False),
    ]
    topo = TrackTopology.from_stem_specs(specs)
    pairs = set(topo.serial_ancestor_pairs())
    # Graph indices: 0->Root, 1->Shells, 2->Kick, 3->Snare
    assert (0, 1) in pairs  # bus -> bus
    assert (0, 2) in pairs and (1, 2) in pairs  # bus -> leaf
    assert (0, 3) in pairs and (1, 3) in pairs  # bus -> leaf
    assert topo.ancestors(3) == (2, 1)
    assert topo.descendants(1) == (2, 3, 4)


def test_lfo_exclusion_and_role_family() -> None:
    for r in ("toms", "tom", "perc", "reverb", "kick", "snare", "overheads", "cymbals"):
        assert _role_family(r) == "drums", f"{r} -> {_role_family(r)}"
    specs = [
        StemSpec(1, "Bass Bus", "bass", None, True),
        StemSpec(2, "Bass DI", "bass_di", 1, False),
        StemSpec(3, "Bass Sub", "bass_sub", 1, False),
        StemSpec(4, "808 Hit", "808", None, False),
        StemSpec(5, "Sub Drop", "sub", None, False),
        StemSpec(6, "Synth Pad", "pad", None, False),
        StemSpec(7, "Pad L", "pad", None, False),
    ]
    topo = TrackTopology.from_stem_specs(specs)
    for tid in (1, 2, 3, 4, 5, 7):
        assert topo.lfo_stabilizer_excluded(tid), f"tid {tid} should be LFO-excluded"
    assert not topo.lfo_stabilizer_excluded(6)
    assert topo.role_family(2) == "bass" and topo.role_family("toms") == "drums"


def test_round_trip_immutability_and_helpers() -> None:
    sr = 44100
    specs = stem_specs_from_names(
        ["Drum Bus", "Kick", "Rhythm L", "Rhythm R", "Lead Solo", "Room Reverb"],
        roles=["drums", "kick", "rhythm_gtr", "rhythm_gtr", "lead_guitar", "room"],
        track_idxs=[10, 11, 101, 102, 103, 104],
        parent_map={10: None, 11: 10, 101: None, 102: None, 103: None, 104: 10},
    )
    stems = torch.stack(
        [_tone(sr, 0.5, 100.0 + 50.0 * i, 0.2, 0.2) for i in range(len(specs))], dim=0
    )[:, None, :, :]
    t0 = TrackTopology.from_stem_specs(specs, stems=stems, sr=sr)
    d = t0.to_dict()
    assert d["schema_version"] == SCHEMA_VERSION
    t1 = TrackTopology.from_dict(json.loads(json.dumps(d)))
    assert t1 == t0
    assert t1.native_room_families == frozenset({"drums"})
    assert len(t1.to_stem_specs()) == len(specs)
    assert is_featured_lead_solo_guitar("Lead Solo", "guitar")
    assert is_center_anchor_stem("Kick In", "kick") and is_hard_panned_name("Rhythm_L")
    assert is_pan_locked_stem("Rhythm_L") and is_mono_or_hard_panned_leaf(specs[2])
    assert _dedup_nested_tids([10, 11], specs, {s.track_idx: i for i, s in enumerate(specs)}) == (
        10,
    )
    assert _detect_native_room_families(
        specs, {s.track_idx: i for i, s in enumerate(specs)}, None
    ) == frozenset({"drums"})
    assert default_max_eq_for_nodes(20) == 10 and default_max_unmask_edges_for_nodes(26) == 5
    # Immutability check
    try:
        t1.audio_scanned = False  # type: ignore[misc]
        raise AssertionError("TrackTopology should be frozen")
    except Exception:
        pass
    try:
        t1.by_tid[10] = t1.by_tid[10]  # type: ignore[index]
        raise AssertionError("by_tid MappingProxyType should be immutable")
    except TypeError:
        pass
    # from_report_and_rpp fallback (no RPP on disk)
    rep = {
        "diagnostics": {
            "stage1_items": [
                {"orig": 10, "tid": 10, "name": "Drum Bus", "role": "drums", "is_bus": True}
            ],
            "optimizer": {"role_map": {"10": "drums"}},
        }
    }
    tr = TrackTopology.from_report_and_rpp(rep)
    assert tr.by_tid[10].is_bus and tr.by_tid[10].role == "drums"
    assert TrackTopology.from_report_and_rpp({"diagnostics": {"track_topology": d}}) == t0


def test_same_role_active_siblings_demo_multitrack_topology() -> None:
    """Verify sibling volenv guard: block track 127 (3 active bass siblings), allow kick, snare, and clean main."""
    import tempfile

    from mix_alchemist.engine import neural_control_field as ncf
    from mix_alchemist.engine import post_run_self_audit as psa

    tracks = {
        122: {
            "name": "All Bass",
            "parent": None,
            "isbus": True,
            "muted": False,
            "volenv": {"pts": [1]},
        },
        127: {"name": "Bass Amp", "parent": 122, "isbus": False, "muted": False},
        128: {"name": "Bass DI", "parent": 122, "isbus": False, "muted": False},
        10025: {"name": "[FROZEN] bass_distorted", "parent": 122, "isbus": False, "muted": False},
        93: {"name": "Drum Inner Bus", "parent": None, "isbus": True, "muted": False},
        94: {"name": "Kick", "parent": 93, "isbus": False, "muted": False},
        95: {"name": "Snare", "parent": 93, "isbus": False, "muted": False},
        96: {"name": "Toms", "parent": 93, "isbus": False, "muted": False},
        97: {"name": "Cymbals", "parent": 93, "isbus": False, "muted": False},
        98: {"name": "Overhead", "parent": 93, "isbus": False, "muted": False},
        99: {"name": "Room", "parent": 93, "isbus": False, "muted": False},
        140: {
            "name": "All Guitars",
            "parent": None,
            "isbus": True,
            "muted": False,
            "volenv": {"pts": [1]},
        },
        141: {"name": "Rhythm Guitars", "parent": 140, "isbus": True, "muted": False},
        10030: {"name": "[FROZEN] gtr_clean_main", "parent": 140, "isbus": False, "muted": False},
        10031: {
            "name": "[FROZEN] gtr_clean_ambient",
            "parent": 140,
            "isbus": False,
            "muted": False,
        },
    }
    role_map = {
        122: "bass",
        127: "bass_amp",
        128: "bass_di",
        10025: "bass_distorted",
        93: "drums",
        94: "kick",
        95: "snare",
        96: "toms",
        97: "cymbals",
        98: "overheads",
        99: "room",
        140: "guitars",
        141: "rhythm_gtr",
        10030: "clean_guitars",
        10031: "clean_guitars",
    }
    base_graph = SimpleNamespace(tracks=tracks, orig_to_tid={k: k for k in tracks})
    sess = SimpleNamespace(
        base_graph=base_graph,
        role_map=role_map,
        protected_fx=[],
        bus_tracks={
            "bass": 122,
            "bass_amp": 127,
            "bass_di": 128,
            "drums": 93,
            "guitars": 140,
            "rhythm_gtr": 141,
        },
        sub_bus_tracks={"kick": 94, "snare": 95},
    )
    items = [
        {
            "orig": k,
            "tid": k,
            "name": v["name"],
            "role": role_map[k],
            "parent": v["parent"],
            "is_bus": v["isbus"],
            "active_frac": (0.10 if k == 10031 else 0.70),
            "rel_rms_db": (-32.0 if k == 10031 else -14.0),
        }
        for k, v in tracks.items()
    ]
    sr = 44100
    # Provide quiet sparse audio for T10031 and active audio for all others so is_sparse_quiet=True on T10031 only
    stems = torch.stack(
        [
            _tone(
                sr,
                2.0,
                220.0 + (i % 7) * 40.0,
                0.015 if it["orig"] == 10031 else 0.25,
                0.015 if it["orig"] == 10031 else 0.25,
                active_frac=0.05 if it["orig"] == 10031 else 0.80,
            )
            for i, it in enumerate(items)
        ],
        dim=0,
    )[:, None, :, :]
    topo = TrackTopology.from_stage1(base_graph, sess, items, stems_4d=stems, sr=sr)
    assert topo.by_tid[10031].is_sparse_quiet and not topo.by_tid[10030].is_sparse_quiet
    assert set(topo.same_role_active_siblings(127)) == {127, 128, 10025}
    assert topo.is_unsafe_sibling_volenv_target(127) is True
    assert topo.is_unsafe_sibling_volenv_target(128) is True
    assert topo.is_unsafe_sibling_volenv_target(10025) is True
    assert (
        topo.same_role_active_siblings(94) == (94,)
        and topo.is_unsafe_sibling_volenv_target(94) is False
    )
    assert (
        topo.same_role_active_siblings(95) == (95,)
        and topo.is_unsafe_sibling_volenv_target(95) is False
    )
    assert (
        topo.same_role_active_siblings(10030) == (10030,)
        and topo.is_unsafe_sibling_volenv_target(10030) is False
    )

    rt = ncf.resolve_unprotected_control_role_tracks(
        sess, items, protected_vol_tracks=(122, 140), topology=topo
    )
    rides = ncf._resolve_ride_track_map(rt, protected_vol_tracks=(122, 140))
    assert "bass" not in rides and 127 not in rides.values(), f"T127 leaked into rides: {rides}"
    assert (
        rides.get("kick") == 94 and rides.get("snare") == 95 and rides.get("clean_gtr") == 10030
    ), f"bad rides: {rides}"

    with tempfile.TemporaryDirectory(prefix="sib_ssot_") as td:
        d = Path(td)
        rep = {
            "song_name": "SibSSOT",
            "mode": "release",
            "diagnostics": {
                "stage1_items": items,
                "track_topology": topo.to_dict(),
                "optimizer": {"sparse_quiet_tracks": [10031]},
            },
        }
        good_rec = {
            "ops": [],
            "vol_envelopes": [
                {"key": "bus_vol_kick_db", "track": 94},
                {"key": "bus_vol_snare_db", "track": 95},
                {"key": "bus_vol_clean_gtr_db", "track": 10030},
            ],
        }
        (d / "alchemist_2_report.json").write_text(json.dumps(rep), encoding="utf-8")
        (d / "recipe.json").write_text(json.dumps(good_rec), encoding="utf-8")
        res_ok = psa.run_self_audit(d, write_json=False)
        assert "sibling_volenv_fail" not in res_ok["hard_fail_codes"], (
            f"false positive: {res_ok['hard_fail_codes']}"
        )

        bad_rec = {
            "ops": [],
            "vol_envelopes": [*good_rec["vol_envelopes"], {"key": "bus_vol_bass_db", "track": 127}],
        }
        (d / "recipe.json").write_text(json.dumps(bad_rec), encoding="utf-8")
        res_bad = psa.run_self_audit(d, write_json=False)
        assert "sibling_volenv_fail" in res_bad["hard_fail_codes"], (
            f"missed T127 fail: {res_bad['hard_fail_codes']}"
        )


def main() -> None:
    tests = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
    print(f"PASS: {len(tests)}/{len(tests)} tests in test_track_topology.py")


if __name__ == "__main__":
    main()
