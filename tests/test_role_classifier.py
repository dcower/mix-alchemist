"""Fast CPU-only unit tests for `role_classifier.py` and `track_topology.py` re-exports."""

from __future__ import annotations

from mix_alchemist.engine import role_classifier as rc
from mix_alchemist.engine import track_topology as tt


def test_reexports_from_track_topology() -> None:
    assert tt.FEATURED_LEAD_ROLES is rc.FEATURED_LEAD_ROLES
    assert tt._norm_role is rc._norm_role
    assert tt.is_featured_lead_solo_guitar is rc.is_featured_lead_solo_guitar
    assert tt.is_pan_locked_stem is rc.is_pan_locked_stem


def test_canonical_track_name_role_normalization() -> None:
    assert rc._norm_role("", "Kick_In") == "kick"
    assert rc._norm_role("", "Snare Top") == "snare"
    assert rc._norm_role("", "Bass_DI") == "bass"
    assert rc._norm_role("", "Rhythm_Gtr_L") == "rhythm_gtr"
    assert rc._norm_role("", "Lead Vocal Main") == "lead_vocal"
    assert rc._norm_role("", "Synth Lead 1") == "synth_lead"
    assert rc._norm_role("overheads", "OH_L") == "overheads"
    assert rc._norm_role("", "Room_Amb") == "room"
    assert rc._norm_role("guitar", "Solo_Guitar", parent_role="guitars") == "lead_guitar"


def test_folder_hierarchy_and_featured_lead_guitar_detection() -> None:
    assert rc.is_featured_lead_solo_guitar("Guitar Solo", "guitar", parent_role="guitars")
    assert not rc.is_featured_lead_solo_guitar("Rhythm Gtr L", "guitar", parent_role="guitars")
    assert not rc.is_featured_lead_solo_guitar("Clean Guitar", "guitar", parent_role="guitars")
    assert not rc.is_featured_lead_solo_guitar("Synth Lead", "synth_lead", parent_role="synths")

    specs = tt.stem_specs_from_names(
        ["Drums Bus", "Kick", "Guitars Bus", "Rhythm Gtr L", "Rhythm Gtr R", "Guitar Solo"],
        roles=["drums", "kick", "guitars", "rhythm_gtr", "rhythm_gtr", "guitar"],
        track_idxs=[1, 2, 3, 4, 5, 6],
        parent_map={1: None, 2: 1, 3: None, 4: 3, 5: 3, 6: 3},
    )
    by_id = {s.track_idx: s for s in specs}
    assert by_id[1].is_bus and not by_id[2].is_bus
    assert by_id[3].is_bus and by_id[4].parent_idx == 3
    assert by_id[4].role == "rhythm_gtr" and by_id[5].role == "rhythm_gtr"
    assert by_id[6].role == "lead_guitar"
    assert by_id[6].fader_lo_db == 0.0


def test_pan_lock_and_center_anchor_heuristics() -> None:
    assert rc.is_center_anchor_stem("Kick", "kick", "kick")
    assert rc.is_center_anchor_stem("Bass_DI", "bass", "bass")
    assert not rc.is_center_anchor_stem("Synth Pad", "pad", "pad")

    assert rc.is_hard_panned_name("Rhythm_Gtr_L")
    assert rc.is_hard_panned_name("Gtr_R")
    assert not rc.is_hard_panned_name("Lead Vocal")

    assert rc.is_pan_locked_stem("Kick", "kick", "kick")
    assert rc.is_pan_locked_stem("Rhythm_Gtr_L", "rhythm_gtr", "rhythm_gtr")
    assert not rc.is_pan_locked_stem("Synth Pad", "pad", "pad")
