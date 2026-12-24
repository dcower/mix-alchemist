"""Modular Stage-3B polish subpackage."""

from mix_alchemist.engine.polish.bus_extract import (
    _MASTER_SPEC,
    MASTER_DIMS_31,
    compute_lf_polarity_gate,
    detect_native_room,
    extract_hierarchical_bus_windows,
)
from mix_alchemist.engine.polish.roles_and_clarity import (
    _apply_bus_delta,
    apply_master_vec,
    insert_generic_bus_clarity,
)
from mix_alchemist.engine.polish.runner import run_stage3b_polish
from mix_alchemist.engine.polish.stage_a_dsp import (
    _apply_int6_to_entry,
    _audit_int6,
    _audit_int6_finalists,
    _estimate_lufs_offset,
    _score_stage_a_dsp_batch,
    compute_balance_drift_db,
)
from mix_alchemist.engine.polish.stage_b_neural import (
    _score_stage_b_neural_inram,
    _verify_winner_all_sections,
)

__all__ = [
    "MASTER_DIMS_31",
    "_MASTER_SPEC",
    "_apply_bus_delta",
    "_apply_int6_to_entry",
    "_audit_int6",
    "_audit_int6_finalists",
    "_estimate_lufs_offset",
    "_score_stage_a_dsp_batch",
    "_score_stage_b_neural_inram",
    "_verify_winner_all_sections",
    "apply_master_vec",
    "compute_balance_drift_db",
    "compute_lf_polarity_gate",
    "detect_native_room",
    "extract_hierarchical_bus_windows",
    "insert_generic_bus_clarity",
    "run_stage3b_polish",
]
