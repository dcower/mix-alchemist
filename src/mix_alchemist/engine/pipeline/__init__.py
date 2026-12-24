"""Modular Alchemist 2.0 5-stage pipeline subpackage."""

from mix_alchemist.engine.pipeline.stage1_ingest import _stage1_ingest_and_director
from mix_alchemist.engine.pipeline.stage2_warmstart import (
    _resample_opt_tensor,
    _select_checkpoint_steps,
    _stage2_hypernet_warmstart,
)
from mix_alchemist.engine.pipeline.stage3_optimize import (
    _stage3_asha_soup_optimize,
    _stage3_unified_optimize,
)
from mix_alchemist.engine.pipeline.stage4_automation import (
    _build_compiled_graph,
    _stage4_auto_curves,
)
from mix_alchemist.engine.pipeline.stage5_verify import (
    _measure_metrics_cpu,
    _stage5_verify_and_report,
    _verify_sections_parallel,
)
from mix_alchemist.engine.pipeline.types import Alchemist2Config, Alchemist2Result
from mix_alchemist.engine.pipeline.windowing import (
    _DEHARSH_ROLES,
    _FORBIDDEN_JSFX,
    _FX_MUTATION_OPS,
    _lazy,
    _load_stereo_stem,
    _load_user_pref_vec,
    _make_stratified_minibatch_sampler,
    _resolve_orig,
    _safe_apply_ops,
    _select_stratified_window_indices,
    _select_train_sections,
    _stem_win_rms_db,
    assert_artist_fx_safe,
)

__all__ = [
    "_DEHARSH_ROLES",
    "_FORBIDDEN_JSFX",
    "_FX_MUTATION_OPS",
    "Alchemist2Config",
    "Alchemist2Result",
    "_build_compiled_graph",
    "_lazy",
    "_load_stereo_stem",
    "_load_user_pref_vec",
    "_make_stratified_minibatch_sampler",
    "_measure_metrics_cpu",
    "_resample_opt_tensor",
    "_resolve_orig",
    "_safe_apply_ops",
    "_select_checkpoint_steps",
    "_select_stratified_window_indices",
    "_select_train_sections",
    "_stage1_ingest_and_director",
    "_stage2_hypernet_warmstart",
    "_stage3_asha_soup_optimize",
    "_stage3_unified_optimize",
    "_stage4_auto_curves",
    "_stage5_verify_and_report",
    "_stem_win_rms_db",
    "_verify_sections_parallel",
    "assert_artist_fx_safe",
]
