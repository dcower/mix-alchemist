"""Configuration and result dataclasses for the Alchemist 2.0 pipeline."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Alchemist2Config:
    input_path: Path
    out_dir: Path
    ref_paths: tuple[Path, ...] = ()
    mode: str = "standard"
    device: str = "auto"
    director_plan_path: Path | None = None
    no_director: bool = False
    user_pref_path: Path | None = None
    hypernet_ckpt: Path | None = None
    use_hypernet: bool = True
    use_auto_curves: bool = True
    use_neural_control_field: bool = True
    use_fdn: bool = True
    use_deharsh: bool = True
    use_unmask: bool = True
    graph_mode: str = "auto"
    use_stage3b_polish: bool | None = None
    polish_solver: str = "scbo"
    extended_bus_fx: bool = False
    target_lufs: float | None = None
    render_final: bool | None = None
    export_pref_ui: bool = False
    refresh_meta_metrics: bool = False
    dry_run: bool = False
    raw_strip: bool = False
    seed: int = 42
    steps: int | None = None
    polish_steps: int | None = None
    lr: float = 0.065
    lasso_lam: float = 0.25
    song_name: str | None = None
    protected_fx: tuple[dict[str, Any], ...] = ()
    unlock_vst: str | None = None
    source_rpp: Path | None = None
    vst_tracks: tuple[int, ...] = ()
    parent_dir: Path | None = None
    vst_nodes: Mapping[int, Any] | None = None
    cab_ir_bank: Path | None = None
    critiques: tuple[str, ...] = ()
    critique_file: Path | None = None
    critique_memory_path: Path | None = None
    brief_path: Path | None = None
    steering_path: Path | None = None
    ref_stem_paths: tuple[Path, ...] = ()
    neural_profile: str = "auto"
    neutralize_audit_only: bool = False
    skip_stage5_audit: bool = False
    use_asha_soup: bool = False

    def __post_init__(self) -> None:
        if self.steps is None:
            self.steps = 24 if self.mode == "fast" else 36


@dataclass
class Alchemist2Result:
    song_name: str
    mode: str
    dry_run: bool
    recipe_path: str
    report_path: str
    pref_ui_path: str | None
    mix_score_v2: dict[str, float]
    artist_fx_audit: dict[str, Any]
    stages: list[str]
    diagnostics: dict[str, Any] = field(default_factory=dict)


__all__ = ["Alchemist2Config", "Alchemist2Result"]
