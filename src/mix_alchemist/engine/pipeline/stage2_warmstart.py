"""Stage 2: optional hypernet warm-start and optimization tensor resampling helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from mix_alchemist.engine.pipeline.types import Alchemist2Config
from mix_alchemist.engine.pipeline.windowing import _lazy


def _stage2_hypernet_warmstart(
    cfg: Alchemist2Config,
    items: Sequence[Mapping[str, Any]],
    stems_4d: np.ndarray,
    sr: int,
    *,
    ref_paths: Sequence[Path | str] = (),
) -> dict[str, Any]:
    if not cfg.use_hypernet or cfg.hypernet_ckpt is None or not Path(cfg.hypernet_ckpt).exists():
        return {"enabled": False, "reason": "no_checkpoint" if cfg.use_hypernet else "disabled"}
    hb = _lazy("hypernet_bridge", required=False)
    if hb is None:
        return {"enabled": False, "reason": "unavailable"}
    return hb.predict_alchemist2_warmstart(
        cfg, items, stems_4d, sr, ref_paths=ref_paths or cfg.ref_paths
    )


def _resample_opt_tensor(x: Any, sr_in: int, sr_out: int) -> Any:
    if int(sr_in) == int(sr_out):
        return x
    import torchaudio

    return torchaudio.functional.resample(x.detach().cpu(), int(sr_in), int(sr_out)).to(x.device)


def _select_checkpoint_steps(
    n_steps: int, *, sa_override: int | None = None
) -> tuple[list[int], int]:
    """Choose 8 informative milestone steps spanning init, explore, pre-prune, prune cliff, polish."""
    sa = max(1, int(sa_override)) if sa_override is not None else max(1, (n_steps * 2) // 3)
    sa = min(max(1, n_steps), sa)
    if n_steps <= 12:
        raw = [0, max(1, n_steps // 4), max(2, sa - 2), sa - 1, n_steps - 1]
    else:
        raw = [
            0,
            min(4, max(0, sa - 3)),
            max(6, sa // 5),
            max(12, (2 * sa) // 5),
            max(24, (3 * sa) // 4),
            max(1, sa - 2),
            sa - 1,
            n_steps - 1,
        ]
    uniq = sorted({max(0, min(n_steps - 1, int(s))) for s in raw})
    return uniq, sa - 1
