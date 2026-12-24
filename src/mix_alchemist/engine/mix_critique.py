"""Structured Song-Agnostic Mix Critiques (`MixCritique`) & Differentiable Stem-Targeted Loss.

Enables direct, differentiable human ear pushback (e.g., ``bass:mids:-1.0``,
``guitars:air:-0.5``, ``drums:punch:+1.0``) across any song topology without
cross-stem collateral damage or stem muting.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

CRITIQUE_ROLES: tuple[str, ...] = (
    "bass",
    "drums",
    "guitars",
    "vocals",
    "other",
    "master",
)

CRITIQUE_SPECTRAL_BANDS_HZ: dict[str, tuple[float, float]] = {
    "sub": (20.0, 90.0),
    "low_mid": (90.0, 250.0),
    "mids": (250.0, 1200.0),
    "presence": (1200.0, 4500.0),
    "air": (4500.0, 16000.0),
}

CRITIQUE_ATTR_BANDS: tuple[str, ...] = ("level", "width", "punch", "room")
CRITIQUE_BANDS: tuple[str, ...] = tuple(CRITIQUE_SPECTRAL_BANDS_HZ.keys()) + CRITIQUE_ATTR_BANDS

_ROLE_ALIASES: dict[str, str] = {
    "bass": "bass",
    "bass_guitar": "bass",
    "y_bass": "bass",
    "bass_bus": "bass",
    "drums": "drums",
    "drum": "drums",
    "kit": "drums",
    "y_drums": "drums",
    "drums_bus": "drums",
    "guitars": "guitars",
    "guitar": "guitars",
    "gtr": "guitars",
    "rhythm_gtr": "guitars",
    "rhythm_guitars": "guitars",
    "lead_guitar": "guitars",
    "lead_guitars": "guitars",
    "y_gtr": "guitars",
    "gtr_bus": "guitars",
    "vocals": "vocals",
    "vocal": "vocals",
    "vox": "vocals",
    "lead_vocal": "vocals",
    "y_vocals": "vocals",
    "vocals_bus": "vocals",
    "other": "other",
    "keys": "other",
    "synth": "other",
    "y_other": "other",
    "other_bus": "other",
    "master": "master",
    "mix": "master",
    "main": "master",
    "y_mix": "master",
}

_BAND_ALIASES: dict[str, str] = {
    "sub": "sub",
    "low_mid": "low_mid",
    "lowmid": "low_mid",
    "low_mids": "low_mid",
    "mud": "low_mid",
    "mids": "mids",
    "mid": "mids",
    "midrange": "mids",
    "presence": "presence",
    "pres": "presence",
    "upper_mids": "presence",
    "air": "air",
    "highs": "air",
    "treble": "air",
    "level": "level",
    "vol": "level",
    "volume": "level",
    "width": "width",
    "stereo": "width",
    "punch": "punch",
    "snap": "punch",
    "transients": "punch",
    "room": "room",
    "space": "room",
    "ambience": "room",
    "depth": "room",
    "reverb": "room",
}

_STEM_TENSOR_KEYS: dict[str, tuple[str, ...]] = {
    "bass": ("y_bass", "bass", "bass_bus"),
    "drums": ("y_drums", "drums", "drums_bus"),
    "guitars": ("y_gtr", "guitars", "guitar", "gtr_bus", "y_guitars"),
    "vocals": ("y_vocals", "vocals", "vocal", "vocals_bus"),
    "other": ("y_other", "other", "other_bus"),
    "master": ("y_mix", "master", "mix"),
}

_NEUTRAL_CENTERS_DB: dict[str, float] = {
    "sub": -10.0,
    "low_mid": -10.0,
    "mids": -9.0,
    "presence": -12.0,
    "air": -16.0,
    "level": -7.0,
    "width": -6.0,
    "punch": 3.5,
    "room": -14.0,
}

_NEUTRAL_SCALES_DB: dict[str, float] = {
    "sub": 7.5,
    "low_mid": 7.5,
    "mids": 7.5,
    "presence": 8.0,
    "air": 8.5,
    "level": 6.0,
    "width": 6.0,
    "punch": 4.0,
    "room": 8.0,
}


def normalize_critique_role(stem: str) -> str:
    """Normalize a user-provided stem role name to a canonical song-agnostic role."""
    key = str(stem).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _ROLE_ALIASES:
        raise ValueError(f"Unknown critique stem role {stem!r}; expected one of {CRITIQUE_ROLES}")
    return _ROLE_ALIASES[key]


def normalize_critique_band(band: str) -> str:
    """Normalize a user-provided band/attribute name to a canonical critique target."""
    key = str(band).strip().lower().replace("-", "_").replace(" ", "_")
    if key not in _BAND_ALIASES:
        raise ValueError(f"Unknown critique band {band!r}; expected one of {CRITIQUE_BANDS}")
    return _BAND_ALIASES[key]


@dataclass(frozen=True)
class MixCritique:
    """Typed, song-agnostic human mix critique directive."""

    stem: str
    band: str
    direction: float
    strength: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "stem", normalize_critique_role(self.stem))
        object.__setattr__(self, "band", normalize_critique_band(self.band))
        d = float(self.direction)
        s = float(self.strength)
        if not math.isfinite(d):
            raise ValueError(f"Critique direction must be finite, got {self.direction!r}")
        if not math.isfinite(s) or s < 0.0:
            raise ValueError(f"Critique strength must be finite and >= 0, got {self.strength!r}")
        object.__setattr__(self, "direction", d)
        object.__setattr__(self, "strength", s)

    @property
    def spec_str(self) -> str:
        base = f"{self.stem}:{self.band}:{self.direction:+.2f}"
        return base if abs(self.strength - 1.0) < 1e-6 else f"{base}:{self.strength:.2f}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "stem": self.stem,
            "band": self.band,
            "direction": round(self.direction, 4),
            "strength": round(self.strength, 4),
            "spec": self.spec_str,
        }


def _parse_single_spec(item: str | MixCritique | Mapping[str, Any]) -> list[MixCritique]:
    if isinstance(item, MixCritique):
        return [item]
    if isinstance(item, Mapping):
        if (
            "critiques" in item
            and isinstance(item["critiques"], Sequence)
            and not isinstance(item["critiques"], (str, bytes))
        ):
            out: list[MixCritique] = []
            for sub in item["critiques"]:
                out.extend(_parse_single_spec(sub))
            return out
        return [
            MixCritique(
                stem=str(item["stem"]),
                band=str(item["band"]),
                direction=float(item["direction"]),
                strength=float(item.get("strength", 1.0)),
            )
        ]
    if isinstance(item, Path):
        data = json.loads(item.read_text(encoding="utf-8"))
        return parse_critiques(data)
    if not isinstance(item, str):
        raise TypeError(f"Unsupported critique spec type: {type(item).__name__}")

    raw = item.strip()
    if not raw:
        return []
    if raw[0] in ("{", "["):
        return parse_critiques(json.loads(raw))
    if raw.lower().endswith(".json"):
        p = Path(raw).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Critique JSON file not found: {p}")
        return parse_critiques(json.loads(p.read_text(encoding="utf-8")))

    parts = [tok.strip() for tok in raw.split(":")]
    if len(parts) not in (3, 4):
        raise ValueError(
            f"Invalid critique string {raw!r}; expected 'stem:band:direction[:strength]' "
            "(e.g. 'bass:mids:-1.0')"
        )
    stem, band, d_str = parts[0], parts[1], parts[2]
    s_val = float(parts[3]) if len(parts) == 4 else 1.0
    return [MixCritique(stem=stem, band=band, direction=float(d_str), strength=s_val)]


def parse_critiques(
    specs: Sequence[str | MixCritique | Mapping[str, Any]] | str | Path | Mapping[str, Any] | None,
) -> list[MixCritique]:
    """Parse compact CLI strings (`'bass:mids:-1.0'`), JSON strings/files, or dicts into `MixCritique`s."""
    if specs is None:
        return []
    if isinstance(specs, (str, Path, MixCritique, Mapping)):
        return _parse_single_spec(specs)
    out: list[MixCritique] = []
    for item in specs:
        out.extend(_parse_single_spec(item))
    return out


def load_critiques(
    cli_specs: Sequence[str | MixCritique | Mapping[str, Any]] = (),
    critique_file: str | Path | None = None,
) -> list[MixCritique]:
    """Combine optional `--critique-file` JSON entries and repeatable CLI `--critique` flags."""
    out: list[MixCritique] = []
    if critique_file is not None:
        p = Path(critique_file).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Critique file not found: {p}")
        out.extend(parse_critiques(p))
    if cli_specs:
        out.extend(parse_critiques(cli_specs))
    return out


def _resolve_stem_tensor(
    role: str,
    stem_tensors: Mapping[str, Any] | None,
    mix_tensor: Any,
) -> Any | None:
    if role == "master":
        if mix_tensor is not None:
            return mix_tensor
        if stem_tensors:
            for k in _STEM_TENSOR_KEYS["master"]:
                if stem_tensors.get(k) is not None:
                    return stem_tensors[k]
        return None
    if not stem_tensors:
        return None
    for k in _STEM_TENSOR_KEYS[role]:
        if stem_tensors.get(k) is not None:
            return stem_tensors[k]
    return None


def _ensure_4d_torch(x: Any) -> Any:
    """Coerce `[N]`, `[C, N]`, `[S, C, N]`, or `[B, S, C, N]` tensor to `[B, S, C, N]`."""
    if x.ndim == 4:
        return x
    if x.ndim == 3:
        return x.unsqueeze(0)
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0)
    if x.ndim == 1:
        return x.view(1, 1, 1, -1)
    raise ValueError(f"Expected 1D..4D audio tensor, got shape {tuple(x.shape)}")


def _measure_critique_feature_torch(
    x4: Any,
    band: str,
    *,
    sr: int,
    mix4: Any | None = None,
    room4: Any | None = None,
) -> Any:
    """Differentiably measure a critique target feature `[B, S]` in dB from `[B, S, C, N]`."""
    B, S, C, N = x4.shape
    eps = 1e-12

    if band in CRITIQUE_SPECTRAL_BANDS_HZ:
        f_lo, f_hi = CRITIQUE_SPECTRAL_BANDS_HZ[band]
        n_fft = min(4096, max(256, 1 << (N - 1).bit_length()))
        if N >= 4096:
            n_fft = 4096
        xf = x4.reshape(B * S * C, N)
        if n_fft < N:
            win = torch.hann_window(n_fft, periodic=True, dtype=xf.dtype, device=xf.device)
            Z = torch.stft(
                xf,
                n_fft=n_fft,
                hop_length=n_fft // 2,
                win_length=n_fft,
                window=win,
                center=False,
                return_complex=True,
            )
            P = (Z.real * Z.real + Z.imag * Z.imag).mean(dim=-1).reshape(B, S, C, -1).mean(dim=2)
        else:
            X = torch.fft.rfft(xf, n=n_fft, dim=-1)
            P = (X.real * X.real + X.imag * X.imag).reshape(B, S, C, -1).mean(dim=2)
        freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sr), device=xf.device, dtype=xf.dtype)
        m_band = ((freqs >= f_lo) & (freqs < f_hi)).to(xf.dtype)
        m_broad = ((freqs >= 20.0) & (freqs <= 16000.0)).to(xf.dtype)
        p_band = (P * m_band).sum(dim=-1)
        p_broad = (P * m_broad).sum(dim=-1)
        p_out = torch.clamp(p_broad - p_band, min=0.0)
        # Fader-invariant relative band energy on broadband stems; safe fallback on pure single-band tones
        p_denom = torch.where(p_out > (1e-4 * p_band + eps), p_broad, p_broad.detach())
        return (
            10.0 * (torch.log10(p_band.clamp(min=1e-20)) - torch.log10(p_denom.clamp(min=1e-20)))
        ).clamp(-45.0, 0.0)

    if band == "level":
        stem_rms_db = 10.0 * torch.log10((x4 * x4).mean(dim=(-2, -1)).clamp(min=eps))
        if mix4 is not None:
            # Detach mix_rms_db so stem level critiques exert ZERO cross-stem gradient on other stems
            mix_rms_db = 10.0 * torch.log10(
                (mix4.detach() * mix4.detach()).mean(dim=(-2, -1)).clamp(min=eps)
            )
            if mix_rms_db.shape != stem_rms_db.shape:
                mix_rms_db = mix_rms_db.mean().expand_as(stem_rms_db)
            return stem_rms_db - mix_rms_db
        return stem_rms_db

    if band == "width":
        if C < 2:
            return torch.full((B, S), -24.0, dtype=x4.dtype, device=x4.device)
        mid = 0.5 * (x4[:, :, 0, :] + x4[:, :, 1, :])
        side = 0.5 * (x4[:, :, 0, :] - x4[:, :, 1, :])
        p_mid = (mid * mid).mean(dim=-1)
        p_side = (side * side).mean(dim=-1)
        return 10.0 * torch.log10((p_side + 1e-8) / (p_mid + 1e-8))

    if band == "punch":
        pwr = (x4 * x4).mean(dim=2).reshape(B * S, 1, N)
        w_fast = max(8, min(N, int(round(0.010 * sr))))
        w_slow = max(w_fast * 2, min(N, int(round(0.300 * sr))))
        stride = max(1, w_fast // 2)
        if w_slow > N:
            e_fast = F.avg_pool1d(pwr, kernel_size=w_fast, stride=stride).clamp(min=eps)
            e_slow = pwr.mean(dim=-1, keepdim=True).clamp(min=eps)
        else:
            pad_s = (w_slow - w_fast) // 2
            e_fast = F.avg_pool1d(
                pwr[:, :, pad_s : pad_s + N - (w_slow - w_fast)], kernel_size=w_fast, stride=stride
            )
            e_slow = F.avg_pool1d(pwr, kernel_size=w_slow, stride=stride)
            t_min = min(e_fast.shape[-1], e_slow.shape[-1])
            e_fast, e_slow = (
                e_fast[:, :, :t_min].clamp(min=eps),
                e_slow[:, :, :t_min].clamp(min=eps),
            )
        crest_db = (10.0 * (torch.log10(e_fast) - torch.log10(e_slow))).squeeze(1)
        # Top-15% transient micro-crest (p85-p100) focuses strictly on onset punch, ignoring quiet gaps
        k_top = max(1, int(math.ceil(0.15 * crest_db.shape[-1])))
        top_crest = torch.topk(crest_db, k=k_top, dim=-1).values
        return top_crest.mean(dim=-1).reshape(B, S)

    if band == "room":
        if room4 is not None and float(room4.detach().pow(2).mean().item()) >= 1e-11:
            r_rms_db = 10.0 * torch.log10((room4 * room4).mean(dim=(-2, -1)).clamp(min=eps))
            ref_m = mix4 if mix4 is not None else x4
            m_rms_db = 10.0 * torch.log10(
                (ref_m.detach() * ref_m.detach()).mean(dim=(-2, -1)).clamp(min=eps)
            )
            if m_rms_db.shape != r_rms_db.shape:
                m_rms_db = m_rms_db.mean().expand_as(r_rms_db)
            return (r_rms_db - m_rms_db).clamp(-40.0, 0.0)
        # Fallback when no separate FDN room_wet tensor is active: mid-band stereo ambience (side/mid 250-4500 Hz)
        if C < 2:
            return torch.full((B, S), -24.0, dtype=x4.dtype, device=x4.device)
        mid = 0.5 * (x4[:, :, 0, :] + x4[:, :, 1, :])
        side = 0.5 * (x4[:, :, 0, :] - x4[:, :, 1, :])
        return (
            10.0
            * torch.log10(((side * side).mean(dim=-1) + 1e-8) / ((mid * mid).mean(dim=-1) + 1e-8))
            - 6.0
        ).clamp(-32.0, 0.0)

    raise ValueError(f"Unsupported critique band: {band!r}")


def _resolve_premaster_ref(
    premaster_tensor: Any | None,
    stem_tensors: Mapping[str, Any] | None,
    mix4: Any | None,
) -> Any | None:
    """Resolve same-gain-stage pre-master reference so `*:level` avoids post-master +10 dB tanh saturation."""
    if premaster_tensor is not None:
        return _ensure_4d_torch(premaster_tensor)
    if stem_tensors:
        parts = []
        seen_ids: set[int] = set()
        for role in ("bass", "drums", "guitars", "vocals", "other"):
            t = _resolve_stem_tensor(role, stem_tensors, None)
            if t is not None and id(t) not in seen_ids:
                seen_ids.add(id(t))
                parts.append(_ensure_4d_torch(t))
        if len(parts) >= 2 and all(p.shape == parts[0].shape for p in parts[1:]):
            acc = parts[0]
            for p in parts[1:]:
                acc = acc + p
            return acc
    return mix4


def compute_diff_critique_loss(
    critiques: Sequence[MixCritique] | None,
    stem_tensors: Mapping[str, Any] | None,
    mix_tensor: Any,
    sr: int = 44100,
    *,
    loud_mask: Any | None = None,
    orig_stem_tensors: Mapping[str, Any] | None = None,
    orig_mix_tensor: Any | None = None,
    premaster_tensor: Any | None = None,
    room_wet_tensor: Any | None = None,
    target_shift_db: float = 3.5,
    max_shift_db: float = 5.0,
    base_weight: float = 6.0,
) -> tuple[Any, dict[str, Any]]:
    """Pure-PyTorch differentiable stem-targeted critique loss with safe saturation.

    Targets ONLY the exact requested stem role tensor (`y_bass`, `y_drums`, `y_gtr`,
    `y_vocals`, `y_other`, or `y_mix`) with zero cross-stem gradient leakage, and
    saturates smoothly (`huber` when baseline-anchored, `tanh` when stateless) so
    strong critiques carve cleanly (~2.5-5.0 dB) without muting the stem.
    """
    ref_t = mix_tensor
    if ref_t is None and stem_tensors:
        ref_t = next((v for v in stem_tensors.values() if v is not None), None)
    if ref_t is None:
        z = torch.tensor(0.0, dtype=torch.float32)
        return z, {"loss_critique": z}

    dev, dt = ref_t.device, ref_t.dtype
    if not critiques:
        z = torch.zeros((), dtype=dt, device=dev)
        return z, {"loss_critique": z}

    mix4 = _ensure_4d_torch(mix_tensor) if mix_tensor is not None else None
    pre4 = _resolve_premaster_ref(premaster_tensor, stem_tensors, mix4)
    room4 = _ensure_4d_torch(room_wet_tensor) if room_wet_tensor is not None else None
    orig_mix4 = _ensure_4d_torch(orig_mix_tensor) if orig_mix_tensor is not None else None
    orig_pre4 = _resolve_premaster_ref(None, orig_stem_tensors, orig_mix4)
    total = torch.zeros((), dtype=dt, device=dev)
    details: dict[str, Any] = {}

    for idx, cr in enumerate(critiques):
        if abs(cr.direction) < 1e-8 or cr.strength <= 0.0:
            continue
        tgt = _resolve_stem_tensor(cr.stem, stem_tensors, mix_tensor)
        if tgt is None:
            continue
        x4 = _ensure_4d_torch(tgt)
        # Skip silent stem windows cleanly (no NaN gradients on absent stems)
        if float(x4.detach().pow(2).mean().item()) < 1e-11:
            continue

        lvl_ref = (
            pre4
            if (cr.band == "level" and cr.stem != "master")
            else (pre4 if cr.band == "room" else None)
        )
        val_db = _measure_critique_feature_torch(
            x4,
            cr.band,
            sr=int(sr),
            mix4=lvl_ref,
            room4=(room4 if cr.band == "room" else None),
        )
        if loud_mask is not None and val_db.shape[1] == loud_mask.numel():
            w_m = loud_mask.to(device=dev, dtype=dt).view(1, -1)
            w_sum = w_m.sum(dim=1).clamp(min=1e-6)
            val_mean = (val_db * w_m).sum(dim=1) / w_sum
        else:
            val_mean = val_db.mean(dim=1)

        d_clamped = max(-2.0, min(2.0, float(cr.direction)))
        w_eff = float(base_weight) * float(cr.strength)

        orig_tgt = (
            _resolve_stem_tensor(cr.stem, orig_stem_tensors, orig_mix_tensor)
            if orig_stem_tensors is not None
            else None
        )
        if orig_tgt is not None:
            with torch.no_grad():
                ox4 = _ensure_4d_torch(orig_tgt)
                orig_lvl_ref = orig_pre4 if (cr.band == "level" and cr.stem != "master") else None
                base_db = _measure_critique_feature_torch(
                    ox4,
                    cr.band,
                    sr=int(sr),
                    mix4=orig_lvl_ref,
                )
                base_mean = (
                    ((base_db * w_m).sum(dim=1) / w_sum)
                    if (loud_mask is not None and base_db.shape[1] == loud_mask.numel())
                    else base_db.mean(dim=1)
                )
            delta_db = val_mean - base_mean
            tgt_db = max(
                -float(max_shift_db), min(float(max_shift_db), d_clamped * float(target_shift_db))
            )
            tgt_t = torch.full_like(delta_db, tgt_db)
            term = w_eff * F.huber_loss(delta_db, tgt_t, delta=1.5, reduction="mean")
        else:
            center_db = _NEUTRAL_CENTERS_DB.get(cr.band, -10.0)
            scale_db = _NEUTRAL_SCALES_DB.get(cr.band, 7.5)
            # Negative direction (cut) => +|d| * scale * tanh((val - center)/scale) => higher val gives higher loss
            term = (
                -d_clamped
                * w_eff
                * (scale_db / 4.0)
                * torch.tanh((val_mean - center_db) / scale_db)
            ).mean()

        total = total + term
        details[f"critique_{idx}_{cr.stem}_{cr.band}_db"] = val_mean.mean().detach()
        details[f"critique_{idx}_{cr.stem}_{cr.band}_loss"] = term.detach()

    details["loss_critique"] = total
    return total, details


def critiques_to_bt_prior(
    critiques: Sequence[MixCritique] | Sequence[str] | str | Path | None,
    *,
    feature_names: Sequence[str] | None = None,
    scale: float = 0.5,
) -> np.ndarray:
    """Seed a Bradley-Terry physical-feature prior vector from recurring human critiques."""
    from mix_alchemist.engine.stem_pref_features import COMBINED_FEATURE_NAMES

    names = tuple(feature_names) if feature_names is not None else COMBINED_FEATURE_NAMES
    idx = {nm: i for i, nm in enumerate(names)}
    prior = np.zeros(len(names), dtype=np.float64)
    parsed = parse_critiques(critiques)

    def _add(feat: str, val: float) -> None:
        if feat in idx:
            prior[idx[feat]] += val

    for cr in parsed:
        eff = float(scale) * max(-2.0, min(2.0, cr.direction)) * cr.strength
        if cr.stem == "bass":
            if cr.band == "mids":
                _add("bass_mids_250_1200", eff)
            elif cr.band == "sub":
                _add("bass_sub_vs_growl", eff)
            elif cr.band == "low_mid":
                _add("bass_mids_250_1200", 0.5 * eff)
                _add("bass_sub_vs_growl", -0.5 * eff)
            elif cr.band == "level":
                _add("bass_vs_gtr_db", eff)
        elif cr.stem == "guitars":
            if cr.band in ("mids", "low_mid"):
                _add("gtr_throat_500_1k", eff)
            elif cr.band in ("presence", "air"):
                _add("gtr_fizz_3k_8k", eff)
            elif cr.band == "level":
                _add("bass_vs_gtr_db", -eff)
        elif cr.stem == "drums":
            if cr.band in ("presence", "punch", "air"):
                _add("drum_snap_2k_5k", eff)
                _add("f_punch", 0.5 * eff)
            elif cr.band == "sub":
                _add("drum_sub_40_120", eff)
        elif cr.stem == "vocals":
            if cr.band in ("presence", "air", "mids", "level"):
                _add("vocal_presence_2k_5k", eff)
        elif cr.stem == "master":
            if cr.band in ("width", "room"):
                _add("f_ms", (0.5 if cr.band == "room" else 1.0) * eff)
            elif cr.band == "punch":
                _add("f_punch", eff)
            elif cr.band == "sub":
                _add("f_sub", eff)
            elif cr.band == "level":
                _add("f_lufs", eff)
    return prior


def eval_judge_pref_and_critique(
    *,
    x4: Any,
    stem_tensors: Mapping[str, Any],
    critiques: Sequence[MixCritique],
    w_user: Any | None,
    w_user_pref: float,
    phi_13: Any | None,
    x22: Any,
    fx_emb: Any,
    sr: int = 44100,
    loud_mask: Any | None = None,
    orig_stem_tensors: Mapping[str, Any] | None = None,
    orig_mix_tensor: Any | None = None,
    premaster_tensor: Any | None = None,
    room_wet_tensor: Any | None = None,
    critique_weight: float = 6.0,
) -> tuple[Any, dict[str, Any]]:
    """Unified helper for `DiffJudge`: applies 8/13/21/22/128-d BT RLHF + stem critiques (MPS-safe)."""
    from mix_alchemist.engine.stem_pref_features import compute_diff_stem_pref_loss

    B = x4.shape[0]
    dev, dt = x4.device, x4.dtype
    l_user = torch.zeros(B, dtype=dt, device=dev)
    info: dict[str, Any] = {}
    has_stems = bool(stem_tensors and any(v is not None for v in stem_tensors.values()))

    if w_user is not None and w_user.numel() > 0:
        w_u = w_user.to(device=dev, dtype=dt).reshape(-1)
        n_w = int(w_u.numel())
        if n_w == 8:
            if has_stems:
                l_st, st_i = compute_diff_stem_pref_loss(
                    w_u, stem_tensors, sr=sr, weight=w_user_pref
                )
                l_user = l_user + l_st.to(device=dev, dtype=dt)
                info.update(
                    {
                        k: (v.to(device=dev, dtype=dt) if torch.is_tensor(v) else v)
                        for k, v in st_i.items()
                    }
                )
        elif n_w == 13:
            if phi_13 is not None:
                l_user = l_user - float(w_user_pref) * (
                    phi_13.to(device=dev, dtype=dt) * w_u.unsqueeze(0)
                ).sum(dim=-1)
        elif n_w == 21:
            if phi_13 is not None:
                l_user = l_user - float(w_user_pref) * (
                    phi_13.to(device=dev, dtype=dt) * w_u[:13].unsqueeze(0)
                ).sum(dim=-1)
            if has_stems:
                l_st, st_i = compute_diff_stem_pref_loss(
                    w_u[13:21], stem_tensors, sr=sr, weight=w_user_pref
                )
                l_user = l_user + l_st.to(device=dev, dtype=dt)
                info.update(
                    {
                        k: (v.to(device=dev, dtype=dt) if torch.is_tensor(v) else v)
                        for k, v in st_i.items()
                    }
                )
        elif n_w == 22:
            l_user = l_user - float(w_user_pref) * (
                x22.to(device=dev, dtype=dt) * w_u.unsqueeze(0)
            ).sum(dim=-1)
        elif n_w == 128:
            l_user = l_user - float(w_user_pref) * (
                fx_emb.to(device=dev, dtype=dt) * w_u.unsqueeze(0)
            ).sum(dim=-1)
        else:
            raise ValueError(
                f"user_pref_vec len {n_w} unsupported (expected 8, 13, 21, 22, or 128)"
            )

    info["loss_user_pref"] = l_user
    l_total = l_user

    if critiques:
        l_cr, cr_i = compute_diff_critique_loss(
            critiques,
            stem_tensors,
            x4,
            sr=sr,
            loud_mask=loud_mask,
            orig_stem_tensors=orig_stem_tensors,
            orig_mix_tensor=orig_mix_tensor,
            premaster_tensor=premaster_tensor,
            room_wet_tensor=room_wet_tensor,
            base_weight=float(critique_weight),
        )
        l_total = l_total + l_cr.to(device=dev, dtype=dt)
        info.update(cr_i)
    else:
        info["loss_critique"] = torch.zeros((), dtype=dt, device=dev)

    return l_total, info


def load_critique_memory(
    path: str | Path,
    *,
    max_abs_direction: float = 0.75,
    max_strength: float = 0.85,
) -> list[MixCritique]:
    """Load bounded default ``MixCritique`` priors from a ``critique_memory.json`` file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Critique memory file not found: {p}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    parsed = parse_critiques(raw)
    cap_dir = max(0.05, float(max_abs_direction))
    cap_str = max(0.10, float(max_strength))
    return [
        MixCritique(
            stem=c.stem,
            band=c.band,
            direction=max(-cap_dir, min(cap_dir, float(c.direction))),
            strength=max(0.0, min(cap_str, float(c.strength))),
        )
        for c in parsed
        if abs(float(c.direction)) > 1e-6 and float(c.strength) > 0.0
    ]
