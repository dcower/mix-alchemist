"""Held-Out Neural Perceptual Backends for MixScore v3 (Strictly Disjoint from Optimizer).

Provides 3 independent held-out perceptual evaluators (zero shared models with DiffJudge/SCBO):
  1. MERTv1HeldOutBackend   — 24 kHz mono music manifold (m-a-p/MERT-v1-95M, layers 6..10)
  2. CLAP48kPAMBackend      — 48 kHz PAM-Mix 8-rubric antonym scorer + FAD-CLAP manifold
  3. EnCodec48kStereoBackend — 48 kHz true-stereo continuous encoder latent manifold

All models load strictly from local cache (local_files_only=True) with thread-safe LRU
embedding caches and explicit status reporting (zero fallback to optimizer critics).
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import scipy.signal as sp_sig
import torch

_LOG = logging.getLogger(__name__)

PAM_MIX_PROMPT_PAIRS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "clarity_vs_mud",
        (
            "clear transparent studio mix",
            "crisp articulate audio production",
            "clean well separated instruments",
        ),
        (
            "muddy boxy muffled audio mix",
            "cloudy congested low mid sound",
            "boomy indistinct amateur mix",
        ),
    ),
    (
        "smooth_vs_harsh",
        (
            "smooth silky high frequencies",
            "natural balanced treble studio master",
            "warm pleasant upper midrange",
        ),
        (
            "harsh piercing sibilant audio",
            "brittle grating resonant treble",
            "fatiguing shrill 4khz harshness",
        ),
    ),
    (
        "clean_vs_clipped",
        (
            "clean undistorted mastering dynamics",
            "pure transparent digital master",
            "artifact free pristine audio",
        ),
        (
            "clipped distorted crackling audio",
            "harsh digital clipping distortion",
            "gritty overloaded waveform clipping",
        ),
    ),
    (
        "punchy_vs_squashed",
        (
            "punchy dynamic studio master",
            "impactful lively musical transients",
            "energetic open drum dynamics",
        ),
        (
            "lifeless overcompressed squashed audio",
            "flat brickwalled fatiguing mix",
            "crushed pumping over limited audio",
        ),
    ),
    (
        "spatial_vs_phasey",
        (
            "open wide natural stereo soundstage",
            "coherent spacious studio stereo image",
            "immersive balanced stereo field",
        ),
        (
            "hollow phasey comb filtered audio",
            "cramped collapsed narrow mono sound",
            "out of phase smeared stereo",
        ),
    ),
    (
        "balanced_vs_skewed",
        (
            "balanced full spectrum commercial master",
            "well proportioned bass mids and treble",
            "cohesive professional tonal balance",
        ),
        (
            "thin tinny bass deficient recording",
            "boomy unbalanced bloated low end",
            "skewed amateur frequency balance",
        ),
    ),
    (
        "lead_vs_buried",
        (
            "clear intelligible foreground vocal and lead",
            "present well defined lead instrument",
            "focused balanced center lead",
        ),
        (
            "buried masked drowned out vocal",
            "recessed unclear muffled lead",
            "overpowered competing mix elements",
        ),
    ),
    (
        "mastered_vs_raw",
        (
            "polished commercial studio mastered music",
            "release ready professional record",
            "finished high fidelity studio master",
        ),
        (
            "raw unmixed rough studio demo",
            "amateur unmastered bedroom recording",
            "unfinished flat rough track",
        ),
    ),
)

CLAP_HF_CANDIDATES: tuple[str, ...] = (
    "laion/larger_clap_music_and_speech",
    "laion/clap-htsat-unfused",
)


def _loudness_match_mono(
    audio_stereo: np.ndarray, sr: int, target_rms: float = 0.141
) -> np.ndarray:
    """Normalize stereo audio to fixed mono RMS (~-14 LUFS equiv) so volume turnup cannot game neural models."""
    x = np.asarray(audio_stereo, dtype=np.float32)
    mono = x if x.ndim == 1 else 0.5 * (x[:, 0] + x[:, 1])
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-12))
    if rms < 1e-7:
        return np.zeros_like(mono, dtype=np.float32)
    gain = min(20.0, target_rms / rms)
    return np.clip(mono * gain, -1.0, 1.0).astype(np.float32, copy=False)


def _loudness_match_stereo(audio_stereo: np.ndarray, target_rms: float = 0.141) -> np.ndarray:
    """Normalize stereo audio to fixed RMS preserving exact L/R ratio and stereo phase."""
    x = np.asarray(audio_stereo, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x], axis=-1)
    elif x.ndim == 2 and x.shape[0] == 2 and x.shape[1] != 2:
        x = x.T
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = np.ascontiguousarray(x[:, :2], dtype=np.float32)
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))
    if rms < 1e-7:
        return np.zeros_like(x, dtype=np.float32)
    gain = min(20.0, target_rms / rms)
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32, copy=False)


def _resample_1d(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return np.asarray(x, dtype=np.float32)
    g = math.gcd(int(sr_in), int(sr_out))
    return sp_sig.resample_poly(
        np.asarray(x, dtype=np.float64), int(sr_out) // g, int(sr_in) // g
    ).astype(np.float32)


def _hf_cache_has_repo(repo_id: str) -> bool:
    slug = "models--" + repo_id.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    if not hub_dir.is_dir():
        return False
    return any(snap.is_dir() and any(snap.iterdir()) for snap in hub_dir.iterdir())


def _resolve_local_clap_repo() -> str | None:
    for repo_id in CLAP_HF_CANDIDATES:
        if _hf_cache_has_repo(repo_id):
            return repo_id
    return None


def _extract_pooled_tensor(out: Any) -> Any:
    return out.pooler_output if hasattr(out, "pooler_output") else out


class MERTv1HeldOutBackend:
    """Held-out 24 kHz MERT-v1-95M perceptual manifold evaluator (strictly local cache, LRU cached)."""

    _lock = threading.Lock()
    _model: Any = None
    _device: str = "cpu"
    _emb_cache: ClassVar[OrderedDict[str, np.ndarray]] = OrderedDict()
    _MAX_CACHE = 256

    def __init__(self, max_duration_s: float = 6.0, availability: Any = None) -> None:
        self.max_duration_s = float(max_duration_s)
        self.availability = availability

    def _ensure_loaded(self) -> Any:
        if self.availability is not None and not self.availability.available:
            raise RuntimeError(
                f"MERT-v1-95M unavailable: {self.availability.status} ({self.availability.detail})"
            )
        with self._lock:
            if self._model is not None:
                return self._model
            from transformers import AutoModel

            model = AutoModel.from_pretrained(
                "m-a-p/MERT-v1-95M",
                trust_remote_code=True,
                local_files_only=True,
            )
            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            model = model.to(dev).eval()
            MERTv1HeldOutBackend._model = model
            MERTv1HeldOutBackend._device = dev
            return model

    def extract_embedding(self, audio_stereo: np.ndarray, sr: int = 44100) -> np.ndarray:
        """Return 768-d L2-normalized mean embedding from MERT-v1-95M layers 6..10 on -14 LUFS matched 24 kHz mono."""
        mono = _loudness_match_mono(audio_stereo, sr)
        n_max = int(round(self.max_duration_s * sr))
        if len(mono) > n_max:
            i0 = (len(mono) - n_max) // 2
            mono = mono[i0 : i0 + n_max]
        wav24 = _resample_1d(mono, sr, 24000)
        key = hashlib.blake2b(wav24.tobytes(), digest_size=16).hexdigest()
        with self._lock:
            cached = self._emb_cache.get(key)
            if cached is not None:
                self._emb_cache.move_to_end(key)
                return cached.copy()

        model = self._ensure_loaded()
        captured: list[torch.Tensor] = []
        handles: list[Any] = []
        encoder_layers = getattr(getattr(model, "encoder", None), "layers", None)
        if encoder_layers is not None and len(encoder_layers) >= 11:
            for layer_idx in range(6, 11):

                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    if isinstance(t, torch.Tensor):
                        captured.append(t.detach().float().mean(dim=1).cpu())

                handles.append(encoder_layers[layer_idx].register_forward_hook(_hook))
        try:
            with self._lock, torch.no_grad():
                x_t = torch.from_numpy(wav24[None, :]).to(self._device)
                out = model(x_t)
                if captured:
                    vec = (
                        torch.stack(captured, dim=0)
                        .mean(dim=0)
                        .squeeze(0)
                        .numpy()
                        .astype(np.float32)
                    )
                else:
                    vec = (
                        out.last_hidden_state.detach()
                        .float()
                        .mean(dim=1)
                        .squeeze(0)
                        .cpu()
                        .numpy()
                        .astype(np.float32)
                    )
        finally:
            for h in handles:
                h.remove()

        norm = float(np.linalg.norm(vec)) + 1e-12
        vec_n = (vec / norm).astype(np.float32)
        with self._lock:
            self._emb_cache[key] = vec_n.copy()
            if len(self._emb_cache) > self._MAX_CACHE:
                self._emb_cache.popitem(last=False)
        return vec_n

    def score_against_manifold(
        self,
        audio_stereo: np.ndarray,
        sr: int = 44100,
        ref_embeddings: Sequence[np.ndarray] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Score 24 kHz music naturalness against pro-master MERT embeddings (0..100)."""
        emb = self.extract_embedding(audio_stereo, sr=sr)
        if ref_embeddings is not None and len(ref_embeddings) >= 1:
            r_mat = np.stack([np.asarray(r, dtype=np.float64) for r in ref_embeddings], axis=0)
            r_mat = r_mat / np.maximum(np.linalg.norm(r_mat, axis=1, keepdims=True), 1e-12)
            sims = np.sort(r_mat @ emb.astype(np.float64))
            best_sim = float(sims[-1])
            top_k = min(3, len(sims))
            cluster_sim = float(np.mean(sims[-top_k:]))
            cos_dist = max(0.0, 1.0 - (0.65 * best_sim + 0.35 * cluster_sim))
            # v3.1 de-saturated pro-band sigmoid calibrated strictly on 30-track manifold LOO (med=0.080, p95=0.120)
            score = float(100.0 / (1.0 + math.exp(15.5 * (cos_dist - 0.245))))
            return float(np.clip(score, 0.0, 99.0)), {
                "mert_cos_best": round(best_sim, 4),
                "mert_cos_cluster": round(cluster_sim, 4),
                "mert_cos_dist": round(cos_dist, 4),
                "mert_n_refs": int(len(ref_embeddings)),
            }

        p = np.abs(emb.astype(np.float64)) ** 2
        p = p / max(float(np.sum(p)), 1e-12)
        eff_dim = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-12))))))
        score = float(
            np.clip(62.0 + 32.0 * (1.0 / (1.0 + math.exp(-(eff_dim - 210.0) / 55.0))), 0.0, 96.0)
        )
        return score, {"mert_eff_dim": round(eff_dim, 2), "mert_n_refs": 0}


class CLAP48kPAMBackend:
    """Held-out 48 kHz CLAP PAM-Mix antonym scorer & FAD-CLAP manifold evaluator (local-only)."""

    _lock = threading.Lock()
    _model: Any = None
    _processor: Any = None
    _repo_id: str = ""
    _device: str = "cpu"
    _pos_mat: np.ndarray | None = None
    _neg_mat: np.ndarray | None = None
    _emb_cache: ClassVar[OrderedDict[str, np.ndarray]] = OrderedDict()
    _MAX_CACHE = 256

    def __init__(self, max_duration_s: float = 6.0, availability: Any = None) -> None:
        self.max_duration_s = float(max_duration_s)
        self.availability = availability

    def _ensure_loaded(self) -> tuple[Any, Any, np.ndarray, np.ndarray]:
        if self.availability is not None and not self.availability.available:
            raise RuntimeError(
                f"CLAP-48k unavailable: {self.availability.status} ({self.availability.detail})"
            )
        with self._lock:
            if self._model is not None and self._pos_mat is not None and self._neg_mat is not None:
                return self._model, self._processor, self._pos_mat, self._neg_mat
            repo_id = _resolve_local_clap_repo()
            if repo_id is None:
                raise RuntimeError("No locally cached CLAP-48k HF checkpoint found")
            from transformers import ClapModel, ClapProcessor

            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            model = ClapModel.from_pretrained(repo_id, local_files_only=True).to(dev).eval()
            proc = ClapProcessor.from_pretrained(repo_id, local_files_only=True)

            pos_vecs: list[np.ndarray] = []
            neg_vecs: list[np.ndarray] = []
            with torch.no_grad():
                for _, pos_prompts, neg_prompts in PAM_MIX_PROMPT_PAIRS:
                    tp = proc(text=list(pos_prompts), return_tensors="pt", padding=True)
                    tn = proc(text=list(neg_prompts), return_tensors="pt", padding=True)
                    ep = _extract_pooled_tensor(
                        model.get_text_features(**{k: v.to(dev) for k, v in tp.items()})
                    )
                    en = _extract_pooled_tensor(
                        model.get_text_features(**{k: v.to(dev) for k, v in tn.items()})
                    )
                    ep = ep.detach().float()
                    en = en.detach().float()
                    ep = (ep / torch.clamp(ep.norm(dim=-1, keepdim=True), min=1e-12)).mean(dim=0)
                    en = (en / torch.clamp(en.norm(dim=-1, keepdim=True), min=1e-12)).mean(dim=0)
                    ep = ep / torch.clamp(ep.norm(), min=1e-12)
                    en = en / torch.clamp(en.norm(), min=1e-12)
                    pos_vecs.append(ep.cpu().numpy().astype(np.float64))
                    neg_vecs.append(en.cpu().numpy().astype(np.float64))

            CLAP48kPAMBackend._model = model
            CLAP48kPAMBackend._processor = proc
            CLAP48kPAMBackend._repo_id = repo_id
            CLAP48kPAMBackend._device = dev
            CLAP48kPAMBackend._pos_mat = np.stack(pos_vecs, axis=0)
            CLAP48kPAMBackend._neg_mat = np.stack(neg_vecs, axis=0)
            return model, proc, CLAP48kPAMBackend._pos_mat, CLAP48kPAMBackend._neg_mat

    def extract_embedding(self, audio_stereo: np.ndarray, sr: int = 44100) -> np.ndarray:
        """Return 512-d L2-normalized CLAP-48k audio embedding on -14 LUFS matched 48 kHz mono."""
        mono = _loudness_match_mono(audio_stereo, sr)
        n_max = int(round(self.max_duration_s * sr))
        if len(mono) > n_max:
            i0 = (len(mono) - n_max) // 2
            mono = mono[i0 : i0 + n_max]
        wav48 = _resample_1d(mono, sr, 48000)
        key = hashlib.blake2b(wav48.tobytes(), digest_size=16).hexdigest()
        with self._lock:
            cached = self._emb_cache.get(key)
            if cached is not None:
                self._emb_cache.move_to_end(key)
                return cached.copy()

        model, proc, _, _ = self._ensure_loaded()
        inp = proc(audio=wav48, sampling_rate=48000, return_tensors="pt")
        with self._lock, torch.no_grad():
            ao = _extract_pooled_tensor(
                model.get_audio_features(**{k: v.to(self._device) for k, v in inp.items()})
            )
            vec = ao.detach().float().squeeze(0).cpu().numpy().astype(np.float32)

        vec_n = (vec / (float(np.linalg.norm(vec)) + 1e-12)).astype(np.float32)
        with self._lock:
            self._emb_cache[key] = vec_n.copy()
            if len(self._emb_cache) > self._MAX_CACHE:
                self._emb_cache.popitem(last=False)
        return vec_n

    def score_pam_and_manifold(
        self,
        audio_stereo: np.ndarray,
        sr: int = 44100,
        ref_embeddings: Sequence[np.ndarray] | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Score 48 kHz PAM-Mix 8-rubric antonym quality + optional FAD-CLAP manifold similarity (0..100)."""
        emb = self.extract_embedding(audio_stereo, sr=sr).astype(np.float64)
        _, _, pos_mat, neg_mat = self._ensure_loaded()

        # 8-rubric PAM-Mix softmax probabilities (2x weight on mastered_vs_raw to separate pro masters from raw stems)
        diffs = (pos_mat @ emb) - (neg_mat @ emb)
        probs = 1.0 / (1.0 + np.exp(-12.0 * diffs))
        r_weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0], dtype=np.float64)
        pam_prob = float(np.sum(probs * r_weights) / np.sum(r_weights))
        # v3.1 de-saturated logistic calibrated on 30-track pro manifold (p25=0.547, med=0.616, p95=0.690)
        s_pam = float(np.clip(100.0 / (1.0 + math.exp(-8.0 * (pam_prob - 0.30))), 0.0, 99.0))
        rubric_probs = {
            PAM_MIX_PROMPT_PAIRS[i][0]: round(float(probs[i]), 3)
            for i in range(len(PAM_MIX_PROMPT_PAIRS))
        }

        if ref_embeddings is not None and len(ref_embeddings) >= 1:
            r_mat = np.stack([np.asarray(r, dtype=np.float64) for r in ref_embeddings], axis=0)
            r_mat = r_mat / np.maximum(np.linalg.norm(r_mat, axis=1, keepdims=True), 1e-12)
            sims = np.sort(r_mat @ emb)
            best_sim = float(sims[-1])
            top_k = min(3, len(sims))
            cluster_sim = float(np.mean(sims[-top_k:]))
            cos_dist = max(0.0, 1.0 - (0.65 * best_sim + 0.35 * cluster_sim))
            s_man = float(np.clip(100.0 / (1.0 + math.exp(4.5 * (cos_dist - 0.72))), 0.0, 99.0))
            w_pam = 0.52 if len(ref_embeddings) >= 5 else 0.68
            score = float(np.clip(w_pam * s_pam + (1.0 - w_pam) * s_man, 0.0, 99.0))
            return score, {
                "clap_pam_prob": round(pam_prob, 4),
                "clap_pam_score": round(s_pam, 2),
                "clap_cos_best": round(best_sim, 4),
                "clap_cos_dist": round(cos_dist, 4),
                "clap_manifold_score": round(s_man, 2),
                "clap_n_refs": int(len(ref_embeddings)),
                "clap_rubrics": rubric_probs,
            }

        return s_pam, {
            "clap_pam_prob": round(pam_prob, 4),
            "clap_pam_score": round(s_pam, 2),
            "clap_n_refs": 0,
            "clap_rubrics": rubric_probs,
        }


class EnCodec48kStereoBackend:
    """Held-out 48 kHz true-stereo continuous EnCodec latent manifold evaluator (local-only)."""

    _lock = threading.Lock()
    _model: Any = None
    _processor: Any = None
    _device: str = "cpu"
    _emb_cache: ClassVar[OrderedDict[str, np.ndarray]] = OrderedDict()
    _MAX_CACHE = 256

    def __init__(self, max_duration_s: float = 6.0, availability: Any = None) -> None:
        self.max_duration_s = float(max_duration_s)
        self.availability = availability

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self.availability is not None and not self.availability.available:
            raise RuntimeError(
                f"EnCodec-48k unavailable: {self.availability.status} ({self.availability.detail})"
            )
        with self._lock:
            if self._model is not None and self._processor is not None:
                return self._model, self._processor
            from transformers import AutoProcessor, EncodecModel

            dev = "mps" if torch.backends.mps.is_available() else "cpu"
            model = (
                EncodecModel.from_pretrained("facebook/encodec_48khz", local_files_only=True)
                .to(dev)
                .eval()
            )
            proc = AutoProcessor.from_pretrained("facebook/encodec_48khz", local_files_only=True)
            EnCodec48kStereoBackend._model = model
            EnCodec48kStereoBackend._processor = proc
            EnCodec48kStereoBackend._device = dev
            return model, proc

    def extract_embedding(self, audio_stereo: np.ndarray, sr: int = 44100) -> np.ndarray:
        """Return 256-d continuous stereo EnCodec-48k latent summary [mean(128), std(128)]."""
        xs = _loudness_match_stereo(audio_stereo)
        n_max = int(round(self.max_duration_s * sr))
        if len(xs) > n_max:
            i0 = (len(xs) - n_max) // 2
            xs = xs[i0 : i0 + n_max]
        l48 = _resample_1d(xs[:, 0], sr, 48000)
        r48 = _resample_1d(xs[:, 1], sr, 48000)
        st48 = np.ascontiguousarray(np.stack([l48, r48], axis=0), dtype=np.float32)  # (2, N)

        key = hashlib.blake2b(st48.tobytes(), digest_size=16).hexdigest()
        with self._lock:
            cached = self._emb_cache.get(key)
            if cached is not None:
                self._emb_cache.move_to_end(key)
                return cached.copy()

        model, proc = self._ensure_loaded()
        inp = proc(raw_audio=st48, sampling_rate=48000, return_tensors="pt")
        with self._lock, torch.no_grad():
            lat = (
                model.encoder(inp["input_values"].to(self._device)).squeeze(0).detach().float()
            )  # (128, T)
            vec = (
                torch.cat([lat.mean(dim=-1), lat.std(dim=-1)], dim=0)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        with self._lock:
            self._emb_cache[key] = vec.copy()
            if len(self._emb_cache) > self._MAX_CACHE:
                self._emb_cache.popitem(last=False)
        return vec

    def score_against_manifold(
        self,
        audio_stereo: np.ndarray,
        sr: int = 44100,
        ref_embeddings: Sequence[np.ndarray] | None = None,
        ref_std: np.ndarray | None = None,
    ) -> tuple[float, dict[str, Any]]:
        """Score 48 kHz true-stereo waveform naturalness via standardized EnCodec latent distance (0..100)."""
        emb = self.extract_embedding(audio_stereo, sr=sr).astype(np.float64)
        if ref_embeddings is not None and len(ref_embeddings) >= 1:
            r_mat = np.stack([np.asarray(r, dtype=np.float64) for r in ref_embeddings], axis=0)
            if ref_std is not None and len(ref_std) == emb.shape[0]:
                sd = np.maximum(np.asarray(ref_std, dtype=np.float64), 0.15)
            elif len(r_mat) >= 3:
                sd = np.maximum(np.std(r_mat, axis=0), 0.15)
            else:
                sd = np.full_like(emb, 0.65)
            dz = np.sqrt(np.mean(((r_mat - emb[None, :]) / sd[None, :]) ** 2, axis=1))
            dz_sorted = np.sort(dz)
            best_z = float(dz_sorted[0])
            top_k = min(3, len(dz_sorted))
            cluster_z = float(np.mean(dz_sorted[:top_k]))
            z_dist = 0.65 * best_z + 0.35 * cluster_z
            # v3.1 de-saturated sigmoid calibrated strictly on 30-track manifold LOO (p25=0.62, med=0.72, p95=1.04)
            score = float(np.clip(100.0 / (1.0 + math.exp(2.8 * (z_dist - 1.75))), 0.0, 99.0))
            return score, {
                "encodec_z_best": round(best_z, 4),
                "encodec_z_cluster": round(cluster_z, 4),
                "encodec_z_dist": round(z_dist, 4),
                "encodec_n_refs": int(len(ref_embeddings)),
            }

        # Standalone 48 kHz stereo naturalness check: healthy temporal latent spread & channel participation
        std_part = np.abs(emb[128:])
        mean_std = float(np.mean(std_part))
        p = (std_part**2) / max(float(np.sum(std_part**2)), 1e-12)
        eff_ch = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-12))))))
        # Pro stereo masters sit around mean_std ~ 1.4..2.3 and eff_ch ~ 95..124
        std_pen = 18.0 * max(0.0, 1.15 - mean_std) + 12.0 * max(0.0, mean_std - 2.8)
        ch_bonus = 30.0 * (1.0 / (1.0 + math.exp(-(eff_ch - 75.0) / 14.0)))
        score = float(np.clip(65.0 + ch_bonus - std_pen, 0.0, 96.0))
        return score, {
            "encodec_mean_std": round(mean_std, 4),
            "encodec_eff_ch": round(eff_ch, 2),
            "encodec_n_refs": 0,
        }


class HeldOutPerceptualHub:
    """Unified 3/3 held-out perceptual evaluator hub with explicit status & ZERO optimizer fallback."""

    def __init__(
        self,
        enable_neural: bool = True,
        probe_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> None:
        self.enable_neural = bool(enable_neural)
        if probe_fn is None:
            from mix_alchemist.engine.eval_firewall import probe_heldout_backends

            probe_fn = probe_heldout_backends
        self.availability = probe_fn()
        self.mert = (
            MERTv1HeldOutBackend(availability=self.availability["mert_v1_95m"])
            if (enable_neural and self.availability["mert_v1_95m"].available)
            else None
        )
        self.clap = (
            CLAP48kPAMBackend(availability=self.availability["clap_48k_pam"])
            if (enable_neural and self.availability["clap_48k_pam"].available)
            else None
        )
        self.encodec = (
            EnCodec48kStereoBackend(availability=self.availability["encodec_48k_stereo"])
            if (enable_neural and self.availability["encodec_48k_stereo"].available)
            else None
        )

    def availability_report(self) -> dict[str, dict[str, Any]]:
        rep: dict[str, dict[str, Any]] = {}
        for k, av in self.availability.items():
            if not self.enable_neural and k in (
                "mert_v1_95m",
                "clap_48k_pam",
                "encodec_48k_stereo",
            ):
                d = av.to_dict()
                d["available"] = False
                d["status"] = "disabled"
                d["detail"] = "Neural scoring explicitly disabled by caller"
                rep[k] = d
            else:
                rep[k] = av.to_dict()
        return rep

    def score_perceptual(
        self,
        audio_stereo: np.ndarray,
        sr: int = 44100,
        ref_audios: Sequence[np.ndarray] | None = None,
        manifold_refs: dict[str, Any] | None = None,
    ) -> tuple[float | None, dict[str, Any]]:
        """Score using ALL available held-out neural backends (CLAP-48k PAM 40%, MERT 35%, EnCodec-48k 25%)."""
        diag: dict[str, Any] = {"backends_used": [], "backends_skipped": []}
        scores: list[tuple[float, float]] = []
        mrefs = manifold_refs or {}

        # 1) CLAP-48k PAM-Mix (40%)
        if self.clap is not None:
            clap_refs: Sequence[np.ndarray] | None = None
            if ref_audios:
                clap_refs = [self.clap.extract_embedding(ra, sr=sr) for ra in ref_audios]
            elif mrefs.get("clap_48k_pam") is not None:
                clap_refs = mrefs["clap_48k_pam"]
            c_score, c_diag = self.clap.score_pam_and_manifold(
                audio_stereo, sr=sr, ref_embeddings=clap_refs
            )
            scores.append((0.40, c_score))
            diag["backends_used"].append("clap_48k_pam")
            diag["clap_score"] = round(c_score, 2)
            diag.update(c_diag)
        else:
            diag["backends_skipped"].append(
                f"clap_48k_pam:{self.availability['clap_48k_pam'].status}"
            )

        # 2) MERT-v1-95M (35%)
        if self.mert is not None:
            mert_refs: Sequence[np.ndarray] | None = None
            if ref_audios:
                mert_refs = [self.mert.extract_embedding(ra, sr=sr) for ra in ref_audios]
            elif mrefs.get("mert_v1_95m") is not None:
                mert_refs = mrefs["mert_v1_95m"]
            m_score, m_diag = self.mert.score_against_manifold(
                audio_stereo, sr=sr, ref_embeddings=mert_refs
            )
            scores.append((0.35, m_score))
            diag["backends_used"].append("mert_v1_95m")
            diag["mert_score"] = round(m_score, 2)
            diag.update(m_diag)
        else:
            diag["backends_skipped"].append(
                f"mert_v1_95m:{self.availability['mert_v1_95m'].status}"
            )

        # 3) EnCodec-48k Stereo (25%)
        if self.encodec is not None:
            enc_refs: Sequence[np.ndarray] | None = None
            enc_std: np.ndarray | None = None
            if ref_audios:
                enc_refs = [self.encodec.extract_embedding(ra, sr=sr) for ra in ref_audios]
            elif mrefs.get("encodec_48k_stereo") is not None:
                enc_refs = mrefs["encodec_48k_stereo"]
                enc_std = mrefs.get("encodec_std")
            e_score, e_diag = self.encodec.score_against_manifold(
                audio_stereo, sr=sr, ref_embeddings=enc_refs, ref_std=enc_std
            )
            scores.append((0.25, e_score))
            diag["backends_used"].append("encodec_48k_stereo")
            diag["encodec_score"] = round(e_score, 2)
            diag.update(e_diag)
        else:
            diag["backends_skipped"].append(
                f"encodec_48k_stereo:{self.availability['encodec_48k_stereo'].status}"
            )

        if not scores:
            return None, diag
        w_sum = sum(w for w, _ in scores)
        return float(sum(w * s for w, s in scores) / max(w_sum, 1e-12)), diag
