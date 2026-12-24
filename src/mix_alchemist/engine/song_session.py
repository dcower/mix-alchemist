"""Universal Song Ingest (`.rpp` + `.wav`/`.flac` folders), Auto-Segmentation & Real-LUFS Re-Stratification."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import soundfile as sf
from reaper_kit.render import renderer as hfm

from mix_alchemist.engine.session_ingest import _AUDIO_EXTENSIONS as _AUDIO_EXTENSIONS
from mix_alchemist.engine.session_ingest import _BASS_DI_RE as _BASS_DI_RE
from mix_alchemist.engine.session_ingest import _CYMB_RE as _CYMB_RE
from mix_alchemist.engine.session_ingest import _GTR_DIST_RE as _GTR_DIST_RE
from mix_alchemist.engine.session_ingest import _GTR_LR_CHILD_RE as _GTR_LR_CHILD_RE
from mix_alchemist.engine.session_ingest import _GTR_NOT_RHY_RE as _GTR_NOT_RHY_RE
from mix_alchemist.engine.session_ingest import _GTR_RHY_RE as _GTR_RHY_RE
from mix_alchemist.engine.session_ingest import _KEY_FINE_ROLES as _KEY_FINE_ROLES
from mix_alchemist.engine.session_ingest import _KICK_RE as _KICK_RE
from mix_alchemist.engine.session_ingest import _OH_RE as _OH_RE
from mix_alchemist.engine.session_ingest import _ROLE_NAME_RULES as _ROLE_NAME_RULES
from mix_alchemist.engine.session_ingest import _SNARE_RE as _SNARE_RE
from mix_alchemist.engine.session_ingest import _SUB_EXCLUDE_RE as _SUB_EXCLUDE_RE
from mix_alchemist.engine.session_ingest import _SUB_SYNTH_RE as _SUB_SYNTH_RE
from mix_alchemist.engine.session_ingest import CANONICAL_BUS_ROLES as CANONICAL_BUS_ROLES
from mix_alchemist.engine.session_ingest import FINE_TO_COARSE_ROLE as FINE_TO_COARSE_ROLE
from mix_alchemist.engine.session_ingest import (
    _classify_from_fingerprint as _classify_from_fingerprint,
)
from mix_alchemist.engine.session_ingest import (
    _deduplicate_redundant_parent_buses as _deduplicate_redundant_parent_buses,
)
from mix_alchemist.engine.session_ingest import _invert_orig_to_tid as _invert_orig_to_tid
from mix_alchemist.engine.session_ingest import _match_name_role as _match_name_role
from mix_alchemist.engine.session_ingest import (
    _refine_roles_with_demucs as _refine_roles_with_demucs,
)
from mix_alchemist.engine.session_ingest import (
    _resolve_graph_roles_and_buses as _resolve_graph_roles_and_buses,
)
from mix_alchemist.engine.session_ingest import classify_stem_role as classify_stem_role
from mix_alchemist.engine.session_ingest import discover_sub_bus_tracks as discover_sub_bus_tracks
from mix_alchemist.engine.session_sections import SectionWindow as SectionWindow
from mix_alchemist.engine.session_sections import _auto_segment_graph as _auto_segment_graph
from mix_alchemist.engine.session_sections import _infer_graph_duration_s as _infer_graph_duration_s
from mix_alchemist.engine.session_sections import _sample_stem_envelopes as _sample_stem_envelopes
from mix_alchemist.engine.session_sections import (
    calibrate_premaster_strata as calibrate_premaster_strata,
)
from mix_alchemist.engine.session_sections import restratify_sections as restratify_sections
from mix_alchemist.engine.universal_freeze import _analyze_day0_hygiene

_LOG = logging.getLogger(__name__)


@dataclass
class SongSession:
    """Universal representation of a song ready for automated hillclimbing."""

    song_name: str
    mode: str
    base_graph: hfm.Graph
    src_rpp: Path | None
    role_map: dict[int, str]
    bus_tracks: dict[str, int]
    sections_opt: list[SectionWindow]
    sections_holdout: list[SectionWindow]
    hotspots: list[SectionWindow]
    hygiene_ops: list[dict[str, Any]]
    protected_fx: list[dict[str, Any]]
    duration_s: float
    sr: int
    coarse_role_map: dict[int, str] = field(default_factory=dict)
    hygiene_report: dict[str, Any] = field(default_factory=dict)
    rpp_hygiene_ops: list[dict[str, Any]] = field(default_factory=list)
    sub_bus_tracks: dict[str, int] = field(default_factory=dict)
    non_trivial_stem_ids: list[int] = field(default_factory=list)
    stem_peak_window_s: dict[int, tuple[float, float]] = field(default_factory=dict)

    def all_sections(self) -> list[SectionWindow]:
        return sorted(self.sections_opt + self.sections_holdout, key=lambda s: s.start_s)

    def core_bus_track_ids(self) -> set[int]:
        out: set[int] = {0} | {
            int(tid)
            for r, tid in self.bus_tracks.items()
            if r in CANONICAL_BUS_ROLES
            or r in ("master", "parallel_drums", "rhythm_guitars", "bass_amp", "bass_di")
        }
        t2a = _invert_orig_to_tid(self.base_graph)
        for pt in {
            int(tr["parent"])
            for tr in self.base_graph.tracks.values()
            if int(tr.get("parent") or 0) > 0
        }:
            if pt in t2a and not any(
                tok in str(self.base_graph.tracks[pt].get("name", "")).lower()
                for tok in ("reverb", "delay")
            ):
                out.add(t2a[pt])
        return out

    def track_for_role(self, role: str) -> int | None:
        if role == "master":
            return 0
        if role in self.bus_tracks:
            return int(self.bus_tracks[role])
        if role in self.sub_bus_tracks:
            return int(self.sub_bus_tracks[role])
        coarse = FINE_TO_COARSE_ROLE.get(role)
        return int(self.bus_tracks[coarse]) if (coarse and coarse in self.bus_tracks) else None

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "song_name": self.song_name,
            "mode": self.mode,
            "src_rpp": str(self.src_rpp) if self.src_rpp else None,
            "duration_s": round(float(self.duration_s), 3),
            "sr": int(self.sr),
            "bus_tracks": dict(self.bus_tracks),
            "sub_bus_tracks": dict(self.sub_bus_tracks),
            "role_map": {str(k): v for k, v in sorted(self.role_map.items())},
            "coarse_role_map": {str(k): v for k, v in sorted(self.coarse_role_map.items())},
            "sections_opt": [s.to_dict() for s in self.sections_opt],
            "sections_holdout": [s.to_dict() for s in self.sections_holdout],
            "hotspots": [s.to_dict() for s in self.hotspots],
            "hygiene_ops": list(self.hygiene_ops),
            "rpp_hygiene_ops": list(self.rpp_hygiene_ops),
            "protected_fx_count": len(self.protected_fx),
            "hygiene_report": self.hygiene_report,
        }

    @classmethod
    def _finalize(
        cls,
        *,
        song_name: str,
        mode: str,
        g: hfm.Graph,
        src_rpp: Path | None,
        rpp_path: Path | None,
        role_map: dict[int, str],
        coarse_map: dict[int, str],
        bus_tracks: dict[str, int],
        duration_s: float,
        sr: int,
        run_hygiene: bool,
        auto_segment: bool,
        win_s: float | None,
        segment_mode: str,
        n_opt: int | None,
        n_holdout: int | None,
        n_hotspots: int | None,
    ) -> SongSession:
        prot, hyg_ops, rpp_hyg, hyg_rep = (
            _analyze_day0_hygiene(
                g=g,
                role_map=role_map,
                coarse_map=coarse_map,
                bus_tracks=bus_tracks,
                src_rpp=src_rpp,
                rpp_path=rpp_path,
                duration_s=duration_s,
            )
            if run_hygiene
            else ([], [], [], {})
        )
        cov_meta: dict[str, Any] = {}
        s_opt, s_hold, hs = (
            _auto_segment_graph(
                g,
                coarse_map,
                role_map,
                duration_s,
                win_s=win_s,
                segment_mode=segment_mode,
                n_opt=n_opt,
                n_holdout=n_holdout,
                n_hotspots=n_hotspots,
                coverage_out=cov_meta,
            )
            if auto_segment
            else ([], [], [])
        )
        return cls(
            song_name,
            mode,
            g,
            src_rpp,
            role_map,
            bus_tracks,
            s_opt,
            s_hold,
            hs,
            hyg_ops,
            prot,
            duration_s,
            int(sr),
            coarse_map,
            hyg_rep,
            rpp_hyg,
            discover_sub_bus_tracks(g, role_map, coarse_map, bus_tracks),
            list(cov_meta.get("non_trivial_stem_ids") or ()),
            dict(cov_meta.get("stem_peak_window_s") or {}),
        )

    @classmethod
    def from_frozen_rpp(
        cls,
        rpp_path: str | Path,
        src_rpp: str | Path | None = None,
        song_name: str | None = None,
        *,
        use_demucs_roles: bool = False,
        run_hygiene: bool = True,
        auto_segment: bool = True,
        cache_dir: str | Path | None = None,
        win_s: float | None = None,
        segment_mode: str = "release",
        n_opt: int | None = None,
        n_holdout: int | None = None,
        n_hotspots: int | None = None,
    ) -> SongSession:
        rpp_p = Path(rpp_path).expanduser().resolve()
        if not rpp_p.exists():
            raise FileNotFoundError(f"Frozen RPP not found: {rpp_p}")
        g = hfm.Graph.from_rpp(rpp_p, cache_dir=cache_dir)
        mapped_tids = set(g.orig_to_tid.values())
        has_unmapped_root = any(
            int(tr.get("parent") or 0) == 0 and int(tid) not in mapped_tids
            for tid, tr in g.tracks.items()
        )
        if not g.orig_to_tid or has_unmapped_root:
            g.orig_to_tid = {int(tid): int(tid) for tid in g.tracks}
        else:
            by_par: dict[int, list[int]] = {}
            for tid, tr in sorted(g.tracks.items()):
                if int(tid) not in mapped_tids and tr.get("stem") and not tr.get("muted"):
                    by_par.setdefault(int(tr.get("parent") or 0), []).append(int(tid))
            for kids in by_par.values():
                if len(kids) >= 2 and not (
                    len(kids) == 2
                    and all(
                        re.search(r"_[lr]$", str(g.tracks[k].get("name", "")).strip(), re.I)
                        for k in kids
                    )
                ):
                    for k in kids:
                        g.orig_to_tid[10000 + int(k)] = int(k)
        is_remapped = len(g.orig_to_tid) > 0 and any(k != v for k, v in g.orig_to_tid.items())
        res_src = (
            Path(src_rpp).expanduser().resolve()
            if src_rpp is not None
            else (None if is_remapped else rpp_p)
        )
        dur_s = float(g.song_len) if g.song_len > 0.0 else _infer_graph_duration_s(g)
        if g.song_len <= 0.0:
            g.song_len = dur_s
        rm, cm, bt = _resolve_graph_roles_and_buses(
            g, use_demucs_roles=use_demucs_roles, duration_s=dur_s
        )
        return cls._finalize(
            song_name=song_name or rpp_p.stem.replace("_frozen_native", "").replace("_frozen", ""),
            mode="frozen_rpp",
            g=g,
            src_rpp=res_src,
            rpp_path=rpp_p,
            role_map=rm,
            coarse_map=cm,
            bus_tracks=bt,
            duration_s=dur_s,
            sr=g.sr,
            run_hygiene=run_hygiene,
            auto_segment=auto_segment,
            win_s=win_s,
            segment_mode=segment_mode,
            n_opt=n_opt,
            n_holdout=n_holdout,
            n_hotspots=n_hotspots,
        )

    @classmethod
    def from_wav_dir(
        cls,
        wav_dir: str | Path,
        song_name: str | None = None,
        *,
        sr: int | None = None,
        use_demucs_roles: bool = False,
        run_hygiene: bool = True,
        auto_segment: bool = True,
        win_s: float | None = None,
        segment_mode: str = "release",
        n_opt: int | None = None,
        n_holdout: int | None = None,
        n_hotspots: int | None = None,
    ) -> SongSession:
        wdir = Path(wav_dir).expanduser().resolve()
        if not wdir.is_dir():
            raise FileNotFoundError(f"Stem directory not found: {wdir}")
        stems = sorted(
            p
            for p in wdir.iterdir()
            if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in _AUDIO_EXTENSIONS
        )
        if not stems:
            raise ValueError(f"No audio stems ({sorted(_AUDIO_EXTENSIONS)}) found in {wdir}")
        infos, sr_cnt, max_dur = [], {}, 0.0
        for p in stems:
            info = sf.info(str(p))
            s_sr, s_dur = int(info.samplerate), float(info.frames) / max(1, int(info.samplerate))
            infos.append((p, s_sr, s_dur))
            sr_cnt[s_sr] = sr_cnt.get(s_sr, 0) + 1
            max_dur = max(max_dur, s_dur)
        chosen_sr = int(sr) if sr is not None else max(sr_cnt.items(), key=lambda kv: kv[1])[0]
        infos, dropped_buses = _deduplicate_redundant_parent_buses(infos, chosen_sr)
        max_dur = max((d for _, _, d in infos), default=max_dur)
        leaves = [
            {"path": p, "name": p.stem, "fine": fr, "coarse": cr}
            for p, s_sr, s_dur in infos
            for fr, cr, _, _ in [
                classify_stem_role(p.stem, audio_path=p, duration_s=s_dur, sr=s_sr)
            ]
        ]
        g = hfm.Graph()
        g.sr, g.song_t0, g.song_len, g.master, g.sends = (
            chosen_sr,
            0.0,
            max_dur,
            {"vol": 1.0, "volenv": None, "fx": []},
            [],
        )
        bt, rm, cm, next_tid, c2b = {"master": 0}, {0: "master"}, {0: "master"}, 1, {}

        def _mk(nm, par, st):
            return {
                "name": nm,
                "parent": par,
                "vol": 1.0,
                "pan": 0.0,
                "muted": False,
                "mainsend": True,
                "nchan": 2,
                "stem": st,
                "stem_pos": 0.0,
                "volenv": None,
                "panenv": None,
                "fx": [],
            }

        for cr in [r for r in CANONICAL_BUS_ROLES if any(s["coarse"] == r for s in leaves)]:
            b = next_tid
            next_tid += 1
            g.tracks[b] = _mk(f"Bus: {cr.capitalize()}", 0, None)
            g.orig_to_tid[b] = b
            c2b[cr] = bt[cr] = b
            rm[b] = cm[b] = cr
        for s in leaves:
            leaf_tid = next_tid
            next_tid += 1
            g.tracks[leaf_tid] = _mk(s["name"], c2b[s["coarse"]], str(s["path"]))
            g.orig_to_tid[leaf_tid] = leaf_tid
            rm[leaf_tid], cm[leaf_tid] = s["fine"], s["coarse"]
            if s["fine"] not in bt and s["fine"] != s["coarse"]:
                bt[s["fine"]] = leaf_tid
        if use_demucs_roles:
            _refine_roles_with_demucs(g, rm, cm, bt, max_dur)
        sess = cls._finalize(
            song_name=song_name or wdir.name,
            mode="wav_dir",
            g=g,
            src_rpp=None,
            rpp_path=None,
            role_map=rm,
            coarse_map=cm,
            bus_tracks=bt,
            duration_s=max_dur,
            sr=chosen_sr,
            run_hygiene=run_hygiene,
            auto_segment=auto_segment,
            win_s=win_s,
            segment_mode=segment_mode,
            n_opt=n_opt,
            n_holdout=n_holdout,
            n_hotspots=n_hotspots,
        )
        sess.hygiene_report["dropped_redundant_buses"] = dropped_buses
        return sess
