"""Stage-0 "Neutralize / De-clutter First" Diagnostic for REAPER (.rpp) Projects.

Read-only inspection of input `.rpp` bus & Master FX chains before Stage 1/3 mixing:
  - Counts active heavy bus compressors, limiters/clippers, EQs/dynamic-EQs, and
    saturators/wideners on Master and folder/bus tracks.
  - Strictly respects automated `<PARMENV>` / `<PROGRAMENV>` artist FX (never
    modifies or recommends stripping automated artist FX).
  - Emits a typed `NeutralizeAuditReport` quantifying double-processing risk and
    recommending non-destructive Tier-3 neutral-stem stripping when risk is high.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from mix_alchemist.engine.neutral_stem_stripper import (
    TIER_2_BUS_MASTER,
    TIER_3_INNER_STATIC,
    FxSlotClassification,
    StripPlan,
    TrackSummary,
    classify_rpp_fx,
)


def _rx(tokens: str) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(tokens.split()) + r")\b", re.IGNORECASE)


_COMPRESSOR_RX = _rx(
    r"reacomp reaxcomp pro-?c pro-?mb compressor comp 1176 cla-?76 fet\s*comp la-?2a la-?3a "
    r"cla-?2a opto distressor arousor fairchild puigchild vari-?mu shadow\s+hills api\s*2500 "
    r"ssl g-?master bus\s+comp glue dbx\s*160 rcomp rvox c4 c6 mv2 kotelnikov molot presswerk "
    r"mjuc dc8c vulf devil-?loc ott multiband vca_glue_clip scheps_rear_bus mb4_lr4_dyn "
    r"vocal_serial_deess shell_authority bx_townhouse tube-?tech cl\s*1b"
)
_LIMITER_RX = _rx(
    r"realimit pro-?l limiter maximizer maximiser l1 l2 l3 stealth\s+limiter invisible\s+limiter "
    r"elevate oxford\s+limiter barricade clipper kclip standardclip flatline gclip gold\s+clip "
    r"freeclip softclip hardclip loudmax master_lim adaptive_dual_limiter"
)
_EQ_DYN_RX = _rx(
    r"reaeq reafir pro-?q equalizer equaliser eq pultec eqp-?1a meq-?5 maag kirchhoff crave\s+eq "
    r"tdr\s+nova nova slickeq f6 q10 q8 q4 q3 q2 req h-?eq puigtec api\s*550\w? api\s*560 "
    r"neve\s*1073 1073 1081 soothe\d? spiff gullfoss smooth\s+operator dseq "
    r"de-?ess(?:er)? pro-?ds sibilance spectral_tilt auditory_unmask tonal_fizz diff_soothe "
    r"dyn_lowmid elliptical_ms_eq bark_unmask_eq sub_pocket_sc kick_bass_apf djent_lowend"
)
_SAT_WIDE_RX = _rx(
    r"saturator saturation saturn radiator black\s+box hg-?2 tape j37 kramer "
    r"studer atr-?102 oxide vtm vcc vmr virtual\s+tape virtual\s+mix\s+rack console nls "
    r"britchannel inflator band_inflator exciter fresh\s+air revival sub_contour "
    r"ferox reelbus satin widener imager s1\s+imager wider stereoizer sidewidener "
    r"stereoenhancer stereo\s+enhancer msed mid-?side banded_ms mono\s+maker basslane "
    r"stereo\s+width bx_stereomaker bx_digital bx_console bx_masterdesk console_bus_sat "
    r"hf_air_exciter velvet_quad_widener ms_tube_side_sculpt"
)


def _fx_label(fx: FxSlotClassification) -> str:
    return " ".join(p for p in (fx.name, fx.custom_name, fx.js_path) if p).strip()


def _is_automated(fx: FxSlotClassification) -> bool:
    return int(fx.parmenv_count) > 0 or int(fx.programenv_count) > 0


def _classify_heavy_role(fx: FxSlotClassification) -> str:
    txt = _fx_label(fx)
    if _LIMITER_RX.search(txt):
        return "limiter"
    if _COMPRESSOR_RX.search(txt):
        return "compressor"
    if _EQ_DYN_RX.search(txt):
        return "eq_dyn"
    if _SAT_WIDE_RX.search(txt):
        return "sat_wide"
    return "other"


@dataclass(frozen=True)
class BusFxFinding:
    """Structured Stage-0 audit summary for one Master or bus track."""

    track_idx: int
    track_name: str
    is_master: bool
    total_active_fx: int
    heavy_compressors: int
    heavy_limiters: int
    heavy_eqs: int
    heavy_saturators: int
    automated_protected_fx: int
    strippable_tier2_fx: int
    fx_names_heavy: tuple[str, ...] = ()
    fx_names_protected: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NeutralizeAuditReport:
    """Structured Stage-0 double-processing & Tier-3 neutralization diagnostic report."""

    src_path: str
    is_rpp: bool
    track_count: int
    bus_track_count: int
    total_active_fx: int
    active_bus_master_fx: int
    heavy_bus_compressors: int
    heavy_bus_limiters: int
    heavy_bus_eqs: int
    heavy_bus_saturators: int
    strippable_tier2_count: int
    strippable_tier3_leaf_count: int
    protected_automated_fx_count: int
    protected_automated_slots: tuple[dict[str, Any], ...]
    double_processing_risk: str  # "low" | "medium" | "high"
    risk_score: float
    recommend_tier3_strip: bool
    already_neutral: bool
    recommended_command: str
    findings: tuple[BusFxFinding, ...]
    summary_lines: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "src_path": self.src_path,
            "is_rpp": self.is_rpp,
            "track_count": self.track_count,
            "bus_track_count": self.bus_track_count,
            "total_active_fx": self.total_active_fx,
            "active_bus_master_fx": self.active_bus_master_fx,
            "heavy_bus_compressors": self.heavy_bus_compressors,
            "heavy_bus_limiters": self.heavy_bus_limiters,
            "heavy_bus_eqs": self.heavy_bus_eqs,
            "heavy_bus_saturators": self.heavy_bus_saturators,
            "strippable_tier2_count": self.strippable_tier2_count,
            "strippable_tier3_leaf_count": self.strippable_tier3_leaf_count,
            "protected_automated_fx_count": self.protected_automated_fx_count,
            "protected_automated_slots": [dict(s) for s in self.protected_automated_slots],
            "double_processing_risk": self.double_processing_risk,
            "risk_score": self.risk_score,
            "recommend_tier3_strip": self.recommend_tier3_strip,
            "already_neutral": self.already_neutral,
            "recommended_command": self.recommended_command,
            "findings": [f.to_dict() for f in self.findings],
            "summary_lines": list(self.summary_lines),
        }


def _audit_bus_track(tr: TrackSummary) -> tuple[BusFxFinding | None, list[dict[str, Any]]]:
    active_cnt = comp_cnt = lim_cnt = eq_cnt = sat_cnt = auto_cnt = t2_cnt = 0
    heavy_names: list[str] = []
    prot_names: list[str] = []
    prot_slots: list[dict[str, Any]] = []
    for fx in tr.fx_slots:
        if _is_automated(fx):
            auto_cnt += 1
            prot_names.append(fx.name or fx.custom_name or f"slot#{fx.slot_idx}")
            prot_slots.append(
                {
                    "track_idx": int(tr.track_idx),
                    "track_name": str(tr.name),
                    "slot_idx": int(fx.slot_idx),
                    "name": str(fx.name or fx.custom_name),
                    "parmenv_count": int(fx.parmenv_count),
                    "programenv_count": int(fx.programenv_count),
                    "tier_name": str(fx.tier_name),
                }
            )
            continue
        if fx.was_bypassed or fx.was_offline:
            continue
        active_cnt += 1
        if fx.tier_name == TIER_2_BUS_MASTER:
            t2_cnt += 1
        role = _classify_heavy_role(fx)
        if role == "limiter":
            lim_cnt += 1
            heavy_names.append(f"[LIM] {fx.name}")
        elif role == "compressor":
            comp_cnt += 1
            heavy_names.append(f"[COMP] {fx.name}")
        elif role == "eq_dyn":
            eq_cnt += 1
            heavy_names.append(f"[EQ] {fx.name}")
        elif role == "sat_wide":
            sat_cnt += 1
            heavy_names.append(f"[SAT/MS] {fx.name}")

    if active_cnt == 0 and auto_cnt == 0:
        return None, prot_slots
    return (
        BusFxFinding(
            track_idx=int(tr.track_idx),
            track_name=str(tr.name),
            is_master=bool(tr.is_master),
            total_active_fx=active_cnt,
            heavy_compressors=comp_cnt,
            heavy_limiters=lim_cnt,
            heavy_eqs=eq_cnt,
            heavy_saturators=sat_cnt,
            automated_protected_fx=auto_cnt,
            strippable_tier2_fx=t2_cnt,
            fx_names_heavy=tuple(heavy_names),
            fx_names_protected=tuple(prot_names),
        ),
        prot_slots,
    )


def audit_strip_plan_neutralize(plan: StripPlan) -> NeutralizeAuditReport:
    """Build a `NeutralizeAuditReport` from a read-only `StripPlan`."""
    total_active = active_bus_master = 0
    heavy_comp = heavy_lim = heavy_eq = heavy_sat = 0
    strippable_t2 = strippable_t3_leaf = 0
    protected_slots: list[dict[str, Any]] = []
    findings: list[BusFxFinding] = []

    for tr in plan.tracks:
        if tr.is_master or tr.is_bus:
            finding, p_slots = _audit_bus_track(tr)
            protected_slots.extend(p_slots)
            if finding is not None:
                findings.append(finding)
                active_bus_master += finding.total_active_fx
                total_active += finding.total_active_fx
                heavy_comp += finding.heavy_compressors
                heavy_lim += finding.heavy_limiters
                heavy_eq += finding.heavy_eqs
                heavy_sat += finding.heavy_saturators
                strippable_t2 += finding.strippable_tier2_fx
        else:
            for fx in tr.fx_slots:
                if _is_automated(fx):
                    protected_slots.append(
                        {
                            "track_idx": int(tr.track_idx),
                            "track_name": str(tr.name),
                            "slot_idx": int(fx.slot_idx),
                            "name": str(fx.name or fx.custom_name),
                            "parmenv_count": int(fx.parmenv_count),
                            "programenv_count": int(fx.programenv_count),
                            "tier_name": str(fx.tier_name),
                        }
                    )
                    continue
                if fx.was_bypassed or fx.was_offline:
                    continue
                total_active += 1
                if fx.tier_name == TIER_3_INNER_STATIC:
                    strippable_t3_leaf += 1
                elif fx.tier_name == TIER_2_BUS_MASTER:
                    strippable_t2 += 1

    master_lim = sum(f.heavy_limiters for f in findings if f.is_master)
    risk_raw = (
        35.0 * master_lim
        + 25.0 * max(0, heavy_lim - master_lim)
        + 15.0 * heavy_comp
        + 8.0 * heavy_eq
        + 8.0 * heavy_sat
        + min(20.0, 2.0 * strippable_t3_leaf)
    )
    risk_score = round(min(100.0, float(risk_raw)), 2)

    if risk_score >= 40.0 or (heavy_lim >= 1 and heavy_comp >= 1) or strippable_t2 >= 4:
        risk_level = "high"
    elif risk_score >= 18.0 or strippable_t2 >= 2:
        risk_level = "medium"
    else:
        risk_level = "low"

    recommend_t3 = bool(risk_level == "high" or (strippable_t2 >= 3 and strippable_t3_leaf >= 3))
    already_neutral = bool(strippable_t2 == 0 and strippable_t3_leaf == 0)

    src_p = Path(plan.src_rpp)
    out_hint = src_p.with_name(f"{src_p.stem}_neutral_t3.rpp")
    rec_cmd = f'run_py.sh neutral_stem_stripper.py --rpp "{src_p}" --out-rpp "{out_hint}" --tier 3'

    lines = [
        f"Stage-0 Neutralize Audit [{risk_level.upper()} risk={risk_score:.1f}/100] {src_p.name}",
        (
            f"  Bus/Master heavy FX: comp={heavy_comp}, lim={heavy_lim}, eq={heavy_eq}, sat/ms={heavy_sat} "
            f"(strippable T2={strippable_t2}, T3 leaf={strippable_t3_leaf})"
        ),
        (
            f"  Protected automated artist FX (<PARMENV>/<PROGRAMENV>): "
            f"{len(protected_slots)} (NEVER touched)"
        ),
        (
            "  Recommendation: STRIP TO TIER-3 NEUTRAL STEMS before mixing (high double-processing risk)"
            if recommend_t3
            else (
                "  Recommendation: Already neutral/clean — proceed directly to Stage 1-3"
                if already_neutral
                else "  Recommendation: Moderate bus FX — optional Tier-2/3 strip or proceed with --raw-strip"
            )
        ),
    ]
    for f in findings[:5]:
        if f.fx_names_heavy:
            tag = "Master" if f.is_master else f"T{f.track_idx} {f.track_name}"
            lines.append(f"  - {tag}: {', '.join(f.fx_names_heavy[:4])}")

    return NeutralizeAuditReport(
        src_path=str(plan.src_rpp),
        is_rpp=True,
        track_count=int(plan.track_count),
        bus_track_count=int(plan.bus_track_count),
        total_active_fx=int(total_active),
        active_bus_master_fx=int(active_bus_master),
        heavy_bus_compressors=int(heavy_comp),
        heavy_bus_limiters=int(heavy_lim),
        heavy_bus_eqs=int(heavy_eq),
        heavy_bus_saturators=int(heavy_sat),
        strippable_tier2_count=int(strippable_t2),
        strippable_tier3_leaf_count=int(strippable_t3_leaf),
        protected_automated_fx_count=len(protected_slots),
        protected_automated_slots=tuple(protected_slots),
        double_processing_risk=risk_level,
        risk_score=risk_score,
        recommend_tier3_strip=recommend_t3,
        already_neutral=already_neutral,
        recommended_command=rec_cmd,
        findings=tuple(findings),
        summary_lines=tuple(lines),
    )


def audit_rpp_neutralize(rpp_path: str | Path) -> NeutralizeAuditReport:
    """Read-only Stage-0 bus/master FX audit of a REAPER `.rpp` project."""
    plan = classify_rpp_fx(rpp_path)
    return audit_strip_plan_neutralize(plan)


def audit_input_neutralize(
    input_path: str | Path,
    *,
    src_rpp: str | Path | None = None,
) -> NeutralizeAuditReport:
    """Audit either a `.rpp` file or a raw multitrack WAV directory."""
    cand_rpp = Path(src_rpp).expanduser().resolve() if src_rpp is not None else None
    inp = Path(input_path).expanduser().resolve()
    if cand_rpp is not None and cand_rpp.is_file() and cand_rpp.suffix.lower() == ".rpp":
        return audit_rpp_neutralize(cand_rpp)
    if inp.is_file() and inp.suffix.lower() == ".rpp":
        return audit_rpp_neutralize(inp)
    return NeutralizeAuditReport(
        src_path=str(inp),
        is_rpp=False,
        track_count=0,
        bus_track_count=0,
        total_active_fx=0,
        active_bus_master_fx=0,
        heavy_bus_compressors=0,
        heavy_bus_limiters=0,
        heavy_bus_eqs=0,
        heavy_bus_saturators=0,
        strippable_tier2_count=0,
        strippable_tier3_leaf_count=0,
        protected_automated_fx_count=0,
        protected_automated_slots=(),
        double_processing_risk="low",
        risk_score=0.0,
        recommend_tier3_strip=False,
        already_neutral=True,
        recommended_command="",
        findings=(),
        summary_lines=(
            f"Stage-0 Neutralize Audit [LOW risk=0.0/100] {inp.name} (raw stem directory)",
            "  Recommendation: Already neutral raw stems — proceed directly to Stage 1-3",
        ),
    )


def format_neutralize_preview(report: NeutralizeAuditReport) -> str:
    """Render compact (`<= 12` lines) Stage-0 neutralization preview summary."""
    return "\n".join(report.summary_lines[:12])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="stage0_neutralize_audit",
        description="Stage-0 read-only .rpp bus/master FX de-clutter & Tier-3 neutralization audit.",
    )
    p.add_argument(
        "--rpp", type=Path, required=True, help="Input REAPER .rpp file to inspect read-only."
    )
    p.add_argument("--out-json", type=Path, default=None, help="Optional JSON report output path.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ns = build_parser().parse_args(argv)
    rep = audit_rpp_neutralize(ns.rpp)
    if ns.out_json is not None:
        ns.out_json.parent.mkdir(parents=True, exist_ok=True)
        ns.out_json.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    print(format_neutralize_preview(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
