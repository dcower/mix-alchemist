"""Auto-generated, code-synced Differentiable DSP Signal Chain SVG generator.

Renders the live AST-introspected `DspChainSpec` (via `dsp_chain_introspect.py`)
into a Distill.pub / NeurIPS-grade vector SVG (`alchemist_2_dsp_chain.svg`) and
optionally injects it into `docs/alchemist_2_figure1.html`, syncing both files to
`iterations/` in <0.5s.
"""

from __future__ import annotations

import argparse
import html
import shutil
from collections.abc import Sequence
from pathlib import Path

from mix_alchemist.reporting.dsp_chain_introspect import (
    HC_DIR,
    SOURCE_FILES,
    ControlFieldInfo,
    DspChainSpec,
    DspModuleInfo,
    LeafOpInfo,
    MasterPluginInfo,
    UnmaskEdgeInfo,
    introspect_dsp_chain,
)

DOCS_DIR = HC_DIR / "docs"
ITERS_DIR = HC_DIR.parents[1] / "iterations"

DEFAULT_SVG_OUT = DOCS_DIR / "alchemist_2_dsp_chain.svg"
DEFAULT_SVG_SYNC = ITERS_DIR / "alchemist_2_dsp_chain.svg"
DEFAULT_HTML_DOC = DOCS_DIR / "alchemist_2_figure1.html"
DEFAULT_HTML_SYNC = ITERS_DIR / "alchemist_2_figure1.html"

INJECT_START = "<!-- DSP_CHAIN_AUTO_SVG_START -->"
INJECT_END = "<!-- DSP_CHAIN_AUTO_SVG_END -->"

_DOMAIN_STYLE: dict[str, dict[str, str]] = {
    "freq": {
        "short": "FREQ X(\u03c9)",
        "accent": "#7C3AED",
        "bg": "#F5F3FF",
        "pill_bg": "#EDE9FE",
        "border": "#C4B5FD",
        "text": "#5B21B6",
    },
    "time": {
        "short": "TIME x(t)",
        "accent": "#D97706",
        "bg": "#FFFBEB",
        "pill_bg": "#FEF3C7",
        "border": "#FCD34D",
        "text": "#92400E",
    },
    "hybrid": {
        "short": "HYBRID",
        "accent": "#0F766E",
        "bg": "#F0FDFA",
        "pill_bg": "#CCFBF1",
        "border": "#5EEAD4",
        "text": "#0F766E",
    },
}

__all__ = [
    "DEFAULT_HTML_DOC",
    "DEFAULT_HTML_SYNC",
    "DEFAULT_SVG_OUT",
    "DEFAULT_SVG_SYNC",
    "HC_DIR",
    "INJECT_END",
    "INJECT_START",
    "SOURCE_FILES",
    "ControlFieldInfo",
    "DspChainSpec",
    "DspModuleInfo",
    "LeafOpInfo",
    "MasterPluginInfo",
    "UnmaskEdgeInfo",
    "generate_and_sync",
    "inject_svg_into_html",
    "introspect_dsp_chain",
    "render_dsp_chain_svg",
]


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _domain_pill(x: float, y: float, domain: str, *, w: float = 68.0, h: float = 15.0) -> str:
    st = _DOMAIN_STYLE[domain]
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{h / 2:.1f}" '
        f'fill="{st["pill_bg"]}" stroke="{st["accent"]}" stroke-width="0.9"/>'
        f'<text x="{x + w / 2:.1f}" y="{y + h * 0.70:.1f}" text-anchor="middle" '
        f'class="dspc-dom" fill="{st["text"]}">{_esc(st["short"])}</text>'
    )


def _render_stage1_col(spec: DspChainSpec, x: float, y: float, w: float, col_h: float) -> list[str]:
    out: list[str] = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{col_h}" rx="8" class="dspc-panel"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="8" fill="#EFF6FF"/>',
        f'<rect x="{x}" y="{y + 24}" width="{w}" height="10" fill="#EFF6FF"/>',
        f'<line x1="{x}" y1="{y + 34}" x2="{x + w}" y2="{y + 34}" stroke="#BFDBFE" stroke-width="0.9"/>',
        f'<text x="{x + 12}" y="{y + 15}" class="dspc-stage-hdr" fill="#1E3A5F">STAGE 1 \u00b7 PER-STEM LEAF STRIP</text>',
        f'<text x="{x + 12}" y="{y + 28}" class="dspc-sub" fill="#475569">K = 2..64 stems \u00b7 DiffMixGraph leaf chain</text>',
    ]

    cy = y + 46.0
    out.append(f'<rect x="{x + 14}" y="{cy}" width="{w - 28}" height="28" rx="5" fill="#1E3A5F"/>')
    out.append(
        f'<text x="{x + w / 2}" y="{cy + 18}" text-anchor="middle" class="dspc-pill-w">'
        f"Raw Multitrack Stems  x[1:K] \u2208 R^(K\u00d7S\u00d72\u00d7N)</text>"
    )
    cy += 28.0

    foot_y = y + col_h - 86.0
    n_ops = len(spec.leaf_ops)
    avail = (foot_y - 16.0) - cy
    card_h = 88.0
    gap = max(18.0, (avail - n_ops * card_h) / max(1, n_ops))
    for op in spec.leaf_ops:
        out.append(
            f'<line x1="{x + w / 2}" y1="{cy:.1f}" x2="{x + w / 2}" y2="{cy + gap - 3:.1f}" '
            f'stroke="#1E3A5F" stroke-width="1.6" marker-end="url(#dspc-arr-navy)"/>'
        )
        cy += gap
        st = _DOMAIN_STYLE[op.domain]
        cx, cw = x + 12.0, w - 24.0
        out.extend(
            [
                f'<rect x="{cx}" y="{cy:.1f}" width="{cw}" height="{card_h}" rx="6" fill="#FFFFFF" stroke="{st["border"]}" stroke-width="1.15"/>',
                f'<rect x="{cx}" y="{cy:.1f}" width="4.5" height="{card_h}" rx="2.2" fill="{st["accent"]}"/>',
                f'<rect x="{cx + 4.5}" y="{cy + 0.5:.1f}" width="{cw - 5}" height="23" rx="5" fill="{st["bg"]}"/>',
                f'<line x1="{cx + 4.5}" y1="{cy + 23.5:.1f}" x2="{cx + cw}" y2="{cy + 23.5:.1f}" stroke="{st["border"]}" stroke-width="0.7"/>',
                f'<text x="{cx + 12}" y="{cy + 15.5:.1f}" class="dspc-mod-hdr" fill="{st["text"]}">{_esc(op.title)}</text>',
                _domain_pill(cx + cw - 74, cy + 4.5, op.domain, w=68),
                f'<text x="{cx + 12}" y="{cy + 43:.1f}" class="dspc-mono" fill="#0F172A">{_esc(op.symbol)}</text>',
                f'<text x="{cx + 12}" y="{cy + 60:.1f}" class="dspc-detail" fill="#475569">{_esc(op.detail)}</text>',
                f'<text x="{cx + 12}" y="{cy + 76:.1f}" class="dspc-src" fill="#64748B">src: {_esc(op.source_file)}</text>',
            ]
        )
        cy += card_h

    out.extend(
        [
            f'<rect x="{x + 12}" y="{foot_y:.1f}" width="{w - 24}" height="74" rx="6" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.0"/>',
            f'<text x="{x + 22}" y="{foot_y + 20:.1f}" class="dspc-mod-hdr" fill="#1E3A5F">Vectorized Leaf Transfer + Group-Lasso</text>',
            f'<text x="{x + 22}" y="{foot_y + 38:.1f}" class="dspc-detail" fill="#334155">Single batched rFFT/irFFT over all K leaves</text>',
            f'<text x="{x + 22}" y="{foot_y + 54:.1f}" class="dspc-src" fill="#475569">apply_group_lasso_prox() prunes inactive EQ/pan/delay</text>',
            f'<text x="{x + 22}" y="{foot_y + 66:.1f}" class="dspc-src" fill="#64748B">lock_and_prune() exports sparse rpp_splicer ops</text>',
        ]
    )
    return out


def _render_stage2_col(spec: DspChainSpec, x: float, y: float, w: float, col_h: float) -> list[str]:
    out: list[str] = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{col_h}" rx="8" class="dspc-panel"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="8" fill="#FFFBEB"/>',
        f'<rect x="{x}" y="{y + 24}" width="{w}" height="10" fill="#FFFBEB"/>',
        f'<line x1="{x}" y1="{y + 34}" x2="{x + w}" y2="{y + 34}" stroke="#FDE68A" stroke-width="0.9"/>',
        f'<text x="{x + 12}" y="{y + 15}" class="dspc-stage-hdr" fill="#92400E">STAGE 2 \u00b7 CROSS-STEM UNMASKING</text>',
        f'<text x="{x + 12}" y="{y + 28}" class="dspc-sub" fill="#78350F">UnmaskEdge \u00b7 {len(spec.unmask_edges)} default directed routes</text>',
    ]

    sum_y = y + col_h - 114.0
    n_edges = len(spec.unmask_edges)
    cy = y + 48.0
    card_h = 88.0
    gap = max(14.0, ((sum_y - 26.0) - cy - n_edges * card_h) / max(1, n_edges - 1))
    for edge in spec.unmask_edges:
        st = _DOMAIN_STYLE[edge.domain]
        cx, cw = x + 12.0, w - 24.0
        src_lbl = edge.src_role.replace("_", " ").title()
        dst_lbl = edge.dst_roles.replace("_", " ").replace("/", " / ")
        hz_str = (
            f"{edge.lo_hz:.0f}\u2013{edge.hi_hz:.0f} Hz"
            if edge.hi_hz < 1000
            else f"{edge.lo_hz / 1000:.1f}\u2013{edge.hi_hz / 1000:.1f} kHz"
        )
        out.extend(
            [
                f'<rect x="{cx}" y="{cy:.1f}" width="{cw}" height="{card_h}" rx="6" fill="#FFFFFF" stroke="{st["border"]}" stroke-width="1.15"/>',
                f'<rect x="{cx}" y="{cy:.1f}" width="4.5" height="{card_h}" rx="2.2" fill="{st["accent"]}"/>',
                f'<rect x="{cx + 12}" y="{cy + 10:.1f}" width="54" height="19" rx="4" fill="#1E3A5F"/>',
                f'<text x="{cx + 39}" y="{cy + 22.8:.1f}" text-anchor="middle" class="dspc-pill-w">{_esc(src_lbl)}</text>',
                f'<line x1="{cx + 68}" y1="{cy + 19.5:.1f}" x2="{cx + 88}" y2="{cy + 19.5:.1f}" stroke="#C23B22" stroke-width="1.6" stroke-dasharray="3 2" marker-end="url(#dspc-arr-crimson)"/>',
                f'<rect x="{cx + 92}" y="{cy + 10:.1f}" width="120" height="19" rx="4" fill="#F1F5F9" stroke="#94A3B8" stroke-width="0.8"/>',
                f'<text x="{cx + 152}" y="{cy + 22.8:.1f}" text-anchor="middle" class="dspc-pill-dark">{_esc(dst_lbl)}</text>',
                _domain_pill(cx + cw - 72, cy + 12, edge.domain, w=64),
                f'<text x="{cx + 12}" y="{cy + 48:.1f}" class="dspc-mono" fill="#0F172A">{_esc(edge.dsp_fn)}()</text>',
                f'<text x="{cx + 12}" y="{cy + 65:.1f}" class="dspc-detail" fill="#475569">{_esc(edge.kind)} \u00b7 {hz_str} \u00b7 mode: {_esc(edge.mode)}</text>',
                f'<text x="{cx + 12}" y="{cy + 79:.1f}" class="dspc-src" fill="#64748B">Sidechain AR envelope \u00b7 zero phase smear</text>',
            ]
        )
        cy += card_h + gap

    out.extend(
        [
            f'<line x1="{x + w / 2}" y1="{cy - gap + 2:.1f}" x2="{x + w / 2}" y2="{sum_y - 3:.1f}" stroke="#1E3A5F" stroke-width="1.6" marker-end="url(#dspc-arr-navy)"/>',
            f'<rect x="{x + 12}" y="{sum_y}" width="{w - 24}" height="98" rx="6" fill="#EFF6FF" stroke="#1E3A5F" stroke-width="1.25"/>',
            f'<circle cx="{x + 38}" cy="{sum_y + 34}" r="16" fill="#FFFFFF" stroke="#1E3A5F" stroke-width="1.6"/>',
            f'<text x="{x + 38}" y="{sum_y + 40}" text-anchor="middle" class="dspc-sigma">\u03a3</text>',
            f'<text x="{x + 62}" y="{sum_y + 27}" class="dspc-mod-hdr" fill="#1E3A5F">Hierarchical Bus-Tree Sum</text>',
            f'<text x="{x + 62}" y="{sum_y + 43}" class="dspc-detail" fill="#334155">Bottom-up: leaves \u2192 parent_idx \u2192 roots</text>',
            f'<text x="{x + 22}" y="{sum_y + 68}" class="dspc-mono" fill="#1E3A5F">bus_in[i] = x[i] + \u03a3 nodes[children[i]]</text>',
            f'<text x="{x + 22}" y="{sum_y + 84}" class="dspc-src" fill="#475569">Zero double-counting \u00b7 feeds Stage 3 Bus FX</text>',
        ]
    )
    return out


def _render_stage3_col(spec: DspChainSpec, x: float, y: float, w: float) -> tuple[list[str], float]:
    n_bus_mods = sum(len(mods) for _, mods in spec.bus_groups)
    row_h, row_gap, grp_hdr, grp_pad, grp_gap = 35.0, 5.0, 22.0, 8.0, 10.0

    cy = y + 46.0
    group_svg: list[str] = []
    for role_name, mods in spec.bus_groups:
        gh = grp_hdr + len(mods) * row_h + max(0, len(mods) - 1) * row_gap + grp_pad
        gx, gw = x + 12.0, w - 24.0
        is_space = "Space" in role_name
        g_bg = "#F5F3FF" if is_space else "#F8FAFC"
        g_bd = "#C4B5FD" if is_space else "#CBD5E1"
        g_hdr_c = "#5B21B6" if is_space else "#1E3A5F"
        group_svg.extend(
            [
                f'<rect x="{gx}" y="{cy}" width="{gw}" height="{gh}" rx="6" fill="{g_bg}" stroke="{g_bd}" stroke-width="1.0"/>',
                f'<text x="{gx + 10}" y="{cy + 15.5}" class="dspc-grp-hdr" fill="{g_hdr_c}">{_esc(role_name.upper())}</text>',
                f'<text x="{gx + gw - 10}" y="{cy + 15.5}" text-anchor="end" class="dspc-src" fill="#64748B">{len(mods)} module{"s" if len(mods) != 1 else ""}</text>',
            ]
        )

        my = cy + grp_hdr
        for mod in mods:
            st = _DOMAIN_STYLE[mod.domain]
            mx, mw = gx + 8.0, gw - 16.0
            group_svg.extend(
                [
                    f'<rect x="{mx}" y="{my}" width="{mw}" height="{row_h}" rx="4.5" fill="#FFFFFF" stroke="{st["border"]}" stroke-width="0.95"/>',
                    f'<rect x="{mx}" y="{my}" width="3.8" height="{row_h}" rx="1.9" fill="{st["accent"]}"/>',
                    f'<text x="{mx + 10}" y="{my + 13.5}" class="dspc-mono-b" fill="#0F172A">{_esc(mod.class_name)}</text>',
                ]
            )
            tag_x = mx + 14.0 + len(mod.class_name) * 6.45
            if mod.extended:
                group_svg.append(
                    f'<rect x="{tag_x:.1f}" y="{my + 3.5}" width="34" height="12.5" rx="3" fill="#FEF3C7" stroke="#F59E0B" stroke-width="0.7"/>'
                )
                group_svg.append(
                    f'<text x="{tag_x + 17:.1f}" y="{my + 12.2}" text-anchor="middle" class="dspc-tiny" fill="#92400E">EXT</text>'
                )
                tag_x += 38.0
            if mod.ctrl_modulated:
                group_svg.append(
                    f'<rect x="{tag_x:.1f}" y="{my + 3.5}" width="42" height="12.5" rx="3" fill="#EFF6FF" stroke="#1E3A5F" stroke-width="0.7"/>'
                )
                group_svg.append(
                    f'<text x="{tag_x + 21:.1f}" y="{my + 12.2}" text-anchor="middle" class="dspc-tiny" fill="#1E3A5F">CTRL</text>'
                )

            group_svg.append(_domain_pill(mx + mw - 72, my + 9.5, mod.domain, w=66, h=15.0))
            sub_info = f"{mod.jsfx_path or mod.source_file} \u00b7 {mod.slot_key} \u00b7 {mod.param_count}p"
            group_svg.append(
                f'<text x="{mx + 10}" y="{my + 27.5}" class="dspc-src" fill="#475569">{_esc(sub_info)}</text>'
            )
            my += row_h + row_gap
        cy += gh + grp_gap

    col_h = (cy - y) + 4.0
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{col_h}" rx="8" class="dspc-panel"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="8" fill="#F0FDFA"/>',
        f'<rect x="{x}" y="{y + 24}" width="{w}" height="10" fill="#F0FDFA"/>',
        f'<line x1="{x}" y1="{y + 34}" x2="{x + w}" y2="{y + 34}" stroke="#99F6E4" stroke-width="0.9"/>',
        f'<text x="{x + 12}" y="{y + 15}" class="dspc-stage-hdr" fill="#0F766E">STAGE 3 \u00b7 HIERARCHICAL BUS FX &amp; SPATIAL AUX</text>',
        f'<text x="{x + 12}" y="{y + 28}" class="dspc-sub" fill="#115E59">Role-grouped studio twins ({n_bus_mods} nodes) \u00b7 EXT = extended_bus_fx</text>',
        *group_svg,
    ]
    return out, col_h


def _render_stage4_row(
    spec: DspChainSpec,
    x: float,
    y: float,
    w: float,
) -> tuple[list[str], float, dict[int, tuple[float, float]]]:
    h = 204.0
    out: list[str] = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#F8FAFC" stroke="#0F766E" stroke-width="1.35"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="8" fill="#F0FDFA"/>',
        f'<rect x="{x}" y="{y + 24}" width="{w}" height="10" fill="#F0FDFA"/>',
        f'<line x1="{x}" y1="{y + 34}" x2="{x + w}" y2="{y + 34}" stroke="#99F6E4" stroke-width="0.95"/>',
        f'<text x="{x + 14}" y="{y + 15}" class="dspc-stage-hdr" fill="#0F766E">STAGE 4 \u00b7 MASTER CHAIN ({_esc(spec.master_class_name)})</text>',
        f'<text x="{x + 14}" y="{y + 28}" class="dspc-sub" fill="#115E59">Exact forward() execution order \u00b7 {len(spec.master_plugins)} stateless Track-0 plugins \u00b7 {spec.master_param_count} bounded params</text>',
        f'<rect x="{x + w - 216}" y="{y + 8}" width="202" height="18" rx="9" fill="#0F766E"/>',
        f'<text x="{x + w - 115}" y="{y + 20.2}" text-anchor="middle" class="dspc-pill-w">Stereo Master y_mix \u2192 DiffJudge / .rpp</text>',
    ]

    n = len(spec.master_plugins)
    pad, gap, ch = 14.0, 16.0, 142.0
    cw = (w - 2 * pad - (n - 1) * gap) / max(1, n)
    cy = y + 48.0

    ctrl_anchors: dict[int, tuple[float, float]] = {}
    for idx, plug in enumerate(spec.master_plugins):
        cx = x + pad + idx * (cw + gap)
        st = _DOMAIN_STYLE[plug.domain]
        js_short = plug.jsfx_path.removeprefix("alchemist/")
        parts = plug.detail.split(" + ")
        line1 = " + ".join(parts[:2]) if len(parts) > 2 else parts[0]
        line2 = (
            ("+ " + " + ".join(parts[2:]))
            if len(parts) > 2
            else (parts[1] if len(parts) > 1 else "")
        )
        out.extend(
            [
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="6" fill="#FFFFFF" stroke="{st["border"]}" stroke-width="1.15"/>',
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{cw:.1f}" height="24" rx="6" fill="{st["bg"]}"/>',
                f'<rect x="{cx:.1f}" y="{cy + 16:.1f}" width="{cw:.1f}" height="8" fill="{st["bg"]}"/>',
                f'<line x1="{cx:.1f}" y1="{cy + 24:.1f}" x2="{cx + cw:.1f}" y2="{cy + 24:.1f}" stroke="{st["border"]}" stroke-width="0.8"/>',
                f'<rect x="{cx:.1f}" y="{cy:.1f}" width="4" height="{ch:.1f}" rx="2" fill="{st["accent"]}"/>',
                f'<circle cx="{cx + 16:.1f}" cy="{cy + 12:.1f}" r="8" fill="{st["accent"]}"/>',
                f'<text x="{cx + 16:.1f}" y="{cy + 15.3:.1f}" text-anchor="middle" class="dspc-step-num">{plug.order_idx}</text>',
                _domain_pill(cx + cw - 72, cy + 4.5, plug.domain, w=66, h=15.0),
                f'<text x="{cx + 11:.1f}" y="{cy + 41:.1f}" class="dspc-mod-hdr" fill="#0F172A">{_esc(plug.title)}</text>',
                f'<text x="{cx + 11:.1f}" y="{cy + 56:.1f}" class="dspc-mono-sm" fill="{st["text"]}">{_esc(js_short)}</text>',
                f'<text x="{cx + 11:.1f}" y="{cy + 71:.1f}" class="dspc-src" fill="#1E3A5F">impl: {_esc(plug.impl_ref)}</text>',
                f'<text x="{cx + 11:.1f}" y="{cy + 90:.1f}" class="dspc-tiny-s" fill="#475569">{_esc(line1)}</text>',
            ]
        )
        if line2:
            out.append(
                f'<text x="{cx + 11:.1f}" y="{cy + 103:.1f}" class="dspc-tiny-s" fill="#475569">{_esc(line2)}</text>'
            )

        out.extend(
            [
                f'<line x1="{cx + 4:.1f}" y1="{cy + ch - 25:.1f}" x2="{cx + cw:.1f}" y2="{cy + ch - 25:.1f}" stroke="#E2E8F0" stroke-width="0.75"/>',
                f'<rect x="{cx + 10:.1f}" y="{cy + ch - 20:.1f}" width="52" height="14" rx="3.5" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.7"/>',
                f'<text x="{cx + 36:.1f}" y="{cy + ch - 10.5:.1f}" text-anchor="middle" class="dspc-tiny" fill="#334155">{plug.param_count} params</text>',
            ]
        )
        if plug.ctrl_keys:
            out.append(
                f'<rect x="{cx + cw - 70:.1f}" y="{cy + ch - 20:.1f}" width="62" height="14" rx="3.5" fill="#EFF6FF" stroke="#1E3A5F" stroke-width="0.8"/>'
            )
            out.append(
                f'<text x="{cx + cw - 39:.1f}" y="{cy + ch - 10.5:.1f}" text-anchor="middle" class="dspc-tiny" fill="#1E3A5F">ctrl ({len(plug.ctrl_keys)})</text>'
            )
            ctrl_anchors[plug.order_idx] = (cx + cw / 2.0, cy + ch)

        if idx < n - 1:
            ay = cy + ch / 2.0
            out.append(
                f'<line x1="{cx + cw + 1:.1f}" y1="{ay:.1f}" x2="{cx + cw + gap - 3:.1f}" y2="{ay:.1f}" '
                f'stroke="{st["accent"]}" stroke-width="1.8" marker-end="url(#dspc-arr-{plug.domain})"/>'
            )

    return out, h, ctrl_anchors


def _render_stage5_row(spec: DspChainSpec, x: float, y: float, w: float) -> tuple[list[str], float]:
    cf = spec.control_field
    h = 182.0
    out: list[str] = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#F8FAFC" stroke="#1E3A5F" stroke-width="1.35"/>',
        f'<rect x="{x}" y="{y}" width="{w}" height="34" rx="8" fill="#EFF6FF"/>',
        f'<rect x="{x}" y="{y + 24}" width="{w}" height="10" fill="#EFF6FF"/>',
        f'<line x1="{x}" y1="{y + 34}" x2="{x + w}" y2="{y + 34}" stroke="#BFDBFE" stroke-width="0.95"/>',
        f'<text x="{x + 14}" y="{y + 15}" class="dspc-stage-hdr" fill="#1E3A5F">STAGE 5 \u00b7 TIME-VARYING CONTROL ({_esc(cf.class_name)})</text>',
        f'<text x="{x + 14}" y="{y + 28}" class="dspc-sub" fill="#334155">\u03b8(\u03c6(t)) = \u03b8\u2080 + W \u00b7 tanh(MLP(\u03c6) + skip(\u03c6)) \u00b7 \u03c4 = {cf.tau_s:.1f} s \u00b7 slew \u2264 {cf.slew_cap_db_s:.2f} dB/s \u00b7 0 seams</text>',
        f'<rect x="{x + w - 224}" y="{y + 8}" width="210" height="18" rx="9" fill="#1E3A5F"/>',
        f'<text x="{x + w - 119}" y="{y + 20.2}" text-anchor="middle" class="dspc-pill-w">Rank-{cf.rank} \u00b7 Zero Artist-FX Touches</text>',
    ]

    by, bh = y + 46.0, 122.0
    x1, w1 = x + 14.0, 344.0
    out.extend(
        [
            f'<rect x="{x1}" y="{by}" width="{w1}" height="{bh}" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-width="1.0"/>',
            f'<text x="{x1 + 12}" y="{by + 18}" class="dspc-mod-hdr" fill="#1E3A5F">{len(cf.phi_names)}-D Musical State \u03c6(t) \u2208 [0, 1]^{len(cf.phi_names)}</text>',
        ]
    )
    chip_w, chip_h = 154.0, 20.0
    for i, nm in enumerate(cf.phi_names[:8]):
        px = x1 + 12.0 + (i % 2) * (chip_w + 10.0)
        py = by + 27.0 + (i // 2) * (chip_h + 3.5)
        out.append(
            f'<rect x="{px:.1f}" y="{py:.1f}" width="{chip_w:.1f}" height="{chip_h:.1f}" rx="4" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.7"/>'
        )
        out.append(
            f'<text x="{px + 8:.1f}" y="{py + 13.5:.1f}" class="dspc-mono-sm" fill="#1E3A5F">{i + 1}. {_esc(nm)}</text>'
        )

    out.append(
        f'<line x1="{x1 + w1 + 2}" y1="{by + bh / 2}" x2="{x1 + w1 + 20}" y2="{by + bh / 2}" stroke="#1E3A5F" stroke-width="1.8" marker-end="url(#dspc-arr-navy)"/>'
    )

    x2, w2 = x1 + w1 + 24.0, 270.0
    out.extend(
        [
            f'<rect x="{x2}" y="{by}" width="{w2}" height="{bh}" rx="6" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.05"/>',
            f'<text x="{x2 + 12}" y="{by + 18}" class="dspc-mod-hdr" fill="#1E3A5F">Low-Rank Control Bottleneck</text>',
            f'<text x="{x2 + 12}" y="{by + 38}" class="dspc-mono-sm" fill="#0F172A">fc1: {len(cf.phi_names)} \u2192 {cf.hidden_dim} (SiLU)</text>',
            f'<text x="{x2 + 12}" y="{by + 54}" class="dspc-mono-sm" fill="#0F172A">fc2 + skip: \u2192 rank-{cf.rank} z(t)</text>',
            f'<text x="{x2 + 12}" y="{by + 70}" class="dspc-mono-sm" fill="#0F172A">W \u2208 R^(P\u00d7{cf.rank}) \u00b7 SVD prior init</text>',
            f'<rect x="{x2 + 12}" y="{by + 82}" width="{w2 - 24}" height="29" rx="4" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="0.8"/>',
            f'<text x="{x2 + 20}" y="{by + 95}" class="dspc-tiny-s" fill="#1E3A5F">Phase-safe filter: blocks IIR/STFT wet%</text>',
            f'<text x="{x2 + 20}" y="{by + 106}" class="dspc-tiny-s" fill="#475569">RDP breakpoint compression \u2192 native .rpp</text>',
            f'<line x1="{x2 + w2 + 2}" y1="{by + bh / 2}" x2="{x2 + w2 + 20}" y2="{by + bh / 2}" stroke="#0F766E" stroke-width="1.8" marker-end="url(#dspc-arr-hybrid)"/>',
        ]
    )

    x3 = x2 + w2 + 24.0
    w3 = (x + w - 14.0) - x3
    vol_txt = " \u00b7 ".join(cf.volenv_channels)
    out.extend(
        [
            f'<rect x="{x3}" y="{by}" width="{w3}" height="{bh}" rx="6" fill="#FFFFFF" stroke="#5EEAD4" stroke-width="1.05"/>',
            f'<text x="{x3 + 12}" y="{by + 18}" class="dspc-mod-hdr" fill="#0F766E">Compiled REAPER Envelopes ({len(cf.volenv_channels)} VOLENV2 \u00b7 {len(cf.parmenv_channels)} PARMENV)</text>',
            f'<rect x="{x3 + 10}" y="{by + 26}" width="72" height="17" rx="3.5" fill="#0F766E"/>',
            f'<text x="{x3 + 46}" y="{by + 37.5}" text-anchor="middle" class="dspc-tiny" fill="#FFFFFF">&lt;VOLENV2&gt;</text>',
            f'<text x="{x3 + 90}" y="{by + 37.5}" class="dspc-mono-xs" fill="#0F172A">{_esc(vol_txt)}</text>',
            f'<rect x="{x3 + 10}" y="{by + 48}" width="72" height="17" rx="3.5" fill="#1E3A5F"/>',
            f'<text x="{x3 + 46}" y="{by + 59.5}" text-anchor="middle" class="dspc-tiny" fill="#FFFFFF">&lt;PARMENV&gt;</text>',
            f'<text x="{x3 + 90}" y="{by + 59.5}" class="dspc-src" fill="#475569">Phase-safe Track-0 &amp; Guitar-bus JSFX sliders</text>',
        ]
    )

    p_col_w = (w3 - 26.0) / 2.0
    for i, pkey in enumerate(cf.parmenv_channels[:8]):
        px = x3 + 12.0 + (i % 2) * (p_col_w + 6.0)
        py = by + 76.0 + (i // 2) * 11.2
        out.append(
            f'<text x="{px:.1f}" y="{py:.1f}" class="dspc-mono-xs" fill="#334155">\u2022 {_esc(pkey)}</text>'
        )

    return out, h


def render_dsp_chain_svg(spec: DspChainSpec) -> str:
    """Render a complete, self-contained Distill.pub / NeurIPS vector SVG from `spec`."""
    w = 1200.0
    x_c1, w_c1 = 20.0, 326.0
    x_c2, w_c2 = 374.0, 326.0
    x_c3, w_c3 = 728.0, 452.0
    y_r1 = 88.0

    s3_elems, h_s3 = _render_stage3_col(spec, x_c3, y_r1, w_c3)
    h_r1 = max(560.0, h_s3)
    s1_elems = _render_stage1_col(spec, x_c1, y_r1, w_c1, h_r1)
    s2_elems = _render_stage2_col(spec, x_c2, y_r1, w_c2, h_r1)

    y_r2 = y_r1 + h_r1 + 42.0
    s4_elems, h_r2, ctrl_anchors = _render_stage4_row(spec, 20.0, y_r2, w - 40.0)

    y_r3 = y_r2 + h_r2 + 40.0
    s5_elems, h_r3 = _render_stage5_row(spec, 20.0, y_r3, w - 40.0)

    footer_y = y_r3 + h_r3 + 14.0
    total_h = int(round(footer_y + 32.0))

    n_bus = sum(len(ms) for _, ms in spec.bus_groups)
    n_env = len(spec.control_field.volenv_channels) + len(spec.control_field.parmenv_channels)
    footer_txt = (
        f"Auto-synced from live Python AST via gen_dsp_chain_svg.py  \u00b7  "
        f"Sources: {len(spec.source_files)} files  \u00b7  "
        f"DSP Modules: {spec.total_dsp_classes} nn.Module classes ({n_bus} bus/aux nodes)  \u00b7  "
        f"Master: {len(spec.master_plugins)} plugins ({spec.master_param_count} params)  \u00b7  "
        f"Control: {n_env} envelopes ({len(spec.control_field.phi_names)}-D \u03c6, rank-{spec.control_field.rank})"
    )

    parts: list[str] = [
        f'<svg class="dspc-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {int(w)} {total_h}" '
        f'width="{int(w)}" height="{total_h}" role="img" '
        f'aria-label="Alchemist 2.0 Code-Synced Differentiable DSP Signal Chain">',
        "  <defs>",
        "    <style>",
        "      .dspc-svg { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Helvetica, Arial, sans-serif; }",
        "      .dspc-title { font-size: 17px; font-weight: 800; letter-spacing: -0.02em; fill: #0F172A; }",
        "      .dspc-subtitle { font-size: 11px; font-weight: 500; fill: #475569; }",
        "      .dspc-panel { fill: #F8FAFC; stroke: #CBD5E1; stroke-width: 1.2; }",
        "      .dspc-stage-hdr { font-size: 11.4px; font-weight: 800; letter-spacing: 0.03em; }",
        "      .dspc-grp-hdr { font-size: 9.8px; font-weight: 800; letter-spacing: 0.05em; }",
        "      .dspc-sub { font-size: 9.6px; font-weight: 500; }",
        "      .dspc-mod-hdr { font-size: 11px; font-weight: 700; }",
        "      .dspc-detail { font-size: 9.6px; font-weight: 500; }",
        "      .dspc-src { font-size: 8.8px; font-weight: 500; }",
        "      .dspc-tiny { font-size: 8.2px; font-weight: 700; }",
        "      .dspc-tiny-s { font-size: 8.8px; font-weight: 500; }",
        "      .dspc-dom { font-family: 'SF Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 8.0px; font-weight: 700; }",
        "      .dspc-mono { font-family: 'SF Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 10px; font-weight: 600; }",
        "      .dspc-mono-b { font-family: 'SF Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 10.2px; font-weight: 700; }",
        "      .dspc-mono-sm { font-family: 'SF Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 9.1px; font-weight: 600; }",
        "      .dspc-mono-xs { font-family: 'SF Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 8.5px; font-weight: 600; }",
        "      .dspc-pill-w { font-size: 9.4px; font-weight: 700; fill: #FFFFFF; }",
        "      .dspc-pill-dark { font-size: 9.2px; font-weight: 700; fill: #1E3A5F; }",
        "      .dspc-step-num { font-size: 9.5px; font-weight: 800; fill: #FFFFFF; }",
        "      .dspc-sigma { font-size: 18px; font-weight: 800; fill: #1E3A5F; }",
        "      .dspc-foot { font-family: 'SF Mono', ui-monospace, Menlo, Consolas, monospace; font-size: 9.2px; font-weight: 600; fill: #475569; }",
        "    </style>",
        '    <marker id="dspc-arr-navy" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#1E3A5F"/></marker>',
        '    <marker id="dspc-arr-freq" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#7C3AED"/></marker>',
        '    <marker id="dspc-arr-time" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#D97706"/></marker>',
        '    <marker id="dspc-arr-hybrid" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse"><path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#0F766E"/></marker>',
        '    <marker id="dspc-arr-crimson" viewBox="0 0 10 10" refX="8.2" refY="5" markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse"><path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="#C23B22"/></marker>',
        "  </defs>",
        f'  <rect width="{int(w)}" height="{total_h}" rx="10" fill="#FFFFFF"/>',
        '  <text x="22" y="34" class="dspc-title">Alchemist 2.0 \u2014 Differentiable DSP Signal Chain</text>',
        '  <text x="22" y="52" class="dspc-subtitle">Live AST-introspected architecture: Per-Stem Strip \u2192 Cross-Stem Unmasking \u2192 Role Bus FX \u2192 Master Rack \u2192 Control Field</text>',
        '  <line x1="20" y1="74" x2="1180" y2="74" stroke="#E2E8F0" stroke-width="1.0"/>',
        '  <rect x="698" y="16" width="482" height="44" rx="7" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1.0"/>',
        '  <text x="712" y="41.5" class="dspc-mod-hdr" fill="#334155">Domain Key:</text>',
        f"  {_domain_pill(792, 30.5, 'freq', w=78, h=17)}",
        f"  {_domain_pill(878, 30.5, 'time', w=76, h=17)}",
        f"  {_domain_pill(962, 30.5, 'hybrid', w=68, h=17)}",
        '  <rect x="1038" y="30.5" width="130" height="17" rx="8.5" fill="#EFF6FF" stroke="#1E3A5F" stroke-width="0.9"/>',
        '  <text x="1103" y="42.2" text-anchor="middle" class="dspc-dom" fill="#1E3A5F">CTRL \u03b8(\u03c6(t)) / .rpp</text>',
    ]

    parts.extend("  " + line for line in s1_elems)
    parts.extend("  " + line for line in s2_elems)
    parts.extend("  " + line for line in s3_elems)

    mid_r1 = y_r1 + h_r1 * 0.50
    parts.append(
        f'  <line x1="{x_c1 + w_c1 + 2}" y1="{mid_r1:.1f}" x2="{x_c2 - 4}" y2="{mid_r1:.1f}" '
        f'stroke="#1E3A5F" stroke-width="2.2" marker-end="url(#dspc-arr-navy)"/>'
    )
    parts.append(
        f'  <line x1="{x_c2 + w_c2 + 2}" y1="{mid_r1:.1f}" x2="{x_c3 - 4}" y2="{mid_r1:.1f}" '
        f'stroke="#1E3A5F" stroke-width="2.2" marker-end="url(#dspc-arr-navy)"/>'
    )

    bus_y = y_r1 + h_r1 + 21.0
    s3_out_x = x_c3 + w_c3 * 0.50
    s4_in_x = 122.0
    pill_cx = (s3_out_x + s4_in_x) * 0.5
    parts.extend(
        [
            f'  <path d="M {s3_out_x:.1f} {y_r1 + h_r1:.1f} L {s3_out_x:.1f} {bus_y:.1f} L {s4_in_x:.1f} {bus_y:.1f} L {s4_in_x:.1f} {y_r2 - 3:.1f}" fill="none" stroke="#0F766E" stroke-width="2.2" stroke-linejoin="round" marker-end="url(#dspc-arr-hybrid)"/>',
            f'  <rect x="{pill_cx - 144:.1f}" y="{bus_y - 10:.1f}" width="288" height="20" rx="10" fill="#F0FDFA" stroke="#0F766E" stroke-width="1.0"/>',
            f'  <text x="{pill_cx:.1f}" y="{bus_y + 3.5:.1f}" text-anchor="middle" class="dspc-mono-sm" fill="#0F766E">Premaster Sum \u03a3 (roots + FDN room_wet) \u2192 Track 0</text>',
        ]
    )

    parts.extend("  " + line for line in s4_elems)

    mod_bus_y = y_r2 + h_r2 + 20.0
    parts.append(
        f'  <line x1="210" y1="{mod_bus_y:.1f}" x2="1120" y2="{mod_bus_y:.1f}" stroke="#1E3A5F" stroke-width="1.4" stroke-dasharray="5 3"/>'
    )
    parts.append(
        f'  <line x1="600" y1="{y_r3:.1f}" x2="600" y2="{mod_bus_y:.1f}" stroke="#1E3A5F" stroke-width="1.6" stroke-dasharray="5 3"/>'
    )
    for _oidx, (ax, ay) in sorted(ctrl_anchors.items()):
        parts.append(
            f'  <line x1="{ax:.1f}" y1="{mod_bus_y:.1f}" x2="{ax:.1f}" y2="{ay + 3:.1f}" '
            f'stroke="#1E3A5F" stroke-width="1.5" stroke-dasharray="4 2.5" marker-end="url(#dspc-arr-navy)"/>'
        )
    parts.extend(
        [
            f'  <rect x="228" y="{mod_bus_y - 9.5:.1f}" width="224" height="19" rx="9.5" fill="#EFF6FF" stroke="#1E3A5F" stroke-width="0.9"/>',
            f'  <text x="340" y="{mod_bus_y + 3.2:.1f}" text-anchor="middle" class="dspc-mono-xs" fill="#1E3A5F">ctrl_mod \u2191 Stage 3 Bus FX &amp; Stage 4 Rack</text>',
        ]
    )

    parts.extend("  " + line for line in s5_elems)
    parts.extend(
        [
            f'  <rect x="20" y="{footer_y:.1f}" width="{w - 40:.1f}" height="24" rx="5" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="0.9"/>',
            f'  <text x="{w / 2:.1f}" y="{footer_y + 15.5:.1f}" text-anchor="middle" class="dspc-foot">{_esc(footer_txt)}</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts) + "\n"


def inject_svg_into_html(html_path: Path, svg_text: str) -> bool:
    """Replace the marked auto-SVG block in `html_path`; return True if injected."""
    content = html_path.read_text(encoding="utf-8")
    i0 = content.find(INJECT_START)
    i1 = content.find(INJECT_END)
    if i0 == -1 or i1 == -1 or i1 < i0:
        raise ValueError(f"Missing {INJECT_START} ... {INJECT_END} markers in {html_path}")
    updated = content[: i0 + len(INJECT_START)] + "\n" + svg_text.rstrip() + "\n" + content[i1:]
    html_path.write_text(updated, encoding="utf-8")
    return True


def generate_and_sync(
    *,
    hc_dir: Path = HC_DIR,
    svg_out: Path = DEFAULT_SVG_OUT,
    svg_sync: Path | None = DEFAULT_SVG_SYNC,
    html_doc: Path = DEFAULT_HTML_DOC,
    html_sync: Path | None = DEFAULT_HTML_SYNC,
    inject_html: bool = True,
) -> DspChainSpec:
    """Introspect live Python AST, write SVG, and optionally inject & sync HTML."""
    spec = introspect_dsp_chain(hc_dir)
    svg_text = render_dsp_chain_svg(spec)
    svg_out.parent.mkdir(parents=True, exist_ok=True)
    svg_out.write_text(svg_text, encoding="utf-8")
    if svg_sync is not None:
        svg_sync.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(svg_out, svg_sync)
    if inject_html and html_doc.is_file():
        inject_svg_into_html(html_doc, svg_text)
        if html_sync is not None:
            html_sync.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(html_doc, html_sync)
    return spec


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate code-synced Alchemist 2.0 DSP Signal Chain SVG."
    )
    p.add_argument("--svg-out", type=Path, default=DEFAULT_SVG_OUT)
    p.add_argument("--svg-sync", type=Path, default=DEFAULT_SVG_SYNC)
    p.add_argument("--html-doc", type=Path, default=DEFAULT_HTML_DOC)
    p.add_argument("--html-sync", type=Path, default=DEFAULT_HTML_SYNC)
    p.add_argument("--inject-html", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-sync", action="store_true", help="Skip copying outputs to iterations/.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    spec = generate_and_sync(
        svg_out=args.svg_out,
        svg_sync=None if args.no_sync else args.svg_sync,
        html_doc=args.html_doc,
        html_sync=None if args.no_sync else args.html_sync,
        inject_html=bool(args.inject_html),
    )
    n_bus = sum(len(ms) for _, ms in spec.bus_groups)
    print(
        f"[dsp-chain-svg] OK -> {args.svg_out.name} "
        f"(sources={len(spec.source_files)}, classes={spec.total_dsp_classes}, "
        f"bus={n_bus}, master={len(spec.master_plugins)}/{spec.master_param_count}p, "
        f"ctrl={len(spec.control_field.volenv_channels)}V+{len(spec.control_field.parmenv_channels)}P, "
        f"inject_html={args.inject_html})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
