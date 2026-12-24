"""Live AST introspection of the Alchemist 2.0 Differentiable DSP Signal Chain.

Parses the live Python source modules (`mix_graph.py`, `track_topology.py`, `diff_bus_stage.py`,
`diff_master_chain.py`, `diff_cab_ir.py`, `diff_fdn.py`, `neural_control_field.py`)
into typed `@dataclass(frozen=True)` contracts without importing PyTorch so diagram
generation stays 100% code-synced and executes in <0.2s.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

HC_DIR = Path(__file__).resolve().parent

SOURCE_FILES: tuple[str, ...] = (
    "mix_graph.py",
    "diff_bus_stage.py",
    "diff_master_rack.py",
    "diff_dynamics.py",
    "diff_p1_studio.py",
    "diff_master_chain.py",
    "diff_cab_ir.py",
    "diff_fdn.py",
    "optimize/ncf/ncf_model.py",
    "optimize/ncf/ncf_export.py",
)

_FREQ_TOKENS = frozenset(
    {
        "rfft",
        "irfft",
        "fft_apply_lti",
        "fft_biquad_freqz",
        "cytomic_elliptical_lr4_ap2",
        "cytomic_lp2_freqz",
        "cytomic_hp2_freqz",
        "cytomic_ap2_freqz",
        "cytomic_bp_freqz",
        "master_svf_10band_response",
        "_rbj_peak_freqz",
        "_rbj_band_freqz_batch",
        "rbj_lowshelf_coeffs",
        "rbj_highshelf_coeffs",
        "transfer_matrix",
        "compute_track_transfers",
    }
)
_STFT_TOKENS = frozenset({"stft", "istft", "safe_stft_call"})
_TIME_TOKENS = frozenset(
    {
        "ar_env",
        "frame_ar_env",
        "fast_tanh",
        "atan_f0",
        "even_quad_f0",
        "soft_knee_clip",
        "max_pool1d",
        "blelloch_affine_scan",
        "apply_adaa1",
        "apply_os2x",
    }
)


@dataclass(frozen=True)
class LeafOpInfo:
    title: str
    symbol: str
    detail: str
    domain: str
    source_file: str


@dataclass(frozen=True)
class UnmaskEdgeInfo:
    src_role: str
    dst_roles: str
    kind: str
    lo_hz: float
    hi_hz: float
    mode: str
    dsp_fn: str
    domain: str


@dataclass(frozen=True)
class DspModuleInfo:
    class_name: str
    source_file: str
    jsfx_path: str
    domain: str
    param_count: int
    slot_key: str
    role_group: str
    extended: bool
    ctrl_modulated: bool


@dataclass(frozen=True)
class MasterPluginInfo:
    order_idx: int
    jsfx_path: str
    title: str
    impl_ref: str
    detail: str
    domain: str
    param_count: int
    ctrl_keys: tuple[str, ...]


@dataclass(frozen=True)
class ControlFieldInfo:
    class_name: str
    rank: int
    hidden_dim: int
    slew_cap_db_s: float
    tau_s: float
    phi_names: tuple[str, ...]
    volenv_channels: tuple[str, ...]
    parmenv_channels: tuple[str, ...]


@dataclass(frozen=True)
class DspChainSpec:
    source_files: tuple[str, ...]
    leaf_ops: tuple[LeafOpInfo, ...]
    unmask_edges: tuple[UnmaskEdgeInfo, ...]
    bus_groups: tuple[tuple[str, tuple[DspModuleInfo, ...]], ...]
    master_class_name: str
    master_param_count: int
    master_plugins: tuple[MasterPluginInfo, ...]
    control_field: ControlFieldInfo
    total_dsp_classes: int


def _parse_module(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _literal_or_none(node: ast.AST) -> object:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError):
        return None


def _collect_constants(tree: ast.Module) -> dict[str, object]:
    consts: dict[str, object] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                val = _literal_or_none(stmt.value)
                if val is not None:
                    consts[stmt.targets[0].id] = val
            elif (
                len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Tuple)
                and isinstance(stmt.value, ast.Tuple)
                and len(stmt.targets[0].elts) == len(stmt.value.elts)
            ):
                for tgt, elt in zip(stmt.targets[0].elts, stmt.value.elts, strict=False):
                    if isinstance(tgt, ast.Name):
                        val = _literal_or_none(elt)
                        if val is not None:
                            consts[tgt.id] = val
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            val = _literal_or_none(stmt.value)
            if val is not None:
                consts[stmt.target.id] = val
    return consts


def _find_class(tree: ast.Module, name: str) -> ast.ClassDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise KeyError(f"Class {name!r} not found in AST")


def _find_func(parent: ast.Module | ast.ClassDef, name: str) -> ast.FunctionDef:
    for node in parent.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise KeyError(f"Function {name!r} not found in AST")


def _collect_call_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Name):
                names.add(fn.id)
            elif isinstance(fn, ast.Attribute):
                names.add(fn.attr)
    return names


def _classify_domain(node: ast.AST) -> str:
    calls = _collect_call_names(node)
    has_stft = bool(calls & _STFT_TOKENS)
    has_freq = bool(calls & _FREQ_TOKENS)
    has_time = bool(calls & _TIME_TOKENS)
    if not has_time and has_freq and {"where", "abs", "sign"}.issubset(calls):
        has_time = True
    if has_stft:
        return "hybrid"
    if has_freq and has_time:
        return "hybrid"
    if has_time:
        return "time"
    return "freq"


def _extract_jsfx_from_class(cls: ast.ClassDef, consts: dict[str, object]) -> str:
    for sub in ast.walk(cls):
        if isinstance(sub, ast.Dict):
            for k, v in zip(sub.keys, sub.values, strict=False):
                if isinstance(k, ast.Constant) and k.value == "js_path":
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        return v.value
                    if isinstance(v, ast.Name) and isinstance(consts.get(v.id), str):
                        return str(consts[v.id])
    doc = ast.get_docstring(cls) or ""
    for tok in doc.replace("`", " ").replace("(", " ").replace(")", " ").split():
        if tok.startswith("alchemist/"):
            return tok.rstrip(".,;:")
    return ""


def _extract_rail_keys(
    node: ast.expr | None, name_env: Mapping[str, list[str]] | None = None
) -> list[str] | None:
    """Extract parameter keys from literal rail tuples or `DSP_PLUGIN_SPECS[...].to_rails(...)` AST nodes."""
    if node is None:
        return None
    if isinstance(node, ast.Name) and name_env and node.id in name_env:
        return list(name_env[node.id])
    if isinstance(node, ast.Attribute) and name_env and node.attr in name_env:
        return list(name_env[node.attr])
    val = _literal_or_none(node)
    if isinstance(val, (tuple, list)):
        keys: list[str] = []
        for row in val:
            if isinstance(row, (tuple, list)) and row and isinstance(row[0], str):
                keys.append(row[0])
            elif isinstance(row, str):
                keys.append(row)
        return keys
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "to_rails"
    ):
        p_arg: ast.expr | None = node.args[0] if node.args else None
        if p_arg is None:
            for kw in node.keywords:
                if kw.arg == "param_names":
                    p_arg = kw.value
                    break
        if p_arg is not None:
            return _extract_rail_keys(p_arg, name_env)
    if isinstance(node, (ast.Tuple, ast.List)):
        out: list[str] = []
        for el in node.elts:
            if isinstance(el, ast.Constant) and isinstance(el.value, str):
                out.append(el.value)
            else:
                sub = _extract_rail_keys(el.value if isinstance(el, ast.Starred) else el, name_env)
                if sub:
                    out.extend(sub)
        return out or None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _extract_rail_keys(node.left, name_env) or []
        right = _extract_rail_keys(node.right, name_env) or []
        return (left + right) or None
    return None


def _extract_param_count(cls: ast.ClassDef) -> int:
    for stmt in cls.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in ("_RAILS", "_DEFAULT_RAILS", "_SPEC")
            and stmt.value is not None
        ):
            keys = _extract_rail_keys(stmt.value)
            if keys:
                return len(keys)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ) and stmt.targets[0].id in ("_RAILS", "_DEFAULT_RAILS", "_SPEC"):
            keys = _extract_rail_keys(stmt.value)
            if keys:
                return len(keys)
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "Parameter"
                    and sub.args
                ):
                    inner = sub.args[0]
                    if (
                        isinstance(inner, ast.Call)
                        and isinstance(inner.func, ast.Attribute)
                        and inner.func.attr == "tensor"
                        and inner.args
                    ):
                        val = _literal_or_none(inner.args[0])
                        if isinstance(val, (list, tuple)):
                            return len(val)
    return 0


def _uses_ctrl_mod(cls: ast.ClassDef) -> bool:
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "forward":
            all_args = [a.arg for a in (*stmt.args.args, *stmt.args.kwonlyargs)]
            if "ctrl_mod" in all_args:
                return True
    return False


def _extract_leaf_ops(
    trees: dict[str, ast.Module],
    consts: dict[str, dict[str, object]],
) -> tuple[LeafOpInfo, ...]:
    dmg_cls = _find_class(trees["mix_graph.py"], "DiffMixGraph")
    transfers_fn = _find_func(dmg_cls, "compute_track_transfers")
    cab_cls = _find_class(trees["diff_cab_ir.py"], "DiffAsymmetricCabSimplex")
    lfo_cls = _find_class(trees["diff_bus_stage.py"], "DiffLFOStabilizer")

    eq_lim = float(consts["mix_graph.py"].get("DEFAULT_EQ_LIM_DB", 6.5))
    cab_rows = consts["diff_cab_ir.py"].get("_STUDIO_CAB_ROWS", ())
    n_cabs = len(cab_rows) if isinstance(cab_rows, (tuple, list)) else 12
    lfo_thresh = float(consts["diff_bus_stage.py"].get("LFO_PUMPING_RATIO_THRESH", 50.0))
    lfo_jsfx = _extract_jsfx_from_class(lfo_cls, consts["diff_bus_stage.py"])
    lfo_params = _extract_param_count(lfo_cls)

    t_dom = _classify_domain(transfers_fn)
    cab_dom = _classify_domain(cab_cls)
    lfo_dom = _classify_domain(lfo_cls)

    return (
        LeafOpInfo(
            title="VST Leaf & DiffCabIR Simplex",
            symbol=f"vst_nodes + {cab_cls.name}",
            detail=f"M={n_cabs} cab IR bank \u00b7 O(N log N) L/R rFFT simplex",
            domain=cab_dom,
            source_file="diff_cab_ir.py",
        ),
        LeafOpInfo(
            title="5-Band Parametric EQ + HPF / LPF",
            symbol="compute_track_transfers()",
            detail=f"\u00b1{eq_lim:.1f} dB RBJ batch transfer H_eq(\u03c9) + LPF gate",
            domain=t_dom,
            source_file="mix_graph.py",
        ),
        LeafOpInfo(
            title="Fractional Delay \u00b7 Polarity \u00b7 Gain / Pan",
            symbol="delay_ms \u00b7 cos(pol_theta) \u00b7 fader/pan",
            detail="\u00b12 ms phase delay \u00b7 hard/soft polarity \u00b7 \u00b11.8 dB pan",
            domain=t_dom,
            source_file="mix_graph.py",
        ),
        LeafOpInfo(
            title="Sub-Band LFO Stabilizer",
            symbol=f"{lfo_cls.name} ({lfo_params}p)",
            detail=f"{lfo_jsfx} \u00b7 1\u20136 Hz pump >{lfo_thresh:.0f}\u00d7 gated",
            domain=lfo_dom,
            source_file="diff_bus_stage.py",
        ),
    )


def _extract_unmask_edges(trees: dict[str, ast.Module]) -> tuple[UnmaskEdgeInfo, ...]:
    try:
        fn = _find_func(trees["track_topology.py"], "_infer_unmask_edges_impl")
    except KeyError:
        fn = _find_func(trees["track_topology.py"], "infer_unmask_edges")
    sub_fn = _find_func(trees["diff_bus_stage.py"], "_diff_sub_pocket_sc")
    mid_fn = _find_func(trees["diff_bus_stage.py"], "_diff_mid_unmask")
    sub_dom = _classify_domain(sub_fn)
    mid_dom = _classify_domain(mid_fn)

    edges: list[UnmaskEdgeInfo] = []
    for sub in ast.walk(fn):
        if isinstance(sub, ast.For) and isinstance(sub.iter, ast.Tuple):
            for elt in sub.iter.elts:
                if isinstance(elt, ast.Tuple) and len(elt.elts) >= 7:
                    src = _literal_or_none(elt.elts[0])
                    dsts = _literal_or_none(elt.elts[1])
                    kind = _literal_or_none(elt.elts[3])
                    lo_hz = _literal_or_none(elt.elts[4])
                    hi_hz = _literal_or_none(elt.elts[5])
                    mode = _literal_or_none(elt.elts[6])
                    if (
                        isinstance(src, str)
                        and isinstance(dsts, tuple)
                        and isinstance(kind, str)
                        and isinstance(lo_hz, (int, float))
                        and isinstance(hi_hz, (int, float))
                        and isinstance(mode, str)
                    ):
                        is_sub = kind == "sub_pocket"
                        edges.append(
                            UnmaskEdgeInfo(
                                src_role=src,
                                dst_roles="/".join(str(d) for d in dsts),
                                kind=kind,
                                lo_hz=float(lo_hz),
                                hi_hz=float(hi_hz),
                                mode=mode,
                                dsp_fn="_diff_sub_pocket_sc" if is_sub else "_diff_mid_unmask",
                                domain=sub_dom if is_sub else mid_dom,
                            )
                        )
    if not edges:
        raise RuntimeError(
            "Failed to introspect default UnmaskEdge entries from infer_unmask_edges"
        )
    return tuple(edges)


def _extract_bus_groups(
    trees: dict[str, ast.Module],
    consts: dict[str, dict[str, object]],
) -> tuple[tuple[str, tuple[DspModuleInfo, ...]], ...]:
    dmg_cls = _find_class(trees["mix_graph.py"], "DiffMixGraph")
    init_fn = _find_func(dmg_cls, "__init__")

    class_index: dict[str, tuple[ast.ClassDef, str, dict[str, object]]] = {}
    for fname in (
        "diff_bus_stage.py",
        "diff_dynamics.py",
        "diff_p1_studio.py",
        "diff_master_chain.py",
        "diff_fdn.py",
    ):
        for node in trees[fname].body:
            if isinstance(node, ast.ClassDef):
                class_index[node.name] = (node, fname, consts[fname])

    slot_to_role: dict[str, str] = {
        "kick_punch": "Drums",
        "drum_bus": "Drums",
        "snare_bus": "Drums",
        "cym_deharsh": "Drums",
        "bleed_mics": "Drums",
        "bass_bus": "Bass",
        "rhythm_gtr": "Guitars / Mids",
        "gtr_bus": "Guitars / Mids",
        "synth_bus": "Guitars / Mids",
        "deharsh_tracks": "Guitars / Mids",
        "vocal_bus": "Vocals / Lead",
        "lead_bus": "Vocals / Lead",
        "room_aux": "Space / Spatial Aux V2",
        "master_pre": "Master Pre-Rack",
    }

    discovered: list[tuple[str, str, str, bool]] = []

    def _call_cls_name(call: ast.AST) -> str | None:
        if isinstance(call, ast.Call):
            if isinstance(call.func, ast.Name):
                return call.func.id
            if isinstance(call.func, ast.Attribute):
                return call.func.attr
        return None

    def _walk_stmts(stmts: Sequence[ast.stmt], cur_slot: str, is_ext: bool) -> None:
        for st in stmts:
            if isinstance(st, ast.If):
                test_src = ast.unparse(st.test)
                next_slot = cur_slot
                for sk in slot_to_role:
                    if f'bus_slots["{sk}"]' in test_src or f"bus_slots['{sk}']" in test_src:
                        next_slot = sk
                        break
                next_ext = is_ext or ("extended_bus_fx" in test_src)
                _walk_stmts(st.body, next_slot, next_ext)
                _walk_stmts(st.orelse, cur_slot, is_ext)
            elif isinstance(st, ast.Assign):
                targets = st.targets
                if (
                    len(targets) == 1
                    and isinstance(targets[0], ast.Tuple)
                    and isinstance(st.value, ast.Tuple)
                ):
                    pairs = list(zip(targets[0].elts, st.value.elts, strict=False))
                else:
                    pairs = [(targets[0], st.value)]
                for tgt, val in pairs:
                    if (
                        isinstance(tgt, ast.Subscript)
                        and isinstance(tgt.value, ast.Attribute)
                        and tgt.value.attr == "bus_fx"
                    ):
                        mk = _literal_or_none(tgt.slice)
                        cname = _call_cls_name(val)
                        if isinstance(mk, str) and cname:
                            discovered.append((mk, cname, cur_slot, is_ext))
            elif (
                isinstance(st, ast.AnnAssign)
                and isinstance(st.target, ast.Attribute)
                and st.value is not None
            ):
                if st.target.attr == "deharsh_node":
                    for sub in ast.walk(st.value):
                        cname = _call_cls_name(sub)
                        if cname and cname in class_index:
                            discovered.append(("deharsh_node", cname, "deharsh_tracks", False))
                            break
                elif st.target.attr == "fdn_aux":
                    for sub in ast.walk(st.value):
                        cname = _call_cls_name(sub)
                        if cname and cname in class_index:
                            discovered.append(("fdn_aux", cname, "room_aux", False))
                            break
                elif st.target.attr in ("master_glue", "master_mb"):
                    for sub in ast.walk(st.value):
                        cname = _call_cls_name(sub)
                        if cname and cname in class_index:
                            discovered.append((st.target.attr, cname, "master_pre", False))
                            break
                elif st.target.attr == "bleed_expander":
                    for sub in ast.walk(st.value):
                        cname = _call_cls_name(sub)
                        if cname and cname in class_index:
                            discovered.append(("bleed_expander", cname, "bleed_mics", False))
                            break

    _walk_stmts(init_fn.body, "other", False)

    grouped: dict[str, list[DspModuleInfo]] = {
        "Drums": [],
        "Bass": [],
        "Guitars / Mids": [],
        "Vocals / Lead": [],
        "Space / Spatial Aux V2": [],
        "Master Pre-Rack": [],
    }
    seen: set[tuple[str, str, str]] = set()
    for _mod_key, cname, slot_key, is_ext in discovered:
        if cname not in class_index:
            continue
        cls_node, fname, fconsts = class_index[cname]
        role_group = slot_to_role.get(slot_key, "Guitars / Mids")
        dedup_key = (role_group, cname, slot_key)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        jsfx = _extract_jsfx_from_class(cls_node, fconsts)
        if not jsfx and cname == "DiffFDNDepth":
            jsfx = str(consts["diff_fdn.py"].get("FDN_JSFX_PATH", "alchemist/fdn_depth"))
        pcount = _extract_param_count(cls_node)
        if pcount == 0 and cname == "DiffFDNDepth":
            bounds = consts["diff_fdn.py"].get("FDN_SLIDER_BOUNDS")
            pcount = len(bounds) if isinstance(bounds, dict) else 8
        elif pcount == 0 and cname == "_DiffSubContour":
            pcount = 3
        grouped[role_group].append(
            DspModuleInfo(
                class_name=cname,
                source_file=fname,
                jsfx_path=jsfx,
                domain=_classify_domain(cls_node),
                param_count=pcount,
                slot_key=slot_key,
                role_group=role_group,
                extended=is_ext,
                ctrl_modulated=_uses_ctrl_mod(cls_node),
            )
        )

    return tuple((grp, tuple(mods)) for grp, mods in grouped.items() if mods)


def _extract_master_chain(
    trees: dict[str, ast.Module],
    consts: dict[str, dict[str, object]],
) -> tuple[str, int, tuple[MasterPluginInfo, ...]]:
    rack_cls = _find_class(trees["diff_master_rack.py"], "CleanMasterRackV2")
    fwd_fn = _find_func(rack_cls, "forward")
    jsfx_tuple = consts["diff_master_rack.py"].get("CLEAN_MASTER_JSFX", ())
    if not isinstance(jsfx_tuple, tuple) or len(jsfx_tuple) < 6:
        raise RuntimeError("CLEAN_MASTER_JSFX missing or incomplete in diff_master_rack.py")

    cls_env: dict[str, list[str]] = {}
    svf10 = consts.get("diff_master_chain.py", {}).get("_SVF10_NAMES")
    if isinstance(svf10, (tuple, list)):
        cls_env["_SVF10_NAMES"] = [str(x) for x in svf10]
    for stmt in rack_cls.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id.endswith("_KEYS")
            and stmt.value is not None
        ):
            ks = _extract_rail_keys(stmt.value, cls_env)
            if ks:
                cls_env[stmt.target.id] = ks
    spec_keys: list[str] = []
    for stmt in rack_cls.body:
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "_SPEC"
        ):
            spec_keys = _extract_rail_keys(stmt.value, cls_env) or []

    stage_anchors: list[tuple[str, str, str, str, str, tuple[str, ...]]] = [
        (
            "alchemist/elliptical_ms_eq",
            "self.ellip(",
            "Elliptical M/S EQ",
            "LR4/AP2 + RBJ",
            "Phase-matched sub-mono + M/S EQ",
            (
                "mono_below_hz",
                "ellip_mono_pct",
                "quiet_ellip_mono_pct",
                "side_lmid_240_db",
                "mid_clar_550_db",
                "mid_pres_2k8_db",
                "side_air_4k_db",
                "side_width_db",
            ),
        ),
        (
            "alchemist/spectral_tilt_microeq_v2",
            "_MICROEQ_KEYS",
            "10-Band MicroEQ v2",
            "Cytomic SVF",
            "10-band SVF + M/S tilt + RMS gate",
            (
                "b01_",
                "b02_",
                "b03_",
                "b04_",
                "b05_",
                "b06_",
                "b07_",
                "b08_",
                "b09_",
                "b10_",
                "mid_tilt_db",
                "side_air_tilt_db",
            ),
        ),
        (
            "alchemist/auditory_unmask_eq",
            "_UNMASK_KEYS",
            "Auditory Unmask EQ",
            "_DiffUnmaskEQ",
            "24-Bark STFT + AR masking balance",
            ("unmask_",),
        ),
        (
            "alchemist/ms_tube_side_sculpt",
            "_TUBE_KEYS",
            "M/S Tube & Cohesion",
            "Triode / Pentode",
            "Side de-ess + >6k cohesion + tube",
            (
                "mid_triode_pct",
                "side_pentode_pct",
                "side_deess_",
                "cohesion_corr",
                "max_side_tuck_db",
            ),
        ),
        (
            "alchemist/sub_contour",
            "_SUBC_KEYS",
            "Sub Contour",
            "_DiffSubContour",
            "4096-pt STFT + 21-tap Gaussian sub",
            ("sub_contrast_pct", "sub_gain_db", "sub_high_hz"),
        ),
        (
            "alchemist/adaptive_dual_limiter",
            "_ADL_KEYS",
            "Adaptive Dual Limiter v3",
            "Opto + 2x-OS ISP",
            "Opto + clip-pre-lim + M/S + ISP lim",
            (
                "input_drive_db",
                "opto_gr_cap_db",
                "sub_shave_db",
                "trans_rel_ms",
                "sust_rel_ms",
                "tp_ceiling_db",
                "bb_clip_amt",
                "ms_link_pct",
            ),
        ),
    ]

    stmt_srcs = [(idx, st, ast.unparse(st)) for idx, st in enumerate(fwd_fn.body)]
    located: list[tuple[int, int, tuple[str, str, str, str, str, tuple[str, ...]]]] = []
    for entry in stage_anchors:
        anchor = entry[1]
        hit_idx = next((idx for idx, _st, src in stmt_srcs if anchor in src), None)
        if hit_idx is None:
            raise RuntimeError(f"Anchor {anchor!r} not found in CleanMasterRackV2.forward()")
        located.append((hit_idx, int(fwd_fn.body[hit_idx].lineno), entry))
    located.sort(key=lambda item: item[0])

    unmask_cls = _find_class(trees["diff_master_chain.py"], "_DiffUnmaskEQ")
    subc_cls = _find_class(trees["diff_master_chain.py"], "_DiffSubContour")

    plugins: list[MasterPluginInfo] = []
    for order_pos, (stmt_i, _lineno, entry) in enumerate(located):
        jsfx_path, anchor, title, impl_ref, detail, prefixes = entry
        next_stmt_i = (
            located[order_pos + 1][0] if order_pos + 1 < len(located) else len(fwd_fn.body)
        )
        block_mod = ast.Module(body=list(fwd_fn.body[stmt_i:next_stmt_i]), type_ignores=[])

        ctrl_keys: list[str] = []
        for sub in ast.walk(block_mod):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "_cm"
                and sub.args
            ):
                ck = _literal_or_none(sub.args[0])
                if isinstance(ck, str) and ck not in ctrl_keys:
                    ctrl_keys.append(ck)

        if anchor == "_UNMASK_KEYS":
            dom = _classify_domain(unmask_cls)
        elif anchor == "_SUBC_KEYS":
            dom = _classify_domain(subc_cls)
        elif anchor == "_MICROEQ_KEYS":
            dom = "freq"
        elif anchor == "_IRC_KEYS":
            dom = "time"
        elif anchor == "self.ellip(":
            dom = "freq"
        elif anchor == "_TUBE_KEYS":
            dom = "hybrid"
        else:
            dom = _classify_domain(block_mod)

        pcount = sum(1 for k in spec_keys if any(k.startswith(pf) for pf in prefixes))
        plugins.append(
            MasterPluginInfo(
                order_idx=order_pos + 1,
                jsfx_path=jsfx_path,
                title=title,
                impl_ref=impl_ref,
                detail=detail,
                domain=dom,
                param_count=pcount,
                ctrl_keys=tuple(ctrl_keys),
            )
        )

    return rack_cls.name, len(spec_keys), tuple(plugins)


def _extract_control_field(
    trees: dict[str, ast.Module],
    consts: dict[str, dict[str, object]],
) -> ControlFieldInfo:
    ncf_model_tree = trees["optimize/ncf/ncf_model.py"]
    ncf_export_tree = trees["optimize/ncf/ncf_export.py"]
    ncf_consts = consts["optimize/ncf/ncf_model.py"]
    cls = _find_class(ncf_model_tree, "NeuralMixControlField")
    init_fn = _find_func(cls, "__init__")
    build_fn = _find_func(ncf_export_tree, "build_control_channel_specs")
    traj_fn = _find_func(ncf_model_tree, "extract_8d_musical_state_trajectory")

    phi_raw = ncf_consts.get("PHI8_NAMES", ())
    phi_names = tuple(str(x) for x in phi_raw) if isinstance(phi_raw, tuple) else ()
    rank = int(ncf_consts.get("DEFAULT_RANK", 4))
    slew_cap = float(ncf_consts.get("CONTROL_FIELD_SLEW_CAP_DB_S", 0.15))

    hidden_dim = 16
    for arg, dflt in zip(init_fn.args.kwonlyargs, init_fn.args.kw_defaults, strict=False):
        if arg.arg == "hidden_dim" and dflt is not None:
            val = _literal_or_none(dflt)
            if isinstance(val, int):
                hidden_dim = val

    tau_s = 4.5
    pos_defaults = list(traj_fn.args.defaults)
    pos_args = traj_fn.args.args[-len(pos_defaults) :] if pos_defaults else []
    for arg, dflt in zip(pos_args, pos_defaults, strict=False):
        if arg.arg == "tau_s":
            val = _literal_or_none(dflt)
            if isinstance(val, (int, float)):
                tau_s = float(val)

    volenvs: list[str] = []
    parmenvs: list[str] = []
    for sub in ast.walk(build_fn):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id == "ControlChannelSpec"
        ) and len(sub.args) >= 2:
            key = _literal_or_none(sub.args[0])
            kind = _literal_or_none(sub.args[1])
            if isinstance(key, str) and isinstance(kind, str):
                if kind == "volenv2":
                    volenvs.append(key)
                else:
                    parmenvs.append(key)

    return ControlFieldInfo(
        class_name=cls.name,
        rank=rank,
        hidden_dim=hidden_dim,
        slew_cap_db_s=slew_cap,
        tau_s=tau_s,
        phi_names=phi_names,
        volenv_channels=tuple(volenvs),
        parmenv_channels=tuple(parmenvs),
    )


def introspect_dsp_chain(hc_dir: Path = HC_DIR) -> DspChainSpec:
    """Introspect the live Python AST across the differentiable DSP modules."""
    trees = {fname: _parse_module(hc_dir / fname) for fname in SOURCE_FILES}
    trees["track_topology.py"] = _parse_module(hc_dir / "track_topology.py")
    consts = {fname: _collect_constants(tree) for fname, tree in trees.items()}

    dsp_classes: set[str] = set()
    for fname, tree in trees.items():
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_Bounded"):
                bases = {ast.unparse(b) for b in node.bases}
                if any(
                    b
                    in (
                        "nn.Module",
                        "_BoundedParamModule",
                        "_BoundedDynamicsModule",
                        "_BoundedP1Module",
                        "Module",
                    )
                    for b in bases
                ):
                    dsp_classes.add(f"{fname}:{node.name}")

    leaf_ops = _extract_leaf_ops(trees, consts)
    unmask_edges = _extract_unmask_edges(trees)
    bus_groups = _extract_bus_groups(trees, consts)
    master_cls, master_pcount, master_plugins = _extract_master_chain(trees, consts)
    ctrl = _extract_control_field(trees, consts)

    return DspChainSpec(
        source_files=SOURCE_FILES,
        leaf_ops=leaf_ops,
        unmask_edges=unmask_edges,
        bus_groups=bus_groups,
        master_class_name=master_cls,
        master_param_count=master_pcount,
        master_plugins=master_plugins,
        control_field=ctrl,
        total_dsp_classes=len(dsp_classes),
    )
