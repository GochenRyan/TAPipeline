"""Thin Maya 2026 menu UI adapters for TAPipeline > Character multi-level menu.

Zero business logic here: every callback reads Maya selection, invokes pure Python
services from tapipeline_char_check / tapipeline_char_ops, highlights offending
components in the viewport, and logs/displays concise results.
"""

from __future__ import annotations

import json
import os
from typing import Any

from maya import cmds

from tapipeline_bootstrap import logger as _logger
from tapipeline_char_check import (
    check_hierarchy_for_root,
    check_mesh_intersections,
    check_selected_seam_pair,
    check_uv2_and_colorset,
    inspect_selected_meshes,
    resolve_selected_mesh_shapes,
)
from .ops import (
    export_clean_usd_and_fbx,
    init_three_uv_sets_and_colorset,
    lock_seam_verts_and_normals,
    prune_skin_weights,
)


def _is_batch() -> bool:
    try:
        return bool(cmds.about(batch=True))
    except Exception:
        return True


def _present_result(
    title: str,
    passed: bool,
    summary_lines: list[str],
    payload: dict[str, Any],
    problem_components: list[str] | None = None,
) -> dict[str, Any]:
    """Log detailed JSON, highlight offending viewport components, and show concise dialog in GUI mode."""
    log = _logger.get_logger()
    status = "PASS" if passed else "FAIL"
    msg = "\n".join(summary_lines)
    log.info("[%s] %s\n%s", status, title, msg)
    print(f"\n=== [TAPipeline Character] {title}: {status} ===")
    print(msg)

    comps = [c for c in (problem_components or []) if c]
    if comps:
        try:
            cmds.select(comps, replace=True)
            print(f"Highlighted {len(comps)} offending component(s) in viewport.")
        except Exception:
            pass

    if not _is_batch():
        icon = "information" if passed else "warning"
        dialog_text = f"[{status}]\n\n{msg}"
        if comps:
            dialog_text += f"\n\n已自动在视口选中 {len(comps)} 个问题组件。"
        cmds.confirmDialog(title=f"TAPipeline - {title}", message=dialog_text, button=["OK"], icon=icon)

    return payload


def _warn_selection(title: str, hint: str) -> dict[str, Any]:
    log = _logger.get_logger()
    log.warning("[%s] %s", title, hint)
    if not _is_batch():
        cmds.confirmDialog(title=f"TAPipeline - {title}", message=hint, button=["OK"], icon="warning")
    return {"passed": False, "error": hint}


# ---------------------------------------------------------------------------
# Check (Selected) — Read-only QA actions
# ---------------------------------------------------------------------------

def action_inspect_selected_meshes(*_args) -> dict[str, Any]:
    title = "Inspect Selected Meshes"
    shapes = resolve_selected_mesh_shapes()
    if not shapes:
        return _warn_selection(title, "请先选择至少 1 个网格或其父级组（如 geo_grp）。")

    res = inspect_selected_meshes(shapes)
    lines = [
        f"检查网格数: {res['mesh_count']}  |  总顶点: {res['total_vertices']}  |  总三角面: {res['total_triangles']}",
        f"异常网格数: {res['failed_count']}",
        "",
    ]
    for m in res["meshes"]:
        sk = m["skin"]
        bone_txt = f"bones={sk.get('active_bone_count', 0)}/{sk.get('bone_count', 0)} maxInf={sk.get('max_influences', 0)}" if sk.get("has_skin") else "no-skin"
        tag = "PASS" if not m["issues"] else f"FAIL ({', '.join(m['issues'])})"
        lines.append(
            f"• {m['name']}: v={m['vertices']} t={m['triangles']} {bone_txt} "
            f"bs={m['blendshapes']['target_count']} hash={m['topo_edge_hash']} -> {tag}"
        )
    return _present_result(title, res["passed"], lines, res, res.get("problem_components"))


def action_check_seam_and_normals(*_args) -> dict[str, Any]:
    title = "Check Seam & Normals"
    shapes = resolve_selected_mesh_shapes()
    if len(shapes) != 2:
        return _warn_selection(title, f"请恰好选择 2 个需要对比接缝的网格（当前选中 {len(shapes)} 个）。")

    res = check_selected_seam_pair(shapes)
    lines = [
        f"对比网格: {res.get('mesh_a')} <-> {res.get('mesh_b')}",
        f"匹配边界边: {res.get('matched_edges', 0)} / {res.get('total_edges', 0)}",
        f"最大边端点缝隙: {res.get('max_edge_gap_mm', 0.0):.6f} mm (红线 <= 0.001 mm)",
        f"逐面顶点法线最大夹角: {res.get('max_normal_deg', 0.0):.4f}° (红线 <= 1.0°)",
        f"法线超标顶点数: {res.get('normals_over_limit_verts', 0)}",
    ]
    return _present_result(title, bool(res.get("passed")), lines, res, res.get("problem_components"))


def action_check_triangle_intersections(*_args) -> dict[str, Any]:
    title = "Check Triangle Intersections"
    shapes = resolve_selected_mesh_shapes()
    if not shapes:
        return _warn_selection(title, "请先选择 1 个或多个网格（支持直接选 guide_grp / geo_grp）。")

    res = check_mesh_intersections(shapes, check_self=True, check_pairs=True)
    lines = [
        f"检测网格数: {res['mesh_count']}  |  穿插三角面对总数: {res['total_intersections']}",
        "",
    ]
    for pair_key, pinfo in res["pairs"].items():
        cnt = pinfo["hit_pairs"]
        mark = "PASS" if cnt == 0 else f"FAIL ({cnt} pairs)"
        lines.append(f"• {pair_key}: {mark}")
    return _present_result(title, res["passed"], lines, res, res.get("problem_components"))


def action_check_uv2_and_colorset(*_args) -> dict[str, Any]:
    title = "Check UV2 & colorSet_npr"
    shapes = resolve_selected_mesh_shapes()
    if not shapes:
        return _warn_selection(title, "请先选择至少 1 个网格或其父级组。")

    res = check_uv2_and_colorset(shapes)
    lines = [f"检查网格数: {res['mesh_count']}", ""]
    for m in res["meshes"]:
        tag = "PASS" if m["passed"] else f"FAIL ({', '.join(m['issues'])})"
        lines.append(f"• {m['name']}: UVs={m['uv_sets']} (max={m['uv_max_abs']}) CS={m['color_sets']} -> {tag}")
    if res["uv2_seam_continuity"]:
        lines.append("")
        lines.append("跨网格 UV2 接缝连续性:")
        for k, v in res["uv2_seam_continuity"].items():
            lines.append(f"• {k}: matched={v['matched_verts']} max_diff={v['max_uv2_diff']} -> {'PASS' if v['passed'] else 'FAIL'}")
    return _present_result(title, res["passed"], lines, res)


def action_check_hierarchy_under_selected_root(*_args) -> dict[str, Any]:
    title = "Check Hierarchy Under Selected Root"
    sel = cmds.ls(selection=True, long=True) or []
    if not sel:
        return _warn_selection(title, "请先选择角色顶层根组（如 |female_base_m1）。")

    res = check_hierarchy_for_root(sel[0])
    lines = [
        f"骨骼组路径: {res.get('rig_group_path')}",
        f"期望根骨: {res.get('expected_root_joint')}",
        f"骨骼总数: {res.get('joints_total', 0)} (合规在组内: {res.get('joints_inside', 0)})",
        f"越界骨骼数: {len(res.get('joints_outside', []))}",
        f"非单位缩放 S!=(1,1,1) 骨骼数: {len(res.get('non_unit_scale_joints', []))}",
    ]
    bad = list(res.get("joints_outside", [])) + list(res.get("non_unit_scale_joints", []))
    return _present_result(title, bool(res.get("passed")), lines, res, bad)


# ---------------------------------------------------------------------------
# Fix / Setup (Selected) — Reusable write operations (Undo-chunked)
# ---------------------------------------------------------------------------

def action_lock_seam_verts_and_normals(*_args) -> dict[str, Any]:
    title = "Lock Seam Verts & Normals"
    sel = cmds.ls(selection=True, long=True) or []
    tfs = []
    for n in sel:
        shs = resolve_selected_mesh_shapes([n])
        if shs:
            p = (cmds.listRelatives(shs[0], parent=True, fullPath=True) or [n])[0]
            if p not in tfs:
                tfs.append(p)
    if len(tfs) != 2:
        return _warn_selection(title, "请按顺序选择 2 个网格：第 1 个为待修复网格，第 2 个为参考母版网格。")

    cmds.undoInfo(openChunk=True, chunkName="TAPipeline_LockSeamVertsAndNormals")
    try:
        res = lock_seam_verts_and_normals(tfs[0], tfs[1], search_radius_mm=0.5)
    finally:
        cmds.undoInfo(closeChunk=True)

    lines = [
        f"待修网格: {tfs[0].rsplit('|', 1)[-1]}  ->  参考母版: {tfs[1].rsplit('|', 1)[-1]}",
        f"吸附锁定接缝点数: {res.get('snapped_pairs', 0)}",
        f"最大顶点移动量: {res.get('max_move_mm', 0.0):.6f} mm",
    ]
    return _present_result(title, res.get("snapped_pairs", 0) > 0, lines, res)


def action_init_three_uv_sets_and_colorset(*_args) -> dict[str, Any]:
    title = "Init 3 UV Sets & colorSet_npr"
    shapes = resolve_selected_mesh_shapes()
    if not shapes:
        return _warn_selection(title, "请先选择 1 个或多个需要写入 3 套 UV 与 colorSet_npr 的网格。")

    cmds.undoInfo(openChunk=True, chunkName="TAPipeline_Init3UVAndColorSet")
    try:
        res = init_three_uv_sets_and_colorset(shapes)
    finally:
        cmds.undoInfo(closeChunk=True)

    lines = [
        f"处理网格数: {res['mesh_count']}",
        f"UV2 语义边界(cm): {res['semantic_bounds_cm']}",
        "已写入: UV0=map1 / UV1=uvSet_line / UV2=uvSet_semantic + colorSet_npr (ShapeOrig 无损)",
    ]
    return _present_result(title, res["passed"], lines, res)


def action_prune_skin_weights(*_args) -> dict[str, Any]:
    title = "Prune Skin Weights (>=1e-3, Top-4)"
    shapes = resolve_selected_mesh_shapes()
    if not shapes:
        return _warn_selection(title, "请先选择 1 个或多个带蒙皮的网格或其父级组。")

    cmds.undoInfo(openChunk=True, chunkName="TAPipeline_PruneSkinWeights")
    try:
        res = prune_skin_weights(shapes, min_weight=1e-3, max_influences=4)
    finally:
        cmds.undoInfo(closeChunk=True)

    lines = [
        f"处理网格数: {res['mesh_count']}  |  修改顶点数: {res['total_verts_modified']}",
        f"规则: 剪枝 < {res['min_weight']} + 限制 Top-{res['max_influences']} 两轮重归一",
    ]
    for m in res["meshes"]:
        if m.get("has_skin"):
            lines.append(f"• {m['mesh']}: modified={m['verts_modified']}/{m['vertices']} maxInf={m['max_influences_after']}")
        else:
            lines.append(f"• {m['mesh']}: 无 skinCluster（已跳过）")
    return _present_result(title, res["passed"], lines, res)


# ---------------------------------------------------------------------------
# Export — Clean USD + FBX with Contracts (non-destructive)
# ---------------------------------------------------------------------------

def action_export_clean_usd_and_fbx(*_args, out_dir: str | None = None, basename: str | None = None) -> dict[str, Any]:
    title = "Export Clean USD & FBX"
    if out_dir is None:
        if _is_batch():
            return _warn_selection(title, "Batch 模式下请显式传入 out_dir 参数。")
        picked = cmds.fileDialog2(fileMode=3, caption="选择 Clean USD & FBX 导出目录")
        if not picked:
            return {"passed": False, "cancelled": True}
        out_dir = picked[0]

    sel = cmds.ls(selection=True, long=True) or []
    root_name = sel[0].strip("|").split("|")[0] if sel else None
    if basename is None:
        scene_path = cmds.file(q=True, sceneName=True) or ""
        if scene_path:
            basename = os.path.splitext(os.path.basename(scene_path))[0]
        else:
            basename = root_name or "character_export"

    res = export_clean_usd_and_fbx(out_dir=out_dir, basename=basename, root_group_name=root_name)
    lines = [
        f"导出根组: {res['root_group']}",
        f"OpenUSD: {res['output_usd']}",
        f"FBX:     {res['output_fbx']}",
        f"导出期剥离辅助组: {res['stripped_groups']} (当前场景已自动还原)",
        f"导出期解耦 BS 连线数: {res['decoupled_bs_links']} (当前场景已自动还原)",
    ]
    return _present_result(title, res["passed"], lines, res)
