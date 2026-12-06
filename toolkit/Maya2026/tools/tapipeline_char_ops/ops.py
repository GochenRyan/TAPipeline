"""Reusable Maya 2026 character write & neutral export services (M1–M7 shared layer).

Pure Python Services with zero UI dependencies so Maya top-bar menus, PySide6 panels,
mayapy Headless CI, and future Maya MCP tools all call the exact same functions.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from maya import cmds
from maya.api import OpenMaya as om
from maya.api import OpenMayaAnim as oma

from tapipeline_char_check import resolve_selected_mesh_shapes
from tapipeline_char_template.m1_cleaner import _export_clean_fbx, _find_skin_cluster, _get_primary_shape, lock_seam_vertices_and_normals
from tapipeline_char_template.m1_modular import WEIGHT_PRUNE_EPS, _dag_path
from tapipeline_char_template.m1_npr_guides import (
    DEFAULT_BODY_COLORSET,
    FACE_SG_COLORSET_MAP,
    _stamp_usd_v003_contracts,
    apply_three_uv_sets_and_colorset,
)

# Frozen M1 female_medium_158cm UV2 semantic coordinate bounds (cm)
FEMALE_BASE_SEMANTIC_BOUNDS: dict[str, float] = {
    "y_min_cm": 0.0,
    "y_max_cm": 158.3545,
    "x_max_abs_cm": 69.4477,
}


def _resolve_selected_mesh_transforms(nodes: list[str] | None = None) -> list[str]:
    """Resolve selection or explicit node list into unique mesh transform full paths."""
    shapes = resolve_selected_mesh_shapes(nodes)
    transforms: list[str] = []
    seen: set[str] = set()
    for sh in shapes:
        parent = (cmds.listRelatives(sh, parent=True, fullPath=True) or [sh])[0]
        if parent not in seen:
            seen.add(parent)
            transforms.append(parent)
    return transforms


def lock_seam_verts_and_normals(
    source_transform: str,
    target_transform: str,
    search_radius_mm: float = 0.5,
) -> dict[str, Any]:
    """Snap boundary vertices & lock unified face-vertex normals of source_transform onto target_transform (reference)."""
    return lock_seam_vertices_and_normals(
        source_transform,
        target_transform,
        search_radius_mm=search_radius_mm,
    )


def init_three_uv_sets_and_colorset(
    nodes: list[str] | None = None,
    semantic_bounds: dict[str, float] | None = None,
    default_rgba: tuple[float, float, float, float] = DEFAULT_BODY_COLORSET,
) -> dict[str, Any]:
    """Inject Blueprint §2.3 UV0(map1)/UV1(uvSet_line)/UV2(uvSet_semantic) + colorSet_npr onto selected meshes.

    Defaults to frozen M1 female_base semantic bounds so any new M2 garment matches the body's UV2 seamlessly.
    """
    transforms = _resolve_selected_mesh_transforms(nodes)
    bounds = dict(semantic_bounds or FEMALE_BASE_SEMANTIC_BOUNDS)
    reports: list[dict[str, Any]] = []
    for tf in transforms:
        short = tf.rsplit("|", 1)[-1]
        sg_map = FACE_SG_COLORSET_MAP if short == "geo_female_face" else None
        reports.append(
            apply_three_uv_sets_and_colorset(
                tf,
                semantic_bounds=bounds,
                sg_color_map=sg_map,
                default_rgba=default_rgba,
            )
        )
    return {
        "mesh_count": len(reports),
        "semantic_bounds_cm": bounds,
        "meshes": reports,
        "passed": len(reports) > 0,
    }


def prune_skin_weights(
    nodes: list[str] | None = None,
    min_weight: float = WEIGHT_PRUNE_EPS,
    max_influences: int = 4,
) -> dict[str, Any]:
    """Prune skin weights < min_weight (default 1e-3), cap to Top-N influences, and two-pass re-normalize.

    Guarantees MA / FBX / OpenUSD per-vertex skin weight parity (eliminates FBX <1e-3 truncation drift).
    """
    transforms = _resolve_selected_mesh_transforms(nodes)
    results: list[dict[str, Any]] = []
    total_verts_modified = 0

    for tf in transforms:
        shape = _get_primary_shape(tf)
        sc = _find_skin_cluster(shape)
        if not sc:
            results.append({"mesh": tf.rsplit("|", 1)[-1], "has_skin": False, "verts_modified": 0})
            continue

        dag = _dag_path(shape)
        sel = om.MSelectionList()
        sel.add(sc)
        skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
        comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
        weights, num_inf = skin_fn.getWeights(dag, comp)
        w = np.asarray(weights, dtype=np.float64).reshape(-1, num_inf)
        orig_w = w.copy()
        n_verts = w.shape[0]

        for vi in range(n_verts):
            row = w[vi]
            row[row < min_weight] = 0.0
            nz = np.where(row > 0.0)[0]
            if len(nz) > max_influences:
                top_k = nz[np.argsort(row[nz])[-max_influences:]]
                mask = np.zeros_like(row, dtype=bool)
                mask[top_k] = True
                row[~mask] = 0.0
            s = float(row.sum())
            if s > 0.0:
                row /= s
                row[row < min_weight] = 0.0
                s2 = float(row.sum())
                if s2 > 0.0:
                    row /= s2
            else:
                # Fallback: keep strongest original influence at 1.0
                best = int(np.argmax(orig_w[vi]))
                row[:] = 0.0
                row[best] = 1.0

        changed = int(np.sum(np.max(np.abs(w - orig_w), axis=1) > 1e-7))
        total_verts_modified += changed
        comp_all = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
        om.MFnSingleIndexedComponent(comp_all).addElements(list(range(n_verts)))
        skin_fn.setWeights(
            dag,
            comp_all,
            om.MIntArray(list(range(num_inf))),
            om.MDoubleArray(w.ravel().tolist()),
            False,
        )
        max_inf_after = int(np.max(np.sum(w > 1e-6, axis=1))) if n_verts else 0
        results.append(
            {
                "mesh": tf.rsplit("|", 1)[-1],
                "has_skin": True,
                "skin_cluster": sc,
                "vertices": n_verts,
                "verts_modified": changed,
                "max_influences_after": max_inf_after,
            }
        )

    return {
        "mesh_count": len(results),
        "min_weight": min_weight,
        "max_influences": max_influences,
        "total_verts_modified": total_verts_modified,
        "meshes": results,
        "passed": len(results) > 0,
    }


def _detect_root_group(root_group_name: str | None = None) -> str:
    if root_group_name:
        path = f"|{root_group_name.strip('|').split('|')[0]}"
        if cmds.objExists(path):
            return path
        raise ValueError(f"Root group not found: {path}")
    sel = cmds.ls(selection=True, long=True) or []
    if sel:
        top = f"|{sel[0].strip('|').split('|')[0]}"
        if cmds.objExists(top):
            return top
    if cmds.objExists("|female_base_m1"):
        return "|female_base_m1"
    # Pick first non-camera top-level transform
    default_cams = {"|persp", "|top", "|front", "|side"}
    for n in cmds.ls(assemblies=True, long=True) or []:
        if n not in default_cams:
            return n
    raise ValueError("No exportable top-level character root group found.")


def export_clean_usd_and_fbx(
    out_dir: str,
    basename: str,
    root_group_name: str | None = None,
    strip_groups: tuple[str, ...] = ("proxy_normals_grp",),
    decouple_shadow_proxy_bs: bool = True,
) -> dict[str, Any]:
    """Non-destructively export clean OpenUSD 0.32 + FBX with Blueprint §2.2 stripping & contract stamping.

    Temporarily detaches strip_groups (e.g. proxy_normals_grp) and cross-mesh BS links during selection export,
    then restores the live Maya scene identically in a finally block so artists never lose unsaved work.
    """
    from maya import mel

    root_path = _detect_root_group(root_group_name)
    root_short = root_path.strip("|")
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    out_fbx = os.path.join(out_dir, f"{basename}.fbx")
    out_usd = os.path.join(out_dir, f"{basename}.usd")

    saved_sel = cmds.ls(selection=True, long=True) or []
    detached_groups: list[tuple[str, str]] = []  # (world_path, original_parent)
    decoupled_conns: list[tuple[str, str]] = []  # (src_plug, dst_plug)

    try:
        # 1. Temporarily move strip_groups (e.g. proxy_normals_grp) out of root_path so selection export omits them
        for gname in strip_groups:
            gpath = f"{root_path}|{gname}"
            if cmds.objExists(gpath):
                moved = cmds.parent(gpath, world=True)[0]
                detached_groups.append((cmds.ls(moved, long=True)[0], root_path))

        # 2. Temporarily decouple live Maya BS link (bs_female_face -> bs_face_shadow_proxy) for clean USD export
        if decouple_shadow_proxy_bs and cmds.objExists("bs_face_shadow_proxy"):
            conns = cmds.listConnections("bs_face_shadow_proxy.w", plugs=True, connections=True, source=True, destination=False) or []
            for i in range(0, len(conns), 2):
                dst_plug, src_plug = conns[i], conns[i + 1]
                if cmds.isConnected(src_plug, dst_plug):
                    cmds.disconnectAttr(src_plug, dst_plug)
                    decoupled_conns.append((src_plug, dst_plug))

        # 3. Export clean FBX (selection=True on root_path) preserving custom LayerElementNormal
        cmds.loadPlugin("fbxmaya", quiet=True)
        cmds.select(root_path, replace=True)
        mel.eval("FBXResetExport;")
        mel.eval("FBXExportSmoothingGroups -v false;")
        mel.eval("FBXExportHardEdges -v false;")
        mel.eval("FBXExportTangents -v false;")
        mel.eval("FBXExportSmoothMesh -v false;")
        mel.eval("FBXExportSkins -v true;")
        mel.eval("FBXExportShapes -v true;")
        mel.eval("FBXExportInputConnections -v false;")
        mel.eval("FBXExportUpAxis y;")
        mel.eval(f'FBXExport -f "{out_fbx.replace(os.sep, "/")}" -s;')

        # 4. Export clean OpenUSD 0.32 (selection=True on root_path) & stamp tapipeline:* contracts
        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.select(root_path, replace=True)
        cmds.mayaUSDExport(
            file=out_usd,
            selection=True,
            defaultMeshScheme="none",
            exportUVs=True,
            exportColorSets=True,
            exportSkels="auto",
            exportSkin="auto",
            exportBlendShapes=True,
            exportDisplayColor=False,
        )
        _stamp_usd_v003_contracts(out_usd, root_group_name=root_short)

        return {
            "root_group": root_path,
            "output_fbx": out_fbx,
            "output_usd": out_usd,
            "stripped_groups": [g[0].rsplit("|", 1)[-1] for g in detached_groups],
            "decoupled_bs_links": len(decoupled_conns),
            "passed": os.path.isfile(out_fbx) and os.path.isfile(out_usd),
        }
    finally:
        # Restore Maya scene cleanly to its exact pre-export state
        for world_node, orig_parent in detached_groups:
            if cmds.objExists(world_node) and cmds.objExists(orig_parent):
                cmds.parent(world_node, orig_parent)
        for src_plug, dst_plug in decoupled_conns:
            if cmds.objExists(src_plug.split(".")[0]) and cmds.objExists(dst_plug.split(".")[0]):
                if not cmds.isConnected(src_plug, dst_plug):
                    cmds.connectAttr(src_plug, dst_plug, force=True)
        if saved_sel:
            existing = [s for s in saved_sel if cmds.objExists(s)]
            if existing:
                cmds.select(existing, replace=True)
            else:
                cmds.select(clear=True)
        else:
            cmds.select(clear=True)
