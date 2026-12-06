"""Clean and seam-lock a VRoid bare base FBX into an M1-compliant Maya template.

Pure Python service functions (no UI coupling) so Maya UI panels, mayapy CLI,
and future M7 Astra MCP tools all call the exact same logic.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from maya import cmds, mel
from maya.api import OpenMaya as om
from maya.api import OpenMayaAnim as oma

from tapipeline_char_check import (
    check_hierarchy_under_root,
    check_seam_edges_and_normals,
    check_seam_gap,
    inspect_scene,
)


def _dag_path(node: str) -> om.MDagPath:
    sel = om.MSelectionList()
    sel.add(node)
    return sel.getDagPath(0)


def _get_primary_shape(transform: str) -> str:
    shapes = cmds.listRelatives(transform, shapes=True, fullPath=True, type="mesh") or []
    for s in shapes:
        if not cmds.getAttr(s + ".intermediateObject"):
            return s
    raise RuntimeError(f"No non-intermediate mesh shape found under {transform}")


def _border_vertex_ids(shape: str) -> list[int]:
    dag = _dag_path(shape)
    it = om.MItMeshEdge(dag)
    ids: set[int] = set()
    while not it.isDone():
        if it.onBoundary():
            ids.add(it.vertexId(0))
            ids.add(it.vertexId(1))
        it.next()
    return sorted(ids)


def _border_edges(shape: str) -> list[tuple[int, int]]:
    dag = _dag_path(shape)
    it = om.MItMeshEdge(dag)
    edges: list[tuple[int, int]] = []
    while not it.isDone():
        if it.onBoundary():
            edges.append((it.vertexId(0), it.vertexId(1)))
        it.next()
    return edges


def _find_skin_cluster(shape: str) -> str | None:
    hist = cmds.listHistory(shape, pruneDagObjects=True) or []
    skins = cmds.ls(hist, type="skinCluster") or []
    return skins[0] if skins else None


def _find_blendshape_node(shape: str) -> str | None:
    hist = cmds.listHistory(shape, pruneDagObjects=True) or []
    nodes = cmds.ls(hist, type="blendShape") or []
    return nodes[0] if nodes else None


def _find_skeleton_root_joint(joints: list[str]) -> str:
    """Return the highest-level root joint (whose parent is not a joint)."""
    for j in joints:
        full = cmds.ls(j, long=True)
        if not full:
            continue
        cur = full[0]
        while True:
            parent = cmds.listRelatives(cur, parent=True, fullPath=True) or []
            if parent and cmds.nodeType(parent[0]) == "joint":
                cur = parent[0]
            else:
                return cur
    raise RuntimeError("Could not find skeleton root joint")


def _duplicate_clean_frozen(src_transform: str, name: str) -> str:
    """Duplicate a mesh transform, drop intermediate shapes & history, and freeze to T=0 R=0 S=1."""
    dup = cmds.duplicate(src_transform, name=name, returnRootsOnly=True)[0]
    for s in cmds.listRelatives(dup, shapes=True, fullPath=True, type="mesh") or []:
        if cmds.getAttr(s + ".intermediateObject"):
            cmds.delete(s)
    cmds.delete(dup, constructionHistory=True)
    for attr in ("tx", "ty", "tz", "rx", "ry", "rz", "sx", "sy", "sz"):
        cmds.setAttr(f"{dup}.{attr}", lock=False)
    cmds.makeIdentity(dup, apply=True, translate=True, rotate=True, scale=True, normal=False)
    return dup


def strip_residual_blendshape_meshes(
    face_transform: str,
    prefix: str = "Fcl_",
    rename_bs_to: str = "bs_female_face",
) -> dict[str, Any]:
    """Delete residual FBX-imported BlendShape target meshes after verifying zero deform drift."""
    face_shape = _get_primary_shape(face_transform)
    bs_node = _find_blendshape_node(face_shape)
    if not bs_node:
        return {"deleted_count": 0, "bs_node": None, "target_count": 0, "max_diff_mm": 0.0}

    targets = cmds.listAttr(f"{bs_node}.w", multi=True) or []
    probe_targets = [t for t in ("Fcl_EYE_Close", "Fcl_MTH_A") if t in targets] or targets[:2]

    fn = om.MFnMesh(_dag_path(face_shape))
    for t in probe_targets:
        cmds.setAttr(f"{bs_node}.{t}", 1.0)
    pts_before = np.asarray([(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)

    residual = [
        t
        for t in (cmds.ls(type="transform", long=True) or [])
        if t.rsplit("|", 1)[-1].startswith(prefix)
        and cmds.listRelatives(t, shapes=True, type="mesh")
        and t != cmds.ls(face_transform, long=True)[0]
    ]
    if residual:
        cmds.delete(residual)

    fn = om.MFnMesh(_dag_path(face_shape))
    pts_after = np.asarray([(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    max_diff_mm = float(np.max(np.linalg.norm(pts_before - pts_after, axis=1))) * 10.0

    for t in probe_targets:
        cmds.setAttr(f"{bs_node}.{t}", 0.0)

    if rename_bs_to and bs_node != rename_bs_to:
        bs_node = cmds.rename(bs_node, rename_bs_to)

    return {
        "deleted_count": len(residual),
        "bs_node": bs_node,
        "target_count": len(targets),
        "max_diff_mm": round(max_diff_mm, 8),
    }


def _collect_face_uv_split_seam_twins(
    body_transform: str,
    face_transform: str,
    search_radius_mm: float = 0.5,
) -> dict[int, list[int]]:
    """Map each Body open-border vertex to ALL coincident Face open-border vertices (handles UV-seam splits)."""
    b_shape = _get_primary_shape(body_transform)
    f_shape = _get_primary_shape(face_transform)
    b_border = _border_vertex_ids(b_shape)
    f_border = _border_vertex_ids(f_shape)

    b_pts = om.MFnMesh(_dag_path(b_shape)).getPoints(om.MSpace.kWorld)
    f_pts = om.MFnMesh(_dag_path(f_shape)).getPoints(om.MSpace.kWorld)

    b_xyz = np.asarray([(b_pts[i].x, b_pts[i].y, b_pts[i].z) for i in b_border], dtype=np.float64)
    f_xyz = np.asarray([(f_pts[i].x, f_pts[i].y, f_pts[i].z) for i in f_border], dtype=np.float64)

    diff = b_xyz[:, None, :] - f_xyz[None, :, :]
    dist_mm = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)) * 10.0

    mapping: dict[int, list[int]] = {}
    for bi, bv in enumerate(b_border):
        hits = np.where(dist_mm[bi] <= search_radius_mm)[0]
        if len(hits) == 0:
            continue
        # Sort by distance so index 0 is canonical anchor vertex
        hits_sorted = sorted(hits.tolist(), key=lambda fi: float(dist_mm[bi, fi]))
        mapping[bv] = [f_border[fi] for fi in hits_sorted]
    return mapping


def _snap_uv_split_twins_on_mesh(transform: str, twin_groups: list[list[int]]) -> float:
    """Close micro-cracks between coincident UV-seam split vertices on a single mesh (e.g. 0.00246 mm jaw split)."""
    fn = om.MFnMesh(_dag_path(_get_primary_shape(transform)))
    pts = fn.getPoints(om.MSpace.kWorld)
    max_move_mm = 0.0
    for grp in twin_groups:
        if len(grp) < 2:
            continue
        anchor = pts[grp[0]]
        for vid in grp[1:]:
            p = pts[vid]
            d_mm = float(np.linalg.norm([p.x - anchor.x, p.y - anchor.y, p.z - anchor.z])) * 10.0
            if d_mm > 0.0:
                fn.setPoint(vid, om.MPoint(anchor.x, anchor.y, anchor.z), om.MSpace.kWorld)
                if d_mm > max_move_mm:
                    max_move_mm = d_mm
    return max_move_mm


def _rebake_frozen_face_with_blendshapes(
    raw_face: str,
    twin_groups: list[list[int]] | None = None,
    new_face_name: str = "geo_female_face",
    bs_name: str = "bs_female_face",
) -> tuple[str, dict[str, Any]]:
    """Rebuild Face with frozen T=0 R=0 S=1 cm transforms, closed UV-split border twins, and baked BS."""
    raw_shape = _get_primary_shape(raw_face)
    raw_bs = _find_blendshape_node(raw_shape)
    targets = list(cmds.listAttr(f"{raw_bs}.w", multi=True) or []) if raw_bs else []

    for t in targets:
        cmds.setAttr(f"{raw_bs}.{t}", 0.0)

    probe_targets = [t for t in ("Fcl_EYE_Close", "Fcl_MTH_A") if t in targets] or targets[:2]
    for t in probe_targets:
        cmds.setAttr(f"{raw_bs}.{t}", 1.0)
    raw_fn = om.MFnMesh(_dag_path(raw_shape))
    raw_deformed = np.asarray([(p.x, p.y, p.z) for p in raw_fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    for t in probe_targets:
        cmds.setAttr(f"{raw_bs}.{t}", 0.0)

    clean_face = _duplicate_clean_frozen(raw_face, new_face_name)
    face_twin_snap_mm = _snap_uv_split_twins_on_mesh(clean_face, twin_groups or [])

    baked_targets: list[str] = []
    if raw_bs and targets:
        for t in targets:
            cmds.setAttr(f"{raw_bs}.{t}", 1.0)
            tmp = _duplicate_clean_frozen(raw_face, f"__tmp_bs__{t}")
            if twin_groups:
                _snap_uv_split_twins_on_mesh(tmp, twin_groups)
            baked_targets.append(tmp)
            cmds.setAttr(f"{raw_bs}.{t}", 0.0)

        new_bs = cmds.blendShape(*baked_targets, clean_face, name=bs_name, frontOfChain=True)[0]
        for idx, t in enumerate(targets):
            cmds.aliasAttr(t, f"{new_bs}.w[{idx}]")
        cmds.delete(baked_targets)

        for t in probe_targets:
            cmds.setAttr(f"{new_bs}.{t}", 1.0)
        clean_fn = om.MFnMesh(_dag_path(_get_primary_shape(clean_face)))
        clean_deformed = np.asarray([(p.x, p.y, p.z) for p in clean_fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
        max_diff_mm = float(np.max(np.linalg.norm(raw_deformed - clean_deformed, axis=1))) * 10.0
        for t in probe_targets:
            cmds.setAttr(f"{new_bs}.{t}", 0.0)
    else:
        new_bs = None
        max_diff_mm = 0.0

    return clean_face, {
        "bs_node": new_bs,
        "target_count": len(targets),
        "face_twin_snap_mm": round(face_twin_snap_mm, 6),
        "max_diff_mm": round(max_diff_mm, 8),
    }


def _split_body_by_material(
    body_transform: str,
    body_name: str = "geo_female_body",
    scalp_name: str = "geo_female_scalp",
    merge_dist_cm: float = 0.005,
) -> tuple[str, str]:
    """Split VRoid Body into frozen watertight body skin and separate scalp shell, merging UV-seam splits."""
    body_shape = _get_primary_shape(body_transform)
    fn = om.MFnMesh(_dag_path(body_shape))
    shaders, face_shader_idx = fn.getConnectedShaders(0)
    sg_names = [om.MFnDependencyNode(s).name() for s in shaders]
    if len(sg_names) < 2:
        raise RuntimeError(f"Expected >=2 shading groups on {body_transform}, got {sg_names}")

    counts = [int(np.sum(np.asarray(face_shader_idx) == i)) for i in range(len(sg_names))]
    skin_idx = int(np.argmax(counts))
    scalp_indices = [i for i in range(len(sg_names)) if i != skin_idx]

    def _extract_part(part_name: str, keep_indices: set[int]) -> str:
        dup = _duplicate_clean_frozen(body_transform, part_name)
        delete_faces = [
            f"{dup}.f[{fi}]" for fi, sidx in enumerate(face_shader_idx) if sidx not in keep_indices
        ]
        if delete_faces:
            cmds.delete(delete_faces)
        cmds.polyMergeVertex(dup, d=merge_dist_cm, am=True, ch=False)
        cmds.delete(dup, constructionHistory=True)
        return dup

    body_mesh = _extract_part(body_name, {skin_idx})
    scalp_mesh = _extract_part(scalp_name, set(scalp_indices))
    return body_mesh, scalp_mesh


def _unified_face_vertex_normal(shape: str, vids: list[int]) -> tuple[float, float, float]:
    """Average the actual per-face-vertex normals across all faces touching vids on shape."""
    dag = _dag_path(shape)
    fn = om.MFnMesh(dag)
    it = om.MItMeshVertex(dag)
    acc = om.MVector(0.0, 0.0, 0.0)
    for vid in vids:
        it.setIndex(vid)
        for fid in it.getConnectedFaces():
            n = fn.getFaceVertexNormal(fid, vid, om.MSpace.kWorld).normal()
            acc += n
    if acc.length() < 1e-8:
        return (0.0, 1.0, 0.0)
    acc.normalize()
    return (float(acc.x), float(acc.y), float(acc.z))


def lock_seam_vertices_and_normals(
    movable_transform: str,
    anchor_transform: str,
    search_radius_mm: float = 0.5,
    require_all_borders_matched: bool = False,
) -> dict[str, Any]:
    """Snap movable border verts AND anchor UV-split twins to exact shared XYZ, and lock identical normals on BOTH sides."""
    mov_shape = _get_primary_shape(movable_transform)
    anc_shape = _get_primary_shape(anchor_transform)

    # 1. Build 1-to-many map: movable border vert -> ALL coincident anchor border verts (handles UV-seam splits)
    b2f_multi = _collect_face_uv_split_seam_twins(movable_transform, anchor_transform, search_radius_mm=search_radius_mm)
    mov_border = _border_vertex_ids(mov_shape)
    if not mov_border or not b2f_multi:
        raise RuntimeError("Missing open border vertices for seam locking")

    mov_fn = om.MFnMesh(_dag_path(mov_shape))
    anc_fn = om.MFnMesh(_dag_path(anc_shape))
    mov_pts = mov_fn.getPoints(om.MSpace.kWorld)
    anc_pts = anc_fn.getPoints(om.MSpace.kWorld)

    # 2. Snap every movable border vertex AND any coincident anchor UV-split twin to exact canonical anchor XYZ
    max_move_mm = 0.0
    snapped_pairs: list[tuple[int, int]] = []
    for mv in mov_border:
        f_list = b2f_multi.get(mv)
        if not f_list:
            continue
        ap = anc_pts[f_list[0]]
        mp = mov_pts[mv]
        d_mm = float(np.linalg.norm([mp.x - ap.x, mp.y - ap.y, mp.z - ap.z])) * 10.0
        mov_fn.setPoint(mv, om.MPoint(ap.x, ap.y, ap.z), om.MSpace.kWorld)
        if d_mm > max_move_mm:
            max_move_mm = d_mm
        for twin_fv in f_list[1:]:
            tp = anc_pts[twin_fv]
            td_mm = float(np.linalg.norm([tp.x - ap.x, tp.y - ap.y, tp.z - ap.z])) * 10.0
            if td_mm > 0.0:
                anc_fn.setPoint(twin_fv, om.MPoint(ap.x, ap.y, ap.z), om.MSpace.kWorld)
                if td_mm > max_move_mm:
                    max_move_mm = td_mm
        snapped_pairs.append((mv, f_list[0]))

    # 3. Compute ONE unified face-vertex normal per seam cluster and lock it identically on BOTH meshes!
    anc_orig_shapes = [
        s
        for s in (cmds.listRelatives(anchor_transform, shapes=True, fullPath=True, type="mesh") or [])
        if cmds.getAttr(s + ".intermediateObject")
    ]
    anc_normal_target = anc_orig_shapes[0] if anc_orig_shapes else anc_shape
    re_hide_orig = bool(anc_orig_shapes)
    if re_hide_orig:
        cmds.setAttr(anc_normal_target + ".intermediateObject", False)
    try:
        for mv, f_list in b2f_multi.items():
            nx, ny, nz = _unified_face_vertex_normal(anc_shape, f_list)
            cmds.polyNormalPerVertex(f"{movable_transform}.vtx[{mv}]", xyz=(nx, ny, nz))
            for fv in f_list:
                cmds.polyNormalPerVertex(f"{anc_normal_target}.vtx[{fv}]", xyz=(nx, ny, nz))
    finally:
        if re_hide_orig:
            cmds.setAttr(anc_normal_target + ".intermediateObject", True)

    # Bake polyNormalPerVertex history cleanly on unskinned movable mesh (no deformers yet)
    cmds.delete(movable_transform, constructionHistory=True)

    # 4. Build explicit 1-to-1 boundary edge mapping for seam edges.
    mov_edges = _border_edges(mov_shape)
    anc_edge_set = {tuple(sorted(e)) for e in _border_edges(anc_shape)}
    seam_edges: list[dict[str, list[int]]] = []
    for b0, b1 in mov_edges:
        f0_cands = b2f_multi.get(b0, [])
        f1_cands = b2f_multi.get(b1, [])
        if not (f0_cands and f1_cands):
            if require_all_borders_matched:
                raise RuntimeError(
                    f"Body border edge ({b0}, {b1}) has unmatched endpoint(s): f0={f0_cands}, f1={f1_cands}"
                )
            continue
        matched_fe: tuple[int, int] | None = None
        for f0 in f0_cands:
            for f1 in f1_cands:
                if tuple(sorted((f0, f1))) in anc_edge_set:
                    matched_fe = (f0, f1)
                    break
            if matched_fe:
                break
        if matched_fe is None:
            raise RuntimeError(
                f"Body border edge ({b0}, {b1}) failed to match any Face border edge "
                f"(candidates f0={f0_cands}, f1={f1_cands})"
            )
        seam_edges.append({"body_edge": [b0, b1], "face_edge": [matched_fe[0], matched_fe[1]]})

    return {
        "movable_border_verts": len(mov_border),
        "snapped_pairs": len(snapped_pairs),
        "max_move_mm": round(max_move_mm, 6),
        "seam_pairs": snapped_pairs,
        "body_to_face_vids": {str(k): v for k, v in sorted(b2f_multi.items())},
        "seam_edges": seam_edges,
    }


def _clone_skeleton_in_cm(old_root: str, rig_grp: str) -> list[str]:
    """Clone the imported skeleton directly under rig_grp in clean cm space (T=world_cm, R=0, JO=0, S=1).

    Eliminates Blender's |Armature (S=100, R=(90,0,180)) wrapper and Maya's intermediate transform1 buffer node,
    guaranteeing the exact path |<root_group>|rig_grp|Root with unit scale on every joint.
    """
    created: list[str] = []

    def _walk(src_joint: str, dst_parent: str) -> None:
        short_name = src_joint.rsplit("|", 1)[-1]
        pos = cmds.xform(src_joint, q=True, ws=True, t=True)
        cmds.select(clear=True)
        new_j = cmds.joint(
            name=short_name,
            position=(pos[0], pos[1], pos[2]),
            absolute=True,
            orientation=(0.0, 0.0, 0.0),
        )
        new_j = cmds.parent(new_j, dst_parent)[0]
        new_full = cmds.ls(new_j, long=True)[0]
        # Zero jointOrient & rotate cleanly while keeping exact world translation.
        cmds.setAttr(f"{new_full}.rotate", 0.0, 0.0, 0.0)
        cmds.setAttr(f"{new_full}.jointOrient", 0.0, 0.0, 0.0)
        cmds.setAttr(f"{new_full}.scale", 1.0, 1.0, 1.0)
        cmds.xform(new_full, ws=True, t=(pos[0], pos[1], pos[2]))
        created.append(new_full)

        children = cmds.listRelatives(src_joint, children=True, type="joint", fullPath=True) or []
        for ch in children:
            _walk(ch, new_full)

    _walk(old_root, rig_grp)
    return created


def _bind_and_copy_weights(
    src_transform: str,
    dst_transform: str,
    joints: list[str],
    skin_name: str,
    max_influences: int = 4,
) -> str:
    src_skin = _find_skin_cluster(_get_primary_shape(src_transform))
    if not src_skin:
        raise RuntimeError(f"No skinCluster on {src_transform}")
    dst_skin = cmds.skinCluster(
        joints,
        dst_transform,
        name=skin_name,
        toSelectedBones=True,
        bindMethod=0,
        skinMethod=0,
        normalizeWeights=1,
        maximumInfluences=max_influences,
        obeyMaxInfluences=True,
    )[0]
    cmds.copySkinWeights(
        sourceSkin=src_skin,
        destinationSkin=dst_skin,
        noMirror=True,
        surfaceAssociation="closestPoint",
        influenceAssociation=["closestJoint", "name"],
        normalize=True,
    )
    cmds.skinPercent(dst_skin, dst_transform, pruneWeights=1e-5, normalize=True)
    return dst_skin


def _sync_seam_skin_weights(
    dst_transform: str,
    anchor_transform: str,
    body_to_face_vids: dict[str, list[int]],
) -> int:
    """Copy exact per-vertex skin weights across locked seam pairs (and anchor UV twins) so animation never cracks."""
    dst_shape = _get_primary_shape(dst_transform)
    anc_shape = _get_primary_shape(anchor_transform)
    dst_skin = _find_skin_cluster(dst_shape)
    anc_skin = _find_skin_cluster(anc_shape)
    if not dst_skin or not anc_skin:
        return 0

    sel = om.MSelectionList()
    sel.add(anc_skin)
    anc_fn = oma.MFnSkinCluster(sel.getDependNode(0))
    anc_infs = [p.partialPathName() for p in anc_fn.influenceObjects()]

    anc_dag = _dag_path(anc_shape)
    comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    anc_weights, num_inf = anc_fn.getWeights(anc_dag, comp)
    anc_w = np.asarray(anc_weights, dtype=np.float64).reshape(-1, num_inf)

    synced = 0
    for mv_str, f_list in body_to_face_vids.items():
        mv = int(mv_str)
        av = f_list[0]
        row = anc_w[av]
        tv = [(anc_infs[i], float(row[i])) for i in range(num_inf) if row[i] > 1e-6]
        if tv:
            cmds.skinPercent(
                dst_skin,
                f"{dst_transform}.vtx[{mv}]",
                transformValue=tv,
                normalize=True,
                zeroRemainingInfluences=True,
            )
            # Also ensure any anchor UV-split twin carries identical weights
            for twin_fv in f_list[1:]:
                cmds.skinPercent(
                    anc_skin,
                    f"{anchor_transform}.vtx[{twin_fv}]",
                    transformValue=tv,
                    normalize=True,
                    zeroRemainingInfluences=True,
                )
            synced += 1
    return synced


def _verify_animated_seam(
    body_shape: str,
    face_shape: str,
    head_joint: str = "J_Bip_C_Head",
    neck_joint: str = "J_Bip_C_Neck",
    max_gap_mm: float = 0.001,
) -> dict[str, Any]:
    """Pose neck + head joints and verify the locked seam stays < max_gap_mm under deformation."""
    saved = {}
    for j in (neck_joint, head_joint):
        if cmds.objExists(j):
            saved[j] = cmds.getAttr(f"{j}.rotate")[0]
    try:
        if cmds.objExists(neck_joint):
            cmds.setAttr(f"{neck_joint}.rotate", 12.0, -18.0, 8.0)
        if cmds.objExists(head_joint):
            cmds.setAttr(f"{head_joint}.rotate", -15.0, 25.0, -10.0)
        return check_seam_gap(body_shape, face_shape, search_radius_mm=2.0, max_gap_mm=max_gap_mm)
    finally:
        for j, rot in saved.items():
            cmds.setAttr(f"{j}.rotate", rot[0], rot[1], rot[2])


def _export_clean_fbx(out_fbx_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_fbx_path)), exist_ok=True)
    if not cmds.pluginInfo("fbxmaya", query=True, loaded=True):
        cmds.loadPlugin("fbxmaya")
    mel.eval("FBXResetExport;")
    mel.eval("FBXExportSkins -v true;")
    mel.eval("FBXExportShapes -v true;")
    # Keep explicit locked LayerElementNormal untouched (do NOT convert to smoothing groups).
    mel.eval("FBXExportSmoothingGroups -v false;")
    mel.eval("FBXExportHardEdges -v false;")
    mel.eval("FBXExportTangents -v false;")
    mel.eval("FBXExportInputConnections -v false;")
    mel.eval("FBXExportEmbeddedTextures -v false;")
    mel.eval("FBXExportUpAxis y;")
    mel.eval("FBXExportScaleFactor 1.0;")
    escaped = out_fbx_path.replace("\\", "/")
    mel.eval(f'FBXExport -f "{escaped}";')


def _export_clean_usd(out_usd_path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_usd_path)), exist_ok=True)
    if not cmds.pluginInfo("mayaUsdPlugin", query=True, loaded=True):
        cmds.loadPlugin("mayaUsdPlugin")
    cmds.mayaUSDExport(
        file=out_usd_path,
        exportSkels="auto",
        exportSkin="auto",
        exportBlendShapes=True,
        defaultMeshScheme="none",
        exportUVs=True,
        exportColorSets=True,
    )


def clean_vroid_base(
    fbx_path: str,
    out_ma_path: str,
    out_fbx_path: str | None = None,
    out_usd_path: str | None = None,
    out_manifest_path: str | None = None,
    root_group_name: str = "female_base_m1",
) -> dict[str, Any]:
    """Run the full M1 VRoid bare-base cleanup, transform freeze, UV-seam weld, scalp split, seam & normal lock."""
    fbx_path = os.path.abspath(fbx_path)
    if not os.path.isfile(fbx_path):
        raise FileNotFoundError(fbx_path)

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.upAxis(axis="y")
    if not cmds.pluginInfo("fbxmaya", query=True, loaded=True):
        cmds.loadPlugin("fbxmaya")
    cmds.file(fbx_path, i=True, force=True, ignoreVersion=True)

    raw_body = "|Body"
    raw_face = "|Face"
    orig_body_skin = _find_skin_cluster(_get_primary_shape(raw_body))
    if not orig_body_skin:
        raise RuntimeError("Expected skinCluster on |Body")
    skeleton_joints = cmds.skinCluster(orig_body_skin, q=True, influence=True) or []

    # 1. Split Body into frozen watertight geo_female_body + separate geo_female_scalp first,
    #    so we can identify exact UV-seam split twin groups on Face's outer border before BS rebake.
    body_transform, scalp_transform = _split_body_by_material(
        raw_body,
        body_name="geo_female_body",
        scalp_name="geo_female_scalp",
        merge_dist_cm=0.005,
    )
    b2f_pre = _collect_face_uv_split_seam_twins(body_transform, raw_face, search_radius_mm=0.5)
    face_twin_groups = [v for v in b2f_pre.values() if len(v) > 1]

    # 2. Rebake Face with frozen T=0 R=0 S=1 cm transforms, closed UV-split border twins, and 57 baked BS.
    face_transform, bs_result = _rebake_frozen_face_with_blendshapes(
        raw_face,
        twin_groups=face_twin_groups,
        new_face_name="geo_female_face",
        bs_name="bs_female_face",
    )
    # Tolerance accounts for 0.00246 mm UV-split border twin closure on 2 jaw vertices.
    if bs_result["max_diff_mm"] > 0.005:
        raise RuntimeError(f"BlendShape drift after freezing & rebaking Face: {bs_result}")

    # 3. Lock geo_female_body border verts + Face UV-split twins to exact shared XYZ,
    #    and lock IDENTICAL unified face-vertex normals on BOTH Body and Face!
    seam_lock = lock_seam_vertices_and_normals(
        body_transform,
        face_transform,
        search_radius_mm=0.5,
        require_all_borders_matched=True,
    )

    # 4. Create clean asset hierarchy and clone skeleton cleanly in cm space directly under |<root>|rig_grp|Root.
    root_grp = cmds.group(empty=True, name=root_group_name)
    geo_grp = cmds.group(empty=True, name="geo_grp", parent=root_grp)
    rig_grp = cmds.group(empty=True, name="rig_grp", parent=root_grp)

    old_skel_root = _find_skeleton_root_joint(skeleton_joints)
    old_skel_parent = (cmds.listRelatives(old_skel_root, parent=True, fullPath=True) or [None])[0]
    skeleton_joints_new = _clone_skeleton_in_cm(old_skel_root, f"|{root_group_name}|rig_grp")
    cmds.parent([body_transform, face_transform, scalp_transform], geo_grp)

    # 5. Bind all 3 frozen meshes to the clean cm-space skeleton, copy exact weights, and sync seam weights.
    body_full = f"|{root_group_name}|geo_grp|{body_transform}"
    face_full = f"|{root_group_name}|geo_grp|{face_transform}"
    scalp_full = f"|{root_group_name}|geo_grp|{scalp_transform}"

    _bind_and_copy_weights(raw_face, face_full, skeleton_joints_new, "skin_female_face", max_influences=4)
    _bind_and_copy_weights(raw_body, body_full, skeleton_joints_new, "skin_female_body", max_influences=4)
    _bind_and_copy_weights(raw_body, scalp_full, skeleton_joints_new, "skin_female_scalp", max_influences=4)
    synced_weights = _sync_seam_skin_weights(body_full, face_full, seam_lock["body_to_face_vids"])

    # 6. Delete raw Body, raw Face, all 57 raw residual Fcl_* meshes, old |Armature skeleton, and unused end empties.
    residual_fcl = [
        t
        for t in (cmds.ls(type="transform", long=True) or [])
        if t.rsplit("|", 1)[-1].startswith("Fcl_") and cmds.listRelatives(t, shapes=True, type="mesh")
    ]
    bs_result["deleted_count"] = len(residual_fcl)
    to_delete = [raw_body, raw_face] + residual_fcl
    if old_skel_parent and cmds.objExists(old_skel_parent):
        to_delete.append(old_skel_parent)
    elif cmds.objExists(old_skel_root):
        to_delete.append(old_skel_root)
    cmds.delete(to_delete)

    for empty_loc in ("J_Sec_L_Bust2_end", "J_Sec_R_Bust2_end"):
        if cmds.objExists(empty_loc) and not cmds.listRelatives(empty_loc, children=True):
            cmds.delete(empty_loc)

    # 7. Full audit: hierarchy + rest seam + edge/normal seam + animated seam + scene inspection.
    body_shape = _get_primary_shape(body_full)
    face_shape = _get_primary_shape(face_full)
    hierarchy_check = check_hierarchy_under_root(root_group_name, "rig_grp")
    rest_seam = check_seam_gap(body_shape, face_shape, search_radius_mm=1.0, max_gap_mm=0.001)
    edge_normal_seam = check_seam_edges_and_normals(
        body_shape,
        face_shape,
        search_radius_mm=1.0,
        max_gap_mm=0.001,
        max_normal_deg=1.0,
    )
    anim_seam = _verify_animated_seam(body_shape, face_shape, max_gap_mm=0.001)
    scene_report = inspect_scene()

    if not hierarchy_check["passed"]:
        raise RuntimeError(f"Hierarchy check failed: {hierarchy_check}")
    if not edge_normal_seam["passed"]:
        raise RuntimeError(f"Seam edge/normal check failed: {edge_normal_seam}")

    # 8. Save Maya ASCII master, optional FBX, optional OpenUSD, and JSON contract manifest.
    out_ma_path = os.path.abspath(out_ma_path)
    os.makedirs(os.path.dirname(out_ma_path), exist_ok=True)
    cmds.file(rename=out_ma_path)
    cmds.file(save=True, type="mayaAscii", force=True)

    if out_fbx_path:
        out_fbx_path = os.path.abspath(out_fbx_path)
        _export_clean_fbx(out_fbx_path)

    if out_usd_path:
        out_usd_path = os.path.abspath(out_usd_path)
        _export_clean_usd(out_usd_path)

    summary = {
        "source_fbx": fbx_path,
        "output_ma": out_ma_path,
        "output_fbx": out_fbx_path,
        "output_usd": out_usd_path,
        "blendshape_cleanup": bs_result,
        "hierarchy_check": hierarchy_check,
        "seam_lock": {
            "movable_border_verts": seam_lock["movable_border_verts"],
            "snapped_pairs": seam_lock["snapped_pairs"],
            "max_move_mm": seam_lock["max_move_mm"],
            "synced_weight_verts": synced_weights,
            "body_seam_vids": [p[0] for p in seam_lock["seam_pairs"]],
            "face_seam_vids": [p[1] for p in seam_lock["seam_pairs"]],
            "body_to_face_vids": seam_lock["body_to_face_vids"],
            "seam_edges": seam_lock["seam_edges"],
        },
        "rest_seam_check": rest_seam,
        "edge_normal_seam_check": edge_normal_seam,
        "animated_seam_check": anim_seam,
        "scene_report": scene_report,
    }

    if out_manifest_path:
        out_manifest_path = os.path.abspath(out_manifest_path)
        os.makedirs(os.path.dirname(out_manifest_path), exist_ok=True)
        with open(out_manifest_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
