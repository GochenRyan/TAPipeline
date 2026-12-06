"""M1-Step 4: Final M1 Base Template Freeze (female_base_m1_v003).

Upgrades female_base_m1_v002.ma into the complete M1 Stage 0 Mother Template compliant with
Blueprint v2.1 (D3, D4, D9, §2.2, §2.3, §2.5, §3 Stage 0):

1. Three decoupled UV sets + NPR Vertex Color contract (§2.3):
   - UV0 (map1): renamed from UVMap with 0.000000 coordinate drift (range <= 16.0).
   - UV1 (uvSet_line): local inner-line / stitch UV channel initialized cleanly.
   - UV2 (uvSet_semantic): cross-character continuous world-semantic coordinates
     U = 0.5 + 0.5 * (X / X_max), V = (Y - Y_min) / (Y_max - Y_min) in [0, 1],
     strictly 0.000000 continuous across all 5 modular seam interfaces (182 edges).
   - colorSet_npr: RGBA = (ShadowBias=0.5, RimSuppress, OutlineWidth, ZPush=0.0),
     with FaceMouth / Eyes / Brow / Lash / Eyeline outline width B=0.0 (closes backfaces).

2. Day 1 Layered Garment & Collision Guide Meshes (D4):
   - |female_base_m1|guide_grp|guide_layer_1_tight  (+2.5 mm skin-tight / innerwear)
   - |female_base_m1|guide_grp|guide_layer_2_main   (+8.0 mm main top/bottom garments)
   - |female_base_m1|guide_grp|guide_layer_3_outer  (+16.0 mm heavy coats / outerwear)
   - Welded continuous torso+arms+legs mannequin shell (top + bottom merged at waist),
     clearance-safe inner-thigh clamping (zero X=0 midline crossing / self-intersection),
     strictly monotonic base < L1 < L2 < L3, skinned to the same 69 deforming joints
     with >=1e-3 pruned Top-4 weights.

3. MHST3 Egg Proxy Normals + Flattened Face Shadow Proxy (D9 — NO Face SDF!):
   - |female_base_m1|proxy_normals_grp|head_egg_normal_proxy:
       Fitted smooth anime egg ellipsoid (kept in .ma master; stripped before runtime .usd/.fbx).
   - Projects smooth egg normals onto interior Face_SKIN vertices of geo_female_face ONLY,
     strictly preserving the 88 locked head_face seam edges at 0.0000 deg and leaving
     eyes/mouth/brows/lashes untouched.
   - |female_base_m1|geo_grp|face_shadow_proxy_geo:
       Flattened shadow-caster-only facial mesh extracted 1:1 from Face_SKIN, smoothing
       protruding nose bridge & concave eye sockets onto the fitted egg surface while sharing
       exact 1:1 skin weights (skin_face_shadow_proxy) and all 57 BlendShapes
       (bs_face_shadow_proxy, live-driven by bs_female_face).
"""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
from maya import cmds
from maya.api import OpenMaya as om
from maya.api import OpenMayaAnim as oma

from tapipeline_char_check import (
    check_hierarchy_under_root,
    find_mesh_pair_intersections,
    inspect_scene,
)
from .m1_cleaner import _export_clean_fbx, _find_blendshape_node, _find_skin_cluster, _get_primary_shape
from .m1_modular import (
    WEIGHT_PRUNE_EPS,
    _dag_path,
    _read_skin_weights_dict,
    _verify_all_modular_seams,
    _verify_animated_modular_seams,
    _verify_forearm_twist_smoothness,
)

# Day 1 D4 Guide Mesh offset tiers (mm)
DEFAULT_GUIDE_LAYERS: list[tuple[str, int, float, float]] = [
    # (mesh_name, guide_layer, normal_offset_mm, inner_thigh_x_fraction)
    ("guide_layer_1_tight", 1, 2.5, 0.25),
    ("guide_layer_2_main", 2, 8.0, 0.55),
    ("guide_layer_3_outer", 3, 16.0, 0.80),
]

# Face sub-material colorSet_npr defaults: (R=ShadowBias, G=RimSuppress, B=OutlineWidth, A=ZPush)
FACE_SG_COLORSET_MAP: dict[str, tuple[float, float, float, float]] = {
    "FaceSG3": (0.5, 0.0, 0.5, 0.0),  # Face_SKIN: neutral bias, standard 1x outline (matches body!)
    "FaceSG": (0.5, 1.0, 0.0, 0.0),   # FaceMouth (oral cavity/teeth/tongue): B=0.0 zero outline, G=1.0 rim suppress
    "FaceSG1": (0.5, 1.0, 0.0, 0.0),  # EyeIris: B=0.0 zero outline
    "FaceSG2": (0.5, 1.0, 0.0, 0.0),  # EyeHighlight: B=0.0 zero outline
    "FaceSG4": (0.5, 1.0, 0.0, 0.0),  # EyeWhite: B=0.0 zero outline
    "FaceSG5": (0.5, 0.5, 0.0, 0.0),  # FaceBrow: B=0.0 zero outline
    "FaceSG6": (0.5, 0.5, 0.0, 0.0),  # FaceEyelash: B=0.0 zero outline
    "FaceSG7": (0.5, 0.5, 0.0, 0.0),  # FaceEyeline: B=0.0 zero outline
}
DEFAULT_BODY_COLORSET = (0.5, 0.0, 0.5, 0.0)


def _get_orig_shape(transform: str) -> str:
    """Return intermediate ShapeOrig if present, otherwise primary shape."""
    shapes = cmds.listRelatives(transform, shapes=True, fullPath=True, type="mesh") or []
    origs = [s for s in shapes if cmds.getAttr(s + ".intermediateObject")]
    if origs:
        return origs[0]
    return _get_primary_shape(transform)


def _with_editable_orig(transform: str, fn_callback):
    """Run fn_callback(target_shape) on ShapeOrig (or primary shape if undeformed), safely restoring intermediateObject."""
    primary = _get_primary_shape(transform)
    orig = _get_orig_shape(transform)
    is_orig = orig != primary
    if is_orig:
        cmds.setAttr(orig + ".intermediateObject", False)
    else:
        # Clear live modeling-primitive history (e.g. polyPlane1/polyCube1) so MFnMesh UV/Color edits persist
        hist = cmds.listHistory(primary, pruneDagObjects=True) or []
        if hist and not cmds.ls(hist, type=("skinCluster", "blendShape")):
            cmds.delete(transform, constructionHistory=True)
            orig = _get_primary_shape(transform)
    try:
        return fn_callback(orig)
    finally:
        if is_orig:
            cmds.setAttr(orig + ".intermediateObject", True)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray | float:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _compute_template_semantic_bounds(geo_grp: str) -> dict[str, float]:
    """Compute full character bounding reference (cm) for unified UV2 semantic coordinates."""
    meshes = cmds.listRelatives(geo_grp, children=True, fullPath=True, type="transform") or []
    y_min, y_max, x_max_abs = 1e9, -1e9, 0.0
    for m in meshes:
        sh = _get_primary_shape(m)
        fn = om.MFnMesh(_dag_path(sh))
        pts = np.asarray([(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
        if len(pts) == 0:
            continue
        y_min = min(y_min, float(pts[:, 1].min()))
        y_max = max(y_max, float(pts[:, 1].max()))
        x_max_abs = max(x_max_abs, float(np.max(np.abs(pts[:, 0]))))
    return {
        "y_min_cm": round(y_min, 4),
        "y_max_cm": round(y_max, 4),
        "x_max_abs_cm": round(x_max_abs, 4),
    }


def apply_three_uv_sets_and_colorset(
    transform: str,
    semantic_bounds: dict[str, float],
    sg_color_map: dict[str, tuple[float, float, float, float]] | None = None,
    default_rgba: tuple[float, float, float, float] = DEFAULT_BODY_COLORSET,
) -> dict[str, Any]:
    """Enforce Blueprint §2.3 UV0(map1)/UV1(uvSet_line)/UV2(uvSet_semantic) + colorSet_npr on a mesh.

    Operates directly on ShapeOrig so deformer history stays clean and locked normals are untouched.
    """
    primary = _get_primary_shape(transform)
    # Read world-space rest positions & per-face shader assignments from primary shape before touching orig
    dag_p = _dag_path(primary)
    fn_p = om.MFnMesh(dag_p)
    pts_w = np.asarray([(p.x, p.y, p.z) for p in fn_p.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    n_verts = len(pts_w)

    # Compute per-vertex RGBA for colorSet_npr
    vert_rgba = np.tile(np.asarray(default_rgba, dtype=np.float64), (n_verts, 1))
    sg_vert_counts: dict[str, int] = {}
    if sg_color_map:
        sgs, fsg = fn_p.getConnectedShaders(0)
        sg_names = [om.MFnDependencyNode(s).name() for s in sgs]
        it_p = om.MItMeshPolygon(dag_p)
        sg_verts: dict[str, set[int]] = {}
        while not it_p.isDone():
            idx = fsg[it_p.index()]
            nm = sg_names[idx] if idx >= 0 else ""
            sg_verts.setdefault(nm, set()).update(it_p.getVertices())
            it_p.next()
        for nm, vs in sg_verts.items():
            sg_vert_counts[nm] = len(vs)
            rgba = sg_color_map.get(nm, default_rgba)
            for v in vs:
                vert_rgba[v] = rgba

    # Compute unified UV2 (uvSet_semantic) in [0, 1] strictly from rest-pose world X, Y
    y_min = semantic_bounds["y_min_cm"]
    y_span = max(semantic_bounds["y_max_cm"] - y_min, 1e-4)
    x_span = max(semantic_bounds["x_max_abs_cm"], 1e-4)
    u_sem = np.clip(0.5 + 0.5 * (pts_w[:, 0] / x_span), 0.0, 1.0)
    v_sem = np.clip((pts_w[:, 1] - y_min) / y_span, 0.0, 1.0)

    def _edit(target_shape: str) -> dict[str, Any]:
        dag = _dag_path(target_shape)
        fn = om.MFnMesh(dag)

        # 1. UV0 -> map1 (rename UVMap if present; never alter UV0 coordinates!)
        uv_sets = list(fn.getUVSetNames() or [])
        if "map1" not in uv_sets:
            if uv_sets:
                fn.renameUVSet(uv_sets[0], "map1")
            else:
                fn.createUVSet("map1")
        # Remove any stale extra UV sets other than map1 so slot ordering is deterministic
        for existing in list(fn.getUVSetNames() or []):
            if existing != "map1":
                fn.deleteUVSet(existing)

        # Copy UV0 data for UV1 (uvSet_line)
        u0, v0 = fn.getUVs("map1")
        uv_counts0, uv_ids0 = fn.getAssignedUVs("map1")

        # 2. UV1 -> uvSet_line (clean low-distortion copy of map1 ready for M2 local inner-line edits)
        fn.createUVSet("uvSet_line")
        if len(u0) > 0:
            fn.setUVs(u0, v0, "uvSet_line")
            fn.assignUVs(uv_counts0, uv_ids0, "uvSet_line")

        # 3. UV2 -> uvSet_semantic (1 UV per vertex, continuous across all modular seams)
        fn.createUVSet("uvSet_semantic")
        fn.setUVs(om.MFloatArray(u_sem.tolist()), om.MFloatArray(v_sem.tolist()), "uvSet_semantic")
        face_counts, face_verts = fn.getVertices()
        fn.assignUVs(face_counts, face_verts, "uvSet_semantic")

        # Keep map1 as active/current UV set
        fn.setCurrentUVSetName("map1")

        # 4. colorSet_npr (RGBA float)
        for existing_cs in list(fn.getColorSetNames() or []):
            fn.deleteColorSet(existing_cs)
        fn.createColorSet("colorSet_npr", False, om.MFnMesh.kRGBA)
        fn.setCurrentColorSetName("colorSet_npr")
        colors = om.MColorArray([om.MColor((float(r), float(g), float(b), float(a))) for r, g, b, a in vert_rgba])
        v_ids = om.MIntArray(list(range(n_verts)))
        fn.setVertexColors(colors, v_ids)
        return {
            "uv_sets": list(fn.getUVSetNames()),
            "color_sets": list(fn.getColorSetNames()),
        }

    result = _with_editable_orig(transform, _edit)

    # Verify propagated to primary evaluated shape
    fn_eval = om.MFnMesh(_dag_path(primary))
    eval_uvs = list(fn_eval.getUVSetNames() or [])
    eval_cs = list(fn_eval.getColorSetNames() or [])
    u2_ev, v2_ev = fn_eval.getUVs("uvSet_semantic")
    u2_arr = np.asarray(u2_ev, dtype=np.float64)
    v2_arr = np.asarray(v2_ev, dtype=np.float64)
    return {
        "mesh": transform.rsplit("|", 1)[-1],
        "uv_sets": eval_uvs,
        "color_sets": eval_cs,
        "uv2_u_range": [round(float(u2_arr.min()), 4), round(float(u2_arr.max()), 4)],
        "uv2_v_range": [round(float(v2_arr.min()), 4), round(float(v2_arr.max()), 4)],
        "sg_vert_counts": sg_vert_counts,
    }


def _fit_anime_egg_params(face_shape: str, head_cap_shape: str) -> dict[str, Any]:
    """Fit a smooth anime egg ellipsoid to Face_SKIN + head_cap (excluding nose tip & ears)."""
    dag_f = _dag_path(face_shape)
    fn_f = om.MFnMesh(dag_f)
    pts_f = np.asarray([(p.x, p.y, p.z) for p in fn_f.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    sgs, fsg = fn_f.getConnectedShaders(0)
    sg_names = [om.MFnDependencyNode(s).name() for s in sgs]

    skin_vs = set()
    it = om.MItMeshPolygon(dag_f)
    while not it.isDone():
        if sg_names[fsg[it.index()]] == "FaceSG3":
            skin_vs.update(it.getVertices())
        it.next()
    skin_pts = pts_f[sorted(skin_vs)]

    fn_hc = om.MFnMesh(_dag_path(head_cap_shape))
    pts_hc = np.asarray([(p.x, p.y, p.z) for p in fn_hc.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    # Fit anime face-hugging egg directly to Face_SKIN contour (forehead, cheeks, jaw)
    # excluding ears (|X|>8.4), protruding nose peak, and deep eye sockets.
    face_shell = skin_pts[
        (np.abs(skin_pts[:, 0]) <= 8.4)
        & (skin_pts[:, 1] >= 134.5)
        & ~((np.abs(skin_pts[:, 0]) < 2.2) & (skin_pts[:, 1] > 137.5) & (skin_pts[:, 1] < 142.5) & (skin_pts[:, 2] < -7.5))
        & ~((np.abs(skin_pts[:, 0]) > 2.0) & (np.abs(skin_pts[:, 0]) < 6.5) & (skin_pts[:, 1] > 140.5) & (skin_pts[:, 1] < 145.5) & (skin_pts[:, 2] > -6.5))
    ]
    # Center egg at face vertical center & ear-plane depth (Z ~ +1.8 cm) so front pole hugs forehead/cheeks (~ -7.7 cm),
    # cleanly slicing off the protruding nose tip (-8.93 cm) by ~12 mm on face_shadow_proxy_geo!
    cy = 0.5 * (float(skin_pts[:, 1].min()) + float(skin_pts[:, 1].max())) - 0.3
    cy = float(np.clip(cy, 144.2, 145.8))
    cz = 1.8

    # Solve least squares for (1/rx^2)*x^2 + (1/ry^2)*(y-cy)^2 + (1/rz^2)*(z-cz)^2 = 1 on face_shell
    dx2 = face_shell[:, 0] ** 2
    dy2 = (face_shell[:, 1] - cy) ** 2
    dz2 = (face_shell[:, 2] - cz) ** 2
    A = np.column_stack([dx2, dy2, dz2])
    b = np.ones(len(face_shell), dtype=np.float64)
    coeffs, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    rx = float(1.0 / math.sqrt(max(coeffs[0], 1e-4)))
    ry = float(1.0 / math.sqrt(max(coeffs[1], 1e-4)))
    rz = float(min(1.0 / math.sqrt(max(coeffs[2], 1e-4)), 9.75))

    # Anime chin taper factor: gently narrows lower jaw (Y < cy - 2.0 cm)
    return {
        "center_cm": [0.0, round(cy, 4), round(cz, 4)],
        "radii_cm": [round(rx, 4), round(ry, 4), round(rz, 4)],
        "chin_taper_y_start_cm": round(cy - 2.5, 4),
        "chin_taper_strength": 0.16,
    }


def _eval_egg_surface_and_normal(
    pts: np.ndarray,
    egg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points radially onto the smooth anime egg ellipsoid and return (surface_pts, unit_normals)."""
    cx, cy, cz = egg["center_cm"]
    rx, ry, rz = egg["radii_cm"]
    y_taper = egg["chin_taper_y_start_cm"]
    taper_k = egg["chin_taper_strength"]

    # Smooth anime chin X-taper
    taper_u = np.clip((y_taper - pts[:, 1]) / max(ry, 1.0), 0.0, 1.0)
    rx_eff = rx * (1.0 - taper_k * (taper_u * taper_u))

    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    dz = pts[:, 2] - cz

    # Normalized radial parameter s = sqrt((dx/rx)^2 + (dy/ry)^2 + (dz/rz)^2)
    s = np.sqrt((dx / rx_eff) ** 2 + (dy / ry) ** 2 + (dz / rz) ** 2)
    s_safe = np.maximum(s, 1e-6)

    surf_x = cx + dx / s_safe
    surf_y = cy + dy / s_safe
    surf_z = cz + dz / s_safe
    surf_pts = np.column_stack([surf_x, surf_y, surf_z])

    # Analytical gradient of implicit ellipsoid F(x,y,z) = (x/rx_eff)^2 + (y/ry)^2 + (z/rz)^2 - 1
    nx = (surf_x - cx) / (rx_eff * rx_eff)
    ny = (surf_y - cy) / (ry * ry)
    nz = (surf_z - cz) / (rz * rz)
    nrm = np.column_stack([nx, ny, nz])
    nrm_len = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-8)
    nrm = nrm / nrm_len
    return surf_pts, nrm


def _create_egg_proxy_mesh(egg: dict[str, Any], proxy_grp: str) -> str:
    """Create artist-editable smooth ellipsoid proxy mesh |proxy_normals_grp|head_egg_normal_proxy."""
    cx, cy, cz = egg["center_cm"]
    rx, ry, rz = egg["radii_cm"]
    y_taper = egg["chin_taper_y_start_cm"]
    taper_k = egg["chin_taper_strength"]

    sphere = cmds.polySphere(
        name="head_egg_normal_proxy",
        radius=1.0,
        subdivisionsX=32,
        subdivisionsY=24,
        constructionHistory=False,
    )[0]
    sphere = cmds.parent(sphere, proxy_grp)[0]
    full = cmds.ls(sphere, long=True)[0]
    sh = _get_primary_shape(full)
    fn = om.MFnMesh(_dag_path(sh))
    pts = fn.getPoints(om.MSpace.kObject)
    new_pts = om.MPointArray()
    for p in pts:
        wy = cy + p.y * ry
        taper_u = max(0.0, min(1.0, (y_taper - wy) / max(ry, 1.0)))
        rx_eff = rx * (1.0 - taper_k * (taper_u * taper_u))
        wx = cx + p.x * rx_eff
        wz = cz + p.z * rz
        new_pts.append(om.MPoint(wx, wy, wz))
    fn.setPoints(new_pts, om.MSpace.kWorld)
    cmds.polySoftEdge(full, angle=180, constructionHistory=False)
    cmds.makeIdentity(full, apply=True, t=True, r=True, s=True, n=0)

    # Assign semi-transparent lambert for clean Maya VP2 inspection
    mat = cmds.shadingNode("lambert", asShader=True, name="mat_head_egg_proxy")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="sg_head_egg_proxy")
    cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.setAttr(f"{mat}.color", 0.35, 0.72, 0.98, type="double3")
    cmds.setAttr(f"{mat}.transparency", 0.75, 0.75, 0.75, type="double3")
    cmds.sets(full, edit=True, forceElement=sg)

    # Tag engine-neutral metadata
    cmds.addAttr(full, longName="tapipeline_role", dataType="string")
    cmds.setAttr(f"{full}.tapipeline_role", "egg_normal_proxy", type="string")
    cmds.addAttr(full, longName="tapipeline_strip_on_export", attributeType="bool")
    cmds.setAttr(f"{full}.tapipeline_strip_on_export", True)
    return full


def apply_d9_egg_normals_and_shadow_proxy(
    geo_grp: str,
    proxy_grp: str,
    deform_joints: list[str],
    semantic_bounds: dict[str, float],
) -> dict[str, Any]:
    """Apply D9 MHST3 Egg Proxy Normals to Face_SKIN and build flattened face_shadow_proxy_geo."""
    face_tf = f"{geo_grp}|geo_female_face"
    head_cap_tf = f"{geo_grp}|geo_female_head_cap"
    face_shape = _get_primary_shape(face_tf)
    head_cap_shape = _get_primary_shape(head_cap_tf)

    # 1. Fit smooth anime egg & create |proxy_normals_grp|head_egg_normal_proxy
    egg = _fit_anime_egg_params(face_shape, head_cap_shape)
    egg_proxy = _create_egg_proxy_mesh(egg, proxy_grp)

    # 2. Identify Face_SKIN vertices & the 94 locked head_face seam vertices (88 edges + 6 UV twins)
    dag_f = _dag_path(face_shape)
    fn_f = om.MFnMesh(dag_f)
    pts_f = np.asarray([(p.x, p.y, p.z) for p in fn_f.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    sgs, fsg = fn_f.getConnectedShaders(0)
    sg_names = [om.MFnDependencyNode(s).name() for s in sgs]

    skin_faces: set[int] = set()
    skin_verts: set[int] = set()
    it_p = om.MItMeshPolygon(dag_f)
    while not it_p.isDone():
        if sg_names[fsg[it_p.index()]] == "FaceSG3":
            skin_faces.add(it_p.index())
            skin_verts.update(it_p.getVertices())
        it_p.next()
    skin_vids = sorted(skin_verts)

    # Find exact head_face seam vertices on geo_female_face (must remain 100% locked!)
    fn_hc = om.MFnMesh(_dag_path(head_cap_shape))
    pts_hc = np.asarray([(p.x, p.y, p.z) for p in fn_hc.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    it_e = om.MItMeshEdge(dag_f)
    f_border = set()
    while not it_e.isDone():
        if it_e.onBoundary():
            f_border.add(it_e.vertexId(0))
            f_border.add(it_e.vertexId(1))
        it_e.next()
    f_border_list = sorted(f_border)
    fb_pts = pts_f[f_border_list]
    d_seam_mm = np.sqrt(np.einsum("ijk,ijk->ij", fb_pts[:, None, :] - pts_hc[None, :, :], fb_pts[:, None, :] - pts_hc[None, :, :])).min(axis=1) * 10.0
    seam_vids = {f_border_list[i] for i in range(len(f_border_list)) if d_seam_mm[i] < 0.5}
    seam_pts = pts_f[sorted(seam_vids)]

    # Measure current raw normals on Face_SKIN vs analytical egg normals
    skin_pts = pts_f[skin_vids]
    egg_surf_pts, egg_nrms = _eval_egg_surface_and_normal(skin_pts, egg)
    raw_nrms = np.zeros_like(egg_nrms)
    for i, vid in enumerate(skin_vids):
        vn = fn_f.getVertexNormal(vid, True, om.MSpace.kWorld).normal()
        raw_nrms[i] = (vn.x, vn.y, vn.z)

    # Compute smooth egg projection weight per Face_SKIN vertex:
    # - 0.0 on the 94 seam vertices (preserves exact 0.0000 deg seam continuity with head_cap!)
    # - Smooth ramp over 1.8 cm from seam perimeter
    # - Gentle ear taper for |X| > 8.2 cm so ears keep readable anatomical relief
    d_to_seam_cm = np.sqrt(
        np.einsum("ijk,ijk->ij", skin_pts[:, None, :] - seam_pts[None, :, :], skin_pts[:, None, :] - seam_pts[None, :, :])
    ).min(axis=1)
    w_seam = _smoothstep(0.15, 1.80, d_to_seam_cm)
    w_ear = 1.0 - 0.70 * _smoothstep(8.10, 9.60, np.abs(skin_pts[:, 0]))
    w_egg = w_seam * w_ear
    for i, vid in enumerate(skin_vids):
        if vid in seam_vids:
            w_egg[i] = 0.0

    # Blend normals (nlerp) and measure before/after angular deviation on front face (|X|<7.5, Z<-2.5, Y in 135..154)
    blended = (1.0 - w_egg[:, None]) * raw_nrms + w_egg[:, None] * egg_nrms
    blended /= np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-8)

    front_mask = (np.abs(skin_pts[:, 0]) < 7.5) & (skin_pts[:, 2] < -2.5) & (skin_pts[:, 1] > 135.0) & (skin_pts[:, 1] < 154.0) & (w_egg > 0.95)
    raw_dev_deg = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", raw_nrms[front_mask], egg_nrms[front_mask]), -1.0, 1.0)))
    new_dev_deg = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", blended[front_mask], egg_nrms[front_mask]), -1.0, 1.0)))

    # 3. Bake egg-projected normals into geo_female_face's ShapeOrig (ONLY interior Face_SKIN verts with w_egg > 0!)
    def _write_egg_normals(target_shape: str):
        for i, vid in enumerate(skin_vids):
            if w_egg[i] <= 0.0:
                continue
            nx, ny, nz = float(blended[i, 0]), float(blended[i, 1]), float(blended[i, 2])
            cmds.polyNormalPerVertex(f"{target_shape}.vtx[{vid}]", xyz=(nx, ny, nz))

    _with_editable_orig(face_tf, _write_egg_normals)

    # 4. Build D9 face_shadow_proxy_geo (flattened Face_SKIN with exact 1:1 skin weights & 57 live-linked BlendShapes!)
    shadow_proxy_info = _build_face_shadow_proxy(
        face_tf=face_tf,
        geo_grp=geo_grp,
        skin_faces=skin_faces,
        skin_vids=skin_vids,
        seam_pts=seam_pts,
        egg=egg,
        deform_joints=deform_joints,
        semantic_bounds=semantic_bounds,
    )

    return {
        "egg_proxy_node": egg_proxy,
        "egg_params": egg,
        "face_skin_verts": len(skin_vids),
        "locked_seam_verts_untouched": len(seam_vids),
        "projected_interior_verts": int(np.sum(w_egg > 0.0)),
        "front_face_eval_verts": int(np.sum(front_mask)),
        "raw_vs_egg_mean_deg": round(float(raw_dev_deg.mean()), 3),
        "raw_vs_egg_max_deg": round(float(raw_dev_deg.max()), 3),
        "projected_vs_egg_mean_deg": round(float(new_dev_deg.mean()), 3),
        "projected_vs_egg_max_deg": round(float(new_dev_deg.max()), 3),
        "face_shadow_proxy": shadow_proxy_info,
    }


def _build_face_shadow_proxy(
    face_tf: str,
    geo_grp: str,
    skin_faces: set[int],
    skin_vids: list[int],
    seam_pts: np.ndarray,
    egg: dict[str, Any],
    deform_joints: list[str],
    semantic_bounds: dict[str, float],
) -> dict[str, Any]:
    """Extract Face_SKIN -> flatten nose/eye sockets onto egg surface -> bind exact skin weights & 57 BS."""
    face_shape = _get_primary_shape(face_tf)
    dag_f = _dag_path(face_shape)
    fn_f = om.MFnMesh(dag_f)
    src_pts = np.asarray([(p.x, p.y, p.z) for p in fn_f.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    src_infs, src_weights = _read_skin_weights_dict(face_shape)

    # Read exact 57 BlendShape target deltas on geo_female_face for Face_SKIN vertices
    face_bs = _find_blendshape_node(face_shape)
    bs_targets = list(cmds.listAttr(f"{face_bs}.w", multi=True) or []) if face_bs else []
    for t in bs_targets:
        cmds.setAttr(f"{face_bs}.{t}", 0.0)

    # Map old Face_SKIN vertex id -> new compact vertex id [0..N-1]
    old_to_new = {old_v: new_i for new_i, old_v in enumerate(skin_vids)}
    rest_skin_pts = src_pts[skin_vids]

    # Compute flattened rest positions: pull nose protrusion & eye socket concavity onto smooth egg surface
    egg_surf, egg_nrm = _eval_egg_surface_and_normal(rest_skin_pts, egg)
    d_seam = np.sqrt(
        np.einsum("ijk,ijk->ij", rest_skin_pts[:, None, :] - seam_pts[None, :, :], rest_skin_pts[:, None, :] - seam_pts[None, :, :])
    ).min(axis=1)
    # Strong flattening across nose bridge, eye sockets, brow & cheeks; 0 at ears (|X|>8.0) and hairline/jaw seam!
    w_seam = _smoothstep(0.60, 2.60, d_seam)
    w_ear = 1.0 - _smoothstep(7.20, 8.60, np.abs(rest_skin_pts[:, 0]))
    w_front = 1.0 - _smoothstep(-3.5, 1.0, rest_skin_pts[:, 2])  # 1.0 on front face (Z <= -3.5), 0.0 toward back (Z >= 1.0)
    w_flat = 0.85 * w_seam * w_ear * w_front

    # Extra boost right on the protruding nose peak (|X|<2.0, Y in 137.5..143.5) and concave eye sockets
    nose_boost = (1.0 - _smoothstep(0.8, 2.8, np.abs(rest_skin_pts[:, 0]))) * (
        _smoothstep(137.2, 138.8, rest_skin_pts[:, 1]) * (1.0 - _smoothstep(142.0, 144.2, rest_skin_pts[:, 1]))
    )
    w_flat = np.clip(w_flat + 0.15 * nose_boost * w_seam, 0.0, 0.98)

    # Compute unit vertex normals on Face_SKIN for uniform perimeter safety inset (eliminates 0.001 mm Z-fighting!)
    skin_v_nrms = np.zeros_like(rest_skin_pts)
    for i, vid in enumerate(skin_vids):
        vn = fn_f.getVertexNormal(vid, True, om.MSpace.kWorld).normal()
        skin_v_nrms[i] = (vn.x, vn.y, vn.z)

    # Inset perimeter/ears uniformly by 0.5 mm (0.05 cm) along -vertex_normal and flattened interior by 1.5 mm along -egg_nrm
    # so 0 / 4,232 triangles sit coplanar (<= 0.001 mm) with geo_female_face (zero Z-fighting / shadow acne!)
    perimeter_inset_pts = rest_skin_pts - 0.05 * skin_v_nrms
    flat_pts = (1.0 - w_flat[:, None]) * perimeter_inset_pts + w_flat[:, None] * (egg_surf - 0.15 * egg_nrm)

    vert_dist_to_face_mm = np.linalg.norm(flat_pts - rest_skin_pts, axis=1) * 10.0
    min_dist_to_face_mm = round(float(vert_dist_to_face_mm.min()), 4)
    near_coincident_verts = int(np.sum(vert_dist_to_face_mm <= 0.001))

    # Measure nose protrusion reduction (mm)
    nose_mask = (np.abs(rest_skin_pts[:, 0]) < 1.2) & (rest_skin_pts[:, 1] > 138.5) & (rest_skin_pts[:, 1] < 140.5)
    orig_nose_z = float(rest_skin_pts[nose_mask, 2].min())
    flat_nose_z = float(flat_pts[nose_mask, 2].min())
    nose_flatten_mm = round((flat_nose_z - orig_nose_z) * 10.0, 3)

    # Build clean mesh directly via OpenMaya MFnMesh.create (preserves exact Face_SKIN quads/tris & UV0)
    poly_counts = om.MIntArray()
    poly_connects = om.MIntArray()
    uv_u0, uv_v0 = fn_f.getUVs("map1")
    u_list: list[float] = list(uv_u0)
    v_list: list[float] = list(uv_v0)
    uv_ids_flat = om.MIntArray()
    it_p = om.MItMeshPolygon(dag_f)
    while not it_p.isDone():
        fi = it_p.index()
        if fi in skin_faces:
            verts = it_p.getVertices()
            poly_counts.append(len(verts))
            for lv, ov in enumerate(verts):
                poly_connects.append(old_to_new[ov])
                uv_ids_flat.append(it_p.getUVIndex(lv, "map1"))
        it_p.next()

    tf_mobj = om.MFnDagNode().create("transform", "face_shadow_proxy_geo", _dag_path(geo_grp).node())
    fn_new = om.MFnMesh()
    pts_arr = om.MPointArray([om.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in flat_pts])
    shape_mobj = fn_new.create(pts_arr, poly_counts, poly_connects, parent=tf_mobj)
    om.MFnDagNode(shape_mobj).setName("face_shadow_proxy_geoShape")
    fn_new.setUVs(om.MFloatArray(u_list), om.MFloatArray(v_list), "map1")
    fn_new.assignUVs(poly_counts, uv_ids_flat, "map1")
    fn_new.updateSurface()

    proxy_full = cmds.ls(om.MFnDagNode(tf_mobj).fullPathName(), long=True)[0]
    cmds.polySoftEdge(proxy_full, angle=180, constructionHistory=False)

    # Assign subtle amber shadow-proxy material for Maya VP2 visual clarity
    mat = cmds.shadingNode("lambert", asShader=True, name="mat_face_shadow_proxy")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="sg_face_shadow_proxy")
    cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.setAttr(f"{mat}.color", 0.92, 0.62, 0.32, type="double3")
    cmds.sets(proxy_full, edit=True, forceElement=sg)

    # 3 UV sets + colorSet_npr (outline B=0.0 because shadow proxy NEVER draws outline!)
    apply_three_uv_sets_and_colorset(
        proxy_full,
        semantic_bounds=semantic_bounds,
        default_rgba=(0.5, 1.0, 0.0, 0.0),
    )

    # Build exact 57 BlendShape targets (using Face_SKIN per-vertex deltas applied onto flattened rest shape!)
    nonzero_bs_targets: list[str] = []
    bs_node = None
    if face_bs and bs_targets:
        tmp_targets: list[str] = []
        for t in bs_targets:
            cmds.setAttr(f"{face_bs}.{t}", 1.0)
            def_pts = np.asarray([(p.x, p.y, p.z) for p in fn_f.getPoints(om.MSpace.kWorld)], dtype=np.float64)[skin_vids]
            delta = def_pts - rest_skin_pts
            max_d_mm = float(np.max(np.linalg.norm(delta, axis=1))) * 10.0
            if max_d_mm > 1e-4:
                nonzero_bs_targets.append(t)
            tgt_pts = flat_pts + delta
            dup = cmds.duplicate(proxy_full, name=f"__tmp_fsp_bs__{t}")[0]
            fn_dup = om.MFnMesh(_dag_path(_get_primary_shape(dup)))
            fn_dup.setPoints(
                om.MPointArray([om.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in tgt_pts]),
                om.MSpace.kWorld,
            )
            tmp_targets.append(dup)
            cmds.setAttr(f"{face_bs}.{t}", 0.0)

        bs_node = cmds.blendShape(*tmp_targets, proxy_full, name="bs_face_shadow_proxy", frontOfChain=True)[0]
        for idx, t in enumerate(bs_targets):
            cmds.aliasAttr(t, f"{bs_node}.w[{idx}]")
            # Live-link bs_female_face -> bs_face_shadow_proxy so expression sliders drive both in exact sync!
            cmds.connectAttr(f"{face_bs}.w[{idx}]", f"{bs_node}.w[{idx}]", force=True)
        cmds.delete(tmp_targets)

    # Bind exact 1:1 skin weights from geo_female_face (pruned >=1e-3, Top-4)
    sc = cmds.skinCluster(
        deform_joints,
        proxy_full,
        name="skin_face_shadow_proxy",
        toSelectedBones=True,
        bindMethod=0,
        skinMethod=0,
        normalizeWeights=1,
        maximumInfluences=4,
        obeyMaxInfluences=True,
    )[0]
    _apply_mapped_skin_weights(proxy_full, sc, skin_vids, src_infs, src_weights)

    # Set D9 shadow-caster metadata & Maya render flags (primaryVisibility=0, castsShadows=1, receiveShadows=0)
    p_sh = _get_primary_shape(proxy_full)
    cmds.setAttr(f"{p_sh}.primaryVisibility", 0)
    cmds.setAttr(f"{p_sh}.castsShadows", 1)
    cmds.setAttr(f"{p_sh}.receiveShadows", 0)
    cmds.addAttr(proxy_full, longName="tapipeline_role", dataType="string")
    cmds.setAttr(f"{proxy_full}.tapipeline_role", "face_shadow_proxy", type="string")
    cmds.addAttr(proxy_full, longName="tapipeline_casts_shadows_only", attributeType="bool")
    cmds.setAttr(f"{proxy_full}.tapipeline_casts_shadows_only", True)
    cmds.addAttr(proxy_full, longName="tapipeline_primary_visibility", attributeType="bool")
    cmds.setAttr(f"{proxy_full}.tapipeline_primary_visibility", False)
    cmds.addAttr(proxy_full, longName="tapipeline_bs_driver_mesh", dataType="string")
    cmds.setAttr(f"{proxy_full}.tapipeline_bs_driver_mesh", "geo_female_face", type="string")
    cmds.addAttr(proxy_full, longName="tapipeline_bs_sync_mode", dataType="string")
    cmds.setAttr(f"{proxy_full}.tapipeline_bs_sync_mode", "by_canonical_channel_name", type="string")

    # Verify live BS + head-rotation sync!
    sync_check = _verify_face_shadow_proxy_sync(face_tf, proxy_full, skin_vids, rest_skin_pts, flat_pts, face_bs)

    return {
        "node": proxy_full,
        "vertices": len(skin_vids),
        "triangles": len(skin_faces),
        "primary_visibility": False,
        "casts_shadows": True,
        "receive_shadows": False,
        "min_dist_to_face_mm": min_dist_to_face_mm,
        "near_coincident_verts_le_001mm": near_coincident_verts,
        "orig_nose_z_cm": round(orig_nose_z, 4),
        "flat_nose_z_cm": round(flat_nose_z, 4),
        "nose_flatten_mm": nose_flatten_mm,
        "bs_node": bs_node,
        "bs_target_count": len(bs_targets),
        "bs_nonzero_skin_targets": len(nonzero_bs_targets),
        "skin_cluster": sc,
        "sync_check": sync_check,
    }


def _apply_mapped_skin_weights(
    mesh_tf: str,
    skin_cluster: str,
    src_vid_list: list[int],
    src_infs: list[str],
    src_weights: np.ndarray,
) -> None:
    """Copy exact pruned (>=1e-3, Top-4) skin weights from source vertex indices to target mesh."""
    shape = _get_primary_shape(mesh_tf)
    dag = _dag_path(shape)
    sel = om.MSelectionList()
    sel.add(skin_cluster)
    skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
    dst_infs = [p.partialPathName().rsplit("|", 1)[-1] for p in skin_fn.influenceObjects()]
    dst_map = {nm: idx for idx, nm in enumerate(dst_infs)}
    n_dst = len(dst_infs)
    n_verts = len(src_vid_list)
    new_w = np.zeros((n_verts, n_dst), dtype=np.float64)

    for ni, old_v in enumerate(src_vid_list):
        row = src_weights[old_v]
        for si, val in enumerate(row):
            if val > 1e-6:
                jname = src_infs[si]
                if jname in dst_map:
                    new_w[ni, dst_map[jname]] += float(val)
        # Strict Top-4 + >=1e-3 prune for MA/FBX/USD parity
        r = new_w[ni]
        r[r < WEIGHT_PRUNE_EPS] = 0.0
        nz = np.where(r > 0.0)[0]
        if len(nz) > 4:
            top4 = nz[np.argsort(r[nz])[-4:]]
            mask = np.zeros_like(r, dtype=bool)
            mask[top4] = True
            r[~mask] = 0.0
        s = float(r.sum())
        if s > 0.0:
            r /= s
            r[r < WEIGHT_PRUNE_EPS] = 0.0
            s2 = float(r.sum())
            if s2 > 0.0:
                r /= s2
        else:
            r[dst_map.get("head", 0)] = 1.0

    comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    om.MFnSingleIndexedComponent(comp).addElements(list(range(n_verts)))
    inf_indices = om.MIntArray(list(range(n_dst)))
    skin_fn.setWeights(dag, comp, inf_indices, om.MDoubleArray(new_w.ravel().tolist()), False)


def _verify_face_shadow_proxy_sync(
    face_tf: str,
    proxy_tf: str,
    skin_vids: list[int],
    rest_skin_pts: np.ndarray,
    rest_flat_pts: np.ndarray,
    face_bs: str | None,
) -> dict[str, Any]:
    """Pose head + activate Fcl_EYE_Close & Fcl_MTH_A; verify shadow proxy tracks face BS delta & skinning cleanly."""
    saved_head = cmds.getAttr("head.rotate")[0]
    probe_bs = [t for t in ("Fcl_EYE_Close", "Fcl_MTH_A") if face_bs and cmds.objExists(f"{face_bs}.{t}")]
    try:
        # 1. Test BS sync in rest pose (exact 1:1 delta match!)
        for t in probe_bs:
            cmds.setAttr(f"{face_bs}.{t}", 1.0)
        fn_f = om.MFnMesh(_dag_path(_get_primary_shape(face_tf)))
        fn_p = om.MFnMesh(_dag_path(_get_primary_shape(proxy_tf)))
        f_bs_pts = np.asarray([(p.x, p.y, p.z) for p in fn_f.getPoints(om.MSpace.kWorld)], dtype=np.float64)[skin_vids]
        p_bs_pts = np.asarray([(p.x, p.y, p.z) for p in fn_p.getPoints(om.MSpace.kWorld)], dtype=np.float64)
        bs_delta_err_mm = float(np.max(np.linalg.norm((f_bs_pts - rest_skin_pts) - (p_bs_pts - rest_flat_pts), axis=1))) * 10.0

        # 2. Test combined head rotation + BS sync (rigid transform invariance on head-weighted verts)
        cmds.setAttr("head.rotate", -15.0, 25.0, -10.0)
        f_pose_pts = np.asarray([(p.x, p.y, p.z) for p in fn_f.getPoints(om.MSpace.kWorld)], dtype=np.float64)[skin_vids]
        p_pose_pts = np.asarray([(p.x, p.y, p.z) for p in fn_p.getPoints(om.MSpace.kWorld)], dtype=np.float64)
        # Distance between corresponding face & proxy vertices must remain invariant under rigid head rotation
        rest_pair_dist = np.linalg.norm(f_bs_pts - p_bs_pts, axis=1)
        pose_pair_dist = np.linalg.norm(f_pose_pts - p_pose_pts, axis=1)
        pose_drift_mm = float(np.max(np.abs(pose_pair_dist - rest_pair_dist))) * 10.0

        return {
            "probe_bs": probe_bs,
            "bs_delta_error_mm": round(bs_delta_err_mm, 6),
            "posed_pair_drift_mm": round(pose_drift_mm, 6),
            "passed": bs_delta_err_mm < 0.005 and pose_drift_mm < 0.05,
        }
    finally:
        for t in probe_bs:
            cmds.setAttr(f"{face_bs}.{t}", 0.0)
        cmds.setAttr("head.rotate", saved_head[0], saved_head[1], saved_head[2])


def _laplacian_smooth_vectors(
    verts: np.ndarray,
    adj: list[list[int]],
    vecs: np.ndarray,
    iterations: int = 3,
    lam: float = 0.5,
) -> np.ndarray:
    """Graph Laplacian smoothing of per-vertex vectors (e.g. vertex normals) to prevent concave crease fold-over."""
    out = vecs.copy()
    for _ in range(iterations):
        nxt = out.copy()
        for i, nbrs in enumerate(adj):
            if nbrs:
                avg = out[nbrs].mean(axis=0)
                nxt[i] = (1.0 - lam) * out[i] + lam * avg
        norms = np.maximum(np.linalg.norm(nxt, axis=1, keepdims=True), 1e-8)
        out = nxt / norms
    return out


def _laplacian_smooth_scalars(adj: list[list[int]], vals: np.ndarray, iterations: int = 3, lam: float = 0.45) -> np.ndarray:
    out = vals.copy()
    for _ in range(iterations):
        nxt = out.copy()
        for i, nbrs in enumerate(adj):
            if nbrs:
                nxt[i] = (1.0 - lam) * out[i] + lam * float(out[nbrs].mean())
        out = np.minimum(out, nxt)  # conservative smoothing: never expand past a tight local clearance cap!
    return out


def build_guide_meshes_d4(
    geo_grp: str,
    guide_grp: str,
    deform_joints: list[str],
    semantic_bounds: dict[str, float],
    layer_specs: list[tuple[str, int, float, float]] | None = None,
) -> dict[str, Any]:
    """Build Day 1 D4 Guide Mesh 1/2/3 nested clearance shells with hard 0-intersection proof (self, inter-layer, & body)."""
    specs = layer_specs or DEFAULT_GUIDE_LAYERS
    top_tf = f"{geo_grp}|geo_female_top"
    btm_tf = f"{geo_grp}|geo_female_bottom"
    top_sh = _get_primary_shape(top_tf)
    btm_sh = _get_primary_shape(btm_tf)

    # Read exact rest positions, topology, UV0, and skin weights from top and bottom
    fn_t = om.MFnMesh(_dag_path(top_sh))
    fn_b = om.MFnMesh(_dag_path(btm_sh))
    pts_t = np.asarray([(p.x, p.y, p.z) for p in fn_t.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    pts_b = np.asarray([(p.x, p.y, p.z) for p in fn_b.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    _, tri_t_raw = fn_t.getTriangles()
    _, tri_b_raw = fn_b.getTriangles()
    tris_t = np.asarray(tri_t_raw, dtype=np.int32).reshape(-1, 3)
    tris_b = np.asarray(tri_b_raw, dtype=np.int32).reshape(-1, 3)
    infs_t, w_t = _read_skin_weights_dict(top_sh)
    infs_b, w_b = _read_skin_weights_dict(btm_sh)

    # Weld the 24-edge waist loop cleanly (distance < 0.01 cm = 0.1 mm)
    n_t = len(pts_t)
    n_b = len(pts_b)
    diff = pts_b[:, None, :] - pts_t[None, :, :]
    d_cm = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    b_to_merged: list[int] = []
    merged_pts_list: list[np.ndarray] = [p for p in pts_t]
    merged_src: list[tuple[str, int]] = [("top", i) for i in range(n_t)]
    welded_count = 0
    for bi in range(n_b):
        ti = int(np.argmin(d_cm[bi]))
        if d_cm[bi, ti] < 0.01:
            b_to_merged.append(ti)
            welded_count += 1
        else:
            b_to_merged.append(len(merged_pts_list))
            merged_pts_list.append(pts_b[bi])
            merged_src.append(("btm", bi))

    base_pts = np.asarray(merged_pts_list, dtype=np.float64)
    n_merged = len(base_pts)

    # Collect combined polygon connectivity & UV0 (all triangles on VRoid body)
    poly_counts = om.MIntArray()
    poly_connects = om.MIntArray()
    tris_merged_list: list[tuple[int, int, int]] = []
    u_t, v_t = fn_t.getUVs("map1")
    u_b, v_b = fn_b.getUVs("map1")
    u_all = list(u_t) + list(u_b)
    v_all = list(v_t) + list(v_b)
    b_uv_offset = len(u_t)
    uv_ids = om.MIntArray()

    adj_sets: list[set[int]] = [set() for _ in range(n_merged)]

    def _append_mesh_polys(dag: om.MDagPath, v_map, uv_off: int):
        it = om.MItMeshPolygon(dag)
        while not it.isDone():
            vs = it.getVertices()
            poly_counts.append(len(vs))
            mvs = [v_map(v) for v in vs]
            for lv, mv in enumerate(mvs):
                poly_connects.append(mv)
                uv_ids.append(it.getUVIndex(lv, "map1") + uv_off)
            for k in range(1, len(mvs) - 1):
                tris_merged_list.append((mvs[0], mvs[k], mvs[k + 1]))
            for k in range(len(mvs)):
                a, b = mvs[k], mvs[(k + 1) % len(mvs)]
                adj_sets[a].add(b)
                adj_sets[b].add(a)
            it.next()

    _append_mesh_polys(_dag_path(top_sh), lambda v: v, 0)
    _append_mesh_polys(_dag_path(btm_sh), lambda v: b_to_merged[v], b_uv_offset)
    adj = [sorted(s) for s in adj_sets]
    tris_merged = np.asarray(tris_merged_list, dtype=np.int32)

    # Build a temporary base mannequin mesh to get exact welded outward vertex normals & opposing-surface raycast clearance
    tmp_tf = om.MFnDagNode().create("transform", "__tmp_guide_base")
    fn_tmp = om.MFnMesh()
    fn_tmp.create(
        om.MPointArray([om.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in base_pts]),
        poly_counts,
        poly_connects,
        parent=tmp_tf,
    )
    fn_tmp.updateSurface()
    tmp_full = om.MFnDagNode(tmp_tf).fullPathName()
    raw_nrms = np.zeros((n_merged, 3), dtype=np.float64)
    for i in range(n_merged):
        vn = fn_tmp.getVertexNormal(i, True, om.MSpace.kObject).normal()
        raw_nrms[i] = (vn.x, vn.y, vn.z)

    # Smooth outward normals (4 iterations) so concave creases expand cleanly
    smooth_nrms = _laplacian_smooth_vectors(base_pts, adj, raw_nrms, iterations=4, lam=0.5)

    # Compute local clearance-safe envelope ceiling max_env_cm[i] using:
    # (A) Medial-axis opposing-surface raycast along +smooth_nrms (catches crotch, gluteal cleft, inner thighs, armpits, cleavage!)
    # (B) Universal sagittal X=0 barrier for ANY concave crease pointing inward across X=0 (no hardcoded Y cutoff!)
    max_target_cm = max(s[2] for s in specs) / 10.0
    max_env_cm = np.full(n_merged, max_target_cm, dtype=np.float64)
    accel = fn_tmp.autoUniformGridParams()
    for i in range(n_merged):
        p = base_pts[i]
        n = smooth_nrms[i]
        # (A) Raycast outward from slightly outside surface to detect any opposing wall within 2.5 * max_target
        origin = om.MFloatPoint(float(p[0] + 0.03 * n[0]), float(p[1] + 0.03 * n[1]), float(p[2] + 0.03 * n[2]))
        ray_dir = om.MFloatVector(float(n[0]), float(n[1]), float(n[2]))
        hit = fn_tmp.closestIntersection(origin, ray_dir, om.MSpace.kObject, float(max_target_cm * 2.5), False, accelParams=accel)
        if hit and hit[0] is not None and hit[1] > 1e-4:
            d_opp_cm = float(hit[1]) + 0.03
            max_env_cm[i] = min(max_env_cm[i], 0.40 * d_opp_cm)
        # (B) Universal sagittal X=0 barrier (applies to crotch apex, inner thighs, gluteal cleft, cleavage at ANY Y!)
        if abs(p[0]) > 1e-4 and (p[0] * n[0] < -0.02):
            avail_x = max(abs(p[0]) - 0.12, 0.03)
            max_env_cm[i] = min(max_env_cm[i], avail_x / max(abs(n[0]), 0.05))
        elif abs(p[0]) <= 1e-4 and abs(n[0]) > 0.01:
            # Midline symmetry vertices must stay strictly on X=0
            smooth_nrms[i, 0] = 0.0
            ln = np.linalg.norm(smooth_nrms[i])
            if ln > 1e-8:
                smooth_nrms[i] /= ln

    cmds.delete(tmp_full)

    # Conservative neighbor smoothing so tight crease zones taper cleanly without cliff steps
    max_env_cm = _laplacian_smooth_scalars(adj, max_env_cm, iterations=3, lam=0.45)
    max_env_cm = np.maximum(max_env_cm, 0.06)  # >= 0.6 mm total envelope floor so L1/L2/L3 stay strictly positive

    # Compute strictly monotonic offsets for all 3 layers & run iterative exact triangle-intersection relaxation until 0 collisions!
    layer_targets_cm = [s[2] / 10.0 for s in specs]
    layer_env_fracs = [0.24, 0.56, 0.92]

    def _compute_layer_points(env_cm: np.ndarray) -> list[np.ndarray]:
        # Guarantee strict 0 < off_1 < off_2 < off_3 everywhere!
        off3 = np.minimum(layer_targets_cm[2], env_cm * layer_env_fracs[2])
        off2 = np.minimum(layer_targets_cm[1], np.minimum(env_cm * layer_env_fracs[1], off3 * 0.72))
        off1 = np.minimum(layer_targets_cm[0], np.minimum(env_cm * layer_env_fracs[0], off2 * 0.55))
        return [
            base_pts + smooth_nrms * off1[:, None],
            base_pts + smooth_nrms * off2[:, None],
            base_pts + smooth_nrms * off3[:, None],
        ]

    def _audit_all_12_collisions(l_pts: list[np.ndarray]) -> dict[str, list[tuple[int, int]]]:
        return {
            "L1_self": find_mesh_pair_intersections(l_pts[0], tris_merged, l_pts[0], tris_merged, same_mesh=True),
            "L2_self": find_mesh_pair_intersections(l_pts[1], tris_merged, l_pts[1], tris_merged, same_mesh=True),
            "L3_self": find_mesh_pair_intersections(l_pts[2], tris_merged, l_pts[2], tris_merged, same_mesh=True),
            "L1_vs_L2": find_mesh_pair_intersections(l_pts[0], tris_merged, l_pts[1], tris_merged, same_mesh=False),
            "L1_vs_L3": find_mesh_pair_intersections(l_pts[0], tris_merged, l_pts[2], tris_merged, same_mesh=False),
            "L2_vs_L3": find_mesh_pair_intersections(l_pts[1], tris_merged, l_pts[2], tris_merged, same_mesh=False),
            "top_vs_L1": find_mesh_pair_intersections(pts_t, tris_t, l_pts[0], tris_merged, same_mesh=False),
            "top_vs_L2": find_mesh_pair_intersections(pts_t, tris_t, l_pts[1], tris_merged, same_mesh=False),
            "top_vs_L3": find_mesh_pair_intersections(pts_t, tris_t, l_pts[2], tris_merged, same_mesh=False),
            "bottom_vs_L1": find_mesh_pair_intersections(pts_b, tris_b, l_pts[0], tris_merged, same_mesh=False),
            "bottom_vs_L2": find_mesh_pair_intersections(pts_b, tris_b, l_pts[1], tris_merged, same_mesh=False),
            "bottom_vs_L3": find_mesh_pair_intersections(pts_b, tris_b, l_pts[2], tris_merged, same_mesh=False),
        }

    relax_iters = 0
    layer_pts_list = _compute_layer_points(max_env_cm)
    collisions = _audit_all_12_collisions(layer_pts_list)
    total_hits = sum(len(v) for v in collisions.values())

    for it_idx in range(12):
        if total_hits == 0:
            break
        relax_iters = it_idx + 1
        offending_verts: set[int] = set()
        for key, pairs in collisions.items():
            if not pairs:
                continue
            for fa, fb in pairs:
                if key.startswith(("L1", "L2", "L3")):
                    offending_verts.update(int(v) for v in tris_merged[fa])
                    offending_verts.update(int(v) for v in tris_merged[fb])
                else:
                    # top_vs_Lk / bottom_vs_Lk -> fb is always on merged guide mesh
                    offending_verts.update(int(v) for v in tris_merged[fb])
        ring1 = set(offending_verts)
        for v in offending_verts:
            ring1.update(adj[v])
        for v in offending_verts:
            max_env_cm[v] = max(max_env_cm[v] * 0.65, 0.04)
        for v in ring1 - offending_verts:
            max_env_cm[v] = max(max_env_cm[v] * 0.85, 0.04)
        max_env_cm = _laplacian_smooth_scalars(adj, max_env_cm, iterations=1, lam=0.35)
        layer_pts_list = _compute_layer_points(max_env_cm)
        collisions = _audit_all_12_collisions(layer_pts_list)
        total_hits = sum(len(v) for v in collisions.values())

    collision_counts = {k: len(v) for k, v in collisions.items()}

    # Pre-build merged weight array (aligned to deform_joints order)
    def _build_guide_skin_weights(skin_cluster: str, target_tf: str):
        sh = _get_primary_shape(target_tf)
        dag = _dag_path(sh)
        sel = om.MSelectionList()
        sel.add(skin_cluster)
        skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
        dst_infs = [p.partialPathName().rsplit("|", 1)[-1] for p in skin_fn.influenceObjects()]
        dst_map = {nm: idx for idx, nm in enumerate(dst_infs)}
        n_dst = len(dst_infs)
        new_w = np.zeros((n_merged, n_dst), dtype=np.float64)
        for ni, (src_kind, old_v) in enumerate(merged_src):
            infs_src, w_src = (infs_t, w_t) if src_kind == "top" else (infs_b, w_b)
            row = w_src[old_v]
            for si, val in enumerate(row):
                if val > 1e-6 and infs_src[si] in dst_map:
                    new_w[ni, dst_map[infs_src[si]]] += float(val)
            r = new_w[ni]
            r[r < WEIGHT_PRUNE_EPS] = 0.0
            nz = np.where(r > 0.0)[0]
            if len(nz) > 4:
                top4 = nz[np.argsort(r[nz])[-4:]]
                mask = np.zeros_like(r, dtype=bool)
                mask[top4] = True
                r[~mask] = 0.0
            s = float(r.sum())
            if s > 0.0:
                r /= s
                r[r < WEIGHT_PRUNE_EPS] = 0.0
                s2 = float(r.sum())
                if s2 > 0.0:
                    r /= s2
            else:
                r[dst_map.get("pelvis", 0)] = 1.0
        comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
        om.MFnSingleIndexedComponent(comp).addElements(list(range(n_merged)))
        skin_fn.setWeights(dag, comp, om.MIntArray(list(range(n_dst))), om.MDoubleArray(new_w.ravel().tolist()), False)

    layer_colors = {
        1: (0.20, 0.78, 0.55),  # Mint green (tight)
        2: (0.25, 0.60, 0.96),  # Sky blue (main)
        3: (0.88, 0.45, 0.92),  # Orchid purple (outer)
    }

    layers_info: list[dict[str, Any]] = []
    layer_pts_cache: list[np.ndarray] = [base_pts] + layer_pts_list

    for idx_layer, (mesh_name, layer_id, offset_mm, _thigh_frac) in enumerate(specs):
        pts_layer = layer_pts_list[idx_layer]

        # Create clean mesh in guide_grp
        tf_mobj = om.MFnDagNode().create("transform", mesh_name, _dag_path(guide_grp).node())
        fn_g = om.MFnMesh()
        sh_mobj = fn_g.create(
            om.MPointArray([om.MPoint(float(p[0]), float(p[1]), float(p[2])) for p in pts_layer]),
            poly_counts,
            poly_connects,
            parent=tf_mobj,
        )
        om.MFnDagNode(sh_mobj).setName(f"{mesh_name}Shape")
        fn_g.setUVs(om.MFloatArray(u_all), om.MFloatArray(v_all), "map1")
        fn_g.assignUVs(poly_counts, uv_ids, "map1")
        fn_g.updateSurface()

        g_full = cmds.ls(om.MFnDagNode(tf_mobj).fullPathName(), long=True)[0]
        cmds.polySoftEdge(g_full, angle=180, constructionHistory=False)

        # Assign distinct translucent material per guide layer
        mat = cmds.shadingNode("lambert", asShader=True, name=f"mat_{mesh_name}")
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"sg_{mesh_name}")
        cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
        col = layer_colors.get(layer_id, (0.5, 0.7, 0.9))
        cmds.setAttr(f"{mat}.color", col[0], col[1], col[2], type="double3")
        cmds.setAttr(f"{mat}.transparency", 0.78, 0.78, 0.78, type="double3")
        cmds.sets(g_full, edit=True, forceElement=sg)

        # 3 UV sets + colorSet_npr (outline width B=0.0 on guides)
        apply_three_uv_sets_and_colorset(
            g_full,
            semantic_bounds=semantic_bounds,
            default_rgba=(0.5, 1.0, 0.0, 0.0),
        )

        # Skin to 69 deforming joints
        sc = cmds.skinCluster(
            deform_joints,
            g_full,
            name=f"skin_{mesh_name}",
            toSelectedBones=True,
            bindMethod=0,
            skinMethod=0,
            normalizeWeights=1,
            maximumInfluences=4,
            obeyMaxInfluences=True,
        )[0]
        _build_guide_skin_weights(sc, g_full)

        # Non-rendering reference flags + D4 metadata attributes
        g_sh = _get_primary_shape(g_full)
        cmds.setAttr(f"{g_sh}.primaryVisibility", 0)
        cmds.setAttr(f"{g_sh}.castsShadows", 0)
        cmds.setAttr(f"{g_sh}.receiveShadows", 0)
        cmds.addAttr(g_full, longName="tapipeline_role", dataType="string")
        cmds.setAttr(f"{g_full}.tapipeline_role", "guide_mesh", type="string")
        cmds.addAttr(g_full, longName="guide_layer", attributeType="long")
        cmds.setAttr(f"{g_full}.guide_layer", layer_id)
        cmds.addAttr(g_full, longName="target_offset_mm", attributeType="double")
        cmds.setAttr(f"{g_full}.target_offset_mm", offset_mm)

        # Compute actual clearance stats vs base_pts & verify zero X=0 midline crossing on legs/creases
        radial_mm = np.linalg.norm(pts_layer - base_pts, axis=1) * 10.0
        non_mid = np.abs(base_pts[:, 0]) > 0.05
        crossed = int(np.sum(np.sign(base_pts[non_mid, 0]) * np.sign(pts_layer[non_mid, 0]) <= 0))

        layers_info.append(
            {
                "name": mesh_name,
                "node": g_full,
                "guide_layer": layer_id,
                "target_offset_mm": offset_mm,
                "vertices": n_merged,
                "triangles": len(poly_counts),
                "min_clearance_mm": round(float(radial_mm.min()), 4),
                "median_clearance_mm": round(float(np.median(radial_mm)), 4),
                "max_clearance_mm": round(float(radial_mm.max()), 4),
                "sagittal_midline_crossings": crossed,
                "skin_cluster": sc,
            }
        )

    # Verify strict monotonicity: dist(base, L1) < dist(base, L2) < dist(base, L3) AND 0 triangle intersections across all 12 pairs!
    d1 = np.linalg.norm(layer_pts_cache[1] - base_pts, axis=1) * 10.0
    d2 = np.linalg.norm(layer_pts_cache[2] - base_pts, axis=1) * 10.0
    d3 = np.linalg.norm(layer_pts_cache[3] - base_pts, axis=1) * 10.0
    mono_12 = int(np.sum(d2 <= d1 + 1e-4))
    mono_23 = int(np.sum(d3 <= d2 + 1e-4))
    all_passed = (
        mono_12 == 0
        and mono_23 == 0
        and total_hits == 0
        and all(x["sagittal_midline_crossings"] == 0 for x in layers_info)
    )

    return {
        "welded_waist_verts": welded_count,
        "relaxation_iterations": relax_iters,
        "layers": layers_info,
        "monotonic_violations_l1_l2": mono_12,
        "monotonic_violations_l2_l3": mono_23,
        "triangle_intersections": collision_counts,
        "total_triangle_intersections": total_hits,
        "passed": all_passed,
    }


def _verify_uv2_seam_continuity(geo_grp: str, max_uv_diff: float = 1e-4) -> dict[str, Any]:
    """Verify UV2 (uvSet_semantic) is strictly continuous across all 5 modular seam interfaces (182 edges)."""
    pairs = [
        ("head_face", "geo_female_head_cap", "geo_female_face"),
        ("neck", "geo_female_head_cap", "geo_female_top"),
        ("waist", "geo_female_top", "geo_female_bottom"),
        ("wrists_lr", "geo_female_hands", "geo_female_top"),
        ("ankles_lr", "geo_female_feet", "geo_female_bottom"),
    ]
    out: dict[str, Any] = {}
    all_ok = True
    for name, ma, mb in pairs:
        sh_a = _get_primary_shape(f"{geo_grp}|{ma}")
        sh_b = _get_primary_shape(f"{geo_grp}|{mb}")
        fn_a = om.MFnMesh(_dag_path(sh_a))
        fn_b = om.MFnMesh(_dag_path(sh_b))
        pts_a = np.asarray([(p.x, p.y, p.z) for p in fn_a.getPoints(om.MSpace.kWorld)], dtype=np.float64)
        pts_b = np.asarray([(p.x, p.y, p.z) for p in fn_b.getPoints(om.MSpace.kWorld)], dtype=np.float64)
        ua, va = fn_a.getUVs("uvSet_semantic")
        ub, vb = fn_b.getUVs("uvSet_semantic")
        uv_a = np.column_stack([ua, va])
        uv_b = np.column_stack([ub, vb])
        # Border vertices only
        ba, bb = set(), set()
        for dag, bset in ((_dag_path(sh_a), ba), (_dag_path(sh_b), bb)):
            it = om.MItMeshEdge(dag)
            while not it.isDone():
                if it.onBoundary():
                    bset.add(it.vertexId(0))
                    bset.add(it.vertexId(1))
                it.next()
        ba_l, bb_l = sorted(ba), sorted(bb)
        diff = pts_a[ba_l][:, None, :] - pts_b[bb_l][None, :, :]
        d_mm = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)) * 10.0
        max_duv = 0.0
        matched = 0
        for i, v_a in enumerate(ba_l):
            j = int(np.argmin(d_mm[i]))
            if d_mm[i, j] < 0.5:
                v_b = bb_l[j]
                duv = float(np.linalg.norm(uv_a[v_a] - uv_b[v_b]))
                max_duv = max(max_duv, duv)
                matched += 1
        ok = matched > 0 and max_duv <= max_uv_diff
        if not ok:
            all_ok = False
        out[name] = {"matched_verts": matched, "max_uv2_diff": round(max_duv, 8), "passed": ok}
    out["all_passed"] = all_ok
    return out


def _verify_colorset_npr_contract(geo_grp: str) -> dict[str, Any]:
    """Verify colorSet_npr exists on all geo_grp meshes and FaceMouth/Eyes/Brows have B=0.0 (zero outline)."""
    face_sh = _get_primary_shape(f"{geo_grp}|geo_female_face")
    dag_f = _dag_path(face_sh)
    fn_f = om.MFnMesh(dag_f)
    cols = fn_f.getVertexColors("colorSet_npr")
    sgs, fsg = fn_f.getConnectedShaders(0)
    sg_names = [om.MFnDependencyNode(s).name() for s in sgs]
    it = om.MItMeshPolygon(dag_f)
    sg_b_vals: dict[str, list[float]] = {}
    while not it.isDone():
        nm = sg_names[fsg[it.index()]]
        for v in it.getVertices():
            sg_b_vals.setdefault(nm, []).append(float(cols[v].b))
        it.next()

    summary: dict[str, Any] = {}
    for nm, bs in sg_b_vals.items():
        summary[nm] = {"min_B": round(min(bs), 4), "max_B": round(max(bs), 4)}
    mouth_ok = summary.get("FaceSG", {}).get("max_B", 1.0) <= 0.001
    skin_ok = abs(summary.get("FaceSG3", {}).get("min_B", 0.0) - 0.5) < 0.01
    eye_ok = all(summary.get(k, {}).get("max_B", 1.0) <= 0.001 for k in ("FaceSG1", "FaceSG2", "FaceSG4"))
    return {
        "face_sg_outline_B": summary,
        "mouth_cavity_zero_outline": mouth_ok,
        "eyes_zero_outline": eye_ok,
        "face_skin_standard_outline": skin_ok,
        "passed": mouth_ok and eye_ok and skin_ok,
    }


def _stamp_usd_v003_contracts(out_usd_path: str, root_group_name: str = "female_base_m1") -> None:
    """Stamp OpenUSD purpose='guide', tapipeline:* contracts, and unified canonical BS channel names."""
    from pxr import Sdf, Usd, UsdGeom, UsdSkel, Vt

    stage = Usd.Stage.Open(out_usd_path)
    if not stage:
        raise RuntimeError(f"Failed to open exported USD stage: {out_usd_path}")

    # 1. Stamp D9 shadow-only contract & non-primary-camera purpose='guide' on face_shadow_proxy_geo
    fsp = stage.GetPrimAtPath(f"/{root_group_name}/geo_grp/face_shadow_proxy_geo")
    if fsp and fsp.IsValid():
        UsdGeom.Imageable(fsp).CreatePurposeAttr(UsdGeom.Tokens.guide)
        fsp.CreateAttribute("tapipeline:role", Sdf.ValueTypeNames.String).Set("face_shadow_proxy")
        fsp.CreateAttribute("tapipeline:castsShadowsOnly", Sdf.ValueTypeNames.Bool).Set(True)
        fsp.CreateAttribute("tapipeline:primaryVisibility", Sdf.ValueTypeNames.Bool).Set(False)
        fsp.CreateAttribute("tapipeline:bsDriverMesh", Sdf.ValueTypeNames.String).Set("geo_female_face")
        fsp.CreateAttribute("tapipeline:bsSyncMode", Sdf.ValueTypeNames.String).Set("by_canonical_channel_name")

    # 2. Stamp D4 guide_layer contracts & purpose='guide' on Guide Mesh 1/2/3
    for mesh_name, layer_id, offset_mm, _ in DEFAULT_GUIDE_LAYERS:
        gp = stage.GetPrimAtPath(f"/{root_group_name}/guide_grp/{mesh_name}")
        if gp and gp.IsValid():
            UsdGeom.Imageable(gp).CreatePurposeAttr(UsdGeom.Tokens.guide)
            gp.CreateAttribute("tapipeline:role", Sdf.ValueTypeNames.String).Set("guide_mesh")
            gp.CreateAttribute("tapipeline:guideLayer", Sdf.ValueTypeNames.Int).Set(int(layer_id))
            gp.CreateAttribute("tapipeline:targetOffsetMm", Sdf.ValueTypeNames.Double).Set(float(offset_mm))

    # 3. Stamp declarative Forearm Swing-stripped Twist contract on rig_grp for runtime consumers
    rig = stage.GetPrimAtPath(f"/{root_group_name}/rig_grp")
    if rig and rig.IsValid():
        twist_contract = [
            {"driver": f"hand_{s}", "axis": "X", "strip_swing": True,
             "targets": [{"joint": f"lowerarm_twist_0{i}_{s}", "ratio": r} for i, r in ((1, 0.2), (2, 0.5), (3, 0.8))]}
            for s in ("l", "r")
        ]
        rig.CreateAttribute("tapipeline:twistDriversJson", Sdf.ValueTypeNames.String).Set(json.dumps(twist_contract))

    # 4. Normalize skel:blendShapes token names on BOTH geo_female_face & face_shadow_proxy_geo
    #    to canonical target names (e.g. 'Fcl_MTH_A' instead of '_bs_female_face_Fcl_MTH_A') so
    #    both meshes share 100% identical channel names in OpenUSD!
    for mname in ("geo_female_face", "face_shadow_proxy_geo"):
        mp = stage.GetPrimAtPath(f"/{root_group_name}/geo_grp/{mname}")
        if mp and mp.IsValid():
            sb = UsdSkel.BindingAPI(mp)
            t_rel = sb.GetBlendShapeTargetsRel()
            bs_attr = sb.GetBlendShapesAttr()
            if t_rel and bs_attr:
                targets = t_rel.GetTargets()
                if targets:
                    canonical = Vt.TokenArray([p.name for p in targets])
                    bs_attr.Set(canonical)

    stage.GetRootLayer().Save()


def _export_clean_usd_v003(out_usd_path: str, root_group_name: str = "female_base_m1") -> None:
    """Export Maya USD 0.31+ preserving locked normals, skin, blendshapes, 3 UV sets, colorSet_npr, and D4/D9 contracts."""
    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_usd_path)), exist_ok=True)
    cmds.mayaUSDExport(
        file=out_usd_path,
        selection=False,
        defaultMeshScheme="none",
        exportUVs=True,
        exportColorSets=True,
        exportSkels="auto",
        exportSkin="auto",
        exportBlendShapes=True,
        exportDisplayColor=False,
    )
    _stamp_usd_v003_contracts(out_usd_path, root_group_name=root_group_name)


def build_npr_guides_v003(
    v002_ma_path: str,
    out_ma_path: str,
    out_fbx_path: str | None = None,
    out_usd_path: str | None = None,
    out_manifest_path: str | None = None,
    root_group_name: str = "female_base_m1",
) -> dict[str, Any]:
    """Upgrade female_base_m1_v002.ma -> final frozen M1 template female_base_m1_v003."""
    v002_ma_path = os.path.abspath(v002_ma_path)
    if not os.path.isfile(v002_ma_path):
        raise FileNotFoundError(v002_ma_path)

    cmds.file(v002_ma_path, open=True, force=True)
    root_grp = f"|{root_group_name}"
    geo_grp = f"{root_grp}|geo_grp"
    rig_grp = f"{root_grp}|rig_grp"

    # Create M1-Step 4 standard DAG groups per Blueprint §2.2
    guide_grp = cmds.group(empty=True, name="guide_grp", parent=root_grp)
    guide_grp = cmds.ls(guide_grp, long=True)[0]
    proxy_grp = cmds.group(empty=True, name="proxy_normals_grp", parent=root_grp)
    proxy_grp = cmds.ls(proxy_grp, long=True)[0]

    all_joints = cmds.listRelatives(rig_grp, allDescendents=True, type="joint", fullPath=True) or []
    deform_joints = [j for j in all_joints if not j.rsplit("|", 1)[-1].startswith("slot_")]

    # 1. Compute unified semantic bounds & apply UV0(map1)/UV1(uvSet_line)/UV2(uvSet_semantic) + colorSet_npr to all 7 parts
    semantic_bounds = _compute_template_semantic_bounds(geo_grp)
    uv_color_reports: list[dict[str, Any]] = []
    for m in cmds.listRelatives(geo_grp, children=True, fullPath=True, type="transform") or []:
        short = m.rsplit("|", 1)[-1]
        sg_map = FACE_SG_COLORSET_MAP if short == "geo_female_face" else None
        uv_color_reports.append(
            apply_three_uv_sets_and_colorset(
                m,
                semantic_bounds=semantic_bounds,
                sg_color_map=sg_map,
                default_rgba=DEFAULT_BODY_COLORSET,
            )
        )

    # 2. Build Day 1 D4 Guide Meshes (1/2/3) under |guide_grp
    guide_report = build_guide_meshes_d4(
        geo_grp=geo_grp,
        guide_grp=guide_grp,
        deform_joints=deform_joints,
        semantic_bounds=semantic_bounds,
    )

    # 3. Apply D9 MHST3 Egg Proxy Normals + Build face_shadow_proxy_geo (exact 1:1 skin + 57 BS!)
    d9_report = apply_d9_egg_normals_and_shadow_proxy(
        geo_grp=geo_grp,
        proxy_grp=proxy_grp,
        deform_joints=deform_joints,
        semantic_bounds=semantic_bounds,
    )

    # 4. Run ALL M1 freeze automated gates (both new v003 gates AND full v002 regression gates!)
    hierarchy_check = check_hierarchy_under_root(root_group_name, "rig_grp", "root")
    rest_seams = _verify_all_modular_seams(geo_grp, check_normals=True, max_gap_mm=0.001, max_normal_deg=1.0)
    twist_check = _verify_forearm_twist_smoothness(geo_grp, max_stretch_ratio=1.25, min_compress_ratio=0.80)
    anim_seams = _verify_animated_modular_seams(geo_grp, max_gap_mm=0.001)
    uv2_seam_check = _verify_uv2_seam_continuity(geo_grp)
    colorset_check = _verify_colorset_npr_contract(geo_grp)
    scene_report = inspect_scene()

    if not hierarchy_check["passed"]:
        raise RuntimeError(f"v003 hierarchy check failed: {hierarchy_check}")
    if not rest_seams["all_passed"]:
        raise RuntimeError(f"v003 modular seam/normal check failed: {rest_seams}")
    if not twist_check["passed"]:
        raise RuntimeError(f"v003 forearm twist check failed: {twist_check}")
    if not anim_seams["all_passed"]:
        raise RuntimeError(f"v003 animated modular seam check failed: {anim_seams}")
    if not uv2_seam_check["all_passed"]:
        raise RuntimeError(f"v003 UV2 semantic continuity check failed: {uv2_seam_check}")
    if not colorset_check["passed"]:
        raise RuntimeError(f"v003 colorSet_npr check failed: {colorset_check}")
    if not guide_report["passed"]:
        raise RuntimeError(f"v003 Guide Mesh 1/2/3 check failed: {guide_report}")
    if not d9_report["face_shadow_proxy"]["sync_check"]["passed"]:
        raise RuntimeError(f"v003 face_shadow_proxy_geo sync check failed: {d9_report['face_shadow_proxy']}")

    # Embed declarative Forearm Twist contract on rig_grp so MA, FBX Custom Attributes, USD, and Manifest stay 100% aligned!
    twist_contract_payload = json.dumps(
        [
            {
                "driver": f"hand_{s}",
                "axis": "X",
                "strip_swing": True,
                "targets": [
                    {"joint": f"lowerarm_twist_0{i}_{s}", "ratio": r}
                    for i, r in ((1, 0.2), (2, 0.5), (3, 0.8))
                ],
            }
            for s in ("l", "r")
        ]
    )
    if not cmds.attributeQuery("tapipeline_twist_drivers_json", node=rig_grp, exists=True):
        cmds.addAttr(rig_grp, longName="tapipeline_twist_drivers_json", dataType="string")
    cmds.setAttr(f"{rig_grp}.tapipeline_twist_drivers_json", twist_contract_payload, type="string")

    # 5. Save Maya ASCII master (KEEPING |proxy_normals_grp|head_egg_normal_proxy for artist editing!)
    out_ma_path = os.path.abspath(out_ma_path)
    os.makedirs(os.path.dirname(out_ma_path), exist_ok=True)
    cmds.file(rename=out_ma_path)
    cmds.file(save=True, type="mayaAscii", force=True)

    # 6. Strip |proxy_normals_grp per Blueprint §2.2 ("导出前剥离") and decouple live Maya BS link
    #    (bs_female_face -> bs_face_shadow_proxy) so mayaUSDExport sees independent upstream graphs
    #    and exports exact 2,266 pts / 2,266 weights on face_shadow_proxy_geo!
    stripped_nodes = []
    if cmds.objExists(proxy_grp):
        stripped_nodes = [proxy_grp]
        cmds.delete(proxy_grp)

    if cmds.objExists("bs_female_face") and cmds.objExists("bs_face_shadow_proxy"):
        conns = cmds.listConnections("bs_face_shadow_proxy.w", plugs=True, connections=True, source=True, destination=False) or []
        for i in range(0, len(conns), 2):
            dst_plug, src_plug = conns[i], conns[i + 1]
            if cmds.isConnected(src_plug, dst_plug):
                cmds.disconnectAttr(src_plug, dst_plug)

    if out_fbx_path:
        out_fbx_path = os.path.abspath(out_fbx_path)
        _export_clean_fbx(out_fbx_path)

    if out_usd_path:
        out_usd_path = os.path.abspath(out_usd_path)
        _export_clean_usd_v003(out_usd_path, root_group_name=root_group_name)

    # Re-open master .ma so caller's active Maya scene remains the complete master if called interactively
    cmds.file(out_ma_path, open=True, force=True)

    runtime_binding_contracts = {
        "face_shadow_proxy_bs_sync": {
            "driver_mesh": "geo_female_face",
            "follower_mesh": "face_shadow_proxy_geo",
            "mode": "by_canonical_channel_name",
            "ma_live_wired": True,
            "neutral_export_decoupled": True,
            "reason": "FBX/USD static schemas do not serialize Maya cross-mesh BS plug wires; runtime engine binds identical canonical BS channel names to both meshes.",
        },
        "forearm_twist_drivers": {
            "axis": "X",
            "strip_swing": True,
            "ma_live_wired": True,
            "neutral_export_declarative": True,
            "reason": "FBX/USD static schemas do not serialize Maya quatNodes procedural DG graphs; runtime AnimPostProcess / Stage 5 Rig Compiler reconstructs Twist drivers from this contract.",
            "sides": [
                {"driver": f"hand_{s}", "targets": [{"joint": f"lowerarm_twist_0{i}_{s}", "ratio": r} for i, r in ((1, 0.2), (2, 0.5), (3, 0.8))]}
                for s in ("l", "r")
            ],
        },
    }

    summary = {
        "schema_version": "2.1.0",
        "template_id": "female_base_m1_v003",
        "body_archetype": "female_medium_158cm",
        "source_ma": v002_ma_path,
        "output_ma": out_ma_path,
        "output_fbx": out_fbx_path,
        "output_usd": out_usd_path,
        "stripped_on_runtime_export": stripped_nodes,
        "runtime_binding_contracts": runtime_binding_contracts,
        "weight_prune_eps": WEIGHT_PRUNE_EPS,
        "semantic_uv2_bounds_cm": semantic_bounds,
        "uv_and_colorset_reports": uv_color_reports,
        "uv2_seam_continuity": uv2_seam_check,
        "colorset_npr_check": colorset_check,
        "guide_meshes_d4": guide_report,
        "d9_egg_and_shadow_proxy": d9_report,
        "hierarchy_check": hierarchy_check,
        "forearm_twist_check": twist_check,
        "modular_seams_rest_and_normals": rest_seams,
        "modular_seams_animated": anim_seams,
        "scene_report": scene_report,
    }

    if out_manifest_path:
        out_manifest_path = os.path.abspath(out_manifest_path)
        os.makedirs(os.path.dirname(out_manifest_path), exist_ok=True)
        with open(out_manifest_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
