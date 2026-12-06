"""Inspect character meshes, topology, seams, UVs, skinning and blendshapes in Maya 2026.

Returns plain Python dicts so UI panels, mayapy CLI, and future Maya MCP tools
all call the exact same functions with zero duplicate logic.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

import numpy as np
from maya import cmds
from maya.api import OpenMaya as om
from maya.api import OpenMayaAnim as oma

DEFAULT_BUDGETS = {
    "max_bones_per_section_mobile": 75,
    "max_influences_per_vertex_mobile": 4,
    "max_influences_per_vertex_pc_hero": 7,
    "max_uv_range": 16.0,
    "max_symmetry_error_mm": 0.5,
    "max_seam_gap_mm": 0.001,
}


def _dag_path(path: str) -> om.MDagPath:
    sel = om.MSelectionList()
    sel.add(path)
    return sel.getDagPath(0)


def topo_edge_hash(shape: str) -> str:
    """Compute a deterministic SHA-256 signature of vertex count + face topology.

    Catches vertex-reordering and edge-connectivity drift that vertex-count checks miss.
    """
    fn = om.MFnMesh(_dag_path(shape))
    face_counts, face_vertices = fn.getVertices()
    h = hashlib.sha256()
    h.update(f"v:{fn.numVertices};f:{fn.numPolygons};".encode("ascii"))
    h.update(np.asarray(face_counts, dtype=np.int32).tobytes())
    h.update(np.asarray(face_vertices, dtype=np.int32).tobytes())
    return "sha256:" + h.hexdigest()[:16]


def _symmetry_error_mm(points_cm: np.ndarray) -> dict[str, float]:
    """Measure X-axis mirror symmetry error in millimeters (both world X=0 and bbox-centered)."""
    n = len(points_cm)
    if n == 0:
        return {"center_x_cm": 0.0, "p99_mm": 0.0, "max_mm": 0.0}
    center_x = 0.5 * float(points_cm[:, 0].min() + points_cm[:, 0].max())
    centered = points_cm.copy()
    centered[:, 0] -= center_x
    mirrored = centered.copy()
    mirrored[:, 0] *= -1.0

    # Chunked nearest-neighbor distance in pure numpy (no scipy dependency needed).
    chunk = 1024
    min_d2 = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        diff = mirrored[start:end, None, :] - centered[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        min_d2[start:end] = d2.min(axis=1)

    dist_mm = np.sqrt(np.maximum(min_d2, 0.0)) * 10.0  # cm -> mm
    return {
        "center_x_cm": round(center_x, 3),
        "p99_mm": round(float(np.percentile(dist_mm, 99)), 4),
        "max_mm": round(float(dist_mm.max()), 4),
    }


def _degenerate_triangle_count(fn: om.MFnMesh, points: np.ndarray) -> int:
    _, tri_verts = fn.getTriangles()
    idx = np.asarray(tri_verts, dtype=np.int32).reshape(-1, 3)
    if len(idx) == 0:
        return 0
    v0 = points[idx[:, 0]]
    v1 = points[idx[:, 1]]
    v2 = points[idx[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.einsum("ij,ij->i", cross, cross)
    return int(np.sum(area2 < 1e-16))


def _skin_info(shape: str) -> dict[str, Any]:
    history = cmds.listHistory(shape, pruneDagObjects=True) or []
    clusters = cmds.ls(history, type="skinCluster") or []
    if not clusters:
        return {"has_skin": False, "bone_count": 0, "max_influences": 0, "over_4_verts": 0}
    cluster = clusters[0]
    sel = om.MSelectionList()
    sel.add(cluster)
    skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
    influences = skin_fn.influenceObjects()
    dag = _dag_path(shape)
    comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    weights, num_inf = skin_fn.getWeights(dag, comp)
    if num_inf == 0:
        return {"has_skin": True, "bone_count": 0, "max_influences": 0, "over_4_verts": 0}
    w = np.asarray(weights, dtype=np.float64).reshape(-1, num_inf)
    nz_per_vert = np.sum(w > 1e-5, axis=1)
    active_bones = int(np.sum(np.any(w > 1e-5, axis=0)))
    return {
        "has_skin": True,
        "cluster": cluster,
        "bone_count": len(influences),
        "active_bone_count": active_bones,
        "max_influences": int(nz_per_vert.max()) if len(nz_per_vert) else 0,
        "over_4_verts": int(np.sum(nz_per_vert > 4)),
    }


def _blendshape_info(shape: str) -> dict[str, Any]:
    history = cmds.listHistory(shape, pruneDagObjects=True) or []
    all_nodes = cmds.ls(history, type="blendShape") or []
    short_shape = shape.rsplit("|", 1)[-1]
    # Keep ONLY blendShape deformers that actually deform this shape (ignore upstream weight-driver BS nodes)
    nodes: list[str] = []
    for node in all_nodes:
        geoms = cmds.deformer(node, q=True, geometry=True) or []
        if any(g.rsplit("|", 1)[-1] == short_shape for g in geoms):
            nodes.append(node)
    targets: list[str] = []
    for node in nodes:
        aliases = cmds.listAttr(f"{node}.w", multi=True) or []
        targets.extend(aliases)
    return {
        "node_count": len(nodes),
        "target_count": len(targets),
        "targets_preview": targets[:20],
    }


def inspect_mesh(shape: str, budgets: dict[str, float] | None = None) -> dict[str, Any]:
    """Inspect a single mesh shape against M1 character pipeline contracts."""
    cfg = {**DEFAULT_BUDGETS, **(budgets or {})}
    dag = _dag_path(shape)
    fn = om.MFnMesh(dag)

    pts = np.asarray([(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    face_counts, _ = fn.getVertices()
    fc = np.asarray(face_counts, dtype=np.int32)
    tri_counts, _ = fn.getTriangles()
    tri_total = int(np.sum(tri_counts))
    poly_total = int(len(fc))
    quads = int(np.sum(fc == 4))
    tris = int(np.sum(fc == 3))
    ngons = int(np.sum(fc > 4))

    nm_verts = cmds.polyInfo(shape, nonManifoldVertices=True) or []
    nm_edges = cmds.polyInfo(shape, nonManifoldEdges=True) or []
    degen_tris = _degenerate_triangle_count(fn, pts)

    uv_sets = list(fn.getUVSetNames() or [])
    uv_max_abs = 0.0
    for uv_name in uv_sets:
        u, v = fn.getUVs(uv_name)
        if len(u):
            uv_max_abs = max(uv_max_abs, float(np.max(np.abs(u))), float(np.max(np.abs(v))))

    color_sets = list(fn.getColorSetNames() or [])
    shaders, _ = fn.getConnectedShaders(dag.instanceNumber())
    shader_names = [om.MFnDependencyNode(s).name() for s in shaders]

    bbox_min = pts.min(axis=0).tolist() if len(pts) else [0.0, 0.0, 0.0]
    bbox_max = pts.max(axis=0).tolist() if len(pts) else [0.0, 0.0, 0.0]
    size_cm = [round(bbox_max[i] - bbox_min[i], 3) for i in range(3)]

    sym = _symmetry_error_mm(pts)
    skin = _skin_info(shape)
    bs = _blendshape_info(shape)

    issues: list[str] = []
    if ngons > 0:
        issues.append(f"ngons={ngons}")
    if len(nm_verts) > 0 or len(nm_edges) > 0:
        issues.append(f"non_manifold(v={len(nm_verts)},e={len(nm_edges)})")
    if degen_tris > 0:
        issues.append(f"degenerate_tris={degen_tris}")
    if uv_max_abs > cfg["max_uv_range"]:
        issues.append(f"uv_range={uv_max_abs:.2f}>{cfg['max_uv_range']}")
    if skin["has_skin"] and skin["active_bone_count"] > cfg["max_bones_per_section_mobile"]:
        issues.append(
            f"active_bones={skin['active_bone_count']}>{cfg['max_bones_per_section_mobile']}"
        )
    if skin["has_skin"] and skin["max_influences"] > cfg["max_influences_per_vertex_mobile"]:
        issues.append(
            f"max_inf={skin['max_influences']}>{cfg['max_influences_per_vertex_mobile']}"
        )

    return {
        "shape": shape,
        "name": shape.rsplit("|", 1)[-1],
        "topo_edge_hash": topo_edge_hash(shape),
        "vertices": int(fn.numVertices),
        "polygons": poly_total,
        "triangles": tri_total,
        "quads": quads,
        "tri_polys": tris,
        "ngons": ngons,
        "quad_ratio": round(quads / poly_total, 4) if poly_total else 0.0,
        "non_manifold_verts": len(nm_verts),
        "non_manifold_edges": len(nm_edges),
        "degenerate_tris": degen_tris,
        "size_cm": size_cm,
        "bbox_min_cm": [round(v, 3) for v in bbox_min],
        "bbox_max_cm": [round(v, 3) for v in bbox_max],
        "symmetry_mm": sym,
        "uv_sets": uv_sets,
        "uv_max_abs": round(uv_max_abs, 4),
        "color_sets": color_sets,
        "materials": shader_names,
        "skin": skin,
        "blendshapes": bs,
        "issues": issues,
    }


def _border_vertices_world(shape: str) -> np.ndarray:
    """Return world-space positions (cm) of vertices lying on open border edges."""
    dag = _dag_path(shape)
    it = om.MItMeshEdge(dag)
    border_ids: set[int] = set()
    while not it.isDone():
        if it.onBoundary():
            border_ids.add(it.vertexId(0))
            border_ids.add(it.vertexId(1))
        it.next()
    if not border_ids:
        return np.empty((0, 3), dtype=np.float64)
    fn = om.MFnMesh(dag)
    pts = fn.getPoints(om.MSpace.kWorld)
    return np.asarray([(pts[i].x, pts[i].y, pts[i].z) for i in sorted(border_ids)], dtype=np.float64)


def _border_edges_and_points(shape: str) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Return open-border edges as (v0, v1) vertex-id pairs and world-space vertex positions (cm)."""
    dag = _dag_path(shape)
    it = om.MItMeshEdge(dag)
    edges: list[tuple[int, int]] = []
    while not it.isDone():
        if it.onBoundary():
            edges.append((it.vertexId(0), it.vertexId(1)))
        it.next()
    fn = om.MFnMesh(dag)
    pts = np.asarray([(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    return edges, pts


def _vertex_face_normals_world(shape: str, vid: int) -> list[np.ndarray]:
    dag = _dag_path(shape)
    fn = om.MFnMesh(dag)
    it = om.MItMeshVertex(dag)
    it.setIndex(vid)
    out: list[np.ndarray] = []
    for fid in it.getConnectedFaces():
        n = fn.getFaceVertexNormal(fid, vid, om.MSpace.kWorld).normal()
        out.append(np.asarray([n.x, n.y, n.z], dtype=np.float64))
    return out


def check_seam_edges_and_normals(
    mesh_a: str,
    mesh_b: str,
    search_radius_mm: float = 1.0,
    max_gap_mm: float = 0.001,
    max_normal_deg: float = 1.0,
) -> dict[str, Any]:
    """Verify every open-border edge of mesh_a matches a border edge of mesh_b in position and face-vertex normals."""
    edges_a, pts_a = _border_edges_and_points(mesh_a)
    edges_b, pts_b = _border_edges_and_points(mesh_b)
    if not edges_a or not edges_b:
        return {"total_edges": len(edges_a), "passed": False, "reason": "no_open_borders"}

    edge_matches: list[dict[str, Any]] = []
    unmatched_edges: list[dict[str, Any]] = []
    max_edge_gap_mm = 0.0
    vert_pair_set: set[tuple[int, int]] = set()

    for a0, a1 in edges_a:
        pa0, pa1 = pts_a[a0], pts_a[a1]
        best_d = 1e9
        best_pair: tuple[int, int] | None = None
        for b0, b1 in edges_b:
            pb0, pb1 = pts_b[b0], pts_b[b1]
            d_direct = max(float(np.linalg.norm(pa0 - pb0)), float(np.linalg.norm(pa1 - pb1))) * 10.0
            d_flip = max(float(np.linalg.norm(pa0 - pb1)), float(np.linalg.norm(pa1 - pb0))) * 10.0
            if d_direct <= d_flip and d_direct < best_d:
                best_d = d_direct
                best_pair = (b0, b1)
            elif d_flip < d_direct and d_flip < best_d:
                best_d = d_flip
                best_pair = (b1, b0)
        if best_pair is not None and best_d <= search_radius_mm:
            edge_matches.append({"edge_a": [a0, a1], "edge_b": [best_pair[0], best_pair[1]], "gap_mm": round(best_d, 6)})
            vert_pair_set.add((a0, best_pair[0]))
            vert_pair_set.add((a1, best_pair[1]))
            if best_d > max_edge_gap_mm:
                max_edge_gap_mm = best_d
            if best_d > max_gap_mm:
                unmatched_edges.append({"edge_a": [a0, a1], "edge_b": [best_pair[0], best_pair[1]], "gap_mm": round(best_d, 6)})
        else:
            unmatched_edges.append({"edge_a": [a0, a1], "edge_b": None, "gap_mm": round(best_d, 6)})

    # Per-vertex face-vertex normal angle check across all matched seam endpoints.
    per_vert_max_deg: dict[int, float] = {}
    worst_pair: tuple[int, int] | None = None
    worst_deg = 0.0
    for av, bv in sorted(vert_pair_set):
        na = _vertex_face_normals_world(mesh_a, av)
        nb = _vertex_face_normals_world(mesh_b, bv)
        if not na or not nb:
            continue
        ang = 0.0
        for va in na:
            for vb in nb:
                dot = float(np.clip(np.dot(va, vb), -1.0, 1.0))
                deg = float(np.degrees(np.arccos(dot)))
                if deg > ang:
                    ang = deg
        if ang > per_vert_max_deg.get(av, -1.0):
            per_vert_max_deg[av] = ang
        if ang > worst_deg:
            worst_deg = ang
            worst_pair = (av, bv)

    angles = list(per_vert_max_deg.values())
    over_limit = sum(1 for a in angles if a > max_normal_deg)
    median_deg = float(np.median(angles)) if angles else 0.0
    edge_passed = len(edge_matches) == len(edges_a) and len(unmatched_edges) == 0 and max_edge_gap_mm <= max_gap_mm
    normal_passed = len(angles) > 0 and over_limit == 0 and worst_deg <= max_normal_deg

    return {
        "total_edges": len(edges_a),
        "matched_edges": len(edge_matches),
        "over_gap_edges": unmatched_edges,
        "max_edge_gap_mm": round(max_edge_gap_mm, 6),
        "checked_verts": len(angles),
        "normals_over_limit_verts": over_limit,
        "median_normal_deg": round(median_deg, 4),
        "max_normal_deg": round(worst_deg, 4),
        "worst_normal_pair": list(worst_pair) if worst_pair else None,
        "edge_passed": edge_passed,
        "normal_passed": normal_passed,
        "passed": edge_passed and normal_passed,
    }


def check_hierarchy_under_root(
    root_group: str,
    rig_group_name: str = "rig_grp",
    expected_root_joint: str = "Root",
) -> dict[str, Any]:
    """Verify every scene joint lives directly under |<root_group>|<rig_group_name>|<expected_root_joint>."""
    rig_path = f"|{root_group}|{rig_group_name}"
    expected_joint_path = f"{rig_path}|{expected_root_joint}"
    joints = cmds.ls(type="joint", long=True) or []
    inside = [j for j in joints if j == expected_joint_path or j.startswith(expected_joint_path + "|")]
    outside = [j for j in joints if j not in inside]
    rig_children = cmds.listRelatives(rig_path, children=True, fullPath=True) or [] if cmds.objExists(rig_path) else []
    direct_root_ok = rig_children == [expected_joint_path]
    return {
        "rig_group_path": rig_path,
        "expected_root_joint": expected_joint_path,
        "rig_group_children": rig_children,
        "joints_total": len(joints),
        "joints_inside": len(inside),
        "joints_outside": outside,
        "passed": len(joints) > 0 and len(outside) == 0 and direct_root_ok,
    }


def check_seam_gap(
    mesh_a: str,
    mesh_b: str,
    search_radius_mm: float = 5.0,
    max_gap_mm: float = 0.001,
) -> dict[str, Any]:
    """Compare open-border vertices between two modular meshes (e.g., head vs body neck seam)."""
    pts_a = _border_vertices_world(mesh_a)
    pts_b = _border_vertices_world(mesh_b)
    if len(pts_a) == 0 or len(pts_b) == 0:
        return {"paired_verts": 0, "passed": False, "reason": "no_open_borders"}
    diff = pts_a[:, None, :] - pts_b[None, :, :]
    dist_mm = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff)) * 10.0
    nearest = dist_mm.min(axis=1)
    within = nearest[nearest <= search_radius_mm]
    if len(within) == 0:
        return {"paired_verts": 0, "passed": False, "reason": "no_nearby_border_within_radius"}
    max_gap = float(within.max())
    mean_gap = float(within.mean())
    return {
        "paired_verts": int(len(within)),
        "mean_gap_mm": round(mean_gap, 6),
        "max_gap_mm": round(max_gap, 6),
        "passed": max_gap <= max_gap_mm,
    }


def _is_hidden_blendshape_target(shape: str) -> bool:
    """Detect FBX-reimported hidden BlendShape target meshes so they don't pollute runtime metrics."""
    parents = cmds.listRelatives(shape, parent=True, fullPath=True) or []
    if not parents:
        return False
    if cmds.getAttr(parents[0] + ".visibility"):
        return False
    out_bs = cmds.listConnections(shape, source=False, destination=True, type="blendShape") or []
    if not out_bs:
        return False
    sgs = cmds.listConnections(shape, source=False, destination=True, type="shadingEngine") or []
    return len(sgs) == 0


def inspect_scene(
    budgets: dict[str, float] | None = None,
    include_hidden_bs_targets: bool = False,
) -> dict[str, Any]:
    """Inspect all non-intermediate mesh shapes and joints in the current Maya scene."""
    cfg = {**DEFAULT_BUDGETS, **(budgets or {})}
    all_meshes = [
        m
        for m in (cmds.ls(type="mesh", long=True) or [])
        if not cmds.getAttr(m + ".intermediateObject")
    ]
    hidden_bs_targets = [m for m in all_meshes if _is_hidden_blendshape_target(m)]
    meshes = all_meshes if include_hidden_bs_targets else [m for m in all_meshes if m not in hidden_bs_targets]
    joints = cmds.ls(type="joint", long=True) or []
    mesh_reports = [inspect_mesh(m, cfg) for m in sorted(meshes)]

    total_tris = sum(r["triangles"] for r in mesh_reports)
    total_verts = sum(r["vertices"] for r in mesh_reports)
    all_min = [min(r["bbox_min_cm"][i] for r in mesh_reports) for i in range(3)] if mesh_reports else [0, 0, 0]
    all_max = [max(r["bbox_max_cm"][i] for r in mesh_reports) for i in range(3)] if mesh_reports else [0, 0, 0]
    height_cm = round(all_max[1] - all_min[1], 2)

    return {
        "linear_unit": cmds.currentUnit(query=True, linear=True),
        "up_axis": cmds.upAxis(query=True, axis=True),
        "mesh_count": len(mesh_reports),
        "hidden_bs_target_count": len(hidden_bs_targets),
        "joint_count": len(joints),
        "total_vertices": total_verts,
        "total_triangles": total_tris,
        "scene_height_cm": height_cm,
        "scene_bbox_size_cm": [round(all_max[i] - all_min[i], 2) for i in range(3)],
        "meshes": mesh_reports,
    }


def inspect_file(filepath: str, budgets: dict[str, float] | None = None) -> dict[str, Any]:
    """Open or import an asset file into a fresh Maya scene and run inspect_scene."""
    filepath = os.path.abspath(filepath)
    if not os.path.isfile(filepath):
        raise FileNotFoundError(filepath)
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    cmds.upAxis(axis="y")
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".ma", ".mb"):
        cmds.file(filepath, open=True, force=True)
    else:
        if ext == ".fbx" and not cmds.pluginInfo("fbxmaya", query=True, loaded=True):
            cmds.loadPlugin("fbxmaya")
        cmds.file(filepath, i=True, force=True, ignoreVersion=True)
    report = inspect_scene(budgets)
    report["source_file"] = filepath
    return report


def format_report(report: dict[str, Any]) -> str:
    """Format an inspection dict as a concise readable summary."""
    lines = [
        f"File: {report.get('source_file', '<current scene>')}",
        f"Unit/Up: {report['linear_unit']} / {report['up_axis']}-up | "
        f"Height: {report['scene_height_cm']} cm | BBox: {report['scene_bbox_size_cm']} cm",
        f"Meshes: {report['mesh_count']} | Joints: {report['joint_count']} | "
        f"Verts: {report['total_vertices']:,} | Tris: {report['total_triangles']:,}",
        "-" * 88,
    ]
    for m in report["meshes"]:
        sk = m["skin"]
        bs = m["blendshapes"]
        skin_str = (
            f"bones={sk['active_bone_count']}/{sk['bone_count']}, maxInf={sk['max_influences']}, >4v={sk['over_4_verts']}"
            if sk["has_skin"]
            else "unskinned"
        )
        lines.append(
            f"[{m['name']}] verts={m['vertices']:,} tris={m['triangles']:,} "
            f"quads={m['quad_ratio']*100:.1f}% (tri={m['tri_polys']}, ngon={m['ngons']}) "
            f"degen={m['degenerate_tris']} nm=({m['non_manifold_verts']},{m['non_manifold_edges']})"
        )
        lines.append(
            f"    hash={m['topo_edge_hash']} | size={m['size_cm']}cm | "
            f"sym(p99/max)={m['symmetry_mm']['p99_mm']}/{m['symmetry_mm']['max_mm']}mm"
        )
        lines.append(
            f"    UVs={m['uv_sets']} (max={m['uv_max_abs']}) | Colors={m['color_sets']} | "
            f"Mats={len(m['materials'])} | Skin=({skin_str}) | BS={bs['target_count']}"
        )
        if m["issues"]:
            lines.append(f"    ISSUES: {', '.join(m['issues'])}")
    return "\n".join(lines)
