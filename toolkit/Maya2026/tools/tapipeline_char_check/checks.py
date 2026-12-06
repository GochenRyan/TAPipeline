"""Reusable selection-aware character QA checks for Maya 2026.

Shared by:
  - TAPipeline > Character > Check (Selected) Maya menu
  - M1–M7 headless mayapy CI and template builders
  - Future Maya MCP tools
"""

from __future__ import annotations

from typing import Any

import numpy as np
from maya import cmds
from maya.api import OpenMaya as om
from maya.api import OpenMayaAnim as oma

from .inspector import (
    DEFAULT_BUDGETS,
    _dag_path,
    check_hierarchy_under_root,
    check_seam_edges_and_normals,
    inspect_mesh,
)


def resolve_selected_mesh_shapes(nodes: list[str] | None = None) -> list[str]:
    """Resolve transforms, groups (recursively), or mesh shapes into unique non-intermediate shape paths."""
    raw = list(nodes) if nodes is not None else (cmds.ls(selection=True, long=True) or [])
    shapes: list[str] = []
    seen: set[str] = set()

    for node in raw:
        if not cmds.objExists(node):
            continue
        full = cmds.ls(node, long=True)[0]
        ntype = cmds.nodeType(full)
        cand_shapes: list[str] = []
        if ntype == "mesh":
            cand_shapes = [full]
        else:
            direct = cmds.listRelatives(full, shapes=True, fullPath=True, type="mesh") or []
            if direct:
                cand_shapes = direct
            else:
                cand_shapes = cmds.listRelatives(full, allDescendents=True, fullPath=True, type="mesh") or []
        for sh in cand_shapes:
            if cmds.getAttr(sh + ".intermediateObject"):
                continue
            if sh not in seen:
                seen.add(sh)
                shapes.append(sh)
    return shapes


def _over_4_influence_components(shape: str) -> list[str]:
    """Return Maya vertex component strings for vertices exceeding 4 skin influences."""
    history = cmds.listHistory(shape, pruneDagObjects=True) or []
    clusters = cmds.ls(history, type="skinCluster") or []
    if not clusters:
        return []
    sel = om.MSelectionList()
    sel.add(clusters[0])
    skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
    dag = _dag_path(shape)
    comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    weights, num_inf = skin_fn.getWeights(dag, comp)
    if num_inf == 0:
        return []
    w = np.asarray(weights, dtype=np.float64).reshape(-1, num_inf)
    bad_vids = np.where(np.sum(w > 1e-5, axis=1) > 4)[0]
    parent = (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
    return [f"{parent}.vtx[{int(v)}]" for v in bad_vids]


def inspect_selected_meshes(
    nodes: list[str] | None = None,
    budgets: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Inspect selected meshes (or descendants of selected groups) and collect offending viewport components."""
    shapes = resolve_selected_mesh_shapes(nodes)
    reports: list[dict[str, Any]] = []
    bad_components: list[str] = []

    for sh in shapes:
        rep = inspect_mesh(sh, budgets=budgets)
        reports.append(rep)
        if rep["non_manifold_verts"] > 0:
            bad_components.extend(cmds.polyInfo(sh, nonManifoldVertices=True) or [])
        if rep["non_manifold_edges"] > 0:
            bad_components.extend(cmds.polyInfo(sh, nonManifoldEdges=True) or [])
        if rep["skin"].get("over_4_verts", 0) > 0:
            bad_components.extend(_over_4_influence_components(sh))

    failed = [r for r in reports if r["issues"]]
    return {
        "mesh_count": len(reports),
        "failed_count": len(failed),
        "total_vertices": sum(r["vertices"] for r in reports),
        "total_triangles": sum(r["triangles"] for r in reports),
        "meshes": reports,
        "problem_components": bad_components,
        "passed": len(reports) > 0 and len(failed) == 0,
    }


def _seg_tri_pierce_batch(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-7,
) -> np.ndarray:
    """Vectorized Möller-Trumbore check: True where open segment (p0, p1) strictly pierces triangle (v0, v1, v2)."""
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) >= eps
    safe_a = np.where(valid, a, 1.0)
    f = 1.0 / safe_a
    s = p0 - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u > eps) & (u < 1.0 - eps)
    q = np.cross(s, e1)
    v = f * np.einsum("ij,ij->i", d, q)
    valid &= (v > eps) & (u + v < 1.0 - eps)
    t = f * np.einsum("ij,ij->i", e2, q)
    valid &= (t > eps) & (t < 1.0 - eps)
    return valid


def find_mesh_pair_intersections(
    pts_a: np.ndarray,
    tris_a: np.ndarray,
    pts_b: np.ndarray,
    tris_b: np.ndarray,
    same_mesh: bool = False,
    cell_cm: float = 4.0,
) -> list[tuple[int, int]]:
    """Exact triangle-triangle interior piercing detector (spatial hash AABB broadphase + vectorized Möller-Trumbore)."""
    if len(tris_a) == 0 or len(tris_b) == 0:
        return []
    a0, a1, a2 = pts_a[tris_a[:, 0]], pts_a[tris_a[:, 1]], pts_a[tris_a[:, 2]]
    min_a = np.minimum(np.minimum(a0, a1), a2)
    max_a = np.maximum(np.maximum(a0, a1), a2)

    if same_mesh:
        b0, b1, b2 = a0, a1, a2
        min_b, max_b = min_a, max_a
    else:
        b0, b1, b2 = pts_b[tris_b[:, 0]], pts_b[tris_b[:, 1]], pts_b[tris_b[:, 2]]
        min_b = np.minimum(np.minimum(b0, b1), b2)
        max_b = np.maximum(np.maximum(b0, b1), b2)

    grid: dict[tuple[int, int, int], list[int]] = {}
    cmin_b = np.floor(min_b / cell_cm).astype(np.int32)
    cmax_b = np.floor(max_b / cell_cm).astype(np.int32)
    for fb in range(len(tris_b)):
        x0, y0, z0 = int(cmin_b[fb, 0]), int(cmin_b[fb, 1]), int(cmin_b[fb, 2])
        x1, y1, z1 = int(cmax_b[fb, 0]), int(cmax_b[fb, 1]), int(cmax_b[fb, 2])
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for gz in range(z0, z1 + 1):
                    grid.setdefault((gx, gy, gz), []).append(fb)

    cand_a: list[int] = []
    cand_b: list[int] = []
    seen: set[tuple[int, int]] = set()
    cmin_a = np.floor(min_a / cell_cm).astype(np.int32)
    cmax_a = np.floor(max_a / cell_cm).astype(np.int32)
    for fa in range(len(tris_a)):
        x0, y0, z0 = int(cmin_a[fa, 0]), int(cmin_a[fa, 1]), int(cmin_a[fa, 2])
        x1, y1, z1 = int(cmax_a[fa, 0]), int(cmax_a[fa, 1]), int(cmax_a[fa, 2])
        local_bs: set[int] = set()
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for gz in range(z0, z1 + 1):
                    lst = grid.get((gx, gy, gz))
                    if lst:
                        local_bs.update(lst)
        if not local_bs:
            continue
        ma_min = min_a[fa]
        ma_max = max_a[fa]
        ta = tris_a[fa]
        for fb in local_bs:
            if same_mesh:
                if fa >= fb:
                    continue
                tb = tris_b[fb]
                if (
                    ta[0] == tb[0] or ta[0] == tb[1] or ta[0] == tb[2]
                    or ta[1] == tb[0] or ta[1] == tb[1] or ta[1] == tb[2]
                    or ta[2] == tb[0] or ta[2] == tb[1] or ta[2] == tb[2]
                ):
                    continue
            if (
                ma_max[0] < min_b[fb, 0] or ma_min[0] > max_b[fb, 0]
                or ma_max[1] < min_b[fb, 1] or ma_min[1] > max_b[fb, 1]
                or ma_max[2] < min_b[fb, 2] or ma_min[2] > max_b[fb, 2]
            ):
                continue
            pair = (fa, fb)
            if pair not in seen:
                seen.add(pair)
                cand_a.append(fa)
                cand_b.append(fb)

    if not cand_a:
        return []

    ia = np.asarray(cand_a, dtype=np.int32)
    ib = np.asarray(cand_b, dtype=np.int32)
    pa0, pa1, pa2 = a0[ia], a1[ia], a2[ia]
    pb0, pb1, pb2 = b0[ib], b1[ib], b2[ib]

    hit = (
        _seg_tri_pierce_batch(pa0, pa1, pb0, pb1, pb2)
        | _seg_tri_pierce_batch(pa1, pa2, pb0, pb1, pb2)
        | _seg_tri_pierce_batch(pa2, pa0, pb0, pb1, pb2)
        | _seg_tri_pierce_batch(pb0, pb1, pa0, pa1, pa2)
        | _seg_tri_pierce_batch(pb1, pb2, pa0, pa1, pa2)
        | _seg_tri_pierce_batch(pb2, pb0, pa0, pa1, pa2)
    )
    hit_idx = np.where(hit)[0]
    return [(int(ia[k]), int(ib[k])) for k in hit_idx]


def _extract_world_tris_and_poly_map(shape: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (world_pts_cm, tri_vertex_indices, tri_to_polygon_id)."""
    fn = om.MFnMesh(_dag_path(shape))
    pts = np.asarray([(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
    tri_counts, tri_verts = fn.getTriangles()
    tris = np.asarray(tri_verts, dtype=np.int32).reshape(-1, 3)
    tri_to_poly = np.repeat(np.arange(len(tri_counts), dtype=np.int32), np.asarray(tri_counts, dtype=np.int32))
    return pts, tris, tri_to_poly


def check_mesh_intersections(
    nodes: list[str] | None = None,
    check_self: bool = True,
    check_pairs: bool = True,
) -> dict[str, Any]:
    """Check selected meshes for self-intersections and pairwise triangle piercing."""
    shapes = resolve_selected_mesh_shapes(nodes)
    cached = {sh: _extract_world_tris_and_poly_map(sh) for sh in shapes}
    short_names = {sh: (cmds.listRelatives(sh, parent=True, fullPath=False) or [sh])[0] for sh in shapes}
    parents = {sh: (cmds.listRelatives(sh, parent=True, fullPath=True) or [sh])[0] for sh in shapes}

    pair_results: dict[str, dict[str, Any]] = {}
    bad_faces_by_shape: dict[str, set[int]] = {sh: set() for sh in shapes}
    total_hits = 0

    if check_self:
        for sh in shapes:
            pts, tris, t2p = cached[sh]
            hits = find_mesh_pair_intersections(pts, tris, pts, tris, same_mesh=True)
            key = f"{short_names[sh]} (self)"
            pair_results[key] = {"hit_pairs": len(hits), "sample_tri_pairs": hits[:5]}
            total_hits += len(hits)
            for fa, fb in hits:
                bad_faces_by_shape[sh].add(int(t2p[fa]))
                bad_faces_by_shape[sh].add(int(t2p[fb]))

    if check_pairs and len(shapes) >= 2:
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                sha, shb = shapes[i], shapes[j]
                pa, ta, t2pa = cached[sha]
                pb, tb, t2pb = cached[shb]
                hits = find_mesh_pair_intersections(pa, ta, pb, tb, same_mesh=False)
                key = f"{short_names[sha]} <-> {short_names[shb]}"
                pair_results[key] = {"hit_pairs": len(hits), "sample_tri_pairs": hits[:5]}
                total_hits += len(hits)
                for fa, fb in hits:
                    bad_faces_by_shape[sha].add(int(t2pa[fa]))
                    bad_faces_by_shape[shb].add(int(t2pb[fb]))

    problem_components: list[str] = []
    for sh, fids in bad_faces_by_shape.items():
        for fid in sorted(fids):
            problem_components.append(f"{parents[sh]}.f[{fid}]")

    return {
        "mesh_count": len(shapes),
        "total_intersections": total_hits,
        "pairs": pair_results,
        "problem_components": problem_components,
        "passed": len(shapes) > 0 and total_hits == 0,
    }


def check_uv2_and_colorset(
    nodes: list[str] | None = None,
    required_uvs: tuple[str, ...] = ("map1", "uvSet_line", "uvSet_semantic"),
    required_colorset: str = "colorSet_npr",
    max_uv_range: float = DEFAULT_BUDGETS["max_uv_range"],
    max_uv2_seam_diff: float = 1e-4,
) -> dict[str, Any]:
    """Verify Blueprint §2.3 3-UV-set contract, UV range <=16, colorSet_npr, and cross-seam UV2 continuity."""
    shapes = resolve_selected_mesh_shapes(nodes)
    per_mesh: list[dict[str, Any]] = []
    all_ok = len(shapes) > 0

    for sh in shapes:
        fn = om.MFnMesh(_dag_path(sh))
        uv_sets = list(fn.getUVSetNames() or [])
        cs_sets = list(fn.getColorSetNames() or [])
        missing_uvs = [u for u in required_uvs if u not in uv_sets]
        has_cs = required_colorset in cs_sets
        uv_max_abs = 0.0
        for u_name in uv_sets:
            u, v = fn.getUVs(u_name)
            if len(u):
                uv_max_abs = max(uv_max_abs, float(np.max(np.abs(u))), float(np.max(np.abs(v))))
        issues: list[str] = []
        if missing_uvs:
            issues.append(f"missing_uvs={missing_uvs}")
        if uv_max_abs > max_uv_range:
            issues.append(f"uv_range={uv_max_abs:.2f}>{max_uv_range}")
        if not has_cs:
            issues.append(f"missing_colorset={required_colorset}")
        if issues:
            all_ok = False
        per_mesh.append(
            {
                "shape": sh,
                "name": (cmds.listRelatives(sh, parent=True, fullPath=False) or [sh])[0],
                "uv_sets": uv_sets,
                "uv_max_abs": round(uv_max_abs, 4),
                "color_sets": cs_sets,
                "issues": issues,
                "passed": len(issues) == 0,
            }
        )

    # If multiple selected meshes carry uvSet_semantic, check boundary seam continuity between touching pairs
    seam_checks: dict[str, Any] = {}
    uv2_shapes = [sh for sh, m in zip(shapes, per_mesh) if "uvSet_semantic" in m["uv_sets"]]
    if len(uv2_shapes) >= 2:
        border_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for sh in uv2_shapes:
            dag = _dag_path(sh)
            fn = om.MFnMesh(dag)
            pts = np.asarray([(p.x, p.y, p.z) for p in fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)
            u, v = fn.getUVs("uvSet_semantic")
            if len(u) != len(pts):
                # Map vertex -> first face-vertex UV in uvSet_semantic
                uv_v = np.zeros((len(pts), 2), dtype=np.float64)
                it_p = om.MItMeshPolygon(dag)
                while not it_p.isDone():
                    vs = it_p.getVertices()
                    for lv, vid in enumerate(vs):
                        uid = it_p.getUVIndex(lv, "uvSet_semantic")
                        uv_v[vid] = (u[uid], v[uid])
                    it_p.next()
            else:
                uv_v = np.column_stack([u, v])
            bset: set[int] = set()
            it_e = om.MItMeshEdge(dag)
            while not it_e.isDone():
                if it_e.onBoundary():
                    bset.add(it_e.vertexId(0))
                    bset.add(it_e.vertexId(1))
                it_e.next()
            bl = sorted(bset)
            border_cache[sh] = (pts[bl], uv_v[bl])

        for i in range(len(uv2_shapes)):
            for j in range(i + 1, len(uv2_shapes)):
                sha, shb = uv2_shapes[i], uv2_shapes[j]
                pa, uva = border_cache[sha]
                pb, uvb = border_cache[shb]
                if len(pa) == 0 or len(pb) == 0:
                    continue
                d_mm = np.sqrt(np.einsum("ijk,ijk->ij", pa[:, None, :] - pb[None, :, :], pa[:, None, :] - pb[None, :, :])) * 10.0
                max_duv = 0.0
                matched = 0
                for r in range(len(pa)):
                    c = int(np.argmin(d_mm[r]))
                    if d_mm[r, c] < 0.5:
                        max_duv = max(max_duv, float(np.linalg.norm(uva[r] - uvb[c])))
                        matched += 1
                if matched > 0:
                    ok = max_duv <= max_uv2_seam_diff
                    if not ok:
                        all_ok = False
                    na = (cmds.listRelatives(sha, parent=True, fullPath=False) or [sha])[0]
                    nb = (cmds.listRelatives(shb, parent=True, fullPath=False) or [shb])[0]
                    seam_checks[f"{na} <-> {nb}"] = {
                        "matched_verts": matched,
                        "max_uv2_diff": round(max_duv, 8),
                        "passed": ok,
                    }

    return {
        "mesh_count": len(shapes),
        "meshes": per_mesh,
        "uv2_seam_continuity": seam_checks,
        "passed": all_ok,
    }


def check_hierarchy_for_root(
    root_node: str | None = None,
    rig_group_name: str = "rig_grp",
    expected_root_joint: str | None = None,
) -> dict[str, Any]:
    """Validate skeleton hierarchy & uniform (1,1,1) joint scale under selected (or specified) character root."""
    if root_node is None:
        sel = cmds.ls(selection=True, long=True) or []
        if not sel:
            return {"passed": False, "error": "Select a top-level character root group first."}
        root_node = sel[0]
    root_short = root_node.strip("|").split("|")[0]
    rig_path = f"|{root_short}|{rig_group_name}"

    if expected_root_joint is None:
        children = cmds.listRelatives(rig_path, children=True, type="joint") or [] if cmds.objExists(rig_path) else []
        if "root" in children:
            expected_root_joint = "root"
        elif "Root" in children:
            expected_root_joint = "Root"
        else:
            expected_root_joint = children[0] if children else "root"

    hier = check_hierarchy_under_root(root_short, rig_group_name=rig_group_name, expected_root_joint=expected_root_joint)

    # Also check every joint has Scale == (1, 1, 1)
    all_joints = cmds.ls(type="joint", long=True) or []
    non_unit_scale: list[str] = []
    for j in all_joints:
        s = cmds.getAttr(f"{j}.scale")[0]
        if any(abs(v - 1.0) > 1e-4 for v in s):
            non_unit_scale.append(j)

    hier["non_unit_scale_joints"] = non_unit_scale
    hier["passed"] = bool(hier["passed"] and len(non_unit_scale) == 0)
    return hier


def check_selected_seam_pair(
    nodes: list[str] | None = None,
    search_radius_mm: float = 1.0,
    max_gap_mm: float = 0.001,
    max_normal_deg: float = 1.0,
) -> dict[str, Any]:
    """Check shared-interface boundary edge gap & per-face-vertex normal angle between 2 selected meshes.

    Only edges lying within search_radius_mm of the partner mesh are treated as part of the shared seam interface,
    so modular parts with other unrelated open borders (e.g. top+bottom sharing waist while top also has neck/wrists)
    evaluate accurately without false positives.
    """
    shapes = resolve_selected_mesh_shapes(nodes)
    if len(shapes) != 2:
        return {
            "passed": False,
            "error": f"Expected exactly 2 meshes selected, got {len(shapes)}.",
        }
    res = check_seam_edges_and_normals(
        shapes[0],
        shapes[1],
        search_radius_mm=search_radius_mm,
        max_gap_mm=max_gap_mm,
        max_normal_deg=max_normal_deg,
    )
    parent_a = (cmds.listRelatives(shapes[0], parent=True, fullPath=True) or [shapes[0]])[0]
    # Filter over-gap edges strictly to edges inside the shared interface search radius (ignore unrelated far borders)
    interface_over_gap = [e for e in res.get("over_gap_edges", []) if e.get("gap_mm", 1e9) <= search_radius_mm]
    problem_components: list[str] = []
    for e in interface_over_gap:
        v0, v1 = e["edge_a"]
        problem_components.extend([f"{parent_a}.vtx[{v0}]", f"{parent_a}.vtx[{v1}]"])

    interface_passed = (
        res.get("matched_edges", 0) > 0
        and len(interface_over_gap) == 0
        and res.get("max_edge_gap_mm", 999.0) <= max_gap_mm
        and bool(res.get("normal_passed"))
    )
    res["interface_over_gap_edges"] = interface_over_gap
    res["passed"] = interface_passed
    res["mesh_a"] = parent_a.rsplit("|", 1)[-1]
    res["mesh_b"] = (cmds.listRelatives(shapes[1], parent=True, fullPath=False) or [shapes[1]])[0]
    res["problem_components"] = sorted(set(problem_components))
    return res
