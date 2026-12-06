"""Lightweight character asset contract inspector & selection QA checks for Maya 2026."""

from .checks import (
    check_hierarchy_for_root,
    check_mesh_intersections,
    check_selected_seam_pair,
    check_uv2_and_colorset,
    find_mesh_pair_intersections,
    inspect_selected_meshes,
    resolve_selected_mesh_shapes,
)
from .inspector import (
    DEFAULT_BUDGETS,
    check_hierarchy_under_root,
    check_seam_edges_and_normals,
    check_seam_gap,
    format_report,
    inspect_file,
    inspect_mesh,
    inspect_scene,
    topo_edge_hash,
)

__all__ = [
    "DEFAULT_BUDGETS",
    "check_hierarchy_for_root",
    "check_hierarchy_under_root",
    "check_mesh_intersections",
    "check_seam_edges_and_normals",
    "check_seam_gap",
    "check_selected_seam_pair",
    "check_uv2_and_colorset",
    "find_mesh_pair_intersections",
    "format_report",
    "inspect_file",
    "inspect_mesh",
    "inspect_scene",
    "inspect_selected_meshes",
    "resolve_selected_mesh_shapes",
    "topo_edge_hash",
]
