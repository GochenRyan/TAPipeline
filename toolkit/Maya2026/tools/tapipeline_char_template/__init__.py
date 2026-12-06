"""M1 base-character template cleaner and seam-locking tools for Maya 2026."""

from .m1_cleaner import (
    clean_vroid_base,
    lock_seam_vertices_and_normals,
    strip_residual_blendshape_meshes,
)
from .m1_modular import (
    DEFAULT_MODULAR_CUTS,
    VROID_TO_STD_JOINTS,
    build_modular_v002,
    standardize_skeleton_and_add_twist_slots,
)
from .m1_npr_guides import (
    DEFAULT_GUIDE_LAYERS,
    apply_d9_egg_normals_and_shadow_proxy,
    apply_three_uv_sets_and_colorset,
    build_guide_meshes_d4,
    build_npr_guides_v003,
)

__all__ = [
    "DEFAULT_GUIDE_LAYERS",
    "DEFAULT_MODULAR_CUTS",
    "VROID_TO_STD_JOINTS",
    "apply_d9_egg_normals_and_shadow_proxy",
    "apply_three_uv_sets_and_colorset",
    "build_guide_meshes_d4",
    "build_modular_v002",
    "build_npr_guides_v003",
    "clean_vroid_base",
    "lock_seam_vertices_and_normals",
    "standardize_skeleton_and_add_twist_slots",
    "strip_residual_blendshape_meshes",
]
