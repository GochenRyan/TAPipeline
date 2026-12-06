from maya import cmds, mel

from . import logger

MENU_NAME = "TAPipelineMenu"
MENU_LABEL = "TAPipeline"


def _main_window() -> str:
    return mel.eval("$tmp = $gMainWindow")


def remove() -> None:
    if cmds.menu(MENU_NAME, exists=True):
        cmds.deleteUI(MENU_NAME, menu=True)


def create() -> str:
    log = logger.get_logger()
    remove()

    menu = cmds.menu(
        MENU_NAME,
        label=MENU_LABEL,
        parent=_main_window(),
        tearOff=True,
    )

    geometry = cmds.menuItem(label="Geometry", subMenu=True, tearOff=True, parent=menu)
    cmds.menuItem(label="Level LOD...", parent=geometry, command=_level_lod)

    character = cmds.menuItem(label="Character", subMenu=True, tearOff=True, parent=menu)

    char_check = cmds.menuItem(label="Check (Selected)", subMenu=True, tearOff=True, parent=character)
    cmds.menuItem(
        label="Inspect Selected Meshes",
        parent=char_check,
        command=_char_inspect_selected,
    )
    cmds.menuItem(
        label="Check Seam & Normals (Select 2 Meshes)",
        parent=char_check,
        command=_char_check_seam_pair,
    )
    cmds.menuItem(
        label="Check Triangle Intersections (Selected)",
        parent=char_check,
        command=_char_check_intersections,
    )
    cmds.menuItem(
        label="Check UV2 & colorSet_npr (Selected)",
        parent=char_check,
        command=_char_check_uv2_colorset,
    )
    cmds.menuItem(
        label="Check Hierarchy Under Selected Root",
        parent=char_check,
        command=_char_check_hierarchy,
    )

    char_fix = cmds.menuItem(label="Fix / Setup (Selected)", subMenu=True, tearOff=True, parent=character)
    cmds.menuItem(
        label="Lock Seam Verts & Normals (2 Selected)",
        parent=char_fix,
        command=_char_lock_seam,
    )
    cmds.menuItem(
        label="Init 3 UV Sets & colorSet_npr",
        parent=char_fix,
        command=_char_init_uv_colorset,
    )
    cmds.menuItem(
        label="Prune Skin Weights (>=1e-3, Top-4)",
        parent=char_fix,
        command=_char_prune_weights,
    )

    char_export = cmds.menuItem(label="Export", subMenu=True, tearOff=True, parent=character)
    cmds.menuItem(
        label="Export Clean USD & FBX (with Contracts)...",
        parent=char_export,
        command=_char_export_clean,
    )

    cmds.menuItem(label="Project Settings...", parent=menu, command=_project_settings)
    cmds.menuItem(divider=True, parent=menu)
    cmds.menuItem(
        label="About TAPipeline...",
        parent=menu,
        command=lambda *_: cmds.confirmDialog(
            title="TAPipeline",
            message="TAPipeline for Maya 2026\nBootstrap loaded.",
            button=["OK"],
        ),
    )
    cmds.menuItem(divider=True, parent=menu)
    cmds.menuItem(
        label="Reload Bootstrap",
        parent=menu,
        command=lambda *_: _reload(),
    )

    log.info("Top menu '%s' created", MENU_LABEL)
    return menu


def _reload() -> None:
    import importlib
    from . import bootstrap as _bootstrap

    importlib.reload(_bootstrap)
    _bootstrap.run()


def _level_lod(*_):
    from tapipeline_lod.panel import open_panel
    open_panel()


def _project_settings(*_):
    from tapipeline_lod.project import open_settings
    open_settings()


def _char_inspect_selected(*_):
    from tapipeline_char_ops.menu_actions import action_inspect_selected_meshes
    action_inspect_selected_meshes()


def _char_check_seam_pair(*_):
    from tapipeline_char_ops.menu_actions import action_check_seam_and_normals
    action_check_seam_and_normals()


def _char_check_intersections(*_):
    from tapipeline_char_ops.menu_actions import action_check_triangle_intersections
    action_check_triangle_intersections()


def _char_check_uv2_colorset(*_):
    from tapipeline_char_ops.menu_actions import action_check_uv2_and_colorset
    action_check_uv2_and_colorset()


def _char_check_hierarchy(*_):
    from tapipeline_char_ops.menu_actions import action_check_hierarchy_under_selected_root
    action_check_hierarchy_under_selected_root()


def _char_lock_seam(*_):
    from tapipeline_char_ops.menu_actions import action_lock_seam_verts_and_normals
    action_lock_seam_verts_and_normals()


def _char_init_uv_colorset(*_):
    from tapipeline_char_ops.menu_actions import action_init_three_uv_sets_and_colorset
    action_init_three_uv_sets_and_colorset()


def _char_prune_weights(*_):
    from tapipeline_char_ops.menu_actions import action_prune_skin_weights
    action_prune_skin_weights()


def _char_export_clean(*_):
    from tapipeline_char_ops.menu_actions import action_export_clean_usd_and_fbx
    action_export_clean_usd_and_fbx()
