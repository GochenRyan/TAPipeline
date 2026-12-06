"""Unit & integration tests for reusable tapipeline_char_check, tapipeline_char_ops, and Character menu actions."""

import os
import sys
import tempfile
import unittest

TOOLS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools"))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import maya.standalone

maya.standalone.initialize(name="python")

from maya import cmds
from tapipeline_char_check import (
    check_hierarchy_for_root,
    check_mesh_intersections,
    check_selected_seam_pair,
    check_uv2_and_colorset,
    inspect_selected_meshes,
    resolve_selected_mesh_shapes,
)
from tapipeline_char_ops import (
    export_clean_usd_and_fbx,
    init_three_uv_sets_and_colorset,
    lock_seam_verts_and_normals,
    prune_skin_weights,
)
from tapipeline_char_ops.menu_actions import (
    action_check_hierarchy_under_selected_root,
    action_check_seam_and_normals,
    action_check_triangle_intersections,
    action_check_uv2_and_colorset,
    action_init_three_uv_sets_and_colorset,
    action_inspect_selected_meshes,
    action_lock_seam_verts_and_normals,
    action_prune_skin_weights,
)

FEMALE_V003_MA = r"S:\Github\SourceArt_RA\characters\templates\female_base\female_base_m1_v003.ma"


class TestCharOpsAndMenu(unittest.TestCase):
    def setUp(self):
        cmds.file(new=True, force=True)
        cmds.currentUnit(linear="cm")
        cmds.upAxis(axis="y")

    def test_selection_resolution_and_inspect_selected_meshes(self):
        grp = cmds.group(empty=True, name="test_grp")
        c1 = cmds.polyCube(w=2, h=2, d=2, name="mesh_a")[0]
        c2 = cmds.polyCube(w=2, h=2, d=2, name="mesh_b")[0]
        cmds.parent(c1, c2, grp)
        cmds.select(grp, replace=True)

        shapes = resolve_selected_mesh_shapes()
        self.assertEqual(len(shapes), 2)
        res = action_inspect_selected_meshes()
        self.assertTrue(res["passed"])
        self.assertEqual(res["mesh_count"], 2)
        self.assertEqual(res["failed_count"], 0)

    def test_triangle_intersections_detects_piercing_and_passes_separated(self):
        a = cmds.polyCube(w=4, h=4, d=4, name="box_a")[0]
        b = cmds.polyCube(w=4, h=4, d=4, name="box_b")[0]
        # Overlapping boxes -> must report intersections & select offending faces
        cmds.move(1.5, 0.5, 0.5, b)
        cmds.select([a, b], replace=True)
        hit = action_check_triangle_intersections()
        self.assertFalse(hit["passed"])
        self.assertGreater(hit["total_intersections"], 0)
        self.assertGreater(len(hit["problem_components"]), 0)

        # Separated boxes -> 0 intersections
        cmds.move(10.0, 0.0, 0.0, b)
        cmds.select([a, b], replace=True)
        clean = check_mesh_intersections()
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["total_intersections"], 0)

    def test_init_and_check_three_uv_sets_and_colorset_with_seam_continuity(self):
        p1 = cmds.polyPlane(w=10, h=10, sx=2, sy=2, name="part_l")[0]
        p2 = cmds.polyPlane(w=10, h=10, sx=2, sy=2, name="part_r")[0]
        cmds.move(-5.0, 80.0, 0.0, p1)
        cmds.move(5.0, 80.0, 0.0, p2)
        cmds.select([p1, p2], replace=True)

        # Before init -> must fail UV2/colorSet check
        before = check_uv2_and_colorset()
        self.assertFalse(before["passed"])

        # After init -> 3 UV sets + colorSet_npr + 0.000000 cross-seam UV2 diff!
        init_res = action_init_three_uv_sets_and_colorset()
        self.assertTrue(init_res["passed"])
        cmds.select([p1, p2], replace=True)
        after = action_check_uv2_and_colorset()
        self.assertTrue(after["passed"], f"UV2 check failed: {after}")
        self.assertEqual(len(after["uv2_seam_continuity"]), 1)
        seam_entry = next(iter(after["uv2_seam_continuity"].values()))
        self.assertEqual(seam_entry["max_uv2_diff"], 0.0)

    def test_lock_seam_and_check_seam_pair_actions(self):
        ref = cmds.polyPlane(w=4, h=4, sx=2, sy=2, name="ref_part")[0]
        garment = cmds.polyPlane(w=4, h=4, sx=2, sy=2, name="garment_part")[0]
        cmds.move(4.02, 0.0, 0.0, garment)  # 0.2 mm gap
        cmds.select([garment, ref], replace=True)
        lock_res = action_lock_seam_verts_and_normals()
        self.assertEqual(lock_res["snapped_pairs"], 3)

        cmds.select([garment, ref], replace=True)
        chk = action_check_seam_and_normals()
        self.assertTrue(chk["passed"], f"Seam check failed: {chk}")
        self.assertEqual(chk["max_edge_gap_mm"], 0.0)
        self.assertLessEqual(chk["max_normal_deg"], 0.01)

    def test_prune_skin_weights_caps_top4_and_removes_tiny_weights(self):
        mesh = cmds.polyCube(w=2, h=2, d=2, name="skinned_box")[0]
        cmds.select(clear=True)
        jnts = [cmds.joint(name=f"j_{i}", p=(0, i, 0)) for i in range(6)]
        sc = cmds.skinCluster(jnts, mesh, toSelectedBones=True, maximumInfluences=6, obeyMaxInfluences=False)[0]
        # Force 6 influences including tiny 0.0004 weight on vtx[0]
        cmds.skinPercent(
            sc,
            f"{mesh}.vtx[0]",
            transformValue=[(jnts[0], 0.50), (jnts[1], 0.25), (jnts[2], 0.15), (jnts[3], 0.0992), (jnts[4], 0.0004), (jnts[5], 0.0004)],
        )
        cmds.select(mesh, replace=True)
        res = action_prune_skin_weights()
        self.assertTrue(res["passed"])
        self.assertEqual(res["meshes"][0]["max_influences_after"], 4)
        vals = cmds.skinPercent(sc, f"{mesh}.vtx[0]", query=True, value=True)
        nz = [v for v in vals if v > 1e-6]
        self.assertLessEqual(len(nz), 4)
        self.assertTrue(all(v >= 1e-3 for v in nz))
        self.assertAlmostEqual(sum(nz), 1.0, places=5)

    def test_check_hierarchy_for_selected_root_flags_bad_scale(self):
        root_grp = cmds.group(empty=True, name="char_test")
        rig_grp = cmds.group(empty=True, name="rig_grp", parent=root_grp)
        cmds.select(clear=True)
        j0 = cmds.joint(name="root", p=(0, 0, 0))
        cmds.parent(j0, rig_grp)
        cmds.select(root_grp, replace=True)
        ok_res = action_check_hierarchy_under_selected_root()
        self.assertTrue(ok_res["passed"])

        cmds.setAttr(f"{root_grp}|rig_grp|root.scale", 1.5, 1.5, 1.5)
        cmds.select(root_grp, replace=True)
        bad_res = check_hierarchy_for_root()
        self.assertFalse(bad_res["passed"])
        self.assertEqual(len(bad_res["non_unit_scale_joints"]), 1)

    @unittest.skipUnless(os.path.isfile(FEMALE_V003_MA), "female_base_m1_v003.ma not available")
    def test_non_destructive_clean_usd_fbx_export_restores_scene(self):
        cmds.file(FEMALE_V003_MA, open=True, force=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            res = export_clean_usd_and_fbx(tmpdir, "export_test_v003", root_group_name="female_base_m1")
            self.assertTrue(res["passed"])
            self.assertIn("proxy_normals_grp", res["stripped_groups"])
            self.assertEqual(res["decoupled_bs_links"], 57)
            self.assertTrue(os.path.isfile(res["output_usd"]))
            self.assertTrue(os.path.isfile(res["output_fbx"]))

            # Active Maya scene must be restored identically!
            self.assertTrue(cmds.objExists("|female_base_m1|proxy_normals_grp|head_egg_normal_proxy"))
            cmds.setAttr("bs_female_face.Fcl_MTH_A", 1.0)
            self.assertAlmostEqual(cmds.getAttr("bs_face_shadow_proxy.Fcl_MTH_A"), 1.0, places=5)
            cmds.setAttr("bs_female_face.Fcl_MTH_A", 0.0)

            # Exported USD must omit proxy_normals_grp and carry tapipeline contracts
            from pxr import Usd, UsdGeom

            st = Usd.Stage.Open(res["output_usd"])
            self.assertFalse(st.GetPrimAtPath("/female_base_m1/proxy_normals_grp").IsValid())
            fsp = st.GetPrimAtPath("/female_base_m1/geo_grp/face_shadow_proxy_geo")
            self.assertEqual(UsdGeom.Imageable(fsp).GetPurposeAttr().Get(), "guide")
            self.assertEqual(fsp.GetAttribute("tapipeline:bsSyncMode").Get(), "by_canonical_channel_name")

    def test_bootstrap_menu_exports_character_callbacks(self):
        # Verify menu module imports cleanly and exposes all 9 Character menu callback handlers
        from tapipeline_bootstrap import menu

        for fn_name in (
            "_char_inspect_selected",
            "_char_check_seam_pair",
            "_char_check_intersections",
            "_char_check_uv2_colorset",
            "_char_check_hierarchy",
            "_char_lock_seam",
            "_char_init_uv_colorset",
            "_char_prune_weights",
            "_char_export_clean",
        ):
            self.assertTrue(callable(getattr(menu, fn_name, None)), f"Missing menu callback {fn_name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
