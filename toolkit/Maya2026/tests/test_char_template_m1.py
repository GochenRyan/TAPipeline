"""Unit & regression tests for tapipeline_char_template (run with Maya 2026 mayapy)."""

import json
import os
import sys
import unittest

TOOLS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools"))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import maya.standalone

maya.standalone.initialize(name="python")

from maya import cmds
from tapipeline_char_check import (
    check_hierarchy_under_root,
    check_seam_edges_and_normals,
    check_seam_gap,
    inspect_file,
    inspect_scene,
)
from tapipeline_char_template import lock_seam_vertices_and_normals, strip_residual_blendshape_meshes

FEMALE_BASE_DIR = r"S:\Github\SourceArt_RA\characters\templates\female_base"
FEMALE_BASE_MA = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v001.ma")
FEMALE_BASE_FBX = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v001.fbx")
FEMALE_BASE_USD = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v001.usd")
FEMALE_BASE_MANIFEST = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v001.manifest.json")

FEMALE_MODULAR_MA = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v002.ma")
FEMALE_MODULAR_FBX = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v002.fbx")
FEMALE_MODULAR_USD = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v002.usd")

FEMALE_FREEZE_MA = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v003.ma")
FEMALE_FREEZE_FBX = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v003.fbx")
FEMALE_FREEZE_USD = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v003.usd")
FEMALE_FREEZE_MANIFEST = os.path.join(FEMALE_BASE_DIR, "female_base_m1_v003.manifest.json")


class TestCharTemplateM1(unittest.TestCase):
    def setUp(self):
        cmds.file(new=True, force=True)
        cmds.currentUnit(linear="cm")
        cmds.upAxis(axis="y")

    def test_lock_seam_vertices_closes_small_gap_and_matches_normals(self):
        a = cmds.polyPlane(w=2, h=2, sx=2, sy=2, name="part_a")[0]
        b = cmds.polyPlane(w=2, h=2, sx=2, sy=2, name="part_b")[0]
        cmds.move(2.02, 0, 0, b)
        res = lock_seam_vertices_and_normals(b, a, search_radius_mm=0.5)
        self.assertEqual(res["snapped_pairs"], 3)
        self.assertAlmostEqual(res["max_move_mm"], 0.2, places=3)
        gap = check_seam_gap(b + "Shape", a + "Shape", search_radius_mm=0.5, max_gap_mm=0.001)
        self.assertTrue(gap["passed"])
        self.assertEqual(gap["max_gap_mm"], 0.0)

    def test_strip_residual_blendshape_meshes_preserves_deform(self):
        base = cmds.polyCube(w=2, h=2, d=2, name="Face")[0]
        tgt = cmds.duplicate(base, name="Fcl_EYE_Close")[0]
        cmds.move(0, 1.5, 0, f"{tgt}.vtx[0:3]", relative=True)
        cmds.blendShape(tgt, base, name="raw_bs")
        res = strip_residual_blendshape_meshes(base, prefix="Fcl_", rename_bs_to="bs_female_face")
        self.assertEqual(res["deleted_count"], 1)
        self.assertEqual(res["bs_node"], "bs_female_face")
        self.assertEqual(res["max_diff_mm"], 0.0)
        self.assertFalse(cmds.objExists(tgt))
        cmds.setAttr("bs_female_face.Fcl_EYE_Close", 1.0)
        y_top = cmds.xform(f"{base}.vtx[2]", q=True, ws=True, t=True)[1]
        self.assertGreater(y_top, 2.0)

    @unittest.skipUnless(os.path.isfile(FEMALE_BASE_MA), "female_base_m1_v001.ma not generated yet")
    def test_female_base_ma_contract(self):
        rep = inspect_file(FEMALE_BASE_MA)
        self.assertEqual(rep["mesh_count"], 3)
        self.assertEqual(rep["joint_count"], 59)
        by_name = {m["name"]: m for m in rep["meshes"]}
        for name in ("geo_female_bodyShape", "geo_female_faceShape", "geo_female_scalpShape"):
            self.assertIn(name, by_name)
        for m in rep["meshes"]:
            self.assertEqual(m["issues"], [], f"Issues on {m['name']}: {m['issues']}")
            self.assertEqual(m["non_manifold_verts"], 0)
            self.assertEqual(m["non_manifold_edges"], 0)
            self.assertEqual(m["degenerate_tris"], 0)
            self.assertLessEqual(m["skin"]["active_bone_count"], 75)
            self.assertLessEqual(m["skin"]["max_influences"], 4)
            self.assertEqual(m["skin"]["over_4_verts"], 0)
        self.assertEqual(by_name["geo_female_faceShape"]["blendshapes"]["target_count"], 57)

        # Gate 1: Hierarchy must live directly at |female_base_m1|rig_grp|Root
        hier = check_hierarchy_under_root("female_base_m1", "rig_grp", "Root")
        self.assertTrue(hier["passed"], f"Hierarchy failed: {hier}")
        self.assertEqual(hier["joints_inside"], 59)

        # Gate 2: All 88 boundary edges AND per-face-vertex seam normals must pass (<0.001mm, <=1.0 deg)
        en = check_seam_edges_and_normals(
            by_name["geo_female_bodyShape"]["shape"],
            by_name["geo_female_faceShape"]["shape"],
            search_radius_mm=1.0,
            max_gap_mm=0.001,
            max_normal_deg=1.0,
        )
        self.assertTrue(en["passed"], f"MA seam edge/normal failed: {en}")
        self.assertEqual(en["matched_edges"], 88)
        self.assertEqual(en["normals_over_limit_verts"], 0)
        self.assertLessEqual(en["max_normal_deg"], 0.01)

        # Gate 3: Manifest explicitly maps all 88 boundary edges
        with open(FEMALE_BASE_MANIFEST, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(len(manifest["seam_lock"]["seam_edges"]), 88)

    @unittest.skipUnless(os.path.isfile(FEMALE_BASE_USD), "female_base_m1_v001.usd not generated yet")
    def test_female_base_usd_roundtrip_preserves_hierarchy_edges_and_normals(self):
        cmds.file(new=True, force=True)
        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.mayaUSDImport(file=FEMALE_BASE_USD)
        rep = inspect_scene()
        self.assertEqual(rep["mesh_count"], 3)
        self.assertEqual(rep["joint_count"], 59)
        hier = check_hierarchy_under_root("female_base_m1", "rig_grp", "Root")
        self.assertTrue(hier["passed"], f"USD hierarchy failed: {hier}")
        by_name = {m["name"]: m for m in rep["meshes"]}
        en = check_seam_edges_and_normals(
            by_name["geo_female_bodyShape"]["shape"],
            by_name["geo_female_faceShape"]["shape"],
            search_radius_mm=1.0,
            max_gap_mm=0.001,
            max_normal_deg=1.0,
        )
        self.assertTrue(en["passed"], f"USD seam edge/normal failed: {en}")
        self.assertEqual(en["matched_edges"], 88)
        self.assertEqual(en["normals_over_limit_verts"], 0)

    @unittest.skipUnless(os.path.isfile(FEMALE_BASE_FBX), "female_base_m1_v001.fbx not generated yet")
    def test_female_base_fbx_contract(self):
        rep = inspect_file(FEMALE_BASE_FBX)
        self.assertEqual(rep["mesh_count"], 3)
        self.assertEqual(rep["joint_count"], 59)
        hier = check_hierarchy_under_root("female_base_m1", "rig_grp", "Root")
        self.assertTrue(hier["passed"], f"FBX hierarchy failed: {hier}")
        by_name = {m["name"]: m for m in rep["meshes"]}
        self.assertEqual(by_name["geo_female_faceShape"]["blendshapes"]["target_count"], 57)
        for m in rep["meshes"]:
            self.assertEqual(m["issues"], [], f"FBX issues on {m['name']}: {m['issues']}")
        # Edge-level position gap check on FBX (Note: Maya's fbxmaya drops LayerElementNormal on skinned import;
        # stored FBX LayerElementNormal is independently verified in Blender 5.2 and preserved in OpenUSD).
        en = check_seam_edges_and_normals(
            by_name["geo_female_bodyShape"]["shape"],
            by_name["geo_female_faceShape"]["shape"],
            search_radius_mm=1.0,
            max_gap_mm=0.001,
            max_normal_deg=1.0,
        )
        self.assertTrue(en["edge_passed"], f"FBX seam edges failed: {en}")
        self.assertEqual(en["matched_edges"], 88)

    @unittest.skipUnless(os.path.isfile(FEMALE_MODULAR_MA), "female_base_m1_v002.ma not generated yet")
    def test_female_base_v002_modular_ma_contract(self):
        from tapipeline_char_template.m1_modular import (
            _verify_all_modular_seams,
            _verify_animated_modular_seams,
            _verify_forearm_twist_smoothness,
        )

        rep = inspect_file(FEMALE_MODULAR_MA)
        self.assertEqual(rep["mesh_count"], 7)
        self.assertEqual(rep["joint_count"], 77)
        self.assertEqual(rep["total_triangles"], 20846)
        hier = check_hierarchy_under_root("female_base_m1", "rig_grp", "root")
        self.assertTrue(hier["passed"], f"v002 MA hierarchy failed: {hier}")
        self.assertEqual(hier["joints_inside"], 77)
        for m in rep["meshes"]:
            self.assertEqual(m["issues"], [], f"v002 issues on {m['name']}: {m['issues']}")
            self.assertEqual(m["non_manifold_verts"], 0)
            self.assertEqual(m["non_manifold_edges"], 0)
            self.assertEqual(m["degenerate_tris"], 0)
            self.assertLessEqual(m["skin"]["bone_count"], 75)
            self.assertLessEqual(m["skin"]["active_bone_count"], 75)
            self.assertLessEqual(m["skin"]["max_influences"], 4)
            self.assertEqual(m["skin"]["over_4_verts"], 0)

        rest = _verify_all_modular_seams("|female_base_m1|geo_grp", check_normals=True)
        self.assertTrue(rest["all_passed"], f"v002 MA rest seams failed: {rest}")
        twist = _verify_forearm_twist_smoothness("|female_base_m1|geo_grp")
        self.assertTrue(twist["passed"], f"v002 forearm twist smoothness failed: {twist}")
        anim = _verify_animated_modular_seams("|female_base_m1|geo_grp")
        self.assertTrue(anim["all_passed"], f"v002 MA animated seams failed: {anim}")

        # Blueprint §2.2: head has ONLY ears & mouth slots, head top strictly empty!
        self.assertFalse(cmds.objExists("slot_head_top"))
        for slot in ("slot_ear_l", "slot_ear_r", "slot_mouth", "slot_back", "slot_waist_l", "slot_waist_r", "slot_hand_l", "slot_hand_r"):
            self.assertTrue(cmds.objExists(slot), f"Missing slot joint {slot}")
        for twist_j in (
            "upperarm_twist_01_l", "upperarm_twist_01_r",
            "lowerarm_twist_01_l", "lowerarm_twist_02_l", "lowerarm_twist_03_l",
            "lowerarm_twist_01_r", "lowerarm_twist_02_r", "lowerarm_twist_03_r",
            "thigh_twist_01_l", "thigh_twist_01_r",
        ):
            self.assertTrue(cmds.objExists(twist_j), f"Missing twist bone {twist_j}")

    @unittest.skipUnless(os.path.isfile(FEMALE_MODULAR_USD), "female_base_m1_v002.usd not generated yet")
    def test_female_base_v002_modular_usd_roundtrip(self):
        from tapipeline_char_template.m1_modular import _verify_all_modular_seams

        cmds.file(new=True, force=True)
        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.mayaUSDImport(file=FEMALE_MODULAR_USD)
        rep = inspect_scene()
        self.assertEqual(rep["mesh_count"], 7)
        self.assertEqual(rep["joint_count"], 77)
        self.assertEqual(rep["total_triangles"], 20846)
        hier = check_hierarchy_under_root("female_base_m1", "rig_grp", "root")
        self.assertTrue(hier["passed"], f"v002 USD hierarchy failed: {hier}")
        by_name = {m["name"]: m for m in rep["meshes"]}
        # USD skips 1 zero-delta identity target (Fcl_EYE_Natural) -> 56 targets
        self.assertEqual(by_name["geo_female_faceShape"]["blendshapes"]["target_count"], 56)
        rest = _verify_all_modular_seams("|female_base_m1|geo_grp", check_normals=True)
        self.assertTrue(rest["all_passed"], f"v002 USD rest seams/normals failed: {rest}")

    @unittest.skipUnless(os.path.isfile(FEMALE_MODULAR_FBX), "female_base_m1_v002.fbx not generated yet")
    def test_female_base_v002_modular_fbx_contract_and_weight_parity(self):
        from tapipeline_char_template.m1_modular import (
            _get_primary_shape,
            _read_skin_weights_dict,
            _verify_all_modular_seams,
        )

        parts = [
            "geo_female_face", "geo_female_scalp", "geo_female_head_cap",
            "geo_female_top", "geo_female_bottom", "geo_female_hands", "geo_female_feet",
        ]
        # Capture MA baseline weights
        inspect_file(FEMALE_MODULAR_MA)
        ma_w = {p: _read_skin_weights_dict(_get_primary_shape(f"|female_base_m1|geo_grp|{p}")) for p in parts}

        rep = inspect_file(FEMALE_MODULAR_FBX)
        self.assertEqual(rep["mesh_count"], 7)
        self.assertEqual(rep["joint_count"], 77)
        self.assertEqual(rep["total_triangles"], 20846)
        hier = check_hierarchy_under_root("female_base_m1", "rig_grp", "root")
        self.assertTrue(hier["passed"], f"v002 FBX hierarchy failed: {hier}")
        rest = _verify_all_modular_seams("|female_base_m1|geo_grp", check_normals=False)
        self.assertTrue(rest["all_passed"], f"v002 FBX edge seams failed: {rest}")

        # Exact MA vs FBX per-vertex skin weight parity (0 vertices > 1e-5!)
        for p in parts:
            m_infs, mw = ma_w[p]
            f_infs, fw = _read_skin_weights_dict(_get_primary_shape(f"|female_base_m1|geo_grp|{p}"))
            m_idx = {n: i for i, n in enumerate(m_infs)}
            f_idx = {n: i for i, n in enumerate(f_infs)}
            for name in set(m_infs) | set(f_infs):
                a = mw[:, m_idx[name]] if name in m_idx else 0.0
                b = fw[:, f_idx[name]] if name in f_idx else 0.0
                max_d = float(abs(a - b).max()) if hasattr(a - b, "max") else abs(a - b)
                self.assertLessEqual(max_d, 1e-5, f"MA vs FBX weight drift on {p} joint {name}: {max_d}")

    @unittest.skipUnless(os.path.isfile(FEMALE_FREEZE_MA), "female_base_m1_v003.ma not generated yet")
    def test_female_base_v003_freeze_ma_contract(self):
        from tapipeline_char_template.m1_modular import (
            _verify_all_modular_seams,
            _verify_animated_modular_seams,
            _verify_forearm_twist_smoothness,
        )
        from tapipeline_char_template.m1_npr_guides import (
            _verify_colorset_npr_contract,
            _verify_uv2_seam_continuity,
        )

        rep = inspect_file(FEMALE_FREEZE_MA)
        # 7 modular parts + 1 face_shadow_proxy_geo + 3 Guide Meshes + 1 head_egg_normal_proxy = 12
        self.assertEqual(rep["mesh_count"], 12)
        self.assertEqual(rep["joint_count"], 77)
        hier = check_hierarchy_under_root("female_base_m1", "rig_grp", "root")
        self.assertTrue(hier["passed"], f"v003 MA hierarchy failed: {hier}")
        self.assertTrue(cmds.objExists("|female_base_m1|proxy_normals_grp|head_egg_normal_proxy"))
        self.assertTrue(cmds.objExists("|female_base_m1|geo_grp|face_shadow_proxy_geo"))

        for m in rep["meshes"]:
            self.assertEqual(m["issues"], [], f"v003 MA issues on {m['name']}: {m['issues']}")
            self.assertEqual(m["non_manifold_verts"], 0)
            self.assertEqual(m["non_manifold_edges"], 0)
            self.assertEqual(m["degenerate_tris"], 0)
            if m["name"] != "head_egg_normal_proxyShape":
                self.assertEqual(m["uv_sets"], ["map1", "uvSet_line", "uvSet_semantic"])
                self.assertIn("colorSet_npr", m["color_sets"])
                self.assertLessEqual(m["skin"]["active_bone_count"], 75)
                self.assertLessEqual(m["skin"]["max_influences"], 4)
                self.assertEqual(m["skin"]["over_4_verts"], 0)

        by_name = {m["name"]: m for m in rep["meshes"]}
        self.assertEqual(by_name["geo_female_faceShape"]["blendshapes"]["target_count"], 57)
        self.assertEqual(by_name["face_shadow_proxy_geoShape"]["blendshapes"]["target_count"], 57)
        self.assertEqual(by_name["face_shadow_proxy_geoShape"]["vertices"], 2266)

        # Verify live BS sync on face_shadow_proxy_geo when driving bs_female_face
        cmds.setAttr("bs_female_face.Fcl_MTH_A", 1.0)
        self.assertAlmostEqual(cmds.getAttr("bs_face_shadow_proxy.Fcl_MTH_A"), 1.0, places=5)
        cmds.setAttr("bs_female_face.Fcl_MTH_A", 0.0)

        # Verify all v003 + v002 gates
        self.assertTrue(_verify_uv2_seam_continuity("|female_base_m1|geo_grp")["all_passed"])
        self.assertTrue(_verify_colorset_npr_contract("|female_base_m1|geo_grp")["passed"])
        self.assertTrue(_verify_all_modular_seams("|female_base_m1|geo_grp", check_normals=True)["all_passed"])
        self.assertTrue(_verify_forearm_twist_smoothness("|female_base_m1|geo_grp")["passed"])
        self.assertTrue(_verify_animated_modular_seams("|female_base_m1|geo_grp")["all_passed"])

        # Verify shadow proxy render flags, unified BS sync enum & rig_grp Twist custom attr
        self.assertEqual(cmds.getAttr("|female_base_m1|geo_grp|face_shadow_proxy_geo|face_shadow_proxy_geoShape.primaryVisibility"), 0)
        self.assertEqual(cmds.getAttr("|female_base_m1|geo_grp|face_shadow_proxy_geo|face_shadow_proxy_geoShape.castsShadows"), 1)
        self.assertEqual(cmds.getAttr("|female_base_m1|geo_grp|face_shadow_proxy_geo|face_shadow_proxy_geoShape.receiveShadows"), 0)
        self.assertEqual(
            cmds.getAttr("|female_base_m1|geo_grp|face_shadow_proxy_geo.tapipeline_bs_sync_mode"),
            "by_canonical_channel_name",
        )
        ma_twist_json = json.loads(cmds.getAttr("|female_base_m1|rig_grp.tapipeline_twist_drivers_json"))
        self.assertEqual(len(ma_twist_json), 2)

        with open(FEMALE_FREEZE_MANIFEST, "r", encoding="utf-8") as f:
            man = json.load(f)
        self.assertTrue(man["guide_meshes_d4"]["passed"])
        self.assertEqual(man["guide_meshes_d4"]["monotonic_violations_l1_l2"], 0)
        self.assertEqual(man["guide_meshes_d4"]["monotonic_violations_l2_l3"], 0)
        # Hard 0-intersection gate across all 12 Guide/Body pairs (checkres/003 #1)
        self.assertEqual(man["guide_meshes_d4"]["total_triangle_intersections"], 0)
        self.assertEqual(man["d9_egg_and_shadow_proxy"]["face_shadow_proxy"]["near_coincident_verts_le_001mm"], 0)
        self.assertGreater(man["d9_egg_and_shadow_proxy"]["face_shadow_proxy"]["nose_flatten_mm"], 10.0)
        self.assertLessEqual(man["d9_egg_and_shadow_proxy"]["projected_vs_egg_max_deg"], 0.01)

    @unittest.skipUnless(os.path.isfile(FEMALE_FREEZE_USD), "female_base_m1_v003.usd not generated yet")
    def test_female_base_v003_usd_roundtrip(self):
        from tapipeline_char_template.m1_modular import _verify_all_modular_seams

        cmds.file(new=True, force=True)
        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        from pxr import Usd, UsdGeom, UsdSkel

        # Verify OpenUSD native purpose='guide', tapipeline:* contracts, and unified canonical BS channel names
        stage = Usd.Stage.Open(FEMALE_FREEZE_USD)
        fsp_prim = stage.GetPrimAtPath("/female_base_m1/geo_grp/face_shadow_proxy_geo")
        face_prim = stage.GetPrimAtPath("/female_base_m1/geo_grp/geo_female_face")
        rig_prim = stage.GetPrimAtPath("/female_base_m1/rig_grp")
        self.assertEqual(UsdGeom.Imageable(fsp_prim).GetPurposeAttr().Get(), "guide")
        self.assertTrue(fsp_prim.GetAttribute("tapipeline:castsShadowsOnly").Get())
        self.assertFalse(fsp_prim.GetAttribute("tapipeline:primaryVisibility").Get())
        self.assertEqual(fsp_prim.GetAttribute("tapipeline:bsDriverMesh").Get(), "geo_female_face")
        self.assertEqual(fsp_prim.GetAttribute("tapipeline:bsSyncMode").Get(), "by_canonical_channel_name")
        self.assertTrue(bool(rig_prim.GetAttribute("tapipeline:twistDriversJson").Get()))

        face_bs_tokens = set(UsdSkel.BindingAPI(face_prim).GetBlendShapesAttr().Get() or [])
        fsp_bs_tokens = set(UsdSkel.BindingAPI(fsp_prim).GetBlendShapesAttr().Get() or [])
        self.assertIn("Fcl_MTH_A", face_bs_tokens)
        self.assertIn("Fcl_MTH_A", fsp_bs_tokens)
        self.assertTrue(fsp_bs_tokens.issubset(face_bs_tokens))
        for gname in ("guide_layer_1_tight", "guide_layer_2_main", "guide_layer_3_outer"):
            gp = stage.GetPrimAtPath(f"/female_base_m1/guide_grp/{gname}")
            self.assertEqual(UsdGeom.Imageable(gp).GetPurposeAttr().Get(), "guide")

        cmds.mayaUSDImport(file=FEMALE_FREEZE_USD)
        rep = inspect_scene()
        # proxy_normals_grp must be stripped on runtime export -> 11 meshes
        self.assertEqual(rep["mesh_count"], 11)
        self.assertFalse(bool(cmds.ls("*head_egg_normal_proxy*")))
        self.assertEqual(rep["joint_count"], 77)
        by_name = {m["name"]: m for m in rep["meshes"]}
        self.assertEqual(by_name["face_shadow_proxy_geoShape"]["vertices"], 2266)
        self.assertEqual(by_name["geo_female_faceShape"]["blendshapes"]["target_count"], 56)
        self.assertEqual(by_name["face_shadow_proxy_geoShape"]["blendshapes"]["target_count"], 47)
        for m in rep["meshes"]:
            self.assertEqual(m["uv_sets"], ["map1", "uvSet_line", "uvSet_semantic"])
            self.assertIn("colorSet_npr", m["color_sets"])
        rest = _verify_all_modular_seams("|female_base_m1|geo_grp", check_normals=True)
        self.assertTrue(rest["all_passed"], f"v003 USD seams/normals failed: {rest}")

    @unittest.skipUnless(os.path.isfile(FEMALE_FREEZE_FBX), "female_base_m1_v003.fbx not generated yet")
    def test_female_base_v003_fbx_contract_and_weight_parity(self):
        from tapipeline_char_template.m1_modular import (
            _get_primary_shape,
            _read_skin_weights_dict,
            _verify_all_modular_seams,
        )

        skinned_parts = [
            "geo_female_face", "face_shadow_proxy_geo", "geo_female_scalp", "geo_female_head_cap",
            "geo_female_top", "geo_female_bottom", "geo_female_hands", "geo_female_feet",
            "guide_layer_1_tight", "guide_layer_2_main", "guide_layer_3_outer",
        ]
        inspect_file(FEMALE_FREEZE_MA)
        ma_w = {p: _read_skin_weights_dict(_get_primary_shape(cmds.ls(f"*|{p}", long=True)[0])) for p in skinned_parts}

        rep = inspect_file(FEMALE_FREEZE_FBX)
        self.assertEqual(rep["mesh_count"], 11)
        self.assertFalse(bool(cmds.ls("*head_egg_normal_proxy*")))
        self.assertEqual(rep["joint_count"], 77)
        # Verify FBX carries identical unified BS sync enum & rig_grp Twist JSON custom attribute
        self.assertEqual(
            cmds.getAttr("|female_base_m1|geo_grp|face_shadow_proxy_geo.tapipeline_bs_sync_mode"),
            "by_canonical_channel_name",
        )
        fbx_twist_json = json.loads(cmds.getAttr("|female_base_m1|rig_grp.tapipeline_twist_drivers_json"))
        self.assertEqual(len(fbx_twist_json), 2)
        for m in rep["meshes"]:
            self.assertEqual(m["uv_sets"], ["map1", "uvSet_line", "uvSet_semantic"])
            self.assertIn("colorSet_npr", m["color_sets"])
        rest = _verify_all_modular_seams("|female_base_m1|geo_grp", check_normals=False)
        self.assertTrue(rest["all_passed"], f"v003 FBX edge seams failed: {rest}")

        for p in skinned_parts:
            m_infs, mw = ma_w[p]
            f_infs, fw = _read_skin_weights_dict(_get_primary_shape(cmds.ls(f"*|{p}", long=True)[0]))
            m_idx = {n: i for i, n in enumerate(m_infs)}
            f_idx = {n: i for i, n in enumerate(f_infs)}
            for name in set(m_infs) | set(f_infs):
                a = mw[:, m_idx[name]] if name in m_idx else 0.0
                b = fw[:, f_idx[name]] if name in f_idx else 0.0
                max_d = float(abs(a - b).max()) if hasattr(a - b, "max") else abs(a - b)
                self.assertLessEqual(max_d, 1e-5, f"v003 MA vs FBX weight drift on {p} joint {name}: {max_d}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
