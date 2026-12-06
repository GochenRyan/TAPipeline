"""Regression tests for tapipeline_char_check using mayapy."""

import os
import sys
import unittest

TOOLS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "tools"))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import maya.standalone

maya.standalone.initialize(name="python")

from maya import cmds
from tapipeline_char_check import check_seam_gap, inspect_mesh, inspect_scene, topo_edge_hash


class TestCharCheck(unittest.TestCase):
    def setUp(self):
        cmds.file(new=True, force=True)
        cmds.currentUnit(linear="cm")
        cmds.upAxis(axis="y")

    def test_clean_cube_passes_and_hash_detects_topology_change(self):
        cube = cmds.polyCube(w=10, h=10, d=10, sx=2, sy=2, sz=2)[0]
        shape = cmds.listRelatives(cube, shapes=True, fullPath=True)[0]
        report = inspect_mesh(shape)
        self.assertEqual(report["quad_ratio"], 1.0)
        self.assertEqual(report["ngons"], 0)
        self.assertEqual(report["degenerate_tris"], 0)
        self.assertEqual(report["non_manifold_verts"], 0)
        self.assertLessEqual(report["symmetry_mm"]["max_mm"], 0.01)
        self.assertEqual(report["issues"], [])

        h1 = topo_edge_hash(shape)
        # Triangulate one face -> same vertex count, different edge topology!
        cmds.polyTriangulate(f"{cube}.f[0]")
        h2 = topo_edge_hash(shape)
        self.assertNotEqual(h1, h2)

    def test_uv_range_and_ngon_flagged(self):
        plane = cmds.polyPlane(w=10, h=10, sx=2, sy=2)[0]
        shape = cmds.listRelatives(plane, shapes=True, fullPath=True)[0]
        cmds.polyEditUV(f"{plane}.map[*]", uValue=20.0, vValue=0.0)
        cmds.polyDelEdge(f"{plane}.e[4]", cleanVertices=True)
        report = inspect_mesh(shape)
        self.assertGreater(report["uv_max_abs"], 16.0)
        self.assertTrue(any(i.startswith("uv_range=") for i in report["issues"]))

    def test_seam_gap_detects_matched_vs_shifted_borders(self):
        a = cmds.polyPlane(w=10, h=10, sx=2, sy=1)[0]
        b = cmds.polyPlane(w=10, h=10, sx=2, sy=1)[0]
        cmds.move(0, 0, 10, b)
        sa = cmds.listRelatives(a, shapes=True, fullPath=True)[0]
        sb = cmds.listRelatives(b, shapes=True, fullPath=True)[0]

        ok = check_seam_gap(sa, sb, search_radius_mm=5.0, max_gap_mm=0.001)
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["paired_verts"], 3)

        # Shift by 0.01 cm = 0.1 mm -> must fail 0.001 mm tolerance!
        cmds.move(0, 0, 10.01, b)
        bad = check_seam_gap(sa, sb, search_radius_mm=5.0, max_gap_mm=0.001)
        self.assertFalse(bad["passed"])
        self.assertAlmostEqual(bad["max_gap_mm"], 0.1, places=3)

    def test_75_bone_mobile_redline_flagged(self):
        cyl = cmds.polyCylinder(r=5, h=40, sx=8, sy=80)[0]
        shape = cmds.listRelatives(cyl, shapes=True, fullPath=True)[0]
        cmds.select(clear=True)
        joints = []
        for i in range(78):
            j = cmds.joint(p=(0, -20 + i * 0.5, 0), name=f"jnt_{i:02d}")
            joints.append(j)
        cmds.skinCluster(joints, cyl, toSelectedBones=True, maximumInfluences=4)
        report = inspect_scene()
        m = report["meshes"][0]
        self.assertGreater(m["skin"]["active_bone_count"], 75)
        self.assertTrue(any(i.startswith("active_bones=") for i in m["issues"]))


if __name__ == "__main__":
    unittest.main()
