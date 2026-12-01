"""Run with Maya 2026 mayapy. All test scenes and preferences are temporary."""

from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

kit = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(kit / "tools"), str(kit / "python/3.11")]
temp = tempfile.TemporaryDirectory(prefix="tapipeline-lod-", ignore_cleanup_errors=True)
os.environ["MAYA_APP_DIR"] = temp.name

import maya.standalone
from maya import cmds
from maya.api import OpenMaya as om
import numpy as np

from tapipeline_lod import scene
from tapipeline_lod.geometry import SourceMesh, dag


class LevelLODTests(unittest.TestCase):
    def setUp(self):
        cmds.file(new=True, force=True)
        self.root = "|" + cmds.createNode("transform", name="Level")
        mesh = cmds.polyPlane(name="Floor", sx=12, sy=12, constructionHistory=False)[0]
        cmds.parent(mesh, self.root)
        self.source = self.root + "|Floor"

    def test_build_rebuild_and_round_trip(self):
        cmds.polyUVSet(self.source, copy=True, uvSet="map1", newUVSet="Lightmap")
        shader = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="testSG")
        cmds.sets(self.source + ".f[0:71]", edit=True, forceElement=shader)
        settings = [(0.5, 0.01), (0.25, 0.02)]
        scene.generate(self.root, settings)
        output = "|LOD1|Level_LOD1|Floor_LOD1"
        actual = scene.triangle_count(output)
        self.assertGreater(actual, 0)
        self.assertLess(actual, scene.triangle_count(self.source))
        cmds.setAttr(self.source + ".rotatePivotX", 1.25)
        cmds.setAttr(self.source + ".rotateY", 35)
        np.testing.assert_allclose(cmds.xform(output, q=True, ws=True, matrix=True),
                                   cmds.xform(self.source, q=True, ws=True, matrix=True))
        scene.show(self.root, 2)
        self.assertFalse(cmds.getAttr(next(scene.sources(self.source)) + ".lodVisibility"))
        with patch.object(SourceMesh, "write", side_effect=RuntimeError("interrupted build")):
            with self.assertRaisesRegex(RuntimeError, "interrupted build"):
                scene.generate(self.root, settings[:1])
        self.assertTrue(cmds.getAttr("|LOD2.visibility"))
        self.assertFalse(cmds.ls("taLODBuild*"))
        scene.generate(self.root, settings[:1])
        cmds.undo()
        self.assertEqual(list(scene.levels()), [1, 2])
        cmds.redo()
        self.assertEqual(list(scene.levels()), [1])
        self.assertTrue(cmds.getAttr(next(scene.sources(self.source)) + ".lodVisibility"))

        path = str(Path(temp.name) / "round-trip.ma")
        cmds.file(rename=path)
        cmds.file(save=True, type="mayaAscii", force=True)
        cmds.file(path, open=True, force=True)
        self.assertEqual(actual, scene.triangle_count(output))
        result = om.MFnMesh(dag(cmds.listRelatives(output, shapes=True, fullPath=True)[0]))
        self.assertEqual(set(result.getUVSetNames()), {"map1", "Lightmap"})
        self.assertEqual(len(result.getConnectedShaders(0)[0]), 2)
        self.assertTrue(all(n == 3 for n in result.getAssignedUVs("Lightmap")[0]))

    def test_incremental_branches_and_output_selection(self):
        rock = "|" + cmds.polyCube(name="Rock", ch=False)[0]
        settings = [(0.5, 0.01), (0.25, 0.02)]
        scene.generate([self.source, rock], settings)
        rock_output = "|LOD1|Rock_LOD1"
        rock_id = cmds.ls(rock_output, uuid=True)
        floor_output = "|LOD1|Level_LOD1|Floor_LOD1"
        self.assertTrue(cmds.objExists(floor_output))
        cmds.polyPlane(name="Landing", ch=False)
        cmds.parent("|Landing", self.root)
        scene.generate([self.source, self.root, "|LOD1", floor_output], settings)
        self.assertTrue(cmds.objExists("|LOD2|Level_LOD2|Landing_LOD2"))
        self.assertEqual(cmds.ls(rock_output, uuid=True), rock_id)
        landing_id = cmds.ls("|LOD2|Level_LOD2|Landing_LOD2", uuid=True)
        cmds.rename(self.source, "Stairs")
        scene.generate([self.root + "|Stairs"], settings[:1])
        self.assertTrue(cmds.objExists("|LOD1|Level_LOD1|Stairs_LOD1"))
        self.assertFalse(cmds.objExists(floor_output))
        self.assertFalse(cmds.objExists("|LOD2|Level_LOD2|Floor_LOD2"))
        self.assertEqual(cmds.ls("|LOD2|Level_LOD2|Landing_LOD2", uuid=True), landing_id)
        self.assertEqual(scene.normalize([self.root, self.root + "|Stairs", "|LOD2"]), [self.root])
        with self.assertRaises(ValueError):
            scene.generate(["|LOD2"], settings)
        self.assertEqual(cmds.ls(rock_output, uuid=True), rock_id)

    def test_collision_and_legacy_tree(self):
        settings = [(0.5, 0.01)]
        cmds.createNode("transform", name="LOD1")
        with self.assertRaisesRegex(ValueError, "not a generated"):
            scene.generate(self.root, settings)
        self.assertTrue(cmds.objExists("|LOD1"))
        cmds.rename("|LOD1", "UserGeometry")
        legacy = cmds.createNode("transform", name="LOD1", parent=self.root)
        cmds.addAttr(legacy, longName="taLODSourceRoot", attributeType="message")
        cmds.connectAttr(self.root + ".message", legacy + ".taLODSourceRoot")
        cmds.parent(cmds.polyCube(name="OldMesh", ch=False)[0], legacy)
        scene.generate(self.root, settings)
        self.assertFalse(cmds.objExists(self.root + "|LOD1"))
        self.assertTrue(cmds.objExists("|LOD1|Level_LOD1|Floor_LOD1"))
        self.assertFalse(cmds.ls("OldMesh_LOD1"))

    def test_seam_collapse_keeps_face_attributes_aligned(self):
        mesh = SourceMesh(next(scene.sources(self.root)))
        triangle = mesh.indices[0]
        # Two render vertices share a Maya point after a seam collapse.
        duplicate = len(mesh.vertices)
        mesh.vertices = np.vstack((mesh.vertices, mesh.vertices[triangle[0]]))
        indices = np.array([triangle[0], duplicate, triangle[1], *triangle], dtype=np.uint32)
        with patch.object(mesh, "reduce", return_value=(indices, np.zeros(2, dtype=int))):
            shape = mesh.write(self.root, "SeamResult", 0.5, 0.01)
        result = om.MFnMesh(dag(shape))
        self.assertEqual(result.numPolygons, 1)
        self.assertEqual(list(result.getAssignedUVs()[0]), [3])


if __name__ == "__main__":
    maya.standalone.initialize()
    try:
        unittest.main()
    finally:
        maya.standalone.uninitialize()
        temp.cleanup()
