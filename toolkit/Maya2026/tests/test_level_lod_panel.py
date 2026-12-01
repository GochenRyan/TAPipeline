"""Run with Maya 2026 mayapy to exercise the preview controls in a temporary scene."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

kit = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(kit / "tools"), str(kit / "python/3.11")]

from maya import cmds, standalone
from PySide6 import QtCore, QtTest, QtWidgets
from tapipeline_lod import panel, scene


class PreviewTests(unittest.TestCase):
    def test_reopen_recovers_last_build_across_scene_load(self):
        cmds.file(new=True, force=True)
        assembly = cmds.createNode("transform", name="Assembly")
        left, right = [cmds.polyCube(name=name, ch=False)[0] for name in ("Left", "Right")]
        cmds.parent(left, right, assembly)
        recipe = [(0.6, 0.015), (0.3, 0.035)]
        scene.generate(assembly, recipe)
        scene.generate("|Assembly|Left", recipe)
        scene.show(assembly, 2)
        cmds.rename("|Assembly|Left", "Landing")
        with tempfile.TemporaryDirectory() as directory:
            filename = str(Path(directory) / "reopen.ma")
            cmds.file(rename=filename)
            cmds.file(save=True, type="mayaAscii", force=True)
            cmds.file(filename, open=True, force=True)
            cmds.select("|LOD2")
            before = cmds.file(query=True, modified=True)
            ui = panel.LevelLOD(None)
            self.addCleanup(ui.close)
            self.assertEqual(ui.roots(), ["|Assembly|Landing"])
            self.assertEqual(ui.table.topLevelItemCount(), 3)
            self.assertEqual(ui.preview.currentIndex(), 2)
            self.assertEqual(ui.table.currentItem().text(0), "LOD2")
            self.assertEqual(ui.table.topLevelItem(0).text(2), "12")
            self.assertEqual(ui.read_settings(), recipe)
            self.assertEqual(cmds.ls(selection=True, long=True), ["|LOD2"])
            self.assertEqual(cmds.file(query=True, modified=True), before)
            cmds.file(new=True, force=True)
            ui.reset_scene()
            self.assertEqual(ui.roots(), [])
            self.assertEqual(ui.table.topLevelItemCount(), 0)

    def test_reopen_existing_partial_build_without_scope_metadata(self):
        cmds.file(new=True, force=True)
        assembly = cmds.createNode("transform", name="Assembly")
        left, right = [cmds.polyCube(name=name, ch=False)[0] for name in ("Left", "Right")]
        cmds.parent(left, right, assembly)
        scene.generate("|Assembly|Left", [(0.5, 0.01)])
        cmds.deleteAttr("|LOD1." + scene.LAST_ROOTS)
        cmds.select(clear=True)
        self.assertEqual(scene.restore_roots(), ["|Assembly|Left"])
        scene.generate("|Assembly|Right", [(0.5, 0.01)])
        cmds.deleteAttr("|LOD1." + scene.LAST_ROOTS)
        self.assertEqual(scene.restore_roots(), ["|Assembly"])

    def test_rows_and_tabs_drive_the_same_preview(self):
        cmds.file(new=True, force=True)
        source = cmds.polySphere(name="Rock", ch=False)[0]
        ui = panel.LevelLOD(None)
        self.addCleanup(ui.close)
        cmds.select(source)
        ui.use_selection()
        ui.build()
        ui.show()
        QtWidgets.QApplication.processEvents()
        self.assertEqual(ui.table.topLevelItemCount(), 3, ui.status.text())
        source_shape = next(scene.sources(source))

        def check(index):
            self.assertEqual(ui.preview.currentIndex(), index)
            self.assertEqual(ui.table.indexOfTopLevelItem(ui.table.currentItem()), index)
            for level, group in scene.levels().items():
                self.assertEqual(bool(cmds.getAttr(group + ".visibility")), level == index)
            self.assertEqual(bool(cmds.getAttr(source_shape + ".lodVisibility")), index == 0)

        for index in (1, 2, 0):
            item = ui.table.topLevelItem(index)
            center = ui.table.visualItemRect(item).center()
            center.setX(ui.table.columnViewportPosition(index) + 5)
            QtTest.QTest.mouseClick(ui.table.viewport(), QtCore.Qt.LeftButton, pos=center)
            check(index)
        for index in (2, 1, 0):
            QtTest.QTest.mouseClick(ui.preview, QtCore.Qt.LeftButton, pos=ui.preview.tabRect(index).center())
            check(index)
        ui.refresh()
        check(0)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prefs:
        os.environ["MAYA_APP_DIR"] = prefs
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        os.environ.setdefault("QT_PLUGIN_PATH", str(Path(sys.executable).resolve().parents[1] / "plugins"))
        app = QtWidgets.QApplication([])
        standalone.initialize()
        try:
            unittest.main()
        finally:
            standalone.uninitialize()
