from maya import cmds, OpenMayaUI
from PySide6 import QtCore, QtWidgets
from shiboken6 import getCppPointer, isValid, wrapInstance

from . import project, scene

CONTROL = "TAPipelineLevelLODWorkspaceControl"
_panel = None


class LevelLOD(QtWidgets.QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.root_ids = []
        self.setWindowTitle("Level LOD")
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(QtWidgets.QLabel("Level roots"))
        root_row = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit()
        self.path.setReadOnly(True)
        self.path.setPlaceholderText("Select one or more level roots")
        root_row.addWidget(self.path)
        select = QtWidgets.QPushButton("Use selection")
        select.clicked.connect(self.use_selection)
        root_row.addWidget(select)
        layout.addLayout(root_row)

        tabs = QtWidgets.QTabWidget()
        layout.addWidget(tabs)
        levels = QtWidgets.QWidget()
        listing = QtWidgets.QVBoxLayout(levels)
        self.table = QtWidgets.QTreeWidget()
        self.table.setHeaderLabels(["Level", "Relative size", "Triangles"])
        self.table.setRootIsDecorated(False)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setMinimumHeight(100)
        listing.addWidget(self.table)
        view_row = QtWidgets.QHBoxLayout()
        view_row.addWidget(QtWidgets.QLabel("Isolate in viewport"))
        self.preview = QtWidgets.QTabBar()
        self.preview.setDrawBase(False)
        self.preview.setExpanding(False)
        self.preview.setUsesScrollButtons(True)
        self.preview.currentChanged.connect(self.isolate)
        self.table.currentItemChanged.connect(self.select_table_level)
        view_row.addWidget(self.preview, 1)
        listing.addLayout(view_row)
        tabs.addTab(levels, "Levels")

        build = QtWidgets.QWidget()
        options = QtWidgets.QVBoxLayout(build)
        self.settings = QtWidgets.QTableWidget(0, 3)
        self.settings.setHorizontalHeaderLabels(["Level", "Keep (%)", "Max error"])
        self.settings.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.settings.verticalHeader().hide()
        options.addWidget(self.settings)
        row = QtWidgets.QHBoxLayout()
        plus = QtWidgets.QPushButton("Add level")
        plus.clicked.connect(self.add_level)
        row.addWidget(plus)
        self.minus = QtWidgets.QPushButton("Remove last")
        self.minus.clicked.connect(self.remove_level)
        row.addWidget(self.minus)
        options.addLayout(row)
        tabs.addTab(build, "Build settings")

        footer = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.generate = QtWidgets.QPushButton("Generate LODs")
        self.generate.clicked.connect(self.build)
        footer.addWidget(self.generate)
        layout.addLayout(footer)
        self.reset_scene()

    def roots(self):
        return scene.resolve_roots(self.root_ids)

    def load_settings(self, settings):
        self.settings.setRowCount(0)
        for keep, error in settings:
            self.append_level(keep, error)

    def append_level(self, keep, error):
        i = self.settings.rowCount()
        self.settings.insertRow(i)
        item = QtWidgets.QTableWidgetItem(f"LOD{i + 1}")
        item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
        self.settings.setItem(i, 0, item)
        for col, value, minimum, maximum in ((1, keep * 100, 0.01, 100), (2, error, 0, 1)):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setDecimals(2 if col == 1 else 5)
            spin.setRange(minimum, maximum)
            spin.setSingleStep(1 if col == 1 else 0.001)
            spin.setValue(value)
            self.settings.setCellWidget(i, col, spin)
        self.minus.setEnabled(i > 0)

    def add_level(self):
        keep, error = self.read_settings()[-1]
        self.append_level(keep / 2, min(1, error * 2))

    def remove_level(self):
        if self.settings.rowCount() > 1:
            self.settings.removeRow(self.settings.rowCount() - 1)
        self.minus.setEnabled(self.settings.rowCount() > 1)

    def read_settings(self):
        return [(self.settings.cellWidget(i, 1).value() / 100,
                 self.settings.cellWidget(i, 2).value())
                for i in range(self.settings.rowCount())]

    def reset_scene(self):
        self.root_ids = []
        try:
            self.root_ids = scene.root_ids(scene.restore_roots())
            self.load_settings(scene.recipe() or project.default_recipe())
            self.refresh()
        except (ValueError, RuntimeError) as exc:
            self.root_ids = []
            self.refresh()
            self.load_settings(project.DEFAULTS)
            self.status.setText(str(exc))

    def use_selection(self):
        try:
            selected = cmds.ls(selection=True, long=True) or []
            roots = scene.normalize(selected)
            self.load_settings(scene.recipe() or project.default_recipe())
            self.root_ids = scene.root_ids(roots)
            self.refresh()
        except (ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))

    def refresh(self):
        roots = self.roots()
        label = f"{len(roots)} roots selected" if len(roots) > 1 else next(iter(roots), "")
        self.path.setText(label)
        self.path.setToolTip("\n".join(roots))
        table_blocker = QtCore.QSignalBlocker(self.table)
        self.table.clear()
        blocker = QtCore.QSignalBlocker(self.preview)
        while self.preview.count():
            self.preview.removeTab(0)
        self.generate.setEnabled(bool(roots))
        self.preview.setEnabled(False)
        self.status.setText("")
        if not roots:
            return
        groups = scene.levels()
        original = sum(scene.triangle_count(root) for root in roots)
        for i, node in [(0, None), *groups.items()]:
            count = original
            if i:
                count = sum(scene.triangle_count(branch) for root in roots
                            if (branch := scene.branch_for(root, node)))
            label = f"LOD{i}" if i else "Original"
            ratio = f"{100 * count / original:.1f}%" if original else "—"
            item = QtWidgets.QTreeWidgetItem([label, "", f"{count:,}"])
            item.setTextAlignment(2, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.table.addTopLevelItem(item)
            meter = QtWidgets.QProgressBar()
            meter.setRange(0, 1000)
            meter.setValue(round(1000 * count / original) if original else 0)
            meter.setTextVisible(False)
            meter.setFixedHeight(5)
            meter.setToolTip(ratio)
            cell = QtWidgets.QWidget()
            cell.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            bar = QtWidgets.QVBoxLayout(cell)
            bar.setContentsMargins(2, 0, 8, 0)
            bar.addWidget(meter)
            self.table.setItemWidget(item, 1, cell)
            self.preview.setTabData(self.preview.addTab(label), i)
            if i and cmds.getAttr(node + ".visibility"):
                self.preview.setCurrentIndex(self.preview.count() - 1)
        self.table.setCurrentItem(self.table.topLevelItem(self.preview.currentIndex()))
        table_blocker.unblock()
        blocker.unblock()
        self.preview.setEnabled(bool(groups))
        self.update_preview_status()

    def select_table_level(self, current, previous):
        if current is not None:
            self.preview.setCurrentIndex(self.table.indexOfTopLevelItem(current))

    def update_preview_status(self):
        item = self.table.currentItem()
        if item:
            self.status.setText(f"{item.text(0)} · {item.text(2)} tris in selected roots")

    def isolate(self, index):
        try:
            scene.show(self.roots(), self.preview.tabData(index))
            self.table.setCurrentItem(self.table.topLevelItem(index))
            self.update_preview_status()
        except (ValueError, RuntimeError) as exc:
            self.refresh()
            self.status.setText(str(exc))

    def build(self):
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            scene.generate(self.roots(), self.read_settings())
            self.refresh()
        except Exception as exc:
            from tapipeline_bootstrap.logger import get_logger
            get_logger().exception("Level LOD build failed")
            self.status.setText(str(exc))
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()


def attach():
    global _panel
    ptr = OpenMayaUI.MQtUtil.findControl(CONTROL)
    parent = wrapInstance(int(ptr), QtWidgets.QWidget)
    _panel = LevelLOD(parent)
    OpenMayaUI.MQtUtil.addWidgetToMayaLayout(getCppPointer(_panel)[0], int(ptr))
    for event in ("NewSceneOpened", "SceneOpened"):
        cmds.scriptJob(event=[event, _panel.reset_scene], parent=CONTROL)
    for event in ("Undo", "Redo"):
        cmds.scriptJob(event=[event, _panel.refresh], parent=CONTROL)


def open_panel(*_):
    if cmds.workspaceControl(CONTROL, exists=True):
        cmds.workspaceControl(CONTROL, edit=True, restore=True)
        if _panel is not None and isValid(_panel):
            if _panel.roots():
                _panel.refresh()
            else:
                _panel.reset_scene()
        return
    cmds.workspaceControl(CONTROL, label="Level LOD", floating=True, retain=True,
                          initialWidth=375, initialHeight=380,
                          uiScript="from tapipeline_lod import panel; panel.attach()")
