from pathlib import Path
import tomllib

from maya import cmds
from maya import OpenMayaUI
from PySide6 import QtWidgets
from shiboken6 import wrapInstance

from .scene import validate_recipe

OPTION = "TAPipelineSourceArtRoot"
DEFAULTS = [(0.5, 0.01), (0.25, 0.02)]
_window = None


def main_window():
    return wrapInstance(int(OpenMayaUI.MQtUtil.mainWindow()), QtWidgets.QWidget)


def root():
    value = cmds.optionVar(query=OPTION) if cmds.optionVar(exists=OPTION) else ""
    return Path(value) if value else None


def default_recipe():
    directory = root()
    if not directory:
        return list(DEFAULTS)
    config = directory / "tapipeline.toml"
    if not config.is_file():
        return list(DEFAULTS)
    try:
        with config.open("rb") as stream:
            settings = tomllib.load(stream).get("lod", {}).get("levels")
        if settings is None:
            return list(DEFAULTS)
        result = [(float(row["keep"]), float(row["max_error"])) for row in settings]
        validate_recipe(result)
        return result
    except (KeyError, TypeError, ValueError, OSError, AttributeError) as exc:
        raise ValueError(f"Invalid LOD settings in {config}: {exc}") from exc


class ProjectSettings(QtWidgets.QDialog):
    def __init__(self):
        super().__init__(main_window())
        self.setWindowTitle("Project Settings")
        self.setMinimumWidth(380)
        layout = QtWidgets.QFormLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit()
        self.path.setPlaceholderText("Select a repository")
        row.addWidget(self.path)
        browse = QtWidgets.QToolButton()
        browse.setIcon(self.style().standardIcon(QtWidgets.QStyle.SP_DirOpenIcon))
        browse.setToolTip("Browse for repository")
        browse.clicked.connect(self.browse)
        row.addWidget(browse)
        layout.addRow("Repository root", row)
        self.name = QtWidgets.QLabel()
        self.path.textChanged.connect(lambda text: self.name.setText(Path(text).name))
        layout.addRow("Project name", self.name)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Save |
                                              QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.save)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def browse(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Source art repository", self.path.text())
        if path:
            self.path.setText(path)

    def save(self):
        value = self.path.text().strip()
        if value:
            path = Path(value).expanduser()
            if not path.is_absolute() or not path.is_dir():
                QtWidgets.QMessageBox.warning(self, "Project Settings", "Select an existing repository directory.")
                return
            cmds.optionVar(stringValue=(OPTION, str(path.resolve())))
        elif cmds.optionVar(exists=OPTION):
            cmds.optionVar(remove=OPTION)
        self.accept()


def open_settings(*_):
    global _window
    if _window is None:
        _window = ProjectSettings()
    _window.path.setText(str(root() or ""))
    _window.show()
    _window.raise_()
    _window.activateWindow()
