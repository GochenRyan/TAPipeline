# TAPipeline

Maya 2026 TA pipeline: Python tools, future C++ plug-ins, sample scenes and configuration.

## Quick start

1. Edit `MAYA_LOCATION` in [config/maya2026_env.ini](config/maya2026_env.ini) to point at your Maya 2026 install (the folder that contains `bin\maya.exe`).
2. Double-click [launch.bat](launch.bat).
   - On first launch the script installs every dependency listed in [toolkit/Maya2026/requirements.txt](toolkit/Maya2026/requirements.txt) into `toolkit/Maya2026/python/3.11/`. Subsequent launches re-sync to pick up new entries.
   - Maya boots with `MAYA_MODULE_PATH` pointed at `toolkit/Maya2026/`, so `TAPipeline.mod` is loaded automatically.
3. After Maya finishes loading you should see a **TAPipeline** menu in the top menubar and a launch entry in `%USERPROFILE%\Documents\maya\2026\logs\tapipeline_YYYYMMDD.log`.

## Repository layout

```
TAPipeline/
├── launch.bat                            # Reads ini, syncs deps, starts Maya
├── config/
│   └── maya2026_env.ini                  # MAYA_LOCATION lives here
├── docs/
│   └── character_menu_tools.md           # TAPipeline > Character menu feature guide
├── plugins/                              # (planned) C++ source + CMake
└── toolkit/
    └── Maya2026/
        ├── TAPipeline.mod                # Injects paths into Maya
        ├── requirements.txt              # Third-party Python deps
        ├── plug-ins/                     # Compiled .mll output
        ├── icons/                        # Menu / shelf icons
        ├── shelves/                      # shelf_TAPipeline.mel (planned)
        ├── samples/scenes/               # Test .ma / .mb scenes
        ├── python/3.11/                  # pip-installed deps (gitignored)
        ├── tests/                        # mayapy unit & contract regression suites
        └── tools/
            ├── userSetup.py              # Auto-loaded by Maya, schedules bootstrap
            ├── tapipeline_bootstrap/     # logger / top-bar multi-level menu / bootstrap
            ├── tapipeline_lod/           # Level LOD generator & panel
            ├── tapipeline_char_check/    # Reusable character QA & intersection checks
            ├── tapipeline_char_ops/      # Reusable character fix/setup/export services & menu actions
            └── tapipeline_char_template/ # M1 base-template cleaner, modular split & D9/Guide builder
```

## How the boot chain works

1. `launch.bat` parses `config/maya2026_env.ini` (KEY=VALUE, `#` for comments) and exports every entry as an environment variable.
2. `MAYA_MODULE_PATH` is set to `toolkit/Maya2026/`, where Maya finds `TAPipeline.mod`.
3. `TAPipeline.mod` adds `python/3.11/` and `tools/` to `PYTHONPATH`, plus `plug-ins/`, `icons/`, `shelves/` to their respective Maya search paths.
4. Maya auto-imports `tools/userSetup.py`, which uses `evalDeferred` to call `tapipeline_bootstrap.bootstrap.run()` once the main window exists.
5. `bootstrap.run()` initializes the rotating log file and creates the top-level menu.

## Level LOD

Open **TAPipeline > Geometry > Level LOD**, select one or more source transforms, and click **Use selection**. Set retention percentages and relative error limits under **Build settings**, then choose **Generate LODs**. The original meshes stay in place. The world-level groups |LOD1, |LOD2, etc. mirror the source hierarchy with matching suffixes. A build replaces only the selected branches. Selecting a parent includes its descendants. Generated trees are excluded from input, and other regions keep their existing geometry. Selecting an old-format source root rebuilds its local LOD trees into the shared world groups. The preview selector switches the displayed level. Save the Maya scene to keep the meshes and transform connections.

**TAPipeline > Project Settings** stores the asset repository path in a local Maya optionVar. An optional `tapipeline.toml` at that root supplies the initial recipe through `lod.levels` entries with `keep` (fraction) and `max_error`. Existing generated trees retain their own build settings.

Run the scene regression tests with `"%MAYA_LOCATION%\bin\mayapy.exe" toolkit/Maya2026/tests/test_level_lod.py` after the first dependency sync. The test opens temporary Maya scenes.

## Character Tools (NPR Modular Pipeline)

Open **TAPipeline > Character** in the top menubar to access selection-driven character QA checks, reusable setup/fix operations, and non-destructive OpenUSD/FBX export:

- **Check (Selected)**: Inspect selected meshes (topology, UVs, `<=75` bones, `<=4` influences, BlendShapes, `topo_edge_hash`), verify shared-interface seam gaps & per-face-vertex normals, run exact Möller-Trumbore triangle intersection checks, validate 3 UV sets + `colorSet_npr`, and verify skeleton hierarchy/unit scale under a selected root group. Offending components are automatically highlighted in the Maya viewport.
- **Fix / Setup (Selected)**: Lock boundary seam vertices & normals onto a reference mesh, initialize Blueprint `map1 / uvSet_line / uvSet_semantic` + `colorSet_npr` on `ShapeOrig`, and prune skin weights (`>=1e-3`, Top-4) for MA/FBX/USD parity (all Undo-chunked).
- **Export**: Non-destructively export clean OpenUSD 0.32 + FBX (temporarily stripping `proxy_normals_grp`, decoupling cross-mesh BS plugs, and stamping `tapipeline:*` contracts before restoring the active scene).

See [docs/character_menu_tools.md](docs/character_menu_tools.md) for the full menu tree, selection rules, and headless Python API reference.

Run all character tool & template regression tests with:

```powershell
& "$env:MAYA_LOCATION\bin\mayapy.exe" -m unittest discover -s toolkit/Maya2026/tests -p "test_char_*.py" -v
```

## Adding a Python dependency

1. Pin the dependency in `toolkit/Maya2026/requirements.txt` and place its Windows CPython 3.11 wheel in `toolkit/Maya2026/wheels/`. Launch installs offline with `--no-deps` to preserve Maya’s bundled NumPy. The included meshoptimizer wheel was built from the PyPI 0.2.30a0 source distribution using CPython 3.11 and MSVC.
2. Re-run `launch.bat`. The pip install step is idempotent and `--upgrade` will pick up the new package.

## Adding a Python tool

1. Drop your package or module under `toolkit/Maya2026/tools/`.
2. Wire its entry point into `tapipeline_bootstrap/menu.py` so it shows up in the **TAPipeline** menu.

## Adding a C++ plug-in (planned, M4)

1. Add source under `plugins/<plugin_name>/`.
2. CMake `install()` copies the `.mll` into `toolkit/Maya2026/plug-ins/`.
3. Maya's Plug-in Manager picks it up via `MAYA_PLUG_IN_PATH` from `TAPipeline.mod`.

## Troubleshooting

- **No TAPipeline menu**: open the Script Editor and check for tracebacks. Verify `MAYA_MODULE_PATH` points at `toolkit/Maya2026/` (run `import os; print(os.environ["MAYA_MODULE_PATH"])`).
- **`ImportError: tapipeline_bootstrap`**: confirm `tools/` is in `sys.path`. Print `sys.path` in the Script Editor; the `tools/` folder should be there courtesy of `TAPipeline.mod`.
- **Dependency install fails**: rerun `launch.bat` from a `cmd` window so the `pip` output stays visible, or run `mayapy toolkit/Maya2026/sync_dependencies.py` manually.
