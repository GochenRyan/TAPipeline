"""Static level LOD trees, transform links and undoable viewport selection."""

from contextlib import contextmanager
import json
from math import isfinite
from uuid import uuid4

from maya import cmds

from .geometry import SourceMesh, dag

LEGACY_OWNER = "taLODSourceRoot"
WORLD = "taLODWorldRoot"
SOURCE = "taLODSource"
LEGACY_HIDDEN = "taLODHiddenForPreview"
HIDDEN = "taLODWorldPreviewHidden"
LAST_ROOTS = "taLODLastBuildRoots"


def children(node):
    return cmds.listRelatives(node, children=True, fullPath=True) or []


def sources(node):
    """Yield mesh shapes per DAG path. Instances retain their per-path material assignments."""
    for child in children(node):
        if generated_root(child):
            continue
        kind = cmds.nodeType(child)
        if kind == "mesh" and not cmds.getAttr(child + ".intermediateObject"):
            yield child
        elif cmds.objectType(child, isAType="transform"):
            yield from sources(child)


def triangle_count(root):
    return sum(cmds.polyEvaluate(shape, triangle=True) for shape in sources(root))


def recipe():
    return [(cmds.getAttr(n + ".taLODKeep"), cmds.getAttr(n + ".taLODError"))
            for n in levels().values()]


def validate_recipe(settings):
    if not settings:
        raise ValueError("Add at least one LOD.")
    for keep, error in settings:
        if not isfinite(keep) or not 0 < keep <= 1 or not isfinite(error) or not 0 <= error <= 1:
            raise ValueError("Keep must be above 0 and at most 100%. Max error must be 0 to 1.")


@contextmanager
def edit(label):
    # Only roll back commands from this operation, including on a failed rebuild.
    was_enabled = cmds.undoInfo(query=True, state=True)
    if not was_enabled:
        cmds.undoInfo(stateWithoutFlush=True)
    name = label + "_" + uuid4().hex
    cmds.undoInfo(openChunk=True, chunkName=name)
    try:
        yield
    except Exception:
        cmds.undoInfo(closeChunk=True)
        if cmds.undoInfo(query=True, undoName=True) == name:
            cmds.undo()
        raise
    else:
        cmds.undoInfo(closeChunk=True)
    finally:
        if not was_enabled:
            cmds.undoInfo(stateWithoutFlush=False)


def generated_root(node):
    return cmds.objExists(node + "." + WORLD) or cmds.objExists(node + "." + LEGACY_OWNER)


def levels():
    result = {}
    for group in cmds.ls(assemblies=True, long=True) or []:
        if cmds.objExists(group + "." + WORLD):
            index = cmds.getAttr(group + ".taLODIndex")
            if index in result:
                raise ValueError(f"Two generated world roots claim LOD{index}.")
            result[index] = group
    return dict(sorted(result.items()))


def normalize(selection):
    if isinstance(selection, str):
        selection = [selection]
    chosen = set()
    for node in selection or []:
        paths = cmds.ls(node, long=True) or []
        if len(paths) != 1:
            raise ValueError(f"Missing or ambiguous node: {node}")
        path = paths[0]
        parents = path.split("|")[1:]
        if any(generated_root("|" + "|".join(parents[:i])) for i in range(1, len(parents) + 1)):
            continue
        if cmds.nodeType(path) != "transform":
            continue
        chosen.add(path)
    result = []
    for path in sorted(chosen):
        if not any(path.startswith(parent + "|") for parent in result):
            result.append(path)
    if not result:
        raise ValueError("Select one or more source transforms.")
    return result


def link(source, output):
    cmds.addAttr(output, longName=SOURCE, attributeType="message", hidden=True)
    cmds.connectAttr(source + ".message", output + "." + SOURCE)


def root_ids(paths):
    return [(cmds.ls(path, uuid=True)[0], path) for path in paths]


def resolve_roots(identifiers):
    resolved = []
    for ident, previous_path in identifiers:
        paths = cmds.ls(ident, long=True, allPaths=True) or []
        if previous_path in paths:
            resolved.append(previous_path)
        elif len(paths) == 1:
            resolved.append(paths[0])
    return normalize(resolved) if resolved else []


def restore_roots():
    groups = levels()
    if not groups:
        return []
    first = next(iter(groups.values()))
    if cmds.objExists(first + "." + LAST_ROOTS):
        saved = json.loads(cmds.getAttr(first + "." + LAST_ROOTS))
        resolved = resolve_roots(saved)
        if resolved:
            return resolved

    # Older files have source links but no record of the last input selection.
    # Collapse fully represented subtrees, keeping unbuilt siblings outside the scope.
    covered = set()
    for group in groups.values():
        for shape in sources(group):
            plug = shape + "." + SOURCE
            if not cmds.objExists(plug):
                continue
            source = cmds.connectionInfo(plug, sourceFromDestination=True)
            if source:
                paths = cmds.ls(source.rpartition(".")[0], long=True, allPaths=True) or []
                covered.update(path for path in paths
                               if len(paths) == 1 or branch_for(path, group) == shape)
    parents = {shape.rpartition("|")[0] for shape in covered}
    partial = set()
    for top in {"|" + path.split("|")[1] for path in parents}:
        for shape in set(sources(top)) - covered:
            ancestor = shape.rpartition("|")[0]
            while ancestor:
                partial.add(ancestor)
                ancestor = ancestor.rpartition("|")[0]
    roots = set()
    for path in parents:
        ancestor = path.rpartition("|")[0]
        while ancestor and ancestor not in partial:
            path, ancestor = ancestor, ancestor.rpartition("|")[0]
        roots.add(path)
    return normalize(roots) if roots else []


def branch_for(source, group):
    # A message follows renames. Match the ancestor chain for instanced DAG paths.
    plugs = cmds.listConnections(source + ".message", source=False, destination=True,
                                 plugs=True, shapes=True) or []
    for plug in plugs:
        node, _, attr = plug.rpartition(".")
        if attr != SOURCE:
            continue
        for path in cmds.ls(node, long=True) or []:
            if not path.startswith(group + "|") or not cmds.isConnected(source + ".message", path + "." + SOURCE):
                continue
            if dag(source).isInstanced():
                a, b = source, path
                while a and b != group and cmds.isConnected(a + ".message", b + "." + SOURCE):
                    a, b = a.rpartition("|")[0], b.rpartition("|")[0]
                if a or b != group:
                    continue
            return path
    return None


def _transform(source, group, suffix, cache):
    if source in cache:
        return cache[source]
    parent, _, name = source.rpartition("|")
    target = _transform(parent, group, suffix, cache) if parent else group
    existing = branch_for(source, group)
    final = target + "|" + name + suffix
    if cmds.objExists(final) and existing != final:
        raise ValueError(f"Another object already occupies {final}.")
    if existing:
        if existing.rpartition("|")[0] != target:
            moved = cmds.parent(existing, target, relative=True)[0]
            existing = target + "|" + moved.rsplit("|", 1)[-1]
        if existing != final:
            cmds.rename(existing, ":" + name + suffix, ignoreShape=True)
    else:
        cmds.createNode("transform", name=":" + name + suffix, parent=target, skipSelect=True)
        link(source, final)
        cmds.connectAttr(source + ".dagLocalMatrix", final + ".offsetParentMatrix")
        cmds.connectAttr(source + ".inheritsTransform", final + ".inheritsTransform")
        cmds.connectAttr(source + ".visibility", final + ".visibility")
        if not cmds.getAttr(source + ".lodVisibility"):
            cmds.setAttr(final + ".lodVisibility", False)
    cache[source] = final
    return final


def _restore_hidden():
    # Restore only source meshes hidden by the world-level preview.
    nodes = cmds.ls("*." + HIDDEN, objectsOnly=True, recursive=True, long=True) or []
    for node in nodes:
        if cmds.objExists(node + "." + HIDDEN) and cmds.getAttr(node + "." + HIDDEN):
            cmds.setAttr(node + ".lodVisibility", True)
            cmds.deleteAttr(node + "." + HIDDEN)


def _preview(index):
    groups = levels()
    if index and index not in groups:
        raise ValueError(f"LOD{index} has not been generated.")
    _restore_hidden()
    for i, group in groups.items():
        cmds.setAttr(group + ".visibility", i == index)
    if not index:
        return
    # Hide just the originals represented at this level, even after a partial build.
    for shape in sources(groups[index]):
        source = cmds.connectionInfo(shape + "." + SOURCE, sourceFromDestination=True)
        if not source:
            continue
        node = source.rpartition(".")[0]
        plug = node + ".lodVisibility"
        if not cmds.getAttr(plug):
            continue
        if dag(node).isInstanced() or not cmds.getAttr(plug, settable=True):
            raise ValueError(f"Cannot isolate the shared or driven mesh {node}.")
        cmds.addAttr(node, longName=HIDDEN, attributeType="bool", hidden=True)
        cmds.setAttr(node + "." + HIDDEN, True)
        cmds.setAttr(plug, False)


def show(roots, index):
    normalize(roots)
    with edit("PreviewLevelLOD"):
        _preview(index)


def _world_group(i, groups, keep, error):
    expected = f"|LOD{i}"
    group = groups.get(i)
    if cmds.objExists(expected) and group != expected:
        raise ValueError(f"{expected} already exists and is not a generated LOD.")
    if group is None:
        cmds.createNode("transform", name=f":LOD{i}", skipSelect=True)
        group = expected
        cmds.addAttr(group, longName=WORLD, attributeType="bool", hidden=True)
        cmds.setAttr(group + "." + WORLD, True, lock=True)
        cmds.addAttr(group, longName="taLODIndex", attributeType="long")
        cmds.setAttr(group + ".taLODIndex", i, lock=True)
        for attr in ("taLODKeep", "taLODError"):
            cmds.addAttr(group, longName=attr, attributeType="double")
    elif group != expected:
        cmds.rename(group, f":LOD{i}", ignoreShape=True)
        group = expected
    cmds.setAttr(group + ".taLODKeep", keep)
    cmds.setAttr(group + ".taLODError", error)
    cmds.setAttr(group + ".visibility", False)
    return group


def generate(selection, settings):
    roots = normalize(selection)
    validate_recipe(settings)
    groups = levels()
    meshes = [shape for root in roots for shape in sources(root)]
    old = {i: [branch for root in roots if (branch := branch_for(root, group))]
           for i, group in groups.items()}
    if not meshes and not any(old.values()):
        raise ValueError("The selected roots contain no static meshes.")
    with edit("BuildLevelLODs"):
        _preview(0)
        # Remove only the selected subtrees. The undo chunk restores them on failure.
        for paths in old.values():
            if paths:
                cmds.delete(paths)
        legacy = cmds.ls("*." + LEGACY_OWNER, objectsOnly=True, recursive=True, long=True) or []
        for group in sorted(legacy, key=len, reverse=True):
            owner = group.rpartition("|")[0]
            if not cmds.isConnected(owner + ".message", group + "." + LEGACY_OWNER):
                continue
            covered = any(owner == root or owner.startswith(root + "|") for root in roots)
            if covered or any(root.startswith(owner + "|") for root in roots):
                for child in children(owner):
                    marker = child + "." + LEGACY_HIDDEN
                    if cmds.objExists(marker) and cmds.getAttr(marker):
                        cmds.setAttr(child + ".lodVisibility", True)
                        cmds.deleteAttr(marker)
                if covered:
                    cmds.delete(group)
                else:
                    cmds.setAttr(group + ".visibility", False)

        targets = []
        for i, (keep, error) in enumerate(settings, 1):
            group = _world_group(i, groups, keep, error)
            targets.append((group, f"_LOD{i}", keep, error, {}))
        for shape in meshes:
            mesh = SourceMesh(shape)
            transform, _, name = shape.rpartition("|")
            for group, suffix, keep, error, cache in targets:
                parent = _transform(transform, group, suffix, cache)
                result = mesh.write(parent, ":" + name + suffix, keep, error)
                link(shape, result)

        # Partial removals can leave empty ancestor scaffolding when a recipe shrinks.
        for group in levels().values():
            for node in cmds.listRelatives(group, allDescendents=True, type="transform", fullPath=True) or []:
                if cmds.objExists(node + "." + SOURCE) and not children(node):
                    cmds.delete(node)
            if not children(group):
                cmds.delete(group)
        remaining = levels()
        if remaining:
            first = next(iter(remaining.values()))
            if not cmds.objExists(first + "." + LAST_ROOTS):
                cmds.addAttr(first, longName=LAST_ROOTS, dataType="string", hidden=True)
            cmds.setAttr(first + "." + LAST_ROOTS, json.dumps(root_ids(roots)), type="string")
