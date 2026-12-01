"""Read Maya face corners once and build each LOD directly from the source triangles."""

import numpy as np
from maya import cmds
from maya.api import OpenMaya as om


def dag(path):
    selection = om.MSelectionList()
    selection.add(path)
    return selection.getDagPath(0)


class SourceMesh:
    def __init__(self, path):
        self.path = path
        source = dag(path)
        mesh = om.MFnMesh(source)
        tri_counts, offsets = mesh.getTriangleOffsets()
        face_counts, point_ids = mesh.getVertices()
        _, normal_ids = mesh.getNormalIds()
        self.points = np.asarray([tuple(p)[:3] for p in mesh.getPoints()], dtype=np.float64)
        self.normals = np.asarray([tuple(v) for v in mesh.getNormals()], dtype=np.float32)
        self.shaders, face_material = mesh.getConnectedShaders(source.instanceNumber())
        self.materials = np.repeat(np.asarray(face_material, dtype=int), tri_counts)
        # Maya can give identical face-corner values different IDs on every triangle.
        # Canonicalize values before building the seam topology for the simplifier.
        self.normals, normal_map = np.unique(self.normals, axis=0, return_inverse=True)
        columns = [point_ids, normal_map[normal_ids]]
        self.uvs = {}
        for name in mesh.getUVSetNames():
            u, v = mesh.getUVs(name)
            assigned, ids = mesh.getAssignedUVs(name)
            mapped = np.repeat(np.asarray(assigned) > 0, face_counts)
            corners = np.full(len(point_ids), -1, dtype=int)
            coords, uv_map = np.unique(np.column_stack((u, v)), axis=0, return_inverse=True)
            corners[mapped] = uv_map[np.asarray(ids, dtype=int)]
            self.uvs[name] = coords
            columns.append(corners)
        self.current_uv = mesh.currentUVSetName() if self.uvs else None
        # A render vertex has one position, one normal and one UV per UV set.
        self.vertices, indices = np.unique(np.column_stack(columns)[np.asarray(offsets, dtype=int)],
                                           axis=0, return_inverse=True)
        self.indices = indices.astype(np.uint32).reshape(-1, 3)
        self.positions = np.ascontiguousarray(self.points[self.vertices[:, 0]], dtype=np.float32)

    def reduce(self, keep, error):
        from meshoptimizer import simplify
        from meshoptimizer.simplifier import SIMPLIFY_LOCK_BORDER

        parts, materials = [], []
        regions = np.unique(self.materials)
        for material in regions:
            original = self.indices[self.materials == material].ravel()
            target = max(1, round(len(original) / 3 * keep)) * 3
            indices = original
            if target < len(original):
                output = np.empty_like(original)
                count = simplify(output, original, self.positions,
                                 target_index_count=target, target_error=error,
                                 options=SIMPLIFY_LOCK_BORDER if len(regions) > 1 else 0)
                if count:
                    indices = output[:count]
            parts.append(indices)
            materials.append(np.full(len(indices) // 3, material))
        if not parts:
            raise ValueError(f"No triangles in {self.path}")
        return np.concatenate(parts), np.concatenate(materials)

    def write(self, parent, name, keep, error):
        indices, materials = self.reduce(keep, error)
        # At an attribute seam two render vertices can collapse to the same Maya point.
        # Maya discards that face on create, so drop its normals, UVs and material too.
        faces = indices.reshape(-1, 3)
        point_faces = self.vertices[faces, 0]
        valid = (np.diff(np.sort(point_faces, axis=1), axis=1) != 0).all(axis=1)
        if not np.any(valid):
            raise ValueError(f"No nondegenerate triangles in {self.path}")
        corners = self.vertices[faces[valid].ravel()]
        materials = materials[valid]
        point_ids, face_vertices = np.unique(corners[:, 0], return_inverse=True)
        triangles = [3] * len(materials)
        fn = om.MFnMesh()
        fn.create([om.MPoint(*xyz) for xyz in self.points[point_ids]], triangles,
                  face_vertices.tolist(), parent=dag(parent).node())
        # Maya may split vertices while constructing a non-manifold triangle fan.
        # Address the resulting face corners using the IDs Maya actually assigned.
        created_counts, created_vertices = fn.getVertices()
        if list(created_counts) != triangles:
            raise ValueError(f"Maya changed the triangle faces while creating {self.path}")
        fn.setFaceVertexNormals([om.MVector(*v) for v in self.normals[corners[:, 1]]],
                                np.repeat(np.arange(len(materials)), 3).tolist(),
                                created_vertices)
        renamed = cmds.rename(fn.fullPathName(), name)
        shape = parent + "|" + renamed.rsplit("|", 1)[-1]
        fn = om.MFnMesh(dag(shape))
        for column, (uv_set, coords) in enumerate(self.uvs.items(), 2):
            if uv_set not in fn.getUVSetNames():
                fn.createUVSet(uv_set)
            uv_ids = corners[:, column].reshape(-1, 3)
            mapped = (uv_ids >= 0).all(axis=1)
            if np.any(mapped):
                used, compact = np.unique(uv_ids[mapped], return_inverse=True)
                fn.setUVs(coords[used, 0].tolist(), coords[used, 1].tolist(), uv_set)
                fn.assignUVs((mapped.astype(int) * 3).tolist(), compact.ravel().tolist(), uv_set)
        if self.current_uv:
            fn.setCurrentUVSetName(self.current_uv)
        for material in np.unique(materials):
            shader = (om.MFnDependencyNode(self.shaders[int(material)]).name()
                      if material >= 0 else "initialShadingGroup")
            if np.all(materials == material):
                cmds.sets(shape, edit=True, forceElement=shader)
            else:
                faces = [f"{shape}.f[{face}]" for face in np.flatnonzero(materials == material)]
                cmds.sets(faces, edit=True, forceElement=shader)
        cmds.connectAttr(self.path + ".visibility", shape + ".visibility")
        if not cmds.getAttr(self.path + ".lodVisibility"):
            cmds.setAttr(shape + ".lodVisibility", False)
        return shape
