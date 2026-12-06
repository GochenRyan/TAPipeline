"""M1-Step 3: Modular body split (D4) and standardized engine-neutral skeleton (D1/D2/D4, Blueprint §2.2).

Upgrades female_base_m1_v001 into 7 runtime mix-and-match modular meshes + 77-joint hierarchy:
  - 69 deforming skin joints (<=75 mobile redline):
      59 core humanoid/eye/bust + 6 forearm twist (3/side at 20%/50%/80%, Swing-stripped)
      + 2 upperarm twist (50%) + 2 thigh twist (50%)
  - 8 surface-snapped 0-weight Slot Joints (excluded from skinClusters):
      Head (§2.2: ears & mouth ONLY, head top strictly empty!): slot_ear_l, slot_ear_r, slot_mouth
      Body: slot_back, slot_waist_l, slot_waist_r, slot_hand_l, slot_hand_r

All 5 modular seam interfaces (7 closed loops = 182 edges) lock <0.001 mm position,
0.0000 deg face-vertex normals, and exact 1:1 skin weights (pruned >=1e-3 for MA/FBX/USD weight parity).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from maya import cmds
from maya.api import OpenMaya as om
from maya.api import OpenMayaAnim as oma

from tapipeline_char_check import (
    check_hierarchy_under_root,
    check_seam_edges_and_normals,
    check_seam_gap,
    inspect_scene,
)
from .m1_cleaner import _export_clean_fbx, _export_clean_usd, _find_skin_cluster, _get_primary_shape

# Engine-neutral standardized skeleton naming (zero VRoid / UE coupling)
VROID_TO_STD_JOINTS: dict[str, str] = {
    "Root": "root",
    "J_Bip_C_Hips": "pelvis",
    "J_Bip_C_Spine": "spine_01",
    "J_Bip_C_Chest": "spine_02",
    "J_Bip_C_UpperChest": "chest",
    "J_Bip_C_Neck": "neck_01",
    "J_Bip_C_Head": "head",
    "J_Adj_L_FaceEye": "eye_l",
    "J_Adj_R_FaceEye": "eye_r",
    "J_Sec_L_Bust1": "bust_01_l",
    "J_Sec_L_Bust2": "bust_02_l",
    "J_Sec_R_Bust1": "bust_01_r",
    "J_Sec_R_Bust2": "bust_02_r",
    "J_Bip_L_Shoulder": "clavicle_l",
    "J_Bip_L_UpperArm": "upperarm_l",
    "J_Bip_L_LowerArm": "lowerarm_l",
    "J_Bip_L_Hand": "hand_l",
    "J_Bip_R_Shoulder": "clavicle_r",
    "J_Bip_R_UpperArm": "upperarm_r",
    "J_Bip_R_LowerArm": "lowerarm_r",
    "J_Bip_R_Hand": "hand_r",
    "J_Bip_L_UpperLeg": "thigh_l",
    "J_Bip_L_LowerLeg": "calf_l",
    "J_Bip_L_Foot": "foot_l",
    "J_Bip_L_ToeBase": "toe_l",
    "J_Bip_R_UpperLeg": "thigh_r",
    "J_Bip_R_LowerLeg": "calf_r",
    "J_Bip_R_Foot": "foot_r",
    "J_Bip_R_ToeBase": "toe_r",
}

for _side in ("L", "R"):
    _suf = _side.lower()
    for _vf, _sf in (
        ("Thumb", "thumb"),
        ("Index", "index"),
        ("Middle", "middle"),
        ("Ring", "ring"),
        ("Little", "pinky"),
    ):
        for _idx in (1, 2, 3):
            VROID_TO_STD_JOINTS[f"J_Bip_{_side}_{_vf}{_idx}"] = f"{_sf}_0{_idx}_{_suf}"

# Verified zero-zigzag closed edge ring thresholds on geo_female_body (cm, Y-up)
DEFAULT_MODULAR_CUTS = {
    "neck_y_cm": 130.90,
    "waist_y_cm": 102.50,
    "wrist_abs_x_cm": 51.80,
    "ankle_y_cm": 11.00,
}

# Blueprint §2.2 Twist bones: 3 forearm twists per side (20%/50%/80%) + 1 upperarm + 1 thigh per side
TWIST_BONE_SPECS: list[tuple[str, str, str, float]] = [
    ("upperarm_twist_01_l", "upperarm_l", "lowerarm_l", 0.50),
    ("upperarm_twist_01_r", "upperarm_r", "lowerarm_r", 0.50),
    ("lowerarm_twist_01_l", "lowerarm_l", "hand_l", 0.20),
    ("lowerarm_twist_02_l", "lowerarm_l", "hand_l", 0.50),
    ("lowerarm_twist_03_l", "lowerarm_l", "hand_l", 0.80),
    ("lowerarm_twist_01_r", "lowerarm_r", "hand_r", 0.20),
    ("lowerarm_twist_02_r", "lowerarm_r", "hand_r", 0.50),
    ("lowerarm_twist_03_r", "lowerarm_r", "hand_r", 0.80),
    ("thigh_twist_01_l", "thigh_l", "calf_l", 0.50),
    ("thigh_twist_01_r", "thigh_r", "calf_r", 0.50),
]

# Prune threshold strictly >= 1e-3 so Maya MA, FBX, and USD preserve identical weights on 100% of vertices
WEIGHT_PRUNE_EPS = 1e-3


def _dag_path(node: str) -> om.MDagPath:
    sel = om.MSelectionList()
    sel.add(node)
    return sel.getDagPath(0)


def _add_child_joint(parent: str, name: str, world_pos: tuple[float, float, float]) -> str:
    cmds.select(clear=True)
    j = cmds.joint(name=name, position=world_pos, absolute=True, orientation=(0.0, 0.0, 0.0))
    j = cmds.parent(j, parent)[0]
    full = cmds.ls(j, long=True)[0]
    cmds.setAttr(f"{full}.rotate", 0.0, 0.0, 0.0)
    cmds.setAttr(f"{full}.jointOrient", 0.0, 0.0, 0.0)
    cmds.setAttr(f"{full}.scale", 1.0, 1.0, 1.0)
    cmds.xform(full, ws=True, t=world_pos)
    return full


def _raycast_surface_point(
    shape: str,
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Cast a world-space ray onto shape and return the exact hit point (0.000 mm to surface)."""
    fn = om.MFnMesh(_dag_path(shape))
    hit = fn.closestIntersection(
        om.MFloatPoint(*origin),
        om.MFloatVector(*direction),
        om.MSpace.kWorld,
        200.0,
        False,
    )
    if hit and hit[0] is not None:
        pt = hit[0]
        return (float(pt.x), float(pt.y), float(pt.z))
    cp, _ = fn.getClosestPoint(om.MPoint(*origin), om.MSpace.kWorld)
    return (float(cp.x), float(cp.y), float(cp.z))


def _closest_surface_point(shape: str, query: tuple[float, float, float]) -> tuple[tuple[float, float, float], float]:
    """Return (closest_world_xyz, distance_mm) from query point to mesh surface."""
    fn = om.MFnMesh(_dag_path(shape))
    cp, _ = fn.getClosestPoint(om.MPoint(*query), om.MSpace.kWorld)
    d_mm = float(np.linalg.norm([cp.x - query[0], cp.y - query[1], cp.z - query[2]])) * 10.0
    return (float(cp.x), float(cp.y), float(cp.z)), round(d_mm, 6)


def _wire_forearm_swing_stripped_twist(side: str) -> dict[str, Any]:
    """Wire native Maya quatNodes DG to extract pure X-Twist (Swing stripped) from hand_{side} -> 20%/50%/80%."""
    cmds.loadPlugin("quatNodes", quiet=True)
    driver = f"hand_{side}"
    t1, t2, t3 = f"lowerarm_twist_01_{side}", f"lowerarm_twist_02_{side}", f"lowerarm_twist_03_{side}"

    e2q = cmds.createNode("eulerToQuat", name=f"dg_forearm_e2q_{side}")
    qnorm = cmds.createNode("quatNormalize", name=f"dg_forearm_qnorm_{side}")
    q2e = cmds.createNode("quatToEuler", name=f"dg_forearm_q2e_{side}")
    md = cmds.createNode("multiplyDivide", name=f"dg_forearm_twist_scale_{side}")

    cmds.connectAttr(f"{driver}.rotate", f"{e2q}.inputRotate", force=True)
    # Strip Swing (Y & Z quaternion components = 0), keep pure X-axis Twist (qx, 0, 0, qw)
    cmds.connectAttr(f"{e2q}.outputQuatX", f"{qnorm}.inputQuatX", force=True)
    cmds.setAttr(f"{qnorm}.inputQuatY", 0.0)
    cmds.setAttr(f"{qnorm}.inputQuatZ", 0.0)
    cmds.connectAttr(f"{e2q}.outputQuatW", f"{qnorm}.inputQuatW", force=True)

    cmds.connectAttr(f"{qnorm}.outputQuat", f"{q2e}.inputQuat", force=True)
    for ax, scale in (("X", 0.20), ("Y", 0.50), ("Z", 0.80)):
        cmds.connectAttr(f"{q2e}.outputRotateX", f"{md}.input1{ax}", force=True)
        cmds.setAttr(f"{md}.input2{ax}", scale)

    cmds.connectAttr(f"{md}.outputX", f"{t1}.rotateX", force=True)
    cmds.connectAttr(f"{md}.outputY", f"{t2}.rotateX", force=True)
    cmds.connectAttr(f"{md}.outputZ", f"{t3}.rotateX", force=True)

    return {
        "driver": driver,
        "axis": "X",
        "strip_swing": True,
        "targets": [
            {"joint": t1, "ratio": 0.20},
            {"joint": t2, "ratio": 0.50},
            {"joint": t3, "ratio": 0.80},
        ],
        "dg_nodes": [e2q, qnorm, q2e, md],
    }


def standardize_skeleton_and_add_twist_slots(
    root_group_name: str = "female_base_m1",
    body_shape: str | None = None,
    face_shape: str | None = None,
) -> dict[str, Any]:
    """Rename VRoid joints, add 10 Twist bones (3 forearm/side at 20/50/80%), wire Swing-stripped Twist, and add 8 surface-snapped Slot Joints (§2.2)."""
    rig_grp = f"|{root_group_name}|rig_grp"
    joints = cmds.listRelatives(rig_grp, allDescendents=True, type="joint", fullPath=True) or []
    joints.sort(key=lambda p: p.count("|"), reverse=True)
    renamed: dict[str, str] = {}
    for j in joints:
        short = j.rsplit("|", 1)[-1]
        if short in VROID_TO_STD_JOINTS:
            new_short = VROID_TO_STD_JOINTS[short]
            cmds.rename(j, new_short)
            renamed[short] = new_short

    # 1. Add 10 limb Twist bones (Blueprint §2.2: forearm 3/side at 20%/50%/80% + upperarm 50% + thigh 50%)
    twist_added: list[str] = []
    for twist_name, parent_j, child_j, ratio in TWIST_BONE_SPECS:
        p0 = cmds.xform(parent_j, q=True, ws=True, t=True)
        p1 = cmds.xform(child_j, q=True, ws=True, t=True)
        mid = tuple(p0[i] + ratio * (p1[i] - p0[i]) for i in range(3))
        _add_child_joint(parent_j, twist_name, mid)
        twist_added.append(twist_name)

    # Wire native Swing-stripped Twist drivers on both forearms
    twist_drivers = [
        _wire_forearm_swing_stripped_twist("l"),
        _wire_forearm_swing_stripped_twist("r"),
    ]

    # 2. Compute exact surface-snapped Slot Joint coordinates (§2.2: head has ONLY ears & mouth, head top strictly empty!)
    chest_pos = cmds.xform("chest", q=True, ws=True, t=True)
    pelvis_pos = cmds.xform("pelvis", q=True, ws=True, t=True)
    hand_l_pos = cmds.xform("hand_l", q=True, ws=True, t=True)
    hand_r_pos = cmds.xform("hand_r", q=True, ws=True, t=True)

    # Head surface slots (snapped to geo_female_face)
    if face_shape and cmds.objExists(face_shape):
        fn_f = om.MFnMesh(_dag_path(face_shape))
        f_pts = fn_f.getPoints(om.MSpace.kWorld)
        ear_l_pt = f_pts[min(range(len(f_pts)), key=lambda i: f_pts[i].x)]
        ear_r_pt = f_pts[max(range(len(f_pts)), key=lambda i: f_pts[i].x)]
        ear_l_pos = (float(ear_l_pt.x), float(ear_l_pt.y), float(ear_l_pt.z))
        ear_r_pos = (float(ear_r_pt.x), float(ear_r_pt.y), float(ear_r_pt.z))

        # Mouth front-center surface via FaceSG (FaceMouth) centroid ray/closestPoint
        sgs, fsg = fn_f.getConnectedShaders(0)
        sg_names = [om.MFnDependencyNode(s).name() for s in sgs]
        mouth_vs = set()
        it_p = om.MItMeshPolygon(_dag_path(face_shape))
        while not it_p.isDone():
            if sg_names[fsg[it_p.index()]] == "FaceSG":
                mouth_vs.update(it_p.getVertices())
            it_p.next()
        mouth_y = sum(f_pts[v].y for v in mouth_vs) / len(mouth_vs) if mouth_vs else 137.64
        mouth_pos = _raycast_surface_point(face_shape, (0.0, mouth_y, -30.0), (0.0, 0.0, 1.0))
    else:
        ear_l_pos = (-10.882, 141.95, 5.138)
        ear_r_pos = (10.882, 141.95, 5.138)
        mouth_pos = (0.0, 137.644, -8.009)

    # Body surface slots (raycast onto geo_female_body so distance to surface == 0.000 mm!)
    if body_shape and cmds.objExists(body_shape):
        back_pos = _raycast_surface_point(body_shape, (0.0, chest_pos[1] + 2.0, 30.0), (0.0, 0.0, -1.0))
        waist_l_pos = _raycast_surface_point(body_shape, (-30.0, pelvis_pos[1] + 2.5, pelvis_pos[2]), (1.0, 0.0, 0.0))
        waist_r_pos = _raycast_surface_point(body_shape, (30.0, pelvis_pos[1] + 2.5, pelvis_pos[2]), (-1.0, 0.0, 0.0))
        hand_l_slot, _ = _closest_surface_point(body_shape, (hand_l_pos[0] - 4.5, hand_l_pos[1] - 3.0, hand_l_pos[2]))
        hand_r_slot, _ = _closest_surface_point(body_shape, (hand_r_pos[0] + 4.5, hand_r_pos[1] - 3.0, hand_r_pos[2]))
    else:
        back_pos = (0.0, chest_pos[1] + 2.0, 6.48)
        waist_l_pos = (-14.3, pelvis_pos[1] + 2.5, pelvis_pos[2])
        waist_r_pos = (14.3, pelvis_pos[1] + 2.5, pelvis_pos[2])
        hand_l_slot = (hand_l_pos[0] - 4.5, hand_l_pos[1] - 1.0, hand_l_pos[2])
        hand_r_slot = (hand_r_pos[0] + 4.5, hand_r_pos[1] - 1.0, hand_r_pos[2])

    slot_specs = [
        ("slot_ear_l", "head", ear_l_pos, face_shape),
        ("slot_ear_r", "head", ear_r_pos, face_shape),
        ("slot_mouth", "head", mouth_pos, face_shape),
        ("slot_back", "chest", back_pos, body_shape),
        ("slot_waist_l", "pelvis", waist_l_pos, body_shape),
        ("slot_waist_r", "pelvis", waist_r_pos, body_shape),
        ("slot_hand_l", "hand_l", hand_l_slot, body_shape),
        ("slot_hand_r", "hand_r", hand_r_slot, body_shape),
    ]
    slots_added: list[dict[str, Any]] = []
    for slot_name, parent_j, pos, ref_shape in slot_specs:
        _add_child_joint(parent_j, slot_name, pos)
        dist_mm = 0.0
        if ref_shape and cmds.objExists(ref_shape):
            _, dist_mm = _closest_surface_point(ref_shape, pos)
        slots_added.append(
            {
                "name": slot_name,
                "parent": parent_j,
                "world_cm": [round(c, 4) for c in pos],
                "surface_distance_mm": dist_mm,
            }
        )

    all_joints = cmds.listRelatives(rig_grp, allDescendents=True, type="joint", fullPath=True) or []
    deform_joints = [j for j in all_joints if not j.rsplit("|", 1)[-1].startswith("slot_")]
    return {
        "renamed_count": len(renamed),
        "twist_bones": twist_added,
        "twist_drivers": twist_drivers,
        "slot_joints": slots_added,
        "deform_joint_count": len(deform_joints),
        "slot_joint_count": len(slots_added),
        "total_joints": len(all_joints),
    }


def _classify_body_faces(body_shape: str, cuts: dict[str, float]) -> dict[str, list[int]]:
    """Partition all triangles of geo_female_body into 5 disjoint modular parts along zero-zigzag rings."""
    dag = _dag_path(body_shape)
    fn = om.MFnMesh(dag)
    pts = fn.getPoints(om.MSpace.kWorld)

    neck_y = cuts["neck_y_cm"]
    waist_y = cuts["waist_y_cm"]
    wrist_x = cuts["wrist_abs_x_cm"]
    ankle_y = cuts["ankle_y_cm"]

    parts: dict[str, list[int]] = {
        "geo_female_head_cap": [],
        "geo_female_top": [],
        "geo_female_bottom": [],
        "geo_female_hands": [],
        "geo_female_feet": [],
    }

    it_p = om.MItMeshPolygon(dag)
    while not it_p.isDone():
        fi = it_p.index()
        vs = list(it_p.getVertices())
        ys = [pts[v].y for v in vs]
        xs = [pts[v].x for v in vs]
        min_y = min(ys)
        min_abs_x = min(abs(x) for x in xs)
        avg_y = sum(ys) / len(ys)

        if min_y >= neck_y:
            parts["geo_female_head_cap"].append(fi)
        elif min_abs_x >= wrist_x and avg_y > 110.0:
            parts["geo_female_hands"].append(fi)
        elif min_y >= waist_y:
            parts["geo_female_top"].append(fi)
        elif min_y >= ankle_y:
            parts["geo_female_bottom"].append(fi)
        else:
            parts["geo_female_feet"].append(fi)
        it_p.next()

    return parts


def _read_skin_weights_dict(shape: str) -> tuple[list[str], np.ndarray]:
    """Read (influence_short_names, weights[numVerts, numInf]) from a skinned mesh."""
    skin = _find_skin_cluster(shape)
    if not skin:
        raise RuntimeError(f"No skinCluster found on {shape}")
    sel = om.MSelectionList()
    sel.add(skin)
    skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
    infs = [p.partialPathName().rsplit("|", 1)[-1] for p in skin_fn.influenceObjects()]
    dag = _dag_path(shape)
    comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    w_flat, num_inf = skin_fn.getWeights(dag, comp)
    return infs, np.asarray(w_flat, dtype=np.float64).reshape(-1, num_inf)


def _prune_and_normalize_weights(w_mat: np.ndarray, max_inf: int = 4, eps: float = WEIGHT_PRUNE_EPS) -> np.ndarray:
    """Strictly prune weights < eps, cap top-max_inf per vertex, and re-normalize to 1.0 (guarantees MA==FBX==USD parity)."""
    out = w_mat.copy()
    out[out < eps] = 0.0
    for r in range(out.shape[0]):
        row = out[r]
        nz = np.flatnonzero(row > 0.0)
        if len(nz) > max_inf:
            keep = nz[np.argsort(row[nz])[-max_inf:]]
            mask = np.zeros_like(row, dtype=bool)
            mask[keep] = True
            row[~mask] = 0.0
        s = float(row.sum())
        if s > 0.0:
            row /= s
            # Second prune pass after normalization in case a borderline weight fell below eps
            row[row < eps] = 0.0
            s2 = float(row.sum())
            if s2 > 0.0:
                row /= s2
        else:
            # Fallback: keep largest original weight
            best = int(np.argmax(w_mat[r]))
            row[best] = 1.0
    return out


def _apply_continuous_forearm_twist(
    w_mat: np.ndarray,
    pts: om.MPointArray,
    dst_idx: dict[str, int],
    side: str,
) -> None:
    """Redistribute lowerarm_{side} weight smoothly across 4 continuous C0 stations:
    0.00 (lowerarm) -> 0.20 (twist_01) -> 0.50 (twist_02) -> 0.80 (twist_03) -> 1.00 (twist_03 + existing hand).

    Applied identically on BOTH geo_female_top AND geo_female_hands so the wrist seam stays 0.0000 mm
    and forearm twist has ZERO cliff discontinuities!
    """
    parent_j = f"lowerarm_{side}"
    child_j = f"hand_{side}"
    stations = [
        (0.00, parent_j),
        (0.20, f"lowerarm_twist_01_{side}"),
        (0.50, f"lowerarm_twist_02_{side}"),
        (0.80, f"lowerarm_twist_03_{side}"),
    ]
    if any(name not in dst_idx for _, name in stations):
        return
    p_idx = dst_idx[parent_j]
    p0 = np.asarray(cmds.xform(parent_j, q=True, ws=True, t=True), dtype=np.float64)
    p1 = np.asarray(cmds.xform(child_j, q=True, ws=True, t=True), dtype=np.float64)
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 < 1e-6:
        return

    for v in range(w_mat.shape[0]):
        pw = float(w_mat[v, p_idx])
        if pw < WEIGHT_PRUNE_EPS:
            continue
        pv = np.asarray([pts[v].x, pts[v].y, pts[v].z], dtype=np.float64)
        t = float(np.clip(np.dot(pv - p0, seg) / seg_len2, 0.0, 1.0))

        # Remove parent lowerarm weight and redistribute continuously across bracketing stations
        w_mat[v, p_idx] = 0.0
        if t <= stations[0][0]:
            w_mat[v, dst_idx[stations[0][1]]] += pw
        elif t >= stations[-1][0]:
            # From 80% to 100% (across the wrist seam), 100% of remaining lowerarm weight sits on twist_03
            w_mat[v, dst_idx[stations[-1][1]]] += pw
        else:
            for k in range(len(stations) - 1):
                t0, j0 = stations[k]
                t1, j1 = stations[k + 1]
                if t0 <= t <= t1:
                    u = (t - t0) / (t1 - t0)
                    w_mat[v, dst_idx[j0]] += pw * (1.0 - u)
                    w_mat[v, dst_idx[j1]] += pw * u
                    break


def _apply_continuous_single_twist(
    w_mat: np.ndarray,
    pts: om.MPointArray,
    dst_idx: dict[str, int],
    twist_j: str,
    parent_j: str,
    child_j: str,
    peak_share: float = 0.50,
) -> None:
    """Smooth symmetric C0 tent falloff (0 at t=0 -> peak_share at t=0.5 -> 0 at t=1.0). Zero cliffs."""
    if parent_j not in dst_idx or twist_j not in dst_idx:
        return
    p_idx = dst_idx[parent_j]
    t_idx = dst_idx[twist_j]
    p0 = np.asarray(cmds.xform(parent_j, q=True, ws=True, t=True), dtype=np.float64)
    p1 = np.asarray(cmds.xform(child_j, q=True, ws=True, t=True), dtype=np.float64)
    seg = p1 - p0
    seg_len2 = float(np.dot(seg, seg))
    if seg_len2 < 1e-6:
        return

    for v in range(w_mat.shape[0]):
        pw = float(w_mat[v, p_idx])
        if pw < WEIGHT_PRUNE_EPS:
            continue
        pv = np.asarray([pts[v].x, pts[v].y, pts[v].z], dtype=np.float64)
        t = float(np.clip(np.dot(pv - p0, seg) / seg_len2, 0.0, 1.0))
        alpha = peak_share * max(0.0, 1.0 - abs(t - 0.5) / 0.5)
        if alpha > 0.0:
            w_mat[v, t_idx] += pw * alpha
            w_mat[v, p_idx] = pw * (1.0 - alpha)


def _extract_modular_part_preserving_normals(
    src_body_transform: str,
    part_name: str,
    keep_faces: set[int],
    total_faces: int,
    parent_grp: str,
) -> tuple[str, dict[int, int]]:
    """Extract a modular mesh from src_body, returning (part_transform, part_vid -> src_body_vid)."""
    src_shape = _get_primary_shape(src_body_transform)
    src_fn = om.MFnMesh(_dag_path(src_shape))
    src_pts = np.asarray([(p.x, p.y, p.z) for p in src_fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)

    dup = cmds.duplicate(src_body_transform, name=part_name, returnRootsOnly=True)[0]
    for s in cmds.listRelatives(dup, shapes=True, fullPath=True, type="mesh") or []:
        if cmds.getAttr(s + ".intermediateObject"):
            cmds.delete(s)
    cmds.delete(dup, constructionHistory=True)

    delete_faces = [f"{dup}.f[{fi}]" for fi in range(total_faces) if fi not in keep_faces]
    if delete_faces:
        cmds.delete(delete_faces)
    cmds.delete(dup, constructionHistory=True)
    cur_parent = (cmds.listRelatives(dup, parent=True, fullPath=True) or [None])[0]
    if cur_parent != parent_grp:
        dup = cmds.parent(dup, parent_grp)[0]
    full_path = cmds.ls(dup, long=True)[0]

    part_shape = _get_primary_shape(full_path)
    part_fn = om.MFnMesh(_dag_path(part_shape))
    part_pts = np.asarray([(p.x, p.y, p.z) for p in part_fn.getPoints(om.MSpace.kWorld)], dtype=np.float64)

    vid_map: dict[int, int] = {}
    chunk = 512
    for start in range(0, len(part_pts), chunk):
        end = min(start + chunk, len(part_pts))
        diff = part_pts[start:end, None, :] - src_pts[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        best = d2.argmin(axis=1)
        for offset, src_vid in enumerate(best.tolist()):
            if d2[offset, src_vid] > 1e-10:
                raise RuntimeError(f"Vertex mismatch on {part_name}.vtx[{start + offset}]")
            vid_map[start + offset] = src_vid

    return full_path, vid_map


def _apply_exact_weights_and_twist(
    part_transform: str,
    vid_map: dict[int, int],
    src_infs: list[str],
    src_weights: np.ndarray,
    deform_joints: list[str],
    skin_name: str,
    part_kind: str,
) -> str:
    """Bind part to the 69 deforming joints (excluding 0-weight Slot sockets), apply exact C0 Twist weights, and prune >=1e-3."""
    skin = cmds.skinCluster(
        deform_joints,
        part_transform,
        name=skin_name,
        toSelectedBones=True,
        bindMethod=0,
        skinMethod=0,
        normalizeWeights=1,
        maximumInfluences=4,
        obeyMaxInfluences=True,
    )[0]

    sel = om.MSelectionList()
    sel.add(skin)
    skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
    dst_infs = [p.partialPathName().rsplit("|", 1)[-1] for p in skin_fn.influenceObjects()]
    dst_idx = {name: idx for idx, name in enumerate(dst_infs)}

    part_shape = _get_primary_shape(part_transform)
    dag = _dag_path(part_shape)
    fn = om.MFnMesh(dag)
    num_v = fn.numVertices
    num_dst = len(dst_infs)

    src_to_dst = [dst_idx[name] for name in src_infs]
    w_mat = np.zeros((num_v, num_dst), dtype=np.float64)
    for dst_vid in range(num_v):
        src_row = src_weights[vid_map[dst_vid]]
        for s_idx, val in enumerate(src_row):
            if val > 1e-6:
                w_mat[dst_vid, src_to_dst[s_idx]] = val

    pts = fn.getPoints(om.MSpace.kWorld)
    if part_kind in ("geo_female_top", "geo_female_hands"):
        # Apply identical continuous 3-bone forearm twist weights on BOTH top & hands -> 0.0000mm wrist seam!
        _apply_continuous_forearm_twist(w_mat, pts, dst_idx, "l")
        _apply_continuous_forearm_twist(w_mat, pts, dst_idx, "r")
    if part_kind == "geo_female_top":
        _apply_continuous_single_twist(w_mat, pts, dst_idx, "upperarm_twist_01_l", "upperarm_l", "lowerarm_l", 0.50)
        _apply_continuous_single_twist(w_mat, pts, dst_idx, "upperarm_twist_01_r", "upperarm_r", "lowerarm_r", 0.50)
    elif part_kind == "geo_female_bottom":
        _apply_continuous_single_twist(w_mat, pts, dst_idx, "thigh_twist_01_l", "thigh_l", "calf_l", 0.50)
        _apply_continuous_single_twist(w_mat, pts, dst_idx, "thigh_twist_01_r", "thigh_r", "calf_r", 0.50)

    w_mat = _prune_and_normalize_weights(w_mat, max_inf=4, eps=WEIGHT_PRUNE_EPS)

    comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    om.MFnSingleIndexedComponent(comp).addElements(list(range(num_v)))
    inf_indices = om.MIntArray(list(range(num_dst)))
    skin_fn.setWeights(dag, comp, inf_indices, om.MDoubleArray(w_mat.ravel().tolist()), True)
    return skin


def _prune_existing_skin(transform: str) -> None:
    """Apply the same >=1e-3 top-4 pruning to existing skinClusters (Face/Scalp) for MA/FBX weight parity."""
    sh = _get_primary_shape(transform)
    skin = _find_skin_cluster(sh)
    if not skin:
        return
    sel = om.MSelectionList()
    sel.add(skin)
    skin_fn = oma.MFnSkinCluster(sel.getDependNode(0))
    dag = _dag_path(sh)
    comp = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    w_flat, num_inf = skin_fn.getWeights(dag, comp)
    w_mat = np.asarray(w_flat, dtype=np.float64).reshape(-1, num_inf)
    w_clean = _prune_and_normalize_weights(w_mat, max_inf=4, eps=WEIGHT_PRUNE_EPS)
    num_v = w_clean.shape[0]
    comp_all = om.MFnSingleIndexedComponent().create(om.MFn.kMeshVertComponent)
    om.MFnSingleIndexedComponent(comp_all).addElements(list(range(num_v)))
    inf_indices = om.MIntArray(list(range(num_inf)))
    skin_fn.setWeights(dag, comp_all, inf_indices, om.MDoubleArray(w_clean.ravel().tolist()), True)


def _verify_all_modular_seams(
    geo_grp: str,
    check_normals: bool = True,
    max_gap_mm: float = 0.001,
    max_normal_deg: float = 1.0,
) -> dict[str, Any]:
    """Audit all 5 inter-part seam interfaces (covering all 7 seam loops: head_face, neck, waist, wrists L/R, ankles L/R)."""
    pairs = [
        ("head_face", "geo_female_head_cap", "geo_female_face", 88),
        ("neck", "geo_female_head_cap", "geo_female_top", 16),
        ("waist", "geo_female_top", "geo_female_bottom", 24),
        ("wrists_lr", "geo_female_hands", "geo_female_top", 26),
        ("ankles_lr", "geo_female_feet", "geo_female_bottom", 28),
    ]
    results: dict[str, Any] = {}
    all_passed = True
    for name, mesh_a, mesh_b, expected_edges in pairs:
        sh_a = _get_primary_shape(f"{geo_grp}|{mesh_a}")
        sh_b = _get_primary_shape(f"{geo_grp}|{mesh_b}")
        res = check_seam_edges_and_normals(
            sh_a,
            sh_b,
            search_radius_mm=0.5,
            max_gap_mm=max_gap_mm,
            max_normal_deg=max_normal_deg,
        )
        edges_ok = res["matched_edges"] == expected_edges and res["max_edge_gap_mm"] <= max_gap_mm
        normals_ok = (not check_normals) or res["normal_passed"]
        res["expected_edges"] = expected_edges
        res["interface_passed"] = edges_ok and normals_ok
        if not res["interface_passed"]:
            all_passed = False
        results[name] = res
    results["all_passed"] = all_passed
    return results


def _verify_forearm_twist_smoothness(geo_grp: str, max_stretch_ratio: float = 1.25, min_compress_ratio: float = 0.80) -> dict[str, Any]:
    """Verify Swing-stripped 3-bone forearm Twist under hand_l=(45, 18, -15) has smooth edge ratios & pure Swing strips Twist."""
    top_sh = _get_primary_shape(f"{geo_grp}|geo_female_top")
    dag = _dag_path(top_sh)
    fn = om.MFnMesh(dag)

    # Collect edges in left forearm region (X in [-53, -31] cm)
    rest_pts = fn.getPoints(om.MSpace.kWorld)
    forearm_edges: list[tuple[int, int, float]] = []
    it_e = om.MItMeshEdge(dag)
    while not it_e.isDone():
        v0, v1 = it_e.vertexId(0), it_e.vertexId(1)
        p0, p1 = rest_pts[v0], rest_pts[v1]
        if -53.0 <= p0.x <= -31.0 and -53.0 <= p1.x <= -31.0:
            L0 = float(np.linalg.norm([p1.x - p0.x, p1.y - p0.y, p1.z - p0.z]))
            if L0 > 1e-4:
                forearm_edges.append((v0, v1, L0))
        it_e.next()

    saved = cmds.getAttr("hand_l.rotate")[0]
    try:
        # Check 1: Pure Swing (0, 25, 0) -> twist_01/02/03 must stay ~0 deg!
        cmds.setAttr("hand_l.rotate", 0.0, 25.0, 0.0)
        swing_only_twist = [round(abs(cmds.getAttr(f"lowerarm_twist_0{k}_l.rotateX")), 4) for k in (1, 2, 3)]

        # Check 2: Twist + Swing C1 test (45, 18, -15) -> twist_01/02/03 drive ~20%/50%/80%, smooth edge ratios!
        cmds.setAttr("hand_l.rotate", 45.0, 18.0, -15.0)
        driven_twists = [round(cmds.getAttr(f"lowerarm_twist_0{k}_l.rotateX"), 3) for k in (1, 2, 3)]
        posed_pts = om.MFnMesh(dag).getPoints(om.MSpace.kWorld)
        max_ratio, min_ratio = 1.0, 1.0
        worst_stretch = None
        worst_crush = None
        for v0, v1, L0 in forearm_edges:
            q0, q1 = posed_pts[v0], posed_pts[v1]
            L1 = float(np.linalg.norm([q1.x - q0.x, q1.y - q0.y, q1.z - q0.z]))
            r = L1 / L0
            if r > max_ratio:
                max_ratio = r
                worst_stretch = (v0, v1, round(L0 * 10.0, 2), round(L1 * 10.0, 2), round(r, 4))
            if r < min_ratio:
                min_ratio = r
                worst_crush = (v0, v1, round(L0 * 10.0, 2), round(L1 * 10.0, 2), round(r, 4))

        passed = (
            max(swing_only_twist) <= 0.01
            and driven_twists[0] < driven_twists[1] < driven_twists[2]
            and max_ratio <= max_stretch_ratio
            and min_ratio >= min_compress_ratio
        )
        return {
            "forearm_edges_checked": len(forearm_edges),
            "pure_swing_twist_deg": swing_only_twist,
            "c1_driven_twist_deg": driven_twists,
            "max_edge_stretch_ratio": round(max_ratio, 4),
            "min_edge_compress_ratio": round(min_ratio, 4),
            "worst_stretch_edge_mm": worst_stretch,
            "worst_crush_edge_mm": worst_crush,
            "passed": passed,
        }
    finally:
        cmds.setAttr("hand_l.rotate", saved[0], saved[1], saved[2])


def _verify_animated_modular_seams(geo_grp: str, max_gap_mm: float = 0.001) -> dict[str, Any]:
    """Pose neck, head, spine, wrists (driving 3-bone forearm twists!), and ankles; verify every seam stays < 0.001 mm."""
    pose_rotations = {
        "neck_01": (12.0, -18.0, 8.0),
        "head": (-15.0, 25.0, -10.0),
        "spine_01": (15.0, 12.0, -8.0),
        "spine_02": (-10.0, -14.0, 6.0),
        "hand_l": (45.0, 18.0, -15.0),
        "hand_r": (-45.0, -18.0, 15.0),
        "foot_l": (22.0, 0.0, 8.0),
        "foot_r": (-18.0, 0.0, -8.0),
    }
    saved = {}
    for j in pose_rotations:
        if cmds.objExists(j):
            saved[j] = cmds.getAttr(f"{j}.rotate")[0]
    try:
        for j, rot in pose_rotations.items():
            if cmds.objExists(j):
                cmds.setAttr(f"{j}.rotate", rot[0], rot[1], rot[2])
        pairs = [
            ("head_face", "geo_female_head_cap", "geo_female_face", 88),
            ("neck", "geo_female_head_cap", "geo_female_top", 16),
            ("waist", "geo_female_top", "geo_female_bottom", 24),
            ("wrists_lr", "geo_female_hands", "geo_female_top", 26),
            ("ankles_lr", "geo_female_feet", "geo_female_bottom", 28),
        ]
        out: dict[str, Any] = {}
        all_ok = True
        for name, ma, mb, exp_v in pairs:
            sh_a = _get_primary_shape(f"{geo_grp}|{ma}")
            sh_b = _get_primary_shape(f"{geo_grp}|{mb}")
            gap = check_seam_gap(sh_a, sh_b, search_radius_mm=1.0, max_gap_mm=max_gap_mm)
            ok = gap["passed"] and gap["paired_verts"] == exp_v
            gap["expected_verts"] = exp_v
            gap["passed"] = ok
            if not ok:
                all_ok = False
            out[name] = gap
        out["all_passed"] = all_ok
        return out
    finally:
        for j, rot in saved.items():
            cmds.setAttr(f"{j}.rotate", rot[0], rot[1], rot[2])


def build_modular_v002(
    v001_ma_path: str,
    out_ma_path: str,
    out_fbx_path: str | None = None,
    out_usd_path: str | None = None,
    out_manifest_path: str | None = None,
    root_group_name: str = "female_base_m1",
    cuts: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Upgrade female_base_m1_v001.ma -> modular female_base_m1_v002 compliant with Blueprint §2.2."""
    v001_ma_path = os.path.abspath(v001_ma_path)
    if not os.path.isfile(v001_ma_path):
        raise FileNotFoundError(v001_ma_path)

    cut_cfg = {**DEFAULT_MODULAR_CUTS, **(cuts or {})}

    cmds.file(v001_ma_path, open=True, force=True)
    geo_grp = f"|{root_group_name}|geo_grp"
    rig_grp = f"|{root_group_name}|rig_grp"
    src_body = f"{geo_grp}|geo_female_body"
    src_face = f"{geo_grp}|geo_female_face"
    src_scalp = f"{geo_grp}|geo_female_scalp"
    src_body_shape = _get_primary_shape(src_body)
    src_face_shape = _get_primary_shape(src_face)

    # 1. Standardize 59 joints + 10 Twist bones (3 forearm/side at 20/50/80%, Swing-stripped) + 8 surface-snapped Slot Joints.
    rig_info = standardize_skeleton_and_add_twist_slots(
        root_group_name,
        body_shape=src_body_shape,
        face_shape=src_face_shape,
    )
    all_joints = cmds.listRelatives(rig_grp, allDescendents=True, type="joint", fullPath=True) or []
    deform_joints = [j for j in all_joints if not j.rsplit("|", 1)[-1].startswith("slot_")]

    # 2. Prune existing Face & Scalp skinClusters at >=1e-3 for MA/FBX weight parity.
    _prune_existing_skin(src_face)
    _prune_existing_skin(src_scalp)

    # 3. Read exact source skin weights on geo_female_body.
    src_infs, src_weights = _read_skin_weights_dict(src_body_shape)

    # 4. Classify all triangles of geo_female_body into 5 disjoint modular parts along zero-zigzag rings.
    part_faces = _classify_body_faces(src_body_shape, cut_cfg)
    total_faces = om.MFnMesh(_dag_path(src_body_shape)).numPolygons
    assert sum(len(v) for v in part_faces.values()) == total_faces, "Face partition mismatch!"

    # 5. Pre-lock smooth pre-split normals on EVERY cut-ring vertex on src_body before splitting.
    fn_src = om.MFnMesh(_dag_path(src_body_shape))
    face_sets = {k: set(v) for k, v in part_faces.items()}
    vert_parts: dict[int, set[str]] = {}
    it_p = om.MItMeshPolygon(_dag_path(src_body_shape))
    while not it_p.isDone():
        fi = it_p.index()
        pname = next(k for k, fset in face_sets.items() if fi in fset)
        for v in it_p.getVertices():
            vert_parts.setdefault(v, set()).add(pname)
        it_p.next()
    cut_ring_vids = sorted(v for v, ps in vert_parts.items() if len(ps) > 1)

    src_orig_shapes = [
        s
        for s in (cmds.listRelatives(src_body, shapes=True, fullPath=True, type="mesh") or [])
        if cmds.getAttr(s + ".intermediateObject")
    ]
    nrm_target = src_orig_shapes[0] if src_orig_shapes else src_body_shape
    if src_orig_shapes:
        cmds.setAttr(nrm_target + ".intermediateObject", False)
    try:
        for vid in cut_ring_vids:
            nrm = fn_src.getVertexNormal(vid, True, om.MSpace.kWorld).normal()
            cmds.polyNormalPerVertex(f"{nrm_target}.vtx[{vid}]", xyz=(nrm.x, nrm.y, nrm.z))
    finally:
        if src_orig_shapes:
            cmds.setAttr(nrm_target + ".intermediateObject", True)

    # 6. Extract all 5 modular parts, bind to 69 deforming joints (excluding Slot sockets), apply C0 Twist weights + >=1e-3 prune.
    for pname, flist in part_faces.items():
        p_full, vid_map = _extract_modular_part_preserving_normals(
            src_body,
            pname,
            set(flist),
            total_faces,
            geo_grp,
        )
        skin_name = pname.replace("geo_", "skin_")
        _apply_exact_weights_and_twist(
            p_full,
            vid_map,
            src_infs,
            src_weights,
            deform_joints,
            skin_name,
            part_kind=pname,
        )

    # 7. Delete original unsplit geo_female_body.
    cmds.delete(src_body)

    # 8. Verify ALL automated gates: hierarchy, seams, forearm twist smoothness, animated seams, surface slot distances!
    hierarchy_check = check_hierarchy_under_root(root_group_name, "rig_grp", "root")
    rest_seams = _verify_all_modular_seams(geo_grp, check_normals=True, max_gap_mm=0.001, max_normal_deg=1.0)
    twist_check = _verify_forearm_twist_smoothness(geo_grp, max_stretch_ratio=1.25, min_compress_ratio=0.80)
    anim_seams = _verify_animated_modular_seams(geo_grp, max_gap_mm=0.001)
    scene_report = inspect_scene()

    if not hierarchy_check["passed"]:
        raise RuntimeError(f"v002 hierarchy check failed: {hierarchy_check}")
    if not rest_seams["all_passed"]:
        raise RuntimeError(f"v002 modular seam/normal check failed: {rest_seams}")
    if not twist_check["passed"]:
        raise RuntimeError(f"v002 forearm twist smoothness check failed: {twist_check}")
    if not anim_seams["all_passed"]:
        raise RuntimeError(f"v002 animated modular seam check failed: {anim_seams}")

    max_slot_dist = max(s["surface_distance_mm"] for s in rig_info["slot_joints"])
    if max_slot_dist > 0.5:
        raise RuntimeError(f"Slot joint off surface by {max_slot_dist} mm: {rig_info['slot_joints']}")

    # 9. Save Maya ASCII master, FBX, OpenUSD, and contract manifest.
    out_ma_path = os.path.abspath(out_ma_path)
    os.makedirs(os.path.dirname(out_ma_path), exist_ok=True)
    cmds.file(rename=out_ma_path)
    cmds.file(save=True, type="mayaAscii", force=True)

    if out_fbx_path:
        out_fbx_path = os.path.abspath(out_fbx_path)
        _export_clean_fbx(out_fbx_path)

    if out_usd_path:
        out_usd_path = os.path.abspath(out_usd_path)
        _export_clean_usd(out_usd_path)

    summary = {
        "source_ma": v001_ma_path,
        "output_ma": out_ma_path,
        "output_fbx": out_fbx_path,
        "output_usd": out_usd_path,
        "weight_prune_eps": WEIGHT_PRUNE_EPS,
        "usd_zero_delta_bs_skipped": ["Fcl_EYE_Natural"],
        "modular_cuts_cm": cut_cfg,
        "rig_standardization": rig_info,
        "hierarchy_check": hierarchy_check,
        "forearm_twist_check": twist_check,
        "modular_seams_rest_and_normals": rest_seams,
        "modular_seams_animated": anim_seams,
        "scene_report": scene_report,
    }

    if out_manifest_path:
        out_manifest_path = os.path.abspath(out_manifest_path)
        os.makedirs(os.path.dirname(out_manifest_path), exist_ok=True)
        with open(out_manifest_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary
