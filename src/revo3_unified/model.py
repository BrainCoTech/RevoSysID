"""MuJoCo MjModel builder for BrainCo REVO3 Ultra21 (`IMPLICITFAST` + aligned HW limits)."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
from typing import Sequence
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .constants import DEFAULT_GRAVITY, HW_LIMITS_DEG, POLICY_JOINT_NAMES
from .paths import default_xml_path


def compile_revo3_model(
    xml_path: Path | str | None = None,
    *,
    side: str = "right",
    align_hw_limits: bool = True,
    dt: float = 0.002,
    gravity: np.ndarray | list[float] | None = None,
    iterations: int = 12,
    ls_iterations: int = 20,
    keep_joints: Sequence[str] | None = None,
) -> mujoco.MjModel:
    """Compile the passive BrainCo REVO3 MJCF with `IMPLICITFAST`-ready general actuators.

    When `keep_joints` is provided (e.g. a single finger's joints), disjoint kinematic
    branches and unreferenced mesh assets are pruned, producing a machine-precision
    (< 1.5e-14 rad) equivalent single-finger `MjModel` (`nv = 4..5` instead of `21`)
    for >2x faster C-batch fitting.
    """
    src_xml = default_xml_path(side) if xml_path is None else Path(xml_path).expanduser().resolve(strict=True)
    tree = ET.parse(src_xml)
    root = tree.getroot()

    # Resolve compiler meshdir/texturedir cleanly to absolute paths for in-memory / temp compilation
    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", str((src_xml.parent / comp.get("meshdir", ".")).resolve()))
    comp.set("texturedir", str((src_xml.parent / comp.get("texturedir", ".")).resolve()))

    if keep_joints is not None:
        keep_set = set(keep_joints)
        for parent in list(root.iter()):
            for child in list(parent):
                if child.tag == "body":
                    b_joints = {j.get("name") for j in child.iter("joint") if j.get("name")}
                    if b_joints and b_joints.isdisjoint(keep_set):
                        parent.remove(child)
        used_meshes = {g.get("mesh") for g in root.iter("geom") if g.get("mesh")}
        asset_el = root.find("asset")
        if asset_el is not None:
            for child in list(asset_el):
                if child.tag == "mesh" and child.get("name") not in used_meshes:
                    asset_el.remove(child)
        act_jnames = [jn for jn in POLICY_JOINT_NAMES if jn in keep_set]
        for jn in keep_joints:
            if jn not in act_jnames:
                act_jnames.append(jn)
    else:
        act_jnames = list(POLICY_JOINT_NAMES)

    # Remove any pre-existing actuator/tendon blocks and attach canonical affine PD general actuators
    for tag in ("actuator", "tendon"):
        old = root.find(tag)
        if old is not None:
            root.remove(old)

    act_el = ET.SubElement(root, "actuator")
    for jname in act_jnames:
        lo_r, hi_r = (math.radians(v) for v in HW_LIMITS_DEG[jname])
        ET.SubElement(
            act_el,
            "general",
            name=f"{jname}_actuator",
            joint=jname,
            biastype="affine",
            gainprm="2.0 0 0",
            biasprm="0 -2.0 -0.1",
            ctrllimited="false",
            forcelimited="false",
        )

    if align_hw_limits:
        for j_el in root.iter("joint"):
            jn = j_el.get("name")
            if jn in HW_LIMITS_DEG:
                lo_r, hi_r = (math.radians(v) for v in HW_LIMITS_DEG[jn])
                j_el.set("limited", "true")
                j_el.set("range", f"{lo_r:.8f} {hi_r:.8f}")

    xml_str = ET.tostring(root, encoding="unicode")
    model = mujoco.MjModel.from_xml_string(xml_str)
    model.opt.timestep = float(dt)
    model.opt.iterations = int(iterations)
    model.opt.ls_iterations = int(ls_iterations)
    model.opt.integrator = int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    model.opt.solver = int(mujoco.mjtSolver.mjSOL_NEWTON)
    model.opt.gravity[:] = DEFAULT_GRAVITY if gravity is None else np.asarray(gravity, dtype=np.float64)
    return model


def build_model_index(
    model: mujoco.MjModel,
    joint_names: list[str] | tuple[str, ...] = POLICY_JOINT_NAMES,
) -> dict[str, np.ndarray]:
    """Return MuJoCo joint, actuator, qpos, and dof index arrays aligned to `joint_names`."""
    jids_l: list[int] = []
    aids_l: list[int] = []
    for n in joint_names:
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n))
        if jid < 0:
            raise ValueError(f"Joint {n!r} not found in MuJoCo MjModel")
        aid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_actuator"))
        if aid < 0:
            raise ValueError(f"Actuator {n + '_actuator'!r} not found in MuJoCo MjModel")
        jids_l.append(jid)
        aids_l.append(aid)
    jids = np.asarray(jids_l, dtype=np.int32)
    aids = np.asarray(aids_l, dtype=np.int32)
    qpos_adr = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int32)
    dof_adr = np.array([model.jnt_dofadr[j] for j in jids], dtype=np.int32)
    return {"jids": jids, "aids": aids, "qpos_adr": qpos_adr, "dof_adr": dof_adr}
