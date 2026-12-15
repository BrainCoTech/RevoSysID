"""Cross-platform 3D Dual-Hand MuJoCo Renderer (Desired Ghost + Real Feedback + 3D Trails) & 2D Strip Chart for PySide6."""
from __future__ import annotations

from collections import deque
import math
import os
from pathlib import Path
import sys
import time
from typing import Sequence
import xml.etree.ElementTree as ET


def ensure_mujoco_gl_env(*, warn_missing_xcb: bool = False) -> None:
    """Configure working OpenGL and Qt platform backends on Linux BEFORE `import mujoco` freezes `GLContext`."""
    if not sys.platform.startswith("linux"):
        return
    if not os.environ.get("QT_QPA_PLATFORM"):
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
        elif os.environ.get("DISPLAY"):
            import ctypes.util

            meipass = getattr(sys, "_MEIPASS", "")
            bundled_xcb = bool(
                meipass
                and any(
                    (Path(meipass) / rel / "libxcb-cursor.so.0").is_file()
                    for rel in (".", "PySide6/Qt/lib")
                )
            )
            if not bundled_xcb:
                try:
                    import importlib.util

                    spec = importlib.util.find_spec("PySide6")
                    if spec and spec.origin:
                        qt_lib = Path(spec.origin).resolve().parent / "Qt" / "lib" / "libxcb-cursor.so.0"
                        bundled_xcb = qt_lib.is_file()
                except Exception:
                    pass
            if not bundled_xcb and ctypes.util.find_library("xcb-cursor") is None:
                if os.environ.get("WAYLAND_DISPLAY"):
                    os.environ["QT_QPA_PLATFORM"] = "wayland"
                elif warn_missing_xcb:
                    sys.stderr.write(
                        "[提示] 当前 Ubuntu 缺少 libxcb-cursor0 (Qt6 X11 依赖)，请执行一次: sudo apt install -y libxcb-cursor0\n"
                    )
    if not os.environ.get("MUJOCO_GL"):
        qpa = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
        headless = qpa in ("offscreen", "minimal") or (
            not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")
        )
        if headless:
            os.environ["MUJOCO_GL"] = "egl"


ensure_mujoco_gl_env()

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint, QRectF, Qt  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QWidget  # noqa: E402

from .constants import DOF, FINGER_ORDER, HW_LIMITS_DEG, POLICY_JOINT_NAMES  # noqa: E402
from .paths import default_xml_path  # noqa: E402

FINGERTIP_BODY_NAMES: tuple[str, ...] = (
    "right_little_tip_Link",
    "right_ring_tip_Link",
    "right_middle_tip_Link",
    "right_index_tip_Link",
    "right_thumb_tip_Link",
)

CAMERA_PRESETS: dict[str, tuple[float, float, float, tuple[float, float, float]]] = {
    "iso": (132.0, -16.0, 0.345, (0.004, 0.002, 0.108)),
    "palm": (90.0, -6.0, 0.335, (0.005, 0.000, 0.108)),
    "thumb": (52.0, -14.0, 0.250, (0.010, 0.032, 0.090)),
    "side": (2.0, -10.0, 0.345, (0.005, 0.002, 0.108)),
    "top": (90.0, -82.0, 0.335, (0.006, 0.004, 0.112)),
}


def compile_visual_hand_model(xml_path: Path | str | None = None) -> tuple[mujoco.MjModel, dict[str, np.ndarray]]:
    """Compile the REVO3 right-hand MJCF enriched with studio 3-point lighting, skybox, and reference grid."""
    src_xml = default_xml_path("right") if xml_path is None else Path(xml_path).expanduser().resolve(strict=True)
    tree = ET.parse(src_xml)
    root = tree.getroot()

    comp = root.find("compiler")
    if comp is None:
        comp = ET.SubElement(root, "compiler")
    comp.set("meshdir", (src_xml.parent / comp.get("meshdir", ".")).resolve().as_posix())
    comp.set("texturedir", (src_xml.parent / comp.get("texturedir", ".")).resolve().as_posix())

    # Studio visual settings (headlight + offscreen multisampling)
    old_vis = root.find("visual")
    if old_vis is not None:
        root.remove(old_vis)
    vis_el = ET.SubElement(root, "visual")
    ET.SubElement(
        vis_el,
        "headlight",
        ambient="0.34 0.36 0.40",
        diffuse="0.56 0.58 0.62",
        specular="0.22 0.25 0.30",
        active="1",
    )
    ET.SubElement(vis_el, "quality", shadowsize="2048", offsamples="2")
    ET.SubElement(vis_el, "global", offwidth="1920", offheight="1200")
    ET.SubElement(vis_el, "rgba", haze="0.06 0.08 0.12 1")

    asset_el = root.find("asset")
    if asset_el is None:
        asset_el = ET.SubElement(root, "asset")
    ET.SubElement(
        asset_el,
        "texture",
        name="revo3_studio_sky",
        type="skybox",
        builtin="gradient",
        rgb1="0.12 0.16 0.23",
        rgb2="0.04 0.05 0.08",
        width="512",
        height="512",
    )
    ET.SubElement(
        asset_el,
        "texture",
        name="revo3_floor_tex",
        type="2d",
        builtin="checker",
        rgb1="0.09 0.11 0.16",
        rgb2="0.07 0.09 0.13",
        mark="edge",
        markrgb="0.16 0.21 0.29",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset_el,
        "material",
        name="revo3_floor_mat",
        texture="revo3_floor_tex",
        texrepeat="12 12",
        texuniform="true",
        reflectance="0.08",
        rgba="1 1 1 0.85",
    )

    wb = root.find("worldbody")
    if wb is None:
        wb = ET.SubElement(root, "worldbody")
    ET.SubElement(
        wb,
        "light",
        name="studio_key_light",
        directional="true",
        castshadow="false",
        pos="0.35 0.30 0.55",
        dir="-0.55 -0.45 -0.70",
        diffuse="0.68 0.70 0.74",
        specular="0.28 0.30 0.34",
    )
    ET.SubElement(
        wb,
        "light",
        name="studio_rim_light",
        directional="true",
        castshadow="false",
        pos="-0.35 -0.25 0.40",
        dir="0.60 0.40 -0.68",
        diffuse="0.32 0.38 0.48",
        specular="0.14 0.18 0.24",
    )
    ET.SubElement(
        wb,
        "geom",
        name="studio_floor_grid",
        type="plane",
        pos="0 0 -0.015",
        size="0.35 0.35 0.01",
        material="revo3_floor_mat",
        contype="0",
        conaffinity="0",
        group="0",
    )

    for j_el in root.iter("joint"):
        jn = j_el.get("name")
        if jn in HW_LIMITS_DEG:
            lo_r, hi_r = (math.radians(v) for v in HW_LIMITS_DEG[jn])
            j_el.set("limited", "true")
            j_el.set("range", f"{lo_r:.8f} {hi_r:.8f}")

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    jids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in POLICY_JOINT_NAMES], dtype=np.int32)
    qpos_adr = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int32)
    joint_body_ids = np.array([model.jnt_bodyid[j] for j in jids], dtype=np.int32)
    tip_body_ids = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in FINGERTIP_BODY_NAMES],
        dtype=np.int32,
    )
    return model, {
        "jids": jids,
        "qpos_adr": qpos_adr,
        "joint_body_ids": joint_body_ids,
        "tip_body_ids": tip_body_ids,
    }


class MuJoCoDualHandViewport(QWidget):
    """Interactive 3D viewport rendering Real Hardware Feedback Hand + Desired Ghost Hand + 3D Fingertip Trails."""

    def __init__(self, xml_path: Path | str | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(460, 340)
        self.setMouseTracking(True)

        ensure_mujoco_gl_env()
        self.model, self._idx = compile_visual_hand_model(xml_path)
        self.data_real = mujoco.MjData(self.model)
        self.data_des = mujoco.MjData(self.model)

        self.q_real = np.zeros(DOF, dtype=np.float64)
        self.q_des = np.zeros(DOF, dtype=np.float64)
        self.effort_a = np.zeros(DOF, dtype=np.float64)

        self.view_mode: str = "overlay"  # "overlay" | "split" | "feedback_only" | "desired_only"
        self.show_ghost: bool = True
        self.show_trails: bool = True
        self.thermal_tint: bool = True
        self.source_label: str = "离线待机"

        self._trail_des: list[deque[np.ndarray]] = [deque(maxlen=55) for _ in range(len(FINGERTIP_BODY_NAMES))]
        self._trail_real: list[deque[np.ndarray]] = [deque(maxlen=55) for _ in range(len(FINGERTIP_BODY_NAMES))]
        self._last_trail_push_t: float = 0.0

        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, self.cam)
        self.opt = mujoco.MjvOption()
        mujoco.mjv_defaultOption(self.opt)
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]  # groups 0..2 visible, collision hulls (group 3) hidden
        self.pert = mujoco.MjvPerturb()
        self.current_preset: str = "iso"
        self.set_camera_preset("iso")

        # Map each body_id to closest actuated policy joint index for optional thermal load coloring
        self._body_to_joint: dict[int, int] = {}
        jb_map = {int(bid): ji for ji, bid in enumerate(self._idx["joint_body_ids"])}
        for bid in range(1, int(self.model.nbody)):
            cur = bid
            while cur > 0:
                if cur in jb_map:
                    self._body_to_joint[bid] = jb_map[cur]
                    break
                cur = int(self.model.body_parentid[cur])

        self._renderer: mujoco.Renderer | None = None
        self._fallback_scene = mujoco.MjvScene(self.model, maxgeom=16)
        self._ren_w: int = 0
        self._ren_h: int = 0
        self._gl_error: str | None = None
        self._last_rgb: np.ndarray | None = None
        self._cached_pixmap: QPixmap | None = None
        self._pose_rev: int = 1
        self._cached_render_key: tuple[Any, ...] | None = None
        self._last_drag_pos: QPoint | None = None
        self._drag_btn: Qt.MouseButton = Qt.MouseButton.NoButton
        self._fps_ema: float = 30.0
        self._last_paint_t: float = time.perf_counter()

        self._sync_mjdata()

    def mark_dirty(self) -> None:
        self._pose_rev += 1
        self._cached_render_key = None
        self._cached_pixmap = None

    def close_gl(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None

    def set_camera_preset(self, preset: str) -> None:
        az, el, dist, look = CAMERA_PRESETS.get(preset, CAMERA_PRESETS["iso"])
        self.current_preset = preset
        self.cam.type = int(mujoco.mjtCamera.mjCAMERA_FREE)
        self.cam.azimuth = az
        self.cam.elevation = el
        self.cam.distance = dist
        self.cam.lookat[:] = look
        self.update()

    def clear_trails(self) -> None:
        for dq in self._trail_des:
            dq.clear()
        for dq in self._trail_real:
            dq.clear()
        self.mark_dirty()
        self.update()

    def update_poses(
        self,
        q_des_policy: np.ndarray,
        q_real_policy: np.ndarray,
        effort_policy: np.ndarray | None = None,
        *,
        record_trail: bool = True,
        source_label: str | None = None,
    ) -> None:
        """Update desired & feedback 21-DoF poses (in `POLICY_JOINT_NAMES` order, radians) and schedule repaint."""
        q_des_new = np.asarray(q_des_policy, dtype=np.float64).reshape(DOF)
        q_real_new = np.asarray(q_real_policy, dtype=np.float64).reshape(DOF)
        eff_new = np.asarray(effort_policy, dtype=np.float64).reshape(DOF) if effort_policy is not None else None

        pose_changed = not (np.allclose(q_des_new, self.q_des, atol=1e-6) and np.allclose(q_real_new, self.q_real, atol=1e-6))
        eff_changed = eff_new is not None and not np.allclose(eff_new, self.effort_a, atol=1e-4)
        lbl_changed = source_label is not None and source_label != self.source_label

        if pose_changed:
            self.q_des = q_des_new.copy()
            self.q_real = q_real_new.copy()
            self._sync_mjdata()
        if eff_new is not None and eff_changed:
            self.effort_a = eff_new.copy()
        if lbl_changed and source_label is not None:
            self.source_label = source_label

        trail_added = False
        now = time.perf_counter()
        if record_trail and (now - self._last_trail_push_t >= 0.030):
            self._last_trail_push_t = now
            tip_ids = self._idx["tip_body_ids"]
            for i, bid in enumerate(tip_ids):
                if bid >= 0:
                    p_d = self.data_des.xpos[bid]
                    p_r = self.data_real.xpos[bid]
                    if not self._trail_des[i] or float(np.linalg.norm(p_d - self._trail_des[i][-1])) > 8e-4:
                        self._trail_des[i].append(p_d.copy())
                        trail_added = True
                    if not self._trail_real[i] or float(np.linalg.norm(p_r - self._trail_real[i][-1])) > 8e-4:
                        self._trail_real[i].append(p_r.copy())
                        trail_added = True

        if pose_changed or (eff_changed and self.thermal_tint) or trail_added:
            self.mark_dirty()
        if pose_changed or eff_changed or lbl_changed or trail_added:
            self.update()

    def _sync_mjdata(self) -> None:
        qadr = self._idx["qpos_adr"]
        lo = self.model.jnt_range[self._idx["jids"], 0]
        hi = self.model.jnt_range[self._idx["jids"], 1]
        self.data_real.qpos[qadr] = np.clip(self.q_real, lo - 0.08, hi + 0.08)
        self.data_des.qpos[qadr] = np.clip(self.q_des, lo - 0.08, hi + 0.08)
        mujoco.mj_forward(self.model, self.data_real)
        mujoco.mj_forward(self.model, self.data_des)

    @staticmethod
    def _rebind_linux_mujoco_gl(backend: str) -> None:
        os.environ["MUJOCO_GL"] = backend
        if backend in ("egl", "osmesa"):
            os.environ["PYOPENGL_PLATFORM"] = backend
        else:
            os.environ.pop("PYOPENGL_PLATFORM", None)
        for mod_key in list(sys.modules):
            if mod_key.startswith(("OpenGL", "mujoco.egl", "mujoco.osmesa")):
                sys.modules.pop(mod_key, None)

        import mujoco.rendering.classic.gl_context as mj_glc
        import mujoco.rendering.classic.renderer as mj_ren

        if backend == "egl":
            from mujoco.egl import GLContext as NewCtx
        elif backend == "osmesa":
            from mujoco.osmesa import GLContext as NewCtx
        else:
            from mujoco.glfw import GLContext as NewCtx
        mj_glc.GLContext = NewCtx
        mj_ren.GLContext = NewCtx

    def _ensure_renderer(self, w: int, h: int) -> mujoco.Renderer | None:
        w = max(64, min(int(w), 1920))
        h = max(64, min(int(h), 1200))
        qw = min(((w + 7) // 8) * 8, 1920)
        qh = min(((h + 7) // 8) * 8, 1200)
        if self._renderer is not None and (qw, qh) == (self._ren_w, self._ren_h):
            return self._renderer
        self.close_gl()
        candidates: list[str | None] = [None]
        if sys.platform.startswith("linux") and os.environ.get("MUJOCO_GL") != "egl":
            candidates.append("egl")
        for backend in candidates:
            try:
                if backend is not None:
                    self._rebind_linux_mujoco_gl(backend)
                self._renderer = mujoco.Renderer(self.model, height=qh, width=qw)
                self._ren_w, self._ren_h = qw, qh
                self._gl_error = None
                return self._renderer
            except Exception as exc:
                self._gl_error = f"{backend or 'default'}: {exc}"
        return None

    def _append_capsule(self, scene: mujoco.MjvScene, p0: np.ndarray, p1: np.ndarray, radius: float, rgba: Sequence[float]) -> None:
        if scene.ngeom >= scene.maxgeom - 2:
            return
        if float(np.linalg.norm(p1 - p0)) < 2e-4:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            np.zeros(3, dtype=np.float64),
            np.zeros(3, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.asarray(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), float(radius), p0, p1)
        scene.ngeom += 1

    def _append_sphere(self, scene: mujoco.MjvScene, pos: np.ndarray, radius: float, rgba: Sequence[float]) -> None:
        if scene.ngeom >= scene.maxgeom - 2:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            g,
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            np.array([radius, 0.0, 0.0], dtype=np.float64),
            np.asarray(pos, dtype=np.float64),
            np.eye(3, dtype=np.float64).ravel(),
            np.asarray(rgba, dtype=np.float32),
        )
        scene.ngeom += 1

    def _tint_real_geoms(self, scene: mujoco.MjvScene, n_base: int) -> None:
        if not self.thermal_tint:
            return
        err_deg = np.abs(np.rad2deg(self.q_des - self.q_real))
        cur_abs = np.abs(self.effort_a)
        for gi in range(n_base):
            g = scene.geoms[gi]
            if int(g.objtype) != int(mujoco.mjtObj.mjOBJ_GEOM):
                continue
            gid = int(g.objid)
            if gid < 0 or gid >= self.model.ngeom:
                continue
            bid = int(self.model.geom_bodyid[gid])
            ji = self._body_to_joint.get(bid)
            if ji is None:
                continue
            heat = min(1.0, max(float(cur_abs[ji]) / 0.55, float(err_deg[ji]) / 18.0))
            if heat > 0.08:
                # Blend subtly toward warm amber/coral under heavy motor load or tracking error
                base = g.rgba[:3].copy()
                warm = np.array([0.98, 0.44 - 0.22 * heat, 0.16], dtype=np.float32)
                mix = 0.55 * heat
                g.rgba[:3] = (1.0 - mix) * base + mix * warm

    def _add_trails_and_markers(self, scene: mujoco.MjvScene, *, include_des: bool, include_real: bool) -> None:
        tip_ids = self._idx["tip_body_ids"]
        for i, bid in enumerate(tip_ids):
            if bid < 0:
                continue
            p_d = self.data_des.xpos[bid]
            p_r = self.data_real.xpos[bid]
            if include_des:
                self._append_sphere(scene, p_d, 0.0028, (0.10, 0.86, 1.00, 0.85))
            if include_real:
                self._append_sphere(scene, p_r, 0.0026, (0.20, 0.92, 0.60, 0.92))
            if include_des and include_real and float(np.linalg.norm(p_d - p_r)) > 0.0025:
                self._append_capsule(scene, p_r, p_d, 0.0011, (0.98, 0.42, 0.52, 0.85))

            if self.show_trails:
                if include_des and len(self._trail_des[i]) >= 2:
                    pts = list(self._trail_des[i])
                    n_seg = len(pts) - 1
                    for k in range(n_seg):
                        alpha = 0.18 + 0.72 * ((k + 1) / n_seg)
                        self._append_capsule(scene, pts[k], pts[k + 1], 0.0013, (0.13, 0.83, 0.98, alpha))
                if include_real and len(self._trail_real[i]) >= 2:
                    pts = list(self._trail_real[i])
                    n_seg = len(pts) - 1
                    for k in range(n_seg):
                        alpha = 0.18 + 0.76 * ((k + 1) / n_seg)
                        self._append_capsule(scene, pts[k], pts[k + 1], 0.0014, (0.20, 0.88, 0.56, alpha))

    def _render_single(self, renderer: mujoco.Renderer, mode: str) -> np.ndarray:
        if mode == "desired_only":
            renderer.update_scene(self.data_des, camera=self.cam, scene_option=self.opt)
            n0 = renderer.scene.ngeom
            for gi in range(n0):
                g = renderer.scene.geoms[gi]
                if int(g.objtype) == int(mujoco.mjtObj.mjOBJ_GEOM) and int(self.model.geom_bodyid[int(g.objid)]) > 1:
                    g.rgba[:3] = 0.35 * g.rgba[:3] + np.array([0.08, 0.54, 0.65], dtype=np.float32)
            self._add_trails_and_markers(renderer.scene, include_des=True, include_real=False)
            return renderer.render().copy()

        renderer.update_scene(self.data_real, camera=self.cam, scene_option=self.opt)
        n_real = renderer.scene.ngeom
        self._tint_real_geoms(renderer.scene, n_real)

        want_ghost = (mode == "overlay") and self.show_ghost
        if want_ghost:
            mujoco.mjv_addGeoms(
                self.model,
                self.data_des,
                self.opt,
                self.pert,
                int(mujoco.mjtCatBit.mjCAT_DYNAMIC),
                renderer.scene,
            )
            for gi in range(n_real, renderer.scene.ngeom):
                renderer.scene.geoms[gi].rgba[:] = (0.08, 0.85, 1.00, 0.36)

        self._add_trails_and_markers(
            renderer.scene,
            include_des=want_ghost,
            include_real=True,
        )
        return renderer.render().copy()

    def render_rgb_frame(self, width: int | None = None, height: int | None = None) -> np.ndarray | None:
        """Render the current 3D view into an `(H, W, 3)` `uint8` RGB numpy array (with automatic dirty-frame cache)."""
        dpr = max(1.0, float(self.devicePixelRatioF()))
        w = int((self.width() if width is None else width) * (1.0 if width is not None else dpr))
        h = int((self.height() if height is None else height) * (1.0 if height is not None else dpr))
        rkey = (
            w,
            h,
            self.view_mode,
            bool(self.show_ghost),
            bool(self.show_trails),
            bool(self.thermal_tint),
            round(float(self.cam.azimuth), 4),
            round(float(self.cam.elevation), 4),
            round(float(self.cam.distance), 5),
            round(float(self.cam.lookat[0]), 5),
            round(float(self.cam.lookat[1]), 5),
            round(float(self.cam.lookat[2]), 5),
            self._pose_rev,
        )
        if self._last_rgb is not None and self._cached_render_key == rkey:
            return self._last_rgb

        if self.view_mode == "split":
            half_w = max(96, w // 2)
            ren = self._ensure_renderer(half_w, h)
            if ren is None:
                return None
            left_rgb = self._render_single(ren, "desired_only")
            right_rgb = self._render_single(ren, "feedback_only")
            sep = np.full((left_rgb.shape[0], 2, 3), (38, 52, 74), dtype=np.uint8)
            rgb = np.concatenate([left_rgb, sep, right_rgb], axis=1)
        else:
            ren = self._ensure_renderer(w, h)
            if ren is None:
                return None
            rgb = self._render_single(ren, self.view_mode)
        self._last_rgb = np.ascontiguousarray(rgb)
        self._cached_render_key = rkey
        self._cached_pixmap = None
        return self._last_rgb

    def grab_rgb_array(self) -> np.ndarray | None:
        return self.render_rgb_frame(width=max(640, self.width()), height=max(420, self.height()))

    def _draw_wireframe_fallback(self, painter: QPainter) -> None:
        """Software 3D kinematic skeleton fallback when a headless VM lacks EGL/OSMesa/WGL drivers."""
        painter.fillRect(self.rect(), QColor("#0b101a"))
        w, h = self.width(), self.height()
        az = math.radians(float(self.cam.azimuth))
        el = math.radians(float(self.cam.elevation))
        look = np.asarray(self.cam.lookat, dtype=np.float64)
        fwd = np.array([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)])
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        rn = float(np.linalg.norm(right))
        right = right / rn if rn > 1e-6 else np.array([1.0, 0.0, 0.0])
        up = np.cross(right, fwd)
        scale = min(w, h) * 0.92 / max(float(self.cam.distance), 0.12)

        def _proj(pt: np.ndarray) -> QPoint:
            rel = pt - look
            x = float(np.dot(rel, right)) * scale + 0.5 * w
            y = -float(np.dot(rel, up)) * scale + 0.55 * h
            return QPoint(int(round(x)), int(round(y)))

        for data_obj, color, pen_w, dashed in (
            (self.data_des, QColor(34, 211, 238, 195), 2.0, True),
            (self.data_real, QColor(52, 211, 153, 235), 2.8, False),
        ):
            pen = QPen(color, pen_w, Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine)
            painter.setPen(pen)
            for bid in range(2, int(self.model.nbody)):
                pid = int(self.model.body_parentid[bid])
                if pid >= 1:
                    p0 = _proj(data_obj.xpos[pid])
                    p1 = _proj(data_obj.xpos[bid])
                    painter.drawLine(p0, p1)

    def paintEvent(self, event) -> None:  # noqa: N802
        now = time.perf_counter()
        dt = max(1e-4, now - self._last_paint_t)
        self._last_paint_t = now
        if dt < 0.5:
            self._fps_ema = 0.88 * self._fps_ema + 0.12 * (1.0 / dt)

        rgb = self.render_rgb_frame()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        if rgb is not None:
            if self._cached_pixmap is None:
                rh, rw, _ = rgb.shape
                qimg = QImage(rgb.data, rw, rh, 3 * rw, QImage.Format.Format_RGB888).copy()
                self._cached_pixmap = QPixmap.fromImage(qimg)
            painter.drawPixmap(self.rect(), self._cached_pixmap)
        else:
            self._draw_wireframe_fallback(painter)

        # HUD overlay badges
        err_deg = np.rad2deg(self.q_des - self.q_real)
        rmse_deg = float(np.sqrt(np.mean(err_deg * err_deg)))
        max_err_deg = float(np.max(np.abs(err_deg)))
        tot_curr_a = float(np.sum(np.abs(self.effort_a)))

        font = QFont("Sans Serif", 9)
        font.setBold(True)
        painter.setFont(font)

        # Top-left mode & legend pill
        hud_left = QRectF(12, 10, 352, 52)
        painter.setPen(QPen(QColor(56, 189, 248, 80), 1.0))
        painter.setBrush(QColor(10, 15, 26, 196))
        painter.drawRoundedRect(hud_left, 8, 8)

        painter.setPen(QColor("#34d399"))
        painter.drawText(QPoint(22, 29), "● 真机/仿真反馈 (Feedback)")
        painter.setPen(QColor("#22d3ee"))
        painter.drawText(QPoint(202, 29), "◌ 期望轨迹姿态 (Desired)")
        painter.setPen(QColor("#94a3b8"))
        font_sm = QFont("Sans Serif", 8)
        painter.setFont(font_sm)
        painter.drawText(
            QPoint(22, 49),
            f"数据源: {self.source_label}  |  视角: {self.current_preset} (左键旋转 · 右键平移 · 滚轮缩放)",
        )

        # Top-right quantitative tracking pill
        pw = 306
        hud_right = QRectF(max(374, self.width() - pw - 12), 10, pw, 52)
        painter.setPen(QPen(QColor(148, 163, 184, 70), 1.0))
        painter.setBrush(QColor(10, 15, 26, 196))
        painter.drawRoundedRect(hud_right, 8, 8)

        painter.setFont(font)
        err_col = QColor("#34d399") if rmse_deg < 2.0 else (QColor("#fbbf24") if rmse_deg < 6.0 else QColor("#fb7185"))
        painter.setPen(err_col)
        painter.drawText(
            QPoint(int(hud_right.x()) + 12, 29),
            f"全手跟踪 RMSE: {rmse_deg:5.2f}°   |   最大偏差: {max_err_deg:5.2f}°",
        )
        painter.setFont(font_sm)
        painter.setPen(QColor("#cbd5e1"))
        painter.drawText(
            QPoint(int(hud_right.x()) + 12, 49),
            f"总电机电流 Σ|I|: {tot_curr_a:5.2f} A   |   渲染: {self._fps_ema:4.1f} FPS",
        )

        if self.view_mode == "split":
            painter.setFont(font)
            painter.setPen(QColor("#22d3ee"))
            painter.drawText(QPoint(20, self.height() - 14), "◀ 左视口：期望轨迹姿态 (Desired)")
            painter.setPen(QColor("#34d399"))
            painter.drawText(QPoint(self.width() // 2 + 20, self.height() - 14), "▶ 右视口：真机反馈姿态 (Feedback)")

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._last_drag_pos = event.position().toPoint()
        self._drag_btn = event.button()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._last_drag_pos = None
        self._drag_btn = Qt.MouseButton.NoButton

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self.set_camera_preset("iso")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._last_drag_pos is None:
            return
        cur = event.position().toPoint()
        dx = cur.x() - self._last_drag_pos.x()
        dy = cur.y() - self._last_drag_pos.y()
        self._last_drag_pos = cur
        h = max(120.0, float(self.height()))

        is_pan = (
            self._drag_btn in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton)
            or bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        )
        if is_pan:
            act = int(mujoco.mjtMouse.mjMOUSE_MOVE_V)
            try:
                mujoco.mjv_moveCamera(self.model, act, dx / h, dy / h, self.cam)
            except TypeError:
                scn = self._renderer.scene if self._renderer is not None else self._fallback_scene
                mujoco.mjv_moveCamera(self.model, act, dx / h, dy / h, scn, self.cam)
        elif self._drag_btn == Qt.MouseButton.LeftButton:
            self.cam.azimuth = float(self.cam.azimuth - dx * 0.42)
            self.cam.elevation = float(np.clip(self.cam.elevation - dy * 0.35, -89.0, 89.0))
        self.mark_dirty()
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        factor = math.exp(-delta * 0.00085)
        self.cam.distance = float(np.clip(self.cam.distance * factor, 0.11, 0.85))
        self.mark_dirty()
        self.update()


class RealtimeWaveformWidget(QWidget):
    """High-DPI 2D dual-subplot strip chart for Desired vs Feedback joint angle (°) and Current (mA)."""

    def __init__(self, max_points: int = 360, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.max_points = max_points
        self.joint_title: str = "M14 · index_PIP"
        self._t: deque[float] = deque(maxlen=max_points)
        self._q_des_deg: deque[float] = deque(maxlen=max_points)
        self._q_real_deg: deque[float] = deque(maxlen=max_points)
        self._curr_ma: deque[float] = deque(maxlen=max_points)
        self._playhead_ratio: float | None = None

    def clear_series(self) -> None:
        self._t.clear()
        self._q_des_deg.clear()
        self._q_real_deg.clear()
        self._curr_ma.clear()
        self._playhead_ratio = None
        self.update()

    def append_sample(self, t_s: float, q_des_deg: float, q_real_deg: float, curr_ma: float) -> None:
        self._playhead_ratio = None
        self._t.append(float(t_s))
        self._q_des_deg.append(float(q_des_deg))
        self._q_real_deg.append(float(q_real_deg))
        self._curr_ma.append(float(curr_ma))
        self.update()

    def set_full_series(
        self,
        t_s: np.ndarray,
        q_des_deg: np.ndarray,
        q_real_deg: np.ndarray,
        curr_ma: np.ndarray,
        *,
        playhead_idx: int | None = None,
    ) -> None:
        n = len(t_s)
        if n == 0:
            self.clear_series()
            return
        step = max(1, n // 600)
        ts = np.asarray(t_s[::step], dtype=np.float64)
        qd = np.asarray(q_des_deg[::step], dtype=np.float64)
        qr = np.asarray(q_real_deg[::step], dtype=np.float64)
        cm = np.asarray(curr_ma[::step], dtype=np.float64)
        self._t = deque(ts.tolist(), maxlen=max(650, len(ts)))
        self._q_des_deg = deque(qd.tolist(), maxlen=max(650, len(ts)))
        self._q_real_deg = deque(qr.tolist(), maxlen=max(650, len(ts)))
        self._curr_ma = deque(cm.tolist(), maxlen=max(650, len(ts)))
        self._playhead_ratio = (float(playhead_idx) / max(1, n - 1)) if playhead_idx is not None else None
        self.update()

    def set_playhead_ratio(self, ratio: float | None) -> None:
        self._playhead_ratio = None if ratio is None else float(np.clip(ratio, 0.0, 1.0))
        self.update()

    @staticmethod
    def _draw_polyline(
        painter: QPainter,
        rect: QRectF,
        ys: Sequence[float],
        y_min: float,
        y_max: float,
        pen: QPen,
    ) -> None:
        n = len(ys)
        if n < 2:
            return
        span = max(1e-6, y_max - y_min)
        path = QPainterPath()
        for i, val in enumerate(ys):
            x = rect.left() + rect.width() * (i / (n - 1))
            norm = (float(val) - y_min) / span
            y = rect.bottom() - rect.height() * float(np.clip(norm, 0.0, 1.0))
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#0c1220"))

        w, h = float(self.width()), float(self.height())
        pad_l, pad_r, pad_t, pad_b = 54.0, 14.0, 24.0, 16.0
        usable_h = max(60.0, h - pad_t - pad_b - 10.0)
        top_rect = QRectF(pad_l, pad_t, max(40.0, w - pad_l - pad_r), usable_h * 0.62)
        bot_rect = QRectF(pad_l, top_rect.bottom() + 10.0, top_rect.width(), usable_h * 0.38)

        grid_pen = QPen(QColor(148, 163, 184, 34), 1.0, Qt.PenStyle.DotLine)
        border_pen = QPen(QColor(71, 85, 105, 110), 1.0)
        for rc in (top_rect, bot_rect):
            painter.setPen(border_pen)
            painter.setBrush(QColor(15, 23, 42, 180))
            painter.drawRoundedRect(rc, 5, 5)
            painter.setPen(grid_pen)
            painter.drawLine(int(rc.left()), int(rc.center().y()), int(rc.right()), int(rc.center().y()))

        font = QFont("Sans Serif", 8)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#e2e8f0"))
        painter.drawText(QPoint(int(pad_l), 16), f"实时轨迹对比 · {self.joint_title}")
        painter.setPen(QColor("#22d3ee"))
        painter.drawText(QPoint(int(pad_l) + 225, 16), "╌ 期望角度 q_cmd (°)")
        painter.setPen(QColor("#34d399"))
        painter.drawText(QPoint(int(pad_l) + 370, 16), "━ 反馈角度 q_meas (°)")
        painter.setPen(QColor("#fbbf24"))
        painter.drawText(QPoint(int(pad_l) + 520, 16), "━ 电流 I (mA)")

        if len(self._q_des_deg) < 2:
            painter.setPen(QColor("#64748b"))
            painter.drawText(top_rect, Qt.AlignmentFlag.AlignCenter, "连接真机、启动灰盒仿真预演或载入采数文件以显示实时曲线")
            painter.end()
            return

        qd = list(self._q_des_deg)
        qr = list(self._q_real_deg)
        cm = list(self._curr_ma)

        y_lo = min(min(qd), min(qr)) - 3.0
        y_hi = max(max(qd), max(qr)) + 3.0
        if y_hi - y_lo < 8.0:
            mid = 0.5 * (y_lo + y_hi)
            y_lo, y_hi = mid - 4.0, mid + 4.0

        c_peak = max(80.0, max(abs(v) for v in cm) * 1.15)
        c_lo, c_hi = -c_peak, c_peak

        self._draw_polyline(painter, top_rect, qr, y_lo, y_hi, QPen(QColor("#34d399"), 2.0))
        self._draw_polyline(painter, top_rect, qd, y_lo, y_hi, QPen(QColor("#22d3ee"), 1.7, Qt.PenStyle.DashLine))
        self._draw_polyline(painter, bot_rect, cm, c_lo, c_hi, QPen(QColor("#fbbf24"), 1.6))

        font_ax = QFont("Monospace", 7)
        painter.setFont(font_ax)
        painter.setPen(QColor("#94a3b8"))
        painter.drawText(QPoint(4, int(top_rect.top()) + 10), f"{y_hi:+5.1f}°")
        painter.drawText(QPoint(4, int(top_rect.bottom()) - 2), f"{y_lo:+5.1f}°")
        painter.drawText(QPoint(4, int(bot_rect.top()) + 10), f"+{c_peak:4.0f}mA")
        painter.drawText(QPoint(4, int(bot_rect.bottom()) - 2), f"-{c_peak:4.0f}mA")

        if self._playhead_ratio is not None:
            px = top_rect.left() + top_rect.width() * self._playhead_ratio
            painter.setPen(QPen(QColor(248, 113, 113, 210), 1.4))
            painter.drawLine(int(px), int(top_rect.top()), int(px), int(bot_rect.bottom()))

        painter.end()
