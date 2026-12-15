"""Native PySide6 Desktop Workbench for REVO3 Hand Connectivity & 3D Dual-Pose (Desired + Real Feedback) Visualization."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

import mujoco
import numpy as np
from PySide6.QtCore import QTimer, Qt, QThread, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from ._c_kernel import get_unified_c_lib
from .constants import (
    DOF,
    FINGER_JOINTS,
    FINGER_ORDER,
    HW_LIMITS_DEG,
    POLICY_JOINT_NAMES,
    SDK_JOINT_NAMES,
    policy_to_sdk_indices,
    sdk_to_policy_indices,
)
from .data import ensure_disjoint_holdout_splits, is_bundled_npz_dataset, load_npz_dataset
from .device import (
    JOINT_NAMES as SDK_SHORT_NAMES,
    MIN_FIRMWARE_VERSION_STR,
    Revo3Device,
    list_serial_ports,
)
from .dynamics import UnifiedConfig, UnifiedRevo3Model
from .gui_server import GuiAppState, _run_hw_worker, _sdk_available
from .isaaclab_actuator import Revo3UnifiedBatchedActuatorCore
from .model import build_model_index, compile_revo3_model
from .paths import (
    build_internal_module_cmd,
    default_dataset_path,
    default_plans_dir,
    default_pretrained_json,
    default_writable_work_root,
    default_xml_path,
)
from .qt_renderer import MuJoCoDualHandViewport, RealtimeWaveformWidget, ensure_mujoco_gl_env

_SDK_TO_POL = sdk_to_policy_indices(POLICY_JOINT_NAMES)
_POL_TO_SDK = policy_to_sdk_indices(POLICY_JOINT_NAMES)

_DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0b1120;
    color: #e2e8f0;
    font-family: "Segoe UI", "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #1e293b;
    border-radius: 7px;
    margin-top: 9px;
    padding: 8px 8px 6px 8px;
    background-color: #0f172a;
    font-weight: bold;
    color: #93c5fd;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 5px 11px;
    color: #f1f5f9;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #283548;
    border-color: #38bdf8;
}
QPushButton:disabled {
    background-color: #0f172a;
    color: #475569;
    border-color: #1e293b;
}
QPushButton#PrimaryBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369a1;
}
QPushButton#LiveMotionBtn {
    background-color: #059669;
    border-color: #34d399;
    color: #ffffff;
}
QPushButton#LiveMotionBtn:hover {
    background-color: #047857;
}
QPushButton#EstopBtn {
    background-color: #dc2626;
    border: 2px solid #fca5a5;
    border-radius: 6px;
    padding: 6px 16px;
    color: #ffffff;
    font-size: 13px;
    font-weight: 800;
}
QPushButton#EstopBtn:hover {
    background-color: #b91c1c;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #090e1a;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px 6px;
    color: #f8fafc;
}
QTabWidget::pane {
    border: 1px solid #1e293b;
    background-color: #0f172a;
    border-radius: 6px;
}
QTabBar::tab {
    background-color: #111827;
    border: 1px solid #1e293b;
    padding: 6px 11px;
    margin-right: 2px;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    color: #94a3b8;
    font-weight: 600;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
    border-bottom-color: #38bdf8;
}
QTableWidget {
    background-color: #090e1a;
    gridline-color: #1e293b;
    border: 1px solid #1e293b;
    font-size: 11px;
}
QHeaderView::section {
    background-color: #1e293b;
    color: #cbd5e1;
    padding: 4px;
    border: 1px solid #0f172a;
    font-weight: bold;
}
QPlainTextEdit {
    background-color: #060913;
    border: 1px solid #1e293b;
    color: #cbd5e1;
    font-family: Consolas, "JetBrains Mono", monospace;
    font-size: 11px;
}
QProgressBar {
    border: 1px solid #334155;
    border-radius: 4px;
    text-align: center;
    background-color: #090e1a;
}
QProgressBar::chunk {
    background-color: #0ea5e9;
}
"""


def _build_pose_preset_policy(name: str) -> np.ndarray:
    """Return a safe collision-free 21-DoF target pose in `POLICY_JOINT_NAMES` order [rad]."""
    q = np.zeros(DOF, dtype=np.float64)
    idx_map = {jn: i for i, jn in enumerate(POLICY_JOINT_NAMES)}
    if name == "zero":
        return q
    if name == "relax":
        for fg in ("index", "middle", "ring", "little"):
            factor = {"index": 1.0, "middle": 1.15, "ring": 1.3, "little": 1.45}[fg]
            q[idx_map[f"right_{fg}_MCP_joint"]] = math.radians(15.0 * factor)
            q[idx_map[f"right_{fg}_PIP_joint"]] = math.radians(20.0 * factor)
            q[idx_map[f"right_{fg}_DIP_joint"]] = math.radians(14.0 * factor)
        q[idx_map["right_thumb_CMP_joint"]] = math.radians(26.0)
        q[idx_map["right_thumb_CMR_joint"]] = math.radians(24.0)
        q[idx_map["right_thumb_MCP_joint"]] = math.radians(16.0)
        q[idx_map["right_thumb_PIP_joint"]] = math.radians(18.0)
    elif name == "pinch":
        q[idx_map["right_index_MCP_joint"]] = math.radians(46.0)
        q[idx_map["right_index_PIP_joint"]] = math.radians(54.0)
        q[idx_map["right_index_DIP_joint"]] = math.radians(36.0)
        q[idx_map["right_thumb_CMP_joint"]] = math.radians(66.0)
        q[idx_map["right_thumb_CMR_joint"]] = math.radians(58.0)
        q[idx_map["right_thumb_MCP_joint"]] = math.radians(28.0)
        q[idx_map["right_thumb_PIP_joint"]] = math.radians(38.0)
        q[idx_map["right_thumb_DIP_joint"]] = math.radians(25.0)
    elif name == "grasp":
        for fg in ("index", "middle", "ring", "little"):
            q[idx_map[f"right_{fg}_MCP_joint"]] = math.radians(58.0)
            q[idx_map[f"right_{fg}_PIP_joint"]] = math.radians(65.0)
            q[idx_map[f"right_{fg}_DIP_joint"]] = math.radians(45.0)
        q[idx_map["right_thumb_CMP_joint"]] = math.radians(56.0)
        q[idx_map["right_thumb_CMR_joint"]] = math.radians(46.0)
        q[idx_map["right_thumb_MCP_joint"]] = math.radians(32.0)
        q[idx_map["right_thumb_PIP_joint"]] = math.radians(42.0)
    elif name == "thumb_diff":
        q[idx_map["right_thumb_CMP_joint"]] = math.radians(72.0)
        q[idx_map["right_thumb_CMR_joint"]] = math.radians(28.0)
        q[idx_map["right_thumb_MCP_joint"]] = math.radians(22.0)
        q[idx_map["right_thumb_PIP_joint"]] = math.radians(30.0)
    return q


class LiveGreyBoxStepper:
    """Real-time single-step 21-DoF Electro-Mechanical Grey-Box simulator matching `_c_kernel.py` full physics."""

    def __init__(self, config: UnifiedConfig, dt: float = 0.002) -> None:
        self.config = config
        self.dt = float(dt)
        self.model = compile_revo3_model(default_xml_path("right"), align_hw_limits=True, dt=self.dt, gravity=config.gravity)
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        self.idx = build_model_index(self.model, config.joint_names)
        self.data = mujoco.MjData(self.model)
        self.vm = UnifiedRevo3Model.from_config(config)
        self._thumb_T = np.asarray(config.thumb_T, dtype=np.float64)

        # Configure IMPLICITFAST backbone + linear passive return spring matching UnifiedRevo3Model
        aids = self.idx["aids"]
        dofs = self.idx["dof_adr"]
        jids = self.idx["jids"]
        qadrs = self.idx["qpos_adr"]
        self.model.actuator_forcelimited[aids] = 0
        self.model.actuator_gainprm[aids, 0] = self.vm.imp_kp
        self.model.actuator_biasprm[aids, 1] = -self.vm.imp_kp
        self.model.actuator_biasprm[aids, 2] = -self.vm.imp_kd
        self.model.dof_armature[dofs] = self.vm.armature
        self.model.dof_frictionloss[dofs] = self.vm.imp_fric
        self.model.jnt_stiffness[jids] = self.vm.k_elast
        self.model.qpos_spring[qadrs] = self.vm.q_rest

        # Full physics actuator core (4-quadrant Back-EMF, i^2*t, 45-deg thumb diff, linkage r(q), backlash & residual)
        self.core = Revo3UnifiedBatchedActuatorCore(
            config,
            config.joint_names,
            kp_cmd=2.0,
            kd_cmd=0.2,
            sim_dt=self.dt,
            num_envs=1,
            include_passive_spring=False,
            use_residual_head=True,
        )
        self.reset(np.zeros(DOF, dtype=np.float64))

    def reset(self, q0_policy: np.ndarray) -> None:
        q0 = np.asarray(q0_policy, dtype=np.float64).reshape(DOF)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.idx["qpos_adr"]] = q0
        self.data.ctrl[self.idx["aids"]] = q0
        mujoco.mj_forward(self.model, self.data)
        self.core.reset()
        self.core.q_buf[:] = q0[None, None, :]
        self.core.dq_buf[:] = 0.0
        q0_mot = q0.copy()
        if self.vm.diff_global_ids is not None:
            g0, g1 = self.vm.diff_global_ids
            q0_mot[[g0, g1]] = self._thumb_T @ q0[[g0, g1]]
        self.core.q_prev[0] = q0_mot
        self.core.i_act.fill(0.0)
        self.core.inited[0] = True

    def step_frame(
        self,
        q_cmd_policy: np.ndarray,
        dq_cmd_policy: np.ndarray,
        *,
        kp_cmd: float = 2.0,
        kd_cmd: float = 0.2,
        substeps: int = 10,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance `substeps * dt` with exact ring-buffered delay, 45° thumb diff, 4-quadrant Back-EMF, linkage, backlash & residual."""
        qadr = self.idx["qpos_adr"]
        dofs = self.idx["dof_adr"]
        aids = self.idx["aids"]
        vm = self.vm
        self.core.kp_cmd = float(kp_cmd)
        self.core.kd_cmd = float(kd_cmd)
        q_des_2d = np.asarray(q_cmd_policy, dtype=np.float64).reshape(1, DOF)
        dq_des_2d = np.asarray(dq_cmd_policy, dtype=np.float64).reshape(1, DOF)

        for _ in range(max(1, int(substeps))):
            q = self.data.qpos[qadr]
            dq = self.data.qvel[dofs]
            tau_act = self.core.step(q_des_2d, dq_des_2d, q[None, :], dq[None, :])[0]

            # IMEX quadratic silicone-skin flexion hardening + implicit PD backbone compensation
            q_over = np.maximum(0.0, q - vm.q_knee)
            tau_quad = -vm.k_quad * q_over * q_over
            k_tan = np.where(q_over > 0.0, 2.0 * vm.k_quad * q_over, 0.0)
            kp_eff = vm.imp_kp + k_tan
            self.model.actuator_gainprm[aids, 0] = kp_eff
            self.model.actuator_biasprm[aids, 1] = -kp_eff
            dq_mot = dq.copy()
            if vm.diff_global_ids is not None:
                g0, g1 = vm.diff_global_ids
                dq_mot[[g0, g1]] = self._thumb_T @ dq[[g0, g1]]
            fric_comp = vm.imp_fric * np.tanh(dq_mot / np.maximum(vm.v_smooth, 1e-3))
            if vm.diff_global_ids is not None:
                g0, g1 = vm.diff_global_ids
                fric_comp[[g0, g1]] = self._thumb_T.T @ fric_comp[[g0, g1]]
            self.data.ctrl[aids] = (
                tau_act + tau_quad + fric_comp + kp_eff * q + vm.imp_kd * dq
            ) / np.maximum(kp_eff, 1e-6)
            mujoco.mj_step(self.model, self.data)

        i_out = self.core.i_act[0].copy()
        if vm.diff_global_ids is not None:
            g0, g1 = vm.diff_global_ids
            i_out[[g0, g1]] = self._thumb_T.T @ i_out[[g0, g1]]

        return (
            self.data.qpos[qadr].copy(),
            self.data.qvel[dofs].copy(),
            i_out,
        )


class BusScanThread(QThread):
    """Non-blocking RS-485 bus scan worker."""

    finished_scan = Signal(bool, object, str)

    def __init__(self, port: str | None, slave_id: int | None) -> None:
        super().__init__()
        self.port = port
        self.slave_id = slave_id

    def run(self) -> None:
        try:
            res = _run_hw_worker("scan", port=self.port, slave_id=self.slave_id, timeout_s=30.0)
            self.finished_scan.emit(True, res.get("devices", []), "")
        except Exception as exc:
            self.finished_scan.emit(False, [], str(exc))


class HardwareSessionWorker(QThread):
    """Dedicated async RS-485 owner thread supporting passive 30 Hz monitoring, closed-loop trajectory streaming, E-STOP & Recover."""

    telemetry = Signal(dict)
    status_changed = Signal(str, str)  # (state_code, detail_text)
    log_msg = Signal(str, str)  # (level, message)
    estop_confirmed = Signal(bool, str)

    def __init__(self) -> None:
        super().__init__()
        self._cmd_q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._estop_event = threading.Event()
        self._quit_event = threading.Event()
        self._target_lock = threading.Lock()
        self._q_target_sdk = np.zeros(DOF, dtype=np.float64)
        self._qd_target_sdk = np.zeros(DOF, dtype=np.float64)
        self._conn_params: dict[str, Any] = dict(port=None, slave_id=127, serial=None)

    def set_desired_sdk(self, q_sdk: np.ndarray, qd_sdk: np.ndarray | None = None) -> None:
        with self._target_lock:
            self._q_target_sdk = np.asarray(q_sdk, dtype=np.float64).reshape(DOF).copy()
            if qd_sdk is not None:
                self._qd_target_sdk = np.asarray(qd_sdk, dtype=np.float64).reshape(DOF).copy()
            else:
                self._qd_target_sdk.fill(0.0)

    def get_desired_sdk(self) -> tuple[np.ndarray, np.ndarray]:
        with self._target_lock:
            return self._q_target_sdk.copy(), self._qd_target_sdk.copy()

    def request_connect_monitor(self, port: str | None, slave_id: int, serial: str | None) -> None:
        self._conn_params = dict(port=port, slave_id=int(slave_id), serial=serial)
        self._cmd_q.put(("connect_monitor", dict(self._conn_params)))

    def request_disconnect(self) -> None:
        self._cmd_q.put(("disconnect", {}))

    def request_start_live(self, *, kp: float, kd: float, recover_stop: bool) -> None:
        self._estop_event.clear()
        self._cmd_q.put(("start_live", dict(kp=float(kp), kd=float(kd), recover_stop=bool(recover_stop))))

    def request_stop_live(self) -> None:
        self._cmd_q.put(("stop_live", {}))

    def request_set_gains(self, kp: float, kd: float) -> None:
        self._cmd_q.put(("set_gains", dict(kp=float(kp), kd=float(kd))))

    def request_estop(self, port: str | None, slave_id: int, serial: str | None) -> None:
        self._conn_params = dict(port=port, slave_id=int(slave_id), serial=serial)
        self._estop_event.set()
        self._cmd_q.put(("estop", dict(self._conn_params)))

    def request_recover(self, port: str | None, slave_id: int, serial: str | None) -> None:
        self._conn_params = dict(port=port, slave_id=int(slave_id), serial=serial)
        self._estop_event.clear()
        self._cmd_q.put(("recover", dict(self._conn_params)))

    def shutdown(self) -> None:
        self._quit_event.set()
        self._cmd_q.put(("quit", {}))
        self.wait(4000)

    def run(self) -> None:
        asyncio.run(self._async_main())

    async def _async_main(self) -> None:
        from .controller import Revo3Controller

        dev: Revo3Device | None = None
        ctrl: Revo3Controller | None = None
        last_health_t = 0.0
        cached_health: dict[str, Any] = {}
        live_arm_t = 0.0
        q_slewed_sdk: np.ndarray | None = None
        last_step_t = time.monotonic()

        async def _close_all() -> None:
            nonlocal dev, ctrl, q_slewed_sdk
            q_slewed_sdk = None
            if ctrl is not None:
                try:
                    await ctrl.stop()
                except Exception as exc:
                    self.log_msg.emit("warn", f"关闭闭环控制器告警: {exc}")
                ctrl = None
            if dev is not None:
                try:
                    await dev.close()
                except Exception as exc:
                    self.log_msg.emit("warn", f"关闭设备会话告警: {exc}")
                dev = None

        while not self._quit_event.is_set():
            # 1. Immediate E-STOP preemption check
            if self._estop_event.is_set():
                self._estop_event.clear()
                while not self._cmd_q.empty():
                    try:
                        c_drop, _ = self._cmd_q.get_nowait()
                        if c_drop == "quit":
                            await _close_all()
                            return
                    except queue.Empty:
                        break
                try:
                    if ctrl is not None:
                        await ctrl.stop()
                        ctrl = None
                    if dev is None:
                        p = self._conn_params
                        dev = Revo3Device(
                            port=p["port"],
                            slave_id=p["slave_id"],
                            serial=p["serial"],
                            legacy_mit="auto",
                            allow_unsupported_firmware=True,
                        )
                        await dev.connect()
                    await dev.latch_software_stop()
                    cached_health = await dev.health(include_config=True)
                    latched = bool(cached_health.get("software_stop_enabled"))
                    if not latched:
                        raise RuntimeError("固件回读 software_stop_enabled=False")
                    self.status_changed.emit("estop_latched", f"急停已锁存 ({dev.info.get('serial', '')})")
                    self.estop_confirmed.emit(True, "已向硬件下发 software_stop() 并确认固件锁存回读=True")
                except Exception as exc:
                    self.status_changed.emit("error", f"急停异常: {exc}")
                    self.estop_confirmed.emit(False, str(exc))
                continue

            # 2. Drain queued commands
            try:
                cmd, payload = self._cmd_q.get_nowait()
            except queue.Empty:
                cmd, payload = "", {}

            if cmd == "quit":
                await _close_all()
                return

            if cmd == "disconnect":
                await _close_all()
                self.status_changed.emit("disconnected", "未连接")
                self.log_msg.emit("info", "已断开 REVO3 RS-485 连接并释放串口锁。")
                continue

            if cmd == "connect_monitor":
                await _close_all()
                try:
                    self.status_changed.emit("connecting", "正在连接 REVO3...")
                    dev = Revo3Device(
                        port=payload.get("port"),
                        slave_id=int(payload.get("slave_id") or 127),
                        serial=payload.get("serial"),
                        legacy_mit="auto",
                    )
                    info = await dev.connect()
                    cached_health = await dev.health(include_config=True)
                    st = await dev.read()
                    self.set_desired_sdk(st["qpos"])
                    last_health_t = time.monotonic()
                    stop_flag = bool(cached_health.get("software_stop_enabled"))
                    badge = "estop_latched" if stop_flag else "monitoring"
                    label = f"{info['serial']} ({info['port']}, fw={info['firmware']})"
                    self.status_changed.emit(badge, label)
                    self.log_msg.emit("ok", f"已连接只读实时监控：{label} | software_stop={stop_flag}")
                except Exception as exc:
                    await _close_all()
                    err_s = str(exc)
                    badge_msg = f"固件受限 (<{MIN_FIRMWARE_VERSION_STR})" if "Unsupported REVO3 firmware" in err_s else "连接失败"
                    self.status_changed.emit("error", badge_msg)
                    self.log_msg.emit("error", f"连接 REVO3 失败：{err_s}")
                continue

            if cmd == "recover":
                try:
                    if ctrl is not None:
                        await ctrl.stop()
                        ctrl = None
                    if dev is None:
                        dev = Revo3Device(
                            port=payload.get("port"),
                            slave_id=int(payload.get("slave_id") or 127),
                            serial=payload.get("serial"),
                            legacy_mit="auto",
                        )
                        await dev.connect()
                    await dev.recover_software_stop()
                    cached_health = await dev.health(include_config=True)
                    self.status_changed.emit("monitoring", f"{dev.info.get('serial', 'REVO3')} · 急停已解除")
                    self.log_msg.emit("ok", "已解除 REVO3 software_stop 锁存（固件回读确认=False），处于只读监控状态。")
                except Exception as exc:
                    self.log_msg.emit("error", f"解除急停失败：{exc}")
                continue

            if cmd == "start_live":
                saved_params = dict(self._conn_params)
                if dev is not None and dev.info:
                    saved_params = dict(
                        port=dev.info.get("port") or saved_params["port"],
                        slave_id=int(dev.info.get("slave_id") or saved_params["slave_id"]),
                        serial=dev.info.get("serial") or saved_params["serial"],
                    )
                await _close_all()
                try:
                    kp_v = float(payload.get("kp", 2.0))
                    kd_v = float(payload.get("kd", 0.2))
                    rec = bool(payload.get("recover_stop", False))

                    def _pre_check(d: Revo3Device) -> None:
                        if d.info.get("side") not in ("Right", None):
                            raise RuntimeError(f"当前三维模型与限位仅支持右手 (Right)，检测到 {d.info.get('side')}")

                    ctrl = Revo3Controller(
                        port=saved_params["port"],
                        slave_id=saved_params["slave_id"],
                        serial=saved_params["serial"],
                        mode="impedance",
                        legacy_mit="auto",
                        recover_stop=rec,
                        kp=kp_v,
                        kd=kd_v,
                        rate_hz=50.0,
                        max_tracking_error=math.radians(42.0),
                        max_feedback_current=1.10,
                        config_check_every=0,
                    )
                    await ctrl.start(pre_arm_check=_pre_check)
                    q_slewed_sdk = ctrl.initial_target_qpos.copy()
                    self.set_desired_sdk(q_slewed_sdk)
                    live_arm_t = time.monotonic()
                    last_step_t = live_arm_t
                    info = ctrl._device.info
                    self.status_changed.emit("live_control", f"闭环驱动中 · {info.get('serial', '')} (Kp={kp_v:.1f}, Kd={kd_v:.2f})")
                    self.log_msg.emit("warn", f"[真机闭环已启动] {info.get('serial')} @ 50Hz MIT 阻抗模式 (Kp={kp_v}, Kd={kd_v})")
                except Exception as exc:
                    await _close_all()
                    err_s = str(exc)
                    badge_msg = f"固件受限 (<{MIN_FIRMWARE_VERSION_STR})" if "Unsupported REVO3 firmware" in err_s else "闭环启动失败"
                    self.status_changed.emit("error", badge_msg)
                    self.log_msg.emit("error", f"启动真机闭环控制失败：{err_s}")
                continue

            if cmd == "stop_live":
                saved_params = dict(self._conn_params)
                if ctrl is not None and ctrl._device.info:
                    saved_params = dict(
                        port=ctrl._device.info.get("port") or saved_params["port"],
                        slave_id=int(ctrl._device.info.get("slave_id") or saved_params["slave_id"]),
                        serial=ctrl._device.info.get("serial") or saved_params["serial"],
                    )
                await _close_all()
                self.log_msg.emit("info", "已退出真机闭环控制并自动锁存 software_stop，正在切回只读监控...")
                self._cmd_q.put(("connect_monitor", saved_params))
                continue

            if cmd == "set_gains":
                if ctrl is not None:
                    try:
                        kp_n = float(payload.get("kp", 2.0))
                        kd_n = float(payload.get("kd", 0.2))
                        ctrl.set_gains(kp=kp_n, kd=kd_n)
                        info = ctrl._device.info
                        self.status_changed.emit(
                            "live_control",
                            f"闭环驱动中 · {info.get('serial', '')} (Kp={kp_n:.1f}, Kd={kd_n:.2f})",
                        )
                    except Exception as exc:
                        self.log_msg.emit("warn", f"动态更新 MIT 增益失败：{exc}")
                continue

            # 3. Periodic cyclic telemetry / closed-loop target streaming (~30 Hz UI update)
            now = time.monotonic()
            if ctrl is not None:
                try:
                    if ctrl.error is not None:
                        raise RuntimeError(f"伺服看门狗触发保护: {ctrl.error}")
                    dt_s = max(1e-3, min(0.1, now - last_step_t))
                    last_step_t = now
                    q_des_raw, qd_des_raw = self.get_desired_sdk()
                    lo, hi = ctrl._device.limits[:, 0], ctrl._device.limits[:, 1]
                    q_des_clamped = np.clip(q_des_raw, lo + 1e-3, hi - 1e-3)
                    if q_slewed_sdk is None:
                        q_slewed_sdk = ctrl.initial_target_qpos.copy()
                    # Soft-start slew rate clamp (ramps from 0.45 to 1.8 rad/s over 1.2s)
                    ramp = min(1.0, (now - live_arm_t) / 1.2)
                    max_delta = (0.45 + 1.35 * ramp) * dt_s
                    diff = np.clip(q_des_clamped - q_slewed_sdk, -max_delta, max_delta)
                    q_slewed_sdk = np.clip(q_slewed_sdk + diff, lo + 1e-3, hi - 1e-3)
                    qd_clamped = np.clip(qd_des_raw * ramp, -0.8 * ctrl._device.speed_limits, 0.8 * ctrl._device.speed_limits)
                    ctrl.set_now("q_desired", q_slewed_sdk)
                    ctrl.set_now("qd_desired", qd_clamped)

                    st = ctrl.state
                    if st is not None:
                        self.telemetry.emit(dict(
                            mode="live_control",
                            device=dict(ctrl._device.info),
                            health=dict(cached_health, software_stop_enabled=False),
                            q_meas_sdk=st["qpos"].copy(),
                            dq_meas_sdk=st["qvel"].copy(),
                            effort_sdk=st["effort"].copy(),
                            q_cmd_sdk=q_slewed_sdk.copy(),
                            limits_deg_sdk=np.rad2deg(ctrl._device.limits).copy(),
                        ))
                except Exception as exc:
                    self.log_msg.emit("error", f"闭环运行中断：{exc}")
                    await _close_all()
                    self.status_changed.emit("estop_latched", "闭环保护停机")
                await asyncio.sleep(0.025)
                continue

            if dev is not None:
                try:
                    st = await dev.read()
                    if now - last_health_t >= 1.0:
                        last_health_t = now
                        h_fast = await dev.health(include_config=False)
                        cached_health = dict(cached_health, **h_fast)
                    self.telemetry.emit(dict(
                        mode="monitoring",
                        device=dict(dev.info),
                        health=dict(cached_health),
                        q_meas_sdk=st["qpos"].copy(),
                        dq_meas_sdk=st["qvel"].copy(),
                        effort_sdk=st["effort"].copy(),
                        limits_deg_sdk=np.rad2deg(dev.limits).copy(),
                    ))
                except Exception as exc:
                    self.log_msg.emit("error", f"实时读取中断：{exc}")
                    await _close_all()
                    self.status_changed.emit("error", "通信中断")
                await asyncio.sleep(0.032)
            else:
                await asyncio.sleep(0.040)


class Revo3QtMainWindow(QMainWindow):
    """Main desktop engineering console for REVO3 hand connectivity, 3D dual-pose rendering, and SysID."""

    def __init__(
        self,
        *,
        port: str | None = None,
        slave_id: int = 127,
        serial: str | None = None,
        dataset: str | None = None,
        config_path: str | None = None,
        work_root: Path | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(f"BrainCo REVO3-Unified-SysID v{__version__} · 灵巧手连通与三维双姿态工作台")
        self.resize(1520, 920)
        self.setStyleSheet(_DARK_QSS)

        self.work_root = default_writable_work_root(work_root)
        cfg_file = Path(config_path).expanduser().resolve() if config_path else default_pretrained_json()
        self._active_config_path: Path = cfg_file
        self.unified_cfg = UnifiedConfig.load(cfg_file)
        self.sim_stepper = LiveGreyBoxStepper(self.unified_cfg, dt=0.002)
        self.backend_state = GuiAppState(work_root=self.work_root)
        self._handled_job_ids: set[str] = set()
        self._last_tbl_update_t: float = 0.0
        self._tbl_cache: list[list[str]] = [[""] * 7 for _ in range(DOF)]
        self._brush_ok = QBrush(QColor("#34d399"))
        self._brush_err = QBrush(QColor("#fb7185"))
        self._brush_fault = QBrush(QColor("#f87171"))
        self._brush_warn = QBrush(QColor("#fbbf24"))
        self._brush_muted = QBrush(QColor("#94a3b8"))

        # Canonical 21-DoF vectors in `POLICY_JOINT_NAMES` order
        self.q_des_policy = np.zeros(DOF, dtype=np.float64)
        self.dq_des_policy = np.zeros(DOF, dtype=np.float64)
        self.q_real_policy = np.zeros(DOF, dtype=np.float64)
        self.dq_real_policy = np.zeros(DOF, dtype=np.float64)
        self.effort_policy = np.zeros(DOF, dtype=np.float64)
        self.limits_deg_sdk = np.array([HW_LIMITS_DEG[jn] for jn in SDK_JOINT_NAMES], dtype=np.float64)
        self.motor_faults_sdk = [0] * DOF

        self._hw_state: str = "disconnected"  # disconnected | connecting | monitoring | live_control | estop_latched | error
        self._follow_real_in_passive: bool = False
        self._sim_preview_active: bool = False
        self._sim_t0: float = time.perf_counter()
        self._t_stream0: float = time.perf_counter()

        # Loaded excitation plan (`planC` / `planD` / `planT`) in policy order
        self._loaded_plans: dict[str, dict[str, Any]] = {}
        self._load_bundled_plans()

        # Offline dataset replay buffers
        self._replay_segments: dict[str, dict[str, Any]] = {}
        self._replay_active_seg: dict[str, Any] | None = None
        self._replay_frame_idx: int = 0
        self._replay_playing: bool = False

        self._scan_thread: BusScanThread | None = None
        self.hw_worker = HardwareSessionWorker()
        self.hw_worker.telemetry.connect(self._on_hw_telemetry)
        self.hw_worker.status_changed.connect(self._on_hw_status_changed)
        self.hw_worker.log_msg.connect(self._append_log)
        self.hw_worker.estop_confirmed.connect(self._on_estop_confirmed)
        self.hw_worker.start()

        self._sliders_policy: list[QSlider] = []
        self._slider_labels: list[QLabel] = []
        self._suppress_slider_cb: bool = False

        self._build_ui(port=port, slave_id=slave_id, serial=serial)

        # Keyboard E-STOP shortcut (Escape & Ctrl+Space)
        for seq in ("Ctrl+Space", "Escape"):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(self._trigger_estop)

        # 30 Hz main animation & simulation timer
        self._tick_timer = QTimer(self)
        self._tick_timer.setInterval(33)
        self._tick_timer.timeout.connect(self._on_ui_tick)
        self._tick_timer.start()

        self._cleaned_up: bool = False
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.aboutToQuit.connect(self._shutdown_resources)

        # Subscribe to background collect/fit subprocess events
        self._sse_queue = self.backend_state.subscribe()

        if dataset:
            self._load_replay_path(Path(dataset).expanduser().resolve())
        elif default_dataset_path().is_file():
            self._load_replay_path(default_dataset_path(), silent=True)

        self._apply_pose_preset("relax")
        self._append_log("ok", f"工作台已就绪 (v{__version__}) | C 加速核={'已启用' if get_unified_c_lib(mujoco) else 'Python 回退'} | 快捷键 Esc/Ctrl+Space 触发急停。")

    def _load_bundled_plans(self) -> None:
        pdir = default_plans_dir()
        for key, fname, desc in (
            ("planC", "plan_C_fingers_J00_J15.npz", "Plan C · 四指 16 关节正交扫频与阶跃"),
            ("planD", "plan_D_thumb_J16_J18.npz", "Plan D · 拇指远端 3 关节激励"),
            ("planT", "plan_T_diff_unified.npz", "Plan T · 拇指 45° 差速全耦合激励"),
        ):
            fp = pdir / fname
            if fp.is_file():
                try:
                    with np.load(str(fp), allow_pickle=True) as z:
                        q_sdk = np.asarray(z["q"], dtype=np.float64)
                        v_sdk = np.asarray(z["v"], dtype=np.float64) if "v" in z else np.zeros_like(q_sdk)
                        rate = float(z["rate_hz"]) if "rate_hz" in z else 50.0
                    self._loaded_plans[key] = dict(
                        label=desc,
                        q_policy=q_sdk[:, _SDK_TO_POL].copy(),
                        dq_policy=v_sdk[:, _SDK_TO_POL].copy(),
                        rate_hz=rate,
                    )
                except Exception:
                    pass

    def _build_ui(self, *, port: str | None, slave_id: int, serial: str | None) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_vbox = QVBoxLayout(central)
        root_vbox.setContentsMargins(8, 8, 8, 8)
        root_vbox.setSpacing(6)

        # ==================== 1. TOP CONNECTIVITY & SAFETY BAR ====================
        top_bar = QFrame()
        top_bar.setStyleSheet("QFrame { background-color: #0f172a; border: 1px solid #1e293b; border-radius: 7px; }")
        tb_lay = QHBoxLayout(top_bar)
        tb_lay.setContentsMargins(10, 6, 10, 6)
        tb_lay.setSpacing(8)

        title_lbl = QLabel(f"REVO3 Ultra21 三维连通工作台 v{__version__}")
        title_lbl.setStyleSheet("font-size: 14px; font-weight: 800; color: #38bdf8; border: none;")
        tb_lay.addWidget(title_lbl)

        tb_lay.addWidget(self._plain_label("串口:"))
        self.cmb_port = QComboBox()
        self.cmb_port.setEditable(True)
        self.cmb_port.setMinimumWidth(145)
        self._refresh_serial_ports(select_port=port)
        tb_lay.addWidget(self.cmb_port)

        btn_ref_ports = QPushButton("刷新串口")
        btn_ref_ports.clicked.connect(lambda: self._refresh_serial_ports())
        tb_lay.addWidget(btn_ref_ports)

        tb_lay.addWidget(self._plain_label("站号:"))
        self.spn_slave = QSpinBox()
        self.spn_slave.setRange(1, 247)
        self.spn_slave.setValue(int(slave_id))
        tb_lay.addWidget(self.spn_slave)

        tb_lay.addWidget(self._plain_label("序列号:"))
        self.edt_serial = QLineEdit(serial or "")
        self.edt_serial.setPlaceholderText("自动匹配 (如 BCUTR...)")
        self.edt_serial.setMaximumWidth(155)
        tb_lay.addWidget(self.edt_serial)

        self.btn_scan = QPushButton("🔍 扫描总线")
        self.btn_scan.clicked.connect(self._on_scan_clicked)
        tb_lay.addWidget(self.btn_scan)

        self.btn_connect = QPushButton("🔗 连接监控 (只读)")
        self.btn_connect.setObjectName("PrimaryBtn")
        self.btn_connect.clicked.connect(self._on_connect_clicked)
        tb_lay.addWidget(self.btn_connect)

        self.btn_disconnect = QPushButton("断开")
        self.btn_disconnect.setEnabled(False)
        self.btn_disconnect.clicked.connect(self._on_disconnect_clicked)
        tb_lay.addWidget(self.btn_disconnect)

        self.lbl_status_badge = QLabel(f"● 未连接 (要求固件 ≥ {MIN_FIRMWARE_VERSION_STR})")
        self.lbl_status_badge.setToolTip(f"仅支持控制器固件版本 >= {MIN_FIRMWARE_VERSION_STR} 的 REVO3 灵巧手")
        self.lbl_status_badge.setStyleSheet(
            "background-color: #1e293b; color: #94a3b8; padding: 4px 10px; border-radius: 5px; font-weight: bold;"
        )
        tb_lay.addWidget(self.lbl_status_badge, 1)

        self.btn_recover = QPushButton("↺ 解除急停")
        self.btn_recover.setToolTip("向固件发送 recover_software_stop() 并验证回读=False")
        self.btn_recover.clicked.connect(self._on_recover_clicked)
        tb_lay.addWidget(self.btn_recover)

        self.btn_estop = QPushButton("■ 硬件急停 E-STOP")
        self.btn_estop.setObjectName("EstopBtn")
        self.btn_estop.setToolTip("立即终止所有闭环/采数任务并锁存硬件 software_stop() (快捷键: Esc / Ctrl+Space)")
        self.btn_estop.clicked.connect(self._trigger_estop)
        tb_lay.addWidget(self.btn_estop)

        root_vbox.addWidget(top_bar)

        # ==================== 2. MAIN WORKSPACE SPLITTER ====================
        main_split = QSplitter(Qt.Orientation.Horizontal)
        root_vbox.addWidget(main_split, 1)

        # ---- LEFT: 3D Dual-Hand Viewport + 2D Realtime Waveform Strip ----
        left_pane = QWidget()
        left_vbox = QVBoxLayout(left_pane)
        left_vbox.setContentsMargins(0, 0, 0, 0)
        left_vbox.setSpacing(6)

        vp_bar = QHBoxLayout()
        vp_bar.setSpacing(6)
        vp_bar.addWidget(self._plain_label("渲染模式:"))
        self.cmb_view_mode = QComboBox()
        self.cmb_view_mode.addItem("同屏叠加 (真机实体 + 期望青色幻影)", "overlay")
        self.cmb_view_mode.addItem("左右双视口对比 (左期望 / 右真机)", "split")
        self.cmb_view_mode.addItem("仅真机/仿真反馈实体", "feedback_only")
        self.cmb_view_mode.addItem("仅期望轨迹姿态", "desired_only")
        self.cmb_view_mode.currentIndexChanged.connect(self._on_render_opts_changed)
        vp_bar.addWidget(self.cmb_view_mode)

        self.chk_trails = QCheckBox("3D 指尖轨迹线")
        self.chk_trails.setChecked(True)
        self.chk_trails.toggled.connect(self._on_render_opts_changed)
        vp_bar.addWidget(self.chk_trails)

        self.chk_thermal = QCheckBox("电流/误差热力着色")
        self.chk_thermal.setChecked(True)
        self.chk_thermal.toggled.connect(self._on_render_opts_changed)
        vp_bar.addWidget(self.chk_thermal)

        btn_clr_trail = QPushButton("清空轨迹")
        btn_clr_trail.clicked.connect(lambda: self.viewport.clear_trails())
        vp_bar.addWidget(btn_clr_trail)

        vp_bar.addStretch(1)
        for label, preset in (("斜视", "iso"), ("掌心", "palm"), ("拇指差速", "thumb"), ("侧面", "side"), ("俯视", "top")):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, p=preset: self.viewport.set_camera_preset(p))
            vp_bar.addWidget(b)

        btn_snap = QPushButton("📷 截图")
        btn_snap.clicked.connect(self._on_save_snapshot_clicked)
        vp_bar.addWidget(btn_snap)
        left_vbox.addLayout(vp_bar)

        vis_split = QSplitter(Qt.Orientation.Vertical)
        self.viewport = MuJoCoDualHandViewport(default_xml_path("right"), self)
        vis_split.addWidget(self.viewport)

        wave_box = QWidget()
        wb_lay = QVBoxLayout(wave_box)
        wb_lay.setContentsMargins(0, 2, 0, 0)
        wb_lay.setSpacing(4)
        wh_lay = QHBoxLayout()
        wh_lay.addWidget(self._plain_label("曲线观测关节:"))
        self.cmb_plot_joint = QComboBox()
        for m_idx, jn in enumerate(SDK_JOINT_NAMES):
            short = jn.replace("right_", "").replace("_joint", "")
            self.cmb_plot_joint.addItem(f"M{m_idx:02d} · {short}", m_idx)
        self.cmb_plot_joint.setCurrentIndex(14)  # M14 index_PIP
        self.cmb_plot_joint.currentIndexChanged.connect(self._on_plot_joint_changed)
        wh_lay.addWidget(self.cmb_plot_joint)
        btn_clr_wave = QPushButton("清空曲线")
        btn_clr_wave.clicked.connect(lambda: self.waveform.clear_series())
        wh_lay.addWidget(btn_clr_wave)
        wh_lay.addStretch(1)
        wb_lay.addLayout(wh_lay)

        self.waveform = RealtimeWaveformWidget(max_points=360, parent=self)
        wb_lay.addWidget(self.waveform, 1)
        vis_split.addWidget(wave_box)
        vis_split.setSizes([560, 230])
        left_vbox.addWidget(vis_split, 1)

        main_split.addWidget(left_pane)

        # ---- RIGHT: 4-Tab Control & Diagnostics Console ----
        self.right_tabs = QTabWidget()
        self.right_tabs.addTab(self._build_tab_trajectory(), "1. 期望轨迹与真机控制")
        self.right_tabs.addTab(self._build_tab_replay(), "2. 采数离线回放对比")
        self.right_tabs.addTab(self._build_tab_diagnostics(), "3. 21关节实时诊断")
        self.right_tabs.addTab(self._build_tab_sysid(), "4. 采数 / 辨识 / 导出")
        self.right_tabs.currentChanged.connect(self._on_right_tab_changed)
        main_split.addWidget(self.right_tabs)
        main_split.setSizes([940, 560])

    @staticmethod
    def _plain_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("border: none; color: #cbd5e1;")
        return lbl

    def _build_tab_trajectory(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setSpacing(8)

        # Trajectory source & gains
        grp_src = QGroupBox("期望轨迹生成器与闭环模式")
        gl = QGridLayout(grp_src)
        gl.addWidget(QLabel("期望轨迹源:"), 0, 0)
        self.cmb_traj_src = QComboBox()
        self.cmb_traj_src.addItem("手动关节滑块 / 预设手势 (Interactive Pose)", "manual")
        self.cmb_traj_src.addItem("多关节正弦扫频轨迹 (Sine Wave)", "sine")
        for key, item in self._loaded_plans.items():
            self.cmb_traj_src.addItem(item["label"], key)
        self.cmb_traj_src.currentIndexChanged.connect(self._on_traj_source_changed)
        gl.addWidget(self.cmb_traj_src, 0, 1, 1, 3)

        gl.addWidget(QLabel("正弦频率 (Hz):"), 1, 0)
        self.spn_sine_hz = QDoubleSpinBox()
        self.spn_sine_hz.setRange(0.10, 2.50)
        self.spn_sine_hz.setSingleStep(0.10)
        self.spn_sine_hz.setValue(0.65)
        gl.addWidget(self.spn_sine_hz, 1, 1)

        gl.addWidget(QLabel("正弦幅值 (%):"), 1, 2)
        self.spn_sine_amp = QSpinBox()
        self.spn_sine_amp.setRange(10, 85)
        self.spn_sine_amp.setValue(45)
        gl.addWidget(self.spn_sine_amp, 1, 3)

        gl.addWidget(QLabel("MIT Kp:"), 2, 0)
        self.spn_kp = QDoubleSpinBox()
        self.spn_kp.setRange(0.2, 6.0)
        self.spn_kp.setSingleStep(0.2)
        self.spn_kp.setValue(2.0)
        self.spn_kp.valueChanged.connect(self._on_live_gains_changed)
        gl.addWidget(self.spn_kp, 2, 1)

        gl.addWidget(QLabel("MIT Kd:"), 2, 2)
        self.spn_kd = QDoubleSpinBox()
        self.spn_kd.setRange(0.02, 1.50)
        self.spn_kd.setSingleStep(0.05)
        self.spn_kd.setValue(0.20)
        self.spn_kd.valueChanged.connect(self._on_live_gains_changed)
        gl.addWidget(self.spn_kd, 2, 3)

        self.chk_passive_mirror = QCheckBox("只读监控时令期望姿态同步跟随真机 (被动镜像模式)")
        self.chk_passive_mirror.setChecked(False)
        self.chk_passive_mirror.toggled.connect(lambda v: setattr(self, "_follow_real_in_passive", bool(v)))
        gl.addWidget(self.chk_passive_mirror, 3, 0, 1, 4)
        vbox.addWidget(grp_src)

        # Execution actions (Grey-box preview vs Live Hardware)
        grp_exec = QGroupBox("三维仿真预演 / 真机闭环执行")
        el = QVBoxLayout(grp_exec)
        row_sim = QHBoxLayout()
        self.btn_sim_toggle = QPushButton("▶ 启动灰盒电-机仿真预演 (零硬件)")
        self.btn_sim_toggle.setObjectName("PrimaryBtn")
        self.btn_sim_toggle.clicked.connect(self._on_toggle_sim_preview)
        row_sim.addWidget(self.btn_sim_toggle)

        btn_sync_from_real = QPushButton("期望 ← 对齐当前反馈")
        btn_sync_from_real.clicked.connect(lambda: self._set_manual_desired_policy(self.q_real_policy))
        row_sim.addWidget(btn_sync_from_real)
        el.addLayout(row_sim)

        row_hw = QHBoxLayout()
        self.chk_live_arm_ok = QCheckBox("已确认灵巧手周围无遮挡")
        row_hw.addWidget(self.chk_live_arm_ok)
        self.chk_live_recover = QCheckBox("自动解除急停锁存")
        self.chk_live_recover.setChecked(True)
        row_hw.addWidget(self.chk_live_recover)
        el.addLayout(row_hw)

        row_hw_btns = QHBoxLayout()
        self.btn_live_start = QPushButton("⚡ 启动真机 50Hz 闭环跟踪")
        self.btn_live_start.setObjectName("LiveMotionBtn")
        self.btn_live_start.clicked.connect(self._on_start_live_control)
        row_hw_btns.addWidget(self.btn_live_start)

        self.btn_live_stop = QPushButton("■ 停止闭环并切回只读")
        self.btn_live_stop.setEnabled(False)
        self.btn_live_stop.clicked.connect(lambda: self.hw_worker.request_stop_live())
        row_hw_btns.addWidget(self.btn_live_stop)
        el.addLayout(row_hw_btns)
        vbox.addWidget(grp_exec)

        # Preset pose buttons + 21-DoF interactive sliders
        grp_pose = QGroupBox("预设手势与 21 自由度期望关节角调节")
        pl = QVBoxLayout(grp_pose)
        preset_row = QHBoxLayout()
        for label, key in (("张开归零", "zero"), ("自然微屈", "relax"), ("拇食对捏", "pinch"), ("五指抓握", "grasp"), ("拇指45°差速", "thumb_diff")):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, k=key: self._apply_pose_preset(k))
            preset_row.addWidget(b)
        pl.addLayout(preset_row)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        sc_host = QWidget()
        sc_grid = QGridLayout(sc_host)
        sc_grid.setContentsMargins(4, 4, 4, 4)
        sc_grid.setVerticalSpacing(4)

        self._sliders_policy = [None] * DOF  # type: ignore[list-item]
        self._slider_labels = [None] * DOF  # type: ignore[list-item]
        row_i = 0
        for fg in FINGER_ORDER:
            hdr = QLabel(f"── {fg.upper()} ──")
            hdr.setStyleSheet("color: #38bdf8; font-weight: bold; margin-top: 3px;")
            sc_grid.addWidget(hdr, row_i, 0, 1, 3)
            row_i += 1
            for jn in FINGER_JOINTS[fg]:
                p_idx = POLICY_JOINT_NAMES.index(jn)
                m_idx = SDK_JOINT_NAMES.index(jn)
                lo_d, hi_d = HW_LIMITS_DEG[jn]
                short = jn.replace("right_", "").replace("_joint", "")
                sc_grid.addWidget(QLabel(f"M{m_idx:02d} {short}"), row_i, 0)
                sld = QSlider(Qt.Orientation.Horizontal)
                sld.setRange(int(round(lo_d * 10)), int(round(hi_d * 10)))
                sld.setValue(0)
                sld.valueChanged.connect(lambda _v, pi=p_idx: self._on_joint_slider_changed(pi))
                sc_grid.addWidget(sld, row_i, 1)
                val_lbl = QLabel("  0.0°")
                val_lbl.setMinimumWidth(52)
                sc_grid.addWidget(val_lbl, row_i, 2)
                self._sliders_policy[p_idx] = sld
                self._slider_labels[p_idx] = val_lbl
                row_i += 1
        scroll.setWidget(sc_host)
        pl.addWidget(scroll, 1)
        vbox.addWidget(grp_pose, 1)
        return page

    def _build_tab_replay(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setSpacing(8)

        grp_load = QGroupBox("加载真机采数或基准数据集 (期望 vs 真机三维回放)")
        gl = QVBoxLayout(grp_load)
        r1 = QHBoxLayout()
        btn_bundled = QPushButton("加载内置 21-DoF 多工况数据集")
        btn_bundled.clicked.connect(lambda: self._load_replay_path(default_dataset_path()))
        r1.addWidget(btn_bundled)

        btn_open_file = QPushButton("打开 feedback.npz / manifest.json...")
        btn_open_file.setObjectName("PrimaryBtn")
        btn_open_file.clicked.connect(self._on_browse_replay_file)
        r1.addWidget(btn_open_file)
        gl.addLayout(r1)

        self.lbl_replay_path = QLabel("当前未载入数据")
        self.lbl_replay_path.setWordWrap(True)
        self.lbl_replay_path.setStyleSheet("color: #94a3b8; font-size: 11px;")
        gl.addWidget(self.lbl_replay_path)

        r2 = QHBoxLayout()
        r2.addWidget(QLabel("轨迹片段:"))
        self.cmb_replay_seg = QComboBox()
        self.cmb_replay_seg.currentIndexChanged.connect(self._on_replay_segment_selected)
        r2.addWidget(self.cmb_replay_seg, 1)
        gl.addLayout(r2)
        vbox.addWidget(grp_load)

        grp_ctrl = QGroupBox("时间轴同步控制")
        cl = QVBoxLayout(grp_ctrl)
        self.sld_replay = QSlider(Qt.Orientation.Horizontal)
        self.sld_replay.setRange(0, 100)
        self.sld_replay.valueChanged.connect(self._on_replay_scrubber_moved)
        cl.addWidget(self.sld_replay)

        r_play = QHBoxLayout()
        self.btn_replay_play = QPushButton("▶ 播放回放")
        self.btn_replay_play.setObjectName("PrimaryBtn")
        self.btn_replay_play.clicked.connect(self._on_toggle_replay_play)
        r_play.addWidget(self.btn_replay_play)

        r_play.addWidget(QLabel("倍速:"))
        self.cmb_replay_speed = QComboBox()
        for sp in ("0.25x", "0.5x", "1.0x", "2.0x"):
            self.cmb_replay_speed.addItem(sp, float(sp[:-1]))
        self.cmb_replay_speed.setCurrentIndex(2)
        r_play.addWidget(self.cmb_replay_speed)

        self.lbl_replay_time = QLabel("0.00 s / 0.00 s (帧 0/0)")
        r_play.addWidget(self.lbl_replay_time, 1)
        cl.addLayout(r_play)

        self.lbl_replay_metrics = QLabel("片段统计: —")
        self.lbl_replay_metrics.setWordWrap(True)
        self.lbl_replay_metrics.setStyleSheet(
            "background-color: #090e1a; border: 1px solid #1e293b; border-radius: 5px; padding: 8px; color: #34d399; font-weight: bold;"
        )
        cl.addWidget(self.lbl_replay_metrics)
        vbox.addWidget(grp_ctrl)
        vbox.addStretch(1)
        return page

    def _build_tab_diagnostics(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        self.tbl_joints = QTableWidget(DOF, 7)
        self.tbl_joints.setHorizontalHeaderLabels(["电机", "关节名称", "期望 (°)", "反馈 (°)", "误差 (°)", "电流 (mA)", "限位 / 状态"])
        self.tbl_joints.verticalHeader().setVisible(False)
        hdr = self.tbl_joints.horizontalHeader()
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for col, px_w in ((0, 52), (2, 68), (3, 68), (4, 68), (5, 76), (6, 120)):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.tbl_joints.setColumnWidth(col, px_w)
        for m_idx, jn in enumerate(SDK_JOINT_NAMES):
            short = jn.replace("right_", "").replace("_joint", "")
            self.tbl_joints.setItem(m_idx, 0, QTableWidgetItem(f"M{m_idx:02d}"))
            self.tbl_joints.setItem(m_idx, 1, QTableWidgetItem(short))
            for c in range(2, 7):
                self.tbl_joints.setItem(m_idx, c, QTableWidgetItem("—"))
        vbox.addWidget(self.tbl_joints, 1)
        return page

    def _build_tab_sysid(self) -> QWidget:
        page = QWidget()
        vbox = QVBoxLayout(page)
        vbox.setSpacing(8)

        grp_wf = QGroupBox("一键安全采数 · 三阶段混合辨识 · 多仿真器资产导出")
        wl = QVBoxLayout(grp_wf)

        ds_row = QHBoxLayout()
        ds_row.addWidget(QLabel("辨识数据集:"))
        self.edt_fit_dataset = QLineEdit(str(default_dataset_path()))
        self.edt_fit_dataset.setPlaceholderText("manifest.json 采数目录 / feedback.npz / .npz 数据集")
        ds_row.addWidget(self.edt_fit_dataset, 1)
        btn_pick_ds = QPushButton("浏览...")
        btn_pick_ds.clicked.connect(self._on_browse_fit_dataset)
        ds_row.addWidget(btn_pick_ds)
        wl.addLayout(ds_row)

        self.lbl_active_model = QLabel(f"当前活跃灰盒模型: {self._active_config_path.name} (serial={self.unified_cfg.serial_number})")
        self.lbl_active_model.setStyleSheet("color: #38bdf8; font-size: 11px;")
        self.lbl_active_model.setWordWrap(True)
        wl.addWidget(self.lbl_active_model)

        r1 = QHBoxLayout()
        btn_dry = QPushButton("① 采数 Dry-Run 碰撞/限位预检")
        btn_dry.clicked.connect(lambda: self._start_cli_collect(live=False))
        r1.addWidget(btn_dry)

        btn_col_live = QPushButton("⚡ 启动 50Hz 实机正交采数 (Quick)")
        btn_col_live.setObjectName("LiveMotionBtn")
        btn_col_live.clicked.connect(lambda: self._start_cli_collect(live=True))
        r1.addWidget(btn_col_live)
        wl.addLayout(r1)

        r2 = QHBoxLayout()
        btn_fit = QPushButton("② 运行 21-DoF C 核并行辨识 (fit)")
        btn_fit.setObjectName("PrimaryBtn")
        btn_fit.clicked.connect(self._start_cli_fit)
        r2.addWidget(btn_fit)

        btn_exp = QPushButton("③ 导出独立 MuJoCo + Isaac Lab + DR")
        btn_exp.clicked.connect(self._run_quick_export)
        r2.addWidget(btn_exp)

        btn_stop_job = QPushButton("停止后台任务")
        btn_stop_job.clicked.connect(lambda: self.backend_state.stop_active_job())
        r2.addWidget(btn_stop_job)
        wl.addLayout(r2)

        self.prg_job = QProgressBar()
        self.prg_job.setRange(0, 100)
        self.prg_job.setValue(0)
        wl.addWidget(self.prg_job)

        self.lbl_job_stage = QLabel("后台任务状态: 空闲")
        self.lbl_job_stage.setStyleSheet("color: #94a3b8;")
        wl.addWidget(self.lbl_job_stage)
        vbox.addWidget(grp_wf)

        grp_log = QGroupBox("运行与通信事件日志")
        ll = QVBoxLayout(grp_log)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumBlockCount(500)
        ll.addWidget(self.txt_log, 1)
        vbox.addWidget(grp_log, 1)
        return page

    # ==================== HELPERS & EVENT HANDLERS ====================

    def _current_conn_args(self) -> tuple[str | None, int, str | None]:
        raw_p = self.cmb_port.currentText().strip()
        port = None if (not raw_p or "自动" in raw_p or raw_p.lower() == "auto") else raw_p
        slave_id = int(self.spn_slave.value())
        serial = self.edt_serial.text().strip() or None
        return port, slave_id, serial

    def _refresh_serial_ports(self, select_port: str | None = None) -> None:
        prev = select_port or self.cmb_port.currentText().strip()
        ports = list_serial_ports()
        self.cmb_port.clear()
        self.cmb_port.addItem("自动检测 (Auto)")
        for p in ports:
            self.cmb_port.addItem(p)
        if prev and prev != "自动检测 (Auto)":
            idx = self.cmb_port.findText(prev)
            if idx >= 0:
                self.cmb_port.setCurrentIndex(idx)
            else:
                self.cmb_port.setEditText(prev)
        elif ports:
            self.cmb_port.setCurrentIndex(1)

    def _append_log(self, level: str, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        tag = {"ok": "OK", "warn": "WARN", "error": "ERR"}.get(level, "INFO")
        self.txt_log.appendPlainText(f"[{ts}] [{tag}] {text}")

    def _on_render_opts_changed(self) -> None:
        self.viewport.view_mode = str(self.cmb_view_mode.currentData())
        self.viewport.show_trails = self.chk_trails.isChecked()
        self.viewport.thermal_tint = self.chk_thermal.isChecked()
        self.viewport.mark_dirty()
        self.viewport.update()

    def _on_right_tab_changed(self, idx: int) -> None:
        if idx == 2:
            self._refresh_diagnostics_table(force=True)

    def _on_live_gains_changed(self) -> None:
        if self._hw_state == "live_control":
            self.hw_worker.request_set_gains(float(self.spn_kp.value()), float(self.spn_kd.value()))

    def _on_browse_fit_dataset(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "选择辨识数据集 (manifest.json / feedback.npz / .npz)",
            str(self.work_root),
            "REVO3 Datasets (*.npz *.json)",
        )
        if fp:
            self._load_replay_path(Path(fp))

    def _on_plot_joint_changed(self) -> None:
        m_idx = int(self.cmb_plot_joint.currentData() or 0)
        short = SDK_JOINT_NAMES[m_idx].replace("right_", "").replace("_joint", "")
        self.waveform.joint_title = f"M{m_idx:02d} · {short}"
        if self._replay_active_seg is not None and not self._sim_preview_active and self._hw_state == "disconnected":
            self._sync_replay_waveform()
        else:
            self.waveform.clear_series()

    def _set_manual_desired_policy(self, q_pol: np.ndarray) -> None:
        q_pol = np.asarray(q_pol, dtype=np.float64).reshape(DOF)
        self.q_des_policy = q_pol.copy()
        self.dq_des_policy.fill(0.0)
        self._suppress_slider_cb = True
        try:
            for pi in range(DOF):
                deg = math.degrees(float(q_pol[pi]))
                self._sliders_policy[pi].setValue(int(round(deg * 10.0)))
                self._slider_labels[pi].setText(f"{deg:+5.1f}°")
        finally:
            self._suppress_slider_cb = False
        self.hw_worker.set_desired_sdk(self.q_des_policy[_POL_TO_SDK])

    def _apply_pose_preset(self, name: str) -> None:
        self.cmb_traj_src.setCurrentIndex(0)
        self._replay_playing = False
        self.viewport.clear_trails()
        q_pol = _build_pose_preset_policy(name)
        self._set_manual_desired_policy(q_pol)
        if not self._sim_preview_active and self._hw_state == "disconnected":
            self.viewport.update_poses(
                self.q_des_policy,
                self.q_real_policy,
                self.effort_policy,
                record_trail=False,
                source_label=f"预设姿态 ({name})",
            )

    def _on_joint_slider_changed(self, policy_idx: int) -> None:
        if self._suppress_slider_cb:
            return
        if self.cmb_traj_src.currentData() != "manual":
            self.cmb_traj_src.setCurrentIndex(0)
        self._replay_playing = False
        deg = self._sliders_policy[policy_idx].value() / 10.0
        self._slider_labels[policy_idx].setText(f"{deg:+5.1f}°")
        self.q_des_policy[policy_idx] = math.radians(deg)
        self.dq_des_policy.fill(0.0)
        self.hw_worker.set_desired_sdk(self.q_des_policy[_POL_TO_SDK])
        if not self._sim_preview_active and self._hw_state == "disconnected":
            self.viewport.update_poses(self.q_des_policy, self.q_real_policy, self.effort_policy, source_label="手动调节期望角")

    def _on_traj_source_changed(self) -> None:
        self._sim_t0 = time.perf_counter()
        self._replay_playing = False
        self.viewport.clear_trails()

    def _evaluate_active_trajectory(self, t_elapsed: float) -> tuple[np.ndarray, np.ndarray]:
        src = str(self.cmb_traj_src.currentData())
        if src == "manual":
            return self.q_des_policy.copy(), np.zeros(DOF, dtype=np.float64)
        if src == "sine":
            freq = float(self.spn_sine_hz.value())
            amp_ratio = float(self.spn_sine_amp.value()) / 100.0
            w = 2.0 * math.pi * freq
            q = np.zeros(DOF, dtype=np.float64)
            dq = np.zeros(DOF, dtype=np.float64)
            for pi, jn in enumerate(POLICY_JOINT_NAMES):
                lo_r, hi_r = (math.radians(v) for v in HW_LIMITS_DEG[jn])
                if "_MPR_" in jn:
                    q[pi] = 0.0
                    continue
                phase = 0.35 * FINGER_ORDER.index(next(fg for fg in FINGER_ORDER if f"_{fg}_" in jn))
                mid = 0.5 * (lo_r + hi_r)
                half = 0.42 * amp_ratio * (hi_r - lo_r)
                q[pi] = np.clip(mid + half * math.sin(w * t_elapsed - phase), lo_r + 0.01, hi_r - 0.01)
                dq[pi] = half * w * math.cos(w * t_elapsed - phase)
            return q, dq
        if src in self._loaded_plans:
            plan = self._loaded_plans[src]
            qp = plan["q_policy"]
            dqp = plan["dq_policy"]
            idx = int(t_elapsed * plan["rate_hz"]) % len(qp)
            return qp[idx].copy(), dqp[idx].copy()
        return self.q_des_policy.copy(), np.zeros(DOF, dtype=np.float64)

    def _on_toggle_sim_preview(self) -> None:
        if self._hw_state in ("monitoring", "live_control"):
            QMessageBox.information(self, "提示", "当前已连接真机反馈，请先断开真机再运行纯离线灰盒仿真预演。")
            return
        self._sim_preview_active = not self._sim_preview_active
        self._replay_playing = False
        if self._sim_preview_active:
            self._sim_t0 = time.perf_counter()
            self.sim_stepper.reset(self.q_real_policy)
            self.viewport.clear_trails()
            self.waveform.clear_series()
            self.btn_sim_toggle.setText("⏸ 暂停灰盒电-机仿真预演")
            self._append_log("info", "已启动 21-DoF 电-机灰盒实时仿真预演 (含传输延迟、45°拇指差速、反电动势与摩擦)。")
        else:
            self.btn_sim_toggle.setText("▶ 启动灰盒电-机仿真预演 (零硬件)")

    def _on_scan_clicked(self) -> None:
        if self._scan_thread is not None and self._scan_thread.isRunning():
            return
        if self._hw_state in ("monitoring", "live_control"):
            QMessageBox.information(self, "提示", "当前已连接设备，如需重新扫描全总线请先点击「断开」。")
            return
        sdk_ok, _ = _sdk_available()
        if not sdk_ok:
            QMessageBox.warning(self, "缺少硬件 SDK", "当前环境未安装 bc_revo3_sdk，无法扫描物理 RS-485 总线。")
            return
        self._refresh_serial_ports()
        port, slave_id, _ = self._current_conn_args()
        self.btn_scan.setEnabled(False)
        self.btn_scan.setText("扫描中...")
        self._append_log("info", f"正在扫描 RS-485 总线 (port={port or 'auto'}, slave_id={slave_id})...")
        self._scan_thread = BusScanThread(port, slave_id)
        self._scan_thread.finished_scan.connect(self._on_scan_done)
        self._scan_thread.start()

    def _on_scan_done(self, ok: bool, devices: object, err: str) -> None:
        self.btn_scan.setEnabled(True)
        self.btn_scan.setText("🔍 扫描总线")
        if not ok:
            self._append_log("error", f"扫描失败：{err}")
            QMessageBox.warning(self, "总线扫描失败", err)
            return
        devs = list(devices) if isinstance(devices, list) else []
        if not devs:
            self._append_log("warn", "未发现 REVO3 灵巧手，请检查 24V 电源、USB-RS485 线缆及串口号。")
            return
        supported = [d for d in devs if d.get("firmware_supported", True)]
        unsupported = [d for d in devs if d.get("firmware_supported") is False]
        for ud in unsupported:
            min_fw = ud.get("min_firmware") or MIN_FIRMWARE_VERSION_STR
            self._append_log(
                "error",
                f"固件版本受限：检测到设备 {ud.get('serial')} ({ud.get('port')}) 固件为 {ud.get('firmware')!r}，"
                f"要求固件版本 >= {min_fw}，已禁止连接与控制，请先升级灵巧手固件！",
            )
        if supported:
            d0 = supported[0]
            if d0.get("port"):
                self._refresh_serial_ports(select_port=str(d0["port"]))
            if d0.get("slave_id"):
                self.spn_slave.setValue(int(d0["slave_id"]))
            if d0.get("serial"):
                self.edt_serial.setText(str(d0["serial"]))
            self._append_log(
                "ok",
                f"扫描发现 {len(supported)} 台符合固件要求 (>={MIN_FIRMWARE_VERSION_STR}) 的设备："
                f"{d0.get('serial')} ({d0.get('port')}, fw={d0.get('firmware')})",
            )
        if unsupported:
            bad_lines = "\n".join(
                f"• {u.get('serial') or '未知序列号'} ({u.get('port')}) — 当前固件: {u.get('firmware') or '未知'} (要求 >= {u.get('min_firmware') or MIN_FIRMWARE_VERSION_STR})"
                for u in unsupported
            )
            if not supported:
                self._on_hw_status_changed("error", f"固件受限 (<{MIN_FIRMWARE_VERSION_STR})")
            QMessageBox.warning(
                self,
                "灵巧手固件版本受限",
                f"当前软件限制 REVO3 控制器固件版本必须为 {MIN_FIRMWARE_VERSION_STR} 及之后版本：\n\n"
                f"{bad_lines}\n\n请先升级灵巧手固件后再连接。",
            )

    def _on_connect_clicked(self) -> None:
        sdk_ok, _ = _sdk_available()
        if not sdk_ok:
            QMessageBox.warning(self, "缺少硬件 SDK", "未检测到 bc_revo3_sdk，请使用完整硬件版安装包。")
            return
        self._sim_preview_active = False
        self.btn_sim_toggle.setText("▶ 启动灰盒电-机仿真预演 (零硬件)")
        self._replay_playing = False
        port, slave_id, serial = self._current_conn_args()
        self.waveform.clear_series()
        self.viewport.clear_trails()
        self.hw_worker.request_connect_monitor(port, slave_id, serial)

    def _on_disconnect_clicked(self) -> None:
        self.hw_worker.request_disconnect()

    def _on_start_live_control(self) -> None:
        if self._hw_state not in ("monitoring", "estop_latched"):
            QMessageBox.warning(self, "尚未连接", "请先点击「连接监控 (只读)」确认真机通信与关节角度正常，再启动闭环跟踪。")
            return
        if not self.chk_live_arm_ok.isChecked():
            QMessageBox.warning(self, "安全确认", "请先勾选「已确认灵巧手周围无遮挡」后再启动真机闭环运动！")
            return
        self._sim_t0 = time.perf_counter()
        self.hw_worker.request_start_live(
            kp=float(self.spn_kp.value()),
            kd=float(self.spn_kd.value()),
            recover_stop=self.chk_live_recover.isChecked(),
        )

    def _trigger_estop(self) -> None:
        self._sim_preview_active = False
        self.btn_sim_toggle.setText("▶ 启动灰盒电-机仿真预演 (零硬件)")
        self._replay_playing = False
        self.backend_state.stop_active_job()
        sdk_ok, _ = _sdk_available()
        if not sdk_ok:
            self._append_log("warn", "[E-STOP] 已停止所有本地仿真与后台任务（当前未安装 bc_revo3_sdk）。")
            return
        port, slave_id, serial = self._current_conn_args()
        self._append_log("warn", "[E-STOP] 正在下发硬件 software_stop() 并验证固件锁存回读...")
        self.hw_worker.request_estop(port, slave_id, serial)

    def _on_estop_confirmed(self, ok: bool, detail: str) -> None:
        if ok:
            self._append_log("warn", f"[E-STOP 已确认锁存] {detail}")
        else:
            self._append_log("error", f"[E-STOP 告警] {detail}")

    def _on_recover_clicked(self) -> None:
        sdk_ok, _ = _sdk_available()
        if not sdk_ok:
            QMessageBox.warning(self, "缺少硬件 SDK", "未安装 bc_revo3_sdk，无法执行硬件急停解除。")
            return
        port, slave_id, serial = self._current_conn_args()
        self.hw_worker.request_recover(port, slave_id, serial)

    def _on_hw_status_changed(self, code: str, text: str) -> None:
        self._hw_state = code
        styles = {
            "disconnected": ("#1e293b", "#94a3b8", f"● {text}"),
            "connecting": ("#1e3a8a", "#93c5fd", f"◌ {text}"),
            "monitoring": ("#064e3b", "#34d399", f"● 只读监控 · {text}"),
            "live_control": ("#065f46", "#6ee7b7", f"⚡ {text}"),
            "estop_latched": ("#7f1d1d", "#fca5a5", f"■ {text}"),
            "error": ("#7c2d12", "#fdba74", f"▲ {text}"),
        }
        bg, fg, label = styles.get(code, styles["disconnected"])
        self.lbl_status_badge.setText(label)
        self.lbl_status_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; padding: 4px 10px; border-radius: 5px; font-weight: bold;"
        )
        connected = code in ("monitoring", "live_control", "estop_latched")
        self.btn_disconnect.setEnabled(connected)
        self.btn_live_stop.setEnabled(code == "live_control")
        self.btn_live_start.setEnabled(code in ("monitoring", "estop_latched"))

    def _on_hw_telemetry(self, data: dict) -> None:
        q_sdk = np.asarray(data["q_meas_sdk"], dtype=np.float64)
        dq_sdk = np.asarray(data["dq_meas_sdk"], dtype=np.float64)
        eff_sdk = np.asarray(data["effort_sdk"], dtype=np.float64)
        self.q_real_policy = q_sdk[_SDK_TO_POL]
        self.dq_real_policy = dq_sdk[_SDK_TO_POL]
        self.effort_policy = eff_sdk[_SDK_TO_POL]
        if "limits_deg_sdk" in data:
            self.limits_deg_sdk = np.asarray(data["limits_deg_sdk"], dtype=np.float64)
        health = data.get("health", {})
        if "motor_fault_codes" in health and len(health["motor_fault_codes"]) == DOF:
            self.motor_faults_sdk = list(health["motor_fault_codes"])

        if data.get("mode") == "live_control" and "q_cmd_sdk" in data:
            q_cmd_pol = np.asarray(data["q_cmd_sdk"], dtype=np.float64)[_SDK_TO_POL]
            src_lbl = f"真机 50Hz 闭环 ({data.get('device', {}).get('serial', 'REVO3')})"
        else:
            if self._follow_real_in_passive:
                self._set_manual_desired_policy(self.q_real_policy)
            q_cmd_pol = self.q_des_policy
            src_lbl = f"真机实时反馈 ({data.get('device', {}).get('serial', 'REVO3')})"

        self.viewport.update_poses(q_cmd_pol, self.q_real_policy, self.effort_policy, source_label=src_lbl)
        self._push_live_waveform_sample(q_cmd_pol, self.q_real_policy, self.effort_policy)

    def _push_live_waveform_sample(self, q_des_pol: np.ndarray, q_real_pol: np.ndarray, eff_pol: np.ndarray) -> None:
        m_idx = int(self.cmb_plot_joint.currentData() or 0)
        p_idx = int(_POL_TO_SDK[m_idx])
        t_rel = time.perf_counter() - self._t_stream0
        self.waveform.append_sample(
            t_rel,
            math.degrees(float(q_des_pol[p_idx])),
            math.degrees(float(q_real_pol[p_idx])),
            float(eff_pol[p_idx]) * 1000.0,
        )

    # ==================== OFFLINE CAPTURE / DATASET REPLAY ====================

    def _on_browse_replay_file(self) -> None:
        fp, _ = QFileDialog.getOpenFileName(
            self,
            "选择 REVO3 采数文件 (feedback.npz / manifest.json / 数据集 .npz)",
            str(self.work_root),
            "REVO3 Captures (*.npz *.json)",
        )
        if fp:
            self._load_replay_path(Path(fp))

    def _load_single_feedback_npz(self, npz_file: Path, seg_name: str) -> dict[str, Any]:
        with np.load(str(npz_file), allow_pickle=True) as z:
            q_sdk = np.asarray(z["q"], dtype=np.float64)
            q_cmd_sdk = np.asarray(z["q_cmd"], dtype=np.float64) if "q_cmd" in z else q_sdk.copy()
            eff_sdk = np.asarray(z["effort"], dtype=np.float64) if "effort" in z else np.zeros_like(q_sdk)
            if "state_host_ns" in z:
                t_ns = np.asarray(z["state_host_ns"], dtype=np.int64)
                ts = (t_ns - t_ns[0]) * 1e-9
            elif "t" in z:
                ts = np.asarray(z["t"], dtype=np.float64)
                ts = ts - float(ts[0])
            else:
                ts = np.arange(len(q_sdk), dtype=np.float64) * 0.02
            valid = np.isfinite(q_sdk).all(axis=1) & np.isfinite(q_cmd_sdk).all(axis=1)
            q_sdk, q_cmd_sdk, eff_sdk, ts = q_sdk[valid], q_cmd_sdk[valid], eff_sdk[valid], ts[valid]
        return dict(
            name=seg_name,
            t_s=ts,
            q_cmd_policy=q_cmd_sdk[:, _SDK_TO_POL].copy(),
            q_meas_policy=q_sdk[:, _SDK_TO_POL].copy(),
            effort_policy=eff_sdk[:, _SDK_TO_POL].copy(),
        )

    def _resolve_fit_dataset_target(self, path: Path) -> Path:
        p = path.expanduser().resolve()
        if p.is_file():
            if p.name == "manifest.json":
                return p.parent
            if p.name in ("feedback.npz", "raw_pace_order.npz"):
                if (p.parent.parent / "manifest.json").is_file():
                    return p.parent.parent
                return p.parent
            if is_bundled_npz_dataset(p):
                return p
        return p

    def _load_replay_path(self, path: Path, *, silent: bool = False) -> None:
        try:
            segs: dict[str, dict[str, Any]] = {}
            if path.is_dir() and (path / "manifest.json").is_file():
                path = path / "manifest.json"
            elif path.is_dir() and (path / "feedback.npz").is_file():
                path = path / "feedback.npz"
            if path.name == "manifest.json":
                raw = json.loads(path.read_text(encoding="utf-8"))
                for cap in raw.get("captures", []):
                    fb = (path.parent / cap["path"] / "feedback.npz").resolve()
                    if fb.is_file():
                        cid = str(cap.get("id", fb.parent.name))
                        segs[cid] = self._load_single_feedback_npz(fb, cid)
            elif path.suffix == ".npz":
                if is_bundled_npz_dataset(path):
                    _, raw_segs = load_npz_dataset(path)
                    split_segs = ensure_disjoint_holdout_splits(raw_segs)
                    for sname, s in split_segs.items():
                        ts = np.asarray(s["t_state"], dtype=np.float64)
                        ts = ts - float(ts[0])
                        tc = np.asarray(s["t_cmd"], dtype=np.float64) - float(s["t_state"][0])
                        q_cmd_interp = np.empty_like(s["q_meas"])
                        for j in range(DOF):
                            q_cmd_interp[:, j] = np.interp(ts, tc, s["q_cmd"][:, j])
                        segs[sname] = dict(
                            name=sname,
                            t_s=ts,
                            q_cmd_policy=q_cmd_interp,
                            q_meas_policy=np.asarray(s["q_meas"], dtype=np.float64),
                            effort_policy=np.asarray(s["effort_a"], dtype=np.float64),
                        )
                else:
                    segs[path.stem] = self._load_single_feedback_npz(path, path.stem)
            if not segs:
                raise ValueError(f"未在 {path} 中解析到有效轨迹帧")

            fit_target = str(self._resolve_fit_dataset_target(path))
            self.backend_state.last_dataset = fit_target
            if hasattr(self, "edt_fit_dataset"):
                self.edt_fit_dataset.setText(fit_target)

            self._replay_segments = segs
            self.lbl_replay_path.setText(f"已载入: {path} (共 {len(segs)} 段轨迹)")
            self.cmb_replay_seg.blockSignals(True)
            self.cmb_replay_seg.clear()
            for sname in segs:
                self.cmb_replay_seg.addItem(sname, sname)
            self.cmb_replay_seg.blockSignals(False)
            self._on_replay_segment_selected()
            if not silent:
                self._append_log("ok", f"已载入回放数据集：{path.name} ({len(segs)} 个片段)")
        except Exception as exc:
            if not silent:
                self._append_log("error", f"载入回放文件失败：{exc}")
                QMessageBox.warning(self, "载入失败", str(exc))

    def _on_replay_segment_selected(self) -> None:
        sname = str(self.cmb_replay_seg.currentData() or "")
        seg = self._replay_segments.get(sname)
        if seg is None:
            return
        self._replay_active_seg = seg
        n = len(seg["t_s"])
        self.sld_replay.blockSignals(True)
        self.sld_replay.setRange(0, max(0, n - 1))
        self.sld_replay.setValue(0)
        self.sld_replay.blockSignals(False)
        self._replay_frame_idx = 0

        err_deg = np.rad2deg(seg["q_cmd_policy"] - seg["q_meas_policy"])
        rmse = float(np.sqrt(np.mean(err_deg * err_deg)))
        max_e = float(np.max(np.abs(err_deg)))
        peak_i = float(np.max(np.abs(seg["effort_policy"]))) * 1000.0
        dur = float(seg["t_s"][-1]) if n > 0 else 0.0
        self.lbl_replay_metrics.setText(
            f"片段 [{sname}] · 时长 {dur:.2f}s ({n} 帧)\n"
            f"全手期望 vs 真机 RMSE: {rmse:.3f}°  |  峰值跟踪偏差: {max_e:.2f}°  |  峰值电流: {peak_i:.0f} mA"
        )
        self.viewport.clear_trails()
        if not self._sim_preview_active and self._hw_state == "disconnected":
            self._sync_replay_waveform()
            self._apply_replay_frame(0, record_trail=False)

    def _sync_replay_waveform(self) -> None:
        seg = self._replay_active_seg
        if seg is None:
            return
        m_idx = int(self.cmb_plot_joint.currentData() or 0)
        p_idx = int(_POL_TO_SDK[m_idx])
        self.waveform.set_full_series(
            seg["t_s"],
            np.rad2deg(seg["q_cmd_policy"][:, p_idx]),
            np.rad2deg(seg["q_meas_policy"][:, p_idx]),
            seg["effort_policy"][:, p_idx] * 1000.0,
            playhead_idx=self._replay_frame_idx,
        )

    def _apply_replay_frame(self, idx: int, *, record_trail: bool = True) -> None:
        seg = self._replay_active_seg
        if seg is None or len(seg["t_s"]) == 0:
            return
        n = len(seg["t_s"])
        idx = int(np.clip(idx, 0, n - 1))
        self._replay_frame_idx = idx
        self.q_des_policy = seg["q_cmd_policy"][idx].copy()
        self.q_real_policy = seg["q_meas_policy"][idx].copy()
        self.effort_policy = seg["effort_policy"][idx].copy()
        self.lbl_replay_time.setText(f"{seg['t_s'][idx]:.2f} s / {seg['t_s'][-1]:.2f} s (帧 {idx + 1}/{n})")
        self.waveform.set_playhead_ratio(float(idx) / max(1, n - 1))
        self.viewport.update_poses(
            self.q_des_policy,
            self.q_real_policy,
            self.effort_policy,
            record_trail=record_trail,
            source_label=f"采数回放 · {seg['name']}",
        )

    def _on_replay_scrubber_moved(self, val: int) -> None:
        if self._hw_state in ("monitoring", "live_control"):
            return
        self._sim_preview_active = False
        self.btn_sim_toggle.setText("▶ 启动灰盒电-机仿真预演 (零硬件)")
        self._apply_replay_frame(int(val), record_trail=True)

    def _on_toggle_replay_play(self) -> None:
        if self._replay_active_seg is None:
            return
        if self._hw_state in ("monitoring", "live_control"):
            QMessageBox.information(self, "提示", "请先断开真机实时监控后再播放离线采数回放。")
            return
        self._sim_preview_active = False
        self.btn_sim_toggle.setText("▶ 启动灰盒电-机仿真预演 (零硬件)")
        self._replay_playing = not self._replay_playing
        if self._replay_playing:
            self._sync_replay_waveform()
            self.btn_replay_play.setText("⏸ 暂停回放")
        else:
            self.btn_replay_play.setText("▶ 播放回放")

    # ==================== SYSID SUBPROCESS ACTIONS & SNAPSHOT ====================

    def _start_cli_collect(self, *, live: bool) -> None:
        if live and self._hw_state != "disconnected":
            QMessageBox.information(self, "串口占用提示", "实机采数使用独立隔离进程独占串口，请先点击顶部「断开」释放实时监控连接。")
            return
        if live and not self.chk_live_arm_ok.isChecked():
            QMessageBox.warning(self, "安全确认", "启动实机采数前请先在控制页勾选「已确认灵巧手周围无遮挡」。")
            return
        out_dir = self.work_root / "captures" / f"revo3_quick_{time.strftime('%Y%m%d_%H%M%S')}"
        cmd = build_internal_module_cmd("revo3_unified", "collect", "--mode", "quick", "--out", str(out_dir), unbuffered=True)
        port, slave_id, serial = self._current_conn_args()
        if port:
            cmd.extend(["--port", port])
        cmd.extend(["--slave-id", str(slave_id)])
        if serial:
            cmd.extend(["--serial", serial])
        if live:
            cmd.extend(["--run", "--recover-stop"])
        def _on_collect_done(_job: dict) -> dict:
            if live and (out_dir / "manifest.json").is_file():
                self.backend_state.last_dataset = str(out_dir)
                return dict(dry_run=False, dataset=str(out_dir))
            return dict(dry_run=True, out_dir=str(out_dir))

        try:
            self.backend_state.start_subprocess_job(
                "collect", cmd, meta=dict(run=live, out=str(out_dir)), on_done=_on_collect_done
            )
        except Exception as exc:
            QMessageBox.warning(self, "任务启动失败", str(exc))

    def _reload_active_config(self, cfg_file: Path) -> None:
        cfg_file = Path(cfg_file).expanduser().resolve()
        self.unified_cfg = UnifiedConfig.load(cfg_file)
        self._active_config_path = cfg_file
        self.sim_stepper = LiveGreyBoxStepper(self.unified_cfg, dt=0.002)
        self.sim_stepper.reset(self.q_real_policy)
        self.lbl_active_model.setText(
            f"当前活跃灰盒模型: {cfg_file.parent.name}/{cfg_file.name} (serial={self.unified_cfg.serial_number})"
        )

    def _start_cli_fit(self) -> None:
        ds = (self.edt_fit_dataset.text().strip() if hasattr(self, "edt_fit_dataset") else "") or self.backend_state.last_dataset or str(default_dataset_path())
        self.backend_state.last_dataset = ds
        out_dir = self.work_root / "outputs" / f"revo3_fit_{time.strftime('%Y%m%d_%H%M%S')}"
        cmd = build_internal_module_cmd(
            "revo3_unified", "fit", "--dataset", ds, "--out", str(out_dir), "--standalone", unbuffered=True
        )

        def _on_fit_done(_job: dict) -> dict:
            cfg_p = (out_dir / "revo3_right_unified.json").resolve()
            if not cfg_p.is_file():
                raise ValueError("未找到本次辨识的模型文件，请检查输出目录。")
            cfg = UnifiedConfig.load(cfg_p)
            return dict(out_dir=str(out_dir), config_json=str(cfg_p), serial_number=cfg.serial_number)

        try:
            self.backend_state.start_subprocess_job(
                "fit", cmd, meta=dict(dataset=ds, out=str(out_dir)), on_done=_on_fit_done
            )
        except Exception as exc:
            QMessageBox.warning(self, "辨识启动失败", str(exc))

    def _run_quick_export(self) -> None:
        from .exporter import export_all_assets

        out_dir = self.work_root / "outputs" / f"revo3_export_{time.strftime('%Y%m%d_%H%M%S')}"
        exported = export_all_assets(
            self.unified_cfg,
            out_dir,
            kp_cmd=float(self.spn_kp.value()),
            kd_cmd=float(self.spn_kd.value()),
            standalone=True,
        )
        self._append_log("ok", f"已导出独立 MuJoCo + Isaac Lab 资产包 -> {out_dir} ({len(exported)} 个文件)")

    def _on_save_snapshot_clicked(self) -> None:
        out_p = self.work_root / f"revo3_3d_view_{time.strftime('%Y%m%d_%H%M%S')}.png"
        pix = self.viewport.grab()
        pix.save(str(out_p), "PNG")
        self._append_log("ok", f"已保存三维视口截图 -> {out_p}")

    # ==================== 30 HZ MAIN UI TICK ====================

    def _on_ui_tick(self) -> None:
        # 1. Drive live desired trajectory when in Live Hardware Control or Grey-Box Sim Preview
        if self._hw_state == "live_control":
            t_el = time.perf_counter() - self._sim_t0
            q_pol, dq_pol = self._evaluate_active_trajectory(t_el)
            self.q_des_policy = q_pol
            self.dq_des_policy = dq_pol
            self.hw_worker.set_desired_sdk(q_pol[_POL_TO_SDK], dq_pol[_POL_TO_SDK])

        elif self._sim_preview_active:
            t_el = time.perf_counter() - self._sim_t0
            q_pol, dq_pol = self._evaluate_active_trajectory(t_el)
            self.q_des_policy = q_pol
            self.dq_des_policy = dq_pol
            q_sim, dq_sim, i_sim = self.sim_stepper.step_frame(
                q_pol,
                dq_pol,
                kp_cmd=float(self.spn_kp.value()),
                kd_cmd=float(self.spn_kd.value()),
                substeps=16,
            )
            self.q_real_policy = q_sim
            self.dq_real_policy = dq_sim
            self.effort_policy = i_sim
            self.viewport.update_poses(q_pol, q_sim, i_sim, source_label="灰盒电-机实时仿真")
            self._push_live_waveform_sample(q_pol, q_sim, i_sim)

        elif self._replay_playing and self._replay_active_seg is not None:
            seg = self._replay_active_seg
            n = len(seg["t_s"])
            if n > 1:
                dt_med = max(1e-3, float(seg["t_s"][-1]) / max(1, n - 1))
                speed = float(self.cmb_replay_speed.currentData() or 1.0)
                step_frames = max(1, int(round((0.033 * speed) / dt_med)))
                nxt = self._replay_frame_idx + step_frames
                if nxt >= n:
                    nxt = 0
                    self.viewport.clear_trails()
                self.sld_replay.blockSignals(True)
                self.sld_replay.setValue(nxt)
                self.sld_replay.blockSignals(False)
                self._apply_replay_frame(nxt, record_trail=True)

        # 2. Drain background CLI subprocess notifications
        while not self._sse_queue.empty():
            try:
                raw_msg = self._sse_queue.get_nowait()
            except queue.Empty:
                break
            for line in raw_msg.splitlines():
                if line.startswith("data: "):
                    try:
                        obj = json.loads(line[6:])
                    except Exception:
                        continue
                    if "text" in obj:
                        self._append_log(obj.get("level", "info"), obj["text"])
                    elif "status" in obj and "progress" in obj:
                        self.prg_job.setValue(int(round(float(obj.get("progress", 0.0)))))
                        self.lbl_job_stage.setText(f"后台任务 ({obj.get('kind')}): {obj.get('stage')}")
                        jid = str(obj.get("id") or "")
                        if obj.get("status") == "succeeded" and jid and jid not in self._handled_job_ids:
                            self._handled_job_ids.add(jid)
                            res_d = obj.get("result") or {}
                            if obj.get("kind") == "collect" and res_d.get("dataset"):
                                ds_new = Path(str(res_d["dataset"]))
                                if ds_new.exists():
                                    self._load_replay_path(ds_new, silent=True)
                                    self._append_log("ok", f"[实采已同步] 已自动切换辨识数据集与三维回放至 -> {ds_new}")
                            elif obj.get("kind") == "fit" and res_d.get("config_json"):
                                cfg_new = Path(str(res_d["config_json"]))
                                if cfg_new.is_file():
                                    try:
                                        self._reload_active_config(cfg_new)
                                        self._append_log("ok", f"[辨识模型已生效] 三维灰盒仿真与一键导出已切换至新模型 -> {cfg_new}")
                                    except Exception as exc:
                                        self._append_log("warn", f"加载新辨识模型失败：{exc}")

        # 3. Refresh 21-joint diagnostics table only when Tab 3 is active (10 Hz throttled + string-diff cached)
        if self.right_tabs.currentIndex() == 2:
            self._refresh_diagnostics_table(force=False)

    def _refresh_diagnostics_table(self, *, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and (now - self._last_tbl_update_t < 0.095):
            return
        self._last_tbl_update_t = now

        q_des_sdk_deg = np.rad2deg(self.q_des_policy[_POL_TO_SDK])
        q_real_sdk_deg = np.rad2deg(self.q_real_policy[_POL_TO_SDK])
        eff_sdk_ma = self.effort_policy[_POL_TO_SDK] * 1000.0

        self.tbl_joints.setUpdatesEnabled(False)
        try:
            for m_idx in range(DOF):
                row_c = self._tbl_cache[m_idx]
                qd = float(q_des_sdk_deg[m_idx])
                qr = float(q_real_sdk_deg[m_idx])
                err = qd - qr
                ma = float(eff_sdk_ma[m_idx])
                lo, hi = self.limits_deg_sdk[m_idx]
                fault = int(self.motor_faults_sdk[m_idx])

                s_qd = f"{qd:+6.1f}"
                if row_c[2] != s_qd:
                    row_c[2] = s_qd
                    self.tbl_joints.item(m_idx, 2).setText(s_qd)

                s_qr = f"{qr:+6.1f}"
                if row_c[3] != s_qr:
                    row_c[3] = s_qr
                    self.tbl_joints.item(m_idx, 3).setText(s_qr)

                s_err = f"{err:+6.2f}"
                if row_c[4] != s_err:
                    row_c[4] = s_err
                    err_item = self.tbl_joints.item(m_idx, 4)
                    err_item.setText(s_err)
                    err_item.setForeground(self._brush_err if abs(err) > 6.0 else self._brush_ok)

                s_ma = f"{ma:+6.0f}"
                if row_c[5] != s_ma:
                    row_c[5] = s_ma
                    self.tbl_joints.item(m_idx, 5).setText(s_ma)

                if fault:
                    s_st = f"FAULT 0x{fault:02X}"
                    b_st = self._brush_fault
                elif qr < lo - 1.5 or qr > hi + 1.5:
                    s_st = f"超限 [{lo:.0f},{hi:.0f}]"
                    b_st = self._brush_warn
                else:
                    s_st = f"OK [{lo:.0f}..{hi:.0f}°]"
                    b_st = self._brush_muted
                if row_c[6] != s_st:
                    row_c[6] = s_st
                    st_item = self.tbl_joints.item(m_idx, 6)
                    st_item.setText(s_st)
                    st_item.setForeground(b_st)
        finally:
            self.tbl_joints.setUpdatesEnabled(True)

    def _shutdown_resources(self) -> None:
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._tick_timer.stop()
        self.backend_state.unsubscribe(self._sse_queue)
        self.backend_state.stop_active_job()
        self.hw_worker.shutdown()
        self.viewport.close_gl()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._shutdown_resources()
        super().closeEvent(event)


def run_qt_self_test(snapshot_path: Path | None = None) -> dict[str, Any]:
    """Automated headless/desktop smoke test verifying PySide6 UI + MuJoCo 3D dual-pose rendering + C kernel."""
    ensure_mujoco_gl_env()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    win = Revo3QtMainWindow()
    win.show()
    app.processEvents()

    # Drive 10 steps of sine grey-box preview so Desired Ghost != Simulated Feedback
    win.cmb_traj_src.setCurrentIndex(1)  # sine
    win._on_toggle_sim_preview()
    for _ in range(10):
        win._on_ui_tick()
        app.processEvents()

    rgb_dual = win.viewport.render_rgb_frame(width=960, height=620)
    win.viewport.view_mode = "feedback_only"
    rgb_real_only = win.viewport.render_rgb_frame(width=960, height=620)
    win.viewport.view_mode = "overlay"
    win.viewport.repaint()
    app.processEvents()

    win_pix = win.grab()
    if snapshot_path is not None:
        snapshot_path = Path(snapshot_path).expanduser().resolve()
        snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        win_pix.save(str(snapshot_path), "PNG")

    diff_pixels = 0
    mean_luma = 0.0
    if rgb_dual is not None and rgb_real_only is not None:
        diff_pixels = int(np.sum(np.any(rgb_dual != rgb_real_only, axis=-1)))
        mean_luma = float(np.mean(rgb_dual))
        render_ok = bool(diff_pixels > 500 and mean_luma > 4.0)
    else:
        # On headless CI VMs without hardware GPU/WGL/EGL drivers, verify software wireframe fallback rendered cleanly
        allow_sw_fb = os.environ.get("QT_QPA_PLATFORM") == "offscreen" and os.environ.get("CI") == "true"
        render_ok = bool(allow_sw_fb and not win_pix.isNull() and win_pix.width() >= 800)

    c_ready = get_unified_c_lib(mujoco) is not None
    sdk_ok, sdk_ver = _sdk_available()
    gl_err = win.viewport._gl_error
    win.close()
    app.processEvents()
    return dict(
        ok=render_ok,
        version=__version__,
        c_kernel_ready=c_ready,
        sdk_available=sdk_ok,
        sdk_version=sdk_ver,
        gl_rendered=rgb_dual is not None,
        gl_error=gl_err,
        dual_pose_ghost_diff_pixels=diff_pixels,
        mean_luma=round(mean_luma, 3),
        snapshot=str(snapshot_path) if snapshot_path else None,
    )


def launch_qt_gui(
    *,
    port: str | None = None,
    slave_id: int = 127,
    serial: str | None = None,
    dataset: str | None = None,
    config: str | None = None,
    work_root: str | Path | None = None,
) -> int:
    ensure_mujoco_gl_env(warn_missing_xcb=True)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("REVO3-Unified-SysID")
    app.setApplicationVersion(__version__)
    win = Revo3QtMainWindow(
        port=port,
        slave_id=slave_id,
        serial=serial,
        dataset=dataset,
        config_path=config,
        work_root=Path(work_root) if work_root else None,
    )
    win.show()
    return int(app.exec())


def main(argv: list[str] | None = None) -> int:
    for _s in (sys.stdout, sys.stderr):
        if hasattr(_s, "reconfigure"):
            _s.reconfigure(encoding="utf-8", errors="replace")
    args_list = list(sys.argv[1:] if argv is None else argv)
    # Support PyInstaller `--internal-mod` subprocess dispatch when frozen binary is entry point
    if len(args_list) >= 2 and args_list[0] == "--internal-mod":
        import runpy

        mod_name = args_list[1]
        sys.argv = [mod_name, *args_list[2:]]
        runpy.run_module(mod_name, run_name="__main__", alter_sys=True)
        return 0
    if args_list and args_list[0] == "--cli":
        from .cli import main as cli_main

        return int(cli_main(args_list[1:]))

    ap = argparse.ArgumentParser(prog="revo3-unified-qt", description=f"REVO3 Native PySide6 3D Workbench (v{__version__})")
    ap.add_argument("--port", default=None, help="Serial port (e.g. /dev/ttyUSB0 or COM3)")
    ap.add_argument("--slave-id", type=int, default=127)
    ap.add_argument("--serial", default=None)
    ap.add_argument("--dataset", default=None, help="Optional feedback.npz / manifest.json / .npz to preload")
    ap.add_argument("--config", default=None, help="Optional UnifiedConfig JSON")
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--self-test", action="store_true", help="Run automated headless 3D render & UI verification and exit")
    ap.add_argument("--snapshot", default=None, help="Optional PNG output path during --self-test")
    parsed = ap.parse_args(args_list)

    if parsed.self_test:
        res = run_qt_self_test(Path(parsed.snapshot) if parsed.snapshot else None)
        print(json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1

    return launch_qt_gui(
        port=parsed.port,
        slave_id=parsed.slave_id,
        serial=parsed.serial,
        dataset=parsed.dataset,
        config=parsed.config,
        work_root=parsed.work_root,
    )


if __name__ == "__main__":
    raise SystemExit(main())
