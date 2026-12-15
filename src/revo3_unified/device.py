"""BrainCo Revo3 Ultra21 v1, RS-485 at 5 Mbps. All public vectors use SDK J0–J20."""

from __future__ import annotations

import asyncio
import glob
import os
from pathlib import Path
import re
import sys
import tempfile

if os.name == "nt":
    import msvcrt
else:
    import fcntl

import numpy as np


JOINT_NAMES = tuple(
    f"{finger}_{joint}"
    for finger in ("little", "ring", "middle", "index")
    for joint in ("abd", "mcp", "pip", "dip")
) + ("thumb_cmc_flex", "thumb_mcp", "thumb_ip", "thumb_cmc_abd", "thumb_cmc_rotation")
DOF = len(JOINT_NAMES)
FEEDBACK_TOLERANCE_RAD = np.deg2rad(1.5)
MIN_SDK_VERSION = (2, 3, 2)
MIN_FIRMWARE_VERSION = (0, 1, 5)
MIN_FIRMWARE_VERSION_STR = "0.1.5"
_FW_SEMVER_RE = re.compile(
    r"^\s*[vV]?(\d+)\.(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:[-_]([A-Za-z0-9._-]+))?(?:\+[A-Za-z0-9._-]+)?\s*$"
)
_PRERELEASE_PREFIXES = ("alpha", "beta", "rc", "pre", "dev")


def _parse_version(ver: str) -> tuple[int, ...]:
    parts = []
    for token in str(ver).strip().split("."):
        num = "".join(ch for ch in token if ch.isdigit())
        if num:
            parts.append(int(num))
    return tuple(parts)


def parse_firmware_version(ver: str | None) -> tuple[int, int, int, int] | None:
    """Parse a REVO3 controller firmware string (e.g. ``'0.1.5'``, ``'v0.2.0'``) into ``(major, minor, patch, build)``.

    Returns ``None`` for missing, empty, or malformed version strings, and marks pre-release
    tags on ``0.1.5`` (such as ``0.1.5-rc1`` or ``0.1.5-beta``) as below ``(0, 1, 5, 0)``.
    """
    if not isinstance(ver, str):
        return None
    raw = ver.strip()
    if not raw:
        return None
    m = _FW_SEMVER_RE.match(raw)
    if m is None:
        return None
    tup = (
        int(m.group(1)),
        int(m.group(2)),
        int(m.group(3) or 0),
        int(m.group(4) or 0),
    )
    prerelease = (m.group(5) or "").strip().lower()
    if tup == (0, 1, 5, 0) and prerelease and prerelease.startswith(_PRERELEASE_PREFIXES):
        return (0, 1, 4, 9999)
    return tup


def is_firmware_supported(ver: str | None) -> bool:
    """Return ``True`` iff ``ver`` is a valid REVO3 firmware version ``>= 0.1.5``."""
    parsed = parse_firmware_version(ver)
    return parsed is not None and parsed >= (0, 1, 5, 0)


def is_firmware_015(ver: str | None) -> bool:
    """Return ``True`` iff ``ver`` is supported and belongs to the ``0.1.5`` firmware release."""
    return parse_firmware_version(ver) == (0, 1, 5, 0)


def validate_firmware_version(ver: str | None) -> tuple[int, int, int, int]:
    """Enforce ``REVO3 controller firmware >= 0.1.5``; raise ``RuntimeError`` otherwise."""
    parsed = parse_firmware_version(ver)
    if parsed is None or parsed < (0, 1, 5, 0):
        shown = ver if (isinstance(ver, str) and ver.strip()) else "unknown"
        raise RuntimeError(
            f"Unsupported REVO3 firmware {shown!r}: requires firmware >= {MIN_FIRMWARE_VERSION_STR} "
            f"(灵巧手固件版本需为 {MIN_FIRMWARE_VERSION_STR} 及之后版本，请先升级固件)"
        )
    return parsed


def _sdk():
    try:
        from bc_revo3_sdk import main_mod
    except ImportError as exc:
        raise RuntimeError('Install the REVO3 hardware SDK with: ./install.sh --with-hardware  (or pip install -e ".[hardware]")') from exc
    ver = str(main_mod.get_sdk_version())
    if _parse_version(ver) < MIN_SDK_VERSION:
        req = ".".join(str(x) for x in MIN_SDK_VERSION)
        raise RuntimeError(f"REVO3 support requires bc-revo3-sdk>={req} (found {ver})")
    return main_mod


def _options(sdk, port, slave_id):
    if slave_id is not None and (type(slave_id) is not int or not 1 <= slave_id <= 247):
        raise ValueError("slave_id must be a Modbus unicast address (1–247)")
    return dict(port=port, slave_id=slave_id, protocol=sdk.ProtocolType.Modbus,
                modbus_baudrate=sdk.Rs485Baudrate.Baud5Mbps, broadcast=False)


def _label(value):
    return None if value is None else str(value).rsplit(".", 1)[-1]


def _vector(values, label):
    arr = np.asarray(values, dtype=float)
    if arr.shape != (DOF,) or not np.isfinite(arr).all():
        raise ValueError(f"{label} must contain {DOF} finite SDK joint values")
    return arr


def _normalize_port_key(port_name: str) -> str:
    """Canonicalize serial port identifiers across Linux/macOS (`/dev/tty*`) and Windows (`COM*`)."""
    raw = str(port_name).strip()
    if os.name == "nt":
        up = raw.upper()
        if up.startswith("\\\\.\\"):
            up = up[4:]
        return up
    return os.path.realpath(raw)


def list_serial_ports() -> list[str]:
    """Discover candidate RS-485 USB serial ports on Linux, Windows, and macOS without touching busy handles."""
    if os.name == "nt":
        found: set[str] = set()
        try:
            import winreg  # type: ignore[import-not-found]

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
                idx = 0
                while True:
                    try:
                        _, val, _ = winreg.EnumValue(key, idx)
                        idx += 1
                        if val:
                            found.add(_normalize_port_key(str(val)))
                    except OSError:
                        break
        except OSError:
            pass
        try:
            from serial.tools import list_ports  # type: ignore[import-not-found]

            for info in list_ports.comports():
                if getattr(info, "device", None):
                    found.add(_normalize_port_key(info.device))
        except Exception:
            pass
        return sorted(found, key=lambda s: (int(s[3:]) if s.startswith("COM") and s[3:].isdigit() else 9999, s))

    if sys.platform == "darwin":
        cands = (
            sorted(glob.glob("/dev/cu.usbserial*"))
            + sorted(glob.glob("/dev/cu.usbmodem*"))
            + sorted(glob.glob("/dev/tty.usbserial*"))
            + sorted(glob.glob("/dev/tty.usbmodem*"))
        )
    else:
        cands = (
            sorted(glob.glob("/dev/ttyUSB*"))
            + sorted(glob.glob("/dev/ttyACM*"))
            + sorted(glob.glob("/dev/ttyCH343USB*"))
        )
    return sorted({os.path.realpath(p) for p in cands if os.path.exists(p)})


def _find_other_pids_holding_tty(real_tty: str) -> list[tuple[int, str]]:
    """Detect any other local process holding `real_tty` open (Linux `/proc` check prevents half-duplex collisions)."""
    if os.name == "nt" or not os.path.isdir("/proc"):
        return []
    my_pid = os.getpid()
    holders: list[tuple[int, str]] = []
    for fd_dir in glob.glob("/proc/[0-9]*/fd"):
        try:
            pid = int(fd_dir.split("/")[2])
        except ValueError:
            continue
        if pid == my_pid:
            continue
        try:
            entries = os.listdir(fd_dir)
        except OSError:
            continue
        for entry in entries:
            try:
                target = os.path.realpath(f"{fd_dir}/{entry}")
            except OSError:
                continue
            if target == real_tty:
                try:
                    comm = Path(f"/proc/{pid}/comm").read_text(encoding="utf-8").strip()
                except OSError:
                    comm = "unknown"
                holders.append((pid, comm))
                break
    return holders


def _candidate_serial_ttys(port: str | None) -> list[str]:
    if port:
        if os.name == "nt":
            key = _normalize_port_key(port)
            return [key] if key else []
        p = os.path.realpath(port)
        return [p] if os.path.exists(p) else []
    return list_serial_ports()


def _assert_serial_ports_free(port: str | None) -> None:
    busy_msgs = []
    for tty in _candidate_serial_ttys(port):
        holders = _find_other_pids_holding_tty(tty)
        if holders:
            who = ", ".join(f"PID {pid} ({comm})" for pid, comm in holders)
            busy_msgs.append(f"{tty} held by {who}")
    if busy_msgs:
        detail = "; ".join(busy_msgs)
        raise RuntimeError(
            f"RS-485 serial port busy ({detail}). Stop other REVO3 drivers/processes before scanning or connecting."
        )


def _acquire_port_flock(real_tty: str):
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", real_tty).strip("_") or "default"
    lock_dir = Path(os.environ.get("REVO3_LOCK_DIR") or tempfile.gettempdir())
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"revo3_unified_lock_{safe_name}.lock"
    fh = open(lock_path, "a+b")
    try:
        if os.name == "nt":
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        fh.close()
        raise RuntimeError(f"RS-485 serial port {real_tty} is locked by another revo3-unified process") from exc
    return fh


def _release_port_flock(fh) -> None:
    if fh is None:
        return
    try:
        if os.name == "nt":
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    fh.close()


def _lock_candidate_ports(port: str | None) -> dict[str, object]:
    locked: dict[str, object] = {}
    try:
        for tty in _candidate_serial_ttys(port):
            locked[tty] = _acquire_port_flock(tty)
    except BaseException:
        for fh in locked.values():
            _release_port_flock(fh)
        raise
    return locked


async def discover(port=None, slave_id=None):
    """List responding unicast Modbus endpoints without opening a hand or issuing motion."""
    _assert_serial_ports_free(port)
    port_locks = _lock_candidate_ports(port)
    try:
        sdk = _sdk()
        options = _options(sdk, port, slave_id)
        manager = sdk.Manager()
        try:
            devices = await asyncio.wait_for(manager.discover(scan_all=True, **options), 60)
            return [dict(port=d.port_name, slave_id=d.slave_id, serial=d.serial_number,
                         side=_label(d.hand_side), model=_label(d.model), firmware=d.firmware_version,
                         firmware_supported=is_firmware_supported(d.firmware_version),
                         min_firmware=MIN_FIRMWARE_VERSION_STR)
                    for d in devices]
        finally:
            await asyncio.wait_for(manager.close(), 3)
    finally:
        for fh in port_locks.values():
            _release_port_flock(fh)


class Revo3Device:
    """An async, single-owner device connection. connect/read/health are read-only."""

    def __init__(
        self,
        port=None,
        slave_id=127,
        serial=None,
        legacy_mit: bool | str = "auto",
        *,
        allow_unsupported_firmware: bool = False,
        auto_select_mit: bool = True,
    ):
        self.port, self.slave_id, self.serial = port, slave_id, serial
        if legacy_mit != "auto" and not isinstance(legacy_mit, bool):
            raise ValueError("legacy_mit must be True, False, or 'auto'")
        self._legacy_mit_cfg = legacy_mit
        self.legacy_mit = bool(legacy_mit) if isinstance(legacy_mit, bool) else False
        self._allow_unsupported_firmware = bool(allow_unsupported_firmware)
        self._auto_select_mit = bool(auto_select_mit)
        self.manager = self.hand = self._session = None
        self._lock_fh = None
        self._mode = None
        self.info = {}

    async def connect(self):
        if self.manager is not None:
            raise RuntimeError("Revo3 is already connected")
        _assert_serial_ports_free(self.port)
        cand_locks = _lock_candidate_ports(self.port)
        try:
            sdk = _sdk()
            options = _options(sdk, self.port, self.slave_id)
            self.manager = sdk.Manager()
            matches = await asyncio.wait_for(self.manager.discover(scan_all=True, **options), 60)
            if self.serial is not None:
                matches = [d for d in matches if d.serial_number == self.serial]
            if not matches:
                raise RuntimeError("No matching REVO3 found on the selected port, slave ID and serial")
            if len(matches) != 1:
                raise RuntimeError("Multiple REVO3 endpoints match; specify the port, slave ID or serial")
            endpoint = matches[0]
            if endpoint.port_name and (os.name == "nt" or os.path.exists(endpoint.port_name)):
                real_ep = _normalize_port_key(endpoint.port_name)
                if real_ep in cand_locks:
                    self._lock_fh = cand_locks.pop(real_ep)
                else:
                    _assert_serial_ports_free(real_ep)
                    self._lock_fh = _acquire_port_flock(real_ep)
            for fh in list(cand_locks.values()):
                _release_port_flock(fh)
            cand_locks.clear()
            self.hand = await asyncio.wait_for(self.manager.connect(endpoint), 15)
            info, layout = self.hand.device_info, self.hand.joint_layout
            if info is None or not info.serial_number:
                raise RuntimeError("REVO3 device identity is unavailable")
            if ((self.serial is not None and info.serial_number != self.serial)
                    or (endpoint.serial_number and info.serial_number != endpoint.serial_number)):
                raise RuntimeError("REVO3 serial changed between discovery and connection")
            if layout is None or (layout.layout_id, layout.version, layout.joint_count) != ("Revo3Ultra21", 1, DOF):
                raise RuntimeError("Expected the Revo3Ultra21 v1 joint layout")
            fw_info = getattr(self.hand, "firmware_info", None)
            fw_ver = getattr(fw_info, "controller_firmware_version", None)
            if fw_ver is None and hasattr(self.hand, "refresh_firmware_info"):
                fw_info = await asyncio.wait_for(self.hand.refresh_firmware_info(), 2)
                fw_ver = getattr(fw_info, "controller_firmware_version", None)
            if fw_ver is None:
                fw_ver = getattr(endpoint, "firmware_version", None)
            if not self._allow_unsupported_firmware:
                validate_firmware_version(fw_ver)
            self.info = dict(serial=info.serial_number, port=endpoint.port_name, slave_id=endpoint.slave_id,
                             side=_label(info.hand_side), model=_label(info.model), product_code=info.product_code,
                             firmware=fw_ver, firmware_supported=is_firmware_supported(fw_ver),
                             min_firmware=MIN_FIRMWARE_VERSION_STR,
                             layout=layout.layout_id, sdk_version=str(sdk.get_sdk_version()))
            if self._legacy_mit_cfg == "auto":
                self.legacy_mit = (is_firmware_015(fw_ver) and self.info["product_code"] == "UT2")
            cfg = await asyncio.wait_for(self.hand.config.snapshot(), 2)
            self._update_limits(cfg)
            return self.info.copy()
        except BaseException:
            for fh in list(cand_locks.values()):
                _release_port_flock(fh)
            cand_locks.clear()
            await self.close()
            raise

    def _update_limits(self, cfg):
        lo = _vector(cfg.joint_min_position_deg, "joint_min_position_deg")
        hi = _vector(cfg.joint_max_position_deg, "joint_max_position_deg")
        speed = _vector(cfg.joint_max_speed_rpm, "joint_max_speed_rpm")
        current = _vector(cfg.joint_protect_current_ma, "joint_protect_current_ma")
        if np.any(lo >= hi) or np.any(speed < 0) or np.any(current < 0):
            raise ValueError("Invalid joint limits returned by REVO3")
        limits = np.deg2rad(np.column_stack((lo, hi)))
        speed_limits = speed * (np.pi / 30)
        current_limits = current / 1000
        if self._mode is not None and any(
            not np.array_equal(old, new) for old, new in zip(
                (self.limits, self.speed_limits, self.current_limits), (limits, speed_limits, current_limits))):
            raise RuntimeError("REVO3 joint limits changed during control")
        self.limits, self.speed_limits, self.current_limits = limits, speed_limits, current_limits
        for values in (limits, speed_limits, current_limits):
            values.setflags(write=False)

    async def read(self):
        state = await asyncio.wait_for(self.hand.state.snapshot(), 2)
        stamp = state.timestamp
        return dict(qpos=np.deg2rad(_vector(state.positions_deg, "positions_deg")),
                    qvel=_vector(state.velocities_rpm, "velocities_rpm") * (np.pi / 30),
                    effort=_vector(state.currents_ma, "currents_ma") / 1000,
                    operating_states=_vector(state.operating_states, "operating_states").astype(int),
                    timestamp_us=stamp.sec * 1_000_000 + stamp.nsec // 1000,
                    timestamp_clock=_label(stamp.clock))

    async def health(self, *, include_config=True):
        """Return faults and stop state for inspection, including on a stopped hand."""
        health = await asyncio.wait_for(self.hand.health.snapshot(), 2)
        out = dict(safety_state=_label(health.safety_state), system_state=health.system_state,
                   error_code=health.error_code, faulted_motor_count=health.faulted_motor_count,
                   motor_fault_codes=_vector(health.motor_fault_codes, "motor_fault_codes").astype(int).tolist())
        if include_config:
            cfg = await asyncio.wait_for(self.hand.config.snapshot(), 2)
            self._update_limits(cfg)
            out.update(software_stop_enabled=cfg.software_stop_enabled,
                       teaching_mode_enabled=cfg.teaching_mode_enabled)
        return out

    def _validate_health(self, data, *, allow_stopped=False):
        if (data["system_state"] or data["error_code"] or data["faulted_motor_count"]
                or any(code & 0x3F for code in data["motor_fault_codes"])
                or data["safety_state"] not in ("Operational", "Unknown")
                or data.get("teaching_mode_enabled", False)):
            raise RuntimeError(f"REVO3 health check failed: {data}")
        if data.get("software_stop_enabled", False) and not allow_stopped:
            raise RuntimeError("REVO3 software stop is latched")

    async def _check_mode(self, mode, *, allow_switch: bool = False):
        if mode not in ("position", "impedance", "torque"):
            raise ValueError(f"Unsupported REVO3 control mode: {mode}")
        fw_ver = self.info.get("firmware")
        if not self._allow_unsupported_firmware:
            validate_firmware_version(fw_ver)
        if is_firmware_015(fw_ver):
            if self.info["product_code"] != "UT2":
                raise RuntimeError("Legacy 0.1.5 motion is supported only on the UT2")
            if self._legacy_mit_cfg == "auto":
                self.legacy_mit = (mode in ("impedance", "torque"))
            if mode in ("impedance", "torque") and self.legacy_mit:
                return
            if mode == "position" and not self.legacy_mit:
                return
            raise RuntimeError("Use position, or select legacy_mit for impedance/current on UT2 firmware 0.1.5")
        if self.legacy_mit:
            raise RuntimeError("legacy_mit requires UT2 firmware 0.1.5")
        # Whole-hand mode (register 900) is distinct from the Servo packet type on firmware > 0.1.5.
        # The SDK's control_mode contract requires Mit before Servo on supporting firmware.
        actual = _label(await asyncio.wait_for(self.hand.motion.get_control_mode(), 2))
        if actual != "Mit" and allow_switch and self._auto_select_mit and hasattr(self.hand.motion, "set_control_mode"):
            sdk = _sdk()
            mit_enum = getattr(getattr(sdk, "HandControlMode", None), "Mit", None)
            if mit_enum is not None:
                await asyncio.wait_for(self.hand.motion.set_control_mode(mit_enum), 2)
                actual = _label(await asyncio.wait_for(self.hand.motion.get_control_mode(), 2))
        if actual != "Mit":
            raise RuntimeError(f"REVO3 whole-hand mode is {actual}; select Mit before starting Servo")

    async def check_health(self, *, include_config=True):
        data = await self.health(include_config=include_config)
        self._validate_health(data)
        if self._mode is not None and include_config:
            await self._check_mode(self._mode)

    async def check_runtime_health(self, *, include_config=False):
        """Lightweight cyclic health check for the real-time servo loop."""
        await self.check_health(include_config=include_config)

    def check_feedback(self, state):
        if np.any(state["operating_states"] & 0x3F):
            raise RuntimeError("REVO3 motor fault in state feedback")
        q = state["qpos"]
        lo, hi = self.limits.T
        if np.any(q < lo - FEEDBACK_TOLERANCE_RAD) or np.any(q > hi + FEEDBACK_TOLERANCE_RAD):
            raise RuntimeError("Measured REVO3 pose outside device limits by more than 1.5 degrees")
        if np.any(np.abs(state["qvel"]) > self.speed_limits):
            raise RuntimeError("Measured REVO3 velocity exceeded device limit")

    async def arm(self, mode, *, timeout_ms=250, recover_stop=False, kp=None, kd=None):
        """Start with measured pose (or zero direct current); return the primed pose in rad."""
        if self._mode is not None:
            raise RuntimeError("REVO3 is already armed")
        if type(timeout_ms) is not int or timeout_ms <= 0:
            raise ValueError("timeout_ms must be a positive integer")
        data = await self.health()
        self._validate_health(data, allow_stopped=recover_stop)
        await self._check_mode(mode, allow_switch=True)
        state = await self.read()
        self.check_feedback(state)
        lo, hi = self.limits.T
        target = np.clip(state["qpos"], lo, hi)
        if mode == "torque" and self.legacy_mit:
            self._zero_gain_pose_deg = np.rad2deg(target).tolist()
        zeros = np.zeros(DOF)
        # Acquire ownership before marking the connection as one we must stop.
        self._session = self.hand.motion.open_servo(command_timeout_ms=timeout_ms)
        self._mode = mode
        try:
            await self.write(mode, q=target, qd=zeros, kp=kp, kd=kd, effort=zeros)
            if data["software_stop_enabled"]:
                self._session.close()
                self._session = None
                await asyncio.wait_for(self.hand.motion.recover_software_stop(), 2)
                await self._check_mode(mode, allow_switch=True)
                await self.check_health()
                self._session = self.hand.motion.open_servo(command_timeout_ms=timeout_ms)
                await self.write(mode, q=target, qd=zeros, kp=kp, kd=kd, effort=zeros)
            return target
        except BaseException:
            await self.stop()
            raise

    async def write(self, mode, *, q, qd, kp, kd, effort):
        if mode != self._mode or self._session is None:
            raise RuntimeError("REVO3 servo session is not active in the requested mode")
        if mode != "torque":
            q = _vector(q, "q")
            if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
                raise ValueError("REVO3 target position outside device limits")
            pos = np.rad2deg(q).tolist()
        if mode == "position":
            operation = self._session.send_position(pos)
        else:
            amps = _vector(effort, "effort")
            if np.any(np.abs(amps) > self.current_limits):
                raise ValueError("REVO3 current command exceeds device joint protection limit")
            ma = (amps * 1000).tolist()
            if mode == "torque":
                if self.legacy_mit:
                    # Legacy MIT encodes current in the feedforward field. Keep
                    # the position field valid even with both feedback gains zero.
                    zeros = [0.0] * DOF
                    operation = self._session.send_mit(self._zero_gain_pose_deg, zeros, zeros, zeros, ma)
                else:
                    operation = self._session.send_current(ma)
            else:
                qd = _vector(qd, "qd")
                kp, kd = _vector(kp, "kp"), _vector(kd, "kd")
                if np.any(np.abs(qd) > self.speed_limits):
                    raise ValueError("REVO3 target velocity outside device limits")
                if np.any(kp < 0) or np.any(kd < 0):
                    raise ValueError("MIT gains must be nonnegative")
                rpm = (qd * (30 / np.pi)).tolist()
                operation = self._session.send_mit(pos, rpm, kp.tolist(), kd.tolist(), ma)
        await asyncio.wait_for(operation, 2)

    async def latch_software_stop(self) -> bool:
        """Unconditionally issue hardware software_stop() and confirm software_stop_enabled readback,
        even on a freshly connected device where `self._mode is None` (used by CLI/GUI E-STOP).
        """
        if self.hand is None:
            raise RuntimeError("REVO3 is not connected; cannot issue software_stop()")
        try:
            if self._session is not None:
                self._session.close()
        finally:
            self._session = None
            await asyncio.wait_for(self.hand.motion.software_stop(), 2)
            cfg = await asyncio.wait_for(self.hand.config.snapshot(), 2)
            self._mode = None
            if not cfg.software_stop_enabled:
                raise RuntimeError("REVO3 software stop could not be confirmed (readback=False)")
        return True

    async def recover_software_stop(self) -> bool:
        """Clear a latched hardware software_stop() and confirm software_stop_enabled=False readback."""
        if self.hand is None:
            raise RuntimeError("REVO3 is not connected; cannot recover software_stop()")
        if self._session is not None:
            self._session.close()
            self._session = None
            self._mode = None
        await asyncio.wait_for(self.hand.motion.recover_software_stop(), 2)
        cfg = await asyncio.wait_for(self.hand.config.snapshot(), 2)
        if cfg.software_stop_enabled:
            raise RuntimeError("REVO3 software stop remained latched (readback=True)")
        return True

    async def stop(self):
        """Release Servo ownership, latch software stop, and verify the device's readback."""
        if self._mode is None:
            return
        await self.latch_software_stop()

    async def close(self):
        try:
            await self.stop()
        finally:
            try:
                if self.hand is not None:
                    await asyncio.wait_for(self.hand.close(), 3)
            finally:
                self.hand = self._mode = None
                manager, self.manager = self.manager, None
                try:
                    if manager is not None:
                        await asyncio.wait_for(manager.close(), 3)
                finally:
                    lock_fh, self._lock_fh = self._lock_fh, None
                    _release_port_flock(lock_fh)
