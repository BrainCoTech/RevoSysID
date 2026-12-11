"""Portable, zero-hardcoded-path resource resolution for `revo3-unified-sysid`."""
from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """Return the root directory of this standalone `revo3-unified-sysid` repository."""
    return Path(__file__).resolve().parents[2]


def default_xml_path(side: str = "right") -> Path:
    if side != "right":
        raise ValueError(f"Currently only 'right' hand assets are bundled (got {side!r}).")
    return (repo_root() / "assets" / "revo3_right" / "revo3_right.xml").resolve()


def default_usd_path(side: str = "right") -> Path:
    if side != "right":
        raise ValueError(f"Currently only 'right' hand USD assets are bundled (got {side!r}).")
    return (repo_root() / "assets" / "revo3_right" / "revo3_right.usd").resolve()


def default_plans_dir() -> Path:
    return (repo_root() / "plans").resolve()


def default_dataset_path() -> Path:
    return (repo_root() / "data" / "revo3_right_multiregime_v2.npz").resolve()


def default_pretrained_dir() -> Path:
    return (repo_root() / "pretrained" / "revo3_right_v1").resolve()


def default_pretrained_json() -> Path:
    return (default_pretrained_dir() / "revo3_right_unified.json").resolve()
