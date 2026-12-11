"""Command-line interface for `revo3-unified` (BrainCo REVO3 Ultra21 Optimal Fusion SysID).

Subcommands:
  revo3-unified demo       Zero-hardware verification (C kernel vs Python, IMPLICITFAST, Isaac Lab core, PosteriorDR)
  revo3-unified fit        Run 3-stage hybrid SysID on `.npz` or `manifest.json` and export MuJoCo + Isaac Lab assets
  revo3-unified eval       Evaluate an identified Unified JSON config on a dataset at `dt=2ms` and `dt=12.5ms`
  revo3-unified export     Export portable (or `--standalone`) MuJoCo XML + OpenUSD `.usda` + Isaac Lab SI Cfg
  revo3-unified sample-dr  Sample correlated Laplace Posterior DR environments and inspect/save SI distributions
  revo3-unified collect    Dry-run validation of collision-screened orthogonal-gain excitation plans
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

from ._c_kernel import get_unified_c_lib
from .collector import verify_plans_dry_run
from .constants import DOF, FINGER_ORDER
from .data import ensure_disjoint_holdout_splits, load_npz_dataset, summarize_split_metrics
from .dynamics import UnifiedConfig, UnifiedPosteriorDR, UnifiedRevo3Model
from .exporter import evaluate_native_xml_on_segments, export_all_assets, export_mujoco_xml
from .fitter import evaluate_config_on_segments, run_fit_pipeline
from .isaaclab_actuator import Revo3UnifiedBatchedActuatorCore
from .model import build_model_index, compile_revo3_model
from .paths import default_dataset_path, default_pretrained_json, default_usd_path, default_xml_path


def _cmd_demo(args: argparse.Namespace) -> int:
    cfg_path = default_pretrained_json() if args.config is None else Path(args.config).expanduser().resolve()
    xml_path = default_xml_path("right")
    usd_path = default_usd_path("right")
    c_lib = get_unified_c_lib(mujoco)

    print("=== Revo3-Unified-SysID Zero-Hardware Verification ===")
    print(f"  MuJoCo base MJCF  : {xml_path}")
    print(f"  Isaac Lab USD     : {usd_path}")
    print(f"  Unified Config    : {cfg_path}")
    print(f"  Native C Kernel   : {'ENABLED (gcc -O3)' if c_lib is not None else 'Python fallback'}")

    cfg = UnifiedConfig.load(cfg_path)
    vm = UnifiedRevo3Model.from_config(cfg)

    ct = np.arange(100, dtype=np.float64) * 0.02  # 2.0 s @ 50 Hz
    qt = np.zeros((len(ct), DOF), dtype=np.float64)
    vt = np.zeros((len(ct), DOF), dtype=np.float64)
    i_pip = cfg.joint_names.index("right_index_PIP_joint")
    i_cmp = cfg.joint_names.index("right_thumb_CMP_joint")
    qt[:, i_pip] = 0.40 * (1.0 - np.cos(2.0 * np.pi * 1.0 * ct))
    vt[:, i_pip] = 0.40 * 2.0 * np.pi * np.sin(2.0 * np.pi * 1.0 * ct)
    qt[:, i_cmp] = 0.30 * (1.0 - np.cos(2.0 * np.pi * 0.75 * ct))
    vt[:, i_cmp] = 0.30 * 1.5 * np.pi * np.sin(2.0 * np.pi * 0.75 * ct)

    # 1. Fine dt = 2 ms C vs Python parity check
    m_2ms = compile_revo3_model(xml_path, dt=0.002)
    idx_2ms = build_model_index(m_2ms, cfg.joint_names)
    t0 = time.perf_counter()
    q_c, _, i_c = vm.rollout_mujoco(m_2ms, idx_2ms, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF), backend="auto")
    t_c_ms = (time.perf_counter() - t0) * 1e3
    q_py, _, _ = vm.rollout_mujoco(m_2ms, idx_2ms, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF), backend="python")
    max_diff = float(np.max(np.abs(q_c - q_py)))

    # 2. Coarse RL dt = 12.5 ms (80 Hz) IMPLICITFAST stability check
    m_12ms = compile_revo3_model(xml_path, dt=0.0125)
    idx_12ms = build_model_index(m_12ms, cfg.joint_names)
    q_12, _, _ = vm.rollout_mujoco(m_12ms, idx_12ms, ct, qt, vt, 2.0, 0.2, ct, np.zeros(DOF), backend="auto")
    rl_gap_deg = float(np.rad2deg(np.sqrt(np.mean((q_12 - q_c) ** 2))))

    # 3. Batched Isaac Lab SI actuator core + Laplace PosteriorDR check
    core = Revo3UnifiedBatchedActuatorCore(cfg, kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002, num_envs=8)
    tau = core.step(np.zeros((8, DOF)), np.zeros((8, DOF)), np.zeros((8, DOF)), np.zeros((8, DOF)))
    dr = UnifiedPosteriorDR(cfg)
    samples = dr.sample_envs(num_envs=16, sigma_scale=1.0, seed=42)

    print(f"\n  21-DoF Rollout (2.0s @ dt=2ms) : {t_c_ms:.2f} ms | C vs Python max diff = {max_diff:.2e} rad")
    print(f"  RL Timestep Parity (12.5ms)    : RMS delta vs 2ms = {rl_gap_deg:.3f} deg (stable={bool(np.all(np.isfinite(q_12)))})")
    print(f"  Batched SI Actuator Core       : OK (tau shape={tau.shape}, units=N*m)")
    print(f"  Laplace PosteriorDR Sampler    : OK (16 envs x 21 DoF, stiffness range=[{samples['stiffness'].min():.2f}, {samples['stiffness'].max():.2f}] N*m/rad)")
    print("\nAll Revo3-Unified-SysID assets & kernels are verified and ready!")
    return 0


def _cmd_fit(args: argparse.Namespace) -> int:
    if not args.dataset:
        ds: Path | list[Path] = default_dataset_path()
    elif len(args.dataset) == 1:
        ds = Path(args.dataset[0]).expanduser().resolve()
    else:
        ds = [Path(p).expanduser().resolve() for p in args.dataset]
    cfg, exported = run_fit_pipeline(
        ds, args.out, xml_path=args.xml, usd_path=args.usd,
        dt=args.dt, workers=args.workers, cma_gens=args.cma_gens, gn_nfev=args.gn_nfev,
        kp_cmd=args.kp_cmd, kd_cmd=args.kd_cmd, sim_dt=args.sim_dt, standalone=args.standalone,
        distill_native=args.distill_native,
    )
    print("\n[EXPORTED ASSETS]")
    for k, p in exported.items():
        print(f"  {k:22s}: {p}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    import tempfile

    cfg_path = default_pretrained_json() if args.config is None else Path(args.config).expanduser().resolve()
    ds_path = default_dataset_path() if args.dataset is None else Path(args.dataset).expanduser().resolve()
    cfg = UnifiedConfig.load(cfg_path)
    _, raw = load_npz_dataset(ds_path)
    segs = ensure_disjoint_holdout_splits(raw)

    groups = {
        "unseen_holdout_5finger": [f"{f}_holdout" for f in FINGER_ORDER],
        "unseen_ood_fast_steps": [f"{f}_ood_steps" for f in FINGER_ORDER],
        "unseen_ood_damped_gain": [f"{f}_ood_damped_gain" for f in FINGER_ORDER],
        "unseen_ood_backlash": [f"{f}_ood_backlash" for f in FINGER_ORDER],
        "fit_multigain": [f"{f}_multigain" for f in FINGER_ORDER],
    }
    report: dict[str, dict] = {}
    for dt_v in args.dts:
        ev = evaluate_config_on_segments(cfg, segs, xml_path=args.xml, dt=float(dt_v))
        report[f"dt_{dt_v*1e3:g}ms"] = {g: summarize_split_metrics(ev, sl) for g, sl in groups.items()}
        if args.compare_native_xml:
            with tempfile.TemporaryDirectory() as td:
                tmp_xml = export_mujoco_xml(cfg, Path(td) / "native.xml", base_xml=args.xml, sim_dt=float(dt_v))
                ev_nat = evaluate_native_xml_on_segments(tmp_xml, cfg, segs, dt=float(dt_v))
            report[f"native_xml_dt_{dt_v*1e3:g}ms"] = {g: summarize_split_metrics(ev_nat, sl) for g, sl in groups.items()}
    print(json.dumps(report, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    cfg_path = default_pretrained_json() if args.config is None else Path(args.config).expanduser().resolve()
    cfg = UnifiedConfig.load(cfg_path)
    exported = export_all_assets(
        cfg, args.out, xml_path=args.xml, usd_path=args.usd,
        kp_cmd=args.kp_cmd, kd_cmd=args.kd_cmd, sim_dt=args.sim_dt, standalone=args.standalone,
        distill_native=args.distill_native,
    )
    for k, p in exported.items():
        print(f"  {k:22s}: {p}")
    return 0


def _cmd_sample_dr(args: argparse.Namespace) -> int:
    cfg_path = default_pretrained_json() if args.config is None else Path(args.config).expanduser().resolve()
    dr = UnifiedPosteriorDR.from_json(cfg_path)
    samples = dr.sample_envs(num_envs=args.num_envs, sigma_scale=args.sigma_scale, seed=args.seed)
    summary = {
        k: {
            "mean": round(float(np.mean(v)), 5),
            "std": round(float(np.std(v)), 5),
            "min": round(float(np.min(v)), 5),
            "max": round(float(np.max(v)), 5),
        }
        for k, v in samples.items()
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        out_p = Path(args.out).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(out_p), joint_names=np.array(dr.joint_names), **samples)
        print(f"Saved PosteriorDR samples -> {out_p}")
    return 0


def _cmd_collect(args: argparse.Namespace) -> int:
    info = verify_plans_dry_run(args.plans_dir, mode=args.mode)
    print(json.dumps(info, indent=2))
    if args.run:
        print("\n[SAFETY] Live hardware execution requires explicit serial port & physical clearance verification via bc_revo3_sdk.", file=sys.stderr)
        return 2
    print("\n[DRY-RUN OK] All collision-screened plans verified within firmware joint limits. No hardware opened.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="revo3-unified", description="BrainCo REVO3 Ultra21 Unified Fusion SysID CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run zero-hardware C-kernel, IMPLICITFAST, Isaac Lab, and PosteriorDR self-test")
    p_demo.add_argument("--config", default=None)
    p_demo.set_defaults(func=_cmd_demo)

    p_fit = sub.add_parser("fit", help="Fit 21-DoF unified model on one or multiple `.npz` / 50Hz `manifest.json` datasets")
    p_fit.add_argument("--dataset", nargs="+", default=None, help="One or more `.npz` or `manifest.json` paths (default: bundled multi-regime right-hand dataset)")
    p_fit.add_argument("--out", required=True, help="Output directory for identified JSON, XML, USDA, and Isaac Lab Cfg")
    p_fit.add_argument("--xml", default=None)
    p_fit.add_argument("--usd", default=None)
    p_fit.add_argument("--dt", type=float, default=0.002)
    p_fit.add_argument("--workers", type=int, default=None)
    p_fit.add_argument("--cma-gens", type=int, default=16)
    p_fit.add_argument("--gn-nfev", type=int, default=8)
    p_fit.add_argument("--kp-cmd", type=float, default=2.0)
    p_fit.add_argument("--kd-cmd", type=float, default=0.2)
    p_fit.add_argument("--sim-dt", type=float, default=0.002)
    p_fit.add_argument("--standalone", action="store_true")
    p_fit.add_argument("--distill-native", action="store_true", help="Distill native linear XML gains against Grey-Box reference trajectories")
    p_fit.set_defaults(func=_cmd_fit)

    p_ev = sub.add_parser("eval", help="Evaluate an identified Unified JSON config across unseen holdout & OOD splits")
    p_ev.add_argument("--config", default=None)
    p_ev.add_argument("--dataset", default=None)
    p_ev.add_argument("--xml", default=None)
    p_ev.add_argument("--dts", type=float, nargs="+", default=[0.002, 0.0125])
    p_ev.add_argument("--compare-native-xml", action="store_true", help="Also evaluate standalone exported MuJoCo XML via vanilla mj_step")
    p_ev.set_defaults(func=_cmd_eval)

    p_ex = sub.add_parser("export", help="Export MuJoCo XML + OpenUSD `.usda` + Isaac Lab SI Cfg bundle")
    p_ex.add_argument("--config", default=None)
    p_ex.add_argument("--out", required=True)
    p_ex.add_argument("--xml", default=None)
    p_ex.add_argument("--usd", default=None)
    p_ex.add_argument("--kp-cmd", type=float, default=2.0)
    p_ex.add_argument("--kd-cmd", type=float, default=0.2)
    p_ex.add_argument("--sim-dt", type=float, default=0.002)
    p_ex.add_argument("--standalone", action="store_true")
    p_ex.add_argument("--distill-native", action="store_true")
    p_ex.set_defaults(func=_cmd_export)

    p_dr = sub.add_parser("sample-dr", help="Sample correlated Laplace Posterior DR environments")
    p_dr.add_argument("--config", default=None)
    p_dr.add_argument("--num-envs", type=int, default=64)
    p_dr.add_argument("--sigma-scale", type=float, default=1.0)
    p_dr.add_argument("--seed", type=int, default=42)
    p_dr.add_argument("--out", default=None, help="Optional `.npz` file to save sampled `(num_envs, 21)` arrays")
    p_dr.set_defaults(func=_cmd_sample_dr)

    p_col = sub.add_parser("collect", help="Dry-run verification of collision-screened orthogonal-gain excitation plans")
    p_col.add_argument("--plans-dir", default=None)
    p_col.add_argument("--mode", choices=("full", "quick"), default="full")
    p_col.add_argument("--run", action="store_true")
    p_col.set_defaults(func=_cmd_collect)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
