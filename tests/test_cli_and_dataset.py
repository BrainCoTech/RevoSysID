"""End-to-end CLI smoke tests and real-hardware holdout regression tests."""
from __future__ import annotations

from pathlib import Path

from revo3_unified import (
    FINGER_ORDER,
    UnifiedConfig,
    default_dataset_path,
    default_pretrained_json,
    evaluate_config_on_segments,
    load_combined_datasets,
)
from revo3_unified.cli import main as cli_main
from revo3_unified.data import ensure_disjoint_holdout_splits, load_npz_dataset, summarize_split_metrics


def test_cli_demo_collect_and_sample_dr(tmp_path: Path):
    assert cli_main(["demo"]) == 0
    assert cli_main(["collect", "--mode", "full"]) == 0
    dr_out = tmp_path / "dr_samples.npz"
    assert cli_main(["sample-dr", "--num-envs", "16", "--out", str(dr_out)]) == 0
    assert dr_out.is_file()
    ex_out = tmp_path / "exported_portable"
    assert cli_main(["export", "--out", str(ex_out)]) == 0
    assert (ex_out / "revo3_right_unified.xml").is_file()


def test_load_combined_datasets_fusion():
    fit_by_finger, all_segs, serial = load_combined_datasets([default_dataset_path()])
    assert set(fit_by_finger.keys()) == set(FINGER_ORDER)
    assert all(len(v) >= 4 for v in fit_by_finger.values())
    assert "thumb_holdout" in all_segs
    assert "REVO3-UT2" in serial


def test_pretrained_real_hardware_holdout_regression():
    cfg = UnifiedConfig.load(default_pretrained_json())

    # Physical parameter sanity bounds across all 21 identified joints
    for jn, p in cfg.joints.items():
        assert 10.0 <= p.delay_ms <= 46.0, f"{jn} unphysical delay_ms={p.delay_ms}"
        assert 0.85 <= p.k_t_nm_per_a <= 1.45, f"{jn} unphysical K_t={p.k_t_nm_per_a}"
        assert p.tau_i2t_s >= 0.40, f"{jn} unphysical thermal tau_i2t_s={p.tau_i2t_s}"
        assert 0.0 <= p.mu_load <= 0.26, f"{jn} unphysical mu_load={p.mu_load}"
        assert 0.0 <= p.k_elast_quad_nm_per_rad2 <= 0.40, f"{jn} unphysical k_quad={p.k_elast_quad_nm_per_rad2}"

    _, raw = load_npz_dataset(default_dataset_path())
    segs = ensure_disjoint_holdout_splits(raw)

    # Evaluate on unseen holdout & OOD fast steps at dt=2ms and RL dt=12.5ms
    target_names = [f"{f}_holdout" for f in FINGER_ORDER] + [f"{f}_ood_steps" for f in FINGER_ORDER]
    sub_segs = {k: segs[k] for k in target_names}
    ev = evaluate_config_on_segments(cfg, sub_segs, dt=0.002)
    ev_12 = evaluate_config_on_segments(cfg, {f"{f}_holdout": segs[f"{f}_holdout"] for f in FINGER_ORDER}, dt=0.0125)

    ho = summarize_split_metrics(ev, [f"{f}_holdout" for f in FINGER_ORDER])
    ho_12 = summarize_split_metrics(ev_12, [f"{f}_holdout" for f in FINGER_ORDER])
    steps = summarize_split_metrics(ev, [f"{f}_ood_steps" for f in FINGER_ORDER])
    cmp_rmse = ev["thumb_holdout"]["per_joint"]["right_thumb_CMP_joint"]["rmse_deg"]
    cmr_rmse = ev["thumb_holdout"]["per_joint"]["right_thumb_CMR_joint"]["rmse_deg"]

    assert ho["rmse_deg"] < 1.10
    assert ho_12["rmse_deg"] < 1.18
    assert steps["rmse_deg"] < 1.00
    assert cmp_rmse < 1.15
    assert cmr_rmse < 1.25
