# RevoSysID

Closed-loop 21-DoF system identification and simulation asset toolkit for the **BrainCo REVO3 Ultra21** dexterous hand.

This repository provides:
- **Ready-to-use simulation assets** for **MuJoCo** and **Isaac Lab / Isaac Sim** with identified actuator and joint dynamics in SI units (`N·m`, `kg·m²`).
- **Command-line tools (`revo3-unified`)** to fit custom hardware recordings, export standalone asset bundles, and generate domain-randomization (DR) parameters for Sim-to-Real reinforcement learning.

---

## 1. Installation

**Requirements:** Linux or macOS, Python >= 3.10 (`gcc` or `clang` is recommended for automatic native C acceleration; Python fallback is used otherwise).

```bash
git clone https://github.com/BrainCoTech/RevoSysID.git
cd RevoSysID

python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# Optional extras:
# pip install -e ".[hardware]"   # BrainCo REVO3 hardware SDK
# pip install -e ".[dev]"        # pytest suite
```

Verify the installation (no hardware required):

```bash
revo3-unified demo
```

---

## 2. Using Pre-Identified Simulation Assets

Pre-identified right-hand assets are bundled under `pretrained/revo3_right_v1/`:

| File | Target | Description |
| :--- | :--- | :--- |
| `revo3_right_unified.xml` | MuJoCo | MJCF model with identified 21-DoF dynamics (`data.ctrl[0..20]` maps 1:1 to joints) |
| `revo3_right_unified.usda` | Isaac Sim / Isaac Lab | OpenUSD overlay referencing `assets/revo3_right/revo3_right.usd` |
| `isaaclab_revo3_cfg.py` | Isaac Lab | Ready-to-use `ArticulationCfg` builders |
| `revo3_right_unified.json` | Python / Grey-Box Sim | Full identified electro-mechanical & posterior DR configuration |
| `isaaclab_actuator_params_si.json` | Custom Simulators | Per-joint SI stiffness, damping, friction, armature, and effort limits |

### Load in MuJoCo

```python
import mujoco

# Option A: Vanilla MuJoCo XML (zero Python callbacks required)
model = mujoco.MjModel.from_xml_path("pretrained/revo3_right_v1/revo3_right_unified.xml")
data = mujoco.MjData(model)
mujoco.mj_step(model, data)

# Option B: Full closed-loop grey-box simulator in Python
from revo3_unified import UnifiedConfig, UnifiedRevo3Model, default_pretrained_json

cfg = UnifiedConfig.load(default_pretrained_json())
sim_model = UnifiedRevo3Model.from_config(cfg)
```

### Load in Isaac Lab

```python
import sys
sys.path.append("pretrained/revo3_right_v1")

from isaaclab_revo3_cfg import (
    make_revo3_delayed_pd_cfg,       # Standard DelayedPDActuatorCfg (recommended for RL)
    make_revo3_implicit_cfg,         # Lightweight ImplicitActuatorCfg (high-throughput RL)
    make_revo3_unified_greybox_cfg,  # Full grey-box actuator (requires `pip install -e .`)
)

robot_cfg = make_revo3_delayed_pd_cfg(kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002)
```

---

## 3. CLI Usage

### Export a Standalone Asset Bundle

Copy all meshes, textures, USD assets, and identified configurations into a self-contained folder that can be moved into any external project:

```bash
revo3-unified export \
  --out outputs/revo3_assets \
  --kp-cmd 2.0 \
  --kd-cmd 0.2 \
  --sim-dt 0.002 \
  --standalone
```

### Fit a Model on Custom Hardware Data

Identify parameters from one or more recorded `.npz` datasets or 50 Hz capture directories (`manifest.json`) and automatically export MuJoCo and Isaac Lab assets:

```bash
revo3-unified fit \
  --dataset path/to/your_capture.npz \
  --out outputs/my_hand \
  --kp-cmd 2.0 \
  --kd-cmd 0.2 \
  --sim-dt 0.002 \
  --standalone
```

### Sample Domain Randomization (DR) Parameters

Generate correlated per-environment physical parameter samples (`.npz`) for Sim-to-Real policy training:

```bash
revo3-unified sample-dr \
  --num-envs 1024 \
  --sigma-scale 1.0 \
  --out outputs/posterior_dr_1024.npz
```

### Evaluate Model Accuracy

Evaluate an identified configuration across holdout trajectories:

```bash
revo3-unified eval \
  --dts 0.002 0.0125 \
  --compare-native-xml
```

---

## 4. License

Released under the [MIT License](LICENSE).
