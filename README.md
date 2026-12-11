# RevoSysID (Legacy 50 Hz Guided Workflow)

Closed-loop 21-DoF system identification, guided Web GUI data collection, and simulation asset export toolkit for the **BrainCo REVO3 Ultra21** dexterous hand.

> **Note:** For the latest unified SI physics engine and domain-randomization toolkit, use the default `main` branch. This `legacy` branch preserves the 5-step browser-guided hardware data-collection GUI (`revo3-sysid gui`).

---

## 1. Installation

**Requirements:** Linux (Ubuntu 22.04 / 24.04 recommended), Python >= 3.10.

```bash
git clone -b legacy https://github.com/BrainCoTech/RevoSysID.git
cd RevoSysID

# One-command setup (creates .venv, installs package + REVO3 SDK, and runs self-check)
./scripts/install.sh
# For simulation / asset export only (no hardware SDK):
# ./scripts/install.sh --sim-only

source .venv/bin/activate
revo3-sysid demo
```

---

## 2. Guided Web GUI (Hardware Data Collection & Identification)

Launch the local browser wizard to inspect joint health, collect calibration trajectories safely, run identification, and download a standalone asset `.zip`:

```bash
source .venv/bin/activate
revo3-sysid gui
# For remote SSH access:
# revo3-sysid gui --host 0.0.0.0 --port 8765 --no-browser
```

---

## 3. Using Pre-Identified Simulation Assets

Pre-identified assets are located in `results/fresh50hz_v1/`:
- `revo3_right_identified.xml` — MuJoCo MJCF model
- `revo3_right_identified.usda` — OpenUSD overlay for Isaac Sim / Isaac Lab
- `isaaclab_revo3_cfg.py` — `ArticulationCfg` builders for Isaac Lab
- `revo3_right_identified.json` — Closed-loop actuator configuration

### Load in MuJoCo

```python
import mujoco

model = mujoco.MjModel.from_xml_path("results/fresh50hz_v1/revo3_right_identified.xml")
data = mujoco.MjData(model)
mujoco.mj_step(model, data)
```

### Load in Isaac Lab

```python
import sys
sys.path.append("results/fresh50hz_v1")

from isaaclab_revo3_cfg import make_revo3_delayed_pd_cfg

robot_cfg = make_revo3_delayed_pd_cfg(kp_cmd=2.0, kd_cmd=0.2, sim_dt=0.002)
```

---

## 4. Command-Line Hardware Workflow

> **Safety First:** Clamp the hand securely with full finger clearance and keep power disconnect accessible. `collect` runs in **dry-run** mode unless `--run` is explicitly passed.

```bash
# 1. Scan RS-485 bus and check joint health (read-only)
revo3-sysid scan
revo3-sysid status

# 2. Dry-run trajectory verification (motors stay off)
revo3-sysid collect --mode full --out captures/my_hand

# 3. Record live hardware trajectories
revo3-sysid collect --mode full --out captures/my_hand --run --recover-stop

# 4. Fit 21-DoF model and export standalone MuJoCo + Isaac Lab assets
revo3-sysid fit \
  --dataset captures/my_hand \
  --out outputs/my_hand \
  --kp-cmd 2.0 --kd-cmd 0.2 --sim-dt 0.002 \
  --standalone
```

---

## 5. License

Released under the [MIT License](LICENSE).
