# ItWalks

**Making non-walking objects walk (weirdly)** using **MuJoCo**, **URDF / MJCF**, and **CleanRL-style single-file PPO**.

Every object spawns on a free-floating 6-DoF root joint and can **only actuate its own realistic hinges, drawers, and motors**. There is no "stay upright" termination—tipping over, hopping, flapping, drawer-slamming, and throwing yourself across the floor are all fair game.

![ItWalks Multi-Object Race Arena](assets/race.png)

| 3D Printer | Laptop | Office Chair |
| :---: | :---: | :---: |
| ![3D Printer](assets/3d_printer.png) | ![Laptop](assets/laptop.png) | ![Office Chair](assets/office_chair.png) |

### Featured Showcase: End-to-End Sim-to-Real Pipeline (POC → Servo Audit & Co-Design → Real CAD → Multi-Action & Standalone Deployment)

ItWalks covers the full hardware workflow from an initial RL proof-of-concept to a real 3D-printed `721.1 g` 25-part Fusion 360 CAD robot verified for servo feasibility, zero self-collisions, analytical floor clearance, and one-command standalone deployment:

1. **Sim POC (`desk_lamp`)** — Prove the 4-phase 1 Hz crouch → hop → cushion → forward-scan gait on an idealized primitive URDF ([`TUNING.md`](objects/desk_lamp/TUNING.md)).
2. **Servo Load Audit & Co-Design (`desk_lamp_st3215`)** — Audit peak torque, speed, linear envelope, and thermal RMS against real **Feetech ST3215-HS (12 V)** servos (`itwalks bench --servo st3215-hs`), co-design link masses, arm lengths, and rearward base CoM to a buildable `0.735 kg` spec ([`BUILD.md`](objects/desk_lamp_st3215/BUILD.md), [`docs/PAPER.md`](docs/PAPER.md)) until all 3 joints pass **`OK`**, and export CAD reference `.step` parts (`itwalks export-step desk_lamp_st3215`).
3. **Real CAD Design — Zero-Shot Transfer (`real_desk_lamp`)** — Design the full 23-part mechanical assembly in Fusion 360 and test `desk_lamp_st3215`'s policy **zero-shot (`0` retraining)** (`+2.38 m` max / `+10.7 cm` lift on surviving rollouts, exposing `1.9%` launch-envelope overload and `5/10` survival under the real CAD geometry).
4. **Measured `721.1 g` Real CAD (`+50.0 g` Front Ballast) — Dedicated Training (`real_desk_lamp`)** — Calibrate [`objects/real_desk_lamp/model.urdf`](objects/real_desk_lamp/model.urdf) directly to all scale-measured hardware parts (`721.1 g` total, 25 links: `3× 62.1 g` ST3215-HS servos + horns, `95.29 g` base + `15.30 g` battery holder + `11.20 g` H30 IMU + `16.0 g` 4 mm anti-slip pad + `50.0 g` front ballast bar at `x = +62 mm` balancing the `186.50 g` rear 3S LiPo & ESP32-S3 controller, `52.89 g` shade, `7.72 g` bulb, stiffer printed mounts/stabilizers, `2× 12.7 g` 168 mm & `2× 11.7 g` 128 mm CF tubes; `61.2%` base mass ratio, standing CoM `+1.9 mm`) and train with `imu_noise_std = 0.04`, anti-bounce post-touchdown arm settle (`|action_delta| = 0.039`), all-phase forward camera horizon reward, and analytical cone-rim floor clearance, achieving **`10/10` survival**, **`OK ×3`** (`1.59 N·m` peak, `0.0%` saturation, `0.0%` envelope violations, `ENV_MAX = 0.87 / 0.90 / 0.65`, `RMS = 0.524 / 0.500 / 0.099 N·m`), **`+1.82 m` / 10 s**, **`+8.9 cm` lift**, and **`0` STL self-collisions**.
5. **Multi-Action Repertoire (`get_up`, `hop_back`, `nod`)** — Train on-demand behaviors under [`objects/real_desk_lamp/actions/`](objects/real_desk_lamp/actions/) (`get_up` 360° self-righting with smooth upright hold, `1.2 Hz` `hop_back` with anti-bounce settle — cutting peak torque `29%` to `1.11 N·m` thanks to the front ballast, and `0.5 Hz` idle-centered `nod` with zero startup fling), all **`10/10` survival** with **`0` STL self-collisions** (with `default`, `hop_back`, and `nod` passing **`OK ×3`** at `0.0%` saturation / `0.0%` envelope violations), verified with publication-grade IEEE/ICRA torque–speed envelope audits.
6. **Standalone Real-Robot Deployment & Real-Hardware Transfer (`itwalks export --bundle`)** — Export a self-contained `uv run playground` repo (see the live public bundle at [`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle)) bundling all actions (`policy.json`, `policy.h`, `policy.py`, `policy.pt`), 50 Hz MuJoCo **Sim Physics** & **Real IMU Mirror** (`ServoDynamicsEstimator`), live **ST3215-HS** serial bridge (`esp32_s3` USB CDC / `usb_ttl`), native **Wheeltec/Yesense H30 USB-Serial** (`<2 ms` drain + 1-click **Zero Level & Gyro**) & ROS 2 UDP IMU bridges, and a **mobile-friendly touch UI** (`--host 0.0.0.0`), verified hopping airborne on the real 3D-printed hardware.

| 1. Sim POC (`desk_lamp`, `2.62 kg`) | 2. Servo Audit & Co-Design (`desk_lamp_st3215`, `0.735 kg`) |
| :---: | :---: |
| ![Stage 1: Sim POC desk_lamp hopping at 1 Hz](assets/desk_lamp.gif) | ![Stage 2: ST3215-HS co-designed desk_lamp with live torque HUD](assets/desk_lamp_st3215_hs.gif) |
| Peak `17.0 N·m` · RMS `5.28 N·m` · `199.0 W`<br>`+23.4 cm` lift · `+5.66 m` / 8 s *(proves gait; needs QDD BLDC)* | Peak `1.74 N·m` (`0%` sat) · RMS `0.58 N·m` · `5.04 W`<br>`+10.9 cm` lift · `24.1%` airtime · `+2.41 m` / 8 s · **`OK ×3`** → `.step` |
| **3. Real Fusion 360 CAD — Zero-Shot (`real_desk_lamp`)** | **4. Measured `721.1 g` Real CAD (`+50 g` Ballast) — Trained** |
| ![Stage 3: 23-part Fusion 360 CAD desk lamp running desk_lamp_st3215 policy zero-shot with live ST3215-HS torque HUD](assets/real_desk_lamp_zeroshot.gif) | ![Stage 4: Trained 25-part Fusion 360 CAD desk lamp with 50 g front ballast, 4 mm anti-slip pad, battery holder, 8 mm carbon tubes, active H30 IMU, level forward camera, and live ST3215-HS torque HUD](assets/real_desk_lamp_cad.gif) |
| Peak `1.85 N·m` · RMS `0.66 / 0.58 N·m` · `1.9%` env out<br>`+10.7 cm` lift · `+2.38 m` / 8 s *(5/10 surv)* · **Zero-shot (`0` retraining)** | Peak **`1.59 N·m`** (`0%` sat) · RMS **`0.52 / 0.50 / 0.10 N·m`** · `ENV_MAX` **`0.87 / 0.90 / 0.65`**<br>**`+8.9 cm`** lift · **`+1.82 m`** / 10 s · **`+131 mm`** min rim · **`OK ×3` · `0` self-collisions** |
| **5a. Backward Hop (`real_desk_lamp --action hop_back`)** | **5b. Head Nod (`real_desk_lamp --action nod`)** |
| ![Stage 5a: 1.2 Hz backward hop for real_desk_lamp](assets/real_desk_lamp_hop_back.gif) | ![Stage 5b: Expressive head nod for real_desk_lamp](assets/real_desk_lamp_nod.gif) |
| **`10/10`** · **`-1.06 m`** / 10 s · Peak **`1.11 N·m`** · RMS **`0.40 / 0.53 / 0.13 N·m`** · `ENV_MAX` **`0.93 / 0.90 / 0.85`** · **`OK ×3` · `0` self-collisions** | **`10/10`** · `0.5 Hz` idle-centered double-nod · RMS **`0.08 / 0.35 / 0.06 N·m`** · `ENV_MAX` **`0.62 / 0.69 / 0.85`** · **`OK ×3` · `0` self-collisions** |

| **5c. 360° Self-Righting (`real_desk_lamp --action get_up`)** | **6. Real Hardware Hop (3× ST3215-HS + H30 IMU)** |
| :---: | :---: |
| ![Stage 5c: Self-righting recovery for real_desk_lamp with live ST3215-HS torque HUD](assets/real_desk_lamp_get_up.gif) | ![Stage 6: Real-hardware head nod and two consecutive airborne forward hops of the 3D-printed desk lamp running the exported policy](assets/real_desk_lamp_real_hop.gif) |
| **`10/10` survival** (`54.9%` stood up across 360° falls) · RMS **`0.28 / 0.42 / 0.09 N·m`** · `0.0%` J1/J3 sat (`2.7%` J2 roll-up whip) · **`0` self-collisions** | **Sim-to-real complete:** head nod + two consecutive airborne forward hops on desk with live MuJoCo playground in the background (recorded on `671.1 g` pre-ballast build) · **`Leung-Kam-Ho/real_desk_lamp_bundle`** |

<details>
<summary>View Academic Feetech ST3215-HS (12 V) Torque–Speed Envelope Audits at <code>721.1 g</code> (10 seeds each)</summary>

| `default` (Forward Hop) | `hop_back` (Backward Hop) |
| :---: | :---: |
| ![ST3215-HS Torque-Speed Envelope for real_desk_lamp default](assets/real_desk_lamp_envelope.png) | ![ST3215-HS Torque-Speed Envelope for real_desk_lamp hop_back](assets/real_desk_lamp_hop_back_envelope.png) |
| **`nod` (Head Nod)** | **`get_up` (Self-Righting)** |
| ![ST3215-HS Torque-Speed Envelope for real_desk_lamp nod](assets/real_desk_lamp_nod_envelope.png) | ![ST3215-HS Torque-Speed Envelope for real_desk_lamp get_up](assets/real_desk_lamp_get_up_envelope.png) |

</details>

---

## Highlights

- **Beginner-friendly CleanRL PPO** — The entire RL algorithm lives in one readable PyTorch file ([`src/itwalks/ppo.py`](src/itwalks/ppo.py)): no black-box RL wrappers, no external tracking APIs or accounts required.
- **URDF + MJCF Hybrid Object Library** — Drop in any standard `.urdf` with a tiny `object.yaml` (and optional `reward.py`), or author native MuJoCo `.xml` models.
- **Built-in Cast of Everyday Objects + Procedural Blobs:**
  - `3d_printer` — shakes its X, Y, and Z axes until it hops
  - `office_chair` — pumps its gas lift, swivel, and backrest to roll on passive casters... then throws itself over
  - `filing_cabinet` — slams 3 sliding drawers in and out to scoot forward
  - `laptop` — flaps its hinged display like a clam
  - `desk_lamp` — hops upright like a miniature studio mascot *(specifically tuned with a balanced Z-stance URDF and custom 4-phase 1 Hz crouch → single-arc hop → cushion → forward-scan settle reward — see [`objects/desk_lamp/TUNING.md`](objects/desk_lamp/TUNING.md))*
  - `desk_lamp_st3215` — real-build `0.735 kg` bolted carbon/PLA desk lamp (`450 g` rear-CoM electronics base + `25 cm` / `21 cm` arms, see [`objects/desk_lamp_st3215/BUILD.md`](objects/desk_lamp_st3215/BUILD.md)) sized and curriculum-shaped to converge in a single run and hop upright within real **Feetech ST3215-HS (12 V)** torque, speed, linear envelope, and thermal limits (`OK` on all 3 joints)
  - `real_desk_lamp` — full 25-part Fusion 360 STL mechanical assembly calibrated to scale-measured hardware parts plus a `50.0 g` front base ballast (`0.721 kg` / `721.1 g`: `3× 62.1 g` ST3215-HS servos + horns, `95.29 g` base + `15.30 g` battery holder + `11.20 g` H30 IMU + `16.0 g` 4 mm anti-slip foot pad + `50.0 g` front ballast at `x = +62 mm` + `186.50 g` 3S LiPo & ESP32-S3 controller, `52.89 g` shade, `7.72 g` bulb, stiffer printed mounts/stabilizers, `2× 12.7 g` 168 mm & `2× 11.7 g` 128 mm carbon-fiber tubes) with all four actions (`default`, `hop_back`, `nod`, `get_up`) passing **`10/10`** survival (`0` self-collisions, **`OK ×3`** at `0.0%` saturation/envelope violations on `default`/`hop_back`/`nod`) — deployed at [`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle)
  - `real_desk_lamp_dr` *(experimental)* — domain-randomized variant of `real_desk_lamp` sharing `../real_desk_lamp/model.urdf` with `friction_scale: [0.6, 1.4]`, `mass_scale: [0.85, 1.15]`, `action_delay_steps: 2`, and `imu_noise_std: 0.03` for sim-to-real stress testing (`uv run itwalks train real_desk_lamp_dr --init-from checkpoints/real_desk_lamp/best.pt && uv run itwalks bench real_desk_lamp_dr --servo st3215-hs --sim2real`)
  - `stapler` — tries its best with one hinge (often flips over and gives up)
  - `random_blob_<seed>` — seeded procedural generator for infinite articulated shapes (`random_blob_4`, `random_blob_42`, ...)
- **Interactive Web Playground (`itwalks playground`)** — Inspect any object in a local browser UI with dynamic joint sliders, orbit/zoom camera, live Feetech/Dynamixel torque bars, multi-action hold-to-run `.pt` policy execution (`default`, `get_up`, `hop_back`, `nod`), and live **ST3215-HS USB-TTL** hardware servo control via [`stservo-python`](https://github.com/Leung-Kam-Ho/STServo_Python) (auto-mapped to IDs `1` bottom / `2` middle / `3` head with URDF neutral-pose offsets — no `mjpython` required).
- **Multi-Object Group Race Mode** — Pit trained policies side-by-side in a single MuJoCo arena (`MjSpec`), complete with live distance standings, chase camera, and optional `--chaotic` inter-object collisions.
- **Sim-to-Real, Servo Audit & CAD Pipeline** — Train with hardware-ready `imu`/`servo_only` observations and domain randomization, pre-flight audit CAD URDFs for steel-default densities, 3D-print infill mass, standing CoM, and IMU orientation (`itwalks inspect-urdf`), verify exact non-convex STL self-collisions and minimum mechanical clearances across policy rollouts and extreme joint limits (`itwalks check-collision`), audit policies against real servos (`st3215-hs`, `st3215-12v`, `xl430`, `mg996r`) with torque–speed envelope plots and live `--torque-hud` videos, export URDF primitives to CAD `.step` (`itwalks export-step`), export zero-dependency C99 (`policy.h`) for MCUs, and scaffold standalone real-robot deployment repos with all actions & playground UI (`itwalks export --bundle --git-init`).
- **Fast on a Laptop CPU** — Runs natively on macOS (Apple Silicon), Linux, and Windows without requiring an NVIDIA GPU.

---

## Quickstart

### 1. Install

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (or standard `pip`):

```bash
git clone https://github.com/<your-username>/ItWalks.git
cd ItWalks
uv sync
```

*(With `pip`: `python -m venv .venv && source .venv/bin/activate && pip install -e .`)*

### 2. List Available Objects

```bash
uv run itwalks list
```

### 3. Train an Object with CleanRL PPO

```bash
# Train the laptop to flap across the floor (takes ~30-60s on a modern laptop)
uv run itwalks train laptop --steps 200000 --envs 8

# Train any procedural random blob on the fly
uv run itwalks train random_blob_4 --steps 250000 --envs 8
```

Checkpoints are saved locally as plain PyTorch `.pt` files in `checkpoints/<object>/best.pt` and `latest.pt`.

### 4. Inspect the MuJoCo Environment (Before & During Training)

**Before training** — poke joints interactively in the browser playground or preview with `--random` (drives every hinge/drawer with smooth sine waves):

```bash
# Interactive web-based MuJoCo playground with dynamic joint sliders (no mjpython needed):
uv run itwalks playground real_desk_lamp

# Live interactive 3D MuJoCo viewer (orbit, zoom, Space to pause, Ctrl+right-click to drag)
# Works directly on macOS (auto-launches via mjpython), Linux, and Windows:
uv run itwalks eval office_chair --random

# Or export a quick MP4 preview without opening a GUI window:
uv run itwalks render office_chair --random --steps 200
```

**During training** — `itwalks train` runs headless across parallel CPU workers for speed (~4,000+ steps/sec) and saves `checkpoints/<object>/best.pt` whenever the selected `--checkpoint-metric` improves (`return` by default, or `distance` with `--checkpoint-metric distance`), evaluated periodically with a deterministic policy (`--eval-interval`, `--eval-seeds`; set `--eval-interval 0` to fall back to noisy training rollouts). You can peek at the latest best policy live in a **second terminal** at any time without stopping training:

```bash
uv run itwalks eval laptop
```

**After training** — export a 720p MP4 clip with title/caption overlay:

```bash
uv run itwalks render laptop
```

### 5. Run a Multi-Object Group Race

Once you've trained a few objects, race them side-by-side in one MuJoCo scene:

```bash
uv run itwalks race 3d_printer office_chair filing_cabinet laptop desk_lamp stapler random_blob_4
```

Add `--chaotic` to turn off lane collision isolation and let them crash into each other!
Add `--allow-untrained` to preview the full race arena before training every object.

### 6. Export a Policy for Hardware (MCU / SBC)

Default training settings (`--obs-mode imu`, `--hidden-dim 64`, `--rollout-steps 128`, `--ent-coef 0.0`) are already tuned for deterministic, MCU-sized (~20 KB FP32) hardware deployment with a 6-axis IMU + servo feedback:

```bash
# 1. Train (defaults to `obs_mode=imu`, `hidden_dim=64`, ready for direct hardware export)
uv run itwalks train laptop

# 2. Export best.pt -> exports/laptop/ (policy.h, policy.json, policy.py, policy_torch.py, policy.pt, README.md)
uv run itwalks export laptop --out exports/laptop

# 3. Quick zero-dependency smoke test with plain Python (or PyTorch via policy_torch.py)
python3 exports/laptop/policy.py
```

For IMU-free robots, pass `--obs-mode servo_only`; for sim-only training with privileged `z` and linear velocity, pass `--obs-mode full`.

The export directory contains:
- **`policy.h`** — single-header C99/C++ library for MCUs (ESP32, RP2040, STM32; zero `malloc`, depends only on `<math.h>`).
- **`policy.json`** — FP32 weights, `RunningMeanStd` stats, observation slice layout, and actuator `[ctrl_low, ctrl_high]` ranges.
- **`policy.py`** — pure-Python stdlib runner (`ItWalksPolicy`) for Raspberry Pi / Jetson / Linux SBCs.
- **`policy_torch.py` + `policy.pt`** — standalone PyTorch runner and bundled `.pt` checkpoint (requires only `torch`, no `itwalks` or `mujoco`).
- **`README.md`** — generated pinout/layout table and copy-pasteable C99, pure-Python & PyTorch snippets for that object.

---

## CLI Reference

Run `uv run itwalks --help` or `uv run itwalks <command> --help` at any time.

### `itwalks list`
List all registered objects, their format (`urdf` / `mjcf`), training status, and captions.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory where trained checkpoints are stored |

### `itwalks playground <object_name>`
Launch a lightweight local web UI streaming live MuJoCo frames with dynamically generated joint sliders (`[ctrl_low, ctrl_high]`), orbit/zoom camera controls (`Shift+1`–`Shift+5`), reset/zero/idle/pause controls (`R`/`Z`/`I`/`P`), live joint position & torque readouts, **multi-action hold-to-run `.pt` policy execution with smooth automatic idle pose return**, and **live ST3215-HS hardware servo control** powered by [`stservo-python`](https://github.com/Leung-Kam-Ho/STServo_Python). Automatically discovers `checkpoints/<object>/best.pt` plus every trained action under `checkpoints/<object>/<action>/best.pt` (and any extra `--policy name=path.pt` flags or browser `.pt` uploads), rendering one hold-to-run button per action (hotkeys `1`–`9` or `Space`). Switch actions live mid-simulation without resetting the MuJoCo world — each action uses its own `obs_mode`, `obs_rms`, and `phase_clock_hz`, resets `prev_action` and its local phase clock cleanly on transition, syncs sliders to current joint angles on release with no snap-back, and (when **Auto Idle** is enabled and the object is upright) settles briefly before smoothly gliding to the object's resting `idle_pose` (configured in `object.yaml`, defaulting to clamped neutral; e.g., `real_desk_lamp`'s low-CoM forward-gazing pose `[-0.30, 0.55, -1.37]` so hopping immediately after `get_up` stays upright without tipping). Dragging any manual slider cancels idle return, and clicking **Idle** (or pressing `I`) glides back to the idle pose on demand. In the **ST3215-HS Servos** panel, select a serial port, connect any subset of servos (defaulting to ID `1` bottom, ID `2` middle, ID `3` head with auto-extracted URDF neutral offsets, instant `speed=0 / acc=0`, `Target` vs `Sim Joint Pose` tracking, torque toggle, and 1-click **Match Pose** calibration), and drive physical servos live as joints move. Works on macOS, Linux, and Windows without requiring `mjpython`.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint PATH` | auto-discover | Explicit path to a single `.pt` checkpoint to load instead of auto-discovering |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to auto-discover `<object>/best.pt` and `<object>/<action>/best.pt` |
| `--policy NAME=PATH` | `None` | Extra named `.pt` policy button (`repeatable`, e.g. `--policy wave=checkpoints/wave.pt`; overrides matching auto-discovered names) |
| `--stochastic` | `False` | Sample actions from policy std instead of deterministic mean while holding to run |
| `--host HOST` | `127.0.0.1` | Local interface to bind the web server |
| `--port INT` | `8765` | TCP port (`0` picks an ephemeral port) |
| `--width INT` / `--height INT` | `960` / `600` | Rendered viewport resolution |
| `--fps INT` | `30` | Target MJPEG stream frame rate |
| `--servo PRESET` | `None` | Optional servo preset (e.g. `st3215-hs`, `xl430`) for torque bar limits |
| `--seed INT` | `0` | Initial reset seed |
| `--open / --no-open` | `--open` | Automatically open the playground URL in your browser |

**Examples:**
```bash
# Auto-discover all trained actions under checkpoints/real_desk_lamp/ with ST3215-HS torque limits
uv run itwalks playground real_desk_lamp --servo st3215-hs

# Add extra named checkpoints alongside auto-discovered actions (hold keys 1-9 or Space)
uv run itwalks playground real_desk_lamp --policy zero_shot=checkpoints/desk_lamp_st3215/best.pt --stochastic
```

**Sample output (`uv run itwalks playground real_desk_lamp --servo st3215-hs`):**
```text
[ItWalks Playground] Serving 'Real CAD desk lamp (ST3215-HS)' (real_desk_lamp, 3 joint(s)) at http://127.0.0.1:8765/
[ItWalks Playground] Loaded 4 policies (deterministic):
  [1] default   <- checkpoints/real_desk_lamp/best.pt (obs_mode=imu, phase_clock=1/2 Hz)
  [2] get_up    <- checkpoints/real_desk_lamp/get_up/best.pt (obs_mode=imu, phase_clock=1/2 Hz)
  [3] hop_back  <- checkpoints/real_desk_lamp/hop_back/best.pt (obs_mode=imu, phase_clock=1.2/2.4 Hz)
  [4] nod       <- checkpoints/real_desk_lamp/nod/best.pt (obs_mode=imu, phase_clock=1/2 Hz)
[ItWalks Playground] Hold any action button (keys 1-4 or Space) to run closed-loop inference. Press Ctrl+C to stop.
```

![ItWalks Interactive Web Playground showing real_desk_lamp with 4 auto-discovered hold-to-run action buttons (default, get_up, hop_back, nod), ST3215-HS USB-TTL live servo controls (IDs 1-3 with URDF neutral offsets), live torque bars, and joint sliders](assets/playground.png)

### `itwalks train <object_name>`
Train a single object (or any procedural `random_blob_<seed>`) using CleanRL-style PPO.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--steps INT` | object's `default_steps` | Total environment timesteps to train (e.g. `200000`, `1000000`) |
| `--envs INT` | object's `default_envs` (`8`) | Number of parallel MuJoCo environments (`min=1`; e.g. `desk_lamp` defaults to `16` in `object.yaml`) |
| `--rollout-steps INT` | `128` | Rollout steps collected per environment before each PPO update (`min=16`) |
| `--lr FLOAT` | `3e-4` | Initial Adam learning rate (linearly annealed to `0` over the run) |
| `--gamma FLOAT` | `0.99` | Discount factor for future rewards (try `0.995` for longer multi-step rocking) |
| `--ent-coef FLOAT` | `0.0` | Entropy bonus coefficient for exploration (`0.0` encourages deterministic hardware-ready gaits) |
| `--hidden-dim INT` | object's `default_hidden_dim` (`64`) | Hidden layer width for the 2-layer Tanh actor & critic MLPs (`min=1`; ~20 KB FP32 at `64`, configurable per object via `default_hidden_dim` in `object.yaml`) |
| `--seed INT` | `42` | Random seed for NumPy, PyTorch, and environments |
| `--device TEXT` | `cpu` | PyTorch device: `cpu`, `mps`, or `cuda` (`cpu` is typically fastest for small MLPs) |
| `--checkpoint-dir TEXT` | `checkpoints` | Directory where `best.pt` and `latest.pt` are saved |
| `--checkpoint-metric TEXT` | `return` | Metric used to select `best.pt` (`return` or `distance`) |
| `--obs-mode TEXT` | object's `obs_mode` (`imu`) | Observation mode: `imu` (default, 6-axis IMU + joints), `servo_only` (IMU-free), or `full` (sim-only privileged state) |
| `--eval-interval INT` | `25` | Run periodic deterministic evaluation every `N` iterations (plus the final iteration) to select `best.pt` (`0` disables and uses noisy training rollouts) |
| `--eval-seeds INT` | `3` | Number of fixed seeds averaged for each deterministic evaluation (`min=1`) |
| `--domain-randomization / --no-domain-randomization` | `--domain-randomization` | Apply `object.yaml`'s optional `domain_randomization` block during training (no-op if omitted; periodic `eval` stays nominal) |
| `--resume` | `False` | Continue fine-tuning from the existing `best.pt` / `latest.pt` checkpoint instead of starting fresh |
| `--reset-best` | `False` | Reset `best_metric` to `-inf` when using `--resume` so `best.pt` updates cleanly after `reward.py` edits |
| `--init-from PATH` | `None` | Warm-start policy weights & `obs_rms` from any compatible `.pt` checkpoint (e.g. cross-object transfer; automatically resets `best_metric`) |

**Training tips to push performance further:**
- **Keep PPO updates frequent when scaling `--envs`**: `batch_size = envs × rollout_steps`. If you double `--envs` to `16`, pair it with `--rollout-steps 128` and increase `--steps` (e.g. `1000000`) so the policy gets plenty of gradient updates before LR annealing finishes.
- **Continue training with `--resume`** (add `--reset-best` after changing `reward.py`, or use `--init-from` to warm-start across objects):
  ```bash
  uv run itwalks train laptop --steps 1000000 --envs 16 --rollout-steps 128 --resume
  uv run itwalks train desk_lamp --steps 500000 --resume --reset-best
  uv run itwalks train real_desk_lamp --init-from checkpoints/desk_lamp_st3215/best.pt
  ```
  Checkpoints also persist actuator `ctrlrange` values and emit a clear warning during `train --resume` / `--init-from`, `eval`, `playground`, `bench`, `render`, `race`, and `export` if `object.yaml`'s `ctrlrange` has drifted since training.
- **Try multiple seeds & wider MLPs**: Different `--seed` values often discover completely different gaits, and `--hidden-dim 256` helps multi-joint objects (`office_chair`, `desk_lamp`, `random_blob_*`).

### `itwalks eval <object_name>`
Watch an object live in the interactive 3D MuJoCo viewer (automatically uses `mjpython` on macOS).

| Option | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint PATH` | auto (`best.pt`) | Explicit path to a `.pt` checkpoint file |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to auto-locate `<object>/best.pt` |
| `--steps INT` | `1000` | Number of control steps to play before exiting |
| `--random` | `False` | Preview physics using smooth sinusoidal test motions (no checkpoint required) |
| `--stochastic` | `False` | Sample actions from the policy's learned distribution instead of deterministic mean |
| `--seed INT` | `0` | Environment reset seed |
| `--domain-randomization` | `False` | Enable `object.yaml` `domain_randomization` during interactive evaluation (disabled by default) |

### `itwalks bench <object_name>`
Run a headless multi-seed evaluation, per-joint generalized torque/speed/power telemetry & real-servo feasibility audit, `implicitfast` joint stability audit, optional CSV/PNG export, and custom `reward.py` `extra_info` breakdown.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--seeds INT` | `10` | Number of evaluation seeds (`0..seeds-1`, `min=1`) |
| `--steps INT` | object's `episode_steps` | Max control steps per episode (`min=1`) |
| `--checkpoint PATH` | auto (`best.pt`) | Explicit path to a `.pt` checkpoint file |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to auto-locate `<object>/best.pt` |
| `--random` | `False` | Run untrained physics & stability audit using smooth sinusoidal test motions |
| `--stochastic` | `False` | Sample actions from the policy's learned distribution instead of deterministic mean |
| `--json` | `False` | Emit machine-readable JSON instead of the formatted summary table |
| `--domain-randomization` | `False` | Enable `object.yaml` `domain_randomization` during benchmarking (disabled by default) |
| `--servo TEXT` | `None` | Real-servo preset for feasibility audit (`st3215-7v4`, `st3215-12v`, `st3215-hs`, `xl430`, `mg996r`, `xm430`) |
| `--stall-torque FLOAT` | `None` | Custom servo stall torque in N·m (or override the `--servo` preset) |
| `--no-load-rpm FLOAT` | `None` | Custom servo no-load speed in RPM (or override the `--servo` preset) |
| `--continuous-ratio FLOAT` | `0.30` | Continuous thermal torque limit as a fraction of stall torque (`tau_rms <= ratio * tau_stall`) |
| `--csv PATH` | `None` | Export per-step `(seed, step, time, joint, pos, vel, torque, power, saturated)` rows to CSV |
| `--plot PATH` | `None` | Render a multi-panel PNG of per-joint torque–speed envelopes and torque-vs-time waveforms |
| `--sim2real` | `False` | Run the sim-to-real deployment stress matrix (nominal vs. `±15%` mass, `0.6×`/`1.0×`/`1.4×` friction, `1–2` step latency, `0.02–0.05` IMU noise, and combined stress) alongside the chosen `--servo` audit |

**Built-in `--servo` presets** (checked against peak stall torque, no-load speed, linear DC/BLDC envelope `|tau|/tau_stall + |omega|/omega_noload <= 1`, and RMS thermal duty `OK` / `THERMAL WARN` / `OVERLOAD`):

| Preset | Model | Stall Torque | No-Load Speed | Default Cont. (30%) |
| :--- | :--- | :---: | :---: | :---: |
| `st3215-7v4` | Feetech ST3215 (7.4V) | `1.95 N·m` | `45 RPM` (`4.71 rad/s`) | `0.59 N·m` |
| `st3215-12v` | Feetech ST3215 (12V) | `2.94 N·m` | `60 RPM` (`6.28 rad/s`) | `0.88 N·m` |
| `st3215-hs` | Feetech ST3215-HS (12V) | `1.96 N·m` | `106 RPM` (`11.10 rad/s`) | `0.59 N·m` |
| `xl430` | Dynamixel XL430-W250 (12V) | `1.50 N·m` | `61 RPM` (`6.39 rad/s`) | `0.45 N·m` |
| `mg996r` | TowerPro MG996R (6V) | `1.08 N·m` | `71 RPM` (`7.44 rad/s`) | `0.32 N·m` |
| `xm430` | Dynamixel XM430-W350 (12V) | `4.10 N·m` | `46 RPM` (`4.82 rad/s`) | `1.23 N·m` |

**Examples:**
```bash
# Audit a trained policy against a Feetech ST3215-HS (12V) preset and export envelope PNG + per-step CSV
uv run itwalks bench desk_lamp_st3215 --servo st3215-hs --plot renders/desk_lamp_st3215_envelope.png --csv renders/desk_lamp_st3215_telemetry.csv

# Run the sim-to-real deployment stress matrix alongside the Feetech ST3215-HS servo audit
uv run itwalks bench real_desk_lamp --servo st3215-hs --sim2real

# Audit against custom servo limits and emit machine-readable JSON
uv run itwalks bench desk_lamp --stall-torque 15.0 --no-load-rpm 120 --continuous-ratio 0.30 --json

# Audit untrained physics & stability bounds without a checkpoint
uv run itwalks bench desk_lamp --random --seeds 5 --plot renders/desk_lamp_forcerange.png
```

**Sample `--sim2real` output (`uv run itwalks bench real_desk_lamp --servo st3215-hs --sim2real --seeds 3`):**
```text
Sim-to-Real Deployment Stress Matrix (FAIL — 1/10 passed, 1 warn, 8 fail | Feetech ST3215-HS (12V))
  CONDITION                  SURVIVAL  DIST (m)  VS_NOM   RMS_TQ  PEAK_TQ  ENV_OUT%  STATUS
  -----------------------------------------------------------------------------------------
  Nominal (1.0x)             3/3 100%    +3.189    100%    0.584    1.722      0.0%  PASS
  Mass -15% (0.85x)          3/3 100%    +3.230    101%    0.512    1.604      0.1%  FAIL (overload)
  Mass +15% (1.15x)          3/3 100%    +2.837     89%    0.723    1.850     12.7%  FAIL (overload)
  Friction 0.6x              3/3 100%    +2.843     89%    0.609    1.850      0.5%  FAIL (overload)
  Friction 1.4x              3/3 100%    +3.097     97%    0.599    1.650      0.0%  WARN (thermal)
  Latency 1 step (20ms)      3/3 100%    +1.968     62%    0.669    1.850      6.0%  FAIL (overload)
  Latency 2 steps (40ms)     0/3   0%    +0.324     10%    0.856    1.850     19.7%  FAIL (surv, dist, overload)
  IMU noise 0.02 std         3/3 100%    +2.369     74%    0.651    1.850      4.5%  FAIL (overload)
  IMU noise 0.05 std         1/3  33%    +1.190     37%    0.763    1.850     13.2%  FAIL (surv, dist, overload)
  Combined stress            0/3   0%    +0.436     14%    0.861    1.850     18.3%  FAIL (surv, dist, overload)
  Pass criteria: survival >= 80%, distance >= 50% nominal, no instability, servo OK (worst-joint RMS_TQ & ENV_OUT%).
```

### `itwalks render <object_name>`
Render an offscreen MP4 or optimized palette GIF of a single object walking with optional caption overlays, live torque HUD, and onboard camera picture-in-picture (PiP).

| Option | Default | Description |
| :--- | :--- | :--- |
| `--out PATH` | `renders/<object>.mp4` | Output video path (`.mp4` or `.gif` for automatic `palettegen`/`paletteuse` GIF export) |
| `--checkpoint PATH` | auto (`best.pt`) | Explicit path to a `.pt` checkpoint file |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to auto-locate `<object>/best.pt` |
| `--steps INT` | `400` | Duration in control steps (`50` steps = `1` second at `50` fps) |
| `--width INT` | `1280` | Video width in pixels |
| `--height INT` | `720` | Video height in pixels |
| `--title TEXT` | `None` | Optional top title banner text |
| `--caption TEXT` | `None` | Optional custom bottom caption (`\n` supported for two lines) |
| `--no-overlay` | `False` | Disable the distance label and all text overlays (raw MuJoCo video) |
| `--random` | `False` | Render a physics preview with sinusoidal motions (no checkpoint required) |
| `--stochastic` | `False` | Sample actions from the policy's learned distribution instead of deterministic mean |
| `--seed INT` | `0` | Environment reset seed |
| `--domain-randomization` | `False` | Enable `object.yaml` `domain_randomization` during rendering (disabled by default) |
| `--torque-hud` | `False` | Draw live color-coded per-joint torque utilization bars on the video |
| `--servo TEXT` | `None` | Servo preset for `--torque-hud` reference scale (`st3215-7v4`, `st3215-12v`, `st3215-hs`, `xl430`, `mg996r`, `xm430`; default: actuator `forcerange`) |
| `--stall-torque FLOAT` | `None` | Custom stall torque reference in N·m for `--torque-hud` scale |
| `--gif-fps INT` | `20` | Target frame rate when exporting a `.gif` |
| `--gif-width INT` | `min(width, 640)` | Target width in pixels when exporting a `.gif` (preserves aspect ratio) |
| `--pov TEXT` | `None` | Attach a virtual onboard MuJoCo camera to `<body_name>` and composite a PiP inset (e.g. `cone_shade_1`) |
| `--pov-axis TEXT` | `+x` | Local viewing axis of the `--pov` body (`+x`, `-x`, `+y`, `-y`, `+z`, `-z`, or `'x,y,z'` vector) |

**Examples:**
```bash
# Render with live per-joint torque bars scaled to each actuator's forcerange
uv run itwalks render desk_lamp --torque-hud --out renders/desk_lamp_torque_hud.mp4

# Render with live torque bars scaled to a specific physical servo preset (or custom --stall-torque)
uv run itwalks render desk_lamp_st3215 --torque-hud --servo st3215-hs --out renders/desk_lamp_st3215_torque_hud.mp4

# Export an optimized palette GIF directly with onboard camera PiP inside the lamp shade
uv run itwalks render real_desk_lamp --steps 200 --pov cone_shade_1 --pov-axis +z --torque-hud --servo st3215-hs --title "Real CAD Desk Lamp — Onboard Camera PiP" --out assets/real_desk_lamp_pov.gif
```

![Direct GIF export with onboard camera PiP (`--pov cone_shade_1 --pov-axis +z`) and live ST3215-HS torque HUD](assets/real_desk_lamp_pov.gif)

### `itwalks race <object_1> <object_2> [...]`
Pit multiple objects side-by-side in one combined MuJoCo race arena, print final standings, and export an MP4.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--out PATH` | `renders/race.mp4` | Output race MP4 file path |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to load each racer's `best.pt` / `latest.pt` |
| `--steps INT` | `500` | Race duration in control steps (`50` steps = `1` second at `50` fps) |
| `--lane-spacing FLOAT` | `1.6` | Distance in meters between adjacent starting lanes |
| `--chaotic` | `False` | Disable per-lane collision isolation so racers can bump into each other |
| `--width INT` | `1280` | Video width in pixels |
| `--height INT` | `720` | Video height in pixels |
| `--title TEXT` | `None` | Optional top banner title text |
| `--subtitle TEXT` | `None` | Optional bottom caption text |
| `--no-overlay` | `False` | Disable distance standings HUD and all text overlays |
| `--allow-untrained` | `False` | Preview objects that don't have checkpoints yet using sinusoidal test motions |
| `--stochastic` | `False` | Sample actions from each policy's learned distribution instead of deterministic mean |

### `itwalks generate-blob`
Generate a deterministic procedural articulated creature (`random_blob_<seed>`).

| Option | Default | Description |
| :--- | :--- | :--- |
| `--seed INT` | `4` | Deterministic seed (creates `random_blob_<seed>`) |
| `--save / --no-save` | `--save` | Save `model.xml` + `object.yaml` into `objects/random_blob_<seed>/` |

### `itwalks export <object_name>`
Export a trained `.pt` checkpoint into a deployment directory (`policy.h`, `policy.json`, `policy.py`, `policy_torch.py`, `policy.pt`, `README.md`) for microcontrollers and SBCs. Pass `--bundle` to generate a standalone real-robot playground repository with all trained actions, a live 3D MuJoCo viewport, a pure-NumPy policy switcher, CAD assets, and hardware IMU and ST3215 bridges with no `itwalks` or `torch` runtime dependencies.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--action NAME` | default action | Export one named action (or limit `--bundle` to one action) |
| `--out, -o PATH` | `exports/<object>` or `exports/<object>_bundle` | Output directory for exported artifacts or the deployment bundle |
| `--checkpoint PATH` | auto (`best.pt`) | Explicit path to a `.pt` checkpoint file (single-action export only) |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to locate `<object>/best.pt` and action checkpoints |
| `--bundle` | `False` | Export a standalone playground project with all trained actions, `manifest.json`, `app.py`, and `runtime/` bridges |
| `--policies-only` | `False` | With `--bundle`, update only `policies/`, `model/`, and `manifest.json` and preserve custom edits in `app.py` and `runtime/` |
| `--git-init` | `False` | With `--bundle`, initialize a Git repository with an initial commit in the exported directory |

**Standalone multi-action playground bundle (`--bundle`):**
Keep `ItWalks` focused on simulation and training while you develop hardware firmware, ROS 2 nodes, and safety logic in an exported repository.

```bash
# 1. Export all trained actions, the 3D MuJoCo playground, and a fresh Git repo
uv run itwalks export real_desk_lamp --bundle --git-init --out exports/real_desk_lamp_bundle

# 2. Launch the standalone playground (no itwalks or torch dependency)
cd exports/real_desk_lamp_bundle
uv sync                  # Add `--extra stservo` if using direct usb_ttl (scservo_sdk)
uv run playground        # Opens http://127.0.0.1:8765 with live ST3215 and IMU port pickers

# Optional startup flags
uv run playground --no-sim --no-open                            # Headless SBC mode without 3D viewport
uv run playground --fps 30 --imu h30 --imu-port /dev/cu.usbserial-... --imu-baud 460800 --mount-rpy 0,0,0

# Forward an existing ROS 2 /imu/data topic to localhost UDP
python3 runtime/ros2_imu_bridge.py --topic /imu/data --udp-port 9870
uv run playground --imu udp --udp-port 9870

# 3. Refresh only policies/, model/, and manifest.json after retraining in ItWalks
uv run itwalks export real_desk_lamp --bundle --policies-only --out <path-to-your-robot-repo>
```

Generated bundle contents:
- `pyproject.toml` defines the `uv run playground` console script and lightweight runtime dependencies (`mujoco`, `numpy`, `pillow`, `fastapi`, `uvicorn`, `pyserial`, plus optional `stservo`).
- `manifest.json` stores physics parameters (`spawn_z`, `friction`, `kp`, `kv`, `forcerange`, `joint_inertia_diag`, `imu_body`), `idle_pose`, `ctrlrange`, URDF joint offsets, `phase_clock_hz`, and action metadata.
- `policies/<action>/` holds `policy.json`, `policy.h`, `policy.py`, `policy_torch.py`, `policy.pt`, and `README.md` for each trained action.
- `model/` holds the copied URDF or MJCF file, `object.yaml`, and `meshes/`.
- `app.py` serves a 50 Hz FastAPI playground with a maximized 3D MuJoCo viewport (`/stream.mjpg`, orbit/zoom/presets, **Sim Physics** vs. **Real IMU Mirror**, **Reset (`R`)**, **Tip Over**) and a collapsible sidebar containing **Policy Actions** (`1..9`, **Auto Idle**, **Idle Pose (`I`)**, **E-STOP (`Space`)**), **Joint Sliders**, **ST3215-HS Servo Bridge** (serial port picker, `esp32_s3`/`usb_ttl`, baudrate, Torque On/Off), and **IMU Bridge & Attitude** (live switch across **H30 USB-Serial** with **Zero Level & Gyro**, **UDP**, and **Mock**).
- `runtime/` holds `sim_viewer.py`, `policy_engine.py`, `hardware.py`, `st3215_bridge.py`, `h30_imu_bridge.py`, and `ros2_imu_bridge.py`.

**Observation modes (`obs_mode`, configurable via `object.yaml` or `itwalks train --obs-mode`):**
- `imu` *(default, hardware-ready)*: `[gravity_local(3), ang_vel_local(3), joint_pos, joint_vel, prev_action, phase_clock(4)]` — 6-axis IMU + servo feedback
- `servo_only`: `[joint_pos, joint_vel, prev_action, phase_clock(4)]` — IMU-free for simple 1–3 hinge robots
- `full`: `[z, gravity_local(3), lin_vel_local(3), ang_vel_local(3), joint_pos, joint_vel, prev_action, phase_clock(4)]` — sim-only privileged state

**Virtual IMU placement (`imu_body`, optional in `object.yaml`):**
By default, `gravity_local` and `ang_vel_local` are computed in the object's root body frame. When a URDF's kinematic root link is not where the physical 6-axis IMU is mounted, set `imu_body` in `object.yaml` to the target link name (e.g. `imu_body: torso` or `imu_body: lower_arm`). The configured link is saved in checkpoints and exported to `policy.json`, `policy.h` (`ITWALKS_IMU_BODY`), and the export `README.md`.

**Phase clock frequencies (`phase_clock_hz`, optional in `object.yaml`):**
By default, the 4-dim `phase_clock` uses `[1.0, 2.5]` Hz (`sin`/`cos` of each frequency). Set `phase_clock_hz: [1.0, 2.0]` (or any 2 positive frequencies in Hz) in `object.yaml` for clean integer harmonics on periodic gaits. The configured frequencies are persisted in `.pt` checkpoints, validated on `--resume`, loaded automatically in `eval`/`render`/`race`/`bench`/`export`, and emitted to `policy.json`, `policy.h` (`ITWALKS_PHASE_CLOCK_HZ_0`/`1`), `policy.py`, `policy_torch.py`, and `policy.pt`.

**Example C99 / MCU loop (`imu`):**
```c
#include "policy.h"

itwalks_policy_state_t state;
itwalks_policy_reset(&state);

// Call at ITWALKS_CONTROL_HZ (e.g. 50 Hz):
float ctrl_targets[ITWALKS_ACT_DIM];
itwalks_policy_step(
    &state, gravity_local, ang_vel_local, joint_pos, joint_vel, ITWALKS_CONTROL_DT, ctrl_targets
);
```

### `itwalks export-step <target>`
Export an analytic-primitive URDF object (or any `.urdf` file using `<box>`, `<cylinder>`, `<sphere>`) to CAD STEP files (one `<link>.step` per body part in its link-local frame, plus an assembled `<robot>_assembly.step`). Requires the optional CAD extra:

```bash
uv sync --extra cad
uv run itwalks export-step desk_lamp_st3215 --out exports/desk_lamp_st3215/step
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--out, -o PATH` | `exports/<name>/step` | Output directory for generated `.step` files |
| `--geometry TEXT` | `visual` | URDF geometry set to export (`visual` or `collision`) |
| `--scale FLOAT` | `1000.0` | Linear scale from URDF units to STEP millimeters (`1000.0` converts meters → mm) |
| `--fuse / --no-fuse` | `--no-fuse` | Boolean-union touching sub-solids within each link into a single solid |
| `--links / --no-links` | `--links` | Export individual `<link>.step` files in each link's local coordinate frame |
| `--assembly / --no-assembly` | `--assembly` | Export `<robot>_assembly.step` positioned via forward kinematics |
| `--joint TEXT` | `None` | Repeatable `NAME=VALUE` (rad or m) joint pose override for the assembly |

### `itwalks import-urdf <urdf_path>`
Import any standard `.urdf` file into `objects/<name>/` with an auto-generated `object.yaml`.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--name, -n TEXT` | *(required)* | Folder & object name to create under `objects/` |
| `--joint-offset TEXT` | `None` | Repeatable `NAME=RAD` neutral pose offset baked into `<joint><origin rpy>` |

### `itwalks inspect-urdf <target>`
Run a pre-flight CAD hardware audit on a registered URDF object (e.g. `real_desk_lamp`, `desk_lamp_st3215`) or any direct `.urdf` file before 3D printing and training. Reports per-link and fixed-joint rigid-group mass, STL/primitive volume (`cm³`), surface area (`cm²`), inferred density (`g/cm³`) with automatic steel-default part warnings (`rho > 5 g/cm³`), 2–3 perimeter 3D-print slicer mass estimates using mean wall thickness `h = 2V/A`, actuated joint world positions/axes/limits and pivot-to-pivot segment lengths, whole-robot standing CoM `(X, Y, Z)` at `q = 0`, and an `imu_body` upright/tilted/inverted frame check.

```bash
# Audit a registered CAD object (default 15% infill PLA, 0.40 mm nozzle)
uv run itwalks inspect-urdf real_desk_lamp

# Audit a standalone Fusion 360 URDF export with 25% infill and emit JSON
uv run itwalks inspect-urdf ./path/to/export.urdf --infill 0.25 --json
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--infill FLOAT` | `0.15` | 3D-print infill fraction in `[0.0, 1.0]` for 2–3 perimeter slicer mass estimates |
| `--filament-density FLOAT` | `1.24` | Solid filament density in `g/cm³` (`1.24` for PLA, `1.27` for PETG) |
| `--nozzle FLOAT` | `0.40` | Nozzle extrusion width in mm used for 2-perimeter (`2 × nozzle`) and 3-perimeter (`3 × nozzle`) wall shells |
| `--steel-threshold FLOAT` | `5.0` | Inferred density threshold (`g/cm³`) above which links are flagged as suspicious steel-default parts |
| `--imu-body TEXT` | auto | Link name to audit as the IMU frame (defaults to `object.yaml`'s `imu_body`, an auto-detected `*imu*` link on standalone URDFs, or the URDF root link) |
| `--json` | `False` | Emit machine-readable JSON instead of the formatted audit report |

### `itwalks check-collision <target>`
Audit real non-convex STL (and primitive) geometry for exact triangle–triangle self-collisions and minimum surface-to-surface clearances (mm). Automatically groups links welded by `fixed` joints into rigid sub-assemblies so mated parts within a rigid link aren't flagged. By default, it auto-loads `checkpoints/<object>/best.pt` (falling back to `latest.pt`) and replays a deterministic policy rollout; pass `--checkpoint` for another file, `--random` for sinusoidal motion, or `--no-rollout` (optionally with `--check-limits` extreme joint corners) before training. Reports the closest non-mating part clearances and exits non-zero if any real intersection (or `--min-clearance` violation) occurs.

```bash
# Default: auto-loads checkpoints/real_desk_lamp/best.pt (or latest.pt) and audits its rollout
uv run itwalks check-collision real_desk_lamp

# Audit both the best.pt rollout and all extreme joint-limit corners, requiring >= 1.0 mm clearance
uv run itwalks check-collision real_desk_lamp --check-limits --min-clearance 1.0

# Audit a standalone Fusion 360 URDF at q = 0 and extreme joint limits (no checkpoint needed)
uv run itwalks check-collision ./path/to/export.urdf --check-limits --json
```

| Option | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint PATH` | auto (`best.pt`) | Explicit path to a `.pt` checkpoint file |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to auto-locate `<object>/best.pt` |
| `--steps INT` | object's `episode_steps` | Control steps per rollout seed (`min=1`) |
| `--seeds INT` | `1` | Number of rollout seeds (`0..seeds-1`, `min=1`) |
| `--sample-every INT` | `2` | Evaluate every Nth control step during rollout (`min=1`) |
| `--random` | `False` | Replay smooth sinusoidal test motions without requiring a checkpoint |
| `--stochastic` | `False` | Sample actions from policy std instead of deterministic mean |
| `--domain-randomization` | `False` | Enable `object.yaml` `domain_randomization` during rollout |
| `--check-limits` | `False` | Also audit extreme joint-limit corners (`min`/`max` combinations of limited joints) |
| `--no-rollout` | `False` | Skip policy rollout and audit static `q = 0` (plus `--check-limits` if set) |
| `--geometry TEXT` | `visual` | URDF geometry set to audit (`visual` or `collision`) |
| `--top INT` | `15` | Number of closest non-mating cross-group part pairs to report |
| `--tolerance FLOAT` | `0.001` | Transversal triangle–triangle intersection tolerance in mm |
| `--min-clearance FLOAT` | `None` | Optional minimum required non-mating clearance in mm; exits non-zero if violated |
| `--ignore-mating` | `False` | Skip intersection checks on direct actuated joint parent–child link pairs |
| `--json` | `False` | Emit machine-readable JSON instead of the formatted report |

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ITWALKS_OBJECTS_DIR` | `./objects` | Override the directory scanned for custom/built-in object folders |

---

## Add Your Own Object (URDF)

Have a `.urdf` of a toaster, door, chair, or robot arm? Import it in one command:

```bash
uv run itwalks inspect-urdf ./path/to/toaster.urdf --infill 0.15
uv run itwalks import-urdf ./path/to/toaster.urdf --name toaster
uv run itwalks train toaster
```

Run `itwalks inspect-urdf` first to catch accidental CAD default materials (e.g. Steel `7.85 g/cm³`), compare solid URDF masses against 2–3 perimeter 3D-printed infill estimates, verify pivot-to-pivot segment lengths and standing CoM, and catch flipped IMU link frames. `import-urdf` copies your URDF and any referenced `<mesh filename="..."/>` assets into `objects/toaster/` (preserving relative layout) and auto-generates `objects/toaster/object.yaml` with actuators for every revolute and prismatic joint. Pass `--joint-offset NAME=RAD` (repeatable) to bake a non-zero neutral pose (such as a Z-stance from Fusion 360) directly into `<joint><origin rpy>` on import. In `object.yaml`, you can also set `spawn_yaw` (degrees around Z) to align your model with `+X`, `imu_body` (e.g. `imu_body: torso` or `lower_arm`) if the physical 6-axis IMU is mounted on a non-root link, `idle_pose` (a list of actuator targets or `{joint_name: value}` mapping used by Playground's smooth auto-idle return), per-object PPO defaults (`default_steps`, `default_envs`, `default_hidden_dim`), per-actuator `joint_range` for physical joint limits, or drop in an optional `reward.py` for custom reward & termination logic. See [CONTRIBUTING.md](CONTRIBUTING.md) for tips on tuning masses, friction, and joint limits.

### URDF Design Tips (for 3D-Printed Hardware & Sim-to-Real)

- **Align axes & neutral pose (`q = 0`):** Point forward along **`+X`**, left along **`+Y`**, and up along **`+Z`** (or set `spawn_yaw` in `object.yaml`). Bake resting limb angles into `<joint><origin rpy="..."/>` so `q = 0` is a clean ready/arch pose with symmetric limits (e.g. `[-0.9, 0.9]` rad), matching servo zeroing at power-on.
- **Use real masses, inertias, and servo effort:** Include the weight of servos, battery, MCU, and 3D-printed parts (e.g. Feetech ST3215 ≈ `55 g`, `effort="2.0"` N·m at `7.4 V`), and never leave links massless or with zero inertia.
- **Simple `<collision>` primitives & rounded feet:** Use primitive boxes/cylinders/capsules for `<collision>` even if `<visual>` uses detailed STL meshes, and put small rounded cylinder/capsule tips where feet or paddles contact the floor.
- **Mount & declare your IMU link (`imu_body`):** In default `obs_mode: imu`, the virtual 6-axis IMU sits on the URDF root link (or any rigid link set via `imu_body: <link_name>` in `object.yaml`). Mount your physical IMU rigidly on that same link with matching `+X / +Y / +Z` axes (not on a moving leg).
- **Prevent `QACC` instability on light 3D-printed links:** Geared bus servos have reflected rotor inertia (`joint_armature: 0.001–0.005`) and gearbox damping (`joint_damping: 0.03–0.10`, integrated implicitly by MuJoCo). Keep explicit actuator `kv` small so `kv * 0.004 / (I_link + joint_armature) < 0.25`, and keep `self_collision: false` unless internal contacts are needed.
- **Tune gait smoothness for real servos:** Default `action_rate_cost_weight: 0.08` suppresses 50 Hz bang-bang vibration; raise it to `0.15–0.25` in `object.yaml` for slower, gentler sweeps.
- **Optional sim-to-real domain randomization (`domain_randomization`):** Add an opt-in `domain_randomization` block in `object.yaml` to randomize physics, servo latency, IMU readings, and balance pushes during training (disabled by default when omitted, and automatically disabled during deterministic `eval`, `render`, `bench`, and periodic PPO evaluation unless explicitly enabled with `--domain-randomization`):
  ```yaml
  domain_randomization:
    friction_scale: [0.6, 1.4]   # per-episode floor & contact friction multiplier
    mass_scale: [0.85, 1.15]     # per-episode per-link mass & inertia multiplier
    action_delay_steps: 2        # 0..N control-step FIFO servo latency (20 ms/step at 50 Hz)
    imu_noise_std: 0.02          # Gaussian noise on gravity_local and ang_vel_local
    push_interval_steps: 100     # apply a random horizontal root velocity push every N steps
    push_vel_std: 0.15           # std (m/s) of XY root velocity perturbations
  ```

---

## Project Structure

```text
ItWalks/
├── docs/
│   ├── PAPER.md             # Technical report: reward design, ST3215-HS co-design, 24-part CAD & real hardware
│   ├── PAPER_SIMPLE.md      # Beginner-friendly walkthrough of PAPER.md & sim-to-real hardware results
│   └── figures/             # Hop-cycle keyframe sequences & ST3215-HS torque-speed envelope plots
├── objects/                 # Community-extensible URDF & MJCF object library
│   ├── 3d_printer/          # MJCF (3-axis gantry)
│   ├── office_chair/        # MJCF (5 passive casters + lift/swivel/recline)
│   ├── filing_cabinet/      # URDF + object.yaml (3 sliding drawers)
│   ├── laptop/              # URDF + object.yaml (1 screen hinge)
│   ├── desk_lamp/           # Balanced Z-stance URDF + object.yaml + 4-phase 1 Hz Pixar hop reward.py & TUNING.md
│   ├── desk_lamp_st3215/    # 0.735 kg ST3215-HS (12V) real-build hopping desk lamp URDF, STEP parts, curriculum reward.py & BUILD.md
│   ├── real_desk_lamp/      # 0.721 kg (721.1 g) measured Fusion 360 25-part STL CAD desk lamp (+50 g front ballast, OK ×3)
│   ├── real_desk_lamp_dr/   # Experimental domain-randomized variant of real_desk_lamp (shares ../real_desk_lamp/model.urdf)
│   └── stapler/             # URDF + object.yaml (1 top hinge)
├── src/itwalks/
│   ├── ppo.py               # Single-file CleanRL-style PyTorch PPO
│   ├── env.py               # Gymnasium `ItWalksEnv`
│   ├── rewards.py           # Default & per-object `reward.py` loader
│   ├── scene_builder.py     # MuJoCo MjSpec solo & multi-lane race compiler
│   ├── urdf_loader.py       # URDF -> MuJoCo MjSpec loader + importer
│   ├── urdf_inspect.py      # Pre-flight CAD URDF mass, STL density, infill, CoM & IMU audit
│   ├── collision_audit.py   # Exact non-convex STL self-collision & minimum clearance audit
│   ├── blob_generator.py    # Seeded procedural `random_blob_<N>` generator
│   ├── race.py              # Multi-object race runner & leaderboard
│   ├── bench.py             # Headless multi-seed benchmark, servo telemetry & stability audit
│   ├── servo.py             # Servo presets, torque/speed feasibility audit & envelope plots
│   ├── render.py            # Offscreen MP4 renderer, overlays & viewer
│   ├── export.py            # Dependency-free C99 / JSON / Python policy exporter
│   ├── step_export.py       # Analytic-primitive URDF -> CAD STEP exporter (optional `cad` extra)
│   ├── registry.py          # Auto-discovery for objects/
│   └── cli.py               # `itwalks` CLI
└── tests/                   # Physics, URDF, race, and PPO smoke tests
```

---

## Hacking the RL Algorithm

Everything PPO does is in [`src/itwalks/ppo.py`](src/itwalks/ppo.py):
- `ActorCritic` — 2-layer Tanh MLP with orthogonal init and learnable `log_std`
- `RunningMeanStd` — online observation normalization (saved inside each `.pt` checkpoint)
- `train_ppo()` — rollout collection, GAE advantage calculation, clipped surrogate + value loss, linear LR annealing

### Reward Function

The default reward lives in [`src/itwalks/rewards.py`](src/itwalks/rewards.py) (`default_reward`) and is called on every step of `ItWalksEnv`:

```python
upright_reward = ctx.spec.upright_reward_weight * float(ctx.upright)
ctrl_cost = ctx.spec.ctrl_cost_weight * float(np.sum(np.square(ctx.action)))
action_rate_cost = ctx.spec.action_rate_cost_weight * float(np.mean(np.square(ctx.action - ctx.prev_action)))
lateral_cost = ctx.spec.lateral_cost_weight * abs(float(ctx.pos[1]))
reward = float(ctx.forward_vel + upright_reward - ctrl_cost - action_rate_cost - lateral_cost)
```

- **`forward_vel`**: Center-of-mass speed moving forward along `+X` (m/s).
- **`upright_reward`**: Gentle uprightness bonus (`upright_reward_weight * upright`, default `0.10`) encouraging objects to stay or self-right upright without terminating if they tip over.
- **`ctrl_cost`**: Tiny squared-action penalty (default `ctrl_cost_weight: 0.001`).
- **`action_rate_cost`**: Smoothness penalty on `(action - prev_action)²` (default `action_rate_cost_weight: 0.08`) that suppresses 50 Hz bang-bang vibration so learned gaits transfer cleanly to physical servos.
- **`lateral_cost`**: Mild lane-keeping penalty on `|y|` (default `lateral_cost_weight: 0.05`).
- **No uprightness termination by default**: Objects are only terminated (`-5.0`) if physics becomes unstable—tipping, rolling, and flipping over are still fair game.

Global defaults live in [`src/itwalks/registry.py`](src/itwalks/registry.py), and any object can override `upright_reward_weight`, `ctrl_cost_weight`, `action_rate_cost_weight`, or `lateral_cost_weight` in its `object.yaml` (e.g. `objects/3d_printer/object.yaml`). CleanRL's running return-std reward scaling happens in [`src/itwalks/ppo.py`](src/itwalks/ppo.py) during rollouts.

#### Custom Per-Object Rewards (`reward.py`)

If an object needs a specialized reward or termination rule (for example, upright bipedal walking with smoothness penalties and fall termination), drop a `reward.py` file directly inside `objects/<name>/` defining `compute_reward(ctx)`:

```python
# objects/<name>/reward.py
import numpy as np
from itwalks.rewards import RewardContext

def compute_reward(ctx: RewardContext):
    fallen = bool(ctx.pos[2] < 0.34 or ctx.upright < 0.60)
    alive = 0.0 if fallen else 1.0
    action_rate = 0.025 * float(np.sum(np.square(ctx.action - ctx.prev_action)))
    reward = (
        2.5 * min(ctx.forward_vel, 0.8)
        + alive
        + 0.8 * max(0.0, ctx.upright)
        + 0.4 * max(0.0, ctx.heading_cos)
        - action_rate
    )
    return reward, fallen  # or just `reward`, or `(reward, fallen, extra_info_dict)`
```

- **Auto-discovered**: `ItWalksEnv` automatically loads `objects/<name>/reward.py` if present (or a custom filename via `reward: my_reward.py` in `object.yaml`); otherwise it uses `default_reward`. See [`objects/desk_lamp/reward.py`](objects/desk_lamp/reward.py) (and its step-by-step case study in [`objects/desk_lamp/TUNING.md`](objects/desk_lamp/TUNING.md)) or [`objects/desk_lamp_st3215/reward.py`](objects/desk_lamp_st3215/reward.py) for complete examples.
- **Available on `ctx` (`RewardContext`)**: `pos`, `prev_pos`, `forward_vel`, `lateral_vel`, `action`, `prev_action`, `upright`, `heading_cos`, `root_rot`, `joint_pos`, `joint_vel`, `step_count`, `dt`, `start_x`, `train_progress` (`0.0 → 1.0` during fresh PPO training, `1.0` during eval/bench/`--resume`), plus raw `model`, `data`, `obj_slice`, and `spec`.
- **Return formats**: `float` (reward only), `(reward, terminated)`, or `(reward, terminated, extra_info)`.
- **Optional custom initial state (`reset_state`)**: A `reward.py` module may also define `reset_state(model, data, obj_slice, np_random)` to customize episode resets (for example, spawning tipped over onto the floor in [`objects/real_desk_lamp/actions/get_up/reward.py`](objects/real_desk_lamp/actions/get_up/reward.py) to train ST3215-HS-compliant self-righting).

#### Multiple Named Actions per Object (`actions/<action>/`)

To train multiple distinct behaviors on the same physical model without duplicating its URDF/meshes, add an `actions/<action>/` subfolder inside `objects/<object>/`:

```text
objects/real_desk_lamp/
├── model.urdf
├── object.yaml              # shared model, actuators, spawn, obs_mode
├── reward.py                # optional default action (backwards compatible)
└── actions/
    ├── hop/
    │   ├── reward.py        # action-specific compute_reward(ctx)
    │   └── action.yaml      # optional overrides (caption, phase_clock_hz, default_steps, domain_randomization, ...)
    └── wave/
        └── reward.py
```

Pass `--action <name>` to train, evaluate, benchmark, render, audit collisions, or export each action independently (saved to `checkpoints/<object>/<action>/` and `exports/<object>/<action>/`):

```bash
uv run itwalks list
uv run itwalks train real_desk_lamp --action hop
uv run itwalks bench real_desk_lamp --action hop --servo st3215-hs
uv run itwalks render real_desk_lamp --action hop
uv run itwalks export real_desk_lamp --action hop
```

---

## Development & Tests

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).
