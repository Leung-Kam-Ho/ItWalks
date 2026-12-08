# ItWalks

**Making non-walking objects walk (weirdly)** using **MuJoCo**, **URDF / MJCF**, and **CleanRL-style single-file PPO**.

Every object spawns on a free-floating 6-DoF root joint and can **only actuate its own realistic hinges, drawers, and motors**. There is no "stay upright" termination—tipping over, hopping, flapping, drawer-slamming, and throwing yourself across the floor are all fair game.

![ItWalks Multi-Object Race Arena](assets/race.png)

| 3D Printer (Trained) | Laptop (Trained) | Office Chair |
| :---: | :---: | :---: |
| ![3D Printer](assets/3d_printer.png) | ![Laptop](assets/laptop.png) | ![Office Chair](assets/office_chair.png) |

---

## Highlights

- **Beginner-friendly CleanRL PPO** — The entire RL algorithm lives in one readable PyTorch file ([`src/itwalks/ppo.py`](src/itwalks/ppo.py)): no black-box RL wrappers, no external tracking APIs or accounts required.
- **URDF + MJCF Hybrid Object Library** — Drop in any standard `.urdf` with a tiny `object.yaml`, or author native MuJoCo `.xml` models.
- **Built-in Cast of Everyday Objects + Procedural Blobs:**
  - `3d_printer` — shakes its X, Y, and Z axes until it hops
  - `office_chair` — pumps its gas lift, swivel, and backrest to roll on passive casters... then throws itself over
  - `filing_cabinet` — slams 3 sliding drawers in and out to scoot forward
  - `laptop` — flaps its hinged display like a clam
  - `desk_lamp` — hops like a miniature studio mascot
  - `stapler` — tries its best with one hinge (often flips over and gives up)
  - `random_blob_<seed>` — seeded procedural generator for infinite articulated shapes (`random_blob_4`, `random_blob_42`, ...)
- **Multi-Object Group Race Mode** — Pit trained policies side-by-side in a single MuJoCo arena (`MjSpec`), complete with live distance standings, chase camera, and optional `--chaotic` inter-object collisions.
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

**Before training** — preview an object's joints, contacts, and physics with `--random` (drives every hinge/drawer with smooth sine waves):

```bash
# Live interactive 3D MuJoCo viewer (orbit, zoom, Space to pause, Ctrl+right-click to drag)
# Works directly on macOS (auto-launches via mjpython), Linux, and Windows:
uv run itwalks eval office_chair --random

# Or export a quick MP4 preview without opening a GUI window:
uv run itwalks render office_chair --random --steps 200
```

**During training** — `itwalks train` runs headless across parallel CPU workers for speed (~4,000+ steps/sec) and continuously saves `checkpoints/<object>/best.pt` whenever mean distance improves. You can peek at the latest best policy live in a **second terminal** at any time without stopping training:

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

---

## CLI Reference

Run `uv run itwalks --help` or `uv run itwalks <command> --help` at any time.

### `itwalks list`
List all registered objects, their format (`urdf` / `mjcf`), training status, and captions.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory where trained checkpoints are stored |

### `itwalks train <object_name>`
Train a single object (or any procedural `random_blob_<seed>`) using CleanRL-style PPO.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--steps INT` | object's `default_steps` | Total environment timesteps to train (e.g. `200000`, `1000000`) |
| `--envs INT` | `8` | Number of parallel MuJoCo environments (`min=1`) |
| `--rollout-steps INT` | `256` | Rollout steps collected per environment before each PPO update (`min=16`) |
| `--lr FLOAT` | `3e-4` | Initial Adam learning rate (linearly annealed to `0` over the run) |
| `--gamma FLOAT` | `0.99` | Discount factor for future rewards (try `0.995` for longer multi-step rocking) |
| `--ent-coef FLOAT` | `0.001` | Entropy bonus coefficient for exploration (higher = wilder exploration) |
| `--hidden-dim INT` | `128` | Hidden layer width for the 2-layer Tanh actor & critic MLPs |
| `--seed INT` | `42` | Random seed for NumPy, PyTorch, and environments |
| `--device TEXT` | `cpu` | PyTorch device: `cpu`, `mps`, or `cuda` (`cpu` is typically fastest for small MLPs) |
| `--checkpoint-dir TEXT` | `checkpoints` | Directory where `best.pt` and `latest.pt` are saved |
| `--resume` | `False` | Continue fine-tuning from the existing `best.pt` / `latest.pt` checkpoint instead of starting fresh |

**Training tips to push performance further:**
- **Keep PPO updates frequent when scaling `--envs`**: `batch_size = envs × rollout_steps`. If you double `--envs` to `16`, pair it with `--rollout-steps 128` and increase `--steps` (e.g. `1000000`) so the policy gets plenty of gradient updates before LR annealing finishes.
- **Continue training with `--resume`**:
  ```bash
  uv run itwalks train laptop --steps 1000000 --envs 16 --rollout-steps 128 --resume
  ```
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

### `itwalks render <object_name>`
Render an offscreen MP4 video of a single object walking with optional caption overlays.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--out PATH` | `renders/<object>.mp4` | Output MP4 file path |
| `--checkpoint PATH` | auto (`best.pt`) | Explicit path to a `.pt` checkpoint file |
| `--checkpoint-dir PATH` | `checkpoints` | Root directory used to auto-locate `<object>/best.pt` |
| `--steps INT` | `400` | Duration in control steps (`50` steps = `1` second at `50` fps) |
| `--width INT` | `1280` | Video width in pixels |
| `--height INT` | `720` | Video height in pixels |
| `--title TEXT` | `None` | Optional top title banner text |
| `--caption TEXT` | object's caption | Optional custom bottom caption (`\n` supported for two lines) |
| `--no-overlay` | `False` | Disable all text banners, badges, and captions (raw MuJoCo video) |
| `--random` | `False` | Render a physics preview with sinusoidal motions (no checkpoint required) |
| `--stochastic` | `False` | Sample actions from the policy's learned distribution instead of deterministic mean |
| `--seed INT` | `0` | Environment reset seed |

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
| `--title TEXT` | `"Making non-walking objects walk (weirdly)"` | Top banner title text |
| `--subtitle TEXT` | `"Trained with reinforcement learning.\nEach object can only use its own hinges, drawers and motors."` | Bottom caption text |
| `--no-overlay` | `False` | Disable title banner, bottom caption, and top-right standings HUD |
| `--allow-untrained` | `False` | Preview objects that don't have checkpoints yet using sinusoidal test motions |
| `--stochastic` | `False` | Sample actions from each policy's learned distribution instead of deterministic mean |

### `itwalks generate-blob`
Generate a deterministic procedural articulated creature (`random_blob_<seed>`).

| Option | Default | Description |
| :--- | :--- | :--- |
| `--seed INT` | `4` | Deterministic seed (creates `random_blob_<seed>`) |
| `--save / --no-save` | `--save` | Save `model.xml` + `object.yaml` into `objects/random_blob_<seed>/` |

### `itwalks import-urdf <urdf_path>`
Import any standard `.urdf` file into `objects/<name>/` with an auto-generated `object.yaml`.

| Option | Default | Description |
| :--- | :--- | :--- |
| `--name, -n TEXT` | *(required)* | Folder & object name to create under `objects/` |

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ITWALKS_OBJECTS_DIR` | `./objects` | Override the directory scanned for custom/built-in object folders |

---

## Add Your Own Object (URDF)

Have a `.urdf` of a toaster, door, chair, or robot arm? Import it in one command:

```bash
uv run itwalks import-urdf ./path/to/toaster.urdf --name toaster
uv run itwalks train toaster
```

`import-urdf` copies your URDF into `objects/toaster/model.urdf` and auto-generates `objects/toaster/object.yaml` with PD actuators for every revolute and prismatic joint. See [CONTRIBUTING.md](CONTRIBUTING.md) for tips on tuning masses, friction, and joint limits.

---

## Project Structure

```text
ItWalks/
├── objects/                 # Community-extensible URDF & MJCF object library
│   ├── 3d_printer/          # MJCF (3-axis gantry)
│   ├── office_chair/        # MJCF (5 passive casters + lift/swivel/recline)
│   ├── filing_cabinet/      # URDF + object.yaml (3 sliding drawers)
│   ├── laptop/              # URDF + object.yaml (1 screen hinge)
│   ├── desk_lamp/           # URDF + object.yaml (3 arm/shade hinges)
│   └── stapler/             # URDF + object.yaml (1 top hinge)
├── src/itwalks/
│   ├── ppo.py               # Single-file CleanRL-style PyTorch PPO
│   ├── env.py               # Gymnasium `ItWalksEnv`
│   ├── scene_builder.py     # MuJoCo MjSpec solo & multi-lane race compiler
│   ├── urdf_loader.py       # URDF -> MuJoCo MjSpec loader + importer
│   ├── blob_generator.py    # Seeded procedural `random_blob_<N>` generator
│   ├── race.py              # Multi-object race runner & leaderboard
│   ├── render.py            # Offscreen MP4 renderer, overlays & viewer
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

Defined in [`src/itwalks/env.py`](src/itwalks/env.py) (`ItWalksEnv.step`):

```python
forward_vel = (curr_x - self.prev_x) / self.dt
ctrl_cost = self.spec_obj.ctrl_cost_weight * float(np.sum(np.square(action)))
lateral_cost = self.spec_obj.lateral_cost_weight * abs(curr_y)
reward = float(forward_vel - ctrl_cost - lateral_cost)
```

- **`forward_vel`**: Speed moving forward along `+X` (m/s).
- **`ctrl_cost`**: Tiny squared-action penalty (default `ctrl_cost_weight: 0.001`).
- **`lateral_cost`**: Mild lane-keeping penalty on `|y|` (default `lateral_cost_weight: 0.05`).
- **No uprightness termination**: Objects are only terminated (`-5.0`) if physics explodes to `NaN`—tipping, rolling, and flipping over are encouraged.

Global defaults live in [`src/itwalks/registry.py`](src/itwalks/registry.py), and any object can override `ctrl_cost_weight` or `lateral_cost_weight` in its `object.yaml` (e.g. `objects/3d_printer/object.yaml`). CleanRL's running return-std reward scaling happens in [`src/itwalks/ppo.py`](src/itwalks/ppo.py) during rollouts.

---

## Development & Tests

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).
