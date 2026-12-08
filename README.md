# ItWalks

**Making non-walking objects walk (weirdly)** using **MuJoCo**, **URDF / MJCF**, and **CleanRL-style single-file PPO**.

Every object spawns on a free-floating 6-DoF root joint and can **only actuate its own realistic hinges, drawers, and motors**. There is no "stay upright" termination—tipping over, hopping, flapping, drawer-slamming, and throwing yourself across the floor are all fair game.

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

### 4. Watch or Export a Video

```bash
# Export a 720p MP4 clip with title/caption overlay
uv run itwalks render laptop

# Watch live in the interactive 3D MuJoCo viewer
# (On macOS, MuJoCo's interactive GUI viewer requires `mjpython`)
uv run mjpython -m itwalks.cli eval laptop
# On Linux / Windows:
uv run itwalks eval laptop
```

Want to preview an object's physics before training? Pass `--random`:

```bash
uv run itwalks render office_chair --random
```

### 5. Run a Multi-Object Group Race

Once you've trained a few objects, race them side-by-side in one MuJoCo scene:

```bash
uv run itwalks race 3d_printer office_chair filing_cabinet laptop desk_lamp stapler random_blob_4
```

Add `--chaotic` to turn off lane collision isolation and let them crash into each other!
Add `--allow-untrained` to preview the full race arena before training every object.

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

And the reward function is 5 lines in [`src/itwalks/env.py`](src/itwalks/env.py) (`ItWalksEnv.step`)—easy to experiment with jumping height bonuses, target waypoints, or energy efficiency!

---

## Development & Tests

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src tests
```

## License

MIT — see [LICENSE](LICENSE).
