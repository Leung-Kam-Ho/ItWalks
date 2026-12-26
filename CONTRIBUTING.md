# Contributing to ItWalks

We love weird non-walking objects! Adding a new object to `objects/` takes just a few minutes.

## Adding a New URDF Object

1. **Import your URDF** using the CLI:
   ```bash
   uv run itwalks import-urdf ./my_object.urdf --name my_object
   ```
   This creates `objects/my_object/model.urdf` and `objects/my_object/object.yaml`.

2. **Audit mass, CoM, IMU orientation, and STL clearances**, then check the physics with a quick preview render:
   ```bash
   uv run itwalks inspect-urdf my_object
   uv run itwalks check-collision my_object --random --check-limits
   uv run itwalks render my_object --random --steps 150
   ```

3. **Tune `objects/my_object/object.yaml`**:
   - `spawn_z`: Spawn height so the object starts just above the floor (`z = 0`) without clipping into it.
   - `friction`: `[sliding, torsional, rolling]` (e.g., `[0.9, 0.02, 0.002]`).
   - `actuators`: Keep `forcerange` physically plausible for the object's mass so PPO discovers real emergent locomotion instead of launching into orbit!
   - `caption`: A short, funny one-liner describing how it moves.

4. **Test training, verify trained policy clearances, & run the test suite**:
   ```bash
   uv run itwalks train my_object --steps 100000 --envs 8
   uv run itwalks check-collision my_object   # auto-loads checkpoints/my_object/best.pt
   uv run pytest -v
   uv run ruff check src tests
   ```

## Design Rules for Objects

- **Realistic internal actuation only:** Objects must move solely via their own realistic hinges, drawers, sliders, or motors—no hidden thrusters or invisible wheels.
- **No external mesh dependencies when possible:** Primitive boxes, cylinders, capsules, and spheres keep the repo lightweight and fast to simulate.
- **Stable at `dt = 0.004`:** Make sure links have positive masses and reasonable inertia tensors so MuJoCo never produces `NaN`s under full actuator force.
