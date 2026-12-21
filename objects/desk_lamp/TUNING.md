# Desk Lamp Tuning & Reward Shaping Notes

This document records the iterative RL reward-shaping and physics-tuning process used to train **`desk_lamp`** (`objects/desk_lamp/`) into a **smooth, repeatable, servo-safe, 1 Hz upright Pixar-style hopping lamp** using only `obs_mode: imu` (6-axis IMU + joint feedback + phase clock).

It is written as a practical research & education reference showing real failure modes, reward-hacking traps, geometry pitfalls, and sim-to-real servo-protection techniques in MuJoCo + CleanRL PPO.

---

## 1. Physical Model & Challenge

In [`model.urdf`](model.urdf), `desk_lamp` is a `2.88 kg` articulated lamp with **3 planar pitch hinges (`axis="0 1 0"`)**:

| Link | Mass | Role |
| :--- | :---: | :--- |
| `base_link` | `1.60 kg` | Flat circular disc (`r = 0.11 m`, `h = 0.032 m`, rest center `z ≈ 0.017 m`) |
| `lower_arm` | `0.45 kg` | `0.28 m` vertical strut (`lower_arm_hinge`, `[-1.1, 1.1]` rad) |
| `upper_arm` | `0.38 kg` | `0.24 m` forward strut (`upper_arm_hinge`, `[-1.4, 1.4]` rad) |
| `shade_head` | `0.45 kg` | Cylindrical shade + bulb (`r = 0.075 m`, `l = 0.11 m`, `shade_hinge`, `[-1.4, 1.4]` rad) |

**Why this object is interesting for RL & robotics:**
1. **Underactuated 3D balance with 2D joints:** All 3 actuators pitch strictly in the XZ plane—there are **no roll or yaw actuators**. Any lateral roll error on landing grows open-loop over 2–3 hops unless hops stay flat and symmetric.
2. **Yaw-invariant hardware observations (`obs_mode: imu`):** The policy sees `[gravity_local(3), ang_vel_local(3), joint_pos(3), joint_vel(3), prev_action(3), phase_clock(4)]` (`obs_dim = 19`). It has no global X/Y position or compass yaw—so if it spins 180°, repeating the same gait walks backward.
3. **Real-hardware servo constraints:** Unconstrained PPO easily discovers violent `30 rad/s` joint snaps and full stall-torque slams (`24 N·m`) that would destroy real gears and 3D-printed arms.

---

## 2. Actuator & Physics Tuning (`object.yaml`)

Before shaping rewards, we stabilized the physics in [`object.yaml`](object.yaml) for MuJoCo's `implicitfast` integrator (`dt = 0.004 s`):

- **Explicit `kv` stability bound (`kv * dt / (I + armature) <= 0.25`):** Originally `shade_hinge` had `I = 0.0031 kg·m²`, `joint_armature = 0`, and explicit `kv = 1.8`, giving `kv * dt / I = 2.32 >> 0.25`. Adding reflected gearbox inertia (`joint_armature: 0.008`), implicit linear damping (`joint_damping: 0.5`), and capping `shade_hinge` explicit `kv: 0.5` puts all three joints safely inside `0.06–0.18 <= 0.25`.
- **Gentler, hardware-realistic servo limits:** Lowered gains/limits from `kp = 55/45/30`, `forcerange = ±24/20/14 N·m` to `kp = 42/34/20`, `forcerange = ±18/16/10 N·m`, plus `action_rate_cost_weight: 0.45` (vs default `0.08`).
- **Cleaner initial settling:** Lowered `spawn_z` from `0.05` to `0.026` so the circular base settles cleanly without bouncing on episode reset.

---

## 3. Iteration Log: Failure Modes & Lessons Learned

### Baseline — `default_reward` (no upright term)
- **Result:** `+2.49m` render, mean training `~1.45m`.
- **What happened:** Without upright shaping, PPO tipped the lamp forward onto its base and shade to scoot like an arch. Because both contacts were curved rims, it barrel-rolled sideways after ~3 s, flipped upside down onto its elbow, spun ~180°, and walked backward.

### Iteration 1 — Adding global `upright_reward_weight` (`0.25` → `0.10`)
- **Result:** `0.25` → `+0.75m` (self-righted after falling, but too timid to hop); `0.10` → `+3.26m` (clean airborne hops early, then drifted/leaned sideways after 2–3 hops).
- **Lesson:** A global upright reward helps self-righting, but without roll/yaw penalties and tip-over termination, small landing errors still accumulate on 2D pitch-only joints.

### Iteration 2 — Custom `reward.py` with upright/heading termination (Geometry Bug!)
- **Result:** `+2.51m` in 3.3 s (`166/400` frames, ~`0.76 m/s`), then terminated early.
- **Root cause:** We initially checked `ctx.heading_cos < 0.25`. Because `ctx.heading_cos = root_rot[0, 0] = cos(yaw) * cos(pitch)`, pitching up `55°` during a clean forward hop caused `cos(yaw) * cos(pitch)` to drop below `0.25` even with minimal roll (`|roll_sin| = 0.069`).
- **Fix:** Compute pitch-independent horizontal heading from the XY projection of the forward axis:
  ```python
  fwd_xy = ctx.root_rot[:2, 0]
  yaw_cos = float(fwd_xy[0] / np.linalg.norm(fwd_xy))
  ```
  And isolate lateral roll directly via `roll_sin = abs(float(ctx.root_rot[2, 1]))` (`= |gravity_local[1]|`), which stays `0` during pure XZ hopping pitch and grows only when tipping sideways.

### Iteration 3 — Eager Sprint (`yaw_cos` + `roll_sin` penalties, uncapped speed)
- **Result:** Huge distance jump — **`+4.05m`** in 400 frames; **`+5.49m`** mean across 10 seeds (max `+6.41m`, `yaw_cos = 1.000`, `roll_sin = 0.000`).
- **Why we rejected it:** Measuring hardware telemetry revealed it was brutal on real servos:
  - `max |joint_vel| = 30.04 rad/s` (`mean = 5.91 rad/s`)
  - `max |torque| = 24.00 N·m` (pegged at stall limit, `RMS = 5.99 N·m`)
  - `max |action_delta| = 1.58` (`mean = 0.324`, near full `-1 ↔ +1` slams in 20 ms)
- **Lesson:** Uncapped `forward_vel` reward always drives PPO toward violent, non-stop full-torque sprinting. Always measure `|qvel|`, `RMS torque`, and `|action_delta|`—not just distance.

### Iteration 4 — 1 Hz Periodic Hop-and-Settle + Servo Protection (Reward Hacking!)
- **Design:** Aligned reward phases with the **observable 1.0 Hz `phase_clock`** already present in `obs` (`sin(2πt), cos(2πt)`):
  - `0.00–0.45 s` (**hop window**): capped forward speed reward (`TARGET_HOP_VEL`), penalizing overspeed.
  - `0.45–0.60 s` (**landing buffer**): soft touchdown transition.
  - `0.60–0.95 s` (**settle window**): reward flat upright stillness (`|fwd_vel|`, `|roll/pitch/yaw_rate|`, `||joint_vel||²`, `||action_delta||² → 0`).
  - Always-on `action_rate_cost`, `joint_vel_cost`, and `torque_cost`.
- **Result:** Slashed hardware stress by ~5× (`mean |qvel| = 1.06 rad/s`, `RMS torque = 2.44 N·m`, `mean |act_delta| = 0.063`, `10/10` seeds `+2.08m`, clockwork `+0.21m/s`).
- **Reward hack caught by watching the video:** With `MIN_UPRIGHT = 0.45` and no shade-contact ban, the lamp rested on *both* its base and its yellow shade (`upright ≈ 0.61`) and **scooted like an inchworm** instead of hopping upright on its base!

### Iteration 5 — Body-Origin Height Heuristic (`MIN_SHADE_Z`) Pitfalls
We tried banning worming via `shade_z = data.xpos[shade_bid, 2]`:
- `MIN_SHADE_Z = 0.14 m` produced genuine upright airborne Pixar hops (`base_z = 0.17 m`, `mean upright = 0.984`), but terminated early during a wind-up crouch (`shade_z = 0.128 m`).
- Lowering to `MIN_SHADE_Z = 0.105 m` exposed a subtle URDF geometry trap: `shade_head`'s body origin sits at the hinge joint, while its collision cylinder extends ~`12.5 cm` below the origin—so at `shade_z = 0.125 m`, the shade rim could *still* touch the floor and worm!
- Separately, an overly strong `hop_lift_bonus = 1.4` encouraged `16 cm` jumps that pitched back `52°` mid-air and tripped `MIN_UPRIGHT = 0.65`.

### Iteration 6 — Exact Contact Constraint + Gentle 1 Hz Pixar Hop
- **Fix in [`reward.py`](reward.py):** Replaced fragile height thresholds with MuJoCo's exact contact list (`_has_non_base_floor_contact()`): **any contact between the arena floor and a link other than `base_link` terminates the episode**.
- Combined with a gentler lift target (`2–5 cm` base clearance, `hop_lift_bonus = 0.70`), `MIN_UPRIGHT = 0.45` (so mid-air pitch never falsely terminates), strong upright settle rewards (`flat_bonus = 1.4 * upright`, `tall_bonus`, `grounded_bonus`, `stillness_cost`), and `default_steps: 600000`.
- **Result:** Pure upright hopping (`+1.42 m` in 8 s, `10/10` survival, `0` non-base contacts), but frame-by-frame analysis exposed two remaining motion flaws:
  1. **Odd/even double-hop stutter (17 airborne arcs in 8 s):** Because `compute_object_observation()` carries both `1.0 Hz` and `2.5 Hz` clocks (`lcm(1.0 s, 0.4 s) = 2.0 s`), the `2.5 Hz` component flips sign between even and odd seconds. With a wide `0.45 s` flat hop window (`[0.00, 0.45)`) and a `0.05 s` ungrounded gap (`[0.95, 1.00)`), PPO learned a single hop on even seconds and two choppy mini-hops on odd seconds.
  2. **Stiff flagpole posture (`upper_arm ≈ -1.1 rad`, `shade_z = 0.505 m`):** Rewarding only `shade_z` kept the upper arm hyper-extended upward staring at the ceiling, with no squash-and-stretch crouch anticipation or cushioned landing absorption.

### Iteration 7 (Final) — 4-Phase Squash-and-Stretch Single-Arc Pixar Hop
- **Redesign in [`reward.py`](reward.py):** Structured each `1.0 s` cycle into four distinct animation & robotics phases with exact floor-contact inspection (`_inspect_floor_contacts()`):
  1. **`0.00–0.22 s` (Crouch / anticipation):** Strictly grounded (`base_in_contact`, `-2.6` early-takeoff penalty) while coiling smoothly from `Q_STAND = [-0.22, +0.20, 0.00]` into a Pixar Z-crouch `Q_CROUCH = [-0.38, +0.78, -0.25]`.
  2. **`0.22–0.54 s` (Single parabolic launch & flight):** Narrow `320 ms` window (too short to fit a second bounce) combining an upward takeoff velocity gradient (`base_vz` over the first `35%`), a broad linear parabolic clearance target peaking at `+13 cm` (`base_z ≈ 0.147 m`), a core airborne forward-flight bonus, and air-gated forward base velocity (`base_vx` capped at `0.95 m/s`) plus gentle mid-air pitch leveling.
  3. **`0.54–0.68 s` (Cushioned landing):** Strongly penalizes secondary bounces (`-2.6`) while damping base linear/angular velocities and letting the arm flex naturally to absorb impact.
  4. **`0.68–1.00 s` (Alert Luxo Jr. settle):** Strictly grounded, flat (`upright = 1.000`), and calm in the classic alert desk-lamp stance (`Q_STAND`).
- **Key reward-shaping lessons from Iteration 7:**
  - **Use broad linear + quadratic posture rewards, not narrow Gaussians:** Early attempts with `exp(-1.8 * ||q - q_target||^2)` had vanishing gradients when `upper_arm` drifted to `-1.2 rad`, leaving the lamp stuck hyper-extended. Switching to `_pose_reward()` (`max(0, 1 - d / 2.2) - 0.30 * d²`) gave a strong restoring gradient across the full joint range.
  - **Keep hop-window shaping strictly positive for exploration:** Adding a negative grounded penalty *inside* the hop window caused PPO to play it safe and stall at `+0.67 m`; keeping hop terms strictly positive while placing grounded penalties in the crouch/landing/settle windows let PPO break through cleanly by ~300k steps.
  - **Keep the flight window tight (`320 ms`) and train `1,000,000` steps (`default_steps: 1000000`):** Widening the window to `340 ms` let odd seconds split into two mini-hops; keeping `[0.22, 0.54)` with sufficient training steps locked both even and odd seconds onto **exactly 8 clean single arcs in 8 s**, landing on the dot at `phase = 0.56` with `+0.295 m` per hop.
- **Result:** Clockwork, expressive Pixar Luxo Jr. hopping—crouches into a Z-coil, launches cleanly `+13 cm` into the air, levels out mid-flight, sticks the landing dead flat with zero bounce, settles in an alert head-forward stance (`|base_vx| = 0.001 m/s`, `upright = 1.000`), and repeats identically across **10/10 seeds** (`+2.95 m` in 10 s, range `+2.94–2.96 m`) with **even lower peak joint velocity, peak torque, and action delta** than Iteration 6.

---

## 4. Quantitative Summary

| Metric (400-step render, seed 0) | Iter 3: Eager Sprint | Iter 4: Worm Hop-Settle | Iter 6: Upright Hop-Settle | **Final (Iter 7): 4-Phase Pixar Hop** |
| :--- | :---: | :---: | :---: | :---: |
| **Gait style** | Frantic continuous | Calm 2-point inchworm | 1 Hz upright (odd/even double-hop) | **Clockwork 1 Hz squash-stretch single-arc hop** |
| **Airborne arcs in 8 s** | continuous | 0 (ground scoot) | 17 (1 on even, 2 on odd) | **8 exact single arcs** (`0` bounces) |
| **400-step distance (8 s)** | `+4.05 m` | `+1.71 m` | `+1.42 m` (`+0.18 m` / hop) | **`+2.36 m`** (`+0.295 m` / hop) |
| **10-seed 500-step survival** | `9/10` (`+5.49 m`) | `10/10` (`+2.08 m`) | `10/10` (`+1.75 m`) | **`10/10`** (`+2.95 m`, range `+2.94–2.96 m`) |
| **Mean / min `upright`** | `0.694 / 0.330` | `0.619 / 0.460` | `0.985 / 0.883` | **`0.991 / 0.902`** (settle: **`1.000`**) |
| **Max `base_z` (rest `0.017 m`)** | — | — | `0.115 m` (`+9.7 cm` lift) | **`0.147 m`** (`+13.0 cm` airborne lift) |
| **Min `shade_z` (non-base contact)** | touches floor | touches floor | `0.318 m` (`0` contacts) | **`0.164 m`** (**0** non-base contacts) |
| **Max / mean `\|joint_vel\|`** | `30.04 / 5.91 rad/s` | `9.02 / 1.06 rad/s` | `10.86 / 1.36 rad/s` | **`10.67 / 1.50 rad/s`** (settle: `0.50`) |
| **Max / RMS actuator torque** | `24.00 / 5.99 N·m` | `16.00 / 2.44 N·m` | `18.00 / 3.41 N·m` | **`17.75 / 3.37 N·m`** (below stall limit) |
| **Max / mean `\|action_delta\|`** | `1.58 / 0.324` | `0.69 / 0.063` | `0.81 / 0.064` | **`0.74 / 0.047`** (6.9× smoother) |
| **Hop vs settle `\|base_vx\|`** | continuous | `0.483` vs `0.047 m/s` | `0.303` vs `0.080 m/s` | **`0.869` vs `0.001 m/s`** |

---

## 5. Key Takeaways for Tuning Your Own Objects

1. **Always inspect both video and servo telemetry.** High reward or distance often hides reward hacks (inchworming), odd/even double-hop stutters, or hardware-destroying control (`30 rad/s`, stall spikes).
2. **Align periodic gaits with the observable `phase_clock`—and watch out for sub-harmonics.** Because `compute_object_observation()` includes `1.0 Hz` and `2.5 Hz` sin/cos phase clocks (`lcm = 2.0 s`), the `2.5 Hz` component flips sign between even and odd seconds. Keeping the hop window tight (`320 ms`) with strict grounded crouch/landing windows prevents odd/even double-hop splitting.
3. **Separate roll, pitch, and yaw cleanly.** Use horizontal XY heading (`root_rot[:2, 0]`) instead of `root_rot[0, 0]` when the robot pitches dynamically, and penalize `|root_rot[2, 1]|` (`|gravity_local[1]|`) to suppress lateral roll wobble without fighting forward pitch.
4. **Use exact contact checks instead of fragile height thresholds.** Body origins often sit at joints rather than geom surfaces; checking `data.contact[:data.ncon]` prevents unintended ground contacts cleanly.
5. **Prefer broad, non-vanishing pose terms over narrow Gaussians.** Steep `exp(-k * ||q - q*||^2)` posture rewards vanish far from the target; combining a broad linear cone with a mild quadratic penalty provides clean gradients across the full joint range.
6. **Respect MuJoCo's `implicitfast` stability bound.** Pair realistic `joint_armature` and implicit `joint_damping` with bounded explicit `kv` (`kv * dt / (I + armature) <= 0.25`) so exploration never triggers `QACC` explosions.

---

## 6. Reproduce or Experiment

```bash
# Train with desk_lamp's tuned object.yaml + reward.py (1M steps; add --envs 16 on multi-core CPUs)
uv run itwalks train desk_lamp --envs 16

# Optional fine-tune pass to further polish odd/even 1 Hz symmetry
uv run itwalks train desk_lamp --resume --steps 600000 --envs 16 --lr 1.5e-4

# Watch live in interactive 3D MuJoCo viewer
uv run itwalks eval desk_lamp

# Render an 8-second (400-step) MP4 video
uv run itwalks render desk_lamp

# Export MCU-ready C99 / Python / PyTorch deployment bundle
uv run itwalks export desk_lamp --out exports/desk_lamp
```
