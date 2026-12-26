# Desk Lamp Tuning & Reward Shaping Notes

This document records the iterative RL reward-shaping and physics-tuning process used to train **`desk_lamp`** (`objects/desk_lamp/`) into a **smooth, repeatable, servo-safe, 1 Hz upright Pixar-style hopping lamp** using only `obs_mode: imu` (6-axis IMU + joint feedback + phase clock).

It is written as a practical research & education reference showing real failure modes, reward-hacking traps, geometry pitfalls, and sim-to-real servo-protection techniques in MuJoCo + CleanRL PPO.

---

## 1. Physical Model & Challenge

In [`model.urdf`](model.urdf), `desk_lamp` is a `2.62 kg` articulated architect lamp with **3 planar pitch hinges (`axis="0 1 0"`)** and a balanced Z-stance baked into `q = [0, 0, 0]`:

| Link | Mass | Role |
| :--- | :---: | :--- |
| `base_link` | `1.45 kg` | Sculpted bevelled disc + rubber foot ring (`r = 0.120 m`, `h = 0.028 m`, rest center `z ≈ 0.014 m`, `55%` bottom-heavy mass ratio) |
| `lower_arm` | `0.40 kg` | `0.28 m` twin-strut arm mounted at rear offset `x = -0.032 m`, swept back `-0.20 rad` (`lower_arm_hinge`, `[-1.1, 1.1]` rad) |
| `upper_arm` | `0.35 kg` | `0.23 m` twin-strut forward arm (`upper_arm_hinge`, `[-1.25, 0.78]` rad with realistic downward mechanical stop) |
| `shade_head` | `0.42 kg` | Coaxial 4-tier tapered Pixar cone shade + glowing bulb/camera (`shade_hinge`, `[-1.50, 0.85]` rad for dead-horizontal forward gaze while stopped) |

**Why this object is interesting for RL & robotics:**
1. **Underactuated 3D balance with 2D joints:** All 3 actuators pitch strictly in the XZ plane—there are **no roll or yaw actuators**. Any lateral roll error on landing grows open-loop over 2–3 hops unless hops stay flat and symmetric.
2. **Yaw-invariant hardware observations (`obs_mode: imu`):** The policy sees `[gravity_local(3), ang_vel_local(3), joint_pos(3), joint_vel(3), prev_action(3), phase_clock(4)]` (`obs_dim = 19`). It has no global X/Y position or compass yaw—so if it spins 180°, repeating the same gait walks backward.
3. **Real-hardware servo constraints:** Unconstrained PPO easily discovers violent `30 rad/s` joint snaps and full stall-torque slams (`24 N·m`) that would destroy real gears and 3D-printed arms.

---

## 2. Actuator & Physics Tuning (`object.yaml`)

Before shaping rewards, we stabilized the physics in [`object.yaml`](object.yaml) for MuJoCo's `implicitfast` integrator (`dt = 0.004 s`):

- **Explicit `kv` stability bound (`kv * dt / (I + armature) <= 0.25`):** Originally `shade_hinge` had `I = 0.0031 kg·m²`, `joint_armature = 0`, and explicit `kv = 1.8`, giving `kv * dt / I = 2.32 >> 0.25`. Adding reflected gearbox inertia (`joint_armature: 0.008`), implicit linear damping (`joint_damping: 0.5`), and capping `shade_hinge` explicit `kv: 0.5` puts all three joints safely inside `0.077–0.178 <= 0.25`.
- **Gentler, hardware-realistic servo limits:** Lowered gains/limits from `kp = 55/45/30`, `forcerange = ±24/20/14 N·m` to `kp = 40/32/18`, `forcerange = ±17/15/9 N·m`, plus `action_rate_cost_weight: 0.48` (vs default `0.08`) and mechanical downward stops (`upper_arm_hinge <= 0.78`, `shade_hinge <= 0.85`).
- **Cleaner initial settling:** Lowered `spawn_z` to `0.018` so the wider `0.120 m` circular base settles flat (`ncon = 3`) on episode reset without bouncing.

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

### Iteration 7 — 4-Phase Squash-and-Stretch Single-Arc Pixar Hop
- **Redesign in [`reward.py`](reward.py):** Structured each `1.0 s` cycle into four distinct animation & robotics phases with exact floor-contact inspection (`_inspect_floor_contacts()`):
  1. **`0.00–0.22 s` (Crouch / anticipation):** Strictly grounded (`base_in_contact`, `-2.6` early-takeoff penalty) while coiling smoothly from `Q_STAND` into a Pixar Z-crouch `Q_CROUCH`.
  2. **`0.22–0.54 s` (Single parabolic launch & flight):** Narrow `320 ms` window (too short to fit a second bounce) combining an upward takeoff velocity gradient (`base_vz` over the first `35%`), a broad linear parabolic clearance target, a core airborne forward-flight bonus, and air-gated forward base velocity (`base_vx`) plus gentle mid-air pitch leveling.
  3. **`0.54–0.68 s` (Cushioned landing):** Strongly penalizes secondary bounces while damping base linear/angular velocities and letting the arm flex naturally to absorb impact.
  4. **`0.68–1.00 s` (Alert Luxo Jr. settle):** Strictly grounded, flat (`upright = 1.000`), and calm in the classic alert desk-lamp stance (`Q_STAND`).
- **Key reward-shaping lessons from Iteration 7:**
  - **Use broad linear + quadratic posture rewards, not narrow Gaussians:** Early attempts with `exp(-1.8 * ||q - q_target||^2)` had vanishing gradients when `upper_arm` drifted to `-1.2 rad`, leaving the lamp stuck hyper-extended. Switching to `_pose_reward()` (`max(0, 1 - d / 2.2) - 0.30 * d²`) gave a strong restoring gradient across the full joint range.
  - **Keep hop-window shaping strictly positive for exploration:** Adding a negative grounded penalty *inside* the hop window caused PPO to play it safe and stall at `+0.67 m`; keeping hop terms strictly positive while placing grounded penalties in the crouch/landing/settle windows let PPO break through cleanly.
- **Result:** Eliminated double-bounces completely (`8` exact single arcs in `8 s`), reached `+2.36 m` in `8 s` (`+2.95 m` across `10/10` seeds), and cut `mean |action_delta|` to `0.047` (though full convergence took an `800k + 600k` resume pass and peak joint speed was still `10.67 rad/s`).

### Iteration 8 — Balanced Z-Stance URDF Geometry, Mechanical Stops & Landing Follow-Through
- **Physical model upgrade in [`model.urdf`](model.urdf) & [`object.yaml`](object.yaml):**
  - **Bottom-heavy mass balance (`2.62 kg` total vs `2.88 kg`):** An early `1.15 kg` base / `0.50 kg` head prototype became top-heavy (upper body > base), causing mid-air arm swings to whip the lighter base past `63°`. Rebalancing to a **`1.45 kg` weighted base (`55%`)** with a wider **`0.120 m`** footprint and nimbler `0.40 / 0.35 / 0.42 kg` upper links gave both gyroscopic mid-air stability and lighter, more buoyant hops at lower servo limits (`kp = 40/32/18`, `forcerange = ±17/15/9 N·m`).
  - **Rear-offset shoulder & baked Z-stance (`q = 0`):** Mounted `lower_arm_hinge` at `x = -0.032 m` with `rpy="0 -0.20 0"` (compensated `+0.20 rad` at the elbow), centering the resting CoM (`+0.034 m`) right over the base with low static holding torque.
  - **Sculpted pure-primitive visuals:** Added a dark non-slip rubber foot pad, bevelled stepped yellow base, twin parallel architect-lamp struts with joint barrels, and a coaxial 4-tier tapered Pixar cone lampshade with warm bulb.
  - **Realistic downward mechanical stops (`upper_arm_hinge <= 0.78`, `shade_hinge <= 0.85`):** Prevented PPO from discovering a mid-air reward hack where folding `upper_arm` to `+1.08 rad` pushed `base_z` up briefly before stabbing the shade into the floor.
- **Expressive follow-through & exploration stability in [`reward.py`](reward.py):**
  - Added a gentle cushioned landing follow-through pose (`Q_LAND = [-0.14, 0.22, -0.45]`) during `[0.54, 0.68)` so the elbow softly absorbs touchdown before rising back into the alert stand (`Q_STAND = [0.00, 0.00, -1.05]`).
  - Added a **forward bulb/camera scan reward** (`1.60 * max(0, bulb_fwd_cos) - 0.40 * |bulb_dir[2]|`, where `bulb_dir = shade_rot @ [sin(0.45), 0, -cos(0.45)]`) exclusively during the stopped/waiting settle window `[0.68, 1.00)` (with `shade_hinge` upward limit widened to `-1.50 rad`). While hopping and crouching, the head remains free to swing naturally and watch the floor; while waiting, it perks up to stare straight forward along `+X` (`bulb_fwd_cos = 0.995`, mean elevation `-2.8°`)—ideal if the bulb houses a camera or forward sensor.
  - Bounded `joint_vel_sq` penalties (`min(joint_vel_sq, 20/40)`) and raised `alive_reward` to `0.85` so early noisy exploration never explodes negative during settle—converging cleanly in a **single 1M-step run** with no `--resume` needed.
- **Result:** Expressive, silky-smooth, organic Pixar hopping—looks straight forward while stopped (`elev = -2.8°`, `bulb_fwd_cos = 0.995`, `|base_vx| = 0.0007 m/s`, `upright = 1.000`), nods down to aim during crouch, launches `+14.0 cm` into clean `0.30 s` single arcs (`0.26–0.56 s`), lands dead flat (`min upright = 0.916`, `mean = 0.992`), and perks right back up to scan ahead—covering **`+2.57 m`** in `8 s` (**`+9.74 m`** in `30 s` / `1,500` frames with zero drift) and **`10/10` seeds at `+3.23 m`** (`range +3.22–3.24 m`).

### Iteration 9 (Final) — Extended High-Arc Single-Hop Stride & Curriculum Polish
- **Reward unlock in [`reward.py`](reward.py) (zero URDF/YAML edits):**
  - **Extended 4-phase 1.0 Hz schedule:** Widened the single-arc hop window to `[0.19, 0.595)` (`405 ms`) with crisp crouch `[0.00, 0.19)`, cushion landing `[0.595, 0.715)`, and alert settle `[0.715, 1.00)`.
  - **High-arc lift & stride shaping:** Raised `TARGET_HOP_CLEARANCE = 0.290 m` and `TARGET_HOP_VEL = 1.95 m/s`, added a dense monotonic `lift_grad` (`6.80`), higher-cap upward `takeoff_bonus` (`2.80`, cap `3.0 m/s`), extended airborne core flight `[0.12, 0.90]`, and stronger air-gated `vel_reward` (`6.8`, gentler `-0.5` overspeed).
  - **Smooth progress curriculum (`curr = clip((train_progress - 0.15) / 0.25, 0, 1)`, always `1.0` at eval):** Progressively tightens strict grounded non-hop penalties, takeoff `rim_scrape_cost` (`base_in_contact` when `clearance > 0.04 m`), upright/pitch poise barriers, action-spike (`> 0.60`) and joint-speed (`> 11.5 rad/s`) barriers, plus stronger settle `gaze_forward_bonus` (`2.60`) and `stand_pose_bonus` (`1.55`).
- **Result:** Trained from scratch in a single 1.5M-step run (`--steps 1500000 --envs 8 --eval-interval 40 --eval-seeds 5`), `desk_lamp` more than doubles its forward stride and boosts lift by `+67%` while keeping exact single-arc 1 Hz Pixar poise—covering **`+5.66 m`** in `8 s` (`10/10` seeds, range `+5.64–5.69 m`; **`+21.81 m`** in `30 s` / `1,500` frames), **`+7.13 m`** in `10 s` (500 steps), **`+23.4 cm`** airborne lift (`base_z max 0.248 m`), `39.8%` airtime, **`8` exact single arcs in `8 s`** (`0` double-bounces, `0` non-base contacts), and calm forward-gaze settle (`|base_vx| = 0.001 m/s`, `upright = 1.000`, `bulb_fwd_cos = 0.988`, `-6.0°` elevation).

---

## 4. Final Reward Function Algorithm (`reward.py`)

The final reward in [`objects/desk_lamp/reward.py`](reward.py) runs every control step (`dt = 0.02 s`, `50 Hz`) and combines a **4-phase 1.0 Hz gait schedule**, **exact MuJoCo contact checks**, **world-frame bulb/camera gaze tracking**, and **always-on servo protection**.

### 4.1 State Signals & Termination

At each step, the reward computes:
- **Exact floor contacts (`_inspect_floor_contacts`):** Scans `data.contact[:data.ncon]` against geom `"floor"` to compute `base_in_contact`, `non_base_contact` (any link other than `base_link`), and `base_in_air = (not base_in_contact) and (not non_base_contact)`.
- **Pitch-independent attitude:**
  - `upright = R[2, 2]`
  - `roll_sin = |R[2, 1]|` (lateral roll, `0` for pure XZ hopping)
  - `pitch_sin = |R[2, 0]|` (mid-air forward/back pitch)
  - `yaw_cos = R[0, 0] / ||R[:2, 0]||` (horizontal heading independent of hop pitch)
- **Base height & linear velocity:** `clearance = max(0, base_z - 0.014)` and world-frame base velocity `(base_vx, base_vz) = data.qvel[root_qvel_adr + {0, 2}]`.
- **Bulb / camera optical axis:** `bulb_dir = R_shade @ [sin(0.45), 0, -cos(0.45)]`, with `bulb_fwd_cos = bulb_dir[0]` (`+1.0` when facing dead-horizontal `+X`).
- **Non-vanishing posture helper (`_pose_reward`):**
  ```text
  d_w^2 = sum(w * (q - q_target)^2),   w = [0.55, 1.00, 0.75]
  pose_reward(q, q_target, scale) = scale * (max(0, 1 - sqrt(d_w^2) / 2.2) - 0.30 * d_w^2)
  ```
  Reference poses (relative to the balanced Z-stance `q = [0, 0, 0]` baked into `model.urdf`):
  - `Q_STAND  = [ 0.00,  0.00, -1.05]` *(alert stand, bulb facing forward along `+X`)*
  - `Q_CROUCH = [-0.24,  0.60, -0.28]` *(grounded Z-crouch looking toward the floor)*
  - `Q_LAND   = [-0.14,  0.22, -0.45]` *(soft knee-bend landing follow-through)*
- **Hard termination (`fallen`):**
  ```text
  fallen = non_base_contact OR (upright < 0.45) OR (roll_sin > 0.45) OR (yaw_cos < 0.30)
  ```

### 4.2 Four-Phase 1.0 Hz Schedule (`phase = t mod 1.0`)

With smooth curriculum factor `curr = clip((train_progress - 0.15) / 0.25, 0, 1)` (`1.0` at eval/bench):

| Phase (`s`) | Window | Goal | Key Reward Terms |
| :--- | :---: | :--- | :--- |
| **1. Crouch** | `[0.00, 0.19)` | Stay planted flat while coiling into Z-crouch | `pose_reward(q, lerp(Q_STAND, Q_CROUCH, u), 1.25)` + grounded `+1.00` (else `-(4.0 + 8.0*curr)` airborne) + `0.85 * upright` − pitch/slide cost (`(2.5 + 1.5*curr)*(pitch_sin - 0.08)+`, `0.75*|base_vx| + (0.65 + 0.65*curr)*max(0, base_vz)`) |
| **2. Hop & Flight** | `[0.19, 0.595)` | Single `405 ms` high-arc parabolic leap (`+29 cm` target, `1.95 m/s` cap) | Takeoff push `2.80 * clip(base_vz, 0, 3.0)` (`u < 0.30`) + linear parabola track `2.30 * max(0, 1 - |clearance - 0.29*4u(1-u)| / 0.21)` + monotonic `lift_grad = 6.80 * min(clearance/0.29, 1)` + core airborne bonus `+2.10` (`u ∈ [0.12, 0.90]`, `base_in_air`, `clearance > 3.0 cm`, `base_vx > 0.30`) + air-gated speed `6.8 * min(base_vx, 1.95) * (0.15 + 0.85 * air_gate) - 0.5 * overspeed` − takeoff `rim_scrape_cost` − smooth mid-air pitch barrier |
| **3. Cushion Land** | `[0.595, 0.715)` | Touch down flat, kill secondary bounce, flex softly | Grounded `+1.40` (else `-(3.5 + 5.5*curr)` airborne) + `1.25 * upright` + `pose_reward(q, Q_LAND, 0.65)` − absorb damping (`0.75*|base_vx| + 0.70*max(0, base_vz) + 0.40*|pitch_rate| + 0.45*|roll_rate| + 0.45*|yaw_rate|`) |
| **4. Settle & Scan** | `[0.715, 1.00)` | Stop dead flat and aim bulb/camera forward (`+X`) | Grounded `+1.15` (else `-(3.5 + 6.5*curr)` airborne) + `1.35 * upright` + `pose_reward(q, Q_STAND, 1.55)` + **forward gaze** `2.60 * max(0, bulb_fwd_cos) - 0.80 * |bulb_dir[2]|` − stillness cost (`0.80*|base_vx| + 0.35*|fwd_vel| + 0.45*(|roll|+|pitch|+|yaw|_rate) + 0.14*min(mean(dq^2), 20) + 0.95*mean(da^2)`) |

### 4.3 Total Step Reward (Stability + Servo Protection)

```text
alive_reward     = -(12.0 + 6.0 * curr) if fallen else 1.00
upright_barrier  = curr * (26.0 * max(0, 0.86 - upright) + 90.0 * max(0, 0.82 - upright)^2)
stability_reward = alive_reward + 0.50 * max(0, upright) - upright_barrier + 0.25 * max(0, yaw_cos)
                   - (1.50 * roll_sin + 0.22 * |roll_rate| + 0.25 * |yaw_rate|
                      + 0.20 * |y| + 0.25 * |lateral_vel|)

servo_cost       = 0.001 * sum(action^2)
                   + 0.48 * mean((action - prev_action)^2) + action_spike_cost(|da| > 0.60)
                   + 0.015 * min(mean(joint_vel^2), 50.0) + speed_barrier(|dq| > 11.5)
                   + 0.0035 * mean(actuator_torque^2)

reward           = phase_reward + stability_reward - servo_cost
```

---

## 5. Quantitative Summary

| Metric (400-step / 8 s eval) | Iter 3: Eager Sprint | Iter 6: Upright Hop-Settle | Iter 7: 4-Phase (Old URDF) | Iter 8: Upgraded URDF + Forward Scan | **Final (Iter 9): High-Arc Stride + Curriculum** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gait style** | Frantic continuous | 1 Hz (odd/even double-hop) | 1 Hz squash-stretch single-arc | 1 Hz bionic squash-stretch + forward-gaze settle | **1 Hz high-arc squash-stretch + forward-gaze settle** |
| **Airborne arcs in 8 s** | continuous | 17 (1 even, 2 odd) | 8 exact single arcs (`0` bounces) | 8 exact single arcs (`0.26–0.56 s`, `0` bounces) | **8 exact single arcs** (`0.20–0.62 s`, `0` bounces) |
| **400-step distance (8 s)** | `+4.05 m` | `+1.42 m` (`+0.18 m` / hop) | `+2.36 m` (`+0.295 m` / hop) | `+2.57 m` (`+2.59 m` 10-seed) | **`+5.66 m`** (`+0.71 m` / hop; 10-seed mean) |
| **10-seed 500-step survival** | `9/10` (`+5.49 m`) | `10/10` (`+1.75 m`) | `10/10` (`+2.95 m`) | `10/10` (`+3.23 m`, range `+3.22–3.24 m`) | **`10/10`** (`+7.13 m`; 30 s `+21.81 m`) |
| **Mean / min `upright`** | `0.694 / 0.330` | `0.985 / 0.883` | `0.991 / 0.902` | `0.992 / 0.916` (settle: `1.000`) | **`0.967 / 0.667`** (settle: **`1.000`**) |
| **Settle bulb/camera gaze** | — | tilted skyward | tilted downward (`~-60°`) | `-2.8°` dead forward (`bulb_fwd_cos = 0.995`) | **`-6.0°` forward** (`bulb_fwd_cos = 0.988`) |
| **Max `base_z` (lift above rest)** | — | `0.115 m` (`+9.7 cm`) | `0.147 m` (`+13.0 cm`) | `0.154 m` (`+14.0 cm` airborne lift) | **`0.248 m`** (`+23.4 cm` airborne lift) |
| **Min `shade_z` (non-base contact)** | touches floor | `0.318 m` (`0` contacts) | `0.164 m` (`0` contacts) | `0.141 m` (`0` non-base contacts) | **`0.134 m`** (**0** non-base contacts) |
| **Max / mean `\|joint_vel\|`** | `30.04 / 5.91 rad/s` | `10.86 / 1.36 rad/s` | `10.67 / 1.50 rad/s` | `10.28 / 1.69 rad/s` (settle: `0.50`) | **`14.58 / 2.68 rad/s`** (settle: **`0.89`**) |
| **Max / RMS actuator torque** | `24.00 / 5.99 N·m` | `18.00 / 3.41 N·m` | `17.75 / 3.37 N·m` | `17.00 / 3.57 N·m` (`3.79` max joint) | **`17.00 / 4.21 N·m`** (`[5.28, 4.77, 1.61]` per joint) |
| **Max / mean `\|action_delta\|`** | `1.58 / 0.324` | `0.81 / 0.064` | `0.74 / 0.047` | `1.08 / 0.060` (5.4× smoother vs Iter 3) | **`1.03 / 0.105`** (3.1× smoother vs Iter 3) |
| **Hop vs settle `\|base_vx\|`** | continuous | `0.303` vs `0.080 m/s` | `0.869` vs `0.001 m/s` | `0.928` vs `0.0007 m/s` | **`1.613` vs `0.001 m/s`** |

---

## 6. Key Takeaways for Tuning Your Own Objects

1. **Always inspect both video and servo telemetry.** High reward or distance often hides reward hacks (inchworming), odd/even double-hop stutters, or hardware-destroying control (`30 rad/s`, stall spikes).
2. **Align periodic gaits with the observable `phase_clock`—and watch out for sub-harmonics.** Because `compute_object_observation()` includes `1.0 Hz` and `2.5 Hz` sin/cos phase clocks (`lcm = 2.0 s`), the `2.5 Hz` component flips sign between even and odd seconds. Keeping the hop window tight (`320 ms`) with strict grounded crouch/landing windows prevents odd/even double-hop splitting.
3. **Separate roll, pitch, and yaw cleanly.** Use horizontal XY heading (`root_rot[:2, 0]`) instead of `root_rot[0, 0]` when the robot pitches dynamically, and penalize `|root_rot[2, 1]|` (`|gravity_local[1]|`) to suppress lateral roll wobble without fighting forward pitch.
4. **Use exact contact checks instead of fragile height thresholds.** Body origins often sit at joints rather than geom surfaces; checking `data.contact[:data.ncon]` prevents unintended ground contacts cleanly.
5. **Prefer broad, non-vanishing pose terms over narrow Gaussians.** Steep `exp(-k * ||q - q*||^2)` posture rewards vanish far from the target; combining a broad linear cone with a mild quadratic penalty provides clean gradients across the full joint range.
6. **Respect MuJoCo's `implicitfast` stability bound.** Pair realistic `joint_armature` and implicit `joint_damping` with bounded explicit `kv` (`kv * dt / (I + armature) <= 0.25`) so exploration never triggers `QACC` explosions.

---

## 7. Reproduce or Experiment

```bash
# Train with desk_lamp's tuned model.urdf + object.yaml + reward.py (1.5M steps, single run)
uv run itwalks train desk_lamp --steps 1500000 --envs 8 --eval-interval 40 --eval-seeds 5

# Watch live in interactive 3D MuJoCo viewer
uv run itwalks eval desk_lamp

# Render an 8-second (400-step) or 30-second (1500-step) MP4 video
uv run itwalks render desk_lamp
uv run itwalks render desk_lamp --steps 1500

# Export MCU-ready C99 / Python / PyTorch deployment bundle
uv run itwalks export desk_lamp --out exports/desk_lamp
```
