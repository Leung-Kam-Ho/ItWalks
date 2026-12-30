# Teaching a Real Desk Lamp to Hop, Nod, and Get Back Up Like Pixar's *Luxo Jr.* (Beginner's Guide)

**A plain-English walkthrough of [`PAPER.md`](PAPER.md) for university students and reinforcement-learning (RL) beginners.**  
**Project:** `ItWalks` ([`objects/desk_lamp_st3215`](../objects/desk_lamp_st3215), [`objects/real_desk_lamp`](../objects/real_desk_lamp), & [`objects/real_desk_lamp_dr`](../objects/real_desk_lamp_dr)) · **Tools:** MuJoCo, CleanRL PPO, Fusion 360, Feetech ST3215-HS (12 V)

> [!NOTE]
> Looking for every full formal equation, exact constant, and complete hardware table? Read the full technical report in [`PAPER.md`](PAPER.md). This guide explains **how every reward function is built from scratch** and walks through the whole sim-to-real pipeline using intuition, analogies, and verified numbers from the exact same code and checkpoints.

---

## TL;DR — What Did We Build?

We taught a real, 3D-printed **0.671 kg (671.1 g) desk lamp** powered by **three inexpensive hobby servo motors** to perform an entire suite of Pixar-style character skills using **Reinforcement Learning (PPO)**—and then deployed it onto the physical robot for **hands-free airborne hopping on a real desk**:

1. **Co-designed primitive lamp (`desk_lamp_st3215`, 0.735 kg):** Learns a buoyant **launch-then-tuck** 1.0 Hz forward hop with **10/10 survival**, **+2.41 m in 8 seconds** (~30.2 cm per hop), **+10.9 cm peak jump height**, **0.0% torque saturation**, and **0.0% motor overload**.
2. **Real 24-part 3D-printed Fusion 360 CAD robot (`real_desk_lamp`, 671.1 g):** Calibrated on a precision scale to all 15 physical parts (`3× 62.1 g` ST3215-HS servos + aluminum horns, `186.5 g` 3S LiPo + ESP32-S3 controller, `16.0 g` 4 mm anti-slip pad, `11.2 g` H30 IMU, `12.7 g` / `11.7 g` twin 8 mm carbon-fiber tubes, stiffer 3D-printed brackets with brass inserts, `52.9 g` shade, and `7.7 g` bulb), audited with `itwalks inspect-urdf` and exact STL triangle–triangle `itwalks check-collision`.
3. **Four hardware-feasible skills on the exact same `671.1 g` robot (`10/10` survival, `0.0%` saturation, `0` STL collisions):**
   - **Forward hop (`default`, 1.0 Hz):** **`PASS — OK ×3`**, **`+2.54 m` / 10 s**, **`+11.0 cm` peak jump height**, cool **`0.52 / 0.48 / 0.09 N·m`** RMS, **`+130 mm`** minimum shade-rim clearance above the desk, and smooth non-launch motion (`|action_delta| = 0.042`).
   - **Backward hop (`hop_back`, 1.2 Hz):** **`PASS — OK ×3`**, clean single-arc backward hops (**`-1.08 m` / 10 s**, **`24.8%` airtime**, **`0.981` forward gaze**, **`1.75 mm`** STL clearance)—plus a fun physics lesson on why the rear battery makes backward jumping harder than forward jumping!
   - **360° Self-righting (`get_up`):** Spawns across left/right side-falls, forward nose-dives, back-falls, `180°` upside-down tumbles, and upright holds, standing itself up across **`77.8%`** of 360° fall orientations with ultra-cool **`0.17 / 0.36 / 0.08 N·m`** RMS (`0.0%` saturation, `0` STL collisions).
   - **Idle-centered double-nod (`nod`, 0.5 Hz):** **`PASS — OK ×3`**, centered directly on `idle_pose` (`4.07°` max startup step, down from `30.5°`), planting its base rock-solid (`upright = 1.000`, `1.2 cm` drift) while delivering a smooth Pixar "yes!" double-nod (`ENV_MAX = 0.44 / 0.59 / 0.30`).
4. **Real physical hardware hop & standalone deployment bundle:** Exported via `itwalks export --bundle` to [`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle) (`uv run playground`, live ST3215-HS + H30 USB-Serial IMU + mobile touch UI), where solving a sneaky **"double-droop"** bug (`target` vs. `sim_pos` command stream) unlocked **hands-free airborne hopping on the real desk**!

Best of all, the lamp's expressive Pixar-style **pre-jump crouch and level gaze** were *not* hand-animated—they **emerged naturally** from real motor physics and thermal limits!

---

## Quick Glossary (RL & Robotics Terms Used Here)

| Term | Plain-English Meaning |
| :--- | :--- |
| **RL (Reinforcement Learning)** | Learning by trial and error: an agent tries actions in a simulator, receives a numerical **reward** score after every step, and updates its neural network to earn higher total reward over time. |
| **Policy ($\pi$)** | The robot's "brain"—here, a tiny 2-layer neural network (64 neurons per layer, ~20 KB) that reads 19 sensor numbers and outputs 3 motor target angles 50 times per second. |
| **PPO (Proximal Policy Optimization)** | A reliable RL algorithm that improves the policy in small, safe steps so training doesn't blow up. Everything lives in one readable file: [`src/itwalks/ppo.py`](../src/itwalks/ppo.py). |
| **Observation ($\mathbf{o}_t$)** | The list of sensor numbers fed into the neural network at step $t$. |
| **Reward Shaping** | Designing the step-by-step score function (`reward.py`) so that maximizing points produces the behavior we actually want (clean hopping, nodding, or standing up instead of cheating). |
| **Curriculum Learning** | Starting easy and gradually turning up constraint strictness during training—like learning to ride a bike with training wheels before taking them off. |
| **Domain Randomization (DR)** | Randomly shaking mass, friction, sensor noise, and motor lag during training so the policy learns to survive imperfect real-world hardware. |
| **Sim-to-Real** | Making sure a policy trained in a physics simulator (MuJoCo) will work on real physical hardware without breaking motors, colliding parts, or relying on cheat sensors. |
| **IMU (Inertial Measurement Unit)** | A tiny chip (like in your phone) measuring which way gravity points and how fast the robot is rotating. |
| **Stall Torque & RMS Torque** | **Stall torque** is the maximum twisting force a motor can deliver briefly. **RMS (Root-Mean-Square) torque** is the *average heating load* over time—exceeding it overheats the motor. |

---

## 1. The Problem: Why Is Hopping So Hard for a Real Lamp?

A desk lamp has **no legs, no wheels, and no ankles**. Its heavy round base *is* its foot, and it only has **three hinges** (shoulder, elbow, wrist) that all bend forward and backward in a single vertical plane:

```text
          [shade_head]  <-- wrist hinge (q2)
             /
       [upper_arm]      <-- elbow hinge (q1)
           /
     [lower_arm]        <-- shoulder hinge (q0)
         |
   [=== base_link ===]  <-- heavy 392–450 g electronics base (58–61% of total weight!)
```

Three physical constraints make this a tough RL problem:

1. **Underactuated & no side-to-side control:** The three hinges only pitch forward/backward (around the world `+Y` axis). There are **zero motors** to correct sideways tipping (roll) or turning (yaw). If the lamp lands crooked, it tips over.
2. **Real-world sensors only (no "GPS"):** Every skill uses `obs_mode: imu`—just **19 numbers** read at **50 Hz** (every 20 ms, with MuJoCo simulating physics at 4 ms substeps):
   - **Gravity vector in the IMU's frame (3 numbers):** Tells the lamp which way is down (tilt & roll), with no compass.
   - **Gyroscope angular velocity (3 numbers):** How fast the base is rolling, pitching, or spinning.
   - **Joint angles $\mathbf{q}$ (3 numbers) & joint speeds $\dot{\mathbf{q}}$ (3 numbers):** Read directly from the 3 servo encoders.
   - **Previous action $\mathbf{a}_{t-1}$ (3 numbers):** Helps the network move smoothly instead of jittering.
   - **Phase clock (4 numbers):** $\sin$ and $\cos$ waves at $(f_1, f_2)$—a built-in musical metronome (`[1.0, 2.0]` Hz for forward hop and get-up; `[1.2, 2.4]` Hz for backward hop; `[0.5, 1.0]` Hz for nod) so the lamp knows *when* to crouch, jump, land, and rest.

> [!TIP]
> **Why always pick $f_2 = 2 f_1$ (like `[1.0, 2.0]` or `[1.2, 2.4]` Hz) instead of `[1.0, 2.5]` Hz?**  
> A 2.5 Hz wave flips sign after 1 second, so the combined clock only repeats every **2 seconds**—causing odd and even hops to look different! Using $f_2 = 2 f_1$ makes the entire metronome repeat cleanly every single hop cycle.

3. **Real hobby servo limits (Feetech ST3215-HS at 12 V):** A ~\$20 serial-bus servo is *not* an infinitely strong video-game motor. Every joint must obey **four physical laws** simultaneously:
   - **Max torque (strength limit):** $|\tau| \le 1.96\text{ N}\cdot\text{m}$ *(clamped in sim to $\pm 1.85\text{ N}\cdot\text{m}$ on shoulder/elbow and $\pm 1.40\text{ N}\cdot\text{m}$ on the wrist)*.
   - **Max speed (no-load limit):** $|\dot{q}| \le 106\text{ RPM} \approx 11.10\text{ rad/s}$.
   - **DC motor speed–torque trade-off (back-EMF triangle):** As a DC motor spins faster, its available torque drops linearly:
     $$u_i(t) = \frac{|\tau_i(t)|}{1.96} + \frac{|\dot{q}_i(t)|}{11.10} \le 1.0$$
     Think of $u_i(t)$ as a "motor stress meter": `0.0` is idle, `1.0` is the absolute physical limit, and anything above `1.0` is physically impossible (**OVERLOAD**).
   - **Thermal heating limit (30% continuous duty):** Over an entire episode, every joint's RMS torque must stay at or below **30% of stall torque**:
     $$\tau_{i,\text{rms}} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} \tau_i(t)^2} \le 0.588\text{ N}\cdot\text{m}$$
     Exceeding this overheats the real servo (**THERMAL WARN**).

---

## 2. Physics Before AI: Designing a Body That *Can* Jump

A classic beginner mistake in robotics RL is throwing PPO at a bad mechanical design and hoping the AI will "figure it out." If physics says a body cannot jump inside motor limits, no RL algorithm can save it.

### How Does a Legless Lamp Lift Off the Desk?

When the lamp whips its lighter upper body (mass $m_u$) upward at speed $v_{u,z}$ and decelerates it against the joints, upward momentum transfers to the whole robot (base mass $m_b$ + upper mass $m_u$):

$$
v_{\text{cm},z} = \frac{m_u}{m_b + m_u} v_{u,z}, \qquad h_{\text{jump}} \approx \frac{v_{\text{cm},z}^2}{2g}
$$

This creates a **Goldilocks trade-off**:
- **Upper body too light ($m_u \ll m_b$):** Even at max servo speed (`11.10 rad/s`), it can't carry enough momentum to lift the heavy base.
- **Head too heavy ($m_{\text{shade}} \ge 135\text{ g}$):** Simply holding the arm and head up against gravity burns **~81% (~0.48 N·m)** of the elbow's `0.588 N·m` thermal budget while standing still—leaving no energy to jump!

### Three Surprising Hardware Lessons From a 20-Design Sweep

1. **Put the heavy battery at the back of the base:** The arm and shade stick forward (`+X`), pulling the balance point forward. Placing the 166 g 3S LiPo near the rear of the base ($x \approx -55\text{ to }-60\text{ mm}$) centers the whole lamp's balance point (`x = -0.3 mm` on `real_desk_lamp`). At a 450 g base, this single change **doubled forward jumping distance** while *lowering* shoulder motor heat!
2. **Keep the elbow motor at the elbow (don't move it into the base):** Moving the 55 g elbow servo into the base via a belt actually **worsened** thermal RMS (`0.681` vs. `0.532 N·m`)! Because the lower arm leans slightly backward (`-11.5°`), the elbow servo sits behind the shoulder hinge and acts as a **free counterweight** balancing the forward shade.
3. **The real bolted-hardware sweet spot is ~0.67–0.74 kg:** Accounting for real aluminum horns, stiffer 3D-printed clamps, brass inserts, 8 mm carbon tubes, H30 IMU, and 3S LiPo/ESP32-S3 gives our **0.735 kg** primitive lamp, our initial **0.701 kg** Fusion 360 CAD estimate, and our final scale-measured **0.671 kg (671.1 g)** physical hardware build—all staying safely under the `0.588 N·m` continuous thermal limit on all three joints.

---

## 3. How a Reward Function Is Built (The 6-Block Recipe)

One of the hardest skills in RL is knowing **how to build a reward function from scratch** without guessing blindly. If you just reward a desk lamp for "moving forward (`+vx`)", PPO immediately finds a **reward hack**: it face-plants the yellow shade onto the desk and scoots forward like an inchworm!

Every reward function in `ItWalks` is assembled from the same **6 modular building blocks**:

$$
\text{Total Reward} = \underbrace{\text{1. Task Goal}}_{\text{hop / nod / get up}} + \underbrace{\text{2. Stay Alive}}_{\text{survival vs fall}} + \underbrace{\text{3. Balance and Gaze}}_{\text{upright + head camera}} - \underbrace{\text{4. Smoothness}}_{\text{anti-jitter / roll}} - \underbrace{\text{5. Real Motor Limits}}_{\text{torque, speed, heat}} - \underbrace{\text{6. Don't Self-Collide}}_{\text{3D mesh gap}}
$$

Here is **how each block works and why it's needed**:

### Block 1 — Exact Contact Rules & Attitude (Block Cheating First)
Instead of guessing whether the shade touched the desk using its height, we read MuJoCo's exact contact list every step. Only the base (and the parts rigidly bolted to it, like the silicone pad and battery) may touch the floor. If **any other part** hits the floor—or if the lamp tilts past `63°`, rolls sideways past `27°`, or twists off course past `72°`—the episode ends (`fallen = True`). Measuring uprightness ($R_{2,2}$), roll ($|R_{2,1}|$), and horizontal heading ($\cos\psi$) independently ensures clean nose-up takeoff pitch never gets mistaken for "turning off course."

### Block 2 — Broad Posture Guides (Avoid Flat Zero-Gradient Traps)
Many tutorials use a Gaussian bell curve $\exp(-\beta \Vert \mathbf{q} - \mathbf{q}^* \Vert^2)$ to reward matching a pose. The catch: when the arm starts far from the target, the bell curve is nearly flat (gradient $\approx 0$), giving PPO no clue which way to move! For hopping, `_pose_reward()` uses a **wide linear cone plus a gentle quadratic bowl** so the robot always feels a smooth pull toward good poses across its full joint range—while staying shallow enough that physics and motor limits can bend the exact motion.

### Block 3 — The 4-Beat Hopping Objective (Launch-Then-Tuck!)
Using the 1.0 Hz clock phase $\phi = t \bmod 1.0$, `real_desk_lamp`'s forward hop splits every second into four clear beats:

```mermaid
flowchart LR
    P1["1. Crouch & Aim<br/>0.00 – 0.17 s<br/>Stay flat, coil down"] --> P2["2. Launch & Flight<br/>0.17 – 0.60 s<br/>Stretch up, then tuck at apex!"]
    P2 --> P3["3. Cushion Land<br/>0.60 – 0.72 s<br/>Touch down flat, no bounce"]
    P3 --> P4["4. Settle & Scan<br/>0.72 – 1.00 s<br/>Pause calmly + look ahead"]
    P4 --> P1
```

| Phase | Time Window (`real_desk_lamp`) | What Gets Rewarded (and How Strongly) | Why It Matters |
| :--- | :---: | :--- | :--- |
| **1. Crouch & Aim** | `0.00–0.17 s` | Stay flat on floor (`+0.90` vs `-3.40` early liftoff), bend `Q_STAND -> Q_CROUCH` (`1.40`), don't slide (`-0.70|vx|`) | Builds anticipation without premature shuffling |
| **2. Launch & Flight** | `0.17–0.60 s` | Upward takeoff boost (`12.5 * vz`), parabolic arc tracking (`2.0`), two-tier lift height (`35` + extra `+38` above `12 cm`!), airborne bonus (`+3.8`), air-gated forward speed (`13.0 * vx`), **stretch to `Q_HOP` then mid-air tuck to `Q_TUCK`** | Stretching launches the lamp up; tucking `q0, q1` positive near the top pulls the arm down relative to the base—**lifting the heavy base +4.5 cm higher** and setting up a flat landing! |
| **3. Cushion Land** | `0.60–0.72 s` | Flat ground contact (`+1.25` vs `-2.20` double-bounce), upright bonus (`1.15`), velocity & spin damping | Absorbs landing impact cleanly with zero rebound |
| **4. Settle & Scan** | `0.72–1.00 s` | Grounded stillness, stand pose (`1.40`), **world-frame forward gaze** (`+3.20 * dx - 1.60|dz|`), strong action-rate damping | Gives calm Pixar personality—and cools the motors down! |

> [!TIP]
> **Crucial RL Design Rule — Don't punish "still on the ground" inside Phase 2!**  
> Phases 1, 3, and 4 penalize leaving the ground, while Phase 2 *only gives positive rewards* for lifting off and flying. Putting a big negative grounded penalty inside Phase 2 scares PPO into risk-averse standing still; keeping flight rewards positive encourages bold exploration into the air.

### Block 4 — World-Frame Head Gaze (Camera Stabilization)
We rotate the bulb's pointing direction into world coordinates ($\hat{\mathbf{d}}_{\text{world}} = \mathbf{R}_{\text{shade}}\hat{\mathbf{d}}_{\text{local}}$) and reward pointing straight ahead ($\hat{d}_x$) with minimal vertical tilt ($-|\hat{d}_z|$). Applying this across **all four phases** (`+2.60` during Phases 1–3, `+3.20` in Phase 4) turns the shade into a gimbal-like stabilized head camera (`bulb_fwd_cos = 0.971`, `-4.0°` settle pitch)—which you can inspect directly from the bulb's perspective with `itwalks render --pov cone_shade_1` ([`assets/real_desk_lamp_pov.gif`](../assets/real_desk_lamp_pov.gif))!

### Blocks 5 & 6 — Real Motor Limits, Shade-Rim Desk Clearance & Self-Collision Guard
Even a great behavioral reward fails if it breaks real motors, taps the desk with the yellow shade rim on landing, or bangs 3D-printed brackets together. Section 4 explains how we shape motor limits without breaking PPO exploration. On the real hardware build we also add:
- **Analytical shade-rim floor clearance (`>= 145 mm`) & landing forward-lean guard (`q0 <= 0.18`):** Early real-world tests tapped the desk with the yellow cone rim on landing; penalizing low rim clearance in both world and base frames keeps the rim `>= +130 mm` above the desk on every hop.
- **Phase-aware non-launch smoothing:** Tighter speed and action-rate smoothing during crouch, landing, and settle makes non-explosive parts of the motion silky smooth on real servos (`|action_delta| = 0.042`) without hurting jump height.
- **Self-collision guard (`q[1] <= 0.64–0.68 rad`):** Keeps the elbow mount clear of the upper tube bracket (`0` exact STL collisions).

---

## 4. The Constrained-RL Trap — And 3 Ways to Enforce Motor Limits

Suppose you want PPO to learn hopping *from scratch* while obeying the strict ST3215-HS limit ($u_i \le 1.0$). At step 0, PPO explores with large random Gaussian noise ($\sigma_0 \approx 0.61$), immediately spiking motor stress to $u_i \in [1.5, 2.2]$! That causes **five classic constrained-RL traps**:

1. **The Suicide Trap (huge motor penalty from step 0):** Getting `-50` to `-100` per step makes flopping over (`-18` once, episode ends!) *better* than staying alive.
2. **The Statue Trap (huge motor penalty + huge fall penalty):** Now PPO won't fall—instead, it stands completely frozen forever so it never risks a motor penalty.
3. **The 2-Frame Cheating Trap (permanently capped penalty):** If you cap the motor penalty at `-15` forever, PPO happily cheats for 2 launch frames (`-30`) to earn `+150` of flight reward afterward!
4. **The Clipped-Torque Zero-Gradient Trap:** When MuJoCo clips torque at `±1.85 N·m`, a penalty only on clamped torque can't tell the difference between `1.9 N·m` and `5.0 N·m` of desired torque! Adding a penalty on **unclipped PD demand** $|k_p(q_{\text{des}} - q) - k_v\dot{q}|$ gives PPO a smooth downhill path back inside limits.
5. **The Frame-0 Midpoint Spike:** Joints spawn at `[0, 0, 0]`, whereas a neutral `action = [0, 0, 0]` maps to asymmetric `ctrlrange` midpoints `[0.0, -0.235, -0.50]`—causing a sudden `-0.50 rad` wrist snap on tick 0 (`10.3 rad/s`, `u = 1.34`) unless guarded on ticks 0–3!

### The Solution: Smooth 3-Stage Curriculum (`ctx.train_progress`)

During fresh training, `ppo.py` sends a progress slider $\alpha \in [0, 1]$ (`0.0` at start $\to$ `1.0` at end) into `reward.py`, while **evaluation and benchmarks always lock $\alpha = 1.0$** so `best.pt` is strictly judged against the real hardware rules!

```mermaid
flowchart LR
    S1["Stage 1: Discovery<br/>α = 0.00 – 0.14<br/>Tiny motor penalty (≤ 2.2), mild fall (-18)<br/>➜ PPO discovers bold 11–13 cm jumps"] --> S2["Stage 2: Log-Capped Projection<br/>α = 0.14 – 0.34<br/>Log-tail wall (knee=28) + phase thermal ramp<br/>Fall penalty ramps -18 ➜ -100<br/>➜ Squeezes jumps inside limits without crashing"]
    S2 --> S3["Stage 3: Uncapped Polish<br/>α = 0.44 – 1.00 (final 56% of run)<br/>Full uncapped wall + full thermal sum<br/>Learning rate still > 55%<br/>➜ Eliminates every last violation (0.0%)"]
```

Two clever tricks make this extra effective:
- **Phase-aware margins:** Predictable push-off allows up to `0.945` stress (`0.65 N·m` thermal threshold), while noisy landing impacts use tighter safety buffers (`0.87` stress, `0.22 N·m` thermal threshold).
- **Summing thermal penalties across joints ($\sum_i$) instead of averaging ($\mathrm{mean}_i$):** The light wrist barely works (`0.11 N·m`), so averaging diluted heating pressure on the hard-working shoulder by **3×**! Summing with per-joint weights `[1.82, 0.55, 0.50]` keeps every motor cool.

### Bonus Lesson: Matching the Constraint Style to the Skill
When we expanded `real_desk_lamp` to four different skills, we learned that **different tasks benefit from different constraint styles**:
- **Dynamic hopping (`default`, `hop_back`):** Uses the **3-stage additive curriculum** above so PPO can discover airborne flight before tightening into `0.0%` violations.
- **Self-righting (`get_up`):** Never terminates on falls (`fallen = False`), so total episode return stays strongly positive (`+5,300`); a **clean piecewise-linear Markov wall** with extra tick 0–2 slew protection eliminates every single overload spike without needing log caps.
- **Grounded double-nod (`nod`):** Uses **strictly non-negative multiplicative gating** (`reward >= 0` everywhere, making suicide impossible!) with a short rolling memory—one motor spike shrinks rewards for the next ~0.7 seconds, smoothly teaching ultra-gentle motion (`ENV_MAX = 0.58`).

---

## 5. The Coolest Discovery: Emergent Pixar Biomechanics

Once the 0.735 kg `desk_lamp_st3215` policy finishes training, something magical happens in steady state (cycles 2–8, `t = 1.0–8.0 s`).

![Figure 1: Six-frame steady-state hop cycle showing emergent anticipation dip, skyward stretch, parabolic apex, dead-flat touchdown, and target-locked recovery](figures/hop_sequence.png)

*Figure 1. **One full 1.0 Hz hop on `desk_lamp_st3215` (0.735 kg, +30 cm stride, +10.6 cm stride apex / +10.9 cm 10-seed peak).** Look at panels **(a)** and **(f)**: even though our written "stand" target pose was upright (`q1 = -0.14 rad`), the AI deliberately crouches deep (`q1 = +0.41–0.65 rad`) while tilting its yellow head up (`q2 = -1.38 rad`) to stare straight ahead (`gaze = 0.99`)!*

### Why Did the AI Invent Pixar's "Anticipation Dip" on Its Own?

Folding deep during rest solves **three physics problems at once**:
1. **Cooling down the shoulder motor:** Folding the upper arm down by `33°–37°` shortens its horizontal lever arm, slashing Phase 4 shoulder RMS to just **`0.241 N·m`** (`0.42 W` total power!) and keeping full 10-seed RMS safely under the limit (**`0.577 N·m <= 0.588 N·m`**).
2. **Locking its "eyes" on the horizon:** Because Phase 4 rewards looking straight forward in world coordinates, folding the arm down automatically tilts the shade *upward* to compensate (`gaze = 0.968`)—reading visually as intentional Pixar anticipation!
3. **Getting a longer runway for the next jump:** Starting coiled gives the elbow a continuous **1.61 rad (`92°`)** upward sweep (`+0.65 -> -0.96 rad`) without ever exceeding the motor's speed or torque limit (`0.0%` saturation).

In other words, **real motor physics acted like an automatic Disney/Pixar animator**!

![Figure 2: ST3215-HS per-joint torque-speed envelope and 1.0 Hz torque waveforms on desk_lamp_st3215](figures/st3215_hs_envelope.png)

*Figure 2. **Feetech ST3215-HS feasibility audit on `desk_lamp_st3215`** (10 seeds, 400 steps / 8 s; `ENV_MAX = 0.96 / 0.89 / 0.86`, `0.0%` violations, `0.0%` saturation, `2.53 W` mean mechanical power).*

---

## 6. From Simple Cylinders to a Scale-Calibrated 24-Part 3D-Printed Robot

Next, we exported our primitive URDF to CAD `.step` files (`itwalks export-step`), designed the full **24-part 3D-printable assembly in Fusion 360** (`objects/real_desk_lamp/`), printed and built the physical robot, weighed every single component on a precision scale, audited the calibrated URDF with **`itwalks inspect-urdf real_desk_lamp`**, and trained directly on the real CAD meshes (with `imu_noise_std = 0.04`).

### What's Inside the Scale-Measured `671.1 g` Real Lamp?
- **Base group (`391.5 g`, `58.3%`):** Yellow hollow 3D-printed bowl (`95.29 g`), `16.0 g` 4 mm anti-slip pad (replacing an earlier `140.1 g` poured silicone pad—a lighter base lifted the upper-body momentum ratio to `41.7%` and made jumping crisper!), rear 3S LiPo battery + ESP32-S3 controller (`186.50 g`) in its printed holder (`15.30 g`), shoulder ST3215-HS servo + aluminum horn (`62.10 g`), active Wheeltec/Yesense `h30_imu_1` (`11.20 g`, `0.0°` tilt), and base servo mount (`5.12 g`).
- **Lower & upper arms (`107.1 g` & `105.1 g`):** Twin 8 mm carbon-fiber tubes (`2× 12.7 g` 168 mm lower / `2× 11.7 g` 128 mm upper), stiffer black 3D-printed brackets with brass heat-set inserts (`7.5 g` & `5.3 g`) and tube stabilizers (`3.4 g` ×4), plus `62.10 g` elbow and wrist ST3215-HS servos + horns.
- **Shade head (`67.4 g`):** Yellow hollow cone shade (`52.89 g`), `7.72 g` bulb (`bulb_1`), and stiffer wrist mount (`6.80 g`). *(Unmodeled sleeved servo cables weigh `10.8 g` lower + `7.9 g` upper; policies still pass `10/10 OK ×3` zero-shot even with them attached!)*

### Zero-Shot Transfer vs. Dedicated CAD Training

| Metric (10 Seeds, `--servo st3215-hs`) | Primitive Lamp (`735 g`, 8 s) | CAD Zero-Shot (`701 g`, 8 s) | **Final Hardware CAD (`671.1 g`, 10 s)** |
| :--- | :---: | :---: | :---: |
| **Survival** | `10/10 (100%)` | `5/10 (50%)` | **`10/10 (100%)`** |
| **Distance / Peak Jump Height** | `+2.41 m` / `+10.9 cm` | `+1.49 m` / `+10.7 cm` surv | **`+2.54 m` / `+11.0 cm`** (`21.1%` air) |
| **Peak Torque / Clamp Saturation** | `1.74 N·m` / `0.0%` | `1.85 N·m` / `0.9%` | **`1.78 / 1.31 / 0.24 N·m` / `0.0%`** |
| **Heating Load (RMS `[L, U, S]`, limit `0.588`)** | `0.577 / 0.514 / 0.124` | `0.658 / 0.582 / 0.180` | **`0.521 / 0.478 / 0.087`** *(11% thermal margin)* |
| **Worst Motor Stress (`ENV_MAX` / Violations)** | `0.96` / `0.0%` | `1.81` / `1.9%` | **`0.93 / 0.78 / 0.86` / `0.0%`** |
| **Forward Gaze (`bulb_fwd_cos`) / Min Shade Rim** | `0.738` / — | `0.883` / — | **`0.906` / `+130 mm` above desk** |
| **Real-Servo Verdict** | **`OK / OK / OK`** | `OVERLOAD ×3` | **`PASS — OK / OK / OK`** |

![Figure 3: Six-frame steady-state hop cycle of the final 671.1 g 24-part Fusion 360 CAD desk lamp](figures/real_desk_lamp_hop_sequence.png)

*Figure 3. **1.0 Hz forward hop cycle on the final `671.1 g` 24-part hardware build (animated version at [`assets/real_desk_lamp_cad.gif`](../assets/real_desk_lamp_cad.gif))** showing all four beats from coiled anticipation **(a)** through parabolic apex **(d)** (`+10.8 cm` stride lift, `+374 mm` rim) to cushioned flat touchdown **(e)** and calm recovery **(f)**.*

![Figure 4: Academic 10-seed ST3215-HS torque-speed envelope and waveform audit for final 671.1 g real_desk_lamp](figures/real_desk_lamp_envelope.png)

*Figure 4. **Academic 10-seed ST3215-HS audit on the final `671.1 g` 24-part hardware build.** All 5,000 simulated steps stay strictly inside the green motor envelope (`ENV_MAX = 0.93 / 0.78 / 0.86`, `0.0%` violations, `0.0%` saturation, `RMS = 0.521 / 0.478 / 0.087 N·m`).*

### Exact 3D-Print Self-Collision Check (`itwalks check-collision`)
Because simulators simplify hollow STL parts into convex hulls, `itwalks check-collision` scans exact triangle–triangle intersections across all **24 STL meshes (`68,582` triangles)**: all four skills (`default`, `hop_back`, `nod`, `get_up`) achieve **`0` exact self-collisions**!

---

## 7. Teaching the Same `671.1 g` Lamp Four Different Skills (`--action`)

Using multi-action folders (`objects/real_desk_lamp/actions/<action>/`), the exact same `671.1 g` physical robot learns three more character behaviors—all **`10/10` survival**, **`0.0%` torque saturation**, and **`0` STL collisions**:

### 7.1 Backward Pixar Hop (`hop_back`, 1.2 Hz) — And Why Backward Is Harder Than Forward!
To hop backward (`-X`) while keeping the yellow head looking forward (`+X`), `hop_back` runs at **1.2 Hz (`[1.2, 2.4]` Hz)** for clean single-arc hops (eliminating double-hop stutter), spawns half of training episodes at `idle_pose` so pressing the button from idle is rock-solid, smooths the non-launch phases (`|action_delta| = 0.043`), and guards `q[1]` for zero STL collisions.

**Why does forward hop go `+2.54 m` while backward hop goes `-1.08 m` inside the same motor limits?**  
Look at where the heavy `186.5 g` battery + controller sits (`x = -60 mm`, near the back of the Ø 160 mm foot):
- **Forward hop** pivots over the **front rim (`14 cm` away from the battery!)**—giving the shoulder servo a huge lever arm to push hard in its peak-power speed zone.
- **Backward hop** pivots over the **rear rim (only `2 cm` away from the battery!)**—so pushing forward immediately lifts the lightweight front rim and spins the shoulder near its `11.10 rad/s` no-load speed ceiling! Staying strictly inside ST3215-HS limits yields **`-1.08 m` / 10 s** (`-1.17 m` max), **`24.8%` airtime**, **`0.981` forward gaze**, **`PASS — OK / OK / OK`** (`RMS = 0.402 / 0.514 / 0.085 N·m`, `ENV_MAX = 0.98 / 0.89 / 0.76`), and **`0` STL collisions** (`1.75 mm` clearance).

![Six-frame 1.2 Hz backward Pixar hop sequence on real_desk_lamp (671.1 g)](figures/real_desk_lamp_hop_back_sequence.png)

*1.2 Hz backward hop sequence (`real_desk_lamp --action hop_back`, `671.1 g`, animated GIF at [`assets/real_desk_lamp_hop_back.gif`](../assets/real_desk_lamp_hop_back.gif)).*

### 7.2 360° Self-Righting Recovery (`get_up`)
What if the lamp tips over in *any* direction? A custom `reset_state` hook spawns the lamp across **left/right side-falls (36%)**, **back-falls (28%)**, **forward nose-dives (16%)**, **`180°` upside-down tumbles (10%)**, and **already-upright holds (10%)**—including a special wedge-unroll target (`Q_SIDE_UNROLL`) that rolls the round base out of side-fall dead zones! Result on the `671.1 g` build: **`10/10` survival**, **`77.8%` stood up across 360° fall angles**, ultra-cool **`0.173 / 0.362 / 0.076 N·m`** RMS (`0.0%` saturation, `0.2%` momentary J2 whip), smooth upright hold (`|action_delta| = 0.015`), and **`0` STL collisions**!

![Six-frame 360-degree self-righting get_up sequence on real_desk_lamp (671.1 g)](figures/real_desk_lamp_get_up_sequence.png)

*360° self-righting recovery sequence (`real_desk_lamp --action get_up`, `671.1 g`, animated GIF at [`assets/real_desk_lamp_get_up.gif`](../assets/real_desk_lamp_get_up.gif)).*

### 7.3 Idle-Centered Grounded Double-Nod (`nod`, 0.5 Hz)
When we first tested an older `1.0 Hz` `nod` policy on the real robot, pressing `nod` from the resting `idle_pose = [-0.30, +0.55, -1.37]` caused a sudden **`30.5°` jump** and a 1-second backward fling—because the policy had only ever seen `[0, 0, 0]` at startup! Re-centering `Q_STAND` directly on `idle_pose`, adding a `reset_state` hook that spawns around `idle_pose`, and relaxing the rhythm to **`0.5 Hz` (`[0.5, 1.0]` Hz)** double-nod + pause slashed the startup jump to just **`4.07°`**. Result: **`10/10`**, **`PASS — OK / OK / OK`**, rock-solid **`upright = 1.000`**, only **`1.2 cm` drift**, **`|action_delta| = 0.013`**, **`ENV_MAX = 0.44 / 0.59 / 0.30`**, and **`0` STL collisions** (`3.11 mm` clearance)!

![Six-frame grounded 0.5 Hz idle-centered double-nod sequence on real_desk_lamp (671.1 g)](figures/real_desk_lamp_nod_sequence.png)

*Idle-centered `0.5 Hz` double-nod sequence (`real_desk_lamp --action nod`, `671.1 g`, animated GIF at [`assets/real_desk_lamp_nod.gif`](../assets/real_desk_lamp_nod.gif)).*

---

## 8. Stress-Testing, Live Playground & Real-Hardware Hopping!

### Does It Survive Imperfect Real-World Hardware?
`itwalks bench --sim2real --servo st3215-hs` tests any policy across **10 real-world stress conditions**: mass `±15%`, desk friction `0.6x` and `1.4x`, `20 ms` and `40 ms` serial-bus latency, IMU noise (`0.02` & `0.05` std), and all perturbations combined.

Comparing nominal `real_desk_lamp` against an experimental domain-randomized version (`real_desk_lamp_dr`, evaluated on the `701.2 g` CAD milestone with random friction, mass, 40 ms lag, and IMU noise) reveals a classic robotics trade-off:
- **Nominal `real_desk_lamp`:** Faster and cleaner on ideal hardware (**`+3.19 m`**, `0.0%` envelope violations), **but** falls over (`0/10`) under `40 ms` bus lag and only survives `1/10` under combined stress.
- **Domain-randomized `real_desk_lamp_dr`:** Survives **`10/10 (100%)`** under `40 ms` bus lag and **`8/10 (80%)`** under combined stress (cutting heavy-mass & latency overload by **3–12×**!), **at the cost** of shorter nominal stride (`+2.07 m`) and `0.4%` minor envelope spikes.

### Play With All 4 Skills Live in Your Browser (`itwalks playground`)
Before powering real motors, `uv run itwalks playground real_desk_lamp --servo st3215-hs` opens a live browser studio with manual joint sliders, live ST3215-HS torque bars, and **auto-discovered hold-to-run buttons** (`1`–`4` or `Space`) so you can hop forward, hop backward, tip over, hit `get_up` to recover, and nod—all seamlessly without resetting the simulation!

![Interactive Web Playground showing real_desk_lamp with 4 hold-to-run actions and live ST3215-HS torque bars](../assets/playground.png)

### It Actually Hops in Real Life! (`Leung-Kam-Ho/real_desk_lamp_bundle`)
Finally, we exported all four skills into a standalone deployment repo (`itwalks export real_desk_lamp --bundle --git-init` → [`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle)) that runs `uv run playground` with **zero `itwalks` or PyTorch dependencies**, driving the real **ST3215-HS** bus (`esp32_s3` USB CDC / `usb_ttl`), reading the **H30 IMU** directly over USB-Serial (`<2 ms` buffer drain + 1-click Zero Level & Gyro), and supporting mobile phone touch controls (`--host 0.0.0.0`).

Testing on the real `671.1 g` 3D-printed lamp taught us our favorite sim-to-real lesson: **beware of "double-droop"!**
- On the bench, the real ST3215-HS servos had a proportional stiffness of **`kp_real ≈ 10.0 N·m/rad`**—matching our MuJoCo simulator (`10.5 / 10.0`) within **`0.5%`**!
- At first, we streamed MuJoCo's simulated joint angle (`sim_pos`, which already includes MuJoCo's spring droop) to the real servos (which *also* add their own spring droop). Putting two `kp = 10` springs in series cut effective stiffness in half (`kp_eff = 5.0`), making the yellow shade droop onto the desk!
- Switching **Command Stream** to **`target`** (sending the policy's raw `q_des` setpoint directly to the servos) plus using a smooth quintic return to `idle_pose` immediately eliminated double-droop—and the physical `671.1 g` lamp hopped cleanly into the air on the desk!

![Six-frame sequence of the real-hardware hands-free forward hop on the 671.1 g 3D-printed desk lamp](figures/real_desk_lamp_real_hop_sequence.png)

*Sim-to-real complete (animated GIF at [`assets/real_desk_lamp_real_hop.gif`](../assets/real_desk_lamp_real_hop.gif)): the real `671.1 g` 3D-printed desk lamp (`3×` ST3215-HS + `16 g` 4 mm anti-slip pad + `12.7 g`/`11.7 g` CF tubes + H30 IMU + 3S LiPo/ESP32-S3) performing a hands-free airborne forward hop on a desk—notice the full base cleanly suspended in mid-air in panel **(d)**!*

---

## 9. Key Takeaways for RL Beginners

If you want to train your own real-world robot with RL, remember these seven lessons:
1. **Check the physics and weigh every real part:** Balance the center of mass, weigh your real 3D prints, horns, and batteries on a scale (`inspect-urdf`), and verify motor torque/speed/heating budgets *before* tuning hyperparameters.
2. **Train only on sensors your real robot actually has:** Using a 19-D IMU + encoder vector (`obs_mode: imu` + realistic `imu_noise_std = 0.04`) exports straight to a tiny C99 header (`policy.h`) or standalone bundle.
3. **Build rewards from modular blocks:** Separate exact contact rules, broad pose guides, task goals, world-frame gaze, shade-rim desk clearance, phase-aware non-launch smoothing, motor limits, and STL collision guards—and never punish "still on the ground" inside a jump launch window.
4. **Match your constraint barrier to the skill:** Use 3-stage log-to-uncapped curricula for dynamic jumping (plus unclipped PD demand and frame-0 slew guards), pure Markov walls for non-terminating 360° recovery (`get_up`), and non-negative multiplicative gates centered on `idle_pose` for grounded gestures (`nod`).
5. **Watch out for "double-droop" and startup OOD poses:** Send raw policy `target` setpoints (not sim-filtered `sim_pos`) to real PD servos so you don't halve stiffness, and train every gesture from `idle_pose` so pressing the button never triggers a surprise fling!
6. **Test beyond ideal simulation:** Run exact STL mesh collision scans (`check-collision`) and the 10-condition `--sim2real` stress matrix (especially bus latency and IMU noise!) before powering real hardware.
7. **Remember physical asymmetries:** Placing the battery at the rear makes forward hopping 2.4× longer than backward hopping inside the exact same servo speed limit—morphology and control are inseparable!

---

## 10. Try It Yourself!

Everything runs on a standard laptop CPU (~5.5–8 minutes per training run on Apple Silicon):

```bash
# 1. Inspect the 24-part 671.1 g CAD lamp's masses, CoM, and IMU orientation
uv run itwalks inspect-urdf real_desk_lamp

# 2. Play with all 4 skills live in the Interactive Web Playground
uv run itwalks playground real_desk_lamp --servo st3215-hs

# 3. Train any of the 4 skills from scratch
uv run itwalks train real_desk_lamp                    # 1.0 Hz forward hop
uv run itwalks train real_desk_lamp --action hop_back  # 1.2 Hz backward hop
uv run itwalks train real_desk_lamp --action get_up    # 360-degree self-righting recovery
uv run itwalks train real_desk_lamp --action nod       # 0.5 Hz idle-centered double-nod

# 4. Run the ST3215-HS motor audit, --sim2real stress test, and exact STL collision scan
uv run itwalks bench real_desk_lamp --seeds 10 --servo st3215-hs --sim2real \
    --plot renders/real_desk_lamp_envelope.png
uv run itwalks check-collision real_desk_lamp --check-limits

# 5. Render a GIF with live torque HUD and onboard bulb camera Picture-in-Picture (--pov)
uv run itwalks render real_desk_lamp --steps 250 --torque-hud --servo st3215-hs \
    --pov cone_shade_1 --out renders/real_desk_lamp_pov.gif

# 6. Export a standalone real-robot deployment repo (all actions + ST3215-HS + H30 IMU + mobile UI)
uv run itwalks export real_desk_lamp --bundle --git-init --out exports/real_desk_lamp_bundle
```

### Where to Read Next
- **Full Technical Report (every closed-form equation & hardware table):** [`docs/PAPER.md`](PAPER.md)
- **Live Standalone Real-Robot Bundle:** [`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle)
- **Single-File CleanRL PPO Implementation:** [`src/itwalks/ppo.py`](../src/itwalks/ppo.py)
- **Reward Functions:** [`objects/real_desk_lamp/reward.py`](../objects/real_desk_lamp/reward.py), [`hop_back/reward.py`](../objects/real_desk_lamp/actions/hop_back/reward.py), [`get_up/reward.py`](../objects/real_desk_lamp/actions/get_up/reward.py), [`nod/reward.py`](../objects/real_desk_lamp/actions/nod/reward.py), and [`objects/desk_lamp_st3215/reward.py`](../objects/desk_lamp_st3215/reward.py)
- **Hardware BOM, Battery Math & Build Guide:** [`objects/desk_lamp_st3215/BUILD.md`](../objects/desk_lamp_st3215/BUILD.md)
