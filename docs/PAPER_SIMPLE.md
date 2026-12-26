# Teaching a Real Desk Lamp to Hop Like Pixar's *Luxo Jr.* (Beginner's Guide)

**A plain-English walkthrough of [`PAPER.md`](PAPER.md) for university students and reinforcement-learning (RL) beginners.**  
**Project:** `ItWalks` ([`objects/desk_lamp_st3215`](../objects/desk_lamp_st3215) & [`objects/real_desk_lamp`](../objects/real_desk_lamp)) · **Tools:** MuJoCo, CleanRL PPO, Fusion 360, Feetech ST3215-HS (12 V)

> [!NOTE]
> Looking for the full formal equations, exact hardware tables, and complete CAD audit? Read the full technical report in [`PAPER.md`](PAPER.md). This guide explains every idea from scratch using intuition, analogies, and verified numbers from the exact same code and checkpoints.

---

## TL;DR — What Did We Build?

We taught a simulated—and physically buildable—**0.70–0.74 kg desk lamp** powered by **three inexpensive hobby servo motors** to hop forward once per second like Pixar's *Luxo Jr.* using **Reinforcement Learning (PPO)**.

By the end of the pipeline:
1. We co-designed a realistic 0.735 kg primitive lamp (`desk_lamp_st3215`) that learns a buoyant **launch-then-tuck** 1.0 Hz hop with **10/10 survival**, **+2.41 m in 8 seconds** (~30.2 cm per hop), **+10.9 cm peak jump height**, **0.0% torque saturation**, and **0.0% motor overload**.
2. We built a full **23-part 3D-printable Fusion 360 CAD model** (`real_desk_lamp`, 0.701 kg) with 8 mm carbon-fiber tubes, 3D-printed PLA mounts, a 14.3 g bulb, a poured silicone foot pad, a rear 3S LiPo battery, and a real IMU chip (`h30_imu_1`).
3. Training directly on the 23-part CAD model surpasses even the primitive model—achieving **10/10 survival**, **+2.55 m in 8 seconds** (~31.9 cm per hop), **+12.8 cm peak jump height**, **0.0% torque saturation**, **0.0% motor-envelope violations**, **0 self-collisions**, and a **forward-stabilized head camera** (`bulb_fwd_cos = 0.971`, `-4.0°` settle pitch).

Best of all, the lamp's expressive Pixar-style **pre-jump crouch and level gaze** were *not* hand-animated—they **emerged naturally** from real motor physics and thermal limits!

---

## Quick Glossary (RL & Robotics Terms Used Here)

| Term | Plain-English Meaning |
| :--- | :--- |
| **RL (Reinforcement Learning)** | Learning by trial and error: an agent tries actions in a simulator, gets a numerical **reward** score after every step, and updates its brain to earn higher total reward over time. |
| **Policy ($\pi$)** | The robot's "brain"—here, a tiny 2-layer neural network (64 neurons per layer, ~20 KB) that reads sensor numbers and outputs motor target angles 50 times per second. |
| **PPO (Proximal Policy Optimization)** | A popular, reliable RL algorithm that improves the policy in small, safe steps so training does not blow up. Everything lives in one readable file: [`src/itwalks/ppo.py`](../src/itwalks/ppo.py). |
| **Observation ($\mathbf{o}_t$)** | The list of sensor numbers fed into the neural network at step $t$. |
| **Reward Shaping** | Designing the step-by-step score function (`reward.py`) so that maximizing points produces the behavior we actually want (clean hopping instead of cheating). |
| **Curriculum Learning** | Starting easy and gradually turning up the difficulty during training—just like learning to ride a bike with training wheels before taking them off. |
| **Sim-to-Real** | Making sure a policy trained in a physics simulator (MuJoCo) will actually work on real physical hardware without breaking motors or relying on cheat sensors. |
| **IMU (Inertial Measurement Unit)** | A tiny chip (like the one in your phone) that measures which way gravity points and how fast the robot is rotating. |
| **CoM (Center of Mass)** | The balance point of a part or the whole robot. |
| **Stall Torque & RMS Torque** | **Stall torque** is the maximum twisting force a motor can produce for a brief moment. **RMS (Root-Mean-Square) torque** is the *average heating load* over time—exceeding it for too long overheats the motor. |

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
   [=== base_link ===]  <-- heavy 450–469 g electronics base (61–67% of total weight!)
```

Three physical constraints make this a tough RL problem:
1. **Underactuated & no side-to-side control:** The three hinges only pitch forward/backward (around the world `+Y` axis). There are **zero motors** to correct sideways tipping (roll) or turning (yaw). If the lamp lands slightly crooked, it tips over.
2. **Real-world sensors only (no "GPS"):** In simulation, it's tempting to feed the neural network exact $(x, y, z)$ coordinates and ground speed. A real microcontroller (like an ESP32) doesn't have those! So our policy uses `obs_mode: imu`—just **19 numbers** read at **50 Hz** (every 20 ms, with MuJoCo simulating physics at 4 ms substeps):
   - **Gravity vector in the robot's frame (3 numbers):** Tells the lamp which way is down (tilt & roll), without needing a compass.
   - **Angular velocity from the gyroscope (3 numbers):** How fast the base is rolling, pitching, or spinning.
   - **Joint angles $\mathbf{q}$ (3 numbers) & joint speeds $\dot{\mathbf{q}}$ (3 numbers):** Read directly from the 3 servo encoders.
   - **Previous action $\mathbf{a}_{t-1}$ (3 numbers):** Helps the network move smoothly instead of jittering.
   - **Phase clock (4 numbers):** $\sin$ and $\cos$ waves at **1.0 Hz** and **2.0 Hz**—a built-in musical metronome so the lamp knows *when* to crouch, jump, land, and rest.

> [!TIP]
> **Why `[1.0, 2.0]` Hz instead of the default `[1.0, 2.5]` Hz?**  
> A 2.5 Hz wave flips sign every 1 second ($\sin(2\pi \cdot 2.5 \cdot 1) = \sin(5\pi) = 0$, heading downward instead of upward), so the clock only repeats every **2 seconds**. That caused odd and even hops to look different! Using `2.0 Hz` makes the whole metronome repeat cleanly every **1.0 second**, producing identical, steady hops.

3. **Real hobby servo limits (Feetech ST3215-HS at 12 V):** A cheap ~\$20 serial-bus servo is *not* an infinitely strong video-game motor. Every single joint must obey **four physical laws** simultaneously:
   - **Max torque (strength limit):** $|\tau| \le 1.96\text{ N}\cdot\text{m}$ *(the simulator also clamps commanded actuator force to $\pm 1.85\text{ N}\cdot\text{m}$ on shoulder/elbow and $\pm 1.40\text{ N}\cdot\text{m}$ on the wrist)*.
   - **Max speed (no-load limit):** $|\dot{q}| \le 106\text{ RPM} \approx 11.10\text{ rad/s}$.
   - **The DC motor speed–torque trade-off (back-EMF triangle):** A DC motor cannot deliver full strength and full speed at the same time—as it spins faster, its available torque drops linearly:
     $$u_i(t) = \frac{|\tau_i(t)|}{1.96} + \frac{|\dot{q}_i(t)|}{11.10} \le 1.0$$
     Think of $u_i(t)$ as a "motor stress meter": `0.0` is idle, `1.0` is the absolute physical limit, and anything above `1.0` is physically impossible (**OVERLOAD**).
   - **Thermal heating limit (30% continuous duty):** Over an entire episode, the root-mean-square (RMS) torque on every joint must stay at or below **30% of stall torque**:
     $$\tau_{i,\text{rms}} = \sqrt{\frac{1}{T}\sum_{t=1}^{T} \tau_i(t)^2} \le 0.588\text{ N}\cdot\text{m}$$
     If a joint exceeds this, the real servo will overheat (**THERMAL WARN**).

---

## 2. Physics Before AI: Designing a Body That *Can* Jump

A common beginner mistake in robotics RL is throwing PPO at a bad mechanical design and hoping the neural network will "figure it out." If physics says a body cannot jump inside motor limits, no RL algorithm can save it.

### How Does a Legless Lamp Lift Off the Desk?

When the lamp whips its lighter upper body (mass $m_u$) upward at speed $v_{u,z}$ and then stops it against the joints, upward momentum transfers to the whole robot (base mass $m_b$ + upper mass $m_u$):

$$
v_{\text{cm},z} = \frac{m_u}{m_b + m_u} v_{u,z}, \qquad h_{\text{jump}} \approx \frac{v_{\text{cm},z}^2}{2g}
$$

This creates a **Goldilocks trade-off**:
- **Upper body too light ($m_u \ll m_b$):** Even whipping the arm at max servo speed (`11.10 rad/s`), it doesn't carry enough momentum to lift the heavy base.
- **Head too heavy ($m_{\text{shade}} \ge 135\text{ g}$):** Just holding the arm and heavy head up against gravity eats up **~81% (~0.48 N·m)** of the elbow servo's `0.588 N·m` heating budget while standing still—leaving no energy left to jump!

### Three Surprising Hardware Lessons From a 20-Design Sweep

Testing 20 different mass layouts revealed three rules that dramatically improved performance:

1. **Put the heavy battery at the back of the base:** The arm and shade stick out toward the front (`+X`), pulling the robot's balance point forward. Placing the 3S LiPo battery near the rear of the base ($x \approx -55\text{ to }-60\text{ mm}$) shifts the base's CoM rearward ($x \approx -18\text{ to }-26\text{ mm}$) so the *whole lamp* balances dead-center. At a 450 g base, this one layout tweak **doubled jumping distance** while *lowering* shoulder motor heat!
2. **Keep the elbow motor at the elbow (don't move it into the base):** Intuition says "make the moving arm lighter by putting the elbow motor in the base with a belt." Surprisingly, that **hurt** thermal RMS (`0.681` vs. `0.532 N·m`)! Why? Because the lower arm leans slightly backward (`-11.5°`), so the 55 g elbow servo actually sits behind the shoulder hinge and acts as a **free counterweight** balancing the forward shade!
3. **The real bolted-hardware sweet spot is ~0.70–0.74 kg:** Including real screws, clamps, horns, cables, and batteries gives our target **0.735 kg** primitive lamp (450 g base / 110 g lower arm / 105 g upper arm / 70 g shade), keeping all three joints safely inside the `0.588 N·m` continuous thermal limit (from `0.512 N·m` in the conservative baseline up to `0.577 N·m` in the high-stride launch-then-tuck policy).

---

## 3. Designing the Reward Function (Teaching a 4-Beat Hop)

If you just reward a desk lamp for "moving forward (`+vx`)", PPO immediately finds a clever **reward hack**: it face-plants the yellow shade onto the desk and scoots forward like an inchworm!

To get clean, expressive Pixar-style hopping instead of crawling, [`reward.py`](../objects/desk_lamp_st3215/reward.py) combines four ideas:

### 3.1 Exact Floor-Contact Rules (No Cheating)
Instead of guessing whether the shade hit the floor by checking its height, we inspect MuJoCo's exact contact list every step. Only the base is allowed to touch the floor. If **any other part** touches the desk—or if the lamp tilts too far, rolls sideways, or twists off course—the episode immediately ends (`fallen = True`).

To avoid false "you turned off course!" penalties when the lamp naturally pitches nose-up during takeoff, we measure uprightness ($R_{2,2}$), sideways roll ($|R_{2,1}|$), and horizontal heading ($\cos\psi$) independently from the base's 3D rotation matrix.

### 3.2 Broad Posture Guides (Avoid Vanishing Gradients)
Many tutorials use a Gaussian bell curve $\exp(-\beta \|\mathbf{q} - \mathbf{q}^*\|^2)$ to reward matching a target pose. The catch: if the arm starts far from the target, the bell curve is nearly flat (gradient $\approx 0$), so PPO gets zero hint about which way to move!

Instead, `_pose_reward()` uses a wide linear cone plus a gentle quadratic bowl so the robot *always* feels a smooth pull back toward good poses across its entire joint range, while still allowing physics to bend the exact pose near the bottom of the bowl.

### 3.3 The Four Phases of Every 1-Second Hop (Launch-Then-Tuck!)

Using the 1.0 Hz clock phase $\phi = t \bmod 1.0$, every second is divided into four beats (shown below for `desk_lamp_st3215`; `real_desk_lamp` trims crouch to `[0.00, 0.17)` and widens flight to `[0.17, 0.60)`, sharing landing `[0.60, 0.72)` and settle `[0.72, 1.00)`):

```mermaid
flowchart LR
    P1["1. Crouch & Aim<br/>0.00 – 0.21 s<br/>Stay flat, coil down"] --> P2["2. Launch & Flight<br/>0.21 – 0.60 s<br/>Stretch up, then tuck at apex!"]
    P2 --> P3["3. Cushion Land<br/>0.60 – 0.72 s<br/>Touch down flat, no bounce"]
    P3 --> P4["4. Settle & Scan<br/>0.72 – 1.00 s<br/>Pause calmly + look ahead"]
    P4 --> P1
```

| Phase | Time Window | What Gets Rewarded | Why It Matters |
| :--- | :---: | :--- | :--- |
| **1. Crouch & Aim** | `0.00–0.21 s` | Stay grounded (`+0.80`), don't slide, bend toward crouch pose | Prevents premature shuffling; builds "anticipation" |
| **2. Launch & Flight** | `0.21–0.60 s` | Strong upward takeoff speed, two-tier air-gated lift reward, airborne bonus (`+3.80`), air-gated forward velocity, skyward stretch (`Q_HOP`) followed by a **mid-air apex tuck (`Q_TUCK`)** | Stretching launches the robot upward; tucking the arm down near the top pulls the heavy base even higher off the desk and sets up a flat landing! |
| **3. Cushion Land** | `0.60–0.72 s` | Re-establishing flat ground contact (`+1.40`), penalizing double-bounces (`-2.20`), damping velocity and stopping backward heel-snap | Absorbs landing shock cleanly with zero rebound |
| **4. Settle & Scan** | `0.72–1.00 s` | Staying completely still on the ground + **pointing the bulb/camera straight ahead** (`+X`) | Gives the lamp calm personality—and lets the motors cool down! |

> [!TIP]
> **Crucial RL Trick — Don't punish "still on the ground" inside Phase 2!**  
> Phases 1, 3, and 4 penalize leaving the ground, while Phase 2 *only gives positive rewards* for lifting off and flying (no negative "you're still on the floor" penalty). Adding a grounded penalty in Phase 2 scares PPO into risk-averse standing still; keeping jump rewards purely positive encourages bold exploration into the air.

### 3.4 World-Frame Head Gaze (Camera Stabilization)
We rotate the bulb's pointing direction into world coordinates ($\hat{\mathbf{d}}_{\text{world}} = \mathbf{R}_{\text{shade}} \hat{\mathbf{d}}_{\text{local}}$) and reward pointing straight forward ($\hat{d}_x$) with minimal vertical tilt ($-|\hat{d}_z|$). On `real_desk_lamp`, applying this reward across **all four phases** turns the lamp's head into a gimbal-like stabilized camera (`bulb_fwd_cos = 0.971`, `-6.5°` mean pitch, `-4.0°` settle pitch).

---

## 4. The Constrained-RL Trap — And How a Curriculum Solves It

Here is one of the most important real-world RL lessons in this entire project. Suppose you want PPO to learn hopping *from scratch* while obeying the strict ST3215-HS motor limit ($u_i \le 1.0$). What happens if you just add a big motor-overload penalty on step 0?

At the start of training, PPO explores with large random Gaussian noise ($\sigma_0 = e^{-0.5} \approx 0.607$). Random flailing immediately spikes motor stress to $u_i \in [1.5, 2.2]$! That triggers **three classic RL failure modes**:

1. **The Suicide Trap (huge penalty from step 0):** Getting `-50` to `-100` reward on every step makes falling over immediately (`-18` once, episode ends!) *better* than staying alive! So PPO learns to flop over as fast as possible.
2. **The Statue Trap (huge motor penalty + huge fall penalty):** Now PPO won't fall over—instead, it discovers that **standing completely frozen** earns steady alive points with zero risk of motor penalties. It never learns to jump at all!
3. **The 2-Frame Cheating Trap (permanently capped penalty):** If you cap the overload penalty at `-15` per step forever, PPO learns to hop—by shamelessly breaking the motor limit for 2 frames at takeoff (`-30` cost) to collect `+150` of airborne reward afterward!

### The Solution: A Smooth 3-Stage Curriculum (`ctx.train_progress`)

Instead of training in multiple manual stages, `ppo.py` sends a progress counter $\alpha \in [0, 1]$ (`0.0` at step 0 $\to$ `1.0` at 1.5M steps) into `reward.py`. Meanwhile, **evaluation and benchmarking always use $\alpha = 1.0$**, so `best.pt` is only saved when it passes the real, strict motor rules!

```mermaid
flowchart LR
    S1["Stage 1: Discovery<br/>α = 0.00 – 0.14 (first 210k steps)<br/>Tiny motor penalty (≤ 2.2), mild fall (-18)<br/>➜ PPO learns bold 11–13 cm jumps"] --> S2["Stage 2: Safe Projection<br/>α = 0.14 – 0.34<br/>Log-capped strict wall + phase-aware thermal ramp<br/>Fall penalty ramps -18 ➜ -100<br/>➜ Squeezes jumps inside limits without crashing"]
    S2 --> S3["Stage 3: Uncapped Polish<br/>α = 0.44 – 1.00 (final 56% of run)<br/>Full uncapped motor wall + full thermal sum<br/>Learning rate still > 55%<br/>➜ Eliminates every last violation (0.0%)"]
```

Two smart tweaks make this curriculum extra effective:
- **Phase-aware motor margins:** We allow crisp push-off authority during the predictable launch phase ($\phi < 0.48$, up to `0.915–0.945` utilization) while keeping a wider safety buffer during noisy landing impacts ($\phi \ge 0.48$, `0.86–0.87`), plus stricter thermal cooling outside launch.
- **Summing thermal penalties across joints ($\sum_i$) instead of averaging ($\text{mean}_i$):** The lightweight wrist joint barely works (`0.11–0.12 N·m`), so averaging diluted the heating penalty on the hard-working shoulder joint by **3×**! Summing (and weighting the bottleneck shoulder higher on `real_desk_lamp`) keeps every motor cool.

---

## 5. The Coolest Discovery: Emergent Pixar Biomechanics

Once the 0.735 kg `desk_lamp_st3215` policy finishes training, something magical happens in steady state (cycles 2–8, `t = 1.0–8.0 s`).

![Figure 1: Six-frame steady-state hop cycle showing emergent anticipation dip, skyward stretch, parabolic apex, dead-flat touchdown, and target-locked recovery](figures/hop_sequence.png)

*Figure 1. **One full 1.0 Hz hop on `desk_lamp_st3215` (0.735 kg, +30 cm stride, +10.6 cm stride apex / +10.9 cm 10-seed peak).** Look at panels **(a)** and **(f)**: even though our written "stand" target pose was upright (`q1 = -0.14 rad`), the AI deliberately crouches deep (`q1 = +0.41–0.65 rad`) while tilting its yellow head up (`q2 = -1.38 rad`) to stare straight ahead (`gaze = 0.99`)!*

### Why Did the AI Invent Pixar's "Anticipation Dip" on Its Own?

We never asked the lamp to fold down to `+0.57–0.65 rad` during Phase 3–4—our reference pose `Q_STAND` was nearly straight (`-0.14 rad`). Yet PPO discovered that folding deep during rest solves **three physics problems at once**:

1. **Cooling down the shoulder motor:** During Phase 1 launch coil, the shoulder works hard (`0.940 N·m` RMS). Folding the upper arm down by `33°–37°` during Phase 4 shortens its horizontal lever arm and centers the load, slashing Phase 4 shoulder RMS to just **`0.241 N·m`** (only **0.42 W** of total mechanical power!) and keeping full 10-seed RMS safely below the limit (**`0.577 N·m` $\le$ `0.588 N·m`**).
2. **Locking its "eyes" on the horizon:** Because Phase 4 rewards looking straight forward in world coordinates, folding the arm down automatically makes the wrist tilt the shade *upward* to compensate—keeping the glowing bulb aimed level (`gaze = 0.968`), which looks strikingly like an inquisitive character sizing up its next jump!
3. **Getting a longer runway for the next jump:** Starting coiled gives the elbow a continuous **1.61 rad (`92°`)** upward swing (`+0.65` $\to$ `-0.96 rad`) to launch the 285 g upper body without ever exceeding the motor's speed or torque limit (`0.0%` saturation).

In other words, **real motor physics acted like an automatic Disney/Pixar animator**, organically rediscovering *Anticipation*, *Squash-and-Stretch*, and *Follow-Through*!

![Figure 2: ST3215-HS per-joint torque-speed envelope and 1.0 Hz torque waveforms on desk_lamp_st3215](figures/st3215_hs_envelope.png)

*Figure 2. **Feetech ST3215-HS feasibility audit on `desk_lamp_st3215`** (10 seeds, 400 steps / 8 s; `ENV_MAX = 0.96 / 0.89 / 0.86`, `0.0%` violations, `0.0%` saturation, `2.53 W` mean mechanical power). Every blue operating dot stays inside the green DC motor triangle, and the RMS load stays inside the dashed orange continuous thermal band (`OK / OK / OK`).*

---

## 6. From Simple Cylinders to a Real 23-Part Fusion 360 CAD Robot

Simple simulation cylinders prove the concept, but real hardware has brackets, fasteners, hollow 3D-printed shells, carbon tubes, and real wires. Next, we exported our primitive URDF to CAD `.step` files (`itwalks export-step`), designed a complete **23-part 3D-printable assembly in Fusion 360** (`objects/real_desk_lamp/`), and brought the real STL meshes back into MuJoCo.

### What's Inside the 701.2 g Real CAD Lamp?
- **Base group (469.2 g):** Yellow 15%-infill PLA bowl (`126.9 g`, absorbing ESP32/wires), poured white silicone grip pad (`105.7 g`), rear 3S LiPo battery (`166.3 g` at `x = -60 mm`), shoulder ST3215-HS servo (`55 g`), active `h30_imu_1` sensor (`10.9 g`), and mount (`4.3 g`).
- **Lower & upper arms (85.9 g & 83.4 g):** Twin 8 mm carbon-fiber tubes (`168 mm` / `128 mm`), 15%-infill black PLA mounts and tube stabilizers, plus real 55 g elbow and wrist ST3215-HS servos.
- **Shade head (62.8 g):** Yellow hollow cone shade (`41.2 g`), wrist mount (`7.2 g`), and a **`14.3 g` bulb** (`bulb_1`). *(Adding that 14.3 g bulb turned out to be essential: without it, the lighter 686.9 g lamp only hopped `+0.99 m`, whereas restoring the head to 62.8 g brought momentum transfer right back into the sweet spot!)*

### Zero-Shot Transfer vs. Dedicated CAD Training

What happens if we drop the primitive lamp's trained brain straight onto the 23-part CAD robot with **zero retraining** ("zero-shot transfer")?

- **Zero-shot (`0` retraining):** It already hops up to `+2.38 m` (`+2.24 m` mean on surviving seeds)! *However*, real CAD differences (a `17.25 mm` taller shoulder, real mass inertia, and a wider wrist range) cause **1.9% motor-envelope overload**, thermal warning (`0.658 N·m` RMS), and only **5/10 survival**.
- **Dedicated training on `real_desk_lamp`:** Training PPO directly on the 23-part CAD model with **all-phase forward camera stabilization**, **launch-then-tuck phasing**, and **joint-weighted thermal shaping** fixes every single issue—and **beats the primitive model**:

| Metric (8 s / 400 Steps, 10 Seeds, `--servo st3215-hs`) | Primitive Lamp (`735 g`) | Real CAD Zero-Shot (`701 g`) | **Real CAD Trained (`701 g`)** |
| :--- | :---: | :---: | :---: |
| **Survival** | `10/10 (100%)` | `5/10 (50%)` | **`10/10 (100%)`** |
| **Distance (8 s) / Peak Jump Height** | `+2.41 m` / `+10.9 cm` | `+1.49 m` (`+2.24 m` mean surv) / `+10.7 cm` surv | **`+2.55 m` / `+12.8 cm`** |
| **Peak Torque / Clamp Saturation** | `1.74 N·m` / `0.0%` | `1.85 N·m` / `0.9%` | **`1.78 N·m` / `0.0%`** |
| **Heating Load (RMS `[L, U, S]`, limit `0.588`)** | `0.577 / 0.514 / 0.124` | `0.658 / 0.582 / 0.180` | **`0.583 / 0.498 / 0.111`** |
| **Worst Motor Stress (`ENV_MAX` / Violations)** | `0.96` / `0.0%` | `1.81` / `1.9%` | **`0.94` / `0.0%`** |
| **Camera Pitch / Forward Gaze (`bulb_fwd_cos`)** | `-38.4°` / `0.738` | `-13.2°` / `0.883` | **`-6.5°` (`-4.0°` settle) / `0.971`** |
| **Real-Servo Verdict** | **`OK / OK / OK`** | `OVERLOAD ×3` | **`PASS — OK / OK / OK`** |

![Figure 3: Six-frame steady-state hop cycle of the trained 23-part Fusion 360 CAD desk lamp](figures/real_desk_lamp_hop_sequence.png)

*Figure 3. **Trained 1.0 Hz hop cycle on the real 23-part Fusion 360 CAD lamp (`real_desk_lamp`, 0.701 kg, +33 cm stride, +12.8 cm apex).** Notice how the yellow shade and glowing bulb stay pointed forward throughout the entire jump (`-4.0°` settle pitch, `gaze = 0.98`) while staying completely free of torque saturation (`0.0%`).*

![Figure 4: 10-seed ST3215-HS torque-speed envelope and waveform audit for trained real_desk_lamp](figures/real_desk_lamp_envelope.png)

*Figure 4. **10-seed ST3215-HS audit on the trained 23-part CAD model.** All 4,000 simulated steps stay strictly inside the green motor envelope (`ENV_MAX = 0.94 / 0.94 / 0.94`, `0.0%` violations, `0.0%` saturation, `2.96 W` combined mean mechanical power).*

### Bonus Safety Check: Do Any 3D-Printed Parts Bump Into Each Other?
Simulators often simplify hollow 3D meshes into solid "convex hulls." To be 100% sure real printed parts won't collide, we also ran an exact non-convex STL mesh clearance scan across all 23 parts during hopping and at extreme joint corners:
- **Self-collisions:** **`0`** (zero intersections across all 23 STL meshes, and `0` MuJoCo convex-hull cross-group contacts across all 10 seeds / 4,000 steps).
- **Tightest physical gap:** **`2.41 mm`** at the elbow horn (`servo_tube_base_mount_1_1` $\leftrightarrow$ `tube_servo_mount_1`), with `>= 7.75 mm` between the carbon tubes and elbow servo, and `>= 19.8 mm` around the rear LiPo battery and H30 IMU.

---

## 7. Key Takeaways for RL Beginners

If you want to train your own real-world robot with RL, remember these five lessons:
1. **Check the physics first:** Balance the center of mass and verify motor torque/speed/heating budgets *before* tuning hyperparameters.
2. **Train only on sensors your real robot actually has:** Using a 19-D IMU + encoder vector (`obs_mode: imu`) means the trained network exports straight to a tiny C99 header (`policy.h`) for an ESP32.
3. **Use a phase clock for rhythmic motion:** Giving the policy clean integer-harmonic `sin`/`cos` signals (`[1.0, 2.0]` Hz) unlocks repeatable gaits without needing random exploration noise at test time.
4. **Prevent reward hacks structurally:** Use exact simulator contact flags (not fragile height heuristics), avoid punishing "standing on the ground" during launch exploration, and use mid-air tucking to maximize base clearance.
5. **Ramp hard hardware constraints smoothly:** Let PPO discover the basic motion first, then smoothly tighten phase-aware motor-envelope and thermal walls so training never falls into the suicide or statue traps.

---

## 8. Try It Yourself!

Everything runs on a standard laptop CPU (about 5.5 minutes per training run on Apple Silicon):

```bash
# 1. Watch the already-trained 23-part CAD lamp hop live in 3D
uv run itwalks eval real_desk_lamp

# 2. Run the 10-seed Feetech ST3215-HS motor audit & generate the envelope plot
uv run itwalks bench real_desk_lamp --seeds 10 --steps 400 --servo st3215-hs \
    --plot renders/real_desk_lamp_envelope.png

# 3. Train your own policy from scratch on the primitive or CAD lamp
uv run itwalks train desk_lamp_st3215
uv run itwalks train real_desk_lamp

# 4. Render a 720p video with live per-joint motor torque bars
uv run itwalks render real_desk_lamp --steps 400 --torque-hud --servo st3215-hs \
    --out renders/real_desk_lamp_torque_hud.mp4

# 5. Export the trained neural network to zero-dependency C99 (policy.h) for an ESP32
uv run itwalks export real_desk_lamp --out exports/real_desk_lamp
```

### Where to Read Next
- **Full Technical Report (all equations & data):** [`docs/PAPER.md`](PAPER.md)
- **Single-File CleanRL PPO Implementation:** [`src/itwalks/ppo.py`](../src/itwalks/ppo.py)
- **Reward Function & Curriculum Code:** [`objects/desk_lamp_st3215/reward.py`](../objects/desk_lamp_st3215/reward.py) and [`objects/real_desk_lamp/reward.py`](../objects/real_desk_lamp/reward.py)
- **Hardware BOM, Battery Math & Build Guide:** [`objects/desk_lamp_st3215/BUILD.md`](../objects/desk_lamp_st3215/BUILD.md)
