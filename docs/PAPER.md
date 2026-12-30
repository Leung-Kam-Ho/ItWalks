# Emergent Pixar-Style Hopping and Multi-Action Character Control via Phase-Structured Reward Shaping and Servo-Envelope Curricula on a Hardware-Feasible Desk Lamp

**Technical Report / Sim-to-Real Study — `ItWalks` ([`objects/desk_lamp_st3215`](../objects/desk_lamp_st3215), [`objects/real_desk_lamp`](../objects/real_desk_lamp), & [`objects/real_desk_lamp_dr`](../objects/real_desk_lamp_dr))**  
**Platform:** MuJoCo (`implicitfast`, $\Delta t_{\text{sim}} = 4\text{ ms}$, 50 Hz control) · CleanRL PPO · Feetech ST3215-HS (12 V)

---

## Abstract

Generating expressive, characterful locomotion and reactive gestures—such as Pixar's *Luxo Jr.* hopping forward, hopping backward, nodding affirmatively, and self-righting after a tumble—on an underactuated physical robot driven by low-cost hobby serial-bus servos presents a coupled control, morphological, and constrained reinforcement-learning (RL) optimization problem. Unlike unconstrained simulation characters, a real **0.671 kg (671.1 g)** bolted carbon/3D-printed desk lamp actuated by three Feetech ST3215-HS servos (1.96 N·m stall, 11.10 rad/s no-load, 0.588 N·m continuous thermal limit) must transfer vertical momentum into a heavy 391.5–450 g electronics base (~58–61% of total mass) using only three planar pitch hinges (world-frame `+Y` pitch axes), zero roll/yaw actuation, and yaw-invariant 19-D onboard IMU/encoder observations (`obs_mode: imu`).

In this technical report, we present a **complete, self-contained specification of the reward-engineering methodology** alongside the full end-to-end sim-to-real pipeline—culminating in **hands-free airborne hopping on the physical 3D-printed robot**:

1. **Morphological co-design & servo-envelope curriculum (`desk_lamp_st3215`, 0.735 kg):** Combining rearward base CoM balancing with a 4-phase launch-then-tuck reward and a three-stage survival-safe curriculum (`ctx.train_progress`) yields buoyant 1.0 Hz Pixar hopping (`10/10` survival, `+2.41 m` / 8 s, `+10.9 cm` peak lift, `0.0%` saturation, `0.0%` ST3215-HS envelope violations, `OK / OK / OK`). The lamp's signature pre-jump anticipation dip ($q_1 = +0.57\text{–}0.65\text{ rad}$) and horizon-locked gaze ($\cos\theta_{\text{gaze}} = 0.97$) **emerge organically** from thermal RMS limits, world-frame gaze stabilization, and maximum-stroke launch physics.
2. **Scale-calibrated 24-part Fusion 360 CAD validation (`real_desk_lamp`, 0.671 kg):** Exporting analytic `.step` geometry (`itwalks export-step`) into Fusion 360, calibrating all 15 physical components on a precision scale (`671.1 g`, 24 links: `3× 62.1 g` ST3215-HS servos + aluminum horns, `186.5 g` 3S LiPo + ESP32-S3 controller, `16.0 g` 4 mm anti-slip pad, `11.2 g` Wheeltec/Yesense H30 IMU, `12.7 g` / `11.7 g` twin 8 mm CF tubes, stiffer 3D-printed mounts), and training with `imu_noise_std = 0.04`, analytical cone-rim floor clearance (`>= 145 mm`), and phase-aware non-launch smoothing achieves **`10/10` survival**, **`+2.54 m` / 10 s**, **`+11.0 cm` peak lift**, **`OK / OK / OK`** (`1.78 N·m` peak, `0.521 / 0.478 / 0.087 N·m` RMS, `ENV_MAX = 0.93 / 0.78 / 0.86`, `0.0%` saturation, `0.0%` envelope violations), `+130 mm` minimum shade rim clearance, and **zero exact STL self-collisions**.
3. **Unified multi-action reward taxonomy on shared CAD hardware (`--action`):** We present exact closed-form reward formulations across **three distinct constraint-enforcement families** on the exact same `671.1 g` physical lamp: (i) additive curriculum-ramped barriers with non-launch smoothing for `1.0 Hz` forward hop (`default`) and `1.2 Hz` single-arc backward hop (`hop_back`: `-1.08 m` / 10 s, `24.8%` airtime, `0.981` forward gaze, `OK ×3`, `1.75 mm` min STL clearance), (ii) purely Markov piecewise-linear envelope + slew barriers with a 360° fallen-state `reset_state` hook covering left/right side-falls, forward nose-dives, back-falls, and `180°` tumbles (`get_up`: `10/10` survival, `77.8%` stood up across 360° falls, `0.173 / 0.362 / 0.076 N·m` RMS, `0` STL collisions), and (iii) strictly non-negative multiplicative rolling-memory gating centered on `idle_pose` for grounded expressive nodding (`nod`, `0.5 Hz`: `10/10`, `upright = 1.000`, `1.2 cm` drift, `ENV_MAX = 0.44 / 0.59 / 0.30`, `3.11 mm` STL clearance, max startup step jump cut from `30.5°` to `4.07°`).
4. **Live hardware actuator characterization, standalone bundle & hands-free sim-to-real transfer:** Bench testing the real ST3215-HS bus and H30 IMU exposed a critical **double-droop** pathology (`sim_pos` vs. `target` command stream, halving effective stiffness from `10.0` to `5.0 N·m/rad`), measured real proportional stiffness (`kp_real ≈ 10.0 N·m/rad`, within `0.5%` of MuJoCo), internal load ramp (`~85–95 ms`), and 3S LiPo sag (`12.3 V -> 10.9–11.1 V` at `5.06 A`). Exporting all four skills into the zero-`itwalks`-dependency standalone repo ([`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle)) with `target`-stream control, `<2 ms` H30 USB-Serial draining, and quintic auto-idle return achieves **clean, hands-free airborne forward hopping on real desk hardware**.

---

## 1. Problem Formulation

### 1.1 Underactuated Dynamics & Hardware-Deployable Observation Space

The robot consists of four rigid sub-assemblies—`base_link`, `lower_arm` ($L_1 = 0.250\text{ m}$ primitive / $0.253\text{ m}$ CAD), `upper_arm` ($L_2 = 0.210\text{ m}$ primitive / $0.213\text{ m}$ CAD), and `shade_head`—connected by three revolute pitch joints $\mathbf{q} = [q_0, q_1, q_2]^\top$ (`lower_arm_hinge`, `upper_arm_hinge`, `shade_hinge`) resting on an unactuated 6-DoF floating base (`freejoint`).

Because there are **no roll or yaw actuators**, any lateral asymmetry or roll velocity at touchdown accumulates open-loop across hops until tip-over. Furthermore, every policy operates strictly in hardware-deployable **`obs_mode: imu`** ($\mathcal{O} \subset \mathbb{R}^{19}$):

$$
\mathbf{o}_t = \Big[\underbrace{\mathbf{g}_{\text{local}}}_{\mathbb{R}^3},\quad \underbrace{\boldsymbol{\omega}_{\text{local}}}_{\mathbb{R}^3},\quad \underbrace{\mathbf{q}}_{\mathbb{R}^3},\quad \underbrace{\dot{\mathbf{q}}}_{\mathbb{R}^3},\quad \underbrace{\mathbf{a}_{t-1}}_{\mathbb{R}^3},\quad \underbrace{\sin(2\pi f_1 t),\cos(2\pi f_1 t),\sin(2\pi f_2 t),\cos(2\pi f_2 t)}_{\mathbb{R}^4}\Big]
$$

where $\mathbf{g}_{\text{local}}$ and $\boldsymbol{\omega}_{\text{local}}$ are measured directly in the mounted IMU frame (`imu_body: h30_imu_1` on `real_desk_lamp`, trained with Gaussian IMU noise $\sigma_{\text{imu}} = 0.04$), $\mathbf{a}_{t-1} \in [-1, 1]^3$ is the previous normalized policy action, and $(f_1, f_2)$ are per-action harmonic phase clock frequencies configured via `phase_clock_hz` (`[1.0, 2.0]` Hz for `default` and `get_up`; `[1.2, 2.4]` Hz for `hop_back`; `[0.5, 1.0]` Hz for `nod`). Choosing an integer second harmonic $f_2 = 2 f_1$ (rather than the default 2.5 Hz) guarantees $\mathrm{lcm}(1/f_1, 1/f_2) = 1/f_1$, eliminating odd/even double-hop phase aliasing across alternating cycles. Notice that $\mathbf{o}_t$ contains **no global $(x, y, z)$ coordinates and no compass yaw**, allowing direct export to a zero-dependency C99 microcontroller header (`policy.h`, ~22.2 KB FP32 for a `64 -> 64` Tanh MLP) or standalone JSON runtime (`policy.json`).

### 1.2 Real Actuator Dynamics, Envelope Constraints & Numerical Stability

Actions $\mathbf{a}_t \in [-1, 1]^3$ map affinely onto per-joint position-servo targets inside `ctrlrange` $= [\mathbf{q}_{\min}, \mathbf{q}_{\max}]$:

$$
q_{\text{des},i} = q_{\min,i} + \frac{a_{t,i} + 1}{2} (q_{\max,i} - q_{\min,i})
$$

with `real_desk_lamp` ranges $[-1.1, 1.1]$, $[-1.25, 0.78]$, and $[-1.85, 0.85]\text{ rad}$. Each internal hinge is modeled as a realistic position-servo PD actuator with gains $k_p = [10.5, 10.0, 4.8]\text{ N}\cdot\text{m/rad}$, $k_v = [0.20, 0.16, 0.08]\text{ N}\cdot\text{m}\cdot\text{s/rad}$, torque clamp `forcerange` $= [\pm 1.85, \pm 1.85, \pm 1.40]\text{ N}\cdot\text{m}$, reflected gearbox armature $I_{\text{arm}} = 0.0016\text{ kg}\cdot\text{m}^2$, and implicit joint damping $b = 0.06\text{ N}\cdot\text{m}\cdot\text{s/rad}$ (`desk_lamp_st3215`) or $b = 0.04\text{ N}\cdot\text{m}\cdot\text{s/rad}$ (`real_desk_lamp`). The unclipped PD torque demand and MuJoCo-clamped actuator torque are:

$$
\tau_{\text{pd},i}(t) = k_{p,i}(q_{\text{des},i} - q_i) - k_{v,i}\dot{q}_i, \qquad \tau_i(t) = \mathrm{clip}\big(\tau_{\text{pd},i}(t), -\tau_{\text{clamp},i}, \tau_{\text{clamp},i}\big)
$$

Every joint $i \in \lbrace 0, 1, 2 \rbrace$ must simultaneously pass **four hardware feasibility gates** (evaluated by `itwalks bench --servo st3215-hs`) plus **MuJoCo `implicitfast` numerical stability**:

1. **Stall torque ceiling:** $\max_t |\tau_i(t)| \le \tau_{\text{stall}} = 1.96\text{ N}\cdot\text{m}$ (and `0.0%` clamp saturation at `forcerange`)
2. **No-load speed ceiling:** $\max_t |\dot{q}_i(t)| \le \omega_0 = 106\text{ RPM} = 11.1003\text{ rad/s}$
3. **Linear DC motor back-EMF torque–speed envelope:**

$$
u_i(t) \triangleq \frac{|\tau_i(t)|}{\tau_{\text{stall}}} + \frac{|\dot{q}_i(t)|}{\omega_0} \le 1.0 \quad \forall t
$$

4. **Continuous thermal duty ceiling (30% stall RMS):**

$$
\tau_{i,\text{rms}} = \sqrt{\frac{1}{T}\sum_{t=1}^{T}\tau_i(t)^2} \le \tau_{\text{cont}} = 0.30 \cdot \tau_{\text{stall}} = 0.588\text{ N}\cdot\text{m}
$$

5. **Implicit integrator stability audit:** With $\Delta t_{\text{sim}} = 0.004\text{ s}$ and effective inertia $I_{\text{eff},i} = I_i + I_{\text{arm}}$, all three joints satisfy $k_{v,i}\Delta t_{\text{sim}} / I_{\text{eff},i} \le 0.25$ (`0.048 / 0.078 / 0.162`) and $k_{p,i}\Delta t_{\text{sim}}^2 / I_{\text{eff},i} \le 0.08$ (`0.010 / 0.019 / 0.039`).

---

## 2. Morphological Co-Design & Mass-Distribution Physics

Before reward shaping can succeed, the physical mass distribution must admit a dynamically feasible hopping trajectory inside $u_i(t) \le 1.0$ and $\tau_{i,\text{rms}} \le 0.588\text{ N}\cdot\text{m}$.

### 2.1 Vertical Momentum-Transfer Coupling

Because the circular base *is* the foot (there are no legs extending below it), full-base liftoff occurs only when the upper body (mass $m_u = m_{\text{lower}} + m_{\text{upper}} + m_{\text{shade}}$) accelerates upward to vertical velocity $v_{u,z}$ and decelerates against the shoulder/elbow joints, transferring upward momentum to the combined system $M = m_b + m_u$:

$$
v_{\text{cm},z} = \frac{m_u}{m_b + m_u} v_{u,z}, \qquad h_{\text{ballistic}} \approx \frac{v_{\text{cm},z}^2}{2g}
$$

This creates a fundamental two-sided trade-off under a speed-limited, thermally-limited servo:
- **Too little upper mass ($m_u \ll m_b$):** Even at the full $\omega_0 = 11.10\text{ rad/s}$ servo speed ceiling, $m_u v_{u,z}$ cannot impart enough impulse to lift the heavy base cleanly off the desk.
- **Too much distal head mass ($m_{\text{shade}} \ge 135\text{ g}$):** The combined static elbow gravity torque $\tau_{g,1} = [m_{\text{upper}} x_{\text{upper}} + m_{\text{shade}}(L_2 + x_{\text{shade}})] g$ reaches $\approx 0.48\text{ N}\cdot\text{m}$ ($\sim 81\%$ of the $0.588\text{ N}\cdot\text{m}$ thermal RMS budget at rest, with the shade alone contributing $\approx 0.33\text{ N}\cdot\text{m}$, or $56\%$), leaving insufficient headroom for dynamic launch impulses.

### 2.2 Three Non-Obvious Hardware Findings

A systematic 20-configuration PPO + `st3215-hs` sweep from $m_b = 250\text{ g}$ to $750\text{ g}$ established three structural design principles embedded in [`objects/desk_lamp_st3215/model.urdf`](../objects/desk_lamp_st3215/model.urdf) and [`objects/desk_lamp_st3215/BUILD.md`](../objects/desk_lamp_st3215/BUILD.md):

1. **Rearward Base CoM Offset ($x_{\text{base}} = -18\text{ to }-26\text{ mm}$):** The forward-reaching `upper_arm` (210 mm) and `shade_head` pull the resting CoM forward by +18–25 mm. Mounting the 166 g 3S LiPo transversely at $x \approx -55\text{ to }-60\text{ mm}$ inside the Ø 190 mm base shifts the combined `base_link` CoM rearward to $x \approx -18\text{ to }-26\text{ mm}$, centering the standing whole-lamp CoM near the base center (`x = -0.3 mm` on `real_desk_lamp`). At $m_b = 450\text{ g}$, this single layout change doubled forward distance (+0.88 m → +1.70–1.80 m) while *reducing* `lower_arm_hinge` RMS torque. *(As analyzed in Section 7.1, this same rearward battery creates a large mechanical lever-arm asymmetry between forward and backward hopping.)*
2. **Keep the Elbow Servo at the Elbow (Do Not Relocate to Base):** Relocating the 55 g elbow servo into `base_link` via belt/linkage (`lower_arm`: 75 g → 30 g) actually *increased* thermal RMS (0.681 N·m vs. 0.532 N·m). Because `lower_arm` is swept backward by $-0.20\text{ rad}$ ($-11.5^\circ$) in the neutral Z-stance, the elbow servo sits behind the shoulder pivot and acts as a **passive static gravity counterbalance** against the forward upper arm and shade.
3. **Thermal Ceiling & Bolted-Hardware Sweet Spot (0.67–0.74 kg):** Pushing $m_b$ upward monotonically increases `lower_arm_hinge` RMS until crossing the continuous thermal boundary between 600 g (0.584 N·m, `OK`) and 650 g (0.598 N·m, `THERMAL WARN`). Accounting honestly for real aluminum 25T horns, 3D-printed clamps, brass heat-set inserts, bearings, fasteners, and electronics yields the **0.735 kg primitive target** (450 g base / 110 g lower arm / 105 g upper arm / 70 g shade, 61.2% base ratio), the initial **0.701 kg Fusion 360 CAD milestone** (105.7 g poured silicone pad), and the final scale-measured **0.671 kg (671.1 g) physical hardware build** (391.5 g base with 16.0 g 4 mm anti-slip pad / 107.1 g lower / 105.1 g upper / 67.4 g shade, 58.3% base ratio).

---

## 3. Reward Engineering Methodology: Complete Closed-Form Specification

A central contribution of `ItWalks` is a **modular, physics-first reward construction methodology** that scales from a single hopping gait to an entire multi-action character repertoire while strictly honoring real actuator limits. Every reward function in this study is assembled from **six orthogonal building blocks**:

$$
r_t = \underbrace{r_{\text{task}}(\phi_t, \mathbf{s}_t)}_{\text{1. Behavioral objective}} + \underbrace{r_{\text{alive}}(\mathbf{s}_t, \alpha)}_{\text{2. Survival / fall wall}} + \underbrace{r_{\text{att}}(\mathbf{s}_t, \alpha) + r_{\text{cam}}(\mathbf{s}_t)}_{\text{3. Attitude and world gaze}} - \underbrace{c_{\text{planar}}(\mathbf{s}_t) - c_{\text{smooth}}(\mathbf{a}_t, \mathbf{s}_t)}_{\text{4. Planar and actuation reg.}} - \underbrace{c_{\text{env}}(\mathbf{s}_t, \mathbf{a}_t, \alpha) - c_{\text{therm}}(\mathbf{s}_t, \alpha)}_{\text{5. Servo envelope and thermal walls}} - \underbrace{c_{\text{coll}}(\mathbf{q}_t)}_{\text{6. Exact-STL guard}}
$$

where $\phi_t = (t \bmod T_{\text{gait}}) / T_{\text{gait}} \in [0, 1)$ is the normalized gait phase ($T_{\text{gait}} = 1/f_1$) and $\alpha \in [0, 1]$ (`ctx.train_progress`) is the normalized training progress (held strictly at $\alpha = 1.0$ during deterministic evaluation, benchmarks, and `--resume`).

```mermaid
flowchart LR
    B1["1. Exact Contact &<br/>Decoupled Attitude<br/>(no inchworming /<br/>no false pitch falls)"] --> B2["2. Linear-Quadratic<br/>Pose Attractors<br/>(non-vanishing<br/>global gradient)"]
    B2 --> B3["3. Phase-Structured<br/>Task Objective<br/>(positive-only flight +<br/>launch-then-tuck)"]
    B3 --> B4["4. World-Frame Gaze<br/>& Planar Damping<br/>(camera lock +<br/>XZ-plane stability)"]
    B4 --> B5["5. Curriculum Servo<br/>& Thermal Barriers<br/>(back-EMF + PD-demand +<br/>frame-0 slew + RMS)"]
    B5 --> B6["6. Markov Exact-STL<br/>Clearance Guard<br/>(0 mesh collisions)"]
```

Below we give the **exact closed-form equations and every constant** for the flagship `1.0 Hz` forward hop (`objects/real_desk_lamp/reward.py`), followed by the exact constraint-barrier equations in Section 4 and the complete closed-form equations for all three additional skills (`hop_back`, `get_up`, `nod`) in Section 7.

### 3.1 Exact Contact Topology & Pitch-Independent Attitude Decomposition

Unconstrained locomotion rewards on a desk lamp fail via two classic reward hacks:

1. **Inchworm crawling:** Resting on both the base rim and the yellow shade rim to scoot forward without hopping. Height heuristics (`shade_z > h_min`) fail because `shade_head`'s origin sits at the wrist hinge while its rim extends ~8 cm lower. Instead, `_inspect_floor_contacts()` scans MuJoCo's exact contact array `data.contact[:data.ncon]` against geom `"floor"` to produce binary flags `(base_in_contact, non_base_contact)`. On multi-body CAD URDFs, all fixed-joint base sub-links (`base_link`, `silicone_base_1`, `servo_base_mount_1`, `st3215_hs_2_1`, `battery_holder_1`, `battery_1`, `h30_imu_1`) form the valid foot set $\mathcal{B}_{\text{base}}$. True airborne flight is defined strictly as:

$$
\mathbb{I}_{\text{air}} = \mathbb{I}\big(\neg\text{contact}_{\text{base}} \land \neg\text{contact}_{\text{non-base}}\big)
$$

2. **False heading termination during dynamic hop pitch:** Standard heading checks using $R_{0,0} = \cos\psi \cos\theta$ falsely terminate clean vertical-plane hops whenever the base pitches nose-up/nose-down ($\theta \approx \pm 45^\circ$) during takeoff. We decouple the base rotation matrix $\mathbf{R} \in SO(3)$ into four orthogonal scalars:

$$
r_{\text{up}} = R_{2,2}, \qquad s_{\text{roll}} = |R_{2,1}|, \qquad s_{\text{pitch}} = |R_{2,0}|, \qquad \cos\psi = \frac{R_{0,0}}{\sqrt{R_{0,0}^2 + R_{1,0}^2}}
$$

Episode termination for locomotion tasks (`default`, `hop_back`) fires iff:

$$
\text{fallen} = \text{contact}_{\text{non-base}}  \lor  (r_{\text{up}} < 0.45)  \lor  (s_{\text{roll}} > 0.45)  \lor  (\cos\psi < 0.30)
$$

allowing dynamic pitch up to $\arccos(0.45) \approx 63^\circ$ in the XZ plane while rejecting any non-base floor contact, lateral roll beyond $\arcsin(0.45) \approx 27^\circ$, or heading twist beyond $\arccos(0.30) \approx 72^\circ$.

### 3.2 Broad Linear–Quadratic Posture Attractors & Complete Reference Pose Table

Gaussian pose kernels $\exp(-\beta \Vert \mathbf{q} - \mathbf{q}^* \Vert^2)$ suffer from vanishing gradients whenever a joint starts far from its target (e.g., an arm hyper-extended at $-1.2\text{ rad}$), stalling early locomotion discovery. For hopping tasks (`desk_lamp_st3215`, `real_desk_lamp`, `hop_back`), `_pose_reward()` combines a broad linear cone with a smooth quadratic restoring bowl:

$$
R_{\text{pose}}(\mathbf{q}, \mathbf{q}^*; s, \mathbf{w}) = s \left(\max\left(0,\quad 1 - \frac{\sqrt{\sum_{i=0}^{2} w_i (q_i - q_i^*)^2 + 10^{-8}}}{2.2}\right) - 0.30 \sum_{i=0}^{2} w_i (q_i - q_i^*)^2\right)
$$

This guarantees a non-vanishing restoring gradient across the full $[-1.85, +1.1]\text{ rad}$ joint space while staying shallow enough near the basin for physics and thermal duty constraints to bend the trajectory optimally. (By contrast, bounded stationary/recovery skills `get_up` and `nod` use strictly positive exponential kernels $\exp(-k \sum_i w_i (q_i - q_i^*)^2) \in (0, 1]$, detailed in Sections 7.2–7.3.)

**Table 1. Complete Reference Posture Vectors $[q_0, q_1, q_2]$ (rad) and Pose Weights $\mathbf{w}$ Across All Policies.**

| Policy / Action | $\mathbf{Q}_{\text{STAND}}$ | $\mathbf{Q}_{\text{CROUCH}}$ | $\mathbf{Q}_{\text{HOP}}$ | $\mathbf{Q}_{\text{TUCK}}$ | $\mathbf{Q}_{\text{LAND}}$ | Pose Weights $\mathbf{w}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `desk_lamp_st3215` (1.0 Hz fwd) | `[-0.04, -0.14, -0.98]` | `[-0.12, +0.34, -0.34]` | `[-0.08, -1.08, -0.55]` | `[+0.28, +0.58, -1.25]` | `[+0.06, +0.20, -0.78]` | `[0.65, 1.35, 0.75]` |
| `real_desk_lamp` (1.0 Hz fwd) | `[-0.12, +0.55, -1.55]` | `[-0.25, +0.62, -1.55]` | `[-0.08, -1.08, -0.45]` | `[+0.05, +0.35, -1.50]` | `[-0.10, +0.45, -1.48]` | `[0.65, 1.35, 0.75]` |
| `real_desk_lamp` `hop_back` (1.2 Hz) | `[-0.12, +0.52, -1.52]` | `[-0.45, +0.62, -1.40]` | `[+0.20, -0.95, -0.60]` | `[-0.15, +0.58, -1.52]` | `[-0.12, +0.48, -1.48]` | `[0.65, 1.30, 0.75]` *(hop: `[0.12, 1.45, 0.55]`)* |
| `real_desk_lamp` `get_up` | `[-0.14, +0.50, -1.52]` | `Q_SIDE_UNROLL = [-0.78, -1.18, -1.75]` | — | — | — | `[0.90, 1.20, 0.75]` *(exp kernel)* |
| `real_desk_lamp` `nod` (0.5 Hz) | `[-0.30, +0.55, -1.37]` *(idle)* | `Q_UP = [-0.34, +0.42, -1.65]` | `Q_DN = [-0.22, +0.62, -0.78]` | — | — | `[1.60, 1.60, 2.60]` *(exp kernel)* |

Notice three physically grounded posture choices on the real `671.1 g` hardware: (i) $\mathbf{Q}_{\text{STAND}}$ places $q_1 \approx +0.50\text{–}0.55\text{ rad}$ and $q_2 \approx -1.37\text{–}1.55\text{ rad}$ so the head sits close to the shoulder vertical axis while gazing straight ahead along $+X$ (minimizing static gravity torque); (ii) `default`'s $\mathbf{Q}_{\text{TUCK}} = [+0.05, +0.35, -1.50]$ avoids pitching the shoulder past $+0.18\text{ rad}$ at touchdown so the yellow shade rim never strikes the desk under physical servo droop; and (iii) `nod` centers $\mathbf{Q}_{\text{STAND}}$ directly on `idle_pose = [-0.30, +0.55, -1.37]` so triggering `nod` from idle has zero startup fling, while every target $q_1 \le 0.62\text{ rad}$ stays safely inside the exact-STL elbow-horn clearance boundary.

### 3.3 Complete Closed-Form Phase Equations (`real_desk_lamp`, 1.0 Hz Forward Hop)

Let $z_{\text{rest}} = 0.015\text{ m}$ (4 mm anti-slip pad bottom at $z = -15.0\text{ mm}$ in `base_link`; `0.011 m` on `desk_lamp_st3215`), clearance $h = \max(0, z_{\text{base}} - z_{\text{rest}})$, base linear/angular velocities $(v_x, v_y, v_z, \omega_x, \omega_y, \omega_z)$, forward CoM velocity $v_{\text{fwd}}$, world-frame bulb axis $\hat{\mathbf{d}} = \mathbf{R}_{\text{shade}}\hat{\mathbf{d}}_{\text{local}}$, and curriculum ramp $\gamma = \mathrm{clip}((\alpha - 0.14)/0.20, 0, 1)$. On `real_desk_lamp`, the 1.0 Hz cycle splits into four beats at $\phi_1 = 0.17$, $\phi_2 = 0.60$, $\phi_3 = 0.72$:

```mermaid
flowchart LR
    P1["Phase 1: Crouch & Aim<br/>φ ∈ [0.00, 0.17)<br/>Grounded + coil Q_STAND → Q_CROUCH"] --> P2["Phase 2: Launch & Flight<br/>φ ∈ [0.17, 0.60)<br/>Parabolic arc + air-gated vx +<br/>Q_HOP → Q_TUCK → Q_LAND"]
    P2 --> P3["Phase 3: Cushion Landing<br/>φ ∈ [0.60, 0.72)<br/>Anti-bounce + velocity damping + Q_LAND"]
    P3 --> P4["Phase 4: Alert Settle & Scan<br/>φ ∈ [0.72, 1.00)<br/>Grounded stillness + world-frame gaze"]
    P4 --> P1
```

**Phase 1 — Crouch & Anticipation ($\phi \in [0.00, 0.17)$):** Define $u_c = \min(1, \phi / (0.17 \cdot 0.85))$ and interpolated target $\mathbf{q}^*_c = (1 - u_c)\mathbf{Q}_{\text{STAND}} + u_c\mathbf{Q}_{\text{CROUCH}}$:

$$
r_{\text{P1}} = R_{\text{pose}}(\mathbf{q}, \mathbf{q}^*_c; 1.40) + r_{\text{gnd},1} + 0.75 r_{\text{up}}^+ - 0.70|v_x| - c_{z,1}(\phi) v_z^+ - 4.50 \mathrm{mean}\big((\mathbf{a}_t - \mathbf{a}_{t-1})^2\big) - 0.10\min\big(\mathrm{mean}(\dot{\mathbf{q}}^2), 20\big)
$$

where $r_{\text{gnd},1} = +0.90$ if $(\text{contact}_{\text{base}} \land h < 0.012)$ else $-3.40\min(1, \max(0.30, h/0.025))$, and $c_{z,1}(\phi) = 0.65$ for $\phi < 0.13$ else $0.30$ (easing early upward-velocity damping right before liftoff). The non-launch action-rate and velocity regularization keeps the anticipation crouch fluid on real servos without reducing launch impulse.

**Phase 2 — Launch, Parabolic Flight & Mid-Air Apex Tuck ($\phi \in [0.17, 0.60)$):** Define normalized flight progress $\tilde{\phi} = (\phi - 0.17)/(0.60 - 0.17) \in [0, 1)$, target clearance $h_{\max} = 0.250\text{ m}$, target speed $v_{\max} = 2.20\text{ m/s}$, and parabolic reference $h^*(\tilde{\phi}) = h_{\max} \cdot 4\tilde{\phi}(1 - \tilde{\phi})$:

$$
r_{\text{P2}} = r_{\text{takeoff}} + r_{\text{arc}} + r_{\text{lift}} + r_{\text{air}} + r_{\text{vel}} + r_{\text{stretch}} - (1.20 + 1.60\gamma)(s_{\text{pitch}} - 0.34)^+
$$

with each positive flight incentive defined explicitly as:

$$
r_{\text{takeoff}} = \begin{cases} 12.50\min(v_z^+, 2.50), & \tilde{\phi} < 0.34 \\ 0, & \text{otherwise} \end{cases}, \qquad r_{\text{arc}} = 2.00\max\left(0, 1 - \frac{|h - h^*(\tilde{\phi})|}{0.180}\right)
$$

$$
r_{\text{lift}} = 35.0\frac{\min(h, 0.250)}{0.250} + 38.0\frac{\min((h - 0.120)^+, 0.130)}{0.130}, \qquad r_{\text{air}} = 3.80 \cdot \mathbb{I}\big(0.10 \le \tilde{\phi} \le 0.90 \land \mathbb{I}_{\text{air}} \land h > 0.020 \land v_x > 0.15\big)
$$

$$
r_{\text{vel}} = \begin{cases} 13.0\min(v_x, v_{\max})\Big(g_{\text{floor}} + (1 - g_{\text{floor}}) g_{\text{air}}\Big) - 1.5(v_x - v_{\max})^+, & v_x \ge 0 \\ 2.0 v_x, & v_x < 0 \end{cases}
$$

where $g_{\text{air}} = 1.0$ if $\mathbb{I}_{\text{air}}$ else $\min(1, h / 0.022)$ and $g_{\text{floor}} = 0.28 - 0.16\gamma$ (giving a small ground-velocity gradient early so PPO discovers forward momentum, then shifting 88% of speed reward strictly onto airborne flight). The launch-then-tuck posture term $r_{\text{stretch}}$ drives upward extension during ascent ($\tilde{\phi} \in [0.02, 0.26]$: $R_{\text{pose}}(\mathbf{q}, \mathbf{Q}_{\text{HOP}}; 1.50)$), transitions to a curriculum-blended mid-air apex tuck ($\tilde{\phi} \in [0.32, 0.72]$: $R_{\text{pose}}(\mathbf{q}, (1 - \gamma)\mathbf{Q}_{\text{HOP}} + \gamma\mathbf{Q}_{\text{TUCK}}; 1.60)$), and hints at pre-land cushioning ($\tilde{\phi} > 0.72$: $R_{\text{pose}}(\mathbf{q}, \mathbf{Q}_{\text{LAND}}; 0.65)$).

> **Why Launch-Then-Tuck Raises `base_z` by +4.5 cm:** Computing the whole-robot CoM Jacobian $\partial z_{\text{cm}} / \partial \mathbf{q}$ on `real_desk_lamp` gives $\partial z_{\text{cm}} / \partial q_0 = -0.038\text{ m/rad}$ and $\partial z_{\text{cm}} / \partial q_1 = -0.042\text{ m/rad}$ near full extension. Therefore, sweeping both $q_0$ and $q_1$ **positive** toward $\mathbf{Q}_{\text{TUCK}} = [+0.35, +0.65, -1.55]$ in mid-air pulls the arm downward relative to the base, which by conservation of linear momentum **lifts `base_link` upward relative to the ballistic CoM trajectory** (raising peak `base_z` from `0.091 m` at liftoff to `0.142 m` at apex).

> **Positive-Only Flight Principle:** Phases 1, 3, and 4 penalize leaving the floor, whereas Phase 2 contains **no negative "still on the ground" penalty** on `real_desk_lamp` and `desk_lamp_st3215`. Adding a harsh negative grounded penalty inside Phase 2 scares PPO into risk-averse standing still during early exploration; keeping flight shaping purely positive allows Gaussian exploration to break through cleanly into airborne flight.

**Phase 3 — Cushioned Follow-Through Landing ($\phi \in [0.60, 0.72)$):**

$$
r_{\text{P3}} = r_{\text{gnd},3} + 1.15 r_{\text{up}}^+ + R_{\text{pose}}(\mathbf{q}, \mathbf{Q}_{\text{LAND}}; 0.65) - \Big(0.70|v_x| + 0.65 v_z^+ + 0.35|\omega_y| + 0.40|\omega_x| + 0.40|\omega_z| + 5.00\mathrm{mean}\big((\mathbf{a}_t - \mathbf{a}_{t-1})^2\big) + 0.14\min\big(\mathrm{mean}(\dot{\mathbf{q}}^2), 20\big)\Big)
$$

where $r_{\text{gnd},3} = +1.25$ if $(\text{contact}_{\text{base}} \land h < 0.012)$ else $-2.20\min(1, \max(0.25, h/0.025))$ (suppressing secondary rebound bounces).

**Phase 4 — Alert Settle, Thermal Cooling & Horizon Scan ($\phi \in [0.72, 1.00)$):**

$$
r_{\text{P4}} = r_{\text{gnd},4} + 1.25 r_{\text{up}}^+ + R_{\text{pose}}(\mathbf{q}, \mathbf{Q}_{\text{STAND}}; 1.40) + 3.20 \hat{d}_x^+ - 1.60|\hat{d}_z| - c_{\text{still}}
$$

where $r_{\text{gnd},4} = +1.00$ if $(\text{contact}_{\text{base}} \land h < 0.010)$ else $-2.00\min(1, \max(0.25, h/0.025))$ and

$$
c_{\text{still}} = 0.75|v_x| + 0.30|v_{\text{fwd}}| + 0.45(|\omega_x| + |\omega_y| + |\omega_z|) + 0.28\min\big(\mathrm{mean}(\dot{\mathbf{q}}^2), 20\big) + 9.00 \mathrm{mean}\big((\mathbf{a}_t - \mathbf{a}_{t-1})^2\big)
$$

**Global Terms Active Across All Phases (`real_desk_lamp`):**

$$
r_{\text{alive}} = \begin{cases} -18.0 - 82.0\gamma, & \text{fallen} \\ 1.50 + 0.90\gamma, & \text{otherwise} \end{cases}, \qquad r_{\text{att}} = 0.45 r_{\text{up}}^+ - \gamma\min\Big(3.5, 16.0(r_{\text{floor}}(\phi) - r_{\text{up}})^+\Big) + 0.90 (\cos\psi)^+
$$

with $r_{\text{floor}}(\phi) = 0.86$ for $\phi < 0.60$ and $0.905$ for $\phi \ge 0.60$, plus all-phase camera stabilization, planar stability, smoothness, and soft STL guard:

$$
r_{\text{cam}} = \mathbb{I}(\phi < 0.72)\big(2.60 \hat{d}_x^+ - 1.50|\hat{d}_z|\big), \qquad c_{\text{planar}} = 1.50 s_{\text{roll}} + 0.22|\omega_x| + 0.65|\omega_z| + 0.35(|y| + |v_y|)
$$

$$
c_{\text{smooth}} = 0.001\Vert \mathbf{a}_t \Vert_2^2 + 0.22 \mathrm{mean}\big((\mathbf{a}_t - \mathbf{a}_{t-1})^2\big) + 0.022\min\big(\mathrm{mean}(\dot{\mathbf{q}}^2), 40\big) + 0.14 \mathrm{mean}(\boldsymbol{\tau}^2)
$$

$$
c_{\text{coll}}(\mathbf{q}) = 4.0(q_0 - 0.72)^+ + 4.0(q_2 - 0.15)^+
$$

**Analytical Shade-Rim Desk Clearance & Landing Forward-Lean Guard (`real_desk_lamp`):** Early physical hardware trials revealed that even when MuJoCo reported `0` floor contacts, a forward-leaning touchdown ($q_0 \approx +25^\circ$, dipping the cone rim to `75.4 mm` in the base frame) caused the real yellow shade to tap the desk under servo lag and gravity droop. Computing the exact analytical lowest point of `cone_shade_1`'s open rim circle ($\mathbf{c}_{\text{rim}} = [6, 6, 80]\text{ mm}$, $r = 54\text{ mm}$) and collar circle ($\mathbf{c}_{\text{col}} = [6, 6, 0]\text{ mm}$, $r = 19\text{ mm}$) in both world and base-plane coordinates ($z_{\text{rim}} = \min(z_{\text{rim,world}}, z_{\text{rim,base}})$) yields a zero-error (`0.00 mm` vs. STL) clearance barrier with $h_{\text{rim}} = 0.145\text{ m}$ and landing lean guard:

$$
c_{\text{rim}} = 85.0(h_{\text{rim}} - z_{\text{rim}})^+ + 2400.0\big((h_{\text{rim}} - z_{\text{rim}})^+\big)^2 + 380.0(0.135 - z_{\text{rim}})^+ + \mathbb{I}(0.38 \le \phi \le 0.72)\cdot 18.0(q_0 - 0.18)^+
$$

keeping the physical cone rim $\ge +130\text{ mm}$ above the desk (`>= +120 mm` in base frame) throughout every hop.

*(On `desk_lamp_st3215`, Phase 1/2 split at $\phi = 0.21$, $r_{\text{cam}}$ applies in Phase 4 only at $1.95\hat{d}_x^+ - 0.45|\hat{d}_z|$, $r_{\text{lift}}$ gates by $0.25$ on ground with $95(h - 0.10)^+$, and Phase 2–3 include explicit `rim_touch_cost` and `heel_snap_cost` terms for zero-shot transfer; see [`objects/desk_lamp_st3215/reward.py`](../objects/desk_lamp_st3215/reward.py).)*

### 3.4 World-Frame Camera / Gaze Stabilization

The bulb/camera optical axis is fixed in the shade's local frame ($\hat{\mathbf{d}}_{\text{local}} = [\sin 0.45, 0, -\cos 0.45]^\top$ on `desk_lamp_st3215`, or directly along `cone_shade_1`'s open $+Z$ mouth $[0, 0, 1]^\top$ on `real_desk_lamp`):

$$
\hat{\mathbf{d}}_{\text{world}} = \mathbf{R}_{\text{shade}} \hat{\mathbf{d}}_{\text{local}}
$$

Rewarding $\hat{d}_{\text{world},x}^+ - c_z|\hat{d}_{\text{world},z}|$ compels the wrist servo to counter-rotate against arm pitch—acting like a vestibulo-ocular gimbal lock along $+X$ regardless of arm elevation. Applying $r_{\text{cam}}$ across all four phases on `real_desk_lamp` keeps an onboard camera mounted inside the bulb aimed downrange (`bulb_fwd_cos = 0.971` over 8 s, `-4.0°` settle pitch), verified visually via `itwalks render --pov cone_shade_1`.

---

## 4. Solving the Constrained-RL Exploration Dilemma: Exact Barrier & Curriculum Equations

Enforcing strict real-servo constraints ($u_i \le 1.0$, $\tau_{i,\text{rms}} \le 0.588\text{ N}\cdot\text{m}$, `0.0%` saturation) during single-stage PPO from scratch exposes **five distinct failure modes** driven by PPO's initial Gaussian noise ($\sigma_0 = e^{-0.5} \approx 0.607$) and MuJoCo position-servo clipping:

1. **Suicide trap (unbounded penalty from step 0):** Random initial actions spike $u_i \in [1.5, 2.2]$. An uncapped wall yields $-50$ to $-100$ per step, making immediate termination (`fallen = True`) higher-return than surviving.
2. **Statue trap (harsh early wall + large fall penalty):** Raising the fall penalty prevents suicide, but penalizing $u_i > 0.88$ harshly from step 0 teaches PPO to freeze motionless ($u_i \approx 0.4$, 0% airtime) rather than risk takeoff spikes.
3. **2-frame launch-cheating trap (permanently capped penalty):** Leaving $c_{\text{env}} \le 15$ capped forever lets PPO pay $-30$ across 2 illegal launch frames ($u_i = 1.6$) to harvest $+150$ across 12 subsequent airborne frames.
4. **Force-clipped zero-gradient plateau:** When MuJoCo clips `qfrc_actuator` at `forcerange` ($\pm 1.85\text{ N}\cdot\text{m}$), penalties written solely on $|\tau_i|$ have **zero gradient** once saturated (`pd_demand` $= 4.0\text{ N}\cdot\text{m}$ looks identical to $1.85\text{ N}\cdot\text{m}$). Adding an **unclipped PD-demand excess** term $(|\tau_{\text{pd},i}| - \tau_{\text{pd,thr}})^+$ restores a clean downhill gradient back inside the actuator range.
5. **Frame-0 `ctrlrange`-midpoint velocity spike:** At $t = 0$, joints rest at $\mathbf{q}(0) = [0, 0, 0]^\top$, whereas an uncalibrated neutral policy output $\mathbf{a}_0 = [0, 0, 0]^\top$ maps to asymmetric `ctrlrange` midpoints $[0.0, -0.235, -0.50]\text{ rad}$—commanding an immediate `-0.50 rad` jump on `shade_hinge` ($\dot{q}_2 \approx 10.3\text{ rad/s}$, $u_2 = 1.34$ on frame 0 alone). Adding a **frame-0..3 startup slew/torque/envelope guard** on $(|q_{\text{des},i} - q_i| - \Delta q_{\text{safe},i})^+$ eliminates every single frame-0 spike.

### 4.1 Three-Stage Survival-Safe Curriculum (`ctx.train_progress`)

To resolve all five failure modes in a **single fresh `uv run itwalks train` run**, [`src/itwalks/ppo.py`](../src/itwalks/ppo.py) broadcasts normalized progress $\alpha \in [0, 1]$ to training environments via `set_train_progress(alpha)`, while deterministic evaluation (`eval_env`), benchmarks, and `--resume` runs **always hold $\alpha = 1.0$**.

Define per-joint soft excess $e_{\text{soft},i} = (u_i - u_{\text{soft}}(\phi))^+$, hard excess $e_{\text{hard},i} = (u_i - u_{\text{hard}}(\phi))^+$, universal ceiling excess $e_{\text{ceil},i} = (u_i - u_{\text{ceil}})^+$, and speed excess $v_{\text{ex},i} = (|\dot{q}_i| - \omega_{\text{thr}}(\phi))^+$. On `real_desk_lamp`, phase-aware thresholds give crisp push-off authority during predictable launch ($\phi \in [0.17, 0.48)$: $u_{\text{soft}} = 0.895$, $u_{\text{hard}} = 0.945$, $\omega_{\text{thr}} = 9.9\text{ rad/s}$) and progressively tighter non-launch smoothing during crouch ($\omega_{\text{thr}} = 5.0\text{ rad/s}$), landing ($\omega_{\text{thr}} = 4.8\text{ rad/s}$, $u_{\text{soft}} = 0.82$, $u_{\text{hard}} = 0.87$), and calm settle ($\omega_{\text{thr}} = 3.2\text{ rad/s}$), plus universal ceiling $u_{\text{ceil}} = 0.955$. Two overlapping ramps control barrier strictness:

$$
\gamma(\alpha) = \mathrm{clip}\left(\frac{\alpha - 0.14}{0.20}, 0, 1\right), \qquad \beta(\alpha) = \mathrm{clip}\left(\frac{\alpha - 0.30}{0.14}, 0, 1\right)
$$

$$
c_{\text{early}} = \min\Big(2.2,\quad 8\sum_i e_{\text{hard},i} + 2\sum_i v_{\text{ex},i}\Big)
$$

$$
c_{\text{raw}} = 26\sum_i \min(e_{\text{soft},i}, 0.4)^2 + 230\sum_i e_{\text{hard},i} + 250\sum_i e_{\text{ceil},i} + 1200\sum_i \min(e_{\text{ceil},i}, 0.4)^2 + 24\sum_i v_{\text{ex},i}
$$

$$
c_{\text{mid}} = \begin{cases} c_{\text{raw}}, & c_{\text{raw}} \le 28 \\ 28 + 8\ln\left(1 + \dfrac{c_{\text{raw}} - 28}{8}\right), & c_{\text{raw}} > 28 \end{cases}, \qquad c_{\text{env}}(\alpha) = (1 - \gamma)c_{\text{early}} + \gamma\Big((1 - \beta)c_{\text{mid}} + \beta c_{\text{raw}}\Big)
$$

- **Stage 1 — Discovery ($\alpha \le 0.14$, first 210k steps):** Bounded $c_{\text{early}} \le 2.2$ and mild `fall_pen` $= -18$ let PPO discover full 11–13 cm airborne hopping cleanly.
- **Stage 2 — Bounded Log-Projection ($\alpha \in [0.14, 0.34]$):** `mid_strict` uses a strictly increasing log-tail above knee $28$ (matching ~70% of max single-tick hop reward) so violations are pulled down smoothly before Stage 3 uncaps, avoiding critic shock. Over this same window, `fall_pen` ramps $-18 \to -100$.
- **Stage 3 — Uncapped Polish ($\alpha \ge 0.44$, final 56% of training while Adam LR is still >55% of $3\times 10^{-4}$):** Releases $\beta \to 1$ into uncapped $c_{\text{raw}}$, driving `ENV_OUT%` and `SAT%` strictly to `0.0%`.

### 4.2 Phase-Aware, Joint-Weighted Thermal Duty Shaping

To satisfy $\tau_{i,\text{rms}} \le 0.588\text{ N}\cdot\text{m}$ without starving launch torque, `real_desk_lamp` applies a **per-joint weighted sum** ($\mathbf{w}_{\text{th}} = [2.35, 0.55, 0.50]$, putting tighter discipline on the thermally bottlenecked `lower_arm_hinge` while leaving `upper_arm_hinge` freer to whip upward) across three phase windows:

$$
c_{\text{therm,strict}}(\phi) = k_{\text{ex}}(\phi)\sum_{i=0}^{2} w_{\text{th},i} \min\Big((|\tau_i| - \tau_{\text{th}}(\phi))^+, 1.8\Big)^2 + k_{\text{sq}}(\phi)\sum_{i=0}^{2} w_{\text{th},i}\tau_i^2 + 6.0\sum_{i=0}^{2}\big((|\tau_i| - 1.70)^+\big)^2
$$

with $(\tau_{\text{th}}, k_{\text{ex}}, k_{\text{sq}}) = (0.65, 1.55, 0.18)$ during push-off $\phi \in [0.10, 0.34]$, $(0.30, 2.80, 0.35)$ during mid-air coast $\phi \in (0.34, 0.48)$, and $(0.22, 5.00, 0.68)$ during crouch/landing/settle, blended from $c_{\text{therm,early}} \le 0.8$ via $\gamma(\alpha)$. Using $\sum_i$ rather than $\mathrm{mean}_i$ prevents the lightly loaded `shade_hinge` (`0.11 N·m` RMS) from diluting thermal pressure on the bottleneck `lower_arm_hinge` by $3\times$.

### 4.3 Three Constraint-Enforcement Families Across Skill Regimes

Extending `real_desk_lamp` beyond forward hopping revealed that no single barrier style is optimal for every skill regime. Across the four skills in Section 7, we use **three complementary, rigorously verified barrier patterns**:

| Barrier Family | Used By | Mathematical Form | When to Use |
| :--- | :--- | :--- | :--- |
| **A. 3-Stage Additive Log-to-Uncapped Wall** | `default`, `hop_back`, `desk_lamp_st3215` | $(1-\gamma)c_{\text{early}} + \gamma((1-\beta)c_{\text{mid}} + \beta c_{\text{raw}})$ (+ quadratic $\beta = u^2$, unclipped PD demand, and frame-0..3 slew guard on `hop_back`) | Dynamic, high-energy locomotion where PPO must first discover ballistic flight before projecting into $u_i \le 1.0$. |
| **B. Pure Markov Piecewise-Linear Wall** | `get_up` | $(0.25 + 0.75\gamma_{\text{fast}})\big(35\sum e_{\text{soft}} + 240\sum e_{\text{hard}} + 1200\sum e_{\text{ceil}} + 300\sum e_{\text{sat}} + 55\sum v_{\text{ex}} + 35\sum e_{\text{pd}} + 50\sum e_{\text{slew}}\big)$ (amplified $4\times$ on ticks 0–2) | Non-terminating recovery skills (`fallen = False`) where episode return stays strongly positive (`+5,300`) and exact 1-tick GAE credit cleanly eliminates every transient spike. |
| **C. Strictly Non-Negative Multiplicative Rolling Gate** | `nod` | $r_t = r_{\text{alive}} + (r_{\text{pose}} + r_{\text{pitch}})\cdot g_{\text{ground}} g_{\text{still}} g_{\text{servo}} g_{\text{tq}} g_{\text{smooth}} g_{\text{coll}}$ with decaying peak memory $m_t = \max(e_t, 0.965 m_{t-1})$ | Grounded precision gestures where reward stays $\ge 0$ everywhere (making early-death suicide impossible) and a single transient spike smoothly suppresses subsequent reward for ~35 ticks (~0.7 s). |

---

## 5. Emergent Pixar Biomechanics on `desk_lamp_st3215` (0.735 kg)

Inspecting steady-state rollouts of the converged 0.735 kg checkpoint ([`checkpoints/desk_lamp_st3215/best.pt`](../checkpoints/desk_lamp_st3215/best.pt)) across 7 consecutive cycles ($t = 1.0\text{–}8.0\text{ s}$) reveals why the learned motion looks strikingly alive—even beyond what was explicitly written into the reference poses.

![Figure 1: Six-frame steady-state hop cycle showing emergent anticipation dip, skyward stretch, parabolic apex, dead-flat touchdown, and target-locked recovery](figures/hop_sequence.png)

*Figure 1. **Emergent 1.0 Hz Pixar-style hop cycle on the 0.735 kg `desk_lamp_st3215` policy** (single continuous steady-state stride, t = 1.82–2.78 s, +30 cm hop). Panels **(a)**–**(f)** trace one full cycle across the four reward phases: **(a)** deep coiled anticipation dip ($q_1 = +0.41\text{ rad}$, $q_2 = -1.38\text{ rad}$, `0.08 W`) during Phase 4 thermal cooling with level horizon gaze (`0.99`); **(b)** crisp shoulder launch impulse ($\tau_0 = -1.45\text{ N}\cdot\text{m}$, `ENV = 0.76`; `0.96` 10-seed peak, `0.0%` saturation); **(c)** high-stroke skyward whip ($q_1 = -0.96\text{ rad}$, `1.37 rad` sweep from `(a)` / `1.61 rad` full cycle); **(d)** clean ballistic apex (`+10.6 cm` stride clearance, `vx = +1.09 m/s`; `+10.9 cm` 10-seed peak); **(e)** dead-flat follow-through touchdown (`upright = 1.000`, `vx = 0.00`, zero rebound); and **(f)** immediate fold back into low-torque, target-locked recovery ($q_1 = +0.44\text{ rad}$, `gaze = 0.99`).*

### 5.1 Quantitative Phase-by-Phase Telemetry (`desk_lamp_st3215`, Steady State)

| Phase | Step Reward | Cycle Reward | Max Clr | Air % | Mean (Min) Upright | Mean Gaze | Peak `ENV` `[L, U, S]` | RMS Torque `[L, U, S]` (N·m) | Mean Mech. Power | Joint Arc `[q0, q1, q2]` (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Crouch** $[0.00, 0.21)$ | +3.23 | +33.7 | 3.5 cm | 0.0% | 0.984 (0.927) | 0.657 | `[0.87, 0.79, 0.56]` | `[0.940, 0.563, 0.108]` | 3.84 W | `[+0.16..+0.45]`, `[-0.36..+0.43]`, `[-1.26..-0.46]` |
| **2. Launch & Flight** $[0.21, 0.60)$ | +22.19 | +434.3 | **10.6 cm** | **61.3%** | 0.895 (0.604) | 0.620 | `[0.92, 0.88, 0.61]` | `[0.488, 0.588, 0.169]` | 3.56 W | `[-0.20..+0.21]`, `[-0.96..+0.56]`, `[-0.83..-0.12]` |
| **3. Cushion Land** $[0.60, 0.72)$ | +6.03 | +36.2 | 0.0 cm | 0.0% | **1.000 (1.000)** | 0.752 | `[0.49, 0.49, 0.45]` | `[0.538, 0.574, 0.084]` | 1.52 W | `[+0.01..+0.07]`, `[+0.56..+0.65]`, `[-1.29..-0.83]` |
| **4. Alert Settle** $[0.72, 1.00)$ | +7.60 | +106.4 | 0.0 cm | 0.0% | **1.000 (1.000)** | **0.968** | `[0.34, 0.42, 0.30]` | **`[0.241, 0.244, 0.025]`** | **0.42 W** | `[-0.06..+0.16]`, **`[+0.40..+0.57]`**, **`[-1.38..-1.26]`** |

### 5.2 Anatomy of the Emergent Deep Dip

Notice a striking discrepancy between the hand-written reference pose $\mathbf{Q}_{\text{STAND}} = [-0.04, -0.14, -0.98]\text{ rad}$ and what the policy actually chooses during Phase 3–4 (**Figure 1(a, f)**): the policy **deliberately folds `upper_arm_hinge` down to $q_1 = +0.57\text{–}0.65\text{ rad}$ ($+33^\circ\text{–}37^\circ$)** while tilting `shade_hinge` up to **$q_2 = -1.38\text{ rad}$ ($-79^\circ$)** and settling `lower_arm_hinge` near $q_0 \in [-0.06, +0.16]\text{ rad}$.

Three physical mechanisms reinforce each other simultaneously:

1. **Thermal Duty-Cycle Cooling:** During Phase 1 launch coil, `lower_arm_hinge` operates at 0.940 N·m RMS. Folding `upper_arm` down to $+0.57\text{–}0.65\text{ rad}$ shortens its horizontal moment arm while centering the upper load—slashing Phase 4 `lower_arm_hinge` RMS to **`0.241 N·m`** (`0.42 W` total mechanical power) and pulling full 10-seed RMS down to **`0.577 N·m <= 0.588 N·m`**.
2. **Emergent Target-Locked Gaze:** Because Phase 4 rewards *world-frame* horizontal gaze $\hat{d}_{\text{world},x}$, folding `upper_arm` downward triggers an exact compensating upward pitch of `shade_hinge`, locking the glowing bulb level on the horizon ($\cos\theta_{\text{gaze}} = 0.968$)—which reads visually as intentional anticipation.
3. **Maximum Acceleration Stroke Under a Speed Ceiling:** Starting from the deep coiled recovery gives `upper_arm_hinge` a continuous **1.61 rad ($92^\circ$) upward sweep** ($+0.65 \to -0.96\text{ rad}$) to accelerate the 285 g upper body upward without exceeding 11.10 rad/s or 1.96 N·m (`0.0%` saturation).

In short, **real actuator physics acted as a natural animation regularizer**: constrained optimization discovered Disney/Pixar's principles of *Anticipation*, *Squash-and-Stretch*, *Follow-Through*, and *Overlapping Action* as the physically optimal solution.

![Figure 2: ST3215-HS per-joint torque-speed envelope and 1.0 Hz torque waveforms on desk_lamp_st3215](figures/st3215_hs_envelope.png)

*Figure 2. **10-seed Feetech ST3215-HS (12 V) servo feasibility audit on `desk_lamp_st3215`** (`--servo st3215-hs`, 400 steps / 8 s; `ENV_MAX = 0.96 / 0.89 / 0.86`, `0.0%` violations, `0.0%` saturation, `2.53 W` combined mean mechanical power). All three joints remain strictly inside the green DC motor back-EMF envelope ($u_i(t) \le 1.0$) and inside the dashed orange continuous thermal band ($\pm 0.588\text{ N}\cdot\text{m}$, `OK / OK / OK`).*

---

## 6. From Primitive URDF to Scale-Calibrated 24-Part Fusion 360 CAD (`real_desk_lamp`)

To bridge the remaining gap between an idealized primitive simulation and a working physical robot, we exported [`objects/desk_lamp_st3215/model.urdf`](../objects/desk_lamp_st3215/model.urdf) into analytic CAD reference `.step` bodies via `itwalks export-step desk_lamp_st3215`, designed the full mechanical assembly in **Fusion 360** ([`objects/real_desk_lamp/`](../objects/real_desk_lamp/)), printed and assembled the hardware, weighed every physical component on a precision scale, and re-imported the calibrated 24-part STL URDF into MuJoCo.

### 6.1 Mechanical Assembly, Scale-Calibrated BOM (`671.1 g`) & `itwalks inspect-urdf`

To prevent silent CAD export errors before printing or training (such as Fusion 360 steel-default link densities $\rho > 5.0\text{ g/cm}^3$, flipped IMU mate orientations, or underestimated 3D-printed shell weights), `ItWalks` provides **`itwalks inspect-urdf <target>`** (`src/itwalks/urdf_inspect.py`). It parses every URDF link, computes exact STL mesh volume $V$ and surface area $A$, infers per-part density $\rho = m / V$, estimates 2-perimeter and 3-perimeter slicer print mass via mean wall thickness $h_{\text{wall}} = 2V/A$, and checks world joint pivot heights, standing CoM, and `imu_body` gravity alignment.

Our Fusion 360 model progressed through two validated milestones: an initial **23-part CAD pre-build estimate (`701.2 g`)** with a `105.7 g` poured silicone base (`14.3 g` bulb, `55 g` bare servo catalog mass), and the **final scale-calibrated 24-part physical build (`671.1 g`)** incorporating a dedicated `battery_holder_1` (`15.30 g`), real servo + aluminum-horn weights (`62.1 g` ×3), the actual `186.50 g` 3S LiPo + ESP32-S3 controller, stiffer 3D-printed brackets with brass heat-set inserts, measured twin 8 mm carbon-fiber tubes (`12.7 g` for 168 mm / `11.7 g` for 128 mm), and a `16.0 g` 4 mm anti-slip pad replacing the poured silicone foot:

| Rigid Group | Primitive `desk_lamp_st3215` | Initial CAD Estimate (23 parts) | **Final Physical Hardware (`real_desk_lamp`, 24 parts)** | Scale-Measured Physical Components |
| :--- | :---: | :---: | :---: | :--- |
| **`base_link` group** | 450.0 g | 469.2 g | **391.5 g** (`58.3%`) | Yellow hollow Ø 190 mm bowl (`95.29 g`) + `16.0 g` 4 mm anti-slip pad (`z_min = -15.0 mm`) + `186.50 g` 3S LiPo & ESP32-S3 controller + `15.30 g` `battery_holder_1` + `62.10 g` `st3215_hs_2_1` w/ horn + `11.20 g` `h30_imu_1` (`0.0°` tilt) + `5.12 g` `servo_base_mount_1`. |
| **`lower_arm`** | 110.0 g (250 mm) | 85.9 g (253.1 mm) | **107.1 g** (`16.0%`) | `62.10 g` `st3215_hs_1_1` w/ horn + `2× 12.70 g` 8 mm × 168 mm CF tubes (`25.40 g`) + stiffer `tube_servo_mount_1_1` w/ brass inserts (`7.50 g`) + `servo_tube_base_mount_1_1` (`5.30 g`) + `2× 3.40 g` `stablizer` halves (`6.80 g`). |
| **`upper_arm`** | 105.0 g (210 mm) | 83.4 g (213.1 mm) | **105.1 g** (`15.7%`) | `62.10 g` `st3215_hs_1` w/ horn + `2× 11.70 g` 8 mm × 128 mm CF tubes (`23.40 g`) + stiffer `tube_servo_mount_1` w/ brass inserts (`7.50 g`) + `servo_tube_base_mount_1` (`5.30 g`) + `2× 3.40 g` `stablizer` halves (`6.80 g`). |
| **`shade_head`** | 70.0 g | 62.8 g | **67.4 g** (`10.0%`) | Yellow hollow cone `cone_shade_1` (`52.89 g`) + `7.72 g` `bulb_1` + stiffer `servo_head_mount_1` (`6.80 g`). |
| **Total** | **735.0 g** | **701.2 g** | **671.1 g** | Neutral standing CoM `(-2.6, +0.6, +123.2) mm` above floor (`41.7%` upper-body ratio, `h30_imu_1` tilt `0.0°`). *(Unmodeled sleeved servo cables weigh `10.8 g` lower + `7.9 g` upper; policies transfer zero-shot with `10/10 OK ×3` even when added.)* |

Swapping the `140.1 g` poured silicone base for the `16.0 g` 4 mm anti-slip pad lowered total mass to `671.1 g` while raising the upper-body momentum ratio from `33.1%` to **`41.7%`**—making airborne liftoff easier on the ST3215-HS servos while keeping neutral standing CoM centered within `2.6 mm` of the base origin.

### 6.2 Zero-Shot Transfer vs. Dedicated CAD Training & Onboard Camera PiP (`--pov`)

Running `desk_lamp_st3215`'s checkpoint **zero-shot (`0` retraining)** directly on the Fusion 360 `real_desk_lamp` CAD assembly already hops up to `+2.38 m` (`+2.24 m` mean, `+10.7 cm` max lift) on surviving seeds, but the taller shoulder (`+17.25 mm`), widened shade limit (`-1.85 rad`), and real CAD mass distribution cause `1.9%` launch-envelope overload (`1.85 N·m` peak, `0.658 N·m` RMS, `0.9%` saturation) and `5/10` multi-seed survival.

Dedicated training directly on the calibrated `671.1 g` [`objects/real_desk_lamp/`](../objects/real_desk_lamp/) with `imu_noise_std = 0.04`, analytical shade-rim floor clearance (`>= 145 mm`), and phase-aware non-launch smoothing eliminates every zero-shot failure mode while giving substantially cooler shoulder RMS (`0.521 N·m` vs. `0.583 N·m`) and smoother desk hardware motion (`|action_delta| = 0.042`):

| Metric (`--servo st3215-hs`, 10 Seeds) | Primitive `desk_lamp_st3215` (735 g, 8 s) | CAD Zero-Shot (701 g, `0` Retrain, 8 s) | Initial CAD Trained (701 g, 10 s) | **Final Hardware CAD (`671.1 g`, 10 s, Smooth + Rim Guard + IMU Noise)** |
| :--- | :---: | :---: | :---: | :---: |
| Survival | `10/10 (100%)` | `5/10 (50%)` | `10/10 (100%)` | **`10/10 (100%)`** |
| Distance / Peak Lift | `+2.41 m` / `+10.9 cm` | `+1.49 m` / `+10.7 cm` surv | `+3.19 m` / `+12.8 cm` | **`+2.54 m`** (`2.49–2.56 m`) / **`+11.0 cm`** (`21.1%` air) |
| Peak Torque `[L, U, S]` / Sat % | `1.74 N·m` / `0.0%` | `1.85 N·m` / `0.9%` | `1.78 N·m` / `0.0%` | **`1.78 / 1.31 / 0.24 N·m`** / **`0.0%`** |
| RMS Torques `[L, U, S]` (limit `0.588`) | `0.577 / 0.514 / 0.124` | `0.658 / 0.582 / 0.180` | `0.583 / 0.498 / 0.111` | **`0.521 / 0.478 / 0.087`** *(11% thermal headroom)* |
| `ENV_MAX` `[L, U, S]` / `ENV_OUT%` | `0.96 / 0.89 / 0.86` / `0.0%` | `1.81` / `1.9%` | `0.94 / 0.94 / 0.94` / `0.0%` | **`0.93 / 0.78 / 0.86`** / **`0.0%`** |
| Forward Gaze (`bulb_fwd_cos`) / Min Shade Rim | `0.738` / — | `0.883` / — | `0.968` / `75 mm` base | **`0.906`** / **`+130 mm` world (`+120 mm` base)** |
| ST3215-HS Audit | **`OK / OK / OK`** | `OVERLOAD ×3` | **`PASS — OK ×3`** | **`PASS — OK / OK / OK`** |

![Figure 3: Six-frame steady-state hop cycle of the final 671.1 g 24-part Fusion 360 CAD desk lamp](figures/real_desk_lamp_hop_sequence.png)

*Figure 3. **Trained 1.0 Hz forward hop cycle on the final scale-calibrated 24-part hardware CAD (`real_desk_lamp`, `671.1 g`, steady-state stride t = 1.86–2.82 s, +27 cm hop, animated version at [`assets/real_desk_lamp_cad.gif`](../assets/real_desk_lamp_cad.gif)).** Across all four phases—coiled anticipation **(a)**, shoulder launch impulse **(b)** (`τ0 = -1.71 N·m`, `ENV = 0.89`), skyward stretch **(c)**, parabolic apex **(d)** (`+10.8 cm` stride clearance, `+374 mm` shade rim), cushioned touchdown **(e)** (`upright = 0.998`, `+232 mm` rim), and smooth forward-gazing recovery **(f)** (`gaze = 0.98`, `+145 mm` rim)—the yellow shade stays well clear of the desk throughout every hop.*

![Figure 4: Academic 10-seed ST3215-HS torque-speed envelope and waveform audit for final 671.1 g real_desk_lamp](figures/real_desk_lamp_envelope.png)

*Figure 4. **Academic 10-seed Feetech ST3215-HS (12 V) feasibility audit on the final scale-calibrated 24-part hardware model (`real_desk_lamp`, `671.1 g`, 5,000 steps / 10 s)**. Every operating point across all 10 seeds stays strictly inside the DC motor back-EMF triangle (`ENV_MAX = 0.93 / 0.78 / 0.86`, `0.0%` violations, `0.0%` saturation) with ample thermal margin (`RMS = 0.521 / 0.478 / 0.087 N·m` vs. `0.588 N·m` ceiling).*

To visually verify the all-phase head-camera stabilization, `itwalks render --pov cone_shade_1 --out *.gif` mounts a virtual onboard camera directly onto `cone_shade_1`'s local `+Z` optical axis as a Picture-in-Picture overlay ([`assets/real_desk_lamp_pov.gif`](../assets/real_desk_lamp_pov.gif)).

### 6.3 Exact Non-Convex STL Self-Collision Audit (`itwalks check-collision`)

Because MuJoCo approximates concave STL parts (hollow bowls, cone shades, U-brackets) as convex hulls during training, `ItWalks` integrates an exact non-convex STL triangle–triangle intersection and minimum-clearance auditor directly into the CLI (`itwalks check-collision <object> [--action <action>]`, `src/itwalks/collision_audit.py`). Across all 24 CAD meshes (`68,582` triangles, `4` welded rigid groups, `207` non-mating cross-group pairs) on the `671.1 g` build:

- **All four skills (`default`, `hop_back`, `nod`, `get_up`):** **`0` exact triangle–triangle intersections** across every evaluated rollout frame.
- **Minimum non-mating physical clearances (`671.1 g`):** `default`: **`0.51 mm`** at the elbow horn (`3.63 mm` around `battery_1`); `hop_back`: **`1.75 mm`** around `battery_1` (`4.06 mm` elbow); `nod`: **`3.11 mm`** at the elbow horn (`4.04 mm` battery); `get_up`: **`0.15 mm`** around `battery_1` (`1.43 mm` `battery_holder_1`, `4.45 mm` elbow).
- **Extreme joint-limit safety corners (`--check-limits`):** Clamping `q0 <= +0.80` / `q2 <= +0.20` in firmware guarantees collision-free operation even under manual jogging.

---

## 7. Multi-Action Skill Suite on Shared CAD Hardware (`--action`)

A single physical robot should do more than hop in one direction. `ItWalks` supports modular **multi-action policies** under `objects/<object>/actions/<action>/` (each defining an optional `action.yaml` override and a self-contained `reward.py` with optional `reset_state` hook) sharing the exact same `model.urdf`, actuator dynamics, and 19-D `obs_mode: imu` sensor interface. Below we present the complete closed-form reward formulations, physical insights, and verified ST3215-HS + exact-STL audit results for three additional skills on `real_desk_lamp`: **`hop_back`**, **`get_up`**, and **`nod`**.

### 7.1 Backward Pixar Hop (`hop_back`, 1.2 Hz) & Rear-Battery Lever-Arm Asymmetry

**Reward Formulation ([`objects/real_desk_lamp/actions/hop_back/reward.py`](../objects/real_desk_lamp/actions/hop_back/reward.py)):** Backward hopping reverses the travel direction ($v_{\text{back}} = -v_x$) while keeping the yellow shade looking forward (`+X`) and preventing the double-hop stutter that arises at 1.0 Hz. Relative to the forward-hop equations in Section 3.3, `hop_back` introduces six targeted structural changes:

1. **1.2 Hz single-arc cadence (`phase_clock_hz: [1.2, 2.4]`, $T_{\text{gait}} = 0.833\text{ s}$, `2.0M` steps):** Phase boundaries shift to $\phi_1 = 0.18$ (`150 ms` crouch), $\phi_2 = 0.68$ (`417 ms` launch + flight), $\phi_3 = 0.82$ (`117 ms` landing), leaving `150 ms` for calm settle. On the very first crouch ($t < 0.15\text{ s}$), posture smoothly ramps from $\mathbf{Q}_{\text{ZERO}} = [0, 0, 0]^\top$ to $\mathbf{Q}_{\text{STAND}}$ via cosine smoothstep $S(u) = \frac{1}{2}(1 - \cos(\pi \mathrm{clip}(u, 0, 1)))$.
2. **Direction-gated convex lift & clearance-coupled backward speed (Phase 2):** Define pitch gate $g_{\text{up}} = \mathrm{clip}((r_{\text{up}} - 0.55)/0.22, 0, 1)$ and progressive backward-speed gate $g_{\text{back}} = \mathrm{clip}((v_{\text{back}} + 0.02)/0.67, 0, 1)$ (so hopping straight up in place cannot farm full lift reward without moving along $-X$):

$$
r_{\text{takeoff}} = \mathbb{I}(\tilde{\phi} < 0.32) \cdot 16.0\min(v_z^+, 2.5) g_{\text{up}}(0.25 + 0.75 g_{\text{back}})
$$

$$
r_{\text{lift}} = \left(35\frac{\min(h, 0.20)}{0.20} + 80\frac{\min((h - 0.060)^+, 0.140)}{0.140} + 70\frac{\min((h - 0.095)^+, 0.105)}{0.105}\right) g_{\text{up}}(0.15 + 0.85 g_{\text{back}})
$$

$$
r_{\text{vel}} = 68.0\min(v_{\text{back}}, 2.40) g_{\text{up}}\Big(g_{\text{floor}} + (1 - g_{\text{floor}})g_{\text{air}}\Big) - 1.5(v_{\text{back}} - 2.40)^+ \quad (v_{\text{back}} \ge 0)
$$

with $g_{\text{floor}} = 0.20 - 0.14\gamma$ and $g_{\text{air}} = 0.35 + 0.65\min(1, h/0.095)$ when airborne (else $0.30\min(1, h/0.025)$). During core flight ($\tilde{\phi} \in [0.22, 0.76]$), airborne backward travel earns $(5.50 + 11.50\min(v_{\text{back}}, 1.40)) g_{\text{up}}$, while premature touchdown incurs $-10.0\gamma$ to enforce a clean single arc. Forward drift past the start line is penalized by $1.5(x - x_0)^+$.
3. **Strong fall penalty from step 0:** Because backward takeoff pitches onto the narrow rear rim and is passively less stable than forward takeoff, a single reckless hop can earn $+200\text{–}400$ before flipping. Setting `fall_pen` $= -1500 - 1000\beta$ guarantees surviving always beats 1-hop suicide.
4. **Quadratic Stage-3 uncap, unclipped PD demand & frame-0..3 startup guard:** Using $\gamma = \mathrm{clip}((\alpha - 0.10)/0.14, 0, 1)$ and quadratic uncap $\beta = \mathrm{clip}((\alpha - 0.20)/0.18, 0, 1)^2$, the strict barrier adds unclipped PD-demand excess $24\sum_i (|\tau_{\text{pd},i}| - 1.66)^+$ and saturation excess $180\sum_i (|\tau_i| - 1.70)^+$ inside $c_{\text{raw}}$ (knee $35$, scale $10$ in $c_{\text{mid}}$), with tighter launch/non-launch margins $(0.885, 0.935, 9.6\text{ rad/s})$ vs. $(0.81, 0.86, 7.0\text{ rad/s})$ and universal ceiling $0.948$. On steps $t \le 3$, an explicit startup guard penalizes slew excess $\Delta q_{\text{ex},i} = (|q_{\text{des},i} - q_i| - 0.08)^+$, envelope above $0.72$, and torque above $1.25\text{ N}\cdot\text{m}$:

$$
c_{\text{start}} = (0.25 + 0.75\gamma)\Big((1 - \beta)\min(r_{\text{st}}, 120) + \beta r_{\text{st}}\Big), \qquad r_{\text{st}} = 220\sum_i \Delta q_{\text{ex},i} + 450\sum_i (u_i - 0.72)^+ + 350\sum_i (|\tau_i| - 1.25)^+
$$

5. **Strengthened all-phase forward gaze & exact-STL $q_1$ guard:** Camera stabilization rises to $3.60 \hat{d}_x^+ - 1.80|\hat{d}_z|$ across all phases, and a strict Markov self-collision guard prevents the elbow horn from crossing $q_1 > 0.68\text{ rad}$:

$$
c_{\text{coll}}(\mathbf{q}) = 12(q_0 - 0.72)^+ + 55(q_1 - 0.64)^+ + 250\big((q_1 - 0.68)^+\big)^2 + 12(q_2 - 0.15)^+
$$

**Quantitative Discovery — Rear-Battery Lever-Arm Asymmetry:** Across 22 single-stage RL experiments, CoM-Jacobian analysis, and a 500k-step closed-loop ceiling probe starting directly inside `PASS OK ×3`, we uncovered a fundamental mechanical asymmetry in `real_desk_lamp/model.urdf`:
- In **forward hop**, swinging `lower_arm` negative ($\tau_0 = -1.66\text{ to }-0.67\text{ N}\cdot\text{m}$) lifts the heavy `166 g` rear battery (`x = -0.06 m`) against the **front silicone rim (`x = +0.08 m`, a `14 cm` lever arm)**, loading the shoulder in ST3215-HS's peak mechanical power band (`2–6 rad/s`, injecting **`11.50 J` / 10 s** total positive work and `6.65 J` on `lower_arm`, reaching **`11.7 cm`** true lowest-rim foot clearance and **`+3.19 m`** / 10 s).
- In **backward hop**, the `186.5 g` rear battery + controller sits only **`2 cm`** ahead of the **rear rim (`x = -0.08 m`)**. Pushing `lower_arm` positive from flat rest lifts the lightweight front rim immediately and accelerates `lower_arm` near ST3215-HS's `11.10 rad/s` no-load speed ceiling. On the lighter `671.1 g` build with `50%` `idle_pose` `reset_state` spawns and phase-aware non-launch smoothing (`|action_delta| = 0.043`), the `1.2 Hz` single-arc backward policy improves to **`-1.081 m` / 10 s** (`-1.165 m` max), **`24.8%` airtime** (`base_z max = 0.079 m`), **`0.981` forward gaze**, **`PASS — OK / OK / OK`** (`Peak = 1.57 / 1.23 / 0.31 N·m`, `RMS = 0.402 / 0.514 / 0.085 N·m`, `ENV_MAX = 0.98 / 0.89 / 0.76`, `0.0%` saturation/violations), and **`0` exact STL collisions** (`1.75 mm` battery / `4.06 mm` elbow clearance).

![Figure 5a: Six-frame 1.2 Hz single-arc backward Pixar hop sequence on real_desk_lamp (671.1 g)](figures/real_desk_lamp_hop_back_sequence.png)

![Figure 5b: Academic 10-seed ST3215-HS envelope audit for real_desk_lamp hop_back at 671.1 g](figures/real_desk_lamp_hop_back_envelope.png)

*Figure 5. **Trained 1.2 Hz single-arc backward hop (`real_desk_lamp --action hop_back`, `671.1 g`, animated version at [`assets/real_desk_lamp_hop_back.gif`](../assets/real_desk_lamp_hop_back.gif))** and its academic 10-seed ST3215-HS audit (`PASS — OK / OK / OK`, `-1.08 m` / 10 s, `24.8%` airtime, `0.0%` saturation, `0.0%` envelope violations, `0.981` forward shade gaze, `0` exact STL collisions).*

### 7.2 360° Self-Righting Recovery (`get_up`) via Custom `reset_state` Hook

Because an underactuated lamp can tip onto its back, left/right side, front rim, or shade during aggressive playground maneuvers, `ItWalks` supports an optional `reset_state(model, data, obj_slice, np_random)` hook inside `reward.py` (`src/itwalks/rewards.py`).

**360° Fallen-State Spawn Curriculum ([`objects/real_desk_lamp/actions/get_up/reward.py`](../objects/real_desk_lamp/actions/get_up/reward.py)):** Every training episode samples across five physically recoverable initial regimes (with randomized yaw $\in [-0.25, +0.25]\text{ rad}$, randomized joint poses clamped to $q_1 \le 0.56$, and 45–180 MuJoCo settle substeps before holding neutral ctrl at $t = 0$):
- **28% Back-falls:** pitch $\in [-120^\circ, -70^\circ]$, roll $\in [-25^\circ, +25^\circ]$, $z_0 = 0.20\text{ m}$.
- **36% Left/right side-falls:** roll $\in \pm[75^\circ, 112^\circ]$, pitch $\in [-30^\circ, +30^\circ]$, $z_0 = 0.14\text{ m}$ — guided by a dedicated wedge-unroll target $\mathbf{Q}_{\text{SIDE\_UNROLL}} = [-0.78, -1.18, -1.75]$ that rolls the circular base rim out of the planar-hinge dead zone into a recoverable back-tilt.
- **16% Forward nose-dives:** pitch $\in [75^\circ, 135^\circ]$, roll $\in [-25^\circ, +25^\circ]$, $z_0 = 0.16\text{ m}$.
- **10% Upside-down tumbles:** pitch $\in [165^\circ, 180^\circ]$, roll $\in [-8^\circ, +8^\circ]$, $z_0 = 0.20\text{ m}$.
- **10% Tilted / upright holds:** pitch $\in [-35^\circ, +35^\circ]$, roll $\in [-20^\circ, +20^\circ]$, $z_0 = 0.04\text{ m}$ (teaching calm, low-torque upright holding when the user continues holding the button after standing up).

**Complete Closed-Form Markov Reward (`episode_steps = 250` / 5 s, `1.0M` steps, `fallen = False` always):** Because the robot *starts* fallen, early termination is disabled. Let $u_{01} = \frac{1}{2}(r_{\text{up}} + 1) \in [0, 1]$, smooth upright gate $g_{\text{stand}} = \mathrm{clip}((r_{\text{up}} - 0.80)/0.16, 0, 1)$, flat-base indicator $p_{\text{plant}} = \mathbb{I}(\text{contact}_{\text{base}} \land \neg\text{contact}_{\text{non-base}} \land h < 0.015)$, startup ramp $\rho(t) = S(t / 0.60)$, and exponentially bounded posture, stillness, and local-forward gaze scores:

$$
s_{\text{pose}} = \exp\Big(-1.2\sum_{i=0}^{2} w_i(q_i - Q_{\text{STAND},i})^2\Big), \qquad s_{\text{still}} = \exp\big(-1.8\Vert \mathbf{v} \Vert - 0.9\Vert \boldsymbol{\omega} \Vert - 0.25\Vert \dot{\mathbf{q}} \Vert\big)
$$

$$
s_{\text{gaze}} = (\hat{\mathbf{d}}_{xy} \cdot \hat{\mathbf{f}}_{xy})^+ \exp(-1.5|\hat{d}_z|)
$$

where $\hat{\mathbf{f}}_{xy}$ is the base's horizontal forward unit vector (yaw-invariant!). The complete per-step reward is:

$$
\begin{aligned}
r_t &= \underbrace{2.0(1 - s_{\text{roll}})}_{r_{\text{roll-off}}} + \underbrace{2.5 u_{01} + 5.5 (r_{\text{up}}^+)^3 + 4.5\exp(-12(1 - r_{\text{up}})^+)}_{r_{\text{up}}} \\
    &\quad + g_{\text{stand}}\Big(4.0 p_{\text{plant}} + 3.5 \rho(t)s_{\text{pose}} + 2.5 p_{\text{plant}}s_{\text{still}} + 1.0 \rho(t)p_{\text{plant}}s_{\text{gaze}}\Big) \\
    &\quad - (0.20 + 0.60 g_{\text{stand}}) \mathrm{mean}\big((\mathbf{a}_t - \mathbf{a}_{t-1})^2\big) - c_{\text{env,gu}} - c_{\text{therm,gu}} - c_{\text{coll,gu}}
\end{aligned}
$$

with fast curriculum ramp $\gamma_{\text{gu}} = \mathrm{clip}(\alpha / 0.25, 0, 1)$, purely Markov piecewise-linear envelope wall $r_{\text{env}} = 35\sum(u_i - 0.78)^+ + 240\sum(u_i - 0.85)^+ + 1200\sum(u_i - 0.88)^+ + 300\sum(|\tau_i| - 1.38)^+ + 55\sum(|\dot{q}_i| - 7.4)^+ + 35\sum(|\tau_{\text{pd},i}| - 1.42)^+ + 50\sum(|q_{\text{des},i} - q_i| - \Delta q_{\text{safe},i})^+$ (with $\Delta \mathbf{q}_{\text{safe}} = [0.09, 0.09, 0.10]\text{ rad}$, scaled $4\times + 150\sum \Delta q_{\text{ex}}$ on steps $t \le 2$ and $1.5\times$ on $t \le 5$), $c_{\text{env,gu}} = (0.25 + 0.75\gamma_{\text{gu}})r_{\text{env}}$, thermal cost $c_{\text{therm,gu}} = (0.25 + 0.75\gamma_{\text{gu}})(0.18 + 0.55 g_{\text{stand}})\sum_i w_{\text{th},i}\tau_i^2$ ($\mathbf{w}_{\text{th}} = [1.30, 1.00, 0.55]$), and STL guard $c_{\text{coll,gu}} = 18(q_0 - 0.72)^+ + 48(q_1 - 0.64)^+ + 12(q_2 - 0.15)^+$.

**Verified Performance (`671.1 g`):** `10/10` (`100%`) survival with **`77.8%` stood up across full 360° fall orientations** (left/right `±95°`/`±105°` side-falls, forward nose-dives, back-falls, `180°` inverted tumbles, and smooth upright holds with `|action_delta| = 0.015`, Return `+4,921.8`), **`Peak = 0.94 / 1.35 / 0.69 N·m`** (`0.0%` saturation), ultra-cool **`RMS = 0.173 / 0.362 / 0.076 N·m`**, `ENV_MAX = 0.70 / 1.07 / 0.74` (`0.2%` momentary J2 landing whip during aggressive side-roll catch), and **`0` exact STL self-collisions** (`0.15 mm` battery / `1.43 mm` holder / `4.45 mm` elbow clearance).

![Figure 6a: Six-frame 360-degree self-righting get_up sequence on real_desk_lamp (671.1 g)](figures/real_desk_lamp_get_up_sequence.png)

![Figure 6b: Academic 10-seed ST3215-HS envelope audit for real_desk_lamp get_up at 671.1 g](figures/real_desk_lamp_get_up_envelope.png)

*Figure 6. **360° self-righting recovery (`real_desk_lamp --action get_up`, `671.1 g`, animated version at [`assets/real_desk_lamp_get_up.gif`](../assets/real_desk_lamp_get_up.gif))** and academic 10-seed ST3215-HS envelope audit (`77.8%` stood up across 360° falls, `0.0%` saturation, `0.173 / 0.362 / 0.076 N·m` RMS, `0` STL collisions).*

### 7.3 Idle-Centered Expressive Grounded Double-Nod (`nod`, 0.5 Hz)

**Reward Formulation & Idle-Origin `reset_state` Fix ([`objects/real_desk_lamp/actions/nod/reward.py`](../objects/real_desk_lamp/actions/nod/reward.py)):** Early playground testing on real hardware revealed a subtle out-of-distribution (OOD) deployment bug: a `1.0 Hz` `nod` policy trained exclusively from $\mathbf{q}(0) = [0, 0, 0]^\top$ experienced a $-3.7\sigma$ observation shift when triggered from the playground's resting `idle_pose = [-0.30, +0.55, -1.37]`, causing a `30.5°` first-step command jump and a 1-second backward fling before settling.

Three changes eliminated the OOD jump completely: (i) switching to a relaxed **`0.5 Hz` (`[0.5, 1.0]` Hz, `2.0 s` cycle)** double-nod + attentive pause; (ii) re-centering $\mathbf{Q}_{\text{STAND}}$ directly on `idle_pose = [-0.30, +0.55, -1.37]` (with $\mathbf{Q}_{\text{UP}} = [-0.34, +0.42, -1.65]$ and $\mathbf{Q}_{\text{DN}} = [-0.22, +0.62, -0.78]$, keeping CoM $x \approx -24.5 \pm 2.5\text{ mm}$ inside the lightweight `16 g` anti-slip base); and (iii) adding a `reset_state` hook spawning 60% around `idle_pose`, 25% around $\mathbf{Q}_{\text{ZERO}}$, and 15% across varied upright poses.

Rather than additive negative penalties, `nod` uses a **strictly non-negative multiplicative gating reward** (`fallen` returns `0.0, True` if $\text{contact}_{\text{non-base}} \lor r_{\text{up}} < 0.55 \lor s_{\text{roll}} > 0.45 \lor \cos\psi < 0.35$):

$$
r_t = \underbrace{(1.0 + 0.5 r_{\text{up}} + 0.5(\cos\psi)^+)(0.2 + 0.8 g_{\text{servo}})}_{r_{\text{alive}}} + \Big(6.5\exp(-3.2 d_q^2) + 4.5\exp(-5.0(\hat{d}_z - \hat{d}_z^*)^2)\Big)\cdot g_{\text{ground}} g_{\text{still}} g_{\text{servo}} g_{\text{tq}} g_{\text{smooth}} g_{\text{coll}}
$$

with rolling decaying peak memory ($m_t = \max(e_t, 0.965 m_{t-1})$) suppressing reward for ~35 ticks (~0.7 s) after any transient spike.

**Verified Performance (`671.1 g`):** `10/10` survival, `upright = 1.000`, `base_drift = 1.2 cm`, smooth pitch sweep `-71.0°` to `+22.5°` (steady-state `-48°..+24°`), **`|action_delta| = 0.013`**, max first-step command jump from `idle_pose` cut from **`30.5°` to `4.07°`**, **`PASS — OK / OK / OK`** (`Peak = 0.69 / 0.87 / 0.18 N·m`, `RMS = 0.095 / 0.343 / 0.060 N·m`, `ENV_MAX = 0.44 / 0.59 / 0.30`, `0.0%` saturation/violations), and **`0` exact STL collisions** (`3.11 mm` elbow / `4.04 mm` battery clearance).

![Figure 7a: Six-frame grounded 0.5 Hz idle-centered Pixar double-nod sequence on real_desk_lamp (671.1 g)](figures/real_desk_lamp_nod_sequence.png)

![Figure 7b: Academic 10-seed ST3215-HS envelope audit for real_desk_lamp nod at 671.1 g](figures/real_desk_lamp_nod_envelope.png)

*Figure 7. **Grounded `0.5 Hz` idle-centered double-nod (`real_desk_lamp --action nod`, `671.1 g`, animated version at [`assets/real_desk_lamp_nod.gif`](../assets/real_desk_lamp_nod.gif))** and academic 10-seed ST3215-HS audit (`OK / OK / OK`, `ENV_MAX = 0.44 / 0.59 / 0.30`, `0.0%` violations, `upright = 1.000`, `|action_delta| = 0.013`, `0` STL collisions).*

### 7.4 Unified 4-Skill Benchmark Summary on Final Hardware CAD (`real_desk_lamp`, `671.1 g`)

| Action (`--action`) | Clock (Hz) | Train Steps | Barrier Family | Survival | Primary Task Metric (10 Seeds, 10 s / 5 s) | RMS Torque `[L, U, S]` (N·m) | `ENV_MAX` `[L, U, S]` | `SAT%` / `OUT%` | Exact STL Min Clr | Verdict |
| :--- | :---: | :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`default`** (fwd hop) | `[1.0, 2.0]` | 1.5M | A (3-stage + rim guard + smooth) | `10/10` | `+2.54 m` / 10 s, `+11.0 cm` lift, `+130 mm` min rim, `0.906` gaze | `0.521 / 0.478 / 0.087` | `0.93 / 0.78 / 0.86` | `0.0 / 0.0` | `0.51 mm` (`0` hits) | **`PASS`** |
| **`hop_back`** (back hop) | `[1.2, 2.4]` | 2.0M | A (+ idle reset + smooth) | `10/10` | `-1.08 m` / 10 s (`-1.17 m` max), `24.8%` air, `0.981` gaze | `0.402 / 0.514 / 0.085` | `0.98 / 0.89 / 0.76` | `0.0 / 0.0` | `1.75 mm` (`0` hits) | **`PASS`** |
| **`get_up`** (360° recover) | `[1.0, 2.0]` | 1.0M | B (Markov piecewise-lin) | `10/10` | `77.8%` stood up across 360° falls (side, front, back, `180°`) | `0.173 / 0.362 / 0.076` | `0.70 / 1.07 / 0.74` | `0.0 / 0.2` | `0.15 mm` (`0` hits) | `0.2%` whip |
| **`nod`** (double-nod) | `[0.5, 1.0]` | 0.5M | C (mult. rolling gate + idle reset) | `10/10` | `upright = 1.000`, `1.2 cm` drift, `4.07°` max idle jump | `0.095 / 0.343 / 0.060` | `0.44 / 0.59 / 0.30` | `0.0 / 0.0` | `3.11 mm` (`0` hits) | **`PASS`** |

---

## 8. Sim-to-Real Stress Matrix (`--sim2real`), Interactive Playground & Real-Hardware Transfer

### 8.1 10-Condition Deployment Stress Matrix: Nominal vs. Domain-Randomized (`real_desk_lamp_dr`)

Passing a nominal simulation benchmark does not guarantee robustness to real-world friction variation, 3D-print mass tolerances, serial-bus control latency (20–40 ms at 50 Hz), or IMU noise. `itwalks bench --sim2real --servo st3215-hs` (`src/itwalks/bench.py`) evaluates any checkpoint across a deterministic **10-condition stress matrix** requiring `survival >= 80%`, `distance >= 50%` of nominal, zero numerical instability, and `OK` servo status on every joint.

To study the trade-off between peak nominal performance and real-world perturbation robustness (evaluated on the `701.2 g` initial CAD milestone), we created an experimental domain-randomized variant ([`objects/real_desk_lamp_dr/`](../objects/real_desk_lamp_dr/)) sharing the exact `real_desk_lamp` URDF with training-time randomization (`friction_scale: [0.6, 1.4]`, `mass_scale: [0.85, 1.15]`, `action_delay_steps: 2`, `imu_noise_std: 0.03`), tighter thermal priority ($\mathbf{w}_{\text{th}} = [2.85, 0.70, 0.50]$), a mechanical-power excess barrier above $4.6\text{ W}$ ($2.4\sum_i \min((|\tau_i\dot{q}_i| - 4.6)^+, 8)^2$), and log-compressed extreme-spike damping (`120 + 28 ln(1 + (raw - 120)/28)`):

| Stress Condition (10 Seeds × 500 Steps, ST3215-HS) | `real_desk_lamp` (Nominal) Surv / Dist / `RMS` / `OUT%` | `real_desk_lamp_dr` (DR) Surv / Dist / `RMS` / `OUT%` | Key Sim-to-Real Insight |
| :--- | :---: | :---: | :--- |
| **Nominal (`1.0x`)** | **`10/10`** / **`+3.193 m`** / `0.583` / **`0.0%`** (`PASS`) | `10/10` / `+2.066 m` / `0.599` / `0.4%` (`FAIL`) | DR sacrifices 35% nominal stride (`+10.1` vs `+12.8 cm` lift) |
| **Mass `-15%` (`0.85x`)** | `10/10` / `+3.230 m` / `0.512` / `0.1%` | `10/10` / `+2.096 m` / `0.522` / `0.5%` | Both survive 100% |
| **Mass `+15%` (`1.15x`)** | `10/10` / `+2.858 m` / `0.718` / `12.3%` | `10/10` / `+1.856 m` / `0.686` / **`4.6%`** | DR cuts heavy-mass overload nearly **3×** |
| **Friction `0.6x` / `1.4x`** | `10/10` / `+2.908` & `+3.110 m` / `0.4%` & `0.0%` | `10/10` / `+1.968` & `+1.917 m` / `1.1%` & `0.6%` | High friction (`1.4x`) causes zero envelope overload on nominal |
| **Latency `1 step` (`20 ms`)** | `10/10` / `+1.967 m` (62%) / `0.665` / `5.9%` | `10/10` / `+1.444 m` (70%) / **`0.574`** / **`2.0%`** | DR cuts 20 ms latency overload **3×** and stays below `0.588` RMS |
| **Latency `2 steps` (`40 ms`)** | `0/10 (0%)` / `+0.274 m` / `0.860` / `20.9%` | **`10/10 (100%)`** / **`+0.948 m`** / **`0.594`** / **`0.7%`** | **Headline DR win:** 40 ms bus lag survival `0% -> 100%` |
| **IMU Noise `0.02` / `0.05` std** | `9/10` & `4/10` / `+2.193` & `+0.974 m` / `4.0%` & `12.6%` | **`10/10`** & `4/10` / `+1.999` & `+1.089 m` / **`1.3%` & `3.1%`** | DR cuts IMU-noise overload **3–4×** |
| **Combined Stress** | `1/10 (10%)` / `+0.490 m` / `0.835` / `17.1%` | **`8/10 (80%)`** / **`+0.995 m`** / **`0.597`** / **`1.4%`** | **Combined-stress survival jumps `10% -> 80%`** and overload drops **12×** |

This stress matrix reveals an important open frontier for sim-to-real hobby-servo RL: **domain randomization dramatically improves physical survival under serial-bus latency (`0% -> 100%` at 40 ms) and combined perturbations (`10% -> 80%`)**, while making strict zero-violation (`0.0%`) envelope convergence harder because worst-case DR episodes inject stochastic torque spikes during training.

### 8.2 Live Multi-Action Interactive Playground (`itwalks playground`)

To test transitions *between* learned skills in real time before flashing an ESP32, `itwalks playground real_desk_lamp --servo st3215-hs` serves a browser-based MuJoCo studio (`src/itwalks/playground.py`) with dynamic joint sliders, orbit/zoom camera controls, live per-joint ST3215-HS torque bars, and **auto-discovered multi-action hold-to-run execution** (`[1] default`, `[2] get_up`, `[3] hop_back`, `[4] nod`).

Switching actions mid-simulation does **not** reset the MuJoCo world: each action loads its own `obs_mode`, `obs_rms`, and `phase_clock_hz`, synchronizes `prev_action` smoothly from the current actuator targets, resets its local phase clock cleanly to $0.0\text{ s}$ on button press, and syncs the manual sliders back to the live joint angles on release with zero snap-back—enabling live interactive sequences such as hopping forward (`1`), hopping backward (`3`), tipping over and self-righting (`2`), and nodding (`4`).

![Figure 8: Interactive Web Playground showing real_desk_lamp with 4 auto-discovered hold-to-run actions, live ST3215-HS torque bars, and joint sliders](../assets/playground.png)

*Figure 8. **Interactive Web Playground (`itwalks playground real_desk_lamp --servo st3215-hs`)** streaming live MuJoCo frames with all four auto-discovered hold-to-run skills (`default`, `get_up`, `hop_back`, `nod`), live per-joint ST3215-HS torque bars, and manual joint sliders.*

### 8.3 Real-Hardware Build, Live Servo Bench Characterization & Hands-Free Sim-to-Real Transfer

To close the sim-to-real loop without coupling real-robot firmware to PyTorch or `itwalks`, `itwalks export real_desk_lamp --bundle --git-init` scaffolds a standalone deployment repository ([`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle)) that launches via `uv run playground` (including `--host 0.0.0.0` mobile touch controls). It runs all four actions from pure-NumPy `policy.json` weights at 50 Hz in two selectable modes: **Sim Physics** (MuJoCo digital twin driving real ST3215-HS servos) and **Real IMU Mirror** (live Wheeltec/Yesense H30 IMU orientation/gyro + `ServoDynamicsEstimator` feeding the policy directly).

Bringing up the physical `671.1 g` 3D-printed lamp on a real desk (`/dev/cu.usbmodem51301` ESP32-S3 USB CDC bridge + 3× ST3215-HS at 12 V 3S LiPo + H30 USB-Serial IMU) uncovered **five concrete hardware engineering findings** that made zero-shot real-world hopping succeed:

1. **Bench-Verified Servo Stiffness (`kp_real ≈ 10.0 N·m/rad`):** Measuring static proportional load vs. angular droop on ID 1 and ID 2 (`P = 32, I = 0`) gave `~89 load/deg`, corresponding to **$k_{p,\text{real}} \approx 10.0\text{ N}\cdot\text{m/rad}$**—matching our MuJoCo actuator parameters (`kp = 10.5 / 10.0 N·m/rad`) within **`0.5%`**.
2. **Eliminating "Double-Droop" (`target` vs. `sim_pos` Command Stream):** Streaming MuJoCo's PD-filtered joint position (`sim_pos`) to real servos that *already* run $k_{p,\text{real}} \approx 10.0\text{ N}\cdot\text{m/rad}$ places two $k_p = 10$ springs in series ($k_{p,\text{eff}} = 5.0\text{ N}\cdot\text{m/rad}$), doubling static gravity droop and causing the yellow shade to strike the desk. Switching **Command Stream** to **`target`** (sending the policy's raw `q_des` setpoint directly to the servos) restored full `10.0 N·m/rad` stiffness and produced immediate airborne hops.
3. **Serial Bus Timing, Load Ramp & 3S LiPo Voltage Sag:** Synchronized 3-servo writes (`50/50` packets at 50 Hz) completed with `0` errors (`max RTT = 1.91 ms`). Bench telemetry also measured an internal **`~85–95 ms` ST3215-HS load ramp** even at `speed = 0, acc = 0` (setting `acc = 254` was slower) and **3S LiPo voltage sag from `12.3 V` to `10.9–11.1 V`** under `5.06 A` simultaneous launch current.
4. **Low-Latency H30 IMU Draining & 1-Click Calibration:** Native `H30` USB-Serial parsing drains the OS receive buffer to the freshest frame (`<2 ms` latency) alongside a 1-click **Zero Level & Gyro** tare (plus a ROS 2 UDP bridge option), removing the ~80–120 ms FIFO backlog that previously destabilized IMU-closed-loop runs.
5. **Minimum-Jerk Quintic Auto-Idle Return:** Replacing step-command return to `idle_pose = [-0.30, +0.55, -1.37]` on button release with a C² minimum-jerk quintic spline ($10u^3 - 15u^4 + 6u^5$, capped at `0.85 rad/s`, duration $\ge 0.55\text{ s}$) eliminated desk rocking and base chatter when settling back to idle.

![Figure 9: Six-frame sequence of the hands-free airborne forward hop on the physical 671.1 g 3D-printed desk lamp](figures/real_desk_lamp_real_hop_sequence.png)

*Figure 9. **Sim-to-real transfer verified on physical hardware (`Leung-Kam-Ho/real_desk_lamp_bundle`, animated version at [`assets/real_desk_lamp_real_hop.gif`](../assets/real_desk_lamp_real_hop.gif)):** the `671.1 g` 3D-printed Pixar desk lamp (`3×` Feetech ST3215-HS 12 V servos + `16.0 g` 4 mm anti-slip pad + `12.7 g` / `11.7 g` twin 8 mm CF tubes + H30 IMU + 3S LiPo & ESP32-S3 controller) executing a clean, hands-free airborne forward hop on a desk with the live 50 Hz MuJoCo playground running in the background. Panel **(d)** (`Δt = +0.62 s`) clearly shows the full yellow circular base suspended above the desk surface.*

---

## 9. Reproducing Everything From Scratch

Every result, audit, and asset in this report reproduces cleanly via the `itwalks` CLI (~5.5–8 minutes per fresh training run on Apple Silicon CPU):

```bash
# 1. Pre-flight CAD mass, density, 3D-print infill, CoM, and IMU orientation audit
uv run itwalks inspect-urdf real_desk_lamp

# 2. Train the primitive co-designed lamp and export B-Rep STEP parts for Fusion 360
uv run itwalks train desk_lamp_st3215
uv sync --extra cad
uv run itwalks export-step desk_lamp_st3215 --out objects/desk_lamp_st3215/step

# 3. Train all four hardware-feasible skills on the 24-part 671.1 g Fusion 360 CAD lamp
uv run itwalks train real_desk_lamp                    # 1.0 Hz forward Pixar hop (1.5M steps)
uv run itwalks train real_desk_lamp --action hop_back  # 1.2 Hz single-arc backward hop (2.0M steps)
uv run itwalks train real_desk_lamp --action get_up    # 360-degree self-righting recovery (1.0M steps)
uv run itwalks train real_desk_lamp --action nod       # 0.5 Hz idle-centered double-nod (0.5M steps)

# 4. 10-seed ST3215-HS feasibility audit, academic envelope plot & 10-condition --sim2real matrix
uv run itwalks bench real_desk_lamp --seeds 10 --servo st3215-hs --sim2real \
    --plot renders/real_desk_lamp_envelope.png
uv run itwalks bench real_desk_lamp --action hop_back --seeds 10 --servo st3215-hs --sim2real
uv run itwalks bench real_desk_lamp --action get_up --seeds 10 --servo st3215-hs
uv run itwalks bench real_desk_lamp --action nod --seeds 10 --servo st3215-hs

# 5. Exact non-convex STL self-collision & minimum-clearance audit (all 24 meshes, 68,582 tris)
uv run itwalks check-collision real_desk_lamp --check-limits
uv run itwalks check-collision real_desk_lamp --action hop_back
uv run itwalks check-collision real_desk_lamp --action get_up --seeds 10 --sample-every 2
uv run itwalks check-collision real_desk_lamp --action nod

# 6. Render GIF / MP4 with live ST3215-HS torque HUD and onboard head camera PiP (--pov)
uv run itwalks render real_desk_lamp --steps 250 --torque-hud --servo st3215-hs \
    --pov cone_shade_1 --out renders/real_desk_lamp_pov.gif

# 7. Test all four skills interactively in the browser with live switching
uv run itwalks playground real_desk_lamp --servo st3215-hs

# 8. Export a standalone real-robot playground bundle (all actions + ST3215-HS + H30 IMU + mobile UI)
uv run itwalks export real_desk_lamp --bundle --git-init --out exports/real_desk_lamp_bundle
```

For physical assembly, component BOM, battery placement math, and wiring details, see [`objects/desk_lamp_st3215/BUILD.md`](../objects/desk_lamp_st3215/BUILD.md) and the live standalone deployment bundle at [`Leung-Kam-Ho/real_desk_lamp_bundle`](https://github.com/Leung-Kam-Ho/real_desk_lamp_bundle). For an intuitive, beginner-friendly walkthrough of the same pipeline and real-hardware lessons, see [`docs/PAPER_SIMPLE.md`](PAPER_SIMPLE.md).
