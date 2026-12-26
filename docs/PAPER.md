# Emergent Pixar-Style Hopping via Phase-Structured Reward Shaping and Servo-Envelope Curricula on a Hardware-Feasible Desk Lamp (Primitive Co-Design to 23-Part Fusion 360 CAD)

**Technical Report / Sim-to-Real Study — `ItWalks` ([`objects/desk_lamp_st3215`](../objects/desk_lamp_st3215) & [`objects/real_desk_lamp`](../objects/real_desk_lamp))**  
**Platform:** MuJoCo (`implicitfast`, $\Delta t_{\text{sim}} = 4\text{ ms}$, 50 Hz control) · CleanRL PPO · Feetech ST3215-HS (12 V)

---

## Abstract

Generating expressive, characterful locomotion—such as Pixar's *Luxo Jr.* hopping desk lamp—on an underactuated physical robot driven by low-cost hobby serial-bus servos presents a coupled control, morphological, and reinforcement-learning (RL) optimization problem. Unlike unconstrained simulation characters, a real 0.70–0.74 kg bolted carbon/PLA desk lamp actuated by three Feetech ST3215-HS servos (1.96 N·m stall, 11.10 rad/s no-load, 0.588 N·m continuous thermal limit) must transfer vertical momentum into a heavy 450–469 g electronics base (~61–67% of total mass) using only three planar pitch hinges (world-frame `+Y` pitch axes; `<axis xyz="0 1 0"/>` on the primitive URDF), zero roll/yaw actuation, and yaw-invariant 19-D onboard IMU/encoder observations.

In this technical report, we trace the full end-to-end sim-to-real pipeline:
1. **Morphological co-design & servo-envelope curriculum (`desk_lamp_st3215`, 0.735 kg):** We dissect how the 4-phase launch-then-tuck reward architecture in [`objects/desk_lamp_st3215/reward.py`](../objects/desk_lamp_st3215/reward.py), combined with rearward base CoM balancing ([`objects/desk_lamp_st3215/model.urdf`](../objects/desk_lamp_st3215/model.urdf)) and a two-phase survival-safe curriculum (`ctx.train_progress`), produces buoyant 1.0 Hz Pixar-style hopping with **`10/10` survival**, **`+2.41 m` / 8 s** (`30.2 cm/hop`), **`+10.9 cm` peak lift**, and `0.0%` ST3215-HS envelope violations (`OK / OK / OK`, `1.74 N·m` peak, `0.0%` saturation). Crucially, the lamp's signature pre-jump anticipation dip ($q_1 = +0.57\text{–}0.65\text{ rad}$) with horizon-locked settle gaze ($\cos\theta_{\text{gaze}} = 0.97$) **emerges organically** from thermal RMS limits, world-frame gaze stabilization, and maximum-stroke launch physics.
2. **Real 23-part Fusion 360 CAD validation & dedicated training (`real_desk_lamp`, 0.701 kg):** Exporting analytic reference `.step` geometry via `itwalks export-step` into Fusion 360, we validate a full 23-part STL assembly (8 mm carbon-fiber twin tubes, 15% infill PLA mounts & twin-tube stabilizers, `14.3 g` bulb inside the yellow cone shade, `105.7 g` poured white silicone foot, `166.3 g` rear 3S LiPo, and active `h30_imu_1`). Dedicated training directly on [`objects/real_desk_lamp/`](../objects/real_desk_lamp/) with all-phase forward camera stabilization, launch-then-tuck `1.0 Hz` phasing, and phase-aware thermal/envelope shaping eliminates all zero-shot overload and surpasses even the primitive model—achieving **`10/10` survival**, **`+2.55 m` / 8 s** (`31.9 cm/hop`), **`+12.8 cm` peak lift**, **`OK / OK / OK`** (`1.78 N·m` peak, `0.583 / 0.498 / 0.111 N·m` RMS, `0.0%` saturation, `0.0%` envelope violations, `2.96 W` mean power), forward camera stabilization (`bulb_fwd_cos = 0.971`, `-4.0°` settle pitch), and **zero exact STL self-collisions**.

---

## 1. Problem Formulation

### 1.1 Underactuated Dynamics & Observation Space

The robot consists of four rigid sub-assemblies—`base_link`, `lower_arm` ($L_1 = 0.250\text{ m}$), `upper_arm` ($L_2 = 0.210\text{ m}$), and `shade_head`—connected by three revolute pitch joints $\mathbf{q} = [q_0, q_1, q_2]^\top$ (`lower_arm_hinge`, `upper_arm_hinge`, `shade_hinge`) resting on an unactuated 6-DoF floating base (`freejoint`).

Because there are **no roll or yaw actuators**, any lateral asymmetry or roll velocity at touchdown accumulates open-loop across hops until tip-over. Furthermore, the policy operates strictly in hardware-deployable **`obs_mode: imu`** ($\mathcal{O} \subset \mathbb{R}^{19}$):

$$
\mathbf{o}_t = \Big[\underbrace{\mathbf{g}_{\text{local}}}_{\mathbb{R}^3},\quad \underbrace{\boldsymbol{\omega}_{\text{local}}}_{\mathbb{R}^3},\quad \underbrace{\mathbf{q}}_{\mathbb{R}^3},\quad \underbrace{\dot{\mathbf{q}}}_{\mathbb{R}^3},\quad \underbrace{\mathbf{a}_{t-1}}_{\mathbb{R}^3},\quad \underbrace{\sin(2\pi f_1 t),\cos(2\pi f_1 t),\sin(2\pi f_2 t),\cos(2\pi f_2 t)}_{\mathbb{R}^4}\Big]
$$

with harmonic phase clock frequencies $(f_1, f_2) = (1.0, 2.0)\text{ Hz}$. Notice that the observation contains **no global $(x, y, z)$ coordinates and no compass yaw**, ensuring the learned policy can be exported directly to an ESP32 microcontroller with only a 6-axis IMU and servo encoder feedback. Choosing $f_2 = 2 f_1$ (rather than the default 2.5 Hz) ensures $\mathrm{lcm}(1/f_1, 1/f_2) = 1.0\text{ s}$, eliminating odd/even double-hop phase aliasing observed when half-integer harmonics flip sign across alternating seconds.

### 1.2 Real Actuator Constraints (Feetech ST3215-HS, 12 V)

Each internal hinge is modeled with realistic position-servo PD dynamics ($k_p = [10.5, 10.0, 4.8]\text{ N}\cdot\text{m/rad}$, $k_v = [0.20, 0.16, 0.08]\text{ N}\cdot\text{m}\cdot\text{s/rad}$, actuator torque clamp `forcerange` $= [\pm 1.85, \pm 1.85, \pm 1.40]\text{ N}\cdot\text{m}$, reflected gearbox armature $I_{\text{arm}} = 0.0016\text{ kg}\cdot\text{m}^2$, and implicit linear joint damping $b = 0.06\text{ N}\cdot\text{m}\cdot\text{s/rad}$ on `desk_lamp_st3215` from `<dynamics damping="0.06"/>` vs. $b = 0.04\text{ N}\cdot\text{m}\cdot\text{s/rad}$ on `real_desk_lamp` from `object.yaml`). Every joint $i \in \lbrace 0, 1, 2 \rbrace$ must satisfy four simultaneous hardware feasibility constraints over multi-seed rollouts:

1. **Stall torque ceiling:** $\max_t |\tau_i(t)| \le \tau_{\text{stall}} = 1.96\text{ N}\cdot\text{m}$
2. **No-load speed ceiling:** $\max_t |\dot{q}_i(t)| \le \omega_0 = 106\text{ RPM} = 11.1003\text{ rad/s}$
3. **Linear DC motor back-EMF torque–speed envelope:**

$$
u_i(t) \triangleq \frac{|\tau_i(t)|}{\tau_{\text{stall}}} + \frac{|\dot{q}_i(t)|}{\omega_0} \le 1.0 \quad \forall t
$$

4. **Continuous thermal duty ceiling (30% stall RMS):**

$$
\tau_{i,\text{rms}} = \sqrt{\frac{1}{T}\sum_{t=1}^{T}\tau_i(t)^2} \le \tau_{\text{cont}} = 0.30 \cdot \tau_{\text{stall}} = 0.588\text{ N}\cdot\text{m}
$$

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

1. **Rearward Base CoM Offset ($x_{\text{base}} = -18\text{ mm}$):** The forward-reaching `upper_arm` (210 mm) and `shade_head` pull the resting CoM forward by +18–25 mm. Mounting the 3S LiPo transversely at $x \approx -55$ to $-60\text{ mm}$ inside the Ø 190 mm base shifts the combined `base_link` CoM rearward to $x \approx -18$ to $-26\text{ mm}$, centering the standing whole-lamp CoM near the base center. At $m_b = 450\text{ g}$, this single layout change doubled forward distance (+0.88 m → +1.70–1.80 m) while *reducing* `lower_arm_hinge` RMS torque.
2. **Keep the Elbow Servo at the Elbow (Do Not Relocate to Base):** Relocating the 55 g elbow servo into `base_link` via belt/linkage (`lower_arm`: 75 g → 30 g) actually *increased* thermal RMS (0.681 N·m vs. 0.532 N·m). Because `lower_arm` is swept backward by $-0.20\text{ rad}$ ($-11.5^\circ$) in the neutral Z-stance, the elbow servo sits behind the shoulder pivot and acts as a **passive static gravity counterbalance** against the forward upper arm and shade.
3. **Thermal Ceiling & Bolted-Hardware Sweet Spot (0.735 kg):** Pushing $m_b$ upward monotonically increases `lower_arm_hinge` RMS until crossing the continuous thermal boundary between 600 g (0.584 N·m, `OK`) and 650 g (0.598 N·m, `THERMAL WARN`). Accounting honestly for real aluminum 25T horns, 3D-printed clamps, bearings, fasteners, and bus cables yields the **0.735 kg bolted target** (450 g base / 110 g lower arm / 105 g upper arm / 70 g shade, 61.2% base ratio), preserving continuous thermal headroom across all three joints (from 0.512 N·m in the conservative single-run baseline up to 0.577 N·m in the high-stride launch-then-tuck policy vs. the 0.588 N·m limit).

---

## 3. Reward Architecture for Expressive Character Locomotion

At every 50 Hz control step, `compute_reward(ctx)` decomposes the scalar objective into a **4-phase periodic behavioral term**, **global attitude and planar-stability shaping**, **exact contact-topology termination**, and **curriculum-scheduled servo envelope and thermal penalties**:

$$
r_t = r_{\text{phase}}(\phi_t) + r_{\text{alive}} + r_{\text{att}} - c_{\text{planar}} - c_{\text{smooth}} - c_{\text{env}}(\alpha) - c_{\text{therm}}(\alpha)
$$

where $\phi_t = (t \bmod 1.0) \in [0, 1)$ is the normalized 1.0 Hz gait phase and $\alpha \in [0, 1]$ (`ctx.train_progress`) is the normalized training curriculum progress.

```mermaid
flowchart LR
    P1["Phase 1: Crouch & Aim<br/>φ ∈ [0.00, 0.21)<br/>Grounded + coil toward Q_CROUCH"] --> P2["Phase 2: Launch & Flight<br/>φ ∈ [0.21, 0.60)<br/>Parabolic arc + air-gated vx + Q_HOP → Q_TUCK"]
    P2 --> P3["Phase 3: Cushion Landing<br/>φ ∈ [0.60, 0.72)<br/>Anti-bounce + velocity damping + Q_LAND"]
    P3 --> P4["Phase 4: Alert Settle & Scan<br/>φ ∈ [0.72, 1.00)<br/>Grounded stillness + world-frame gaze"]
    P4 --> P1
```

### 3.1 Exact Contact Topology & Pitch-Independent Attitude

Unconstrained locomotion rewards on a desk lamp fail via two classic reward hacks:
1. **Inchworm crawling:** Resting on both the base rim and the yellow shade rim to scoot forward without hopping. Height-threshold heuristics (`shade_z > h_min`) fail because `shade_head`'s origin sits at the wrist hinge while its collision geometry extends ~8 cm below. Instead, `_inspect_floor_contacts()` scans MuJoCo's exact contact list `data.contact[:data.ncon]` against geom `"floor"` to compute exact binary flags `(base_in_contact, non_base_contact)` (on multi-body CAD URDFs, all fixed-joint base sub-links such as `silicone_base_1`, `battery_1`, and `h30_imu_1` are grouped into `base_bids`). Any non-base floor contact immediately terminates the episode (`fallen = True`).
2. **False heading termination during dynamic hop pitch:** Standard heading checks using `R[0, 0] = cos(yaw) * cos(pitch)` falsely terminate clean vertical-plane hops whenever the base pitches nose-up during takeoff. We decouple 3D attitude into three orthogonal quantities from the base rotation matrix $\mathbf{R} \in SO(3)$:
   - **Uprightness:** $r_{\text{up}} = R_{2,2} = \cos(\text{tilt})$
   - **Pure lateral roll:** $s_{\text{roll}} = |R_{2,1}|$ (zero for pure XZ hopping pitch; penalized via $c_{\text{roll}} = 1.40 s_{\text{roll}} + 0.20|\omega_x|$)
   - **Pitch-independent horizontal yaw:** $\cos\psi = R_{0,0} / \sqrt{R_{0,0}^2 + R_{1,0}^2}$

Termination occurs iff $\text{contact}_{\text{non-base}} \lor (r_{\text{up}} < 0.45) \lor (s_{\text{roll}} > 0.45) \lor (\cos\psi < 0.30)$.

### 3.2 Broad Linear–Quadratic Posture Attractors

Gaussian pose kernels $\exp(-\beta \Vert \mathbf{q} - \mathbf{q}^* \Vert^2)$ suffer from vanishing gradients whenever a joint is far from its target (e.g., an arm stuck hyper-extended at $-1.2\text{ rad}$), stalling exploration. Instead, `_pose_reward()` combines a broad linear cone with a smooth quadratic restoring term weighted by $\mathbf{w} = [0.65, 1.35, 0.75]$:

$$
R_{\text{pose}}(\mathbf{q}, \mathbf{q}^*; s) = s \left(\max\left(0, 1 - \frac{\sqrt{\sum_i w_i (q_i - q_i^*)^2 + \epsilon}}{2.2}\right) - 0.30 \sum_i w_i (q_i - q_i^*)^2\right)
$$

This guarantees a non-vanishing restoring gradient across the entire $[-1.85, +1.1]\text{ rad}$ joint space while remaining gentle enough near the basin for physics and thermal constraints to bend the trajectory optimally.

### 3.3 The Four Phases of the 1.0 Hz Cycle

Let $h = \max(0, z_{\text{base}} - z_{\text{rest}})$ be base clearance above rest ($z_{\text{rest}} = 0.011\text{ m}$ on `desk_lamp_st3215`; $0.014\text{ m}$ on `real_desk_lamp`), and `base_in_air = (not base_in_contact) and (not non_base_contact)`. The table below lists the `desk_lamp_st3215` windows (`real_desk_lamp` tightens Phase 1 to $[0.00, 0.17)$ and widens Phase 2 to $[0.17, 0.60)$, sharing Phase 3 $[0.60, 0.72)$ and Phase 4 $[0.72, 1.00)$):

| Phase | Window $\phi$ | Primary Reward Structure | Animation Principle Induced |
| :--- | :---: | :--- | :--- |
| **1. Crouch / Aim** | $[0.00, 0.21)$ | Interpolated pose $\mathbf{Q}_{\text{STAND}} \to \mathbf{Q}_{\text{CROUCH}}$, grounded bonus ($+0.80$) vs. early-liftoff penalty ($-2.20$), anti-slide ($-0.65|v_x| - 0.50\max(0, v_z)$) | **Anticipation** (plant base flat, coil energy without premature shuffling) |
| **2. Launch & Flight** | $[0.21, 0.60)$ | Normalized sub-phase $\tilde{\phi} \in [0,1]$, parabolic clearance target $h^*(\tilde{\phi}) = 0.240 \cdot 4\tilde{\phi}(1-\tilde{\phi})$, takeoff gradient $9.50\min(v_z^+, 2.35)$ for $\tilde{\phi}<0.38$, two-tier air-gated lift gradient ($36.0\min(h/0.24, 1) + 95.0(h - 0.10)^+$), core airborne bonus ($+3.80$), air-gated forward velocity $13.0\min(v_x, 2.00)(0.18 + 0.82 g_{\text{air}})$, skyward stretch $\mathbf{Q}_{\text{HOP}}$ followed by mid-air apex tuck $\mathbf{Q}_{\text{TUCK}}$ | **Squash-and-Stretch & Arc** (single cohesive parabolic arc; apex tuck lifts the heavy base relative to CoM and prepares a flat touchdown) |
| **3. Cushion Landing** | $[0.60, 0.72)$ | Grounded contact bonus ($+1.40$) vs. secondary-bounce penalty ($-2.20$), flat upright bonus ($1.25 r_{\text{up}}$), absorption pose $\mathbf{Q}_{\text{LAND}}$, anti-heel-snap & linear/angular velocity damping | **Follow-Through & Overlap** (dead-flat touchdown with zero rebound bounce) |
| **4. Alert Settle & Scan** | $[0.72, 1.00)$ | Grounded stillness, upright pose $\mathbf{Q}_{\text{STAND}}$, **world-frame gaze bonus** $1.95\max(0, \hat{d}_x) - 0.45|\hat{d}_z|$, strong joint-velocity & action-rate damping | **Staging & Personality** (calm pause locking bulb/camera dead-level on the horizon) |

Notice an asymmetric structural principle verified empirically during tuning: **grounded/liftoff penalties appear in Phases 1, 3, and 4, while Phase 2 has no negative "still on ground" penalty—its upward, clearance, and airborne terms are purely positive rewards** (with penalties reserved only for backward velocity, overspeed above $v_{\max}$, and excessive base pitch). Putting a negative "still on ground" penalty inside Phase 2 scares PPO into risk-averse standing still; keeping Phase 2's flight shaping positive lets exploration break through into airborne flight.

### 3.4 World-Frame Gaze Stabilization

The bulb/camera optical axis is fixed in the shade's local frame (tilted by $-0.45\text{ rad}$ on `desk_lamp_st3215`, or directly along `cone_shade_1`'s local $+Z$ mouth on `real_desk_lamp`):

$$
\hat{\mathbf{d}}_{\text{world}} = \mathbf{R}_{\text{shade}} \hat{\mathbf{d}}_{\text{local}}
$$

Rewarding $\max(0, \hat{d}_{\text{world},x}) - c_z|\hat{d}_{\text{world},z}|$ compels the shade to counter-rotate against arm pitch—creating a natural vestibulo-ocular-like head lock along $+X$ regardless of arm elevation. On `real_desk_lamp` (Section 6.2), extending this gaze term across all four phases keeps an onboard head camera aimed downrange (`bulb_fwd_cos = 0.971`, `-4.0°` settle pitch) rather than dipping toward the desk during crouch and landing.

---

## 4. Solving the Constrained-RL Exploration Dilemma

Enforcing strict real-servo constraints ($u_i \le 1.0$, $\tau_{i,\text{rms}} \le 0.588\text{ N}\cdot\text{m}$) during single-run PPO from scratch exposes a sharp mathematical conflict caused by PPO's initial Gaussian exploration noise ($\sigma_0 = e^{-0.5} \approx 0.607$):

1. **Suicide trap (unbounded penalty from step 0):** Under random initial actions, $u_i \in [1.5, 2.2]$. An uncapped penalty $120 \sum_i (u_i - 0.88)^+$ produces $-50$ to $-100$ per step, making immediate termination (`fallen = True`) higher-return than surviving.
2. **Stand-still local optimum (strong early penalty + large fall penalty):** Adding a large fall penalty prevents suicide, but penalizing $u_i > 0.88$ harshly from step 0 teaches PPO to stay motionless ($u_i \approx 0.4$, 0% airtime) rather than risk takeoff spikes.
3. **2-frame launch-cheating (permanently capped penalty):** Capping $c_{\text{env}} \le 15$ allows clean hop discovery from scratch, but at convergence PPO happily pays $-30$ across 2 illegal launch frames ($u_i = 1.6$) to harvest $+150$ across the subsequent 12 airborne frames.

### Two-Phase Survival-Safe Curriculum (`ctx.train_progress`)

To resolve all three failure modes in a **single fresh `uv run itwalks train` run** with zero `--resume` stages, [`src/itwalks/ppo.py`](../src/itwalks/ppo.py) broadcasts normalized progress $\alpha \in [0, 1]$ to training environments via `set_train_progress(alpha)`, while deterministic evaluation (`eval_env`), benchmarks, and `--resume` runs **always hold $\alpha = 1.0$** (ensuring `best.pt` is strictly evaluated against the final hardware-feasible objective).

Inside `reward.py`, define per-joint soft envelope excess $e_{\text{soft},i} = (u_i - u_{\text{soft}}(\phi))^+$, hard envelope excess $e_{\text{hard},i} = (u_i - u_{\text{hard}}(\phi))^+$, and speed excess $v_{\text{ex},i} = (|\dot{q}_i| - \omega_{\text{thr}}(\phi))^+$. Using phase-aware thresholds—$(u_{\text{soft}}, u_{\text{hard}}, \omega_{\text{thr}}) = (0.87, 0.915, 9.6\text{ rad/s})$ during repeatable launch ($\phi < 0.48$) and $(0.81, 0.86, 7.2\text{ rad/s})$ during noisy touchdown/settle ($\phi \ge 0.48$) on `desk_lamp_st3215`, and $(0.895, 0.945, 9.9\text{ rad/s})$ vs. $(0.82, 0.87, 6.8\text{ rad/s})$ plus a universal ceiling above $0.955$ on `real_desk_lamp`—preserves crisp push-off authority while keeping landing transients safely below $1.00$. Two overlapping ramps control barrier strictness:

$$
\gamma(\alpha) = \mathrm{clip}\left(\frac{\alpha - 0.14}{0.20}, 0, 1\right), \qquad \beta(\alpha) = \mathrm{clip}\left(\frac{\alpha - 0.30}{0.14}, 0, 1\right)
$$

- **Discovery phase ($\alpha \le 0.14$, first 210k steps):** Gentle bounded barrier $c_{\text{early}} = \min\big(2.2,\quad 8\sum_i e_{\text{hard},i} + 2\sum_i v_{\text{ex},i}\big)$ with a mild bounded thermal term ($c_{\text{therm,early}} \le 0.8$) and mild fall penalty ($-18$). PPO reliably discovers full 11–13 cm airborne hopping from scratch.
- **Bounded projection phase ($\alpha \in [0.14, 0.34]$):** Smoothly interpolates via $\gamma(\alpha)$ toward the strict wall $c_{\text{raw}} = 14\sum_i \min(e_{\text{soft},i}, 0.4)^2 + 120\sum_i e_{\text{hard},i} + 16\sum_i v_{\text{ex},i}$ while capping extremes through a strictly increasing log-tail:

$$
c_{\text{mid}} = \begin{cases} c_{\text{raw}}, & c_{\text{raw}} \le 28, \\ 28 + 8\ln\left(1 + \dfrac{c_{\text{raw}} - 28}{8}\right), & c_{\text{raw}} > 28 \end{cases}
$$

  so mid-ramp spikes never shock PPO into falling. Over this same $\gamma(\alpha)$ window, `fall_pen` ramps from $-18$ to $-100$ and the **per-joint sum** thermal penalty ramps to its phase-aware strict form ($w_{\text{th}}(\phi)\sum_i \min(\max(0, |\tau_i| - 0.49), 1.8)^2$ with $w_{\text{th}} = 1.65$ during launch $[0.14, 0.34]$ and $2.85$ outside on `desk_lamp_st3215`; joint-weighted $[1.82, 0.55, 0.50]$ phase-aware thermal shaping plus a saturation guard above $1.70\text{ N}\cdot\text{m}$ on `real_desk_lamp`). Using $\sum_i$ rather than $\mathrm{mean}_i$ prevents the lightly loaded `shade_hinge` (0.11–0.12 N·m) from diluting thermal pressure on the bottleneck `lower_arm_hinge` by $3\times$.
- **Uncapped hardware polish ($\alpha \ge 0.44$, final 56% of training while learning rate is still >55% of $3\times 10^{-4}$):** Releases the cap ($\beta = 1$) to full uncapped $c_{\text{raw}}$ alongside full $c_{\text{therm,strict}}$.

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

## 6. From Primitive URDF to Real 23-Part Fusion 360 CAD (`real_desk_lamp`)

To bridge the remaining gap between an idealized primitive simulation and a 3D-printable mechanical build, we exported [`objects/desk_lamp_st3215/model.urdf`](../objects/desk_lamp_st3215/model.urdf) into analytic CAD reference `.step` bodies via `itwalks export-step desk_lamp_st3215`, designed the full 23-part mechanical assembly in **Fusion 360** ([`objects/real_desk_lamp/`](../objects/real_desk_lamp/)), and re-imported the STL URDF back into MuJoCo.

### 6.1 Mechanical Assembly, 8 mm Tube Upgrade, 15%-Infill Mass Audit & Bulb Tuning

Using a custom Fusion 360 **15% infill PLA material (`0.70 g/cm³`)** for all 3D-printed mounts, stabilizers, and cone shade, stiffer **8 mm OD carbon-fiber twin tubes** (`168 mm` lower / `128 mm` upper inside deeper 38 mm mount sockets), real 55 g ST3215-HS servos, a 166.3 g rear 3S LiPo (`battery_1` at $x = -60\text{ mm}$), an active `h30_imu_1` (10.9 g centered at $(0, 0)$ with `rpy="0 0 0"` verified upright), a **105.7 g poured white silicone foot pad** (`silicone_base_1`, $84.5\text{ cm}^3$), and a **14.3 g `bulb_1`** inside the cone shade produces a `701.2 g` build right in the momentum-transfer sweet spot:

| Rigid Group | Primitive `desk_lamp_st3215` | Real Fusion 360 CAD (`real_desk_lamp`, 8 mm CF + 15% Infill + Bulb) | Key Mechanical Differences |
| :--- | :---: | :---: | :--- |
| **`base_link` group** | 450.0 g ($x = -18\text{ mm}$) | **469.2 g** ($x \approx -25.8\text{ mm}$) | Yellow hollow Ø 190 mm bowl (`base_link`, 126.9 g absorbing ESP32/wires) + 105.7 g poured white silicone + 166.3 g rear LiPo + 55 g `st3215_hs_2_1` + 10.9 g `h30_imu_1` + 4.3 g mount. Shoulder pivot sits 48.25 mm above floor (+17.25 mm vs. primitive). |
| **`lower_arm`** | 110.0 g (250.0 mm) | **85.9 g** (253.1 mm) | Real 55 g `st3215_hs_1_1` + twin 8 mm × 168 mm CF tubes (10.6 g) + 15%-infill mounts (15.4 g) + 2× `stablizer` (4.9 g). |
| **`upper_arm`** | 105.0 g (210.0 mm) | **83.4 g** (213.1 mm) | Real 55 g `st3215_hs_1` + twin 8 mm × 128 mm CF tubes (8.1 g) + 15%-infill mounts (15.4 g) + 2× `stablizer` (4.9 g). |
| **`shade_head`** | 70.0 g | **62.8 g** | Hollow Ø 38→108 × 80 mm yellow `cone_shade_1` (41.2 g at 15% infill) + `14.3 g` `bulb_1` + `servo_head_mount_1` (7.2 g). |
| **Total** | **735.0 g** | **701.2 g** | Within 4.6% of target mass (`33.1%` upper-body ratio, neutral standing CoM `x = -0.3 mm`, lateral CoM offset `y = +0.5 mm`, 10-seed mean `roll_sin = 0.002`). |

Adding the `14.3 g` bulb proved critical for the 15%-infill 8 mm assembly: without the bulb (`686.9 g`, `31.7%` upper-body ratio, neutral standing CoM `x = -3.6 mm`), the lighter upper arm reduced momentum transfer to `+0.99 m` / `+8.4 cm` lift; adding `14.3 g` at the bulb restored `shade_head` to `62.8 g` (matching the 60–70 g sweet spot while staying safely below the ~110–135 g head thermal ceiling, with the `14.3 g` bulb well under a `30 g` added-head-mass budget) and—combined with launch-then-tuck `1.0 Hz` phasing (`CROUCH_PHASE_END = 0.17`, `HOP_PHASE_END = 0.60`, `LAND_PHASE_END = 0.72`, `TARGET_HOP_CLEARANCE = 0.250 m`, `TARGET_HOP_VEL = 2.20 m/s`) and phase-aware, joint-weighted ST3215-HS thermal/envelope shaping—boosted `1.0 Hz` performance to **`+2.55 m` / `+12.8 cm` lift** strictly inside `OK / OK / OK`.

### 6.2 Zero-Shot Transfer vs. Dedicated CAD Training (With Forward Camera Stabilization)

Running `desk_lamp_st3215`'s checkpoint **zero-shot (`0` retraining)** directly on the 23-part `objects/real_desk_lamp/` with active `imu_body: h30_imu_1` already hops up to `+2.38 m` (`+2.24 m` mean, `+10.7 cm` max / `+10.4 cm` mean lift) on surviving seeds, but the taller shoulder (`+17.25 mm`), widened shade limit (`-1.85 rad`), and real CAD mass distribution still cause `1.9%` launch-envelope overload (`1.85 N·m` peak, `0.658 N·m` RMS, `0.9%` saturation) and `5/10` multi-seed survival.

Training directly on [`objects/real_desk_lamp/`](../objects/real_desk_lamp/) with the widened `-1.85 rad` shade upward limit, all-phase forward camera horizon shaping ($2.60\max(0, \hat{d}_x) - 1.50|\hat{d}_z|$ during Phases 1–3; $3.20\max(0, \hat{d}_x) - 1.60|\hat{d}_z|$ during Phase 4), launch-then-tuck `1.0 Hz` phasing (`CROUCH_PHASE_END = 0.17`, `HOP_PHASE_END = 0.60`, `LAND_PHASE_END = 0.72`, `vel_reward = 13.0`), and joint-weighted phase-aware thermal/envelope shaping eliminates every zero-shot failure mode and surpasses the primitive co-designed lamp—delivering **`10/10` survival**, **`+2.55 m` / 8 s** (`31.9 cm/hop`), **`+12.8 cm` peak lift**, **zero torque saturation (`1.78 N·m` peak, `0.0%` saturation)**, continuous thermal compliance (`0.583 / 0.498 / 0.111 N·m <= 0.588 N·m`), **`0.0%` ST3215-HS envelope violations (`ENV_MAX = 0.94`)**, and stable forward camera gaze (`bulb_fwd_cos = 0.971`, **Figure 3** & **Figure 4**):

| Metric (8 s / 400 Steps, `--servo st3215-hs`) | Primitive `desk_lamp_st3215` (735 g) | Real CAD Zero-Shot (701 g, `0` Retrain) | **Real CAD Trained (701 g, 8 mm CF + Bulb, `h30_imu_1`)** |
| :--- | :---: | :---: | :---: |
| Survival | `10/10 (100%)` | `5/10 (50%)` | **`10/10 (100%)`** |
| Distance (8 s) / Peak Lift | `+2.41 m` / `+10.9 cm` | `+1.49 m` (`+2.24 m` mean / `+2.38 m` max surv) / `+10.7 cm` max (`+10.4 cm` mean) surv | **`+2.55 m` / `+12.8 cm`** |
| Peak Torque (worst joint) / Sat % | `1.74 N·m` / `0.0%` | `1.85 N·m` / `0.9%` | **`1.78 N·m` / `0.0%`** |
| RMS Torques `[L, U, S]` (N·m) | `0.577 / 0.514 / 0.124` | `0.658 / 0.582 / 0.180` | **`0.583 / 0.498 / 0.111`** *(all < 0.588)* |
| `ENV_MAX` / `ENV_OUT%` | `0.96` / `0.0%` | `1.81` / `1.9%` | **`0.94` / `0.0%`** |
| Mean Camera Pitch / `bulb_fwd_cos` | `-38.4°` / `0.738` | `-13.2°` / `0.883` | **`-6.5°` (`-4.0°` settle) / `0.971`** |
| ST3215-HS Audit | **`OK / OK / OK`** | `OVERLOAD ×3` | **`PASS — OK / OK / OK`** |

![Figure 3: Six-frame steady-state hop cycle of the trained 23-part Fusion 360 CAD desk lamp showing yellow base and shade, 8 mm carbon tubes, 14.3 g bulb, active H30 IMU, rear 3S LiPo, and level forward camera gaze](figures/real_desk_lamp_hop_sequence.png)

*Figure 3. **Trained 1.0 Hz hop cycle on the real 23-part Fusion 360 CAD (`real_desk_lamp`, 0.701 kg, 8 mm CF tubes, `14.3 g` bulb, active `h30_imu_1`)** (single continuous steady-state stride, t = 1.82–2.78 s, +33 cm hop). Across all four phases—including coiled recovery **(a)** ($q_1 = +0.78\text{ rad}$, `cam = -5.1°`, `0.03 W`), crisp launch **(b)** ($\tau_0 = -1.66\text{ N}\cdot\text{m}$, `ENV = 0.87`), parabolic apex **(d)** (`+12.8 cm` lift, `vx = +1.11 m/s`, `cam = -5.2°`), dead-flat silicone touchdown **(e)** (`upright = 1.000`, `cam = -1.4°`), and settled recovery **(f)** (`gaze = 0.98`)—the yellow shade and bulb stay aimed downrange (`-4.0°` settle pitch) while `lower_arm_hinge` peaks at `1.78 N·m` across 10 seeds (`0.0%` saturation).*

![Figure 4: 10-seed ST3215-HS torque-speed envelope and waveform audit for trained real_desk_lamp](figures/real_desk_lamp_envelope.png)

*Figure 4. **10-seed Feetech ST3215-HS (12 V) feasibility audit on the trained 23-part Fusion 360 CAD (`real_desk_lamp`, 0.701 kg)**. Every operating point across all 4,000 steps fills the green DC motor torque–speed triangle cleanly up to its safe boundary (`ENV_MAX = 0.94 / 0.94 / 0.94`, `0.0%` violations, `0.0%` saturation, `OK / OK / OK`), with 2.96 W combined mean mechanical power (`1.57 W` + `1.19 W` + `0.20 W`).*

### 6.3 Exact Non-Convex STL Self-Collision & Clearance Audit

Because MuJoCo approximates concave STL parts (hollow bowls, cone shades, U-brackets) as convex hulls during training, we performed an exact non-convex STL triangle–triangle intersection and minimum-clearance scan across all 23 CAD meshes over 200 sampled frames of the trained 8 s rollout (excluding fixed-welded sibling parts within the same rigid link):

- **Self-collisions during trained hopping:** **`0` triangle–triangle intersections** across all 23 STL meshes (and `0` MuJoCo cross-group contacts with `self_collision=True` across all 10 seeds / 4,000 steps; 10-seed joint ranges `q0 ∈ [-0.411, +0.613]`, `q1 ∈ [-0.731, +0.782]`, `q2 ∈ [-1.817, +0.005]`).
- **Minimum non-mating physical clearances (8 mm tubes & mounts):**
  - `servo_tube_base_mount_1_1` ↔ `tube_servo_mount_1` (elbow horn clearance): **`2.41 mm`** *(tightest print-tolerance zone)*
  - `carbon_fibre_tube_128` ↔ `st3215_hs_1_1` / `servo_tube_base_mount_1_1`: **`7.75 mm`** / **`8.28 mm`**
  - `servo_head_mount_1` ↔ `servo_tube_base_mount_1`: **`16.50 mm`**
  - `servo_base_mount_1` ↔ `tube_servo_mount_1_1`: **`18.18 mm`**
  - `battery_1` (rear 3S LiPo) ↔ `tube_servo_mount_1_1`: **`19.81 mm`**
  - `carbon_fibre_tube_128` ↔ `carbon_fibre_tube_168` (8 mm twin tubes at deepest crouch): **`20.49 mm`**
  - `cone_shade_1` / `bulb_1` ↔ `st3215_hs_1` (wrist servo): **`23.73 mm`** / **`26.71 mm`**
  - `h30_imu_1` ↔ `tube_servo_mount_1_1`: **`23.58 mm`**
- **Extreme joint-limit safety corners:** Full back crouch `[-1.1, +0.78, -1.85]`, full stretch `[-1.1, -1.25, +0.85]`, and max rollout forward crouch `[+0.61, +0.78, -1.82]` are all **100% collision-free** (`0` STL triangle–triangle hits and `0` MuJoCo convex-hull cross-group contacts). Clamping `q0 <= +0.80` / `q2 <= +0.20` in MCU firmware guarantees collision-free operation even under manual jogging.

---

## 7. Reproducing From Scratch

Every result in this report reproduces cleanly via the `itwalks` CLI (~5.5 minutes per fresh training run on Apple Silicon CPU):

```bash
# 1. Train the primitive co-designed lamp from scratch (1.5M steps, 16 envs)
uv run itwalks train desk_lamp_st3215

# 2. Export analytic B-Rep CAD reference STEP parts for Fusion 360 / Onshape
uv sync --extra cad
uv run itwalks export-step desk_lamp_st3215 --out objects/desk_lamp_st3215/step

# 3. Train directly on the 23-part Fusion 360 CAD assembly (active h30_imu_1)
uv run itwalks train real_desk_lamp

# 4. 10-seed ST3215-HS feasibility audit + torque-speed envelope plot
uv run itwalks bench real_desk_lamp --seeds 10 --steps 400 --servo st3215-hs \
    --plot renders/real_desk_lamp_envelope.png

# 5. Render 8-second 720p video with live per-joint ST3215-HS torque HUD
uv run itwalks render real_desk_lamp --steps 400 --torque-hud --servo st3215-hs \
    --out renders/real_desk_lamp_torque_hud.mp4

# 6. Export zero-dependency C99 (policy.h), JSON, Python & PyTorch deployment bundle
uv run itwalks export real_desk_lamp --out exports/real_desk_lamp
```

For physical assembly, component BOM, battery placement math, and wiring details, see [`objects/desk_lamp_st3215/BUILD.md`](../objects/desk_lamp_st3215/BUILD.md).
