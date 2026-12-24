# Emergent Pixar-Style Hopping via Phase-Structured Reward Shaping and Servo-Envelope Curricula on a Hardware-Feasible Desk Lamp (Primitive Co-Design to 22-Part Fusion 360 CAD)

**Technical Report / Sim-to-Real Study — `ItWalks` ([`objects/desk_lamp_st3215`](../objects/desk_lamp_st3215) & [`objects/real_desk_lamp`](../objects/real_desk_lamp))**  
**Platform:** MuJoCo (`implicitfast`, $\Delta t_{\text{sim}} = 4\text{ ms}$, $50\text{ Hz}$ control) · CleanRL PPO · Feetech ST3215-HS (12 V)

---

## Abstract

Generating expressive, characterful locomotion—such as Pixar's *Luxo Jr.* hopping desk lamp—on an underactuated physical robot driven by low-cost hobby serial-bus servos presents a coupled control, morphological, and reinforcement-learning (RL) optimization problem. Unlike unconstrained simulation characters, a real $0.71\text{--}0.74\text{ kg}$ bolted carbon/PLA desk lamp actuated by three Feetech ST3215-HS servos ($1.96\text{ N}\cdot\text{m}$ stall, $11.10\text{ rad/s}$ no-load, $0.588\text{ N}\cdot\text{m}$ continuous thermal limit) must transfer vertical momentum into a heavy $450\text{--}463\text{ g}$ electronics base ($\sim 61\text{--}65\%$ of total mass) using only three planar pitch hinges (`axis="0 1 0"`), zero roll/yaw actuation, and yaw-invariant 19-D onboard IMU/encoder observations.

In this technical report, we trace the full end-to-end sim-to-real pipeline:
1. **Morphological co-design & single-run curriculum (`desk_lamp_st3215`, $0.735\text{ kg}$):** We dissect how the 4-phase reward architecture in [`objects/desk_lamp_st3215/reward.py`](../objects/desk_lamp_st3215/reward.py), combined with rearward base CoM balancing ([`objects/desk_lamp_st3215/model.urdf`](../objects/desk_lamp_st3215/model.urdf)) and a two-phase survival-safe curriculum (`ctx.train_progress`), produces buoyant $1.0\text{ Hz}$ Pixar-style hopping in a **single fresh $1.5\text{M}$-step PPO run** with `10/10` survival and `0.0%` ST3215-HS envelope violations (`OK / OK / OK`). Crucially, the lamp's signature pre-jump anticipation dip ($q_1 = +0.70\text{ rad}$) with horizon-locked gaze ($\cos\theta_{\text{gaze}} = 0.91\text{--}0.98$) **emerges organically** from thermal RMS limits, world-frame gaze stabilization, and maximum-stroke launch physics.
2. **Real 22-part Fusion 360 CAD validation & dedicated training (`real_desk_lamp`, $0.714\text{ kg}$):** Exporting analytic reference `.step` geometry via `itwalks export-step` into Fusion 360, we validate a full 22-part STL assembly (15% infill PLA + $106\text{ g}$ poured white silicone foot, $166.3\text{ g}$ rear 3S LiPo, active `h30_imu_1`, and four twin-tube stabilizers). Zero-shot transfer from `desk_lamp_st3215` already survives `100%` (`+1.51 m` / 8 s), and dedicated training directly on [`objects/real_desk_lamp/`](../objects/real_desk_lamp/) with all-phase forward camera stabilization achieves **`OK / OK / OK`** (`1.36 N·m` peak, `0.0%` saturation, `0.0%` envelope violations), **`-3.2°` mean horizon camera pitch** (`bulb_fwd_cos = 0.960`), and **zero exact STL self-collisions** (`>= 17.7 mm` minimum non-mating clearance).

---

## 1. Problem Formulation

### 1.1 Underactuated Dynamics & Observation Space

The robot consists of four rigid sub-assemblies—`base_link`, `lower_arm` ($L_1 = 0.250\text{ m}$), `upper_arm` ($L_2 = 0.210\text{ m}$), and `shade_head`—connected by three revolute pitch joints $\mathbf{q} = [q_0, q_1, q_2]^\top$ (`lower_arm_hinge`, `upper_arm_hinge`, `shade_hinge`) resting on an unactuated 6-DoF floating base (`freejoint`).

Because there are **no roll or yaw actuators**, any lateral asymmetry or roll velocity at touchdown accumulates open-loop across hops until tip-over. Furthermore, the policy operates strictly in hardware-deployable **`obs_mode: imu`** ($\mathcal{O} \subset \mathbb{R}^{19}$):

$$\mathbf{o}_t = \Big[\underbrace{\mathbf{g}_{\text{local}}}_{\mathbb{R}^3},\; \underbrace{\boldsymbol{\omega}_{\text{local}}}_{\mathbb{R}^3},\; \underbrace{\mathbf{q}}_{\mathbb{R}^3},\; \underbrace{\dot{\mathbf{q}}}_{\mathbb{R}^3},\; \underbrace{\mathbf{a}_{t-1}}_{\mathbb{R}^3},\; \underbrace{\sin(2\pi f_1 t),\cos(2\pi f_1 t),\sin(2\pi f_2 t),\cos(2\pi f_2 t)}_{\mathbb{R}^4}\Big]$$

with harmonic phase clock frequencies $(f_1, f_2) = (1.0, 2.0)\text{ Hz}$. Notice that the observation contains **no global $(x, y, z)$ coordinates and no compass yaw**, ensuring the learned policy can be exported directly to an ESP32 microcontroller with only a 6-axis IMU and servo encoder feedback. Choosing $f_2 = 2 f_1$ (rather than the default $2.5\text{ Hz}$) ensures $\operatorname{lcm}(1/f_1, 1/f_2) = 1.0\text{ s}$, eliminating odd/even double-hop phase aliasing observed when half-integer harmonics flip sign across alternating seconds.

### 1.2 Real Actuator Constraints (Feetech ST3215-HS, 12 V)

Each internal hinge is modeled with realistic position-servo PD dynamics ($k_p = [10.5, 10.0, 4.8]\text{ N}\cdot\text{m/rad}$, $k_v = [0.20, 0.16, 0.08]\text{ N}\cdot\text{m}\cdot\text{s/rad}$, reflected gearbox armature $I_{\text{arm}} = 0.0016\text{ kg}\cdot\text{m}^2$, implicit linear damping $b = 0.04\text{ N}\cdot\text{m}\cdot\text{s/rad}$). Every joint $i \in \{0, 1, 2\}$ must satisfy four simultaneous hardware feasibility constraints over multi-seed rollouts:

1. **Stall torque ceiling:** $\max_t |\tau_i(t)| \le \tau_{\text{stall}} = 1.96\text{ N}\cdot\text{m}$
2. **No-load speed ceiling:** $\max_t |\dot{q}_i(t)| \le \omega_0 = 106\text{ RPM} = 11.1003\text{ rad/s}$
3. **Linear DC motor back-EMF torque–speed envelope:**
   $$u_i(t) \triangleq \frac{|\tau_i(t)|}{\tau_{\text{stall}}} + \frac{|\dot{q}_i(t)|}{\omega_0} \le 1.0 \quad \forall t$$
4. **Continuous thermal duty ceiling (30% stall RMS):**
   $$\tau_{i,\text{rms}} = \sqrt{\frac{1}{T}\sum_{t=1}^{T}\tau_i(t)^2} \le \tau_{\text{cont}} = 0.30\,\tau_{\text{stall}} = 0.588\text{ N}\cdot\text{m}$$

---

## 2. Morphological Co-Design & Mass-Distribution Physics

Before reward shaping can succeed, the physical mass distribution must admit a dynamically feasible hopping trajectory inside $u_i(t) \le 1.0$ and $\tau_{i,\text{rms}} \le 0.588\text{ N}\cdot\text{m}$.

### 2.1 Vertical Momentum-Transfer Coupling

Because the circular base *is* the foot (there are no legs extending below it), full-base liftoff occurs only when the upper body (mass $m_u = m_{\text{lower}} + m_{\text{upper}} + m_{\text{shade}}$) accelerates upward to vertical velocity $v_{u,z}$ and decelerates against the shoulder/elbow joints, transferring upward momentum to the combined system $M = m_b + m_u$:

$$v_{\text{cm},z} = \frac{m_u}{m_b + m_u}\, v_{u,z}, \qquad h_{\text{ballistic}} \approx \frac{v_{\text{cm},z}^2}{2g}$$

This creates a fundamental two-sided trade-off under a speed-limited, thermally-limited servo:
- **Too little upper mass ($m_u \ll m_b$):** Even at the full $\omega_0 = 11.10\text{ rad/s}$ servo speed ceiling, $m_u v_{u,z}$ cannot impart enough impulse to lift the heavy base cleanly off the desk.
- **Too much distal head mass ($m_{\text{shade}} \ge 135\text{ g}$):** Static gravity torque $\tau_g \propto m_{\text{shade}} g L_2$ consumes $>65\%$ of the $0.588\text{ N}\cdot\text{m}$ thermal RMS budget at rest, leaving insufficient headroom for dynamic launch impulses.

### 2.2 Three Non-Obvious Hardware Findings

A systematic 20-configuration PPO + `st3215-hs` sweep from $m_b = 250\text{ g}$ to $750\text{ g}$ established three structural design principles embedded in [`objects/desk_lamp_st3215/model.urdf`](../objects/desk_lamp_st3215/model.urdf) and [`objects/desk_lamp_st3215/BUILD.md`](../objects/desk_lamp_st3215/BUILD.md):

1. **Rearward Base CoM Offset ($x_{\text{base}} = -18\text{ mm}$):** The forward-reaching `upper_arm` ($210\text{ mm}$) and `shade_head` pull the resting CoM forward by $+18\text{--}25\text{ mm}$. Mounting the 3S LiPo transversely at $x \approx -55\text{ to }-60\text{ mm}$ inside the $\varnothing 190\text{ mm}$ base shifts the combined `base_link` CoM rearward to $x \approx -18\text{ to }-24\text{ mm}$, centering the standing whole-lamp CoM near the base center. At $m_b = 450\text{ g}$, this single layout change doubled forward distance ($+0.88\text{ m} \to +1.70\text{--}1.80\text{ m}$) while *reducing* `lower_arm_hinge` RMS torque.
2. **Keep the Elbow Servo at the Elbow (Do Not Relocate to Base):** Relocating the $55\text{ g}$ elbow servo into `base_link` via belt/linkage (`lower_arm`: $75\text{ g} \to 30\text{ g}$) actually *increased* thermal RMS ($0.681\text{ N}\cdot\text{m}$ vs. $0.532\text{ N}\cdot\text{m}$). Because `lower_arm` is swept backward by $-0.20\text{ rad}$ ($-11.5^\circ$) in the neutral Z-stance, the elbow servo sits behind the shoulder pivot and acts as a **passive static gravity counterbalance** against the forward upper arm and shade.
3. **Thermal Ceiling & Bolted-Hardware Sweet Spot ($0.735\text{ kg}$):** Pushing $m_b$ upward monotonically increases `lower_arm_hinge` RMS until crossing the continuous thermal boundary between $600\text{ g}$ ($0.584\text{ N}\cdot\text{m}$, `OK`) and $650\text{ g}$ ($0.598\text{ N}\cdot\text{m}$, `THERMAL WARN`). Accounting honestly for real aluminum 25T horns, 3D-printed clamps, bearings, fasteners, and bus cables yields the **0.735 kg bolted target** ($450\text{ g}$ base / $110\text{ g}$ lower arm / $105\text{ g}$ upper arm / $70\text{ g}$ shade, $61.2\%$ base ratio), leaving $\sim 13\%$ thermal headroom on the hottest joint.

---

## 3. Reward Architecture for Expressive Character Locomotion

At every $50\text{ Hz}$ control step, `compute_reward(ctx)` decomposes the scalar objective into a **4-phase periodic behavioral term**, **global attitude and planar-stability shaping**, **exact contact-topology termination**, and **curriculum-scheduled servo envelope and thermal penalties**:

$$r_t = r_{\text{phase}}(\phi_t) + r_{\text{alive}} + r_{\text{att}} - c_{\text{planar}} - c_{\text{smooth}} - c_{\text{env}}(\alpha) - c_{\text{therm}}(\alpha)$$

where $\phi_t = (t \bmod 1.0) \in [0, 1)$ is the normalized $1.0\text{ Hz}$ gait phase and $\alpha \in [0, 1]$ (`ctx.train_progress`) is the normalized training curriculum progress.

```mermaid
flowchart LR
    P1["Phase 1: Crouch & Aim<br/>φ ∈ [0.00, 0.21)<br/>Grounded + coil toward Q_CROUCH"] --> P2["Phase 2: Launch & Flight<br/>φ ∈ [0.21, 0.54)<br/>Parabolic arc + air-gated vx + Q_HOP"]
    P2 --> P3["Phase 3: Cushion Landing<br/>φ ∈ [0.54, 0.68)<br/>Anti-bounce + velocity damping + Q_LAND"]
    P3 --> P4["Phase 4: Alert Settle & Scan<br/>φ ∈ [0.68, 1.00)<br/>Grounded stillness + world-frame gaze"]
    P4 --> P1
```

### 3.1 Exact Contact Topology & Pitch-Independent Attitude

Unconstrained locomotion rewards on a desk lamp fail via two classic reward hacks:
1. **Inchworm crawling:** Resting on both the base rim and the yellow shade rim to scoot forward without hopping. Height-threshold heuristics (`shade_z > h_min`) fail because `shade_head`'s origin sits at the wrist hinge while its collision geometry extends $\sim 8\text{ cm}$ below. Instead, `_inspect_floor_contacts()` scans MuJoCo's exact contact list `data.contact[:data.ncon]` against geom `"floor"` to compute exact binary flags `(base_in_contact, non_base_contact)` (on multi-body CAD URDFs, all fixed-joint base sub-links such as `silicone_base_1`, `battery_1`, and `h30_imu_1` are grouped into `base_bids`). Any non-base floor contact immediately terminates the episode (`fallen = True`).
2. **False heading termination during dynamic hop pitch:** Standard heading checks using `R[0, 0] = cos(yaw) * cos(pitch)` falsely terminate clean vertical-plane hops whenever the base pitches nose-up during takeoff. We decouple 3D attitude into three orthogonal quantities from the base rotation matrix $\mathbf{R} \in SO(3)$:
   - **Uprightness:** $u = R_{2,2} = \cos(\text{tilt})$
   - **Pure lateral roll:** $s_{\text{roll}} = |R_{2,1}|$ (zero for pure XZ hopping pitch; penalized via $c_{\text{roll}} = 1.40\,s_{\text{roll}} + 0.20|\omega_x|$)
   - **Pitch-independent horizontal yaw:** $\cos\psi = R_{0,0} / \sqrt{R_{0,0}^2 + R_{1,0}^2}$

Termination occurs iff $\text{contact}_{\text{non-base}} \lor (u < 0.45) \lor (s_{\text{roll}} > 0.45) \lor (\cos\psi < 0.30)$.

### 3.2 Broad Linear–Quadratic Posture Attractors

Gaussian pose kernels $\exp(-\beta \|\mathbf{q} - \mathbf{q}^*\|^2)$ suffer from vanishing gradients whenever a joint is far from its target (e.g., an arm stuck hyper-extended at $-1.2\text{ rad}$), stalling exploration. Instead, `_pose_reward()` combines a broad linear cone with a smooth quadratic restoring term weighted by $\mathbf{w} = [0.65, 1.35, 0.75]$:

$$R_{\text{pose}}(\mathbf{q}, \mathbf{q}^*; s) = s \left(\max\left(0,\, 1 - \frac{\sqrt{\sum_i w_i (q_i - q_i^*)^2 + \epsilon}}{2.2}\right) - 0.30 \sum_i w_i (q_i - q_i^*)^2\right)$$

This guarantees a non-vanishing restoring gradient across the entire $[-1.85, +1.1]\text{ rad}$ joint space while remaining gentle enough near the basin for physics and thermal constraints to bend the trajectory optimally.

### 3.3 The Four Phases of the 1.0 Hz Cycle

Let $h = \max(0,\, z_{\text{base}} - z_{\text{rest}})$ be base clearance above rest ($z_{\text{rest}} = 0.011\text{ m}$ on `desk_lamp_st3215`; $0.006\text{ m}$ on `real_desk_lamp`), and `base_in_air = (not base_in_contact) and (not non_base_contact)`:

| Phase | Window $\phi$ | Primary Reward Structure | Animation Principle Induced |
| :--- | :---: | :--- | :--- |
| **1. Crouch / Aim** | $[0.00, 0.21)$ | Interpolated pose $\mathbf{Q}_{\text{STAND}} \to \mathbf{Q}_{\text{CROUCH}}$, grounded bonus ($+0.80$) vs. early-liftoff penalty ($-2.20$), anti-slide ($-0.65|v_x| - 0.50\max(0, v_z)$) | **Anticipation** (plant base flat, coil energy without premature shuffling) |
| **2. Launch & Flight** | $[0.21, 0.54)$ | Normalized sub-phase $u \in [0,1]$, parabolic clearance target $h^*(u) = 0.140 \cdot 4u(1-u)$, takeoff gradient $2.20\min(v_z^+, 1.45)$ for $u<0.36$, lift gradient $3.00\min(h/0.14, 1)$, core airborne bonus ($+2.20$), air-gated forward velocity $7.0\min(v_x, 1.12)(0.28 + 0.72 g_{\text{air}})$, skyward stretch $\mathbf{Q}_{\text{HOP}}$ | **Squash-and-Stretch & Arc** (single cohesive parabolic arc; narrow $330\text{ ms}$ window prevents choppy double-bounces) |
| **3. Cushion Landing** | $[0.54, 0.68)$ | Grounded contact bonus ($+1.25$) vs. secondary-bounce penalty ($-2.20$), flat upright bonus ($1.15\,u$), absorption pose $\mathbf{Q}_{\text{LAND}}$, linear & angular velocity damping | **Follow-Through & Overlap** (dead-flat touchdown with zero rebound bounce) |
| **4. Alert Settle & Scan** | $[0.68, 1.00)$ | Grounded stillness, upright pose $\mathbf{Q}_{\text{STAND}}$, **world-frame gaze bonus** $1.95\max(0, \hat{d}_x) - 0.45|\hat{d}_z|$, strong joint-velocity & action-rate damping | **Staging & Personality** (calm pause locking bulb/camera dead-level on the horizon) |

Notice an asymmetric structural principle verified empirically during tuning: **grounded penalties appear in Phases 1, 3, and 4, while Phase 2 shaping is strictly positive for upward/forward exploration**. Putting a negative "still on ground" penalty inside Phase 2 scares PPO into risk-averse standing still; keeping Phase 2 strictly positive lets exploration break through into airborne flight.

### 3.4 World-Frame Gaze Stabilization

The bulb/camera optical axis is fixed in the shade's local frame (tilted by $-0.45\text{ rad}$ on `desk_lamp_st3215`, or directly along `cone_shade_1`'s local $+Z$ mouth on `real_desk_lamp`):

$$\hat{\mathbf{d}}_{\text{world}} = \mathbf{R}_{\text{shade}}\,\hat{\mathbf{d}}_{\text{local}}$$

Rewarding $\max(0, \hat{d}_{\text{world},x}) - c_z|\hat{d}_{\text{world},z}|$ compels the shade to counter-rotate against arm pitch—creating a natural vestibulo-ocular-like head lock along $+X$ regardless of arm elevation. On `real_desk_lamp` (Section 6.3), extending this gaze term across all four phases keeps an onboard head camera aimed level at the horizon (`-3.2°` mean pitch) rather than dipping toward the desk during crouch and landing.

---

## 4. Solving the Constrained-RL Exploration Dilemma

Enforcing strict real-servo constraints ($u_i \le 1.0$, $\tau_{i,\text{rms}} \le 0.588\text{ N}\cdot\text{m}$) during single-run PPO from scratch exposes a sharp mathematical conflict caused by PPO's initial Gaussian exploration noise ($\sigma_0 = e^{-0.5} \approx 0.606$):

1. **Suicide trap (unbounded penalty from step 0):** Under random initial actions, $u_i \in [1.5, 2.2]$. An uncapped penalty $120 \sum_i (u_i - 0.88)^+$ produces $-50$ to $-100$ per step, making immediate termination (`fallen = True`) higher-return than surviving.
2. **Stand-still local optimum (strong early penalty + large fall penalty):** Adding a large fall penalty prevents suicide, but penalizing $u_i > 0.88$ harshly from step 0 teaches PPO to stay motionless ($u_i \approx 0.4$, $0\%$ airtime) rather than risk takeoff spikes.
3. **2-frame launch-cheating (permanently capped penalty):** Capping $c_{\text{env}} \le 15$ allows clean hop discovery from scratch, but at convergence PPO happily pays $-30$ across 2 illegal launch frames ($u_i = 1.6$) to harvest $+150$ across the subsequent 12 airborne frames.

### Two-Phase Survival-Safe Curriculum (`ctx.train_progress`)

To resolve all three failure modes in a **single fresh `uv run itwalks train` run** with zero `--resume` stages, [`src/itwalks/ppo.py`](../src/itwalks/ppo.py) broadcasts normalized progress $\alpha \in [0, 1]$ to training environments via `set_train_progress(alpha)`, while deterministic evaluation (`eval_env`), benchmarks, and `--resume` runs **always hold $\alpha = 1.0$** (ensuring `best.pt` is strictly evaluated against the final hardware-feasible objective).

Inside `reward.py`, two overlapping ramps control barrier strictness:

$$\gamma(\alpha) = \operatorname{clip}\left(\frac{\alpha - 0.14}{0.20},\, 0,\, 1\right), \qquad \beta(\alpha) = \operatorname{clip}\left(\frac{\alpha - 0.30}{0.14},\, 0,\, 1\right)$$

- **Discovery phase ($\alpha \le 0.14$, first $210\text{k}$ steps):** Gentle bounded barrier $c_{\text{early}} = \min\big(2.2,\; 8\sum e_{\text{hard}} + 2\sum v_{\text{ex}}\big)$ with mild fall penalty ($-18$). PPO reliably discovers full $11\text{--}13\text{ cm}$ airborne hopping from scratch.
- **Bounded projection phase ($\alpha \in [0.14, 0.34]$):** Smoothly interpolates toward the strict wall $c_{\text{raw}} = 14\sum \min(e_{\text{soft}}, 0.4)^2 + 120\sum e_{\text{hard}} + 16\sum v_{\text{ex}}$ while capping extremes through a strictly increasing log-tail $c_{\text{mid}} = 28 + 8\ln(1 + (c_{\text{raw}} - 28)/8)$ so mid-ramp spikes never shock PPO into falling. Simultaneously ramps `fall_pen` from $-18 \to -100$.
- **Uncapped hardware polish ($\alpha \ge 0.44$, final $56\%$ of training while learning rate is still $>55\%$ of $3\times 10^{-4}$):** Releases the cap ($\beta = 1$) to full uncapped $c_{\text{raw}}$ plus a **per-joint sum** thermal penalty $c_{\text{therm}} = 3.20\sum_i \min(\max(0, |\tau_i| - 0.47), 1.8)^2$. Using $\sum_i$ rather than $\operatorname{mean}_i$ prevents the lightly loaded `shade_hinge` ($0.10\text{ N}\cdot\text{m}$) from diluting thermal pressure on the bottleneck `lower_arm_hinge` by $3\times$.

---

## 5. Emergent Pixar Biomechanics on `desk_lamp_st3215` (0.735 kg)

Inspecting steady-state rollouts of the converged $0.735\text{ kg}$ single-run checkpoint ([`checkpoints/desk_lamp_st3215/best.pt`](../checkpoints/desk_lamp_st3215/best.pt)) across $7$ consecutive cycles ($t = 1.0\text{--}8.0\text{ s}$) reveals why the learned motion looks strikingly alive—even beyond what was explicitly written into the reference poses.

![Figure 1: Six-frame steady-state hop cycle showing emergent anticipation dip, skyward stretch, parabolic apex, dead-flat touchdown, and target-locked recovery](figures/hop_sequence.png)

*Figure 1. **Emergent 1.0 Hz Pixar-style hop cycle on the 0.735 kg `desk_lamp_st3215` policy** (single continuous steady-state stride, $t = 1.82\text{--}2.74\text{ s}$, $+19\text{ cm}$ hop). Panels **(a)**–**(f)** trace one full cycle across the four reward phases: **(a)** deep coiled anticipation dip ($q_1 = +0.70\text{ rad}$) during Phase 4 thermal cooling with level horizon gaze; **(b)** single crisp shoulder launch impulse ($\tau_0 = -1.85\text{ N}\cdot\text{m}$, `ENV = 0.97`); **(c)** maximum-stroke skyward whip ($1.82\text{ rad}$ sweep); **(d)** clean ballistic apex ($+9.6\text{ cm}$ clearance, visible separation from floor reflection); **(e)** dead-flat follow-through touchdown (`upright = 1.000`, zero rebound); and **(f)** immediate fold back into low-torque, target-locked recovery.*

### 5.1 Quantitative Phase-by-Phase Telemetry (`desk_lamp_st3215`, Steady State)

| Phase | Step Reward | Cycle Reward | Max Clr | Air % | Mean (Min) Upright | Mean Gaze | Peak `ENV` `[L, U, S]` | RMS Torque `[L, U, S]` (N·m) | Mean Mech. Power | Joint Arc `[q0, q1, q2]` (rad) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. Crouch** $[0.00, 0.21)$ | $+1.55$ | $+16.2$ | $2.8\text{ cm}$ | $9.6\%$ | $0.989\;(0.948)$ | $0.551$ | `[0.97, 0.80, 0.69]` | `[0.928, 0.297, 0.144]` | $3.10\text{ W}$ | `[+0.03..+0.42]`, `[-0.75..+0.44]`, `[-0.98..+0.13]` |
| **2. Launch & Flight** $[0.21, 0.54)$ | $+11.13$ | $+184.5$ | **$9.6\text{ cm}$** | **$72.4\%$** | $0.936\;(0.769)$ | $0.896$ | `[0.85, 0.82, 0.70]` | `[0.429, 0.548, 0.134]` | $3.41\text{ W}$ | `[-0.16..+0.21]`, `[-1.12..+0.24]`, `[-0.96..+0.06]` |
| **3. Cushion Land** $[0.54, 0.68)$ | $+5.72$ | $+40.1$ | $0.0\text{ cm}$ | $0.0\%$ | **$1.000\;(1.000)$** | **$0.976$** | `[0.23, 0.61, 0.38]` | `[0.247, 0.526, 0.055]` | $1.45\text{ W}$ | `[-0.18..-0.15]`, `[+0.24..+0.59]`, `[-1.34..-0.96]` |
| **4. Alert Settle** $[0.68, 1.00)$ | $+7.08$ | $+113.3$ | $0.0\text{ cm}$ | $0.0\%$ | **$1.000\;(1.000)$** | **$0.908$** | `[0.22, 0.47, 0.43]` | **`[0.175, 0.348, 0.019]`** | **$0.51\text{ W}$** | `[-0.18..+0.03]`, **`[+0.44..+0.70]`**, **`[-1.38..-0.98]`** |

### 5.2 Anatomy of the Emergent Deep Dip

Notice a striking discrepancy between the hand-written reference pose $\mathbf{Q}_{\text{STAND}} = [-0.04, -0.14, -0.98]\text{ rad}$ and what the policy actually chooses during Phase 4 (**Figure 1(a, f)**): the policy **deliberately folds `upper_arm_hinge` down to $q_1 = +0.70\text{ rad}$ ($+40^\circ$)** while tilting `shade_hinge` up to **$q_2 = -1.38\text{ rad}$ ($-79^\circ$)** and sweeping `lower_arm_hinge` back to $q_0 = -0.18\text{ rad}$.

Three physical mechanisms reinforce each other simultaneously:

1. **Thermal Duty-Cycle Cooling:** During Phase 1 launch, `lower_arm_hinge` operates at $0.928\text{ N}\cdot\text{m}$ RMS. Folding `upper_arm` down to $+0.70\text{ rad}$ shortens its horizontal moment arm by $\cos(40^\circ) = 0.766$ while sweeping `lower_arm` back counterbalances the forward load—slashing Phase 4 `lower_arm_hinge` RMS to **`0.175 N·m`** ($0.51\text{ W}$ total mechanical power) and pulling full-cycle RMS down to **`0.512 N·m <= 0.588 N·m`**.
2. **Emergent Target-Locked Gaze:** Because Phase 4 rewards *world-frame* horizontal gaze $\hat{d}_{\text{world},x}$, folding `upper_arm` downward triggers an exact compensating upward pitch of `shade_hinge`, locking the glowing bulb level on the horizon ($\cos\theta_{\text{gaze}} = 0.90\text{--}0.98$)—which reads visually as intentional anticipation.
3. **Maximum Acceleration Stroke Under a Speed Ceiling:** Starting from the deep $+0.70\text{ rad}$ coil gives `upper_arm_hinge` a continuous **$1.82\text{ rad}$ ($104^\circ$) upward sweep** to accelerate the $285\text{ g}$ upper body upward without exceeding $11.10\text{ rad/s}$ or $1.96\text{ N}\cdot\text{m}$.

In short, **real actuator physics acted as a natural animation regularizer**: constrained optimization discovered Disney/Pixar's principles of *Anticipation*, *Squash-and-Stretch*, *Follow-Through*, and *Overlapping Action* as the physically optimal solution.

![Figure 2: ST3215-HS per-joint torque-speed envelope and 1.0 Hz torque waveforms on desk_lamp_st3215](figures/st3215_hs_envelope.png)

*Figure 2. **10-seed Feetech ST3215-HS (12 V) servo feasibility audit on `desk_lamp_st3215`** (`--servo st3215-hs`). All three joints remain strictly inside the green DC motor back-EMF envelope ($u_i(t) \le 1.0$, `0.0%` violations) and inside the dashed orange continuous thermal band ($\pm 0.588\text{ N}\cdot\text{m}$, `OK / OK / OK`).*

---

## 6. From Primitive URDF to Real 22-Part Fusion 360 CAD (`real_desk_lamp`)

To bridge the remaining gap between an idealized primitive simulation and a 3D-printable mechanical build, we exported [`objects/desk_lamp_st3215/model.urdf`](../objects/desk_lamp_st3215/model.urdf) into analytic CAD reference `.step` bodies via `itwalks export-step desk_lamp_st3215`, designed the full 22-part mechanical assembly in **Fusion 360** ([`objects/real_desk_lamp/`](../objects/real_desk_lamp/)), and re-imported the STL URDF back into MuJoCo.

### 6.1 Mechanical Assembly, 15%-Infill Mass Audit & Silicone-Pour Tuning

Computing exact STL volumes $V$ and surface areas $A$ (mean wall thickness $h = 2V/A$) gives slicer-accurate real-world weights for **15% infill PLA** (`2 walls + 15%` on `base_link` and `cone_shade_1`; `3 walls + 15%` on structural servo/tube mounts), real $55\text{ g}$ ST3215-HS servos, a $166.3\text{ g}$ rear 3S LiPo (`battery_1` at $x = -60\text{ mm}$), an active `h30_imu_1` ($10.9\text{ g}$ centered at $(0, 0)$ with `rpy="0 0 0"` verified upright), four twin-tube `stablizer_*` cross-braces, and a **$106\text{ g}$ poured white silicone foot pad** (`silicone_base_1`, $84.5\text{ cm}^3$):

| Rigid Group | Primitive `desk_lamp_st3215` | Real Fusion 360 CAD (`real_desk_lamp`, 15% Infill + Silicone) | Key Mechanical Differences |
| :--- | :---: | :---: | :--- |
| **`base_link` group** | $450.0\text{ g}$ ($x = -18\text{ mm}$) | **$462.4\text{ g}$** ($x \approx -23.9\text{ mm}$) | Open hollow $\varnothing 190\text{ mm}$ bowl ($93.5\text{ g}$) + $25\text{ g}$ ESP32/wires + $105.7\text{ g}$ poured silicone + $166.3\text{ g}$ rear LiPo + $55\text{ g}$ servo + $10.9\text{ g}$ `h30_imu_1` + $6\text{ g}$ mount. Shoulder pivot sits $48.25\text{ mm}$ above floor ($+17.25\text{ mm}$ vs. primitive). |
| **`lower_arm`** | $110.0\text{ g}$ ($250.0\text{ mm}$) | **$95.5\text{ g}$** ($252.1\text{ mm}$) | Real $55\text{ g}$ ST3215-HS + twin $183\text{ mm}$ CF tubes ($8.2\text{ g}$) + 3D-printed mounts + 2× `stablizer` ($7.8\text{ g}$) + hardware. |
| **`upper_arm`** | $105.0\text{ g}$ ($210.0\text{ mm}$) | **$93.7\text{ g}$** ($213.1\text{ mm}$) | Real $55\text{ g}$ ST3215-HS + twin $144\text{ mm}$ CF tubes ($6.4\text{ g}$) + mounts + 2× `stablizer` ($7.8\text{ g}$) + hardware. |
| **`shade_head`** | $70.0\text{ g}$ | **$62.0\text{ g}$** | Hollow $\varnothing 38\to 108 \times 80\text{ mm}$ `cone_shade_1` ($47.4\text{ g}$ at 2w+15%!) + `servo_head_mount_1` & hardware ($14.6\text{ g}$). |
| **Total** | **$735.0\text{ g}$** | **$713.6\text{ g}$** | Within $2.9\%$ of target mass; $y$-axis CoM stackup drift is $\le 2.0\text{ mm}$ (`roll_sin = 0.001`). |

### 6.2 Zero-Shot Transfer vs. Dedicated CAD Training (With Forward Camera Stabilization)

Running `desk_lamp_st3215`'s checkpoint **zero-shot (`0` retraining)** directly on `objects/real_desk_lamp/` with active `imu_body: h30_imu_1` already achieves `100%` survival (`+1.51 m` / 8 s, $+9.4\text{ cm}$ lift, $25.3\%$ airtime, all 3 RMS torques below $0.588\text{ N}\cdot\text{m}$), with only a $3.7\%$ single-frame launch spike on `lower_arm_hinge` caused by the slightly taller shoulder and rearward $166\text{ g}$ battery CoM.

However, inspecting the onboard head camera angle revealed a practical hardware limitation of Phase-4-only gaze shaping: during crouch and landing, the shade dipped to $-56^\circ$ (`-31.0°` full-cycle mean pitch), pointing a head-mounted camera at the desk surface. By widening `shade_hinge`'s upward limit from $-1.50\text{ rad} \to -1.85\text{ rad}$, adding an all-phase forward camera horizon term ($1.20\max(0, \hat{d}_x) - 0.90|\hat{d}_z|$ during Phases 1–3; $2.60\max(0, \hat{d}_x) - 1.40|\hat{d}_z|$ during Phase 4), and training directly on [`objects/real_desk_lamp/`](../objects/real_desk_lamp/), the CAD robot achieves **lower peak torque than the primitive model (`1.36 N·m`, `0.0%` saturation)**, **`0.0%` ST3215-HS envelope violations**, and a **dead-level `-3.2°` mean horizon camera gaze** (**Figure 3** & **Figure 4**):

| Metric ($8\text{ s}$ / $400$ Steps, `--servo st3215-hs`) | Primitive `desk_lamp_st3215` (`735 g`) | Real CAD Zero-Shot (`714 g`, `0` Retrain) | **Real CAD Trained (`714 g`, `h30_imu_1`)** |
| :--- | :---: | :---: | :---: |
| Survival | `10/10 (100%)` | `3/3 (100%)` | **`10/10 (100%)`** |
| Distance ($8\text{ s}$) / Peak Lift | `+1.53 m` / `+9.6 cm` | `+1.51 m` / `+9.4 cm` | **`+1.28 m` / `+9.4 cm`** |
| Peak Torque (worst joint) / Sat % | `1.85 N·m` / `1.8%` | `1.85 N·m` / `3.5%` | **`1.36 N·m` / `0.0%`** |
| RMS Torques `[L, U, S]` (N·m) | `0.512 / 0.445 / 0.105` | `0.560 / 0.431 / 0.130` | **`0.562 / 0.459 / 0.133`** *(all $< 0.588$)* |
| `ENV_MAX` / `ENV_OUT%` | `0.97` / `0.0%` | `1.21` / `3.7%` | **`0.97` / `0.0%`** |
| Mean Camera Pitch / `bulb_fwd_cos` | `-29.0°` / `0.834` | `-21.5°` / `0.903` | **`-3.2°` (`+10.0°` settle) / `0.960`** |
| ST3215-HS Audit | **`OK / OK / OK`** | `OVERLOAD / OK / OK` | **`PASS — OK / OK / OK`** |

![Figure 3: Six-frame steady-state hop cycle of the trained 22-part Fusion 360 CAD desk lamp showing active H30 IMU, rear 3S LiPo, and level forward camera gaze](figures/real_desk_lamp_hop_sequence.png)

*Figure 3. **Trained 1.0 Hz hop cycle on the real 22-part Fusion 360 CAD (`real_desk_lamp`, 0.714 kg, active `h30_imu_1`)**. Across all four phases—including mid-air parabolic apex **(d)** (`+9.4 cm` lift, camera `+0.7°`) and settled recovery **(a, f)** (`gaze = 0.96`)—the cone shade keeps an onboard camera aimed level downrange while `lower_arm_hinge` peaks at just `1.36 N·m` (`0.0%` saturation).*

![Figure 4: 10-seed ST3215-HS torque-speed envelope and waveform audit for trained real_desk_lamp](figures/real_desk_lamp_envelope.png)

*Figure 4. **10-seed Feetech ST3215-HS (12 V) feasibility audit on the trained 22-part Fusion 360 CAD (`real_desk_lamp`)**. Every operating point across all 4,000 steps lies cleanly inside the green DC motor torque–speed triangle (`0.0%` violations, `0.0%` saturation, `OK / OK / OK`), with only $2.71\text{ W}$ combined mean mechanical power (`1.12 W` + `1.34 W` + `0.25 W`).*

### 6.3 Exact Non-Convex STL Self-Collision & Clearance Audit

Because MuJoCo approximates concave STL parts (hollow bowls, cone shades, U-brackets) as convex hulls during training, we performed an exact non-convex STL triangle–triangle intersection and minimum-clearance scan across all 22 CAD meshes over 200 sampled frames of the trained 8 s rollout (excluding fixed-welded sibling parts within the same rigid link):

- **Self-collisions during trained hopping:** **`0` triangle–triangle intersections** across all 22 STL meshes (and `0` MuJoCo cross-group contacts with `self_collision=True`).
- **Minimum non-mating physical clearances:**
  - `servo_base_mount_1` ↔ `tube_servo_mount_1`: **`17.7 mm`**
  - `battery_1` (rear 3S LiPo) ↔ `tube_servo_mount_1` / `carbon_fibre_tube_183`: **`19.7 mm`** / **`48.6 mm`**
  - `h30_imu_1` ↔ `tube_servo_mount_1` / `carbon_fibre_tube_183`: **`23.3 mm`** / **`54.0 mm`**
  - `st3215_hs_2_1` (wrist servo) ↔ `cone_shade_1`: **`23.7 mm`**
  - `carbon_fibre_tube_183` ↔ `carbon_fibre_tube_144` (deepest crouch): **`26.4 mm`**
  - `base_link` ↔ `tube_servo_mount_1` / `cone_shade_1`: **`34.3 mm`** / **`82.2 mm`**
- **Extreme joint-limit safety corners:** Full back crouch `[-1.1, +0.78, -1.85]`, full stretch `[-1.1, -1.25, +0.85]`, and full upward/downward shade limits `[0, 0, -1.85]` / `[0, 0, +0.85]` are all **100% collision-free**. Only the simultaneous extreme forward tuck `[+1.1, +0.78, +0.85]` (never approached by the policy, which stays within `q0 <= +0.65`, `q2 <= -0.07`) folds the shade into the base; clamping `q0 <= +0.80` / `q2 <= +0.20` in MCU firmware guarantees collision-free operation even under manual jogging.

---

## 7. Reproducing From Scratch

Every result in this report reproduces cleanly via the `itwalks` CLI (~5.5 minutes per fresh training run on Apple Silicon CPU):

```bash
# 1. Train the primitive co-designed lamp from scratch (1.5M steps, 16 envs)
uv run itwalks train desk_lamp_st3215

# 2. Export analytic B-Rep CAD reference STEP parts for Fusion 360 / Onshape
uv sync --extra cad
uv run itwalks export-step desk_lamp_st3215 --out objects/desk_lamp_st3215/step

# 3. Train directly on the 22-part Fusion 360 CAD assembly (active h30_imu_1)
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
