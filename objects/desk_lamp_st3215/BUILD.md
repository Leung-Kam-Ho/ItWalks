# Building the Real ST3215-HS Hopping Desk Lamp (`desk_lamp_st3215`)

This guide translates [`model.urdf`](model.urdf) into a **real, 3D-printable, battery-powered hopping Luxo Jr. desk lamp** driven by three **Feetech ST3215-HS (12 V)** serial bus servos (`1.96 N·m` stall, `106 RPM` / `11.10 rad/s` no-load, `0.588 N·m` continuous RMS).

Every mass target, battery offset, and mechanical trade-off below has been checked against real component weights and verified in MuJoCo under `itwalks bench --servo st3215-hs` (`10/10` survival, `0.0%` torque–speed envelope violations, `OK / OK / OK`).

---

## 1. Real-Hardware Weight Audit: Is Every Part Weight Buildable?

[`model.urdf`](model.urdf) is now matched directly to the **100%-buildable `735 g` bolted-hardware build** below (updated from an earlier `680 g` bare-tube draft whose `75 g / 70 g` arms omitted real aluminum horns, printed clamps, fasteners, and cables):

| Link | [`model.urdf`](model.urdf) Target (`735 g`) | Safe Build Window | Practical Hardware Notes |
| :--- | :---: | :---: | :--- |
| **`base_link`** | **`450 g`** (`61.2%`) | `420–500 g` | **Very comfortable.** Fits a 3S 1300–1500 mAh LiPo (`~135 g`), base ST3215-HS (`55 g`), ESP32 bus board (`21 g`), IMU (`6 g`), switch/wires (`22 g`), sturdy `Ø 190–200 mm × ~30 mm` PLA/PETG enclosure (`~150 g`), rubber foot (`~40 g`), and screws (`~16 g`). |
| **`lower_arm`** (`250 mm`) | **`110 g`** | `100–115 g` | Includes bare elbow ST3215-HS (`55 g`), twin `250 mm` carbon tubes (`12–18 g`), aluminum 25T shoulder horn + rear `688ZZ` bearing (`7–9 g`), 3D-printed bottom/top clamps (`22–26 g`), M2.5/M3 screws, and 30 cm bus cable (`4–5 g`). |
| **`upper_arm`** (`210 mm`) | **`105 g`** | `95–110 g` | Includes bare wrist ST3215-HS (`55 g`), twin `210 mm` carbon tubes (`10–15 g`), elbow horn/bearing (`7–9 g`), 3D-printed clamps (`20–24 g`), and 25 cm bus cable (`4 g`). *(Optional: swapping the wrist for a `20 g` 6 V servo like an STS3032 drops this to `~60 g`, at the cost of a second 6 V rail.)* |
| **`shade_head`** | **`70 g`** | `65–80 g` | Thin-wall `1.5–1.8 mm` 3D-printed Pixar cone (`Ø 108 × 80 mm`, `38–44 g`), wrist horn/neck (`~13 g`), and LED bulb/diffuser/wires (`~15 g`). |

### MuJoCo & `st3215-hs` Verification (`10/10` Seeds, 8 s / 400 Steps)

Training directly on the `735 g` [`model.urdf`](model.urdf) converges cleanly to **`OK / OK / OK`** (`0.0%` saturation, `0.0%` envelope violations), with the current launch-then-tuck [`reward.py`](reward.py) policy reaching **`+2.41 m` / `10.9 cm` lift** (`+3.02 m` over 10 s; `+9.08 m` over 30 s):

| Verified Build Spec (`Base` \| `Lower / Upper / Shade`) | Total (`Base%`) | Base CoM X | 8 s Dist | Peak Clr | Airtime | `lower` / `upper` RMS | `ENV_MAX` | `st3215-hs` Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Repo `model.urdf` (current launch-then-tuck policy)** (`450` \| `110 / 105 / 70`) | `735 g` (`61.2%`) | `-18 mm` | **`+2.41 m`** | **`10.9 cm`** | `24.1%` | `0.577 / 0.514 N·m` | `0.96` | **`OK / OK / OK`** |
| **Real-Lean** (`450` \| `100 / 95 / 65`) | `710 g` (`63.4%`) | `-18 mm` | `+1.74 m` | `10.4 cm` | `24.1%` | `0.528 / 0.475 N·m` | `0.94` | **`OK / OK / OK`** |
| **Real-HeavyBase** (`500` \| `105 / 100 / 70`) | `775 g` (`64.5%`) | `-20 mm` | `+1.57 m` | `9.7 cm` | `21.8%` | `0.582 / 0.506 N·m` | `0.90` | **`OK / OK / OK`** |

**Rule of thumb for your build:**
- Target **`450 g` base** (`420–480 g` ideal; `500 g` still passes `OK / OK / OK` with less thermal margin; `600 g` is the absolute continuous thermal cliff at `0.584 / 0.588 N·m`).
- Keep **`lower_arm <= 110 g`**, **`upper_arm <= 105 g`**, and **`shade_head ≈ 65–75 g`** (avoid `> 110 g` on the shade — it overloads `upper_arm_hinge` thermally).

---

## 2. Detailed Mass Budget & Bill of Materials (Recommended `735 g` Build)

### A. `base_link` — Target **`450 g`** (`420–480 g` window)

| Component | Spec / Example Part | Est. Mass | Placement in Base |
| :--- | :--- | :---: | :--- |
| 3S 12 V LiPo battery | 3S 1300–1500 mAh 45C+ (`~72 × 35 × 24 mm`, XT60) | `120–145 g` | **Rearward (`x ≈ -55 mm`)**, transverse along Y |
| Base shoulder servo | 1× Feetech **ST3215-HS** (`45.2 × 24.7 × 35 mm`, 12 V) | `55 g` | Rear stem collar (`x = -28 mm`, shaft on Y-axis) |
| MCU + Servo Bus Driver | Waveshare **Servo Driver with ESP32** (built-in 12 V→5 V buck + Feetech UART bus) | `21 g` | Front half (`x ≈ +20 to +30 mm`) |
| 6-axis IMU | BNO085 or ICM-42688-P I2C/SPI breakout | `5–7 g` | Rigidly bolted near base center (`x ≈ +5 mm`, flat) |
| Power switch + XT60 + wiring | Rocker/toggle switch (10 A+), XT60 pigtail, 16 AWG leads | `20–25 g` | Side/front wall |
| 3D-printed base enclosure | `Ø 190–200 mm × ~30 mm` PLA/PETG shell + internal battery cradle + servo yoke + lid | `140–160 g` | Symmetric (`x = 0 mm`) |
| Non-slip rubber foot | `2–3 mm` soft silicone or neoprene sheet/ring (`μ ≈ 0.9–1.0`) | `30–45 g` | Glued flush to bottom face |
| Fasteners & inserts | M3 brass heat-set inserts, M2.5/M3 screws, battery strap | `15–20 g` | Distributed |
| **Subtotal (`base_link`)** | | **`~430–465 g`** | **Target combined CoM: `x = -18 mm`** |

> **Height note:** [`model.urdf`](model.urdf) draws a `22 mm` tall disc with the servo collar protruding above it. Standard 3S 1300–1500 mAh LiPos are `22–26 mm` thick, so your physical enclosed base will be **`28–32 mm` tall** (or `24–26 mm` with a slim `18–20 mm` flat 3S pack). Keeping the heavy battery flat against the bottom plate keeps `CoM_z` low.

### B. `lower_arm` — Target **`100–110 g`** (`250 mm` pivot-to-pivot)

| Component | Spec / Example Part | Est. Mass | Notes |
| :--- | :--- | :---: | :--- |
| Elbow servo | 1× Feetech **ST3215-HS** (mounted at top of `lower_arm`) | `55 g` | **Keep at the elbow** — see Section 4 |
| Twin carbon tubes | 2× `6 mm OD × 4 mm ID` (1 mm wall) × `250 mm` CF tubes (`~23 g/m`) | `12 g` | `8 mm OD × 6 mm ID` adds `+5.5 g` (`17.5 g` total) |
| Shoulder horn + hardware | 25T aluminum round horn + M3 bolts + rear `688ZZ` idler bearing | `7–9 g` | Dual-sided support prevents bending the servo shaft |
| Bottom & top 3D-printed mounts | PETG/PLA-CF twin-tube shoulder clevis (`~11 g`) + elbow servo cradle (`~13 g`) | `22–26 g` | 3 perimeters, 25–35% gyroid infill |
| Bus cable | 1× `30 cm` 3-wire 22 AWG Feetech daisy-chain cable | `4–5 g` | Zip-tied neatly along one carbon strut |
| **Subtotal (`lower_arm`)** | | **`~100–110 g`** | CoM sits near `z ≈ 165–175 mm` from shoulder |

### C. `upper_arm` — Target **`95–105 g`** (`210 mm` pivot-to-pivot)

| Component | Spec / Example Part | Est. Mass | Notes |
| :--- | :--- | :---: | :--- |
| Wrist servo | 1× Feetech **ST3215-HS** (mounted at tip of `upper_arm`) | `55 g` | Same 12 V bus as shoulder & elbow |
| Twin carbon tubes | 2× `6 mm OD × 4 mm ID` × `210 mm` CF tubes (`~23 g/m`) | `10 g` | `8 mm OD` adds `+4.7 g` (`14.7 g` total) |
| Elbow horn + hardware | 25T aluminum horn + M3 bolts + rear idler stub/bearing | `7–9 g` | Dual-sided yoke recommended |
| Elbow & wrist 3D-printed mounts | Elbow tube clevis (`~10 g`) + wrist servo cradle (`~12 g`) | `20–24 g` | Keep wrist mount compact to minimize distal lever arm |
| Bus cable | 1× `25 cm` 3-wire 22 AWG Feetech cable | `4 g` | Leave a small stress-relief loop at the elbow |
| **Subtotal (`upper_arm`)** | | **`~96–105 g`** | CoM sits near `x ≈ 135–145 mm` from elbow |

### D. `shade_head` — Target **`65–70 g`** (`65–85 g` window)

| Component | Spec / Example Part | Est. Mass | Notes |
| :--- | :--- | :---: | :--- |
| Pixar cone shade | 3D-printed hollow tapered cone (`Ø 36 mm` top → `Ø 108 mm` skirt, `80 mm` tall, `1.5 mm` wall PLA) | `38–44 g` | Print thin (3 perimeters, 0% infill) |
| Neck stem + wrist horn | 25T aluminum/printed horn + angled `-25.8°` (`-0.45 rad`) neck bracket + screws | `12–14 g` | Tilts bulb optical axis forward-down |
| Warm LED bulb / diffuser | Lightweight `Ø 45 mm` ping-pong ball / printed diffuser + 5 V/12 V LED + thin wires | `12–15 g` | Optional: ESP32-CAM (`~10 g`) fits right inside |
| **Subtotal (`shade_head`)** | | **`~65–73 g`** | CoM `≈ (+38 mm, 0, -12 mm)` from wrist |

**Total Real Lamp Weight:** `450 + 110 + 105 + 70` = **`735 g`** (`61.2%` base mass ratio).

---

## 3. Exact Base Layout & Battery Placement (`-18 mm` Rear CoM)

**Rearward battery placement is the single biggest factor** that lets ST3215-HS servos hop a `450–500 g` base cleanly without overloading `lower_arm_hinge`.

Because the forward `upper_arm` (`210 mm`) and `shade_head` pull the upper-body CoM forward (`+X`), shifting the **`base_link` CoM to `x = -18 mm`** brings the **whole-lamp standing CoM** to `x ≈ 0 mm` (dead center of the circular base).

### Top-Down Base Layout (`Ø 190–200 mm`, `+X` = Hop Direction)

```text
                      -X (REAR)                     +X (FRONT / HOP DIRECTION)
                      -95 mm            0 mm                    +95 mm
                        |                |                         |
                    .-'~~~~~~~~~~~~~~~~~~+~~~~~~~~~~~~~~~~~~'-.
                 .-'    +--------+       |                     '-.
               .'       | 3S LiPo|  [===]|    +-------------+     '.
              /         | 72x35mm|  ST32 |    | Waveshare   |       \
             |          | center |  15-HS|    | ESP32 Servo |        |
   -Y <--    |          | x=-55mm| x=-28 | o  | Driver      |        |  --> +Y
             |          | (~135g)| (~65g)|IMU | x=+25mm     |        |
              \         |        |  [===]|    +-------------+       /
               '.       +--------+       |   [Switch / XT60]      .'
                 '-.                     |                     .-'
                    '-.__________________+__________________.-'
```

### Moment-Balance Calculation (Why the Battery Goes at `x ≈ -55 mm`)

To put the **entire `450 g` base's CoM** at `x = -18 mm` (`target moment = 450 g × -18 mm = -8,100 g·mm`):

| Base Subsystem | Mass | Center X | Moment (`m · x`) |
| :--- | :---: | :---: | :---: |
| Symmetric enclosure + rubber foot | `195 g` | `0 mm` | `0 g·mm` |
| Shoulder ST3215-HS + collar bracket | `65 g` | `-28 mm` | `-1,820 g·mm` |
| ESP32 driver + IMU + switch/XT60 | `55 g` | `+20 mm` | `+1,100 g·mm` |
| **3S LiPo battery pack** | **`135 g`** | **`-55 mm`** | **`-7,425 g·mm`** |
| **Total `base_link`** | **`450 g`** | **`-18.1 mm`** | **`-8,145 g·mm`** |

- **Physical fit check:** At `x = -55 mm`, a `72 × 35 mm` battery mounted transversely spans `x ∈ [-72.5, -37.5] mm`. Inside a `Ø 190 mm` (`r = 95 mm`) circle, the chord width at `x = -72.5 mm` is `122.8 mm`, leaving **`~25 mm` of clearance on each side** for walls and wires.
- **If your battery is heavier (e.g., `165 g` 3× 18650 or 2000 mAh LiPo):** Move it slightly closer to center (`x ≈ -45 mm`) so the total base CoM stays near `-18` to `-22 mm`.
- **10-Second Workbench Balance Check (No CAD Required):**
  1. Assemble the full lamp and set the servos to the alert stand pose `Q_STAND = [-0.04, -0.14, -0.98] rad` (`[-2.3°, -8.0°, -56.2°]`).
  2. Rest the bottom of the base on a pencil/dowel oriented along the Y-axis right through the geometric center (`x = 0 mm`).
  3. Slide the battery forward or backward inside its tray until the lamp balances **neutral (`0 ± 3 mm`)** on the center dowel, then lock the battery tray in place.

---

## 4. Key Mechanical Design Rules (Learned from Sim & Servo Audits)

1. **Keep the elbow ST3215-HS at the elbow (direct-drive) — do NOT belt-drive it from the base.**
   Moving the `55 g` elbow servo off `lower_arm` into the base *worsened* `lower_arm_hinge` / `upper_arm_hinge` thermal RMS (`0.681 N·m` vs. `0.532 N·m`). Because `lower_arm` tilts backward `-0.20 rad` (`-11.5°`), the elbow servo sits behind the shoulder axis and acts as a free static gravity counterbalance for the forward upper arm and shade.
2. **Use dual-sided joint yokes (rear idler shaft + bearing).**
   Feetech ST3215-HS servos include a rear dummy output shaft specifically for U-brackets. Support **both sides** of the shoulder and elbow joints (front 25T aluminum horn + rear `688ZZ`/printed bushing) so 1 Hz landing impacts do not put cantilever bending loads on the servo gearbox spline.
3. **Print physical mechanical hard stops matching the URDF limits.**
   - `lower_arm_hinge`: `[-1.10, +1.10] rad` (`±63°`)
   - `upper_arm_hinge`: `[-1.25, +0.78] rad` (`-72°` up to `+45°` down — prevents the shade from stabbing into the floor)
   - `shade_hinge`: `[-1.50, +0.85] rad` (`-86°` up to `+49°` down)
4. **Match the neutral Z-stance geometry (`q = [0, 0, 0]`):**
   - `lower_arm_hinge` pivot at `x = -28 mm, z = 20 mm` above base center, angled **`-0.20 rad` (`-11.5°`) backward** from vertical at `q = 0`.
   - `upper_arm_hinge` pivot `250 mm` along `lower_arm`, angled **`+0.20 rad` (`+11.5°`)** so `upper_arm` points **dead horizontal (`+X`)** at `q = [0, 0, 0]`.
   - `shade_hinge` pivot `210 mm` along `upper_arm`; cone shade optical axis angled **`-0.45 rad` (`-25.8°`)** forward-down from `-Z` at `q = 0`.
5. **High-friction foot pad is mandatory (`μ ≈ 0.95`).**
   Bare PLA (`μ ≈ 0.25–0.35`) will slip backward on launch instead of converting horizontal shear into forward hops. Glue a `2–3 mm` sheet of soft silicone, EPDM rubber, or mouse-pad neoprene cleanly to the bottom of `base_link`.

---

## 5. Electronics, Wiring & Policy Deployment (`50 Hz`, `obs_mode: imu`)

### Wiring Topology
```text
[3S 12V LiPo (11.1–12.6 V)]
   └── XT60 + 10A Main Switch ──► [Waveshare ESP32 Servo Driver]
                                     ├── 12V TTL Bus (1 Mbps):
                                     │     ID 1 (lower_arm_hinge)
                                     │     └──► ID 2 (upper_arm_hinge)
                                     │           └──► ID 3 (shade_hinge)
                                     └── I2C (3.3V, 400 kHz):
                                           [BNO085 / ICM-42688-P IMU] (bolted flat in base_link)
```

- **Single voltage rail:** Using 3× ST3215-HS (12 V) lets all three servos share one daisy-chained 3-wire cable straight from the 3S LiPo — no secondary 6 V BEC required.
- **IMU frame alignment:** Mount the IMU rigidly to `base_link` with **`+X` forward, `+Y` left, `+Z` up** (matching MuJoCo's right-handed frame), and verify that resting projected gravity reads `[0, 0, -1]` (or match the exact sign convention in `src/itwalks/scene_builder.py`) before enabling torque.
- **Bus read/write latency:** At `1 Mbps`, reading position + velocity from 3 ST3215-HS servos via `SYNC_READ` + sending `SYNC_WRITE` goal positions takes `< 2 ms`, comfortably inside the **`20 ms` (`50 Hz`)** policy control period.

### Exporting the Trained Policy to ESP32 (Zero-Dependency C99)

Export the trained checkpoint directly to a standalone C99 header (or Python) and check numerical parity:

```bash
uv run itwalks export desk_lamp_st3215 --format c99 --out exports/desk_lamp_st3215
```

### Before Your First Real Hop (Sim-to-Real Checklist)
1. **Weigh your finished physical links** (`base_link`, `lower_arm`, `upper_arm`, `shade_head`) on a kitchen scale, update the exact masses in [`model.urdf`](model.urdf) (e.g., `0.450 / 0.110 / 0.105 / 0.070`), and enable `domain_randomization` in [`object.yaml`](object.yaml) (mass ±10%, friction ±20%, 1-step action delay, IMU noise) for a quick `--resume` robustness pass before flashing.
2. **Verify joint sign conventions on a test stand** (base clamped or suspended in the air):
   - Positive `lower_arm_hinge` (`+q0`) pitches the lower arm **forward (`+X`)**.
   - Positive `upper_arm_hinge` (`+q1`) pitches the upper arm **downward (`-Z`)**; negative (`-q1`) lifts it **skyward (`+Z`)**.
   - Negative `shade_hinge` (`-q2`) tilts the bulb **upward** to look straight forward (`Q_STAND ≈ -0.98 rad`).
3. **Tune Feetech PID registers conservatively first:** Start with lower servo `P` compliance and ramp up until step response matches `kp = 10.0 / 9.5 / 4.8 N·m/rad` without oscillation, and keep a kill-switch handy during the first ground hops on a rubber desk mat.
