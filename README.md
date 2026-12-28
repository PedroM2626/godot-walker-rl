# Godot Walker — Unity ML-Agents Transfer (Jolt 200 Hz + 3×3 Implicit PD)

Clean transfer of the official **Walker** agent from
[Unity-Technologies/ml-agents](https://github.com/Unity-Technologies/ml-agents)
to **Godot 4.5.2 Mono (C#)**, running the official pretrained `models/Walker.onnx`
natively via **Microsoft.ML.OnnxRuntime**.

> **Scientific rigor note:** This implementation faithfully reproduces the
> observation contract (**243**), action contract (**39**), physical hierarchy
> (16 rigid bodies / 15 joints), masses, colliders, `OrientationCube`,
> `GroundContact`, `DecisionPeriod = 5` (scaled to `20` at `200 Hz`), and the
> original Unity ONNX model. The empirical results below honestly document both
> the *sim-to-sim gap* between Unity PhysX's implicit `ConfigurableJoint.slerpDrive`
> and Godot Physics 3D / Jolt Physics, and the subsequent controlled RL experiments
> (Residual PPO, training from scratch, and BC distillation with Critic warmup).

---

## 1. Why the Legacy Project (`walker/`) Was Not a Faithful Transfer

Direct comparison between the legacy GDScript pipeline (preserved in the git
history of `main`) and the official source/prefab extracted from
`Unity-Technologies/ml-agents`:

| Property | Legacy pipeline (`walker/`) | Official Unity ML-Agents (this implementation) |
|---|---|---|
| ONNX Model | Locally exported (`pytorch 2.4.1`, `opset 17`) | Official `Walker.onnx` (`pytorch 1.8`, `opset 9`) |
| Input Tensor | `obs [0, 226]` + `state_ins [0, 1]` | `obs_0 [0, 243]` |
| Output Tensor | `output [0, 66]` + `state_outs [0, 1]` | `deterministic_continuous_actions [0, 39]` |
| Action Space | 48 raw torques + 16 springs + 2 movement | **26 `SetJointTargetRotation` + 13 `SetJointStrength`** |
| Observation Frame | Fixed root + manual scaling (`OBS_TARGET_SCALE=20`, clamp ±10) | Stabilized **`OrientationCubeController`** |
| Ground Contact | Binary / crawler calibration (`B3`) | Exact per-part flags from `WalkerRagdoll.prefab` |
| Physical Scale | ~3× larger (visual mesh scale copied) | True prefab scale (~2 m tall, total mass **104 kg**) |
| Runtime Pipeline | GDScript + Python/SB3/`godot-rl` | **Native C# + `Microsoft.ML.OnnxRuntime` (zero Python)** |

---

## 2. Mathematical Coordinate Conversion: Unity (LH) ↔ Godot (RH)

Unity uses a **left-handed** coordinate system (Y-up, +Z forward), while Godot
uses a **right-handed** coordinate system (Y-up, −Z forward). The Z-axis reflection
is given by the involutive matrix $S = \mathrm{diag}(1, 1, -1)$ ($S^2 = I$, $\det(S) = -1$):

- **Positions, directions, and linear velocities** (polar vectors):
  $$v_U = S\,v_G = (v_G.x,\ v_G.y,\ -v_G.z)$$
- **Angular velocities and torques** (pseudovectors):
  $$\omega_U = \det(S)\,S\,\omega_G = (-\omega_G.x,\ -\omega_G.y,\ \omega_G.z)$$
- **Quaternions** (rotation axis is a pseudovector):
  $$q_U = (-q_G.x,\ -q_G.y,\ q_G.z,\ q_G.w)$$
- **Unity Euler angles (`Quaternion.Euler`)**: **Z → X → Y** order:
  $$q = q_Y \cdot q_X \cdot q_Z$$

Implemented in [Scripts/UnityConversion.cs](Scripts/UnityConversion.cs) and
algebraically verified across 25 random rotations in
[Tests/verify_unity_onnx.py](Tests/verify_unity_onnx.py).

---

## 3. Exact `Walker.onnx` Contract

### Observations: **243** floats (`obs_0`)

1. **Global header (18 values)**:
   - `Vector3.Distance(velGoal, avgVel)` (1)
   - `cube.InverseTransformDirection(avgVel)` (3)
   - `cube.InverseTransformDirection(velGoal)` (3)
   - `Quaternion.FromToRotation(hips.forward, cubeForward)` (4)
   - `Quaternion.FromToRotation(head.forward, cubeForward)` (4)
   - `cube.InverseTransformPoint(target.position)` (3)
2. **Per body part — 16 parts in exact Unity order (160 values)**:
   `hips, chest, spine, head, thighL, shinL, footL, thighR, shinR, footR, upper_arm_L, lower_arm_L, hand_L, upper_arm_R, lower_arm_R, hand_R`
   - `touchingGround` (1)
   - `cube.InverseTransformDirection(rb.velocity)` (3)
   - `cube.InverseTransformDirection(rb.angularVelocity)` (3)
   - `cube.InverseTransformDirection(rb.position - hips.position)` (3)
3. **13 actuated joints only — excluding `hips`, `hand_L`, `hand_R` (65 values)**:
   - `localRotation` quaternion (4)
   - `currentStrength / maxJointForceLimit` (1)

Total: $18 + 160 + 65 = 243$.

### Actions: **39** continuous floats (`deterministic_continuous_actions`)

- **Indices 0–25 (26 values)** — `SetJointTargetRotation(x, y, z)`:
  `chest(3)`, `spine(3)`, `thighL(2)`, `thighR(2)`, `shinL(1)`, `shinR(1)`,
  `footR(3)`, `footL(3)`, `upper_arm_L(2)`, `upper_arm_R(2)`, `lower_arm_L(1)`,
  `lower_arm_R(1)`, `head(2)`.
  *(Note: `footR` precedes `footL`, matching `WalkerAgent.cs` exactly.)*
- **Indices 26–38 (13 values)** — `SetJointStrength(s)`:
  `chest`, `spine`, `head`, `thighL`, `shinL`, `footL`, `thighR`, `shinR`,
  `footR`, `upper_arm_L`, `lower_arm_L`, `upper_arm_R`, `lower_arm_R`.

---

## 4. Physical Specification Extracted from `WalkerRagdoll.prefab`

Global parameters: `maxJointSpring = 40000`, `jointDampen = 5000`,
`maxJointForceLimit = 20000`, `DecisionPeriod = 5` (at 50 Hz; `20` at 200 Hz),
`MaxStep = 5000`, `m_TargetWalkingSpeed = 10`.

| Part | Parent | Mass (kg) | Collider | X Limits [low, high] | Y (±) | Z (±) | `doneOnGround` |
|---|---|---:|---|---|---:|---:|---|
| `hips` | *(root)* | 15.0 | capsule r=0.10 h=0.42 (X) | — | — | — | `true` |
| `spine` | `hips` | 10.0 | capsule r=0.08 h=0.36 (X) | [-20, 20] | 20 | 15 | `true` |
| `chest` | `spine` | 8.0 | capsule r=0.13 h=0.45 (X) | [-20, 20] | 20 | 15 | `true` |
| `head` | `chest` | 6.0 | sphere r=0.22 | [-30, 10] | 20 | 0 | `true` |
| `thighL` | `hips` | 14.0 | capsule r=0.09 h=0.30 (Y) | [-90, 60] | 40 | 0 | `true` |
| `shinL` | `thighL` | 7.0 | capsule r=0.06 h=0.32 (Y) | [0, 120] | 0 | 0 | `false` |
| `footL` | `shinL` | 5.0 | box (0.128, 0.043, 0.230) | [-20, 20] | 20 | 20 | `false` |
| `thighR` | `hips` | 14.0 | capsule r=0.09 h=0.30 (Y) | [-90, 60] | 40 | 0 | `true` |
| `shinR` | `thighR` | 7.0 | capsule r=0.06 h=0.32 (Y) | [0, 120] | 0 | 0 | `false` |
| `footR` | `shinR` | 5.0 | box (0.128, 0.043, 0.230) | [-20, 20] | 20 | 20 | `false` |
| `upper_arm_L` | `chest` | 4.0 | capsule r=0.08 h=0.33 (X) | [-60, 120] | 100 | 0 | `true` |
| `lower_arm_L` | `upper_arm_L` | 3.0 | capsule r=0.08 h=0.30 (X) | [0, 160] | 0 | 0 | `true` |
| `hand_L` | `lower_arm_L` | 2.0 | sphere r=0.08 | [0, 0] | 0 | 0 | `true` |
| `upper_arm_R` | `chest` | 4.0 | capsule r=0.08 h=0.33 (X) | [-60, 120] | 100 | 0 | `true` |
| `lower_arm_R` | `upper_arm_R` | 3.0 | capsule r=0.08 h=0.30 (X) | [0, 160] | 0 | 0 | `true` |
| `hand_R` | `lower_arm_R` | 2.0 | sphere r=0.08 | [0, 0] | 0 | 0 | `true` |

---

## 5. Zero-Training Results (Godot 4.5.2 Mono Headless)

### Root Cause: Why the Ragdoll Initially "Broke Apart"
Computing the principal moment of inertia $I$ from `WalkerRagdoll.prefab` revealed
the physical instability:

- `hand_L` / `hand_R`: $I = 0.00512\ \mathrm{kg\cdot m^2}$
- `footL` / `footR`: $I_z = 0.00758\ \mathrm{kg\cdot m^2}$, $I_x = 0.02282\ \mathrm{kg\cdot m^2}$
- `lower_arm_L` / `lower_arm_R`: $I_{\text{long}} = 0.00960\ \mathrm{kg\cdot m^2}$
- `shinL` / `shinR`: $I_{\text{long}} = 0.01260\ \mathrm{kg\cdot m^2}$

With explicit `ApplyTorque` at `50 Hz` ($\Delta t = 0.02\ \mathrm{s}$) and $k_d = 20$,
the explicit-Euler stability ratio $\frac{k_d \Delta t}{I}$ reached **52.8** on the
feet, **41.7** on the forearms, and **31.7** on the shins (stability limit is **2.0**).
Any ratio above 2 violently reverses angular velocity every tick, causing limbs to
oscillate and joints to tear apart.

### Fix Applied (Zero Training)
1. **Native `Jolt Physics`** enabled in `project.godot`.
2. **`200 Hz` substepping** ($\Delta t = 0.005\ \mathrm{s}$), with `DecisionPeriod = 20`
   (preserving Unity's exact `10 Hz` decision rate: `50 Hz / 5 = 200 Hz / 20`).
3. **3×3 Backward-Euler Implicit PD Angular Impulse Solver** in
   [Scripts/UnityJointDrive.cs](Scripts/UnityJointDrive.cs), querying each body's
   exact world-space inverse inertia tensor via
   `PhysicsServer3D.BodyGetDirectState(rid).InverseInertiaTensor`:
   $$(I + \Delta t(k_d + k_p \Delta t) M)\,J = \Delta t(k_p \theta_{\text{err}} - k_d \omega_{\text{rel}})$$
   where $M = I_{\text{child}}^{-1} + I_{\text{parent}}^{-1}$. This runs **Unity's
   native gains (`kp = 40000`, `kd = 5000`, `Fmax = 20000`) with zero explosion**.
4. **Anatomical angular limit enforcement** inside each joint frame, preventing
   knees and elbows from hyperextending backwards.

### Real Measured Comparison (Zero Training)

| Solver | Physics | `kp` / `kd` / `Fmax` | Limits | Mean ep. | Best ep. | Mean hip Y | `last_obs_abs_max` | `NaN/Inf` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Explicit Euler (`ApplyTorque`) | Godot Physics 50 Hz | 320 / 20 / 400 | no | 0.48 s | 0.62 s | 0.647 m | 12.00 | 0 |
| Explicit Euler (`ApplyTorque`) | Godot Physics 50 Hz | 4000 / 200 / 4000 | no | 0.14 s *(exploded)* | 0.38 s | 0.622 m | **2244.07** | 0 |
| **3×3 Implicit PD** | **Jolt 200 Hz** | **40000 / 5000 / 20000 (1:1)** | **yes** | **0.77 s** (153.85 steps) | **0.86 s** (172 steps) | **0.743 m** | **43.78** | **0** |
| 3×3 Implicit PD (A/B) | Jolt 200 Hz | 40000 / 5000 / 20000 (1:1) | no | 0.71 s (142.86 steps) | 0.79 s (158 steps) | 0.740 m | 12.02 | 0 |
| **3×3 Implicit PD (0.5×)** | **Jolt 200 Hz** | **20000 / 2500 / 10000** | **yes** | **0.77 s** (153.85 steps) | **0.94 s** (187 steps) | **0.746 m** | 46.27 | **0** |

### Audit Summary
All 15 joint axes/signs (Z-X-Y Euler order), Jolt's `InverseInertiaTensor` (matching
analytical values to 4 decimal places), and rest-pose observations were audited with
**zero sign bugs found**. Even with native gains stabilized (`NaN/Inf = 0`, +60% mean
duration), zero-shot `Walker.onnx` still falls after ~0.8–0.9 s due to residual contact
and solver differences between **Unity PhysX** and **Jolt Physics**.

---

## 6. Residual PPO Fine-Tuning (Over Frozen `Walker.onnx`)

Implemented in [Training/train_residual_ppo.py](Training/train_residual_ppo.py) using
**Residual RL**:

$$a_{\text{final}} = \mathrm{clip}\!\left(a_{\text{unity}}(s) + \alpha \cdot \pi_{\theta}(s),\ -1,\ 1\right)$$

- The final actor layer (`243 → 128 → 128 → 39`, `Tanh`) is **zero-initialized**,
  strictly preserving the official `Walker.onnx` policy at step 0.
- `RunningMeanStd` observation normalization is **baked into the exported ONNX graph**
  (`models/residual_delta.onnx`, 209.4 KB) for standalone C# inference in Godot
  **with zero Python runtime dependency**.
- **Key engine discovery:** In Godot 4.5.2, `Engine.TimeScale > 1.0` also scales Jolt
  Physics' internal step (causing falls in `0.20 s` at `time_scale=4.0`). All training
  runs used exact **`time_scale = 1.0`**: `8` workers for the initial `25.6k` pilot,
  and **`20` parallel headless workers** on CUDA from `25.6k → 3.5M`.
- Residual scale $\alpha$ progressed from **`0.50` (Stage 1)** → **`0.85` (Stage 2)**
  → **`1.00` (Stages 3 and 4)**, the current default in
  [Scripts/UnityWalkerAgent.cs](Scripts/UnityWalkerAgent.cs).

### Progression (Standalone Deterministic Godot 4.5.2 Mono, Zero Python)

| Checkpoint | $\alpha$ | `mean_ep_len` | `best_ep_len` | `mean_hip_height` | `max_displacement` | `mean_speed` | `mean_ep_reward` | `NaN/Inf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0k** (pure `Walker.onnx`) | — | 0.80 s (160 steps) | 0.94 s (188) | 0.751 m | 0.40 m | 0.75 m/s | −0.71 | 0 |
| **25.6k** (Stage 1) | 0.50 | 0.91 s (182 steps) | 1.02 s (204) | 0.744 m | 0.44 m | 0.70 m/s | +0.15 | 0 |
| **500k** (Stage 1) | 0.50 | 1.25 s (250 steps) | 1.67 s (333) | 0.730 m | 0.51 m | 0.48 m/s | −0.37 | 0 |
| **1.0M** (Stage 2) | 0.85 | 1.58 s (316 steps) | 1.87 s (373) | 0.755 m | 1.08 m | 0.69 m/s | +3.78 | 0 |
| **2.0M** (Stage 3) | 1.00 | 2.50 s (500 steps) | 2.62 s (523) | 0.771 m | 2.07 m | 0.97 m/s | +11.81 | 0 |
| **3.5M** (Stage 4) | **1.00** | **2.94 s (588 steps)** | **3.04 s (608)** | **0.775 m** | **2.62 m** | **0.98 m/s** | **+14.41** | **0** |

From `0k → 3.5M`, maximum displacement grew **+555% (`0.40 m → 2.62 m`, 6.6× farther)**,
mean duration grew **+268% (`0.80 s → 2.94 s`, best `3.04 s`)**, and hip height rose
to **`0.775 m`** at **`0.98 m/s`** (~3.5 km/h). Full curve:
[Training/training_log.csv](Training/training_log.csv).

> **Scientific observation:** At `3.5M`, the residual policy's `out_range` reached
> **`[-0.957, 0.999]`** (saturated near `±1.0`), motivating the controlled ablation
> in Section 7.

To continue training from the saved checkpoint:

```powershell
python -u Training/train_residual_ppo.py `
  --workers 20 --steps-per-worker 256 --total-steps 5000000 --time-scale 1.0 `
  --residual-scale 1.0 --lr 8e-5 --epochs 4 --ent-coef 0.0001 --act-l2 0.0002 `
  --resume Training/best_residual.pt
```

---

## 7. Controlled Ablation (Fully Paired + Critic Warmup)

Executed with [Training/train_ablation.py](Training/train_ablation.py) and
[Training/train_residual_ppo.py](Training/train_residual_ppo.py) in the **exact same
environment** (`Jolt Physics 200 Hz`, 3×3 implicit PD, `243` obs, `39` actions, `20`
parallel workers). Every evaluation below is deterministic and standalone in Godot
4.5.2 Mono (**zero Python**, `10,000` physics ticks / `50 s` simulated,
`target_touches = 0` and `NaN/Inf = 0` in all cases).

| Arm / Model | Anchoring | PPO Steps | Config | `mean_ep_len` | `best_ep_len` | `mean_hip_height` | `max_displacement` | `mean_speed` | `mean_ep_reward` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **0. Pure Unity** (`Walker.onnx`) | Frozen Unity | 0 | — | 0.80 s | 0.94 s | 0.751 m | 0.40 m | 0.75 m/s | −0.71 |
| **A1'. Paired Residual** (`residual_paired_500k.onnx`) | Unity + residual | 500k | `α=1.0`, Stage 2, `seed=42` | 1.14 s | 1.21 s | **0.734 m** | 0.63 m | 0.84 m/s | +4.17 |
| **B. Paired Scratch** (`scratch_policy.onnx`) | **Free network** | 500k | free, Stage 2, `seed=42` | **1.52 s** | **1.70 s** | `0.589 m` | **1.30 m** | **0.92 m/s** | **+5.99** |
| **A2. Long Residual** (`residual_delta.onnx`) | Unity + residual | 3.5M | `α=1.0`, 4 stages | **2.94 s** | **3.04 s** | **0.775 m** | **2.62 m** | **0.98 m/s** | **+14.41** |
| **C0. BC Only** (`free_distilled_bc.onnx`) | **Free network** | 0 | 12k BC from `A2` | 2.38 s | 2.85 s | 0.777 m | 2.19 m | 0.80 m/s | +5.99 |
| **C1. BC + Cold PPO** (`free_distilled_policy.onnx`) | **Free network** | 500k | no warmup, moving RMS | 1.32 s | 1.59 s | 0.723 m | 0.97 m | 0.57 m/s | −0.36 |
| **C2. BC + Warmup + PPO** (`free_distilled_warm_policy.onnx`) | **Free network** | 500k | **Critic warmup (12 upd) + frozen RMS** | **2.63 s** | **2.87 s** | **0.779 m** | **2.33 m** | **0.95 m/s** | **+12.47** |

### Four Verified Conclusions (No Confounders)
1. **Strictly paired `500k` comparison (`A1'` vs. `B`, identical shaping/hyperparams/seed):**
   `B` (from scratch) achieved longer duration and distance (`1.52 s / 1.30 m` vs.
   `1.14 s / 0.63 m`), **but learned a crouched gait** (`0.589 m` — **14.5 cm lower**
   than `A1'` at `0.734 m`). Thus, the new physics (**Jolt 200 Hz + 3×3 implicit PD**)
   enables learning from scratch, while the Unity policy preserves **upright human posture**.
2. **Double bug found in `C1` and fixed in `C2`:** In `C1`, both a cold Critic **and**
   `RunningMeanStd` updating during rollouts (*covariate shift*) degraded the BC policy
   even with the Actor frozen (`1.24 s → 0.91 s` with `kl = 0.0000`). Freezing
   `RunningMeanStd` + 12 Critic-warmup updates + `log_std = -1.8` in `C2` **doubled**
   duration (`1.32 s → 2.63 s`), increased distance **2.4×** (`0.97 m → 2.33 m`), and
   achieved the **tallest upright posture of all models (`0.779 m`)** in a **single free
   network** (no `Walker.onnx` at runtime).
3. **Current best overall model:** `A2` (`3.5M` residual) leads in duration (`2.94 s`,
   best `3.04 s`) and displacement (`2.62 m`), closely followed by `C2` (`2.63 s`, best
   `2.87 s`, `2.33 m`, `0.779 m` — with only `500k` free PPO steps).
4. **Honest limitation:** No model has yet walked the full `12 m` to touch the target
   (`target_touches = 0` across all evaluations).

Training logs:
- [Training/training_log.csv](Training/training_log.csv) (Arm A2)
- [Training/ablation_a1_paired_log.csv](Training/ablation_a1_paired_log.csv) (Paired Arm A1')
- [Training/ablation_scratch_log.csv](Training/ablation_scratch_log.csv) (Arm B from scratch)
- [Training/ablation_distilled_log.csv](Training/ablation_distilled_log.csv) (Arm C1 cold)
- [Training/ablation_c2_warm_log.csv](Training/ablation_c2_warm_log.csv) (Arm C2 with warmup)

---

## 8. How to Build, Run, and Verify

```powershell
# 1. Optional Python dependencies (only for training & verification)
pip install -r Training/requirements.txt

# 2. Build the C# project (restores Microsoft.ML.OnnxRuntime 1.19.2)
dotnet build "GodotWalkerUnityTransfer.csproj"

# 3. Open in Godot 4.5.2 Mono — Best model (A2: Unity + Residual 3.5M)
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "."

# 3b. Compare against pure Unity, paired A1', B (scratch), or C2 (distilled free + warmup)
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --no-residual
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --residual-onnx "res://models/residual_paired_500k.onnx"
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --policy-onnx "res://models/scratch_policy.onnx"
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --policy-onnx "res://models/free_distilled_warm_policy.onnx"

# 4. Run headless diagnostic
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64_console.exe" `
  --headless --path "." -- --diagnostic --steps 10000

# 5. Verify ONNX contract and Unity <-> Godot reflection math
python Tests/verify_unity_onnx.py
```

*(Training scripts accept `--godot <path>` or the `GODOT_EXE` environment variable.)*
