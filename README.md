# Godot Walker — Transferência Limpa da Unity ML-Agents (Zero-Training)

Transferência limpa, **sem treinamento**, do agente oficial **Walker** do
[Unity-Technologies/ml-agents](https://github.com/Unity-Technologies/ml-agents)
para o **Godot 4.5.2 Mono (C#)** executando o arquivo oficial pré-treinado
`models/Walker.onnx` nativamente via **Microsoft.ML.OnnxRuntime**.

> **Nota de rigor científico:** esta implementação reproduz fielmente o contrato
> de observação (**243**), ação (**39**), hierarquia física (16 corpos / 15 juntas),
> massas, colisores, `OrientationCube`, `GroundContact`, `DecisionPeriod = 5` e o
> modelo ONNX original da Unity. Os resultados empíricos abaixo também documentam
> honestamente a lacuna física (*sim-to-sim gap*) entre o solver implícito
> `ConfigurableJoint.slerpDrive` do **Unity PhysX** e o torque explícito do
> **Godot Physics 3D**.

---

## 1. Por que o projeto anterior (`godot-walker/`) não era uma transferência fiel

Comparação direta entre o projeto anterior em `../godot-walker/` e o código/prefab
oficial extraído de `Unity-Technologies/ml-agents`:

| Propriedade | Projeto anterior (`godot-walker/`) | Unity ML-Agents oficial (este projeto) |
|---|---|---|
| Modelo ONNX | Exportado localmente (`pytorch 2.4.1`, `opset 17`) | Oficial `Walker.onnx` (`pytorch 1.8`, `opset 9`) |
| Input Tensor | `obs [0, 226]` + `state_ins [0, 1]` | `obs_0 [0, 243]` |
| Output Tensor | `output [0, 66]` + `state_outs [0, 1]` | `deterministic_continuous_actions [0, 39]` |
| Espaço de Ação | 48 torques brutos + 16 springs + 2 movimento | **26 `SetJointTargetRotation` + 13 `SetJointStrength`** |
| Referencial de Obs | Raiz fixa + escala manual (`OBS_TARGET_SCALE=20`, clamp ±10) | **`OrientationCubeController`** estabilizado |
| Ground Contact | Binário / calibrado para crawler (`B3`) | Flags exatas por parte do `WalkerRagdoll.prefab` |
| Escala Física | ~3× maior (escala visual copiada do mesh) | Física real (~2 m de altura, massa total **104 kg**) |
| Pipeline Runtime | GDScript + Python/SB3/`godot-rl` | **C# nativo + `Microsoft.ML.OnnxRuntime` (zero Python)** |

---

## 2. Conversão Matemática Unity (LH) ↔ Godot (RH)

A Unity utiliza um sistema **canhoto** (*left-handed*, Y-up, +Z para frente) e o Godot
utiliza um sistema **destro** (*right-handed*, Y-up, −Z para frente). A reflexão no
eixo Z é dada pela matriz involutiva $S = \mathrm{diag}(1, 1, -1)$ ($S^2 = I$, $\det(S) = -1$):

- **Posições, direções e velocidades lineares** (vetores polares):
  $$v_U = S\,v_G = (v_G.x,\ v_G.y,\ -v_G.z)$$
- **Velocidades angulares e torques** (pseudovetores):
  $$\omega_U = \det(S)\,S\,\omega_G = (-\omega_G.x,\ -\omega_G.y,\ \omega_G.z)$$
- **Quaternions** (eixo de rotação é pseudovetor):
  $$q_U = (-q_G.x,\ -q_G.y,\ q_G.z,\ q_G.w)$$
- **Ângulos de Euler da Unity (`Quaternion.Euler`)**: ordem **Z → X → Y**, isto é:
  $$q = q_Y \cdot q_X \cdot q_Z$$

Implementado e documentado em [UnityConversion.cs](Scripts/UnityConversion.cs), com
validação algébrica automatizada (25 rotações aleatórias) em
[Tests/verify_unity_onnx.py](Tests/verify_unity_onnx.py).

---

## 3. Contrato Exato do Modelo `Walker.onnx`

### Observações: **243** floats (`obs_0`)

1. **Cabeçalho global (18 valores)**:
   - `Vector3.Distance(velGoal, avgVel)` (1)
   - `cube.InverseTransformDirection(avgVel)` (3)
   - `cube.InverseTransformDirection(velGoal)` (3)
   - `Quaternion.FromToRotation(hips.forward, cubeForward)` (4)
   - `Quaternion.FromToRotation(head.forward, cubeForward)` (4)
   - `cube.InverseTransformPoint(target.position)` (3)
2. **Por parte do corpo — 16 partes na ordem exata da Unity (160 valores)**:
   `hips, chest, spine, head, thighL, shinL, footL, thighR, shinR, footR, upper_arm_L, lower_arm_L, hand_L, upper_arm_R, lower_arm_R, hand_R`
   - `touchingGround` (1)
   - `cube.InverseTransformDirection(rb.velocity)` (3)
   - `cube.InverseTransformDirection(rb.angularVelocity)` (3)
   - `cube.InverseTransformDirection(rb.position - hips.position)` (3)
3. **Exclusivo das 13 juntas atuadas (excluindo `hips`, `hand_L`, `hand_R`) (65 valores)**:
   - `localRotation` em quaternion (4)
   - `currentStrength / maxJointForceLimit` (1)

Total: $18 + 160 + 65 = 243$.

### Ações: **39** floats contínuos (`deterministic_continuous_actions`)

- **Índices 0–25 (26 valores)** — `SetJointTargetRotation(x, y, z)`:
  `chest(3)`, `spine(3)`, `thighL(2)`, `thighR(2)`, `shinL(1)`, `shinR(1)`,
  `footR(3)`, `footL(3)`, `upper_arm_L(2)`, `upper_arm_R(2)`, `lower_arm_L(1)`,
  `lower_arm_R(1)`, `head(2)`.
  *(Atenção: `footR` precede `footL`, exatamente como em `WalkerAgent.cs`.)*
- **Índices 26–38 (13 valores)** — `SetJointStrength(s)`:
  `chest`, `spine`, `head`, `thighL`, `shinL`, `footL`, `thighR`, `shinR`,
  `footR`, `upper_arm_L`, `lower_arm_L`, `upper_arm_R`, `lower_arm_R`.

---

## 4. Especificação Física Extraída de `WalkerRagdoll.prefab`

Parâmetros globais: `maxJointSpring = 40000`, `jointDampen = 5000`,
`maxJointForceLimit = 20000`, `DecisionPeriod = 5`, `MaxStep = 5000`,
`m_TargetWalkingSpeed = 10`.

| Parte | Pai | Massa (kg) | Colisor | Limites X [low, high] | Y (±) | Z (±) | `doneOnGround` |
|---|---|---:|---|---|---:|---:|---|
| `hips` | *(raiz)* | 15.0 | capsule r=0.10 h=0.42 (X) | — | — | — | `true` |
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

## 5. Resultados Reais (Godot 4.5.2 Mono Headless — Zero Treinamento)

### Investigação: por que o ragdoll "se quebrava todo" antes?
O cálculo exato do momento de inércia principal $I$ das peças extraídas do
`WalkerRagdoll.prefab` revelou a causa física:

- `hand_L` / `hand_R`: $I = 0.00512\ \mathrm{kg\cdot m^2}$
- `footL` / `footR`: $I_z = 0.00758\ \mathrm{kg\cdot m^2}$, $I_x = 0.02282\ \mathrm{kg\cdot m^2}$
- `lower_arm_L` / `lower_arm_R`: $I_{\text{long}} = 0.00960\ \mathrm{kg\cdot m^2}$
- `shinL` / `shinR`: $I_{\text{long}} = 0.01260\ \mathrm{kg\cdot m^2}$

Com `ApplyTorque` explícito a `50 Hz` ($\Delta t = 0.02\ \mathrm{s}$) e $k_d = 20$, a razão
de estabilidade de Euler explícito $\frac{k_d \Delta t}{I}$ atingia **52.8** nos pés,
**41.7** nos antebraços e **31.7** nas canelas (o limite de estabilidade é **2.0**!).
Qualquer valor acima de 2 inverte a velocidade angular violentamente a cada quadro,
fazendo o boneco vibrar e "quebrar" nas juntas.

### Solução aplicada (sem treinamento)
1. **Motor físico `Jolt Physics`** habilitado nativamente no Godot 4.5.2 (`project.godot`).
2. **Substepping de `200 Hz`** ($\Delta t = 0.005\ \mathrm{s}$), com `DecisionPeriod = 20`
   (preservando a taxa de decisão exata de `10 Hz` da Unity: `50 Hz / 5 = 200 Hz / 20`).
3. **Solver PD Implícito 3×3 (Backward-Euler)** em [UnityJointDrive.cs](Scripts/UnityJointDrive.cs),
   consultando o tensor de inércia inverso exato de cada corpo via
   `PhysicsServer3D.BodyGetDirectState(rid).InverseInertiaTensor`:
   $$(I + \Delta t(k_d + k_p \Delta t) M)\,J = \Delta t(k_p \theta_{\text{err}} - k_d \omega_{\text{rel}})$$
   onde $M = I_{\text{filho}}^{-1} + I_{\text{pai}}^{-1}$. Isso permite rodar os
   **ganhos nativos da Unity (`kp = 40000`, `kd = 5000`, `Fmax = 20000`) sem explosão**.
4. **Imposição de limites angulares anatômicos** dentro do frame da junta,
   impedindo joelhos/cotovelos de dobrarem para trás.

### Comparação quantitativa real (zero treinamento)

| Solver | Física | `kp` / `kd` / `Fmax` | Limites | Duração média | Melhor ep. | Altura média quadril | `last_obs_abs_max` | `NaN/Inf` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Explicit Euler (`ApplyTorque`) | Godot Physics 50 Hz | 320 / 20 / 400 | não | 0.48 s | 0.62 s | 0.647 m | 12.00 | 0 |
| Explicit Euler (`ApplyTorque`) | Godot Physics 50 Hz | 4000 / 200 / 4000 | não | 0.14 s *(explodiu)* | 0.38 s | 0.622 m | **2244.07** | 0 |
| **3×3 Implícito PD** | **Jolt 200 Hz** | **40000 / 5000 / 20000 (1:1)** | **sim** | **0.77 s** (153.85 steps) | **0.86 s** (172 steps) | **0.743 m** | **43.78** | **0** |
| 3×3 Implícito PD (A/B) | Jolt 200 Hz | 40000 / 5000 / 20000 (1:1) | não | 0.71 s (142.86 steps) | 0.79 s (158 steps) | 0.740 m | 12.02 | 0 |
| **3×3 Implícito PD (0.5×)** | **Jolt 200 Hz** | **20000 / 2500 / 10000** | **sim** | **0.77 s** (153.85 steps) | **0.94 s** (187 steps) | **0.746 m** | 46.27 | **0** |

### Conclusão Técnica Honesta
1. O problema de **"o boneco se quebrar todo" foi resolvido na raiz** com o solver
   implícito 3×3 + `Jolt Physics` a `200 Hz` + limites anatômicos. O agente agora
   executa os ganhos **exatos da Unity (1:1)** de forma estável, com `NaN/Inf = 0` e
   ganho real de **+60%** na sobrevivência média (`0.48s → 0.77s`, melhor episódio
   `0.94s`).
2. Ainda assim, **sem nenhum treinamento**, o modelo continua tombando após ~0.8–0.9 s:
   a política `Walker.onnx` foi treinada especificamente sob o solver de contatos e
   dinâmica acoplada do **Unity PhysX**, de modo que pequenas diferenças na dinâmica
   de contato/atrito acumulam erro de fase após os primeiros passos. Para marcha bípede
   contínua no Godot, o próximo passo real seria um *fine-tuning* leve adaptado ao
   Jolt Physics ou embarcar diretamente o solver PhysX/MuJoCo.

---

## 6. Fine-Tuning Residual PPO (sobre `Walker.onnx` congelado)

Implementado em [Training/train_residual_ppo.py](Training/train_residual_ppo.py),
utilizando **Residual RL**:

$$a_{\text{final}} = \mathrm{clip}\!\left(a_{\text{unity}}(s) + \alpha \cdot \pi_{\theta}(s),\ -1,\ 1\right)$$

- A camada final da rede residual (`243 → 128 → 128 → 39`, `Tanh`) é **inicializada
  em zero**, preservando integralmente a política oficial `Walker.onnx` no step 0.
- A normalização `RunningMeanStd` das observações é **embutida no grafo ONNX
  exportado** (`models/residual_delta.onnx`, 209.4 KB), permitindo execução nativa
  em C# no Godot **sem Python**.
- **Descoberta importante durante o treino:** no Godot 4.5.2, `Engine.TimeScale > 1.0`
  escala também o passo interno do `Jolt Physics` (derrubando o boneco em `0.20 s` com
  `time_scale=4.0`). Todo o treino rodou com **`time_scale = 1.0`** exato:
  piloto inicial de `25.6k` steps em **8 workers**, e estágios `1–4` (`25.6k → 3.5M`)
  em **20 workers headless paralelos** com CUDA (`i9-14900HX`, 24 cores / 32 threads).
- A escala residual $\alpha$ progrediu de **`0.50` (Estágio 1)** → **`0.85` (Estágio 2)**
  → **`1.00` (Estágios 3 e 4)**, valor padrão atual em [UnityWalkerAgent.cs](Scripts/UnityWalkerAgent.cs).

### Evolução real (avaliação determinística standalone no Godot 4.5.2 Mono, zero Python)

| Checkpoint | $\alpha$ | `mean_ep_len` | `best_ep_len` | `mean_hip_height` | `max_displacement` | `mean_speed` | `mean_ep_reward` | `NaN/Inf` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0k** (`Walker.onnx` puro) | — | 0.80 s (160 steps) | 0.94 s (188) | 0.751 m | 0.40 m | 0.75 m/s | −0.71 | 0 |
| **25.6k** (Estágio 1) | 0.50 | 0.91 s (182 steps) | 1.02 s (204) | 0.744 m | 0.44 m | 0.70 m/s | +0.15 | 0 |
| **500k** (Estágio 1) | 0.50 | 1.25 s (250 steps) | 1.67 s (333) | 0.730 m | 0.51 m | 0.48 m/s | −0.37 | 0 |
| **1.0M** (Estágio 2) | 0.85 | 1.58 s (316 steps) | 1.87 s (373) | 0.755 m | 1.08 m | 0.69 m/s | +3.78 | 0 |
| **2.0M** (Estágio 3) | 1.00 | 2.50 s (500 steps) | 2.62 s (523) | 0.771 m | 2.07 m | 0.97 m/s | +11.81 | 0 |
| **3.5M** (Estágio 4) | **1.00** | **2.94 s (588 steps)** | **3.04 s (608)** | **0.775 m** | **2.62 m** | **0.98 m/s** | **+14.41** | **0** |

A curva completa de aprendizado está registrada em [Training/training_log.csv](Training/training_log.csv).
De `0k` para `3.5M`, o deslocamento máximo cresceu **+555% (`0.40 m → 2.62 m`, 6,6× mais longe)**,
a duração média subiu **+268% (`0.80 s → 2.94 s`, melhor `3.04 s`)** e o quadril
subiu para **`0.775 m`** a **`0.98 m/s`** — marcha bípede ereta real no Godot 4.5.2 Mono.

> **Observação científica:** no checkpoint de `3.5M`, o `out_range` da rede residual
> atingiu **`[-0.957, 0.999]`** (saturação em `±1.0`), motivando a ablação controlada
> documentada na Seção 7.

Para continuar refinando a partir do checkpoint salvo:

```powershell
& "d:\godot walker\godot-walker\venv_py38_backup\Scripts\python.exe" -u `
  "d:\godot walker\godot-walker-unity-transfer\Training\train_residual_ppo.py" `
  --workers 20 --steps-per-worker 256 --total-steps 5000000 --time-scale 1.0 `
  --residual-scale 1.0 --lr 8e-5 --epochs 4 --ent-coef 0.0001 --act-l2 0.0002 `
  --resume "d:\godot walker\godot-walker-unity-transfer\Training\best_residual.pt"
```

---

## 7. Ablação Controlada (100% Pareada + Critic Warmup)

Executada com [Training/train_ablation.py](Training/train_ablation.py) e
[Training/train_residual_ppo.py](Training/train_residual_ppo.py) no **mesmo ambiente**
(`Jolt Physics 200 Hz`, PD implícito 3×3, `243` obs, `39` ações, `20` workers paralelos).
Todas as avaliações abaixo são determinísticas, standalone no Godot 4.5.2 Mono (**zero Python**,
`10.000` physics ticks / `50 s` simulados, `target_touches = 0` e `NaN/Inf = 0` em todos os casos).

| Braço / Modelo | Ancoragem | Steps PPO | Configuração | `mean_ep_len` | `best_ep_len` | `mean_hip_height` | `max_displacement` | `mean_speed` | `mean_ep_reward` |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **0. Unity puro** (`Walker.onnx`) | Unity congelado | 0 | — | 0.80 s | 0.94 s | 0.751 m | 0.40 m | 0.75 m/s | −0.71 |
| **A1'. Residual pareado** (`residual_paired_500k.onnx`) | Unity + residual | 500k | `α=1.0`, Estágio 2, `seed=42` | 1.14 s | 1.21 s | **0.734 m** | 0.63 m | 0.84 m/s | +4.17 |
| **B. Do zero pareado** (`scratch_policy.onnx`) | **Rede livre** | 500k | livre, Estágio 2, `seed=42` | **1.52 s** | **1.70 s** | `0.589 m` | **1.30 m** | **0.92 m/s** | **+5.99** |
| **A2. Residual longo** (`residual_delta.onnx`) | Unity + residual | 3.5M | `α=1.0`, 4 estágios | **2.94 s** | **3.04 s** | **0.775 m** | **2.62 m** | **0.98 m/s** | **+14.41** |
| **C0. Só BC** (`free_distilled_bc.onnx`) | **Rede livre** | 0 | 12k amostras BC de `A2` | 2.38 s | 2.85 s | 0.777 m | 2.19 m | 0.80 m/s | +5.99 |
| **C1. BC + PPO (frio)** (`free_distilled_policy.onnx`) | **Rede livre** | 500k | sem warmup, RMS móvel | 1.32 s | 1.59 s | 0.723 m | 0.97 m | 0.57 m/s | −0.36 |
| **C2. BC + Warmup + PPO** (`free_distilled_warm_policy.onnx`) | **Rede livre** | 500k | **Critic warmup (12 upd) + RMS fixo** | **2.63 s** | **2.87 s** | **0.779 m** | **2.33 m** | **0.95 m/s** | **+12.47** |

### Quatro conclusões comprovadas (sem confundidores)
1. **Comparação 100% pareada em `500k` (`A1'` vs. `B`, mesmo shaping/hiperparâmetros/seed):**
   `B` (do zero) atingiu maior duração e distância (`1.52 s / 1.30 m` vs. `1.14 s / 0.63 m`),
   **mas aprendeu agachado** (`0.589 m` — **14,5 cm mais baixo** que `A1'` em `0.734 m`).
   Ou seja, a física nova (**Jolt 200 Hz + PD implícito 3×3**) permite aprender do zero,
   enquanto a política da Unity preserva **postura humana ereta**.
2. **Descoberta do bug duplo em `C1` e validação da correção em `C2`:** em `C1`, o Critic
   aleatório **e** o `RunningMeanStd` movendo durante os rollouts (*covariate shift*)
   destruíram a política BC mesmo com o Actor congelado (`1.24 s → 0.91 s` com `kl = 0.0000`).
   Em `C2`, congelar `RunningMeanStd` + pré-aquecer o Critic por 12 updates + `log_std = -1.8`
   **dobrou** a duração (`1.32 s → 2.63 s`), aumentou **2,4×** a distância (`0.97 m → 2.33 m`)
   e atingiu a **maior postura ereta de todos os modelos (`0.779 m`)** em **uma única rede livre**
   (sem `Walker.onnx` em runtime).
3. **Melhor modelo absoluto atual:** `A2` (`3.5M` residual) ainda lidera em duração
   (`2.94 s`, melhor `3.04 s`) e deslocamento (`2.62 m`), seguido de perto por `C2`
   (`2.63 s`, melhor `2.87 s`, `2.33 m`, `0.779 m` — com apenas `500k` steps livres).
4. **Limitação honesta:** nenhum modelo percorreu ainda os `12 m` até tocar o alvo
   (`target_touches = 0` em todas as avaliações).

Logs completos:
- [Training/training_log.csv](Training/training_log.csv) (Braço A2)
- [Training/ablation_a1_paired_log.csv](Training/ablation_a1_paired_log.csv) (Braço A1' pareado)
- [Training/ablation_scratch_log.csv](Training/ablation_scratch_log.csv) (Braço B do zero)
- [Training/ablation_distilled_log.csv](Training/ablation_distilled_log.csv) (Braço C1 frio)
- [Training/ablation_c2_warm_log.csv](Training/ablation_c2_warm_log.csv) (Braço C2 com warmup)

---

## 8. Como Compilar, Executar e Validar

```powershell
# 1. Dependências Python (opcional, apenas para treino e verificação)
pip install -r Training/requirements.txt

# 2. Compilar o projeto C# (restaura Microsoft.ML.OnnxRuntime 1.19.2)
dotnet build "GodotWalkerUnityTransfer.csproj"

# 3. Abrir no Godot 4.5.2 Mono — Melhor modelo (A2: Unity + Residual 3.5M)
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "."

# 3b. Comparar com Unity puro, A1' pareado, B (do zero) ou C2 (rede livre destilada + warmup)
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --no-residual
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --residual-onnx "res://models/residual_paired_500k.onnx"
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --policy-onnx "res://models/scratch_policy.onnx"
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64.exe" --path "." -- --policy-onnx "res://models/free_distilled_warm_policy.onnx"

# 4. Rodar diagnóstico headless
& "D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64_console.exe" `
  --headless --path "." -- --diagnostic --steps 10000

# 5. Validar contrato ONNX e matemática de reflexão Unity <-> Godot
python Tests/verify_unity_onnx.py
```

*(Os scripts de treino aceitam `--godot <caminho>` ou a variável de ambiente `GODOT_EXE`.)*

*(O projeto antigo em `../godot-walker/` e todos os seus checkpoints/logs foram mantidos intactos.)*
