# Godot Walker (Humanoid RL Agent)

Ragdoll humanoide 3D de 16 corpos / 15 joints treinado por reforço (PPO) no Godot 4.5
plugin `godot-rl` para navegar até um alvo dinâmico.

Estado do produto: o agente **anda se arrastando com os joelhos** ("knee-crawler").
A tarefa "andar bípede real" foi investigada a fundo; o trajeto científico completo
está documentado abaixo. O produto funcional (crawl locomotion) está estável.

## Contrato congelado

Tudo começa com os tamanhos fixos; se mudar, teste e ONNX quebram juntos.

- **Observação: 226** = `16*13 (pos3+quat4+vel3+angvel3) = 208` + `15 spring norm` + `3 alvo relativo`.
  Posições/velocidades/raw quaternions; alvo normalizado por 20, velocidades clipadas a ±10.
- **Ação: 66 contínuas** = `48 torques (16*3)` + `16 springs (1 por corpo)` + `2 movement (forward+up)`.
- Ordem dos corpos: `Hips, Chest, Spine, Head, ThighL, ShinL, FootL, ThighR, ShinR, FootR, ArmL, ForearmL, HandL, ArmR, ForearmR, HandR`.

Controle: torque direto via `apply_torque` + stiffness angular `*0.0001` + força no quadril.
Física: Godot 4.5, `physics_ticks=50`, `action_repeat=5`, `Generic6DOFJoint3D`, collider isolado de física (layer 2 só vs floor layer 1).

MLOps: `train.py` + MLflow (`Godot_Walker_PPO`), checkpoint a cada ~500k em `checkpoints/`,
wrapper resiliente retoma automático; ONNX export manual.

## Locomoção real vs crawl (jornada final, 2026-09-11)

Resultado único e claro: **não conseguimos andar bípede nesta arquitetura**, mas chegamos
ao máximo que a arquitetura parece permitir.

- **PPO_64** (reward com penalidade alto por "arrasto"):
  agente aprendeu a arrastar cada vez mais rápido — aprendendo **como fugir da regra**.
- **PPO_65** (alive + 0.05, progress 0.1, target 10):
  sinal melhor, value aprende (EX→0.5), mas **ep_len flat ~5-7 (0,6s)** — ainda não
  emerge nada que sustente posta em pé pura.
- **PPO_66** (novo torque 2,0 & std 0,37, curric B1/B2):
  B1 (apenas torso mata) fine-tune do crawler conv função muito bem:
  **ep_len 33→50 (~4s), reward 0.6→2.8**. B2 (qualquer parte não-pé) quebra de novo —
  o crawler depende dos apoios laterais.

Interpretação final: com 66 ações contínuas, action espaço sem fluência cinética e o
modelo de input sem pés/barrilha nativo, a única estabilidade legível vem do apoio de
joelhos/peito e nada mais. Locomoção bípede demanda alambrada completa diferente (PD à
última escalação, controle de equilíbrio externo, inputs reduzidos por grupo de músculos).
Godot físico puro é demasiado solto para isso.

## Arquivos e scripts principais

- `walker/walker_ragdoll.gd` — 16 RBs, 15 joints, dressagem FBX.
- `walker/walker_agent.gd` — política: obs 226, ações 66, rewards, detecção de contato, dead-flags.
- `walker/walker_env.gd` — scene + materiais + init.
- `walker/main.gd` — camadas, sync, numero de envs, `is_training` toggle.
- `train.py` — PPO + MLflow + checkpoint resiliente.
- `eval_onnx.py` — valida modelo (grafo ONNX + rollout no exe sb3) + vídeo métricas. Pode comparar com .zip.
- `run_biped_60M.py` / `TREINAR_60M.bat` / `PARAR_TREINO.bat` — wrapper robusto 60M (retoma, detecção de duplicados).
- `tests/test_obs_action_contract.py` — congela os tamanhos 226/66 e README.

## Treinar / rodar (Windows / venv limpa)

```bash
python -m venv venv
venv\Scripts\python.exe -m pip install "torch==2.4.1+cu121" --index-url https://download.pytorch.org/whl/cu121
venv\Scripts\python.exe -m pip install -r requirements.txt

# compile o treinador (corrige is_training=true no main.tscn e export p/ GodotWalker_train.exe)
# correr: 4 envs paralelos, MLflow + checkpoints
venv\Scripts\python.exe -u train.py --env ".\GodotWalker_train.exe" --n-parallel 4 --steps 60000000
# ou com retomada automática:
venv\Scripts\python.exe -u run_biped_60M.py
```

- `requirements.txt` fixa o conjunto comprovado (numpy<2 p/ cv2+gym; SB3 2.4.0; godot-rl 0.8.2; mlflow 2.17.2).
- `builds/inference/` tem o build de perímetro ONNX pronto (não tocar).
- `.gitignore` se enxerga muito pesado; os checkpoints históricos e dados offline não estão no git.
- `.godot/`, `venv/`, `.pycache`, artefatos locais são fora do versionado.
- *Ns haja violência com `.env` variants*: `Godot Walker.exe` (training pipeline parte), `GodotWalker_train.exe` (manual export p/ injeção direta), não contamina.

## Inference (ver rodando)

1. Abrir Godot 4.5+ com o projeto.
2. `walker/main.tscn`: `is_training=false`; Sync em `ONNX_INFERENCE`.
3. `models/walker_model.onnx` (já está no repositório).
4. Play — ele persegue o cilindro amarelo enquanto se arrasta (crawl locomotion).

## Testes

```bash
python -m pytest tests/ -v
```

## Limitações honestas + o que impediria locomover de verdade — neste stack

- Física com joints livros + torques batem bem em multicâmara/agulha, não em postural bípede.
- RL sem shaping externo não resolve "primeiro fica de pé, depois anda" sozinho.
- ONNX + SM in devour o controle forçado a ser muito comum.
- Perda mui pequena equivale a descarte de ARGS.

Alternativa factual (se locomover importar): areengine com physics nativo, no lugar do torch-off:
Isaac Gym, MuJoCo com Rigid-Body-Meca-Insta, ou agentes de controle já com balanceação pélvica.

## Arquivos fora do git (onde estão)

`venv_py38_backup/` (venv antiga), `checkpoints_v3_*, v4_42M, v6_60M...` (checkpoints históricos),
`results/` (vídeos métricas), `mlruns/`, `builds/inference/`, modelos grandes `.zip/.onnx`,
`Godot Walker.exe` (export compilador) e dados de Godot. No meio do grande.gitignore basta estar no sítio certo p/ não quebrar.

---

Fechado — aberto p/ ajustar versões ou remover, mas encerra aqui definitivamente.