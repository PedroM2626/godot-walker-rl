# Godot Walker (Legacy Humanoid RL Pipeline)

> **Legacy project.** This is the original GDScript + `godot-rl` pipeline, kept for reference.
> It is not a faithful transfer of the Unity agent; see the [main README](../README.md).
> It is a standalone Godot project: open this `legacy/` folder, and run the commands below from it.

3D humanoid ragdoll with 16 bodies / 15 joints, trained with reinforcement learning (PPO) in
Godot 4.5 with the `godot-rl` plugin to navigate to a moving target.

State of the product: the agent **walks by dragging itself on its knees** ("knee-crawler").
True bipedal walking was investigated in depth; the full path is documented below.
The working product (crawl locomotion) is stable.

## Frozen contract

Everything starts from the fixed sizes; if they change, the test and the ONNX break together.

- **Observation: 226** = `16*13 (pos3+quat4+vel3+angvel3) = 208` + `15 spring norm` + `3 relative target`.
  Positions, velocities and raw quaternions; target normalized by 20, velocities clipped to ±10.
- **Action: 66 continuous** = `48 torques (16*3)` + `16 springs (1 per body)` + `2 movement (forward+up)`.
- Body order: `Hips, Chest, Spine, Head, ThighL, ShinL, FootL, ThighR, ShinR, FootR, ArmL, ForearmL, HandL, ArmR, ForearmR, HandR`.

Control: direct torque via `apply_torque` + angular stiffness `*0.0001` + force on the hips.
Physics: Godot 4.5, `physics_ticks=50`, `action_repeat=5`, `Generic6DOFJoint3D`, isolated
physics colliders (layer 2, colliding only with floor layer 1).

MLOps: `train.py` + MLflow (`Godot_Walker_PPO`), a checkpoint about every 500k steps in `checkpoints/`,
the resilient wrapper resumes automatically; ONNX export is manual.

## True walking vs. crawling (final round, 2026-09-11)

One clear result: **bipedal walking was not achieved with this architecture**, but it reached
what the architecture appears to allow.

- **PPO_64** (reward with a high penalty for dragging):
  the agent learned to drag itself faster and faster, that is, **how to get around the rule**.
- **PPO_65** (alive + 0.05, progress 0.1, target 10):
  better signal, the value function learns (EX→0.5), but **ep_len stays flat at ~5-7 (0.6 s)**;
  nothing that holds a pure standing posture emerges.
- **PPO_66** (new torque 2.0 and std 0.37, B1/B2 curriculum):
  B1 (only the torso kills) fine-tuning the crawler works very well:
  **ep_len 33→50 (~4 s), reward 0.6→2.8**. B2 (any non-foot part) breaks it again:
  the crawler depends on its side supports.

Final interpretation: with 66 continuous actions, an action space without smooth kinetics and no
native foot model in the inputs, the only readable stability comes from knee and chest support.
Bipedal locomotion would need a different design (PD control, external balance control, inputs
reduced per muscle group). Raw Godot physics is too loose for that.

## Main files and scripts

- `walker/walker_ragdoll.gd`: 16 rigid bodies, 15 joints, FBX dressing.
- `walker/walker_agent.gd`: policy interface: obs 226, actions 66, rewards, contact detection, death flags.
- `walker/walker_env.gd`: scene, materials and initialization.
- `walker/main.gd`: layers, sync, number of envs, `is_training` toggle.
- `train.py`: PPO + MLflow + resilient checkpoints.
- `eval_onnx.py`: validates the model (ONNX graph + rollout on the exe) and renders a metrics video. Can compare with an SB3 `.zip`.
- `run_biped_60M.py` / `train_60m.bat` / `stop_training.bat`: robust 60M wrapper (resumes, detects duplicates).
- `tests/test_obs_action_contract.py`: freezes the 226/66 sizes and this README.
- `tools/`: one-off ragdoll generation and debugging scripts.

## Train / run (Windows, clean venv)

```bash
python -m venv venv
venv\Scripts\python.exe -m pip install "torch==2.4.1+cu121" --index-url https://download.pytorch.org/whl/cu121
venv\Scripts\python.exe -m pip install -r requirements.txt

# Set is_training=true in main.tscn and export to GodotWalker_train.exe, then run
# 4 parallel envs with MLflow and checkpoints:
venv\Scripts\python.exe -u train.py --env ".\GodotWalker_train.exe" --n-parallel 4 --steps 60000000
# or with automatic resume:
venv\Scripts\python.exe -u run_biped_60M.py
```

- `requirements.txt` pins the proven set (numpy<2 for cv2+gym; SB3 2.4.0; godot-rl 0.8.2; mlflow 2.17.2).
- The `godot_rl_agents` addon, virtual environments, checkpoints, exported builds and large local
  artifacts are not in git.

## Inference (watch it run)

1. Open this folder in Godot 4.5+.
2. In `walker/main.tscn`: `is_training=false`; Sync set to `ONNX_INFERENCE`.
3. The model is `models/walker_model.onnx` (already in the repository).
4. Press Play: the agent chases the yellow cylinder while crawling.

## Tests

```bash
python -m pytest tests/ -v
```

## Honest limitations

- Physics with free joints plus torques works for simple tasks, not for bipedal posture.
- RL without external shaping does not solve "stand first, then walk" on its own.
- ONNX plus the state machine makes the forced control very uniform.

If locomotion matters, a stack with stronger native physics is the practical alternative, such as
Isaac Gym or MuJoCo, or controllers that already include pelvic balance.
