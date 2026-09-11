import os
import mlflow
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from godot_rl.core.godot_env import GodotEnv

# 4 processos × 32 envs de ragdoll cada estouram os 60s padrão de accept()
# na primeira carga (compilação de shaders + init de física). 300s é folgado.
GodotEnv.DEFAULT_TIMEOUT = 300

class MLflowLoggingCallback(BaseCallback):
    """
    Custom callback for logging training metrics to MLflow
    to enforce MLOps principles.
    """
    def __init__(self, verbose=0):
        super(MLflowLoggingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []

    def _on_step(self) -> bool:
        # Collect episode metrics during the rollout
        dones = self.locals.get("dones")
        if dones is not None:
            for i, done in enumerate(dones):
                if done:
                    info = self.locals["infos"][i]
                    if "episode" in info:
                        self.episode_rewards.append(info["episode"]["r"])
                        self.episode_lengths.append(info["episode"]["l"])
        return True

    def _on_rollout_end(self) -> None:
        # Log mean metrics at the end of the rollout (once per iteration/rollout)
        # to avoid blocking on synchronous disk I/O on every single step.
        if len(self.episode_rewards) > 0:
            mean_reward = np.mean(self.episode_rewards)
            mean_length = np.mean(self.episode_lengths)
            mlflow.log_metric("episode_reward", mean_reward, step=self.num_timesteps)
            mlflow.log_metric("episode_length", mean_length, step=self.num_timesteps)
            self.episode_rewards.clear()
            self.episode_lengths.clear()
            
        # Log rolling mean reward from SB3's buffer
        if len(self.model.ep_info_buffer) > 0:
            mean_reward_100 = np.mean([ep_info["r"] for ep_info in self.model.ep_info_buffer])
            mlflow.log_metric("mean_reward_100_ep", mean_reward_100, step=self.num_timesteps)

import argparse

def train():
    parser = argparse.ArgumentParser(description="Train Godot Walker with PPO and MLflow")
    parser.add_argument("--resume", type=str, default=None, help="Path to an existing .zip model to resume training")
    parser.add_argument("--run-id", type=str, default="walker_run_1", help="Name of the run for MLflow tracking (similar to Unity's --run-id)")
    parser.add_argument("--steps", type=int, default=30_000_000, help="Total number of timesteps to train (Default: 30 million)")
    parser.add_argument("--env", type=str, default=None, help="Path to the exported Godot executable")
    parser.add_argument("--n-parallel", type=int, default=1, help="Number of parallel Godot processes to launch (Default: 1)")
    parser.add_argument("--mlflow-run-id", type=str, default=None, help="Existing MLflow Run ID to resume logging metrics to")
    args = parser.parse_args()

    # 1. Initialize MLflow Run
    mlflow.set_experiment("Godot_Walker_PPO")
    
    run_name = args.run_id
    if args.resume and args.run_id == "walker_run_1":
        run_name = "walker_resumed_1"
        
    start_run_kwargs = {}
    if args.mlflow_run_id:
        start_run_kwargs["run_id"] = args.mlflow_run_id
    else:
        start_run_kwargs["run_name"] = run_name
        
    with mlflow.start_run(**start_run_kwargs) as run:
        print(f"Starting MLOps tracking via MLflow... (Run ID: {run.info.run_id})")

        # 2. Hyperparameters
        hyperparams = {
            "learning_rate": 0.0001,   # Reduzido de 0.0003 para parar de overshooting
            "n_steps": 2048,
            "batch_size": 512,          # Aumentado de 256 para gradientes mais estáveis
            "n_epochs": 10,            # Reduzido de 20: com episódios curtos, 20 epochs só re-ajusta queda
            "gamma": 0.995,            # Mantido: com eps de ~7 steps o desconto é irrelevante; vale p/ quando sobreviver
            "gae_lambda": 0.95,
            "clip_range": 0.1,         # Reduzido de 0.2 para forçar updates menores
            "ent_coef": 0.005,         # Aumentado para manter exploração saudável
            "target_kl": 0.05,         # NOVO: para atualização antecipada se KL explodir
            "log_std_init": -1.0,      # NOVO: std inicial ~0.37 (era 1.0) — ação inicial menos violenta
            "total_timesteps": args.steps
        }
        
        try:
            mlflow.log_params(hyperparams)
        except Exception as e:
            print(f"[MLflow Warning] Could not log parameters (they might be already logged): {e}")
        mlflow.set_tag("model_type", "PPO")
        mlflow.set_tag("environment", "Godot-WalkerRagdoll")
        if args.resume:
            mlflow.set_tag("resumed_from", args.resume)
        
        # 3. Create Godot Environment (using default port 10008 / 11008)
        # Assumes you have the Godot project exported or running from the editor
        print("Waiting for Godot environment to connect...")
        env = StableBaselinesGodotEnv(env_path=args.env, n_parallel=args.n_parallel, speedup=8) # Run in editor if None, else run headless binary
        env = VecMonitor(env)
        
        # 4. Initialize or Load PPO Model
        if args.resume:
            print(f"Resuming training from {args.resume}...")
            model = PPO.load(
                args.resume, 
                env=env,
                custom_objects={
                    "learning_rate": hyperparams["learning_rate"],
                    "clip_range": hyperparams["clip_range"],
                    "n_epochs": hyperparams["n_epochs"],
                    "batch_size": hyperparams["batch_size"],
                    "ent_coef": hyperparams["ent_coef"],
                    "target_kl": hyperparams["target_kl"],
                    "gamma": hyperparams["gamma"],
                    # SEM policy_kwargs aqui: no resume a arquitetura/std vêm dos
                    # pesos salvos (ex.: checkpoint de junho); sobrescrever quebra o load.
                },
                tensorboard_log="./tensorboard_logs/"
            )
        else:
            print("Initializing new PPO model...")
            model = PPO(
                "MultiInputPolicy",
                env,
                learning_rate=hyperparams["learning_rate"],
                n_steps=hyperparams["n_steps"],
                batch_size=hyperparams["batch_size"],
                n_epochs=hyperparams["n_epochs"],
                gamma=hyperparams["gamma"],
                gae_lambda=hyperparams["gae_lambda"],
                clip_range=hyperparams["clip_range"],
                ent_coef=hyperparams["ent_coef"],
                target_kl=hyperparams["target_kl"],
                policy_kwargs={"log_std_init": hyperparams["log_std_init"]},
                verbose=1,
                tensorboard_log="./tensorboard_logs/"
            )
        
        # 5. Train with MLflow callback and Checkpoint callback
        mlflow_callback = MLflowLoggingCallback()
        
        # Save a checkpoint every 500,000 global steps.
        # SB3 counts save_freq per environment. With 32 envs, we must divide.
        num_envs = env.num_envs if hasattr(env, 'num_envs') else 1
        checkpoint_freq = max(500_000 // num_envs, 1)
        
        from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
        checkpoint_callback = CheckpointCallback(
            save_freq=checkpoint_freq,
            save_path="./checkpoints/",
            name_prefix="walker_model",
            save_replay_buffer=False,
            save_vecnormalize=True,
        )
        
        callback_list = CallbackList([mlflow_callback, checkpoint_callback])
        
        print(f"Training started... Checkpoint frequency set to {checkpoint_freq} calls (approx 500k global steps)")
        model_path = "godot_walker_ppo.zip"
        
        try:
            model.learn(
                total_timesteps=hyperparams["total_timesteps"], 
                callback=callback_list, 
                reset_num_timesteps=not bool(args.resume)
            )
        except KeyboardInterrupt:
            print("\n[!] Training interrupted by user (Ctrl+C). Saving model safely...")
        finally:
            # 6. Save Final Model and Artifacts
            print("Saving model and exporting artifacts...")
            model.save(model_path)
            mlflow.log_artifact(model_path)
            print("Model saved successfully!")
        
        # 7. Convert and Export ONNX (for Godot ONNX Inference)
        # Using godot_rl export tools or SB3 onnx exporter
        try:
            import torch
            onnx_path = "walker_model.onnx"
            # Note: Exporting Dict spaces to ONNX is complex. Godot_RL handles this via specific export scripts.
            # Here we just log the intent for the MLOps pipeline.
            print("To export to ONNX, run: gdrl.env_from_sb3 --model_path godot_walker_ppo.zip --export_onnx walker_model.onnx")
            mlflow.set_tag("export_status", "pending_manual_onnx_export")
        except Exception as e:
            print("ONNX export skipped during script run.")
            
        print("Training complete. Run 'mlflow ui' to view the metrics and download the artifact.")

if __name__ == "__main__":
    train()
