import os
import argparse
import torch
import torch.nn as nn
import mlflow
import mlflow.pytorch
import time
from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np

# Increase global socket timeout for the whole training session
import socket
socket.setdefaulttimeout(300) # 5 minutes tolerance for heavy saves/updates

class MLflowCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(MLflowCallback, self).__init__(verbose)
        self.rollout_rewards = []
        self.rollout_lengths = []

    def _on_step(self) -> bool:
        # Check if episode is done
        if len(self.locals.get("dones", [])) > 0:
            for info in self.locals.get("infos", []):
                if "episode" in info.keys():
                    self.rollout_rewards.append(info["episode"]["r"])
                    self.rollout_lengths.append(info["episode"]["l"])
        return True

    def _on_rollout_end(self) -> None:
        if len(self.rollout_rewards) > 0:
            mlflow.log_metric("rollout/ep_rew_mean", np.mean(self.rollout_rewards), step=self.num_timesteps)
            mlflow.log_metric("rollout/ep_len_mean", np.mean(self.rollout_lengths), step=self.num_timesteps)
            self.rollout_rewards = []
            self.rollout_lengths = []

class GodotONNXWrapper(nn.Module):
    def __init__(self, policy):
        super().__init__()
        self.policy = policy
    
    def forward(self, obs, state_ins):
        obs_dict = {"obs": obs}
        actions = self.policy(obs_dict, deterministic=True)
        return actions, state_ins

class SafeCheckpointCallback(BaseCallback):
    def __init__(self, save_freq, save_path, name_prefix="model"):
        super().__init__()
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_path, f"{self.name_prefix}_{self.num_timesteps}_steps")
            print(f"[INFO] Saving checkpoint: {path}.zip")
            
            # Detach env to avoid pickling issues
            tmp_env = self.model.env
            self.model.env = None
            self.model.save(path)
            self.model.env = tmp_env
        return True

def get_args():
    parser = argparse.ArgumentParser(description="Godot RL Trainer (Stable Edition)")
    parser.add_argument("--run-id", type=str, default="default_run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--timesteps", type=int, default=1000000)
    parser.add_argument("--speedup", type=int, default=8)
    parser.add_argument("--env-path", type=str, default=None)
    return parser.parse_args()

def train():
    args = get_args()
    base_path = f"./results/{args.run_id}"
    os.makedirs(f"{base_path}/logs", exist_ok=True)
    os.makedirs(f"{base_path}/checkpoints", exist_ok=True)

    mlflow.set_experiment("Godot-Walker-Locomotion")
    with mlflow.start_run(run_name=args.run_id):
        # We set n_parallel=1 explicitly and env_path=None to force Editor connection
        # and prevent the wrapper from trying to manage multiple processes
        env = StableBaselinesGodotEnv(
            env_path=args.env_path, 
            show_window=True, 
            speedup=args.speedup,
            n_parallel=1, 
            port=11008
        )

        checkpoint_callback = SafeCheckpointCallback(
            save_freq=100000, # Increased freq to avoid too many pauses
            save_path=f"{base_path}/checkpoints",
            name_prefix=args.run_id
        )

        model_path = f"{base_path}/model.zip"
        
        # Optimized PPO parameters to reduce CPU spikes
        ppo_params = {
            "learning_rate": 3e-4,
            "n_steps": 2048,
            "batch_size": 128, # Larger batch = fewer updates = less freezing
            "n_epochs": 5,     # Fewer epochs = faster updates
            "gamma": 0.99,
            "verbose": 1,
            "tensorboard_log": f"{base_path}/logs"
        }

        if args.resume and os.path.exists(model_path):
            print(f"[INFO] Resuming from: {model_path}")
            model = PPO.load(model_path, env=env, **ppo_params)
        else:
            model = PPO("MultiInputPolicy", env, **ppo_params)

        # MLOps: Logging parameters and metadata
        mlflow.log_params(vars(args))
        mlflow.log_params(ppo_params)
        mlflow.set_tag("model_type", "PPO")
        mlflow.set_tag("framework", "Stable-Baselines3")
        mlflow.log_artifact(os.path.abspath(__file__)) # Log training script

        print(f"\n[INFO] Treino iniciado. Run: {args.run_id}")
        print("[INFO] Timeout aumentado para 300s. Clique na janela do Godot não deve mais causar erros.")
        
        mlflow_callback = MLflowCallback()
        try:
            model.learn(
                total_timesteps=args.timesteps, 
                callback=[checkpoint_callback, mlflow_callback], 
                reset_num_timesteps=not args.resume
            )
        except KeyboardInterrupt:
            print("\n[INFO] Treino interrompido.")
        
        # Final Save
        print("[INFO] Salvando modelo final...")
        model.env = None
        model.save(model_path)
        
        # Export ONNX one last time
        device = next(model.policy.parameters()).device
        dummy_obs = torch.randn(1, 223).to(device)
        dummy_state = torch.randn(1, 1).to(device)
        onnx_path = f"{base_path}/model.onnx"
        torch.onnx.export(
            GodotONNXWrapper(model.policy), (dummy_obs, dummy_state), onnx_path,
            export_params=True, opset_version=12,
            input_names=['obs', 'state_ins'], output_names=['output', 'state_outs']
        )
        
        mlflow.log_artifact(model_path)
        mlflow.log_artifact(onnx_path)
        print(f"[SUCCESS] Treino finalizado: {base_path}")

if __name__ == "__main__":
    train()
