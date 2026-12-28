"""Residual PPO Fine-Tuning over frozen Unity ML-Agents Walker.onnx.

Architecture:
  a_final = clip(a_unity_onnx(s) + residual_scale * pi_theta(s), -1, 1)

At initialization, the actor output layer is zeroed so pi_theta(s) == 0,
starting strictly from the official Unity Walker.onnx gait and only learning
the residual correction required to bridge the PhysX -> Jolt Physics gap.

RunningMeanStd observation normalization is baked into the exported ONNX graph
(models/residual_delta.onnx) for zero-Python deployment in Godot 4.5.2 Mono.
"""
import argparse
import copy
import csv
import math
import os
import os
import shutil
import socket
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

OBS_SIZE = 243
ACT_SIZE = 39
SEND_FLOATS = OBS_SIZE + ACT_SIZE + 4  # obs + base_act + rew + done + hip_y + fwd_vel
SEND_BYTES = SEND_FLOATS * 4
RECV_BYTES = ACT_SIZE * 4

DEFAULT_GODOT_EXE = r"D:\Godot_v4.5.2-stable_mono_win64\Godot_v4.5.2-stable_mono_win64_console.exe"


def resolve_godot_exe(cli_path: str = None) -> str:
    if cli_path:
        return cli_path
    env = os.environ.get("GODOT_EXE")
    if env:
        return env
    found = shutil.which("godot") or shutil.which("godot4")
    if found:
        return found
    return DEFAULT_GODOT_EXE


GODOT_EXE = resolve_godot_exe()
PROJECT_DIR = str(Path(__file__).resolve().parents[1])


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot
        self.mean = new_mean
        self.var = M2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-6), -clip, clip).astype(np.float32)


class ResidualActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_SIZE, act_dim=ACT_SIZE, hidden=128, init_log_std=-1.2):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        # Zero-init final actor layer so residual starts strictly at 0 (exact Unity policy!)
        nn.init.orthogonal_(self.actor[0].weight, gain=math.sqrt(2))
        nn.init.zeros_(self.actor[0].bias)
        nn.init.orthogonal_(self.actor[2].weight, gain=math.sqrt(2))
        nn.init.zeros_(self.actor[2].bias)
        nn.init.zeros_(self.actor[4].weight)
        nn.init.zeros_(self.actor[4].bias)

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        nn.init.orthogonal_(self.critic[0].weight, gain=math.sqrt(2))
        nn.init.zeros_(self.critic[0].bias)
        nn.init.orthogonal_(self.critic[2].weight, gain=math.sqrt(2))
        nn.init.zeros_(self.critic[2].bias)
        nn.init.orthogonal_(self.critic[4].weight, gain=1.0)
        nn.init.zeros_(self.critic[4].bias)

        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def get_value(self, x):
        return self.critic(x).squeeze(-1)

    def get_action_and_value(self, x, action=None, deterministic=False):
        mean = torch.tanh(self.actor(x))
        std = torch.exp(self.log_std.clamp(-3.0, 0.0))
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(x).squeeze(-1)
        return action, log_prob, entropy, value


class ExportableResidualPolicy(nn.Module):
    """Wraps actor + baked observation normalization for standalone ONNX inference in Godot."""
    def __init__(self, actor: nn.Module, mean: np.ndarray, std: np.ndarray, clip: float = 5.0):
        super().__init__()
        self.actor = actor
        self.register_buffer("obs_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.tensor(std, dtype=torch.float32))
        self.clip = clip

    def forward(self, obs_0):
        x = torch.clamp((obs_0 - self.obs_mean) / self.obs_std, -self.clip, self.clip)
        return torch.tanh(self.actor(x))


def export_onnx(policy: ResidualActorCritic, rms: RunningMeanStd, out_path: Path):
    import onnx
    import onnxruntime as ort

    std = np.sqrt(rms.var + 1e-6).astype(np.float32)
    wrapper = ExportableResidualPolicy(copy.deepcopy(policy.actor), rms.mean.astype(np.float32), std).cpu().eval()
    dummy = torch.zeros(1, OBS_SIZE, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["obs_0"],
        output_names=["residual_actions"],
        dynamic_axes={"obs_0": {0: "batch"}, "residual_actions": {0: "batch"}},
        opset_version=13,
    )
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"obs_0": np.zeros((1, OBS_SIZE), dtype=np.float32)})[0]
    assert y.shape == (1, ACT_SIZE) and np.isfinite(y).all()
    print(f"[export] Validated {out_path} ({out_path.stat().st_size / 1024:.1f} KB) out_range=[{y.min():.3f}, {y.max():.3f}]")


def recv_exact(conn: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = conn.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Worker socket closed")
        buf.extend(chunk)
    return bytes(buf)


def launch_workers(n_workers: int, base_port: int, time_scale: float, residual_scale: float):
    servers = []
    procs = []
    conns = []

    for i in range(n_workers):
        port = base_port + i
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        srv.settimeout(60.0)
        servers.append(srv)

        cmd = [
            GODOT_EXE,
            "--headless",
            "--path", PROJECT_DIR,
            "--",
            "--train",
            "--port", str(port),
            "--time-scale", str(time_scale),
            "--residual-scale", str(residual_scale),
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(p)

    print(f"[train] Launched {n_workers} headless Godot workers on ports {base_port}..{base_port + n_workers - 1}. Waiting for connections...")
    for i, srv in enumerate(servers):
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(30.0)
        conns.append(conn)
        srv.close()
    print(f"[train] All {n_workers} workers connected!")
    return procs, conns


def read_obs_packet(conn: socket.socket):
    raw = recv_exact(conn, SEND_BYTES)
    arr = np.frombuffer(raw, dtype=np.float32)
    obs = np.nan_to_num(arr[:OBS_SIZE], nan=0.0, posinf=10.0, neginf=-10.0).copy()
    base_act = arr[OBS_SIZE:OBS_SIZE + ACT_SIZE].copy()
    reward = float(arr[OBS_SIZE + ACT_SIZE])
    done = bool(arr[OBS_SIZE + ACT_SIZE + 1] > 0.5)
    hip_y = float(arr[OBS_SIZE + ACT_SIZE + 2])
    fwd_vel = float(arr[OBS_SIZE + ACT_SIZE + 3])
    return obs, base_act, reward, done, hip_y, fwd_vel


def main():
    ap = argparse.ArgumentParser(description="Residual PPO fine-tuning for Unity Walker in Godot")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--port", type=int, default=11020)
    ap.add_argument("--steps-per-worker", type=int, default=256)
    ap.add_argument("--total-steps", type=int, default=500000)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--act-l2", type=float, default=0.005)
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--residual-scale", type=float, default=0.50)
    ap.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume from")
    ap.add_argument("--save-every", type=int, default=10, help="Save latest_residual.pt every N updates")
    ap.add_argument("--godot", type=str, default=None, help="Path to Godot 4.5+ Mono console executable (or set GODOT_EXE env var)")
    ap.add_argument("--out-onnx", type=str, default=str(Path(PROJECT_DIR) / "models" / "residual_delta.onnx"))
    ap.add_argument("--log-csv", type=str, default=None, help="Optional custom CSV log path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    global GODOT_EXE
    GODOT_EXE = resolve_godot_exe(args.godot)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Device: {device} | total_steps={args.total_steps} | workers={args.workers} | residual_scale={args.residual_scale} | lr={args.lr}")

    policy = ResidualActorCritic().to(device)
    optimizer = optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    rms = RunningMeanStd((OBS_SIZE,))

    out_dir = Path(PROJECT_DIR) / "Training"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_ep_len = 0.0
    total_steps = 0
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device)
        policy.load_state_dict(ckpt["state_dict"])
        if "optimizer" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer"])
            except Exception:
                pass
        if "obs_mean" in ckpt and "obs_var" in ckpt:
            rms.mean = np.asarray(ckpt["obs_mean"], dtype=np.float64)
            rms.var = np.asarray(ckpt["obs_var"], dtype=np.float64)
            rms.count = float(ckpt.get("obs_count", 10000.0))
        best_ep_len = float(ckpt.get("best_ep_len", 0.0))
        total_steps = int(ckpt.get("total_steps", 0))
        print(f"[train] RESUMED from {args.resume}: total_steps={total_steps} best_ep_len={best_ep_len:.2f} ({best_ep_len*0.1:.2f}s)")

    csv_path = Path(args.log_csv) if args.log_csv else (out_dir / "training_log.csv")
    write_header = not (args.resume and csv_path.exists())
    csv_file = open(csv_path, "a" if not write_header else "w", newline="")
    csv_writer = csv.writer(csv_file)
    if write_header:
        csv_writer.writerow(["update", "total_steps", "mean_ep_len", "mean_ep_sec", "best_ep_len", "mean_ep_rew", "mean_hip_y", "mean_fwd_vel", "kl", "std", "elapsed_s"])

    procs, conns = launch_workers(args.workers, args.port, args.time_scale, args.residual_scale)

    try:
        # Initial obs from each worker
        cur_obs = np.zeros((args.workers, OBS_SIZE), dtype=np.float32)
        for i, c in enumerate(conns):
            obs, _, _, _, _, _ = read_obs_packet(c)
            cur_obs[i] = obs
        rms.update(cur_obs)

        ep_lens = np.zeros(args.workers, dtype=np.int32)
        ep_rews = np.zeros(args.workers, dtype=np.float32)
        recent_lens = []
        recent_rews = []
        hip_buf = []
        vel_buf = []

        update = 0
        t_start = time.time()

        T = args.steps_per_worker
        W = args.workers

        while total_steps < args.total_steps:
            update += 1
            b_obs = np.zeros((T, W, OBS_SIZE), dtype=np.float32)
            b_act = np.zeros((T, W, ACT_SIZE), dtype=np.float32)
            b_logp = np.zeros((T, W), dtype=np.float32)
            b_rew = np.zeros((T, W), dtype=np.float32)
            b_done = np.zeros((T, W), dtype=np.float32)
            b_val = np.zeros((T, W), dtype=np.float32)

            for t in range(T):
                norm_obs = rms.normalize(cur_obs)
                b_obs[t] = norm_obs
                with torch.no_grad():
                    x = torch.from_numpy(norm_obs).to(device)
                    act, logp, _, val = policy.get_action_and_value(x)
                act_np = act.cpu().numpy().astype(np.float32)
                b_act[t] = act_np
                b_logp[t] = logp.cpu().numpy()
                b_val[t] = val.cpu().numpy()

                # Send residual actions to all workers
                for i, c in enumerate(conns):
                    c.sendall(act_np[i].tobytes())

                # Receive next observations & rewards
                next_obs = np.zeros((W, OBS_SIZE), dtype=np.float32)
                for i, c in enumerate(conns):
                    obs, _, rew, done, hip_y, fwd_vel = read_obs_packet(c)
                    # Gentle residual norm penalty keeps motion faithful to Unity gait
                    pen = args.act_l2 * float(np.mean(np.square(act_np[i])))
                    r_tot = rew - pen
                    b_rew[t, i] = r_tot
                    b_done[t, i] = 1.0 if done else 0.0
                    ep_lens[i] += 1
                    ep_rews[i] += r_tot
                    hip_buf.append(hip_y)
                    vel_buf.append(fwd_vel)

                    if done:
                        recent_lens.append(int(ep_lens[i]))
                        recent_rews.append(float(ep_rews[i]))
                        ep_lens[i] = 0
                        ep_rews[i] = 0.0
                        # Send dummy ack for terminal packet, then read reset episode's initial obs
                        c.sendall(np.zeros(ACT_SIZE, dtype=np.float32).tobytes())
                        obs_r, _, _, _, _, _ = read_obs_packet(c)
                        next_obs[i] = obs_r
                    else:
                        next_obs[i] = obs

                rms.update(next_obs)
                cur_obs = next_obs
                total_steps += W

            # Bootstrap value & compute GAE
            with torch.no_grad():
                last_x = torch.from_numpy(rms.normalize(cur_obs)).to(device)
                next_val = policy.get_value(last_x).cpu().numpy()

            adv = np.zeros((T, W), dtype=np.float32)
            last_gae = np.zeros(W, dtype=np.float32)
            for t in reversed(range(T)):
                if t == T - 1:
                    next_non_term = 1.0 - b_done[t]
                    next_v = next_val
                else:
                    next_non_term = 1.0 - b_done[t]
                    next_v = b_val[t + 1]
                delta = b_rew[t] + args.gamma * next_v * next_non_term - b_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * next_non_term * last_gae
                adv[t] = last_gae
            ret = adv + b_val

            # Flatten batch
            f_obs = torch.from_numpy(b_obs.reshape(-1, OBS_SIZE)).to(device)
            f_act = torch.from_numpy(b_act.reshape(-1, ACT_SIZE)).to(device)
            f_logp = torch.from_numpy(b_logp.reshape(-1)).to(device)
            f_adv = torch.from_numpy(adv.reshape(-1)).to(device)
            f_ret = torch.from_numpy(ret.reshape(-1)).to(device)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            N = f_obs.shape[0]
            inds = np.arange(N)
            kl_list = []

            for _ in range(args.epochs):
                np.random.shuffle(inds)
                for start in range(0, N, args.minibatch):
                    mb = inds[start:start + args.minibatch]
                    _, new_logp, ent, new_val = policy.get_action_and_value(f_obs[mb], f_act[mb])
                    log_ratio = new_logp - f_logp[mb]
                    ratio = torch.exp(log_ratio.clamp(-10, 10))
                    with torch.no_grad():
                        kl_list.append(((ratio - 1) - log_ratio).mean().item())

                    pg1 = -f_adv[mb] * ratio
                    pg2 = -f_adv[mb] * torch.clamp(ratio, 1.0 - args.clip, 1.0 + args.clip)
                    pg_loss = torch.max(pg1, pg2).mean()
                    v_loss = 0.5 * ((new_val - f_ret[mb]) ** 2).mean()
                    ent_loss = ent.mean()
                    loss = pg_loss + 0.5 * v_loss - args.ent_coef * ent_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()

            # Logging (1 decision step = 0.10 s at 200 Hz / DecisionPeriod 20)
            mean_len = float(np.mean(recent_lens[-50:])) if recent_lens else 0.0
            mean_rew = float(np.mean(recent_rews[-50:])) if recent_rews else 0.0
            mean_hip = float(np.mean(hip_buf)) if hip_buf else 0.0
            mean_vel = float(np.mean(vel_buf)) if vel_buf else 0.0
            hip_buf.clear()
            vel_buf.clear()
            approx_kl = float(np.mean(kl_list)) if kl_list else 0.0
            cur_std = float(torch.exp(policy.log_std).mean().item())
            elapsed = time.time() - t_start

            print(f"[upd {update:03d} | steps {total_steps:6d}] ep_len={mean_len:5.1f} ({mean_len*0.1:4.2f}s) "
                  f"rew={mean_rew:+6.2f} hip_y={mean_hip:.3f}m fwd_v={mean_vel:+.2f}m/s "
                  f"kl={approx_kl:.4f} std={cur_std:.3f} t={elapsed:5.0f}s", flush=True)
            csv_writer.writerow([update, total_steps, f"{mean_len:.2f}", f"{mean_len*0.1:.3f}", f"{best_ep_len:.2f}", f"{mean_rew:.3f}", f"{mean_hip:.4f}", f"{mean_vel:.4f}", f"{approx_kl:.5f}", f"{cur_std:.4f}", f"{elapsed:.1f}"])
            csv_file.flush()

            if mean_len > best_ep_len and len(recent_lens) >= 10:
                best_ep_len = mean_len
                torch.save({
                    "state_dict": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "obs_mean": rms.mean,
                    "obs_var": rms.var,
                    "obs_count": rms.count,
                    "best_ep_len": best_ep_len,
                    "total_steps": total_steps,
                }, out_dir / "best_residual.pt")
                export_onnx(policy, rms, Path(args.out_onnx))

            if update % max(args.save_every, 1) == 0:
                torch.save({
                    "state_dict": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "obs_mean": rms.mean,
                    "obs_var": rms.var,
                    "obs_count": rms.count,
                    "best_ep_len": best_ep_len,
                    "total_steps": total_steps,
                }, out_dir / "latest_residual.pt")

        # Final export if nothing was saved yet
        if not Path(args.out_onnx).exists():
            export_onnx(policy, rms, Path(args.out_onnx))

        print(f"[train] DONE in {time.time() - t_start:.1f}s | best_ep_len={best_ep_len:.2f} decisions ({best_ep_len*0.1:.2f}s)")
    finally:
        csv_file.close()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass


if __name__ == "__main__":
    main()
