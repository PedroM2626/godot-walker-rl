"""Controlled Ablation Trainer for Godot Walker (Jolt 200 Hz + 3x3 Implicit PD + 243 obs / 39 act).

Supports two direct-policy (NO frozen Unity anchor) experimental arms:
  1. --mode scratch : Pure PPO trained from random orthogonal weights.
  2. --mode distill : Behavioral Cloning from our best 3.5M (Unity + Residual) teacher,
                      followed by unconstrained free PPO fine-tuning.

Either arm can be continued with --resume <checkpoint.pt> (skips BC; --total-steps is the
cumulative target). Outputs then default to <checkpoint>_resumed.*, so the original
ablation artifacts are not overwritten.

Both arms use the EXACT same environment, physics, reward, network size, and PPO budget
for a fair, scientifically rigorous comparison against the Residual PPO baseline.
"""
import argparse
import copy
import csv
import math
import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

OBS_SIZE = 243
ACT_SIZE = 39
SEND_FLOATS = OBS_SIZE + ACT_SIZE + 4
SEND_BYTES = SEND_FLOATS * 4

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
PROJECT_DIR = Path(__file__).resolve().parents[1]


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x: np.ndarray):
        x = np.asarray(x, dtype=np.float64)
        bm, bv, bc = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean = self.mean + delta * bc / tot
        M2 = self.var * self.count + bv * bc + np.square(delta) * self.count * bc / tot
        self.var = M2 / tot
        self.count = tot

    def normalize(self, x: np.ndarray, clip: float = 5.0) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-6), -clip, clip).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_SIZE, act_dim=ACT_SIZE, hidden=128, init_log_std=-1.2):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        for idx, g in ((0, math.sqrt(2)), (2, math.sqrt(2)), (4, 0.01)):
            nn.init.orthogonal_(self.actor[idx].weight, gain=g)
            nn.init.zeros_(self.actor[idx].bias)

        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for idx, g in ((0, math.sqrt(2)), (2, math.sqrt(2)), (4, 1.0)):
            nn.init.orthogonal_(self.critic[idx].weight, gain=g)
            nn.init.zeros_(self.critic[idx].bias)

        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    def get_value(self, x):
        return self.critic(x).squeeze(-1)

    def get_action_and_value(self, x, action=None, deterministic=False):
        mean = torch.tanh(self.actor(x))
        std = torch.exp(self.log_std.clamp(-3.0, 0.0))
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1)


class ExportablePolicy(nn.Module):
    def __init__(self, actor: nn.Module, mean: np.ndarray, std: np.ndarray, clip: float = 5.0):
        super().__init__()
        self.actor = actor
        self.register_buffer("obs_mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("obs_std", torch.tensor(std, dtype=torch.float32))
        self.clip = clip

    def forward(self, obs_0):
        x = torch.clamp((obs_0 - self.obs_mean) / self.obs_std, -self.clip, self.clip)
        return torch.tanh(self.actor(x))


def export_onnx(policy: ActorCritic, rms: RunningMeanStd, out_path: Path):
    import onnx
    import onnxruntime as ort

    std = np.sqrt(rms.var + 1e-6).astype(np.float32)
    wrapper = ExportablePolicy(copy.deepcopy(policy.actor).cpu(), rms.mean.astype(np.float32), std).cpu().eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        torch.zeros(1, OBS_SIZE, dtype=torch.float32),
        str(out_path),
        input_names=["obs_0"],
        output_names=["actions"],
        dynamic_axes={"obs_0": {0: "batch"}, "actions": {0: "batch"}},
        opset_version=13,
    )
    m = onnx.load(str(out_path))
    onnx.checker.check_model(m)
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"obs_0": np.zeros((1, OBS_SIZE), dtype=np.float32)})[0]
    assert y.shape == (1, ACT_SIZE) and np.isfinite(y).all()
    print(f"[export] Validated {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB) range=[{y.min():.3f}, {y.max():.3f}]", flush=True)


def recv_exact(conn: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = conn.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError("Worker socket closed")
        buf.extend(chunk)
    return bytes(buf)


def read_packet(conn: socket.socket):
    arr = np.frombuffer(recv_exact(conn, SEND_BYTES), dtype=np.float32)
    obs = np.nan_to_num(arr[:OBS_SIZE], nan=0.0, posinf=10.0, neginf=-10.0).copy()
    base_act = arr[OBS_SIZE:OBS_SIZE + ACT_SIZE].copy()
    rew = float(arr[OBS_SIZE + ACT_SIZE])
    done = bool(arr[OBS_SIZE + ACT_SIZE + 1] > 0.5)
    hip_y = float(arr[OBS_SIZE + ACT_SIZE + 2])
    fwd_v = float(arr[OBS_SIZE + ACT_SIZE + 3])
    return obs, base_act, rew, done, hip_y, fwd_v


def launch_workers(n_workers: int, base_port: int, direct_policy: bool):
    servers, procs, conns = [], [], []
    for i in range(n_workers):
        port = base_port + i
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", port))
        srv.listen(1)
        srv.settimeout(60.0)
        servers.append(srv)

        cmd = [GODOT_EXE, "--headless", "--path", str(PROJECT_DIR), "--", "--train", "--port", str(port), "--time-scale", "1.0"]
        if direct_policy:
            cmd.append("--direct-policy")
        else:
            cmd.extend(["--residual-scale", "1.0"])
        procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

    print(f"[ablation] Launched {n_workers} workers (direct={direct_policy}) on ports {base_port}..{base_port + n_workers - 1}", flush=True)
    for srv in servers:
        conn, _ = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.settimeout(30.0)
        conns.append(conn)
        srv.close()
    print(f"[ablation] All {n_workers} workers connected!", flush=True)
    return procs, conns


def close_workers(procs, conns):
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


def collect_teacher_bc_and_train(policy: ActorCritic, rms: RunningMeanStd, device, base_port: int, n_samples: int = 12000):
    """Collect real (obs, clip(a_unity + a_residual, -1, 1)) pairs from our 3.5M teacher and BC-train policy."""
    import onnxruntime as ort

    res_path = PROJECT_DIR / "models" / "residual_delta.onnx"
    assert res_path.exists(), f"Missing teacher residual ONNX: {res_path}"
    sess = ort.InferenceSession(str(res_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    W = 12
    procs, conns = launch_workers(W, base_port, direct_policy=False)
    obs_list, act_list = [], []
    try:
        # Read initial packets
        cur = [read_packet(c) for c in conns]
        while len(obs_list) < n_samples:
            obs_batch = np.stack([p[0] for p in cur], axis=0).astype(np.float32)
            # Run teacher residual with small noise to broaden state coverage (DAgger-lite)
            deltas = np.zeros((W, ACT_SIZE), dtype=np.float32)
            for i in range(W):
                d = sess.run(None, {in_name: obs_batch[i:i + 1]})[0][0]
                if np.random.rand() < 0.7:
                    obs_list.append(cur[i][0])
                    act_list.append(np.clip(cur[i][1] + d, -1.0, 1.0))
                deltas[i] = d + np.random.normal(0.0, 0.04, size=ACT_SIZE).astype(np.float32)
                conns[i].sendall(deltas[i].tobytes())
            nxt = []
            for i, c in enumerate(conns):
                pkt = read_packet(c)
                if pkt[3]:  # done
                    c.sendall(np.zeros(ACT_SIZE, dtype=np.float32).tobytes())
                    pkt = read_packet(c)
                nxt.append(pkt)
            cur = nxt
    finally:
        close_workers(procs, conns)

    X = np.asarray(obs_list[:n_samples], dtype=np.float32)
    Y = np.asarray(act_list[:n_samples], dtype=np.float32)
    rms.update(X)
    Xn = torch.from_numpy(rms.normalize(X)).to(device)
    Yt = torch.from_numpy(Y).to(device)

    opt = optim.Adam(policy.actor.parameters(), lr=1e-3)
    N = Xn.shape[0]
    bs = 256
    for ep in range(40):
        perm = torch.randperm(N, device=device)
        tot = 0.0
        for s in range(0, N, bs):
            idx = perm[s:s + bs]
            pred = torch.tanh(policy.actor(Xn[idx]))
            loss = ((pred - Yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * idx.shape[0]
        if (ep + 1) in (1, 10, 20, 40):
            print(f"[BC ep {ep + 1:02d}/40] mse={tot / N:.5f} (samples={N})", flush=True)

    bc_onnx = PROJECT_DIR / "models" / "free_distilled_bc.onnx"
    export_onnx(policy, rms, bc_onnx)


def load_checkpoint(path: Path, policy: ActorCritic, rms: RunningMeanStd, device) -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "obs_mean" not in ckpt or ckpt["state_dict"]["actor.4.weight"].shape[0] != ACT_SIZE:
        raise ValueError(f"{path} is not a train_ablation.py checkpoint")
    policy.load_state_dict(ckpt["state_dict"])
    rms.mean = np.asarray(ckpt["obs_mean"], dtype=np.float64)
    rms.var = np.asarray(ckpt["obs_var"], dtype=np.float64)
    # Older checkpoints did not store the count: one observation per env step is a close estimate
    rms.count = float(ckpt.get("obs_count", max(ckpt.get("total_steps", 0), 1)))
    return ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["scratch", "distill"], required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--port", type=int, default=11040)
    ap.add_argument("--steps-per-worker", type=int, default=256)
    ap.add_argument("--total-steps", type=int, default=500000, help="Cumulative step target (includes steps already in a --resume checkpoint)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent-coef", type=float, default=0.0005)
    ap.add_argument("--act-l2", type=float, default=0.0005)
    ap.add_argument("--bc-samples", type=int, default=12000)
    ap.add_argument("--critic-warmup-updates", type=int, default=0, help="Updates with Actor frozen to warm up Critic V(s) before freeing Actor")
    ap.add_argument("--resume", type=str, default=None, help="Checkpoint .pt (from this script) to continue; use the same --mode it was trained with")
    ap.add_argument("--out-onnx", type=str, default=None, help="Optional custom output ONNX path")
    ap.add_argument("--log-csv", type=str, default=None, help="Optional custom CSV log path")
    ap.add_argument("--ckpt-name", type=str, default=None, help="Optional custom checkpoint filename in Training/")
    ap.add_argument("--godot", type=str, default=None, help="Path to Godot 4.5+ Mono console executable (or set GODOT_EXE env var)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.resume and not Path(args.resume).is_file():
        ap.error(f"--resume checkpoint not found: {args.resume}")

    global GODOT_EXE
    GODOT_EXE = resolve_godot_exe(args.godot)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ablation] mode={args.mode} device={device} total_steps={args.total_steps} workers={args.workers} seed={args.seed}", flush=True)

    policy = ActorCritic().to(device)
    rms = RunningMeanStd((OBS_SIZE,))

    ckpt = None
    if args.resume:
        resume_path = Path(args.resume)
        ckpt = load_checkpoint(resume_path, policy, rms, device)
        if int(ckpt.get("total_steps", 0)) >= args.total_steps:
            ap.error(f"checkpoint already has {ckpt['total_steps']} steps; --total-steps must be larger")
        stem = resume_path.stem if resume_path.stem.endswith("_resumed") else f"{resume_path.stem}_resumed"
        out_onnx = Path(args.out_onnx) if args.out_onnx else (PROJECT_DIR / "models" / f"{stem}.onnx")
        log_csv = Path(args.log_csv) if args.log_csv else (PROJECT_DIR / "Training" / f"{stem}_log.csv")
        ckpt_name = args.ckpt_name or f"{stem}.pt"
    elif args.mode == "distill":
        collect_teacher_bc_and_train(policy, rms, device, args.port + 100, args.bc_samples)
        # Tighter initial exploration around distilled 3.5M gait
        with torch.no_grad():
            policy.log_std.fill_(-1.8)
        out_onnx = Path(args.out_onnx) if args.out_onnx else (PROJECT_DIR / "models" / "free_distilled_policy.onnx")
        log_csv = Path(args.log_csv) if args.log_csv else (PROJECT_DIR / "Training" / "ablation_distilled_log.csv")
        ckpt_name = args.ckpt_name or "best_distilled.pt"
    else:
        out_onnx = Path(args.out_onnx) if args.out_onnx else (PROJECT_DIR / "models" / "scratch_policy.onnx")
        log_csv = Path(args.log_csv) if args.log_csv else (PROJECT_DIR / "Training" / "ablation_scratch_log.csv")
        ckpt_name = args.ckpt_name or "best_scratch.pt"

    actor_optimizer = optim.Adam(list(policy.actor.parameters()) + [policy.log_std], lr=args.lr, eps=1e-5)
    critic_optimizer = optim.Adam(policy.critic.parameters(), lr=max(args.lr * 3.0, 3e-4), eps=1e-5)
    if ckpt is not None:
        if "actor_optimizer" in ckpt:
            actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
            critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
            # Keep the learning rate requested on the command line
            for g in actor_optimizer.param_groups:
                g["lr"] = args.lr
            for g in critic_optimizer.param_groups:
                g["lr"] = max(args.lr * 3.0, 3e-4)
        else:
            print("[ablation] Checkpoint has no optimizer state: Adam moments start from zero", flush=True)
        print(f"[ablation] RESUMED from {args.resume}: total_steps={ckpt.get('total_steps', 0)} best_ep_len={ckpt.get('best_ep_len', 0.0):.2f}", flush=True)

    log_csv.parent.mkdir(parents=True, exist_ok=True)
    append_log = ckpt is not None and log_csv.exists() and log_csv.stat().st_size > 0
    csv_f = open(log_csv, "a" if append_log else "w", newline="")
    writer = csv.writer(csv_f)
    if not append_log:
        writer.writerow(["update", "total_steps", "mean_ep_len", "mean_ep_sec", "best_ep_len", "mean_ep_rew", "mean_hip_y", "mean_fwd_vel", "kl", "std", "elapsed_s"])

    procs, conns = launch_workers(args.workers, args.port, direct_policy=True)
    try:
        cur_obs = np.zeros((args.workers, OBS_SIZE), dtype=np.float32)
        for i, c in enumerate(conns):
            cur_obs[i] = read_packet(c)[0]
        if args.mode == "scratch":
            rms.update(cur_obs)

        T, W = args.steps_per_worker, args.workers
        ep_lens = np.zeros(W, dtype=np.int32)
        ep_rews = np.zeros(W, dtype=np.float32)
        recent_lens, recent_rews, hip_buf, vel_buf = [], [], [], []
        best_ep_len = float(ckpt.get("best_ep_len", 0.0)) if ckpt else 0.0
        total_steps = int(ckpt.get("total_steps", 0)) if ckpt else 0
        update = 0
        t0 = time.time()

        while total_steps < args.total_steps:
            update += 1
            b_obs = np.zeros((T, W, OBS_SIZE), dtype=np.float32)
            b_act = np.zeros((T, W, ACT_SIZE), dtype=np.float32)
            b_logp = np.zeros((T, W), dtype=np.float32)
            b_rew = np.zeros((T, W), dtype=np.float32)
            b_done = np.zeros((T, W), dtype=np.float32)
            b_val = np.zeros((T, W), dtype=np.float32)

            for t in range(T):
                no = rms.normalize(cur_obs)
                b_obs[t] = no
                with torch.no_grad():
                    a, lp, _, v = policy.get_action_and_value(torch.from_numpy(no).to(device))
                a_np = a.cpu().numpy().astype(np.float32)
                b_act[t], b_logp[t], b_val[t] = a_np, lp.cpu().numpy(), v.cpu().numpy()

                for i, c in enumerate(conns):
                    c.sendall(a_np[i].tobytes())

                nxt = np.zeros((W, OBS_SIZE), dtype=np.float32)
                for i, c in enumerate(conns):
                    obs, _, rew, done, hip_y, fwd_v = read_packet(c)
                    r_tot = rew - args.act_l2 * float(np.mean(np.square(a_np[i])))
                    b_rew[t, i] = r_tot
                    b_done[t, i] = 1.0 if done else 0.0
                    ep_lens[i] += 1
                    ep_rews[i] += r_tot
                    hip_buf.append(hip_y)
                    vel_buf.append(fwd_v)
                    if done:
                        recent_lens.append(int(ep_lens[i]))
                        recent_rews.append(float(ep_rews[i]))
                        ep_lens[i] = 0
                        ep_rews[i] = 0.0
                        c.sendall(np.zeros(ACT_SIZE, dtype=np.float32).tobytes())
                        nxt[i] = read_packet(c)[0]
                    else:
                        nxt[i] = obs
                # Keep BC observation normalization frozen in distill mode (prevents covariate shift!)
                if args.mode != "distill":
                    rms.update(nxt)
                cur_obs = nxt
                total_steps += W

            with torch.no_grad():
                nv = policy.get_value(torch.from_numpy(rms.normalize(cur_obs)).to(device)).cpu().numpy()
            adv = np.zeros((T, W), dtype=np.float32)
            gae = np.zeros(W, dtype=np.float32)
            for t in reversed(range(T)):
                nnt = 1.0 - b_done[t]
                vv = nv if t == T - 1 else b_val[t + 1]
                gae = (b_rew[t] + args.gamma * vv * nnt - b_val[t]) + args.gamma * args.gae_lambda * nnt * gae
                adv[t] = gae
            ret = adv + b_val

            f_obs = torch.from_numpy(b_obs.reshape(-1, OBS_SIZE)).to(device)
            f_act = torch.from_numpy(b_act.reshape(-1, ACT_SIZE)).to(device)
            f_lp = torch.from_numpy(b_logp.reshape(-1)).to(device)
            f_adv = torch.from_numpy(adv.reshape(-1)).to(device)
            f_ret = torch.from_numpy(ret.reshape(-1)).to(device)
            f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

            N = f_obs.shape[0]
            inds = np.arange(N)
            kls = []
            is_warmup = update <= args.critic_warmup_updates
            for _ in range(args.epochs):
                np.random.shuffle(inds)
                for s in range(0, N, args.minibatch):
                    mb = inds[s:s + args.minibatch]
                    _, nlp, ent, nv_pred = policy.get_action_and_value(f_obs[mb], f_act[mb])
                    v_loss = 0.5 * ((nv_pred - f_ret[mb]) ** 2).mean()
                    if is_warmup:
                        critic_optimizer.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(policy.critic.parameters(), 0.5)
                        critic_optimizer.step()
                    else:
                        lr_t = nlp - f_lp[mb]
                        ratio = torch.exp(lr_t.clamp(-10, 10))
                        with torch.no_grad():
                            kls.append(((ratio - 1) - lr_t).mean().item())
                        pg1 = -f_adv[mb] * ratio
                        pg2 = -f_adv[mb] * torch.clamp(ratio, 1 - args.clip, 1 + args.clip)
                        pg_loss = torch.max(pg1, pg2).mean() - args.ent_coef * ent.mean()
                        actor_optimizer.zero_grad()
                        critic_optimizer.zero_grad()
                        (pg_loss + 0.5 * v_loss).backward()
                        nn.utils.clip_grad_norm_(policy.actor.parameters(), 0.5)
                        nn.utils.clip_grad_norm_(policy.critic.parameters(), 0.5)
                        actor_optimizer.step()
                        critic_optimizer.step()

            ml = float(np.mean(recent_lens[-50:])) if recent_lens else 0.0
            mr = float(np.mean(recent_rews[-50:])) if recent_rews else 0.0
            mh = float(np.mean(hip_buf)) if hip_buf else 0.0
            mv = float(np.mean(vel_buf)) if vel_buf else 0.0
            hip_buf.clear(); vel_buf.clear()
            kl = float(np.mean(kls)) if kls else 0.0
            sd = float(torch.exp(policy.log_std).mean().item())
            el = time.time() - t0
            tag = " [WARM]" if is_warmup else ""
            print(f"[{args.mode}{tag} upd {update:03d} | {total_steps:6d}] ep_len={ml:5.1f} ({ml*0.1:4.2f}s) rew={mr:+6.2f} hip_y={mh:.3f}m fwd_v={mv:+.2f}m/s kl={kl:.4f} std={sd:.3f} t={el:5.0f}s", flush=True)
            writer.writerow([update, total_steps, f"{ml:.2f}", f"{ml*0.1:.3f}", f"{best_ep_len:.2f}", f"{mr:.3f}", f"{mh:.4f}", f"{mv:.4f}", f"{kl:.5f}", f"{sd:.4f}", f"{el:.1f}"])
            csv_f.flush()

            if not is_warmup and ml > best_ep_len and len(recent_lens) >= 10:
                best_ep_len = ml
                torch.save({"state_dict": policy.state_dict(), "obs_mean": rms.mean, "obs_var": rms.var, "obs_count": rms.count,
                            "actor_optimizer": actor_optimizer.state_dict(), "critic_optimizer": critic_optimizer.state_dict(),
                            "best_ep_len": best_ep_len, "total_steps": total_steps}, PROJECT_DIR / "Training" / ckpt_name)
                export_onnx(policy, rms, out_onnx)

        print(f"[ablation {args.mode}] DONE in {time.time() - t0:.1f}s | best_ep_len={best_ep_len:.2f} ({best_ep_len*0.1:.2f}s)", flush=True)
    finally:
        csv_f.close()
        close_workers(procs, conns)


if __name__ == "__main__":
    main()
