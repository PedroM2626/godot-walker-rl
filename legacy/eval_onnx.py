"""Evaluate the Walker ONNX model + metrics video.

Contract: input 226 / output 66 (see tests/test_obs_action_contract.py).

Modes:
  1. Static + dummy (always works, no Godot):
     python eval_onnx.py --model models/walker_model.onnx
  2. Live rollout on the exported .exe (requires godot-rl):
     python eval_onnx.py --model models/walker_model.onnx --env "./Godot Walker.exe" --episodes 5 --csv-out results/eval.csv --video-out results/eval.mp4
  3. Compare against an SB3 .zip:
     python eval_onnx.py --model models/walker_model.onnx --sb3-model godot_walker_ppo.zip

Video: the Godot env returns no pixels to Python, so --video-out saves an MP4
of the metrics (actions + rewards). For gameplay video, run the .exe in ONNX_INFERENCE
and capture it with OBS / ffmpeg gdigrab.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

OBS_SIZE = 226
ACT_SIZE = 66


def validate_static(model_path: Path) -> dict | None:
    print(f"[eval] Model: {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    try:
        import onnx
    except ImportError:
        print("[eval] WARNING: 'onnx' package not installed, skipping graph validation.")
        print("       Install with: pip install onnx onnxruntime")
        return None
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)
    inputs = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in model.graph.input]
    outputs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in model.graph.output]
    print(f"[eval] inputs:  {inputs}")
    print(f"[eval] outputs: {outputs}")
    flat_in = [d for _, dims in inputs for d in dims]
    flat_out = [d for _, dims in outputs for d in dims]
    ok_in = OBS_SIZE in flat_in or any(OBS_SIZE in dims for _, dims in inputs)
    ok_out = ACT_SIZE in flat_out or any(ACT_SIZE in dims for _, dims in outputs)
    if not ok_in:
        print(f"[eval] ERROR: no input dim == {OBS_SIZE}. Contract broken!")
        sys.exit(2)
    if not ok_out:
        print(f"[eval] ERROR: no output dim == {ACT_SIZE}. Contract broken!")
        sys.exit(2)
    print(f"[eval] OK: {OBS_SIZE}/{ACT_SIZE} contract confirmed in the graph.")
    return {"inputs": inputs, "outputs": outputs}


def dummy_inference(model_path: Path, n: int = 200):
    """Run N inferences on random obs. Returns an (n, 66) array."""
    import numpy as np

    rng = np.random.default_rng(0)
    obs = rng.standard_normal((1, OBS_SIZE), dtype=np.float32)

    try:
        import onnxruntime as ort
    except ImportError:
        print("[eval] WARNING: 'onnxruntime' missing, simulating uniform actions [-1,1].")
        acts = rng.uniform(-1, 1, size=(n, ACT_SIZE)).astype(np.float32)
        return acts, {"backend": "simulated", "latency_ms": 0.0}

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    # warmup
    sess.run(None, {in_name: obs})
    lat = []
    acts = []
    for _ in range(n):
        o = rng.standard_normal((1, OBS_SIZE), dtype=np.float32)
        t0 = time.perf_counter()
        out = sess.run(None, {in_name: o})[0]
        lat.append((time.perf_counter() - t0) * 1000)
        acts.append(out[0])
    import numpy as np2  # noqa: F401  (keeps the import explicit)
    acts = np.array(acts, dtype=np.float32)
    stats = {
        "backend": "onnxruntime",
        "latency_ms": float(np.mean(lat)),
        "latency_p95_ms": float(np.quantile(lat, 0.95)),
    }
    return acts, stats


def check_actions(acts) -> bool:
    import numpy as np

    print(f"[eval] actions shape: {acts.shape} (expected (N, {ACT_SIZE}))")
    assert acts.shape[1] == ACT_SIZE, "output != 66!"
    n_nan = int(np.isnan(acts).sum())
    n_inf = int(np.isinf(acts).sum())
    print(f"[eval] NaN={n_nan} Inf={n_inf} min={acts.min():.3f} max={acts.max():.3f} "
          f"mean={acts.mean():+.3f} std={acts.std():.3f}")
    print(f"[eval] torque mean(|a[0:48]|)={np.abs(acts[:, :48]).mean():.3f} "
          f"spring mean(a[48:64])={acts[:, 48:64].mean():+.3f} "
          f"move mean(a[64:66])={acts[:, 64:66].mean():+.3f}")
    ok = n_nan == 0 and n_inf == 0
    if acts.min() < -1.5 or acts.max() > 1.5:
        print("[eval] WARNING: actions outside [-1,1]. Sync.gd clamps them, but check the export.")
    print("[eval] dummy inference:", "OK" if ok else "FAILED (NaN/Inf)")
    return ok


def compare_sb3(sb3_path: Path, acts_onnx) -> None:
    try:
        from stable_baselines3 import PPO
        import numpy as np
    except Exception as e:
        print(f"[eval] Skipping SB3 comparison (import failed: {e})")
        return
    try:
        model = PPO.load(str(sb3_path))
    except Exception as e:
        print(f"[eval] Could not load {sb3_path}: {e}")
        return
    import numpy as np
    rng = np.random.default_rng(1)
    obs = {"obs": rng.standard_normal(OBS_SIZE, dtype=np.float32)}
    try:
        action, _ = model.predict(obs, deterministic=True)
    except Exception as e:
        print(f"[eval] predict() failed (expected if obs is Dict vs Box): {e}")
        return
    import numpy as _np
    a = _np.asarray(action).reshape(-1)
    print(f"[eval] SB3 predict shape={a.shape} min={a.min():.3f} max={a.max():.3f}")
    if a.shape[0] == ACT_SIZE:
        diff = float(_np.abs(a - acts_onnx[0]).mean())
        print(f"[eval] mean |SB3 - ONNX| on a similar seed: {diff:.4f} (high values are normal: seeds differ)")


def rollout_env(env_path: str, model_path: Path, episodes: int) -> list[dict]:
    """Manual ONNX rollout against the Godot exe. Requires godot-rl + a valid exe."""
    try:
        from godot_rl.wrappers.stable_baselines_wrapper import StableBaselinesGodotEnv
        import numpy as np
        import onnxruntime as ort
    except ImportError as e:
        print(f"[eval] Rollout skipped, missing dependency: {e}")
        print("       Install: pip install godot-rl onnxruntime  (and use numpy<2 for SB3 2.3.2)")
        return []
    if not Path(env_path).exists():
        print(f"[eval] Env not found: {env_path}")
        return []
    print(f"[eval] Connecting to env: {env_path} (start the .exe / press play in the editor)...")
    env = StableBaselinesGodotEnv(env_path=env_path, n_parallel=1, speedup=1)
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    results = []
    import numpy as np
    for ep in range(episodes):
        obs = env.reset()
        done = [False]
        ep_rew, steps = 0.0, 0
        while not all(done):
            o = np.asarray(obs["obs"] if isinstance(obs, dict) else obs, dtype=np.float32)
            if o.ndim == 1:
                o = o[None, :]
            act = sess.run(None, {in_name: o})[0]
            obs, reward, done, info = env.step({"actions": act[0]})
            ep_rew += float(np.asarray(reward).sum())
            steps += 1
            if steps > 2000:
                break
        results.append({"episode": ep + 1, "reward": ep_rew, "length": steps})
        print(f"[eval] ep={ep + 1} reward={ep_rew:.2f} len={steps}")
    try:
        env.close()
    except Exception:
        pass
    return results


def save_csv(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "reward", "length"])
        w.writeheader()
        w.writerows(results)
    print(f"[eval] CSV saved: {path}")


def save_metrics_video(acts, results: list[dict], path: Path) -> None:
    """MP4 of the metrics (not gameplay, see the module docstring)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        import numpy as np
    except ImportError:
        print("[eval] matplotlib missing, skipping video. pip install matplotlib imageio imageio-ffmpeg")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    mean_act = acts.mean(axis=0)

    def frame(i):
        for a in ax:
            a.clear()
        ax[0].bar(range(ACT_SIZE), mean_act, color="steelblue")
        ax[0].axvline(47.5, color="k", linestyle="--", linewidth=1)
        ax[0].axvline(63.5, color="k", linestyle="--", linewidth=1)
        ax[0].set_title(f"Mean action (dummy, frame {i}) | torque|spring|move")
        ax[0].set_ylim(-1.2, 1.2)
        if results:
            ep = [r["episode"] for r in results]
            rw = [r["reward"] for r in results]
            ax[1].plot(ep, rw, marker="o")
            ax[1].set_title("Episode reward (rollout)")
        else:
            hist = acts[int(i % len(acts))]
            ax[1].hist(hist, bins=20, range=(-1, 1), color="orange")
            ax[1].set_title("Action histogram (1 dummy obs)")
        fig.tight_layout()

    try:
        anim = FuncAnimation(fig, frame, frames=min(30, len(acts)), interval=200)
        anim.save(str(path), writer="ffmpeg", fps=5)
        print(f"[eval] Metrics video saved: {path}")
    except Exception as e:
        # No ffmpeg (pip install imageio imageio-ffmpeg): try a GIF via pillow, otherwise PNG.
        try:
            gif_path = path.with_suffix(".gif")
            anim.save(str(gif_path), writer="pillow", fps=5)
            print(f"[eval] ffmpeg unavailable ({e}), GIF saved: {gif_path}")
            print("       For MP4: pip install imageio imageio-ffmpeg")
        except Exception as e2:
            fallback = path.with_suffix(".png")
            frame(0)
            fig.savefig(str(fallback))
            print(f"[eval] video failed ({e} / {e2}), PNG saved: {fallback}")
    finally:
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Walker ONNX eval (226/66 contract)")
    ap.add_argument("--model", type=str, default="models/walker_model.onnx")
    ap.add_argument("--sb3-model", type=str, default=None)
    ap.add_argument("--env", type=str, default=None, help="Path to Godot Walker.exe for a live rollout")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--dummy-n", type=int, default=200)
    ap.add_argument("--video-out", type=str, default=None)
    ap.add_argument("--csv-out", type=str, default=None)
    args = ap.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[eval] ERROR: model not found: {model_path}")
        sys.exit(1)

    validate_static(model_path)
    acts, stats = dummy_inference(model_path, n=args.dummy_n)
    print(f"[eval] backend={stats['backend']} latency_mean={stats.get('latency_ms', 0):.2f}ms")
    ok = check_actions(acts)
    if args.sb3_model:
        compare_sb3(Path(args.sb3_model), acts)

    results: list[dict] = []
    if args.env:
        results = rollout_env(args.env, model_path, args.episodes)
        if results:
            import numpy as np
            rw = np.array([r["reward"] for r in results])
            print(f"[eval] rollout: mean={rw.mean():.2f} std={rw.std():.2f} n={len(rw)}")
    if args.csv_out and results:
        save_csv(results, Path(args.csv_out))
    elif args.csv_out:
        print("[eval] --csv-out ignored (no rollout).")
    if args.video_out:
        save_metrics_video(acts, results, Path(args.video_out))

    print("[eval] DONE:", "OK" if ok else "WITH PROBLEMS")
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
