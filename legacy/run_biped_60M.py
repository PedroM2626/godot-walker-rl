"""Resilient biped Walker training, capped at 60M TOTAL steps (summed).

- Starts from scratch (biped reward changed; the legacy checkpoint is NOT used).
- If it dies (crash/power), resumes from the latest checkpoints/walker_model_*_steps.zip
  and trains only the remainder up to 60M.
- Aborts if another train.py is running (avoids 2 trainers on the same port/GPU).
- Usage: venv\\Scripts\\python.exe -u run_biped_60M.py   (run once, leave it running)
- Log:  training_biped_60M.log
"""
import glob
import os
import re
import subprocess
import sys
import time

TOTAL_STEPS = 60_000_000
ENV_BIN = r".\GodotWalker_train.exe"
RUN_ID = "walker_biped_60M"
N_PARALLEL = 4
LOG_FILE = "training_biped_60M.log"


def another_trainer_running() -> int | None:
    try:
        import psutil
    except ImportError:
        return None
    me = os.getpid()
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
        except Exception:
            continue
        if p.info["pid"] != me and "train.py" in cmd and "run_biped_60M" not in cmd:
            return p.info["pid"]
    return None


def latest_checkpoint() -> tuple[str | None, int]:
    cps = glob.glob(os.path.join("checkpoints", "walker_model_*_steps.zip"))
    best = (None, 0)
    for cp in cps:
        m = re.search(r"walker_model_(\d+)_steps\.zip$", os.path.basename(cp))
        if m:
            steps = int(m.group(1))
            if steps > best[1]:
                best = (cp, steps)
    return best


def log(msg: str, fh) -> None:
    line = f"[wrapper {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    fh.write(line + "\n")
    fh.flush()


STOP_FILE = "STOP_TRAINING"


def main() -> None:
    fh = open(LOG_FILE, "a", buffering=1)
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
        log("STOP_TRAINING file removed, starting a new training run.", fh)
    other = another_trainer_running()
    if other:
        log(f"ABORT: another train.py is running (PID {other}). Kill it first.", fh)
        return

    while True:
        if os.path.exists(STOP_FILE):
            log("STOP_TRAINING detected, exiting without resuming.", fh)
            return
        cp, done_steps = latest_checkpoint()
        remaining = TOTAL_STEPS - done_steps
        if remaining <= 0:
            log(f"DONE: {done_steps} >= {TOTAL_STEPS} total steps.", fh)
            return

        cmd = [sys.executable, "-u", "train.py",
               "--env", ENV_BIN, "--run-id", RUN_ID,
               "--n-parallel", str(N_PARALLEL), "--steps", str(remaining)]
        if cp:
            log(f"Resuming from {cp} ({done_steps} steps). {remaining} left.", fh)
            cmd += ["--resume", cp]
        else:
            log(f"Starting from scratch. Total goal: {TOTAL_STEPS}.", fh)

        log("CMD: " + " ".join(cmd), fh)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            fh.write(line)
            fh.flush()
        code = proc.wait()
        if code == 0:
            # train.py exited 0 = completed the steps requested for this leg.
            # Recompute; if steps are still missing (rounding), the loop continues.
            _, done2 = latest_checkpoint()
            if TOTAL_STEPS - done2 <= 0:
                log("DONE: 60M goal reached.", fh)
                return
            log(f"Leg finished (exit 0) but {TOTAL_STEPS - done2} steps remain. Continuing...", fh)
        else:
            log(f"train.py exited with code {code}. Restarting in 15s...", fh)
            time.sleep(15)


if __name__ == "__main__":
    main()
