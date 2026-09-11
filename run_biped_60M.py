"""Treino resiliente do Walker bípede — teto de 60M steps TOTAIS (somados).

- Começa do zero (reward biped mudou; checkpoint legado NÃO é usado).
- Se cair (crash/energia), retoma do último checkpoints/walker_model_*_steps.zip
  e treina só o restante até 60M.
- Aborta se outro train.py já estiver rodando (evita 2 trainers no mesmo porto/GPU).
- Uso:  venv\\Scripts\\python.exe -u run_biped_60M.py   (rode 1x, deixe rodando)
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
        log("Arquivo STOP_TRAINING removido — novo treino iniciando.", fh)
    other = another_trainer_running()
    if other:
        log(f"ABORT: outro train.py já rodando (PID {other}). Mate-o antes.", fh)
        return

    while True:
        if os.path.exists(STOP_FILE):
            log("STOP_TRAINING detectado — encerrando sem retomar.", fh)
            return
        cp, done_steps = latest_checkpoint()
        remaining = TOTAL_STEPS - done_steps
        if remaining <= 0:
            log(f"DONE: {done_steps} >= {TOTAL_STEPS} steps totais.", fh)
            return

        cmd = [sys.executable, "-u", "train.py",
               "--env", ENV_BIN, "--run-id", RUN_ID,
               "--n-parallel", str(N_PARALLEL), "--steps", str(remaining)]
        if cp:
            log(f"Retomando de {cp} ({done_steps} steps). Faltam {remaining}.", fh)
            cmd += ["--resume", cp]
        else:
            log(f"Iniciando do zero. Meta total: {TOTAL_STEPS}.", fh)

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
            # train.py saiu 0 = completou os steps pedidos neste leg.
            # Recomputa; se ainda faltar (arredondamento), o loop continua.
            _, done2 = latest_checkpoint()
            if TOTAL_STEPS - done2 <= 0:
                log("DONE: meta de 60M atingida.", fh)
                return
            log(f"Leg terminou (exit 0) mas faltam {TOTAL_STEPS - done2}. Continuando...", fh)
        else:
            log(f"train.py saiu com código {code}. Reiniciando em 15s...", fh)
            time.sleep(15)


if __name__ == "__main__":
    main()
