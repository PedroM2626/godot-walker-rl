import subprocess
import os
import glob
import sys
import time

def get_latest_checkpoint():
    checkpoints = glob.glob("checkpoints/walker_model_*_steps.zip")
    if not checkpoints:
        return None
    # Extract the step number from filename to find the actual latest checkpoint
    checkpoint_data = []
    for cp in checkpoints:
        basename = os.path.basename(cp)
        try:
            steps = int(basename.split("_")[2])
            checkpoint_data.append((steps, cp))
        except (IndexError, ValueError):
            continue
    if not checkpoint_data:
        return None
    checkpoint_data.sort(reverse=True)
    return checkpoint_data[0][1]

def main():
    env_bin = "./Godot Walker.exe"
    run_id = "walker_final_knee_crawler"
    mlflow_run_id = None # Let MLflow generate a new Run ID
    n_parallel = 4
    total_steps = 500000000
    
    # We want to keep running until we successfully complete the steps
    while True:
        latest_cp = get_latest_checkpoint()
        
        cmd = [
            sys.executable, "-u", "train.py",
            "--env", env_bin,
            "--run-id", run_id,
            "--n-parallel", str(n_parallel),
            "--steps", str(total_steps)
        ]
        
        if mlflow_run_id:
            cmd.extend(["--mlflow-run-id", mlflow_run_id])
        
        if latest_cp:
            print(f"[Resilient training] Found latest checkpoint: {latest_cp}. Resuming...")
            cmd.extend(["--resume", latest_cp])
        else:
            print("[Resilient training] No checkpoint found. Starting from scratch...")
            
        print(f"[Resilient training] Running command: {' '.join(cmd)}")
        
        # Start the process in unbuffered mode and stream output
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1, # Line buffered
            universal_newlines=True
        )
        
        # Stream output line by line to parent's stdout using readline to avoid buffering blocks
        while True:
            line = process.stdout.readline()
            if not line:
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            
        exit_code = process.wait()
        
        if exit_code == 0:
            print("[Resilient training] Training finished successfully with exit code 0.")
            break
        else:
            print(f"[Resilient training] Training exited with code {exit_code}. Waiting 10 seconds and resuming...")
            time.sleep(10)

if __name__ == '__main__':
    main()
