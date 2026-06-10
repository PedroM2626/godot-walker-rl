# Godot Walker (Knee-Walker RL Agent)

This project features a 15-joint 3D humanoid ragdoll trained to navigate towards a dynamic target using Reinforcement Learning (PPO) in Godot 4. 

The agent utilizes a hybrid **"Knee-Walker"** architecture: it relies on a local PD Controller to convert neural network target angles into realistic muscle torques, combined with a global movement heuristic (hip forces) that allows it to expertly drag its knees towards the target without tipping over.

## Architecture Highlights
- **PD Controller:** Ensures smooth and physically stable joint movements (kp = 100, kd = 20).
- **Action Space:** 47 continuous actions (45 for joint target angles, 2 for global directional boosts).
- **Observation Space:** 226 continuous values (local transforms and velocities for all body parts, plus target vector).
- **Environment:** Godot 4.2+ with `godot-rl` plugin for the Godot-Python bridge.

## MLOps & Reproducibility
The project strictly adheres to MLOps principles using **MLflow**:
- All training runs, hyperparameter configurations, and metrics (`ep_rew_mean`, `ep_len_mean`) were logged locally.
- The final trained agent (`42M` steps) has been exported to `.onnx` and is registered as an artifact in MLflow.
- A `Dockerfile` and `requirements.txt` are provided to ensure a consistent training environment across different OS setups.

### Viewing MLflow Logs
To view the training graphs and artifacts, start the MLflow server:
```bash
mlflow ui
```
Then navigate to `http://localhost:5000` in your browser.

## Running Inference (Playing the Game)
The best model has already been converted to ONNX and placed in the project folder (`models/walker_model.onnx`).
To see the agent in action:
1. Open the project in Godot 4.
2. Ensure the Sync node is set to use the ONNX model instead of waiting for a Python connection.
3. Click "Play". The agent will instantly load its brain and start chasing the red target block!

## Training (Docker)
To resume or restart training using the reproducible Docker container:
```bash
docker build -t godot-walker-rl .
docker run -it -v $(pwd):/app godot-walker-rl
```
*Note: You must have exported the Godot environment as an executable named `Godot Walker.exe` before running the training script.*
