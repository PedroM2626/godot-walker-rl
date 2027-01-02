@echo off
REM Biped Walker 60M: double-click to start. Do not start another while it runs.
cd /d "%~dp0"
if exist STOP_TRAINING del STOP_TRAINING
start "WalkerBiped60M" /min venv\Scripts\python.exe -u run_biped_60M.py
echo Training started in the background (minimized window "WalkerBiped60M").
echo Follow it: training_biped_60M.log  ^|  tensorboard --logdir tensorboard_logs  ^|  mlflow ui
echo To stop: double-click stop_training.bat (do NOT kill it in Task Manager).
pause
