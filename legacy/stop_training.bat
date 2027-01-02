@echo off
REM Clean training stop: the wrapper sees STOP_TRAINING and does not resume.
cd /d "%~dp0"
echo. > STOP_TRAINING
taskkill /F /IM "GodotWalker_train.exe" /T >nul 2>&1
echo Stop signal sent. train.py will exit and the wrapper will quit on its own.
echo Check with: type training_biped_60M.log
pause
