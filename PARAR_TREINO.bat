@echo off
REM Parada limpa do treino: o wrapper ve STOP_TRAINING e nao retoma.
cd /d "D:\godot walker\godot-walker"
echo. > STOP_TRAINING
taskkill /F /IM "GodotWalker_train.exe" /T >nul 2>&1
echo Sinal de parada enviado. O train.py vai cair e o wrapper vai sair sozinho.
echo Confira com: type training_biped_60M.log
pause
