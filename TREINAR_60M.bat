@echo off
REM Walker bipede 60M — duplo clique para iniciar. Nao abra outro enquanto roda.
cd /d "D:\godot walker\godot-walker"
if exist STOP_TRAINING del STOP_TRAINING
start "WalkerBiped60M" /min venv\Scripts\python.exe -u run_biped_60M.py
echo Treino lancado em background (janela minimizada "WalkerBiped60M").
echo Acompanhe: training_biped_60M.log  |  tensorboard --logdir tensorboard_logs  |  mlflow ui
echo Para parar: duplo clique em PARAR_TREINO.bat (NAO mate no Gerenciador de Tarefas).
pause
