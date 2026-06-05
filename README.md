# Godot Walker RL Port

Este projeto é um port do exemplo Humanoid Walker da Unity ML-Agents para Godot 4.

## Estrutura do Projeto

- `walker/main.tscn`: Cena principal.
- `walker/walker_agent.gd`: Lógica do Agente (Observações, Ações e Recompensas).
- `walker/walker_ragdoll.gd`: Gerenciador do corpo físico (Ragdoll).
- `models/`: Contém o modelo FBX e o modelo ONNX.

## Como Usar (Inferência)

1. Abra o projeto no Godot 4.
2. Certifique-se de que o nó `Sync` no `main.tscn` está em modo `ONNX_INFERENCE`.
3. Pressione Play.

## Como Treinar (Recomendado)

O pipeline de MLOps suporta treinamento acelerado por GPU usando CUDA:

1. Instale as dependências com suporte a CUDA localmente (no seu ambiente virtual):
   ```bash
   pip install -r requirements.txt
   ```
2. Para rodar o treinamento em modo headless com a GPU e usando o executavel compilado do Godot (distribuindo a física em múltiplos processos paralelos):
   ```bash
   python train.py --env "./Godot Walker.exe" --resume "./checkpoints/walker_model_8500000_steps.zip" --run-id "walker_training_226" --n-parallel 4
   ```
   *Nota: O parâmetro `--n-parallel 4` criará 4 instâncias simultâneas do Godot executadas em paralelo, dividindo a carga de física pelos núcleos do processador e aumentando a taxa de quadros geral do treinamento de forma linear.*
3. A IA começará a aprender. O progresso é registrado usando o MLflow.
4. Acompanhe os resultados e os artefatos (modelos, scripts, hiperparâmetros) rodando:
   ```bash
   mlflow ui --host 0.0.0.0
   ```
   (E acesse http://localhost:5000)

## Como Transferir o Modelo da Unity

Caso você treine um modelo melhor na Unity e queira transferi-lo para a Godot:

1. Copie o arquivo `.onnx` exportado pela Unity.
2. Execute o script de conversão:
   ```bash
   python convert_onnx.py --input "caminho/do/seu/modelo.onnx"
   ```
   *O script irá automaticamente converter os formatos de dados (por exemplo, Clip nodes obsoletos) e ajustar o grafo para o formato esperado pelo `godot-rl-agents`. O modelo final ficará salvo na pasta `models/`.*

## Créditos
Baseado nos exemplos de ML-Agents da Unity.
Implementado para Godot usando `godot-rl-agents`.
Física e espaço de ações foram rigidamente mapeados para espelhar a simulação da Unity.
