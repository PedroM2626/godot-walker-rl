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

Se a IA convertida da Unity precisar de ajustes, você pode treiná-la novamente usando nosso pipeline de MLOps:

1. Recomendado usar o ambiente isolado do Docker. Crie e rode o container:
   ```bash
   docker build -t godot-mlops .
   docker run -p 11008:11008 -p 5000:5000 -v $(pwd):/app godot-mlops
   ```
2. Ou instale as dependências localmente:
   ```bash
   pip install -r requirements.txt
   ```
2. Abra o projeto no Godot Editor.
3. No nó `Sync` (no `main.tscn`), mude o `Control Mode` para `TRAINING`.
4. Execute o script de treino:
   ```bash
   python train.py
   ```
5. A IA começará a aprender. O progresso é registrado usando o MLflow.
6. Acompanhe os resultados e os artefatos (modelos, scripts, hiperparâmetros) rodando:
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
