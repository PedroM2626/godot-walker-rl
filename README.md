# Godot Walker RL Port

Este projeto consiste na portabilidade e implementação do exemplo clássico Humanoid Walker do Unity ML-Agents para a engine Godot 4.5, utilizando o ecossistema godot-rl-agents para treinamento por Aprendizado por Reforço (Reinforcement Learning - RL) com o algoritmo PPO (Proximal Policy Optimization).

## Estrutura do Projeto

O projeto é estruturado em duas partes principais: a simulação física 3D em Godot e o pipeline de treinamento MLOps em Python.

### Componentes Godot (Diretório `walker/`)
- `walker/main.tscn`: Cena raiz do projeto. Gerencia a instanciação dos múltiplos ambientes paralelos e inicializa o nó de sincronização (`SyncNode`) do godot-rl.
- `walker/main.gd`: Script que gerencia a replicação dos ambientes (`num_envs`), define as portas de comunicação de rede e distribui os pesos dos modelos ONNX para inferência.
- `walker/walker_env.tscn` / `walker/walker_env.gd`: O container do ambiente individual. Instancia o agente, o ragdoll físico do walker e a plataforma de caminhada com a lógica de materiais e reposicionamento do alvo.
- `walker/walker_agent.gd`: Lógica do agente RL. Controla a coleta de observações (226 dimensões), interpretação de ações contínuas (66 dimensões), cálculo de recompensas e detecção de estados de término (falls/resets).
- `walker/walker_ragdoll.gd`: Construtor dinâmico do ragdoll físico. Cria programaticamente as 16 partes do corpo rígido (`RigidBody3D`) e as 15 juntas articuladas (`Generic6DOFJoint3D`), além de mapear as malhas visuais importadas do arquivo FBX original.

### Pipeline de Treinamento e MLOps
- `train.py`: Script principal de treinamento integrado com Stable-Baselines3 e MLflow. Configura hiperparâmetros, paralelismo de processos e callbacks de métricas/checkpoints.
- `requirements.txt`: Lista congelada com as dependências exatas do ambiente virtual (incluindo PyTorch com suporte a CUDA 12.1).
- `Dockerfile`: Arquivo de containerização para reprodução estável do ambiente em outras máquinas.
- `checkpoints/`: Diretório que armazena os pesos salvos do modelo periodicamente durante o treinamento (ex: a cada 500k passos globais).

---

## Dificuldades no Port do Unity ML-Agents para Godot 4

A portabilidade de ambientes de simulação física e controle contínuo entre diferentes engines é uma tarefa altamente complexa. Durante o desenvolvimento deste port, enfrentamos e solucionamos diversos desafios de alinhamento:

### 1. Divergência dos Sistemas de Coordenadas
- **Problema**: O Unity utiliza um sistema de coordenadas de mão esquerda com o eixo Z positivo apontando para frente por padrão. O Godot utiliza um sistema de coordenadas de mão direita, onde o eixo Z negativo (`-Z`) é considerado a direção padrão de frente. Adicionalmente, o modelo FBX original importado possuía uma rotação de raiz de 180 graus, o que fazia com que o personagem fisicamente e visualmente estivesse virado para o Z positivo (`+Z`).
- **Solução**: Ajustamos toda a lógica de física, recompensas de velocidade e cálculo de spawn do cone de alvos para usar estritamente o sentido `+Z` como vetor frontal, evitando que a IA tentasse caminhar de costas ou ficasse girando em círculos.

### 2. Estabilidade Física das Articulações (Ragdoll)
- **Problema**: O Unity utiliza a PhysX, enquanto o Godot 4 utiliza o motor de física interno GodotPhysics. A criação de juntas físicas robustas para um robô bipedal com 16 partes do corpo e 15 juntas articuladas é altamente sensível a parâmetros de rigidez, amortecimento e limites. Inicialmente, o uso de CCD (Continuous Collision Detection) causava instabilidades e explosões físicas nas articulações.
- **Solução**: Desativamos o CCD nos corpos rígidos e implementamos as articulações programaticamente através do nó `Generic6DOFJoint3D`. Configuramos limites angulares específicos nas três direções (X, Y, Z) para espelhar as restrições anatômicas do Unity e mapeamos os coeficientes de mola angulares (`angular_spring`) de forma escalonada para as físicas do Godot.

### 3. Aplicação de Torques Globais vs. Locais
- **Problema**: Inicialmente, a aplicação de forças musculares geradas pela rede neural estava ocorrendo no espaço global do mundo. Quando o walker girava seu corpo, uma força calculada para chutar a perna para a frente acabava empurrando o membro para o lado (em relação à bússola global), desequilibrando o agente instantaneamente.
- **Solução**: Transformamos os torques locais calculados pela rede em forças globais rotacionadas de acordo com a orientação local de cada osso antes da aplicação:
  ```gdscript
  part.apply_torque(part.global_transform.basis * local_torque)
  ```

### 4. Alinhamento do Espaço de Observação (Velocidades)
- **Problema**: Para que o agente aprenda uma marcha simétrica e independente da direção que está seguindo no mapa, as observações de velocidade linear e angular de cada parte do corpo devem ser relativas ao próprio personagem (espírito de coordenadas locais). Inicialmente, o robô lia velocidades no espaço global, impedindo a generalização do aprendizado.
- **Solução**: Rotacionamos as velocidades lineares e angulares de cada osso com base no transform inverso do osso pai (ou da raiz do quadril) no script `walker_agent.gd`:
  ```gdscript
  var inv_parent_trans = parent_node.global_transform.inverse()
  local_vel = inv_parent_trans.basis * part.linear_velocity
  local_ang_vel = inv_parent_trans.basis * part.angular_velocity
  ```

### 5. Navegação Cega (Target Observation)
- **Problema**: O espaço de observação original de 223 dimensões monitorava apenas o estado interno do corpo (posição, rotação e velocidades dos ossos). O agente não tinha como "ver" onde o alvo estava posicionado no cenário. Ao randomizar a posição do alvo, o walker caía imediatamente por não saber para onde direcionar seu peso.
- **Solução**: Expandimos o espaço de observação para **226 dimensões**, adicionando as coordenadas 3D relativas do alvo projetadas no espaço local do quadril (`hips`) no fim do vetor de observações:
  ```gdscript
  var local_target_pos = hips_body.global_transform.inverse() * objective_node.global_position
  obs.append(local_target_pos.x)
  obs.append(local_target_pos.y)
  obs.append(-local_target_pos.z)
  ```

---

## Otimizações de Desempenho e MLOps Realizadas

Durante a fase de treinamento em larga escala (visando os 30 milhões de passos), superamos gargalos computacionais importantes para obter a máxima taxa de processamento:

### Gargalo de E/S Síncrona do MLflow (FPS Caindo de 1600 para 500)
- **Desafio**: As métricas de episódio finalizado eram gravadas no MLflow a cada reset de agente. Como 32 agentes caem com altíssima frequência no início do treino, o script executava milhares de chamadas síncronas `mlflow.log_metric` por minuto. Por causa do GIL do Python e do overhead de travamento de arquivos NTFS no Windows, o loop de simulação ficava preso aguardando a gravação física no HD, reduzindo a taxa de processamento para menos de um terço.
- **Solução**: Refatoramos o callback de monitoramento (`MLflowLoggingCallback`) em `train.py`. Agora, os dados dos episódios são acumulados de forma volátil na memória RAM durante a coleta de passos do rollout e suas médias aritméticas são gravadas no MLflow apenas uma vez por iteração de otimização (`_on_rollout_end`). Isso manteve o processamento no pico ideal.

### Ausência do Wrapper VecMonitor
- **Desafio**: As métricas de recompensa e tamanho de episódios não estavam aparecendo nos gráficos do MLflow.
- **Solução**: O algoritmo PPO do Stable-Baselines3 necessita que o ambiente vetorizado seja monitorado por um wrapper específico para gerar os dados estatísticos. Adicionamos a importação e o empacotamento do ambiente usando o wrapper `VecMonitor` em `train.py`, ativando os logs de `rollout/ep_len_mean` e `rollout/ep_rew_mean`.

### Paralelismo de Processos para Escalar CPU (`--n-parallel`)
- **Desafio**: Por se tratar de uma simulação puramente física, a GPU (RTX 4070) permanecia com uso baixo (~30%), pois a CPU era sobrecarregada com os cálculos da ragdoll no Godot. Executar todos os ambientes dentro de um único processo do Godot não aproveitava a capacidade multithread de processadores modernos (como CPUs de 32 threads).
- **Solução**: Implementamos suporte a múltiplos subprocessos paralelos do Godot. Passando o parâmetro `--n-parallel 4`, o python inicia 4 instâncias separadas do executável do Godot em portas consecutivas (11008, 11009, 11010, 11011). Isso dividiu a carga de física entre múltiplos núcleos de processamento físicos do computador e acelerou a taxa de processamento total de **~1340 FPS** para mais de **~3000-5000 FPS**.

---

## Como Executar o Treinamento

### Pré-requisitos
1. Certifique-se de possuir Python 3.8+ instalado.
2. É recomendável utilizar uma GPU NVIDIA com drivers atualizados e CUDA habilitado.
3. Instale as dependências com suporte a CUDA localmente no seu ambiente virtual:
   ```bash
   pip install -r requirements.txt
   ```

### Executar Treinamento Limpo do Zero
Para rodar o treinamento em modo headless com a GPU e usando 4 instâncias do Godot em paralelo (coletando dados de 128 ambientes simultâneos):
```bash
python train.py --env "./Godot Walker.exe" --run-id "walker_clean_training" --n-parallel 4
```

### Retomar Treinamento de um Checkpoint
Para retomar o treinamento de um checkpoint salvo anteriormente (por exemplo, na marca de 12 milhões de passos):
```bash
python train.py --env "./Godot Walker.exe" --resume "./checkpoints/walker_model_11999840_steps.zip" --run-id "walker_clean_training" --n-parallel 4
```

### Visualizar as Métricas (MLflow)
Para acompanhar os gráficos em tempo real da evolução da média de passos de vida e recompensas do Walker:
```bash
mlflow ui --host 0.0.0.0 --port 5000
```
Abra o navegador e acesse: [http://localhost:5000](http://localhost:5000)

---

## Executar a Inferência do Modelo no Godot

Após a conclusão do treinamento e exportação do modelo ONNX (`walker_model.onnx`), os pesos atualizados foram copiados para [models/walker_model.onnx](file:///d:/godot%20walker/godot-walker/models/walker_model.onnx).

Para ver o Walker caminhando fisicamente no Godot utilizando o cérebro treinado pela rede neural:

1. Abra o projeto no **Godot Editor**.
2. Abra a cena raiz: `walker/main.tscn`.
3. No nó raiz `Main`, localize o inspetor de propriedades (Inspector) no painel direito.
4. Desmarque a caixa de seleção da propriedade **`Is Training`** (definindo-a como `false`).
5. Certifique-se de que a propriedade **`Onnx Model Path`** esteja apontando para `res://models/walker_model.onnx` (já configurado como padrão).
6. Pressione o botão **Play (F5)** do Godot. O agente começará a caminhar automaticamente usando a inferência direta do modelo ONNX, sem necessidade de rodar o servidor Python de RL.

