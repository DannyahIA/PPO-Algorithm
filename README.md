# PPO para BipedalWalker - Treinamento Otimizado

Este projeto implementa um agente PPO (Proximal Policy Optimization) altamente otimizado para o ambiente BipedalWalker do Gymnasium, com reward shaping avançado para comportamento humanóide e sistemas robustos de salvamento automático.

## 🚀 Características Principais

### 🤖 Reward Shaping Avançado
- **Movimento Forward**: Incentiva progressão eficiente
- **Postura Ereta**: Mantém o agente em pé com recompensas exponenciais
- **Detecção de Passos**: Reconhece e recompensa passos alternados
- **Coordenação de Pernas**: Promove movimento natural entre pernas
- **Eficiência Energética**: Penaliza uso excessivo de energia
- **Prevenção de Deslizamento**: Detecta e penaliza comportamentos inadequados

### 🔧 Funcionalidades Técnicas
- **Salvamento Automático**: Backup regular durante treinamento
- **Recuperação de Estado**: Retoma treinamento de onde parou
- **Normalização de Ambiente**: VecNormalize para estabilidade
- **Logs TensorBoard**: Monitoramento em tempo real
- **Suporte GPU/CPU**: Otimizado para diferentes hardware

## 📦 Instalação

### 1. Método Automático (Recomendado)

```bash
# Clone ou navegue até o diretório
cd "Proximal Policy Optimization (PPO)"

# Execute o script de correção de dependências
chmod +x fix_dependencies.sh
./fix_dependencies.sh
```

### 2. Instalação Manual

```bash
# Instalar dependências do sistema (Ubuntu/Debian)
sudo apt update
sudo apt install -y python3-dev build-essential swig cmake

# Instalar dependências Python
pip3 install -r requirements.txt
```

### 3. Verificação da Instalação

```bash
python3 -c "
import gymnasium as gym
import stable_baselines3
import torch
print('✅ Instalação bem-sucedida!')
"
```

## 🎮 Como Usar

### Comandos Básicos

```bash
# Treinamento básico (recomendado para produção)
python3 ppo_bipede.py --timesteps 500000

# Treinamento com visualização (para debug/demonstração)
python3 ppo_bipede.py --visual --timesteps 50000

# Treinar do zero com novos hiperparâmetros
python3 ppo_bipede.py --fresh_start --timesteps 100000

# Treinamento com parâmetros customizados
python3 ppo_bipede.py \
    --timesteps 1000000 \
    --learning_rate 0.0003 \
    --batch_size 128 \
    --device cpu \
    --outdir ./my_models
```

### Principais Argumentos

| Argumento | Descrição | Padrão |
|-----------|-----------|---------|
| `--visual` | Ativa visualização em tempo real | False |
| `--fresh_start` | Força criação de novo modelo (ignora modelo salvo) | False |
| `--timesteps` | Número total de passos de treinamento | 500000 |
| `--device` | Device de execução (auto/cpu/cuda) | auto (cpu) |
| `--outdir` | Diretório para salvar modelos | models |
| `--learning_rate` | Taxa de aprendizado do PPO | 3e-4 |
| `--batch_size` | Tamanho do batch | 64 |

### Ajuste de Recompensas

```bash
# Aumentar incentivo para movimento forward
python3 ppo_bipede.py --w_fwd 6.0 --visual

# Melhorar estabilidade postural
python3 ppo_bipede.py --w_upright 8.0 --w_balance 3.0

# Ajustar detecção de passos
python3 ppo_bipede.py --r_step_base 1.0 --alternation_bonus 0.8
```

## 📊 Monitoramento

### TensorBoard
```bash
# Iniciar TensorBoard (em outro terminal)
tensorboard --logdir ./models/logs

# Acessar no navegador
http://localhost:6006
```

### Arquivos Gerados
- `models/ppo_bipede.zip`: Modelo principal
- `models/ppo_bipede_backup_*.zip`: Backups automáticos
- `models/logs/`: Logs do TensorBoard

## ⚠️ Importante: Visualização vs Performance

### 🐌 Com `--visual`
- **Uso**: Debug, demonstração, verificação de comportamento
- **Performance**: ~10-50x mais lento
- **Recomendação**: Apenas para testes curtos

### 🚀 Sem `--visual` 
- **Uso**: Treinamento sério e produção
- **Performance**: Máxima velocidade
- **Recomendação**: Para timesteps > 100,000

## 🛠️ Resolução de Problemas

### Erro: "NumPy 2.x incompatibility"
```bash
./fix_dependencies.sh
```

### Erro: "TensorBoard not found"
```bash
pip3 install tensorboard
```

### Erro: "Box2D not working"
```bash
sudo apt install swig build-essential
pip3 install box2d-py
```

### Erro: "'float' object is not callable" (clip_range)
```bash
# Use --fresh_start para criar novo modelo
python3 ppo_bipede.py --fresh_start --timesteps 50000

# Ou limpe modelos antigos
./clean_models.sh
```

### Warning: "GPU não é ideal para PPO+MLP"
```bash
# Use CPU para melhor performance
python3 ppo_bipede.py --device cpu
```

### Modelo antigo com hiperparâmetros diferentes
```bash
# Opção 1: Use --fresh_start (mantém backups)
python3 ppo_bipede.py --fresh_start --learning_rate 0.001

# Opção 2: Limpe modelos completamente
./clean_models.sh
```

## 📈 Configurações Recomendadas

### Para Teste Rápido (10-30 min)
```bash
python3 ppo_bipede.py --visual --timesteps 50000 --save_freq 10000
```

### Para Treinamento Sério (2-6 horas)
```bash
python3 ppo_bipede.py --timesteps 1000000 --device cpu --batch_size 128
```

### Para Análise de Comportamento
```bash
python3 ppo_bipede.py --visual --timesteps 100000 --w_fwd 5.0 --w_upright 8.0
```

## 🔧 Estrutura do Projeto

```
├── ppo_bipede.py           # Código principal
├── requirements.txt        # Dependências Python
├── fix_dependencies.sh     # Script de correção
├── clean_models.sh         # Script de limpeza de modelos
├── install.sh             # Script de instalação
├── USAGE_EXAMPLES.md      # Exemplos detalhados
├── README.md              # Este arquivo
└── models/                # Modelos salvos e logs
    ├── ppo_bipede.zip
    ├── ppo_bipede_backup_*.zip
    └── logs/
```

## 📚 Mais Informações

- **Exemplos Detalhados**: `USAGE_EXAMPLES.md`
- **Stable Baselines3**: [Documentação oficial](https://stable-baselines3.readthedocs.io/)
- **Gymnasium**: [BipedalWalker-v3](https://gymnasium.farama.org/environments/box2d/bipedal_walker/)

## 🤝 Contribuição

Sinta-se à vontade para:
- Reportar bugs
- Sugerir melhorias
- Ajustar parâmetros de recompensa
- Compartilhar resultados

---

**🎯 Dica**: Comece sempre com `--visual --timesteps 50000` para verificar se tudo está funcionando, depois remova `--visual` para treinamento sério!
