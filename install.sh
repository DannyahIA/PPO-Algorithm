#!/bin/bash

# Script de instalação para PPO BipedalWalker
echo "🚀 Instalando dependências para PPO BipedalWalker..."

# Verifica se Python3 está instalado
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 não encontrado. Por favor, instale Python3 primeiro."
    exit 1
fi

# Verifica se pip está instalado
if ! command -v pip3 &> /dev/null; then
    echo "❌ pip3 não encontrado. Instalando pip..."
    sudo apt update && sudo apt install -y python3-pip
fi

# Instala dependências do sistema (para Box2D)
echo "📦 Instalando dependências do sistema..."
sudo apt update
sudo apt install -y \
    python3-dev \
    build-essential \
    swig \
    cmake \
    zlib1g-dev \
    libjpeg-dev \
    xvfb \
    ffmpeg \
    xorg-dev \
    python-opengl \
    libboost-all-dev \
    libsdl2-dev \
    libosmesa6-dev \
    patchelf

# Atualiza pip
echo "🔄 Atualizando pip..."
pip3 install --upgrade pip

# Instala dependências Python
echo "🐍 Instalando dependências Python..."
pip3 install -r requirements.txt

# Verifica instalação
echo "✅ Verificando instalação..."
python3 -c "
import gymnasium as gym
import torch
import stable_baselines3
import numpy as np
print('✅ Todas as dependências principais instaladas com sucesso!')
print(f'Gymnasium: {gym.__version__}')
print(f'PyTorch: {torch.__version__}')
print(f'Stable Baselines3: {stable_baselines3.__version__}')
print(f'NumPy: {np.__version__}')
"

# Testa ambiente BipedalWalker
echo "🤖 Testando ambiente BipedalWalker..."
python3 -c "
import gymnasium as gym
try:
    env = gym.make('BipedalWalker-v3')
    print('✅ Ambiente BipedalWalker disponível!')
    env.close()
except Exception as e:
    print(f'❌ Erro ao criar ambiente: {e}')
"

echo ""
echo "🎉 Instalação concluída!"
echo ""
echo "📋 Comandos úteis:"
echo "   • Treinamento básico: python3 ppo_bipede.py --timesteps 500000"
echo "   • Com visualização: python3 ppo_bipede.py --timesteps 100000 --visual"
echo "   • Ver ajuda: python3 ppo_bipede.py --help"
echo ""
echo "📁 Arquivos importantes:"
echo "   • Modelos salvos em: ./models/"
echo "   • Logs TensorBoard em: ./models/logs/"
echo "   • Exemplos de uso em: ./USAGE_EXAMPLES.md"
