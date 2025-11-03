"""
PPO para BipedalWalker com reward shaping avançado e otimizações para aprendizado rápido.

Este módulo implementa um agente PPO otimizado para o ambiente BipedalWalker,
com reward shaping sofisticado para comportamento humanóide e salvamento automático.
"""

import argparse
import atexit
import os
import signal
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, Any, Optional

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.utils import set_random_seed


# Configurações otimizadas para aprendizado mais rápido e comportamento humanóide
DEFAULT_CONFIG = {
    # Recompensas principais
    'w_fwd': 4.0,                    # Peso para movimento forward (aumentado)
    'w_upright': 6.0,                # Peso para manter-se ereto (aumentado)
    'k_upright': 4.0,                # Constante exponencial para upright
    'w_smooth': 0.15,                # Peso para suavidade de ações (aumentado)
    'w_energy': 0.005,               # Peso para eficiência energética (aumentado)
    'w_height': 3.0,                 # Peso para manter altura adequada (aumentado)
    'target_height': 0.65,           # Altura alvo otimizada
    
    # Penalidades de deslizamento e estagnação
    'sliding_penalty': 8.0,          # Penalidade por deslizar (aumentada)
    'sliding_forward_thresh': 0.015, # Limiar para detecção de deslizamento
    'sliding_action_thresh': 0.3,    # Limiar de ação para deslizamento
    'min_vertical_movement': 2e-3,   # Movimento vertical mínimo
    'stagnation_penalty': 10.0,      # Penalidade por estagnação (aumentada)
    'stagnation_threshold': 30,      # Limiar de passos para estagnação (reduzido)
    'min_movement': 2e-3,            # Movimento mínimo para não estar parado
    
    # Parâmetros para comportamento humanóide
    'w_posture': 3.0,                # Penalidade por postura ruim (aumentada)
    'step_up_thresh': 0.008,         # Limiar para detectar passo (aumentado)
    'r_step_base': 0.6,              # Recompensa base por passo (aumentada)
    'alternation_bonus': 0.5,        # Bônus por alternância de pernas (aumentado)
    'action_smoothing_alpha': 0.7,   # Suavização de ações (aumentada)
    
    # Incentivos para uso dos joelhos
    'w_knee': 0.8,                   # Peso para uso dos joelhos (aumentado)
    'knee_min_activation': 0.25,     # Ativação mínima dos joelhos (aumentada)
    
    # Novos parâmetros para melhor aprendizado
    'w_balance': 2.0,                # Peso para equilíbrio
    'w_coordination': 1.5,           # Peso para coordenação entre pernas
    'early_termination_angle': 0.8,  # Ângulo máximo antes de terminar episódio
}




class AutoSaveCallback(BaseCallback):
    """
    Callback para salvamento automático do modelo durante o treinamento.
    
    Salva o modelo a cada N passos e mantém backups dos melhores modelos.
    """
    
    def __init__(self, save_freq: int, save_path: str, name_prefix: str = 'ppo_bipede', verbose: int = 0):
        super().__init__(verbose)
        self.save_freq = save_freq
        self.save_path = Path(save_path)
        self.name_prefix = name_prefix
        self.save_path.mkdir(parents=True, exist_ok=True)
        self.best_mean_reward = -np.inf
        
    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            model_path = self.save_path / f"{self.name_prefix}_step_{self.n_calls}.zip"
            self.model.save(model_path)
            if self.verbose > 0:
                print(f"Modelo salvo em: {model_path}")
        return True


class OptimizedBipedalWrapper(gym.Wrapper):
    """
    Wrapper otimizado para BipedalWalker com reward shaping avançado.
    
    Implementa recompensas sofisticadas para comportamento humanóide:
    - Movimento forward suave e eficiente
    - Manutenção de postura ereta
    - Detecção e recompensa de passos alternados
    - Coordenação entre pernas
    - Eficiência energética
    - Prevenção de deslizamento e estagnação
    """

    def __init__(self, env: gym.Env, config: Optional[Dict[str, Any]] = None):
        super().__init__(env)
        self.config = {**DEFAULT_CONFIG, **(config or {})}
        
        # Estado do agente
        self._reset_state()
        
        # Métricas para análise
        self.episode_metrics = {
            'steps': 0,
            'total_reward': 0.0,
            'forward_distance': 0.0,
            'detected_steps': 0,
            'energy_used': 0.0,
        }

    def _reset_state(self):
        """Reseta o estado interno do wrapper."""
        self.prev_action = np.zeros(self.env.action_space.shape, dtype=np.float32)
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_angle = 0.0
        self.prev_dy = 0.0
        self.stagnation_steps = 0
        self.step_count = 0
        self.prev_step_leg = None
        self.consecutive_same_leg = 0
        
        # Histórico para análise de coordenação
        self.action_history = []
        self.position_history = []

    def reset(self, **kwargs):
        """Reseta o ambiente e o estado interno."""
        obs, info = self.env.reset(**kwargs)
        self._reset_state()
        
        # Extrai posição inicial
        try:
            self.prev_x = float(self.env.unwrapped.hull.position.x)
            self.prev_y = float(self.env.unwrapped.hull.position.y)
            self.prev_angle = float(self.env.unwrapped.hull.angle)
        except (AttributeError, IndexError):
            self.prev_x = float(obs[0]) if len(obs) > 0 else 0.0
            self.prev_y = float(obs[1]) if len(obs) > 1 else 0.0
            self.prev_angle = 0.0
        
        # Reseta métricas do episódio
        self.episode_metrics = {
            'steps': 0,
            'total_reward': 0.0,
            'forward_distance': 0.0,
            'detected_steps': 0,
            'energy_used': 0.0,
        }
        
        return obs, info

    def _smooth_actions(self, action: np.ndarray) -> np.ndarray:
        """Aplica suavização às ações para movimento mais natural."""
        alpha = self.config['action_smoothing_alpha']
        smoothed = alpha * self.prev_action + (1.0 - alpha) * action
        return np.clip(smoothed, self.env.action_space.low, self.env.action_space.high)

    def _extract_state(self, obs: np.ndarray) -> tuple:
        """Extrai informações de estado do ambiente."""
        try:
            curr_x = float(self.env.unwrapped.hull.position.x)
            curr_y = float(self.env.unwrapped.hull.position.y)
            curr_angle = float(self.env.unwrapped.hull.angle)
        except (AttributeError, IndexError):
            curr_x = float(obs[0]) if len(obs) > 0 else 0.0
            curr_y = float(obs[1]) if len(obs) > 1 else 0.0
            curr_angle = float(obs[2]) if len(obs) > 2 else 0.0
        
        return curr_x, curr_y, curr_angle

    def _compute_movement_rewards(self, dx: float, dy: float, curr_angle: float) -> Dict[str, float]:
        """Computa recompensas relacionadas ao movimento."""
        rewards = {}
        
        # Recompensa por movimento forward (apenas se positivo)
        rewards['forward'] = self.config['w_fwd'] * max(0.0, dx)
        
        # Recompensa por manter postura ereta (exponencial)
        rewards['upright'] = self.config['w_upright'] * np.exp(-self.config['k_upright'] * abs(curr_angle))
        
        # Penalidade por inclinação excessiva
        rewards['posture'] = -self.config['w_posture'] * abs(curr_angle)
        
        # Recompensa por manter altura adequada
        height_diff = abs(self.prev_y - self.config['target_height'])
        rewards['height'] = self.config['w_height'] * np.exp(-2.0 * height_diff)
        
        # Recompensa por equilíbrio (baseada na estabilidade angular)
        angle_change = abs(curr_angle - self.prev_angle)
        rewards['balance'] = self.config['w_balance'] * np.exp(-5.0 * angle_change)
        
        return rewards

    def _compute_action_rewards(self, smoothed_action: np.ndarray) -> Dict[str, float]:
        """Computa recompensas relacionadas às ações."""
        rewards = {}
        
        # Penalidade por mudanças bruscas nas ações (suavidade)
        action_diff = np.sum((smoothed_action - self.prev_action) ** 2)
        rewards['smoothness'] = -self.config['w_smooth'] * action_diff
        
        # Penalidade por uso excessivo de energia
        energy = np.sum(smoothed_action ** 2)
        rewards['energy'] = -self.config['w_energy'] * energy
        self.episode_metrics['energy_used'] += energy
        
        # Recompensa por coordenação entre pernas
        if len(smoothed_action) >= 4:
            left_actions = smoothed_action[:len(smoothed_action)//2]
            right_actions = smoothed_action[len(smoothed_action)//2:]
            
            # Penalidade por assimetria excessiva
            asymmetry = abs(np.sum(np.abs(left_actions)) - np.sum(np.abs(right_actions)))
            rewards['coordination'] = -self.config['w_coordination'] * asymmetry
            
            # Recompensa por uso adequado dos joelhos
            if len(smoothed_action) >= 4:
                knee_actions = [abs(smoothed_action[1]), abs(smoothed_action[3])]
                avg_knee = np.mean(knee_actions)
                
                if avg_knee > self.config['knee_min_activation']:
                    rewards['knee_usage'] = self.config['w_knee'] * (avg_knee - self.config['knee_min_activation'])
                else:
                    rewards['knee_usage'] = -self.config['w_knee'] * (self.config['knee_min_activation'] - avg_knee)
        
        return rewards

    def _detect_step(self, dy: float, smoothed_action: np.ndarray) -> Dict[str, float]:
        """Detecta passos e calcula recompensas relacionadas."""
        rewards = {}
        step_reward = 0.0
        
        # Detecção de passo baseada em movimento vertical
        if dy > self.config['step_up_thresh'] and self.prev_dy <= 0:
            self.step_count += 1
            self.episode_metrics['detected_steps'] += 1
            step_reward += self.config['r_step_base']
            
            # Determina qual perna fez o passo
            if len(smoothed_action) >= 4:
                left_sum = np.sum(np.abs(smoothed_action[:len(smoothed_action)//2]))
                right_sum = np.sum(np.abs(smoothed_action[len(smoothed_action)//2:]))
                current_leg = 'left' if left_sum > right_sum else 'right'
                
                # Recompensa por alternância de pernas
                if self.prev_step_leg is not None and current_leg != self.prev_step_leg:
                    step_reward += self.config['alternation_bonus']
                    self.consecutive_same_leg = 0
                else:
                    self.consecutive_same_leg += 1
                    # Penalidade crescente por usar a mesma perna consecutivamente
                    step_reward -= 0.2 * self.consecutive_same_leg
                
                self.prev_step_leg = current_leg
        
        rewards['step'] = step_reward
        return rewards

    def _check_penalties(self, dx: float, dy: float, smoothed_action: np.ndarray, curr_angle: float) -> Dict[str, float]:
        """Verifica condições de penalidade."""
        penalties = {}
        
        # Penalidade por estagnação
        moved = abs(dx) > self.config['min_movement']
        if not moved:
            self.stagnation_steps += 1
        else:
            self.stagnation_steps = 0
        
        if self.stagnation_steps >= self.config['stagnation_threshold']:
            penalties['stagnation'] = -self.config['stagnation_penalty']
        
        # Penalidade por deslizamento
        is_sliding = (abs(dy) < self.config['min_vertical_movement'] and 
                     dx > self.config['sliding_forward_thresh'] and 
                     np.sum(np.abs(smoothed_action)) < self.config['sliding_action_thresh'])
        
        if is_sliding:
            penalties['sliding'] = -self.config['sliding_penalty']
        
        return penalties

    def _should_terminate_early(self, curr_angle: float) -> bool:
        """Verifica se o episódio deve terminar precocemente."""
        # Termina se o agente cair (ângulo muito grande)
        if abs(curr_angle) > self.config['early_termination_angle']:
            return True
        
        # Termina se estagnou por muito tempo
        if self.stagnation_steps >= self.config['stagnation_threshold']:
            return True
        
        return False

    def step(self, action: np.ndarray):
        """Executa um passo no ambiente com reward shaping."""
        # Suaviza as ações
        smoothed_action = self._smooth_actions(action)
        
        # Executa ação no ambiente
        obs, original_reward, terminated, truncated, info = self.env.step(smoothed_action)
        
        # Extrai estado atual
        curr_x, curr_y, curr_angle = self._extract_state(obs)
        dx = curr_x - self.prev_x
        dy = curr_y - self.prev_y
        
        # Calcula componentes de recompensa
        movement_rewards = self._compute_movement_rewards(dx, dy, curr_angle)
        action_rewards = self._compute_action_rewards(smoothed_action)
        step_rewards = self._detect_step(dy, smoothed_action)
        penalties = self._check_penalties(dx, dy, smoothed_action, curr_angle)
        
        # Soma todas as recompensas
        total_shaped_reward = original_reward
        for reward_dict in [movement_rewards, action_rewards, step_rewards, penalties]:
            total_shaped_reward += sum(reward_dict.values())
        
        # Sanitiza a recompensa
        total_shaped_reward = float(np.clip(
            np.nan_to_num(total_shaped_reward, nan=0.0, posinf=100.0, neginf=-100.0),
            -1000.0, 1000.0
        ))
        
        # Verifica terminação precoce
        if self._should_terminate_early(curr_angle):
            terminated = True
        
        # Atualiza estado e métricas
        self._update_state(curr_x, curr_y, curr_angle, dy, smoothed_action, total_shaped_reward)
        
        return obs, total_shaped_reward, terminated, truncated, info

    def _update_state(self, curr_x: float, curr_y: float, curr_angle: float, 
                     dy: float, smoothed_action: np.ndarray, reward: float):
        """Atualiza o estado interno e métricas."""
        self.prev_x = curr_x
        self.prev_y = curr_y
        self.prev_angle = curr_angle
        self.prev_dy = dy
        self.prev_action = smoothed_action.copy()
        
        # Atualiza métricas do episódio
        self.episode_metrics['steps'] += 1
        self.episode_metrics['total_reward'] += reward
        self.episode_metrics['forward_distance'] = curr_x
        
        # Mantém histórico limitado para análise
        self.action_history.append(smoothed_action.copy())
        self.position_history.append((curr_x, curr_y))
        
        # Limita o tamanho do histórico
        max_history = 100
        if len(self.action_history) > max_history:
            self.action_history.pop(0)
            self.position_history.pop(0)


class TrainingManager:
    """
    Gerenciador de treinamento com salvamento automático e recuperação de estado.
    
    Implementa salvamento seguro, backup de modelos e recuperação automática
    em caso de interrupção do treinamento.
    """
    
    def __init__(self, output_dir: str, log_dir: Optional[str] = None):
        self.output_dir = Path(output_dir)
        self.log_dir = Path(log_dir) if log_dir else self.output_dir / "logs"
        self.model_path = self.output_dir / "ppo_bipede.zip"
        self.config_path = self.output_dir / "training_config.json"
        
        # Cria diretórios
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup para salvamento automático em caso de interrupção
        self.model = None
        self._setup_signal_handlers()
    
    def _setup_signal_handlers(self):
        """Configura handlers para salvar o modelo em caso de interrupção."""
        def save_on_exit(signum=None, frame=None):
            if self.model is not None:
                print(f"\n🔄 Salvando modelo antes de encerrar...")
                self.save_model()
                print(f"✅ Modelo salvo com sucesso!")
            sys.exit(0)
        
        # Registra handlers para diferentes sinais
        signal.signal(signal.SIGINT, save_on_exit)   # Ctrl+C
        signal.signal(signal.SIGTERM, save_on_exit)  # Terminação
        atexit.register(save_on_exit)                # Exit normal
    
    def save_model(self):
        """Salva o modelo atual e configuração."""
        if self.model is not None:
            # Salva modelo principal
            self.model.save(self.model_path)
            
            # Cria backup com timestamp
            timestamp = int(time.time())
            backup_path = self.output_dir / f"ppo_bipede_backup_{timestamp}.zip"
            self.model.save(backup_path)
            
            print(f"📦 Modelo salvo: {self.model_path}")
            print(f"🔒 Backup criado: {backup_path}")
    
    def load_model_if_exists(self, vec_env, device: str, fresh_start: bool = False, **model_kwargs) -> PPO:
        """Carrega modelo existente ou cria novo."""
        if self.model_path.exists() and not fresh_start:
            print(f"🔄 Carregando modelo existente de {self.model_path}")
            try:
                model = PPO.load(self.model_path, device=device)
                model.set_env(vec_env)
                
                # Para modelos carregados, não tentamos alterar hiperparâmetros
                # que foram definidos durante a criação original
                print(f"✅ Modelo carregado com sucesso!")
                print(f"⚠️ Usando hiperparâmetros originais do modelo carregado")
                print(f"💡 Use --fresh_start para criar novo modelo com novos hiperparâmetros")
                return model
            except Exception as e:
                print(f"⚠️ Erro ao carregar modelo: {e}")
                print(f"🆕 Criando novo modelo...")
        elif fresh_start:
            print(f"🆕 Iniciando do zero (--fresh_start ativado)")
        
        # Cria novo modelo
        print(f"🆕 Criando novo modelo PPO")
        
        # Verifica se TensorBoard está disponível
        try:
            import tensorboard
            tensorboard_log = str(self.log_dir)
            print(f"📊 TensorBoard ativo: {tensorboard_log}")
        except ImportError:
            tensorboard_log = None
            print(f"⚠️ TensorBoard não disponível - logs desabilitados")
        
        model = PPO(
            'MlpPolicy', 
            vec_env, 
            verbose=1, 
            tensorboard_log=tensorboard_log,
            device=device,
            **model_kwargs
        )
        return model
    
    def train(self, config: Dict[str, Any]):
        """Executa o treinamento completo."""
        print(f"🚀 Iniciando treinamento...")
        print(f"📁 Diretório de saída: {self.output_dir}")
        print(f"📊 Logs do TensorBoard: {self.log_dir}")
        
        # Configura seed para reprodutibilidade
        if config.get('seed'):
            set_random_seed(config['seed'])
        
        # Cria ambiente
        vec_env = self._create_environment(config)
        
        # Determina device
        device = self._get_device(config.get('device', 'auto'))
        print(f"🖥️ Usando device: {device}")
        
        # Carrega/cria modelo
        model_kwargs = {
            'learning_rate': config.get('learning_rate', 3e-4),
            'clip_range': config.get('clip_range', 0.2),
            'max_grad_norm': config.get('max_grad_norm', 0.5),
            'n_steps': config.get('n_steps', 2048),
            'batch_size': config.get('batch_size', 64),
            'n_epochs': config.get('n_epochs', 10),
            'gamma': config.get('gamma', 0.99),
            'gae_lambda': config.get('gae_lambda', 0.95),
        }
        
        self.model = self.load_model_if_exists(
            vec_env, 
            device, 
            fresh_start=config.get('fresh_start', False),
            **model_kwargs
        )
        
        # Configura callbacks
        callbacks = self._create_callbacks(config)
        
        # Executa treinamento
        total_timesteps = config.get('timesteps', 500000)
        print(f"🎯 Treinando por {total_timesteps:,} timesteps...")
        
        try:
            self.model.learn(
                total_timesteps=total_timesteps,
                callback=callbacks,
                reset_num_timesteps=False,  # Continua contagem se modelo foi carregado
            )
            print(f"🎉 Treinamento concluído!")
        except KeyboardInterrupt:
            print(f"\n⏹️ Treinamento interrompido pelo usuário")
        finally:
            self.save_model()
    
    def _create_environment(self, config: Dict[str, Any]):
        """Cria e configura o ambiente vetorizado."""
        env_id = 'BipedalWalker-v3'
        render_mode = "human" if config.get('visual', False) else None
        
        def make_env():
            env = gym.make(env_id, render_mode=render_mode)
            env = OptimizedBipedalWrapper(env, config)
            return env
        
        # Cria ambiente vetorizado
        vec_env = DummyVecEnv([make_env])
        
        # Adiciona normalização se especificado
        if config.get('normalize_env', True):
            vec_env = VecNormalize(
                vec_env,
                norm_obs=True,
                norm_reward=True,
                clip_obs=10.0,
                clip_reward=10.0,
                gamma=config.get('gamma', 0.99)
            )
        
        return vec_env
    
    def _get_device(self, device_arg: str) -> str:
        """Determina o device a ser usado."""
        if device_arg == 'auto':
            if torch.cuda.is_available():
                print(f"⚠️ CUDA disponível mas PPO funciona melhor na CPU para políticas MLP")
                print(f"💡 Use --device cpu para melhor performance ou --device cuda para forçar GPU")
                return 'cpu'  # Padrão para CPU para melhor performance
            return 'cpu'
        return device_arg
    
    def _create_callbacks(self, config: Dict[str, Any]) -> CallbackList:
        """Cria callbacks para o treinamento."""
        callbacks = []
        
        # Callback de salvamento automático
        save_freq = config.get('save_freq', 50000)
        save_callback = AutoSaveCallback(
            save_freq=save_freq,
            save_path=str(self.output_dir),
            verbose=1
        )
        callbacks.append(save_callback)
        
        return CallbackList(callbacks)


def train_bipedal_walker(args):
    """
    Função principal de treinamento do agente bípede.
    
    Args:
        args: Argumentos de linha de comando com configurações
    """
    # Converte argumentos para dicionário de configuração
    config = vars(args)
    
    # Cria e executa gerenciador de treinamento
    trainer = TrainingManager(
        output_dir=args.outdir,
        log_dir=args.logdir
    )
    
    trainer.train(config)


def create_config_from_args(args) -> Dict[str, Any]:
    """Cria configuração a partir dos argumentos de linha de comando."""
    config = {}
    
    # Copia todos os argumentos relevantes
    for key, value in vars(args).items():
        if value is not None:
            config[key] = value
    
    return config

def parse_arguments() -> argparse.Namespace:
    """
    Configura e processa argumentos de linha de comando.
    
    Returns:
        argparse.Namespace: Argumentos processados
    """
    parser = argparse.ArgumentParser(
        description='Treinamento PPO otimizado para BipedalWalker com reward shaping avançado',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Argumentos de treinamento
    training_group = parser.add_argument_group('Configurações de Treinamento')
    training_group.add_argument('--timesteps', type=int, default=500000,
                               help='Número total de timesteps para treinamento')
    training_group.add_argument('--outdir', type=str, default='models',
                               help='Diretório para salvar modelos')
    training_group.add_argument('--logdir', type=str, default=None,
                               help='Diretório para logs do TensorBoard')
    training_group.add_argument('--device', type=str, default='auto',
                               choices=['auto', 'cpu', 'cuda'],
                               help='Device para execução (auto=cpu recomendado para PPO+MLP)')
    training_group.add_argument('--seed', type=int, default=None,
                               help='Seed para reprodutibilidade')
    training_group.add_argument('--visual', action='store_true',
                               help='Ativar visualização em tempo real (render_mode="human") durante treinamento')
    training_group.add_argument('--save_freq', type=int, default=50000,
                               help='Frequência de salvamento automático')
    training_group.add_argument('--normalize_env', action='store_true', default=True,
                               help='Aplicar normalização no ambiente')
    training_group.add_argument('--fresh_start', action='store_true',
                               help='Forçar criação de novo modelo (ignorar modelo salvo)')
    
    # Hiperparâmetros do PPO
    ppo_group = parser.add_argument_group('Hiperparâmetros PPO')
    ppo_group.add_argument('--learning_rate', type=float, default=3e-4,
                          help='Taxa de aprendizado')
    ppo_group.add_argument('--clip_range', type=float, default=0.2,
                          help='Intervalo de clipping do PPO')
    ppo_group.add_argument('--max_grad_norm', type=float, default=0.5,
                          help='Norma máxima do gradiente')
    ppo_group.add_argument('--n_steps', type=int, default=2048,
                          help='Número de passos por atualização')
    ppo_group.add_argument('--batch_size', type=int, default=64,
                          help='Tamanho do batch')
    ppo_group.add_argument('--n_epochs', type=int, default=10,
                          help='Número de épocas por atualização')
    ppo_group.add_argument('--gamma', type=float, default=0.99,
                          help='Fator de desconto')
    ppo_group.add_argument('--gae_lambda', type=float, default=0.95,
                          help='Parâmetro lambda do GAE')
    
    # Pesos de recompensa - Movimento
    movement_group = parser.add_argument_group('Recompensas de Movimento')
    movement_group.add_argument('--w_fwd', type=float, default=DEFAULT_CONFIG['w_fwd'],
                               help='Peso para movimento forward')
    movement_group.add_argument('--w_upright', type=float, default=DEFAULT_CONFIG['w_upright'],
                               help='Peso para manter postura ereta')
    movement_group.add_argument('--k_upright', type=float, default=DEFAULT_CONFIG['k_upright'],
                               help='Constante exponencial para postura')
    movement_group.add_argument('--w_height', type=float, default=DEFAULT_CONFIG['w_height'],
                               help='Peso para manter altura adequada')
    movement_group.add_argument('--target_height', type=float, default=DEFAULT_CONFIG['target_height'],
                               help='Altura alvo para o agente')
    movement_group.add_argument('--w_balance', type=float, default=DEFAULT_CONFIG['w_balance'],
                               help='Peso para equilíbrio')
    
    # Pesos de recompensa - Ações
    action_group = parser.add_argument_group('Recompensas de Ação')
    action_group.add_argument('--w_smooth', type=float, default=DEFAULT_CONFIG['w_smooth'],
                             help='Peso para suavidade das ações')
    action_group.add_argument('--w_energy', type=float, default=DEFAULT_CONFIG['w_energy'],
                             help='Peso para eficiência energética')
    action_group.add_argument('--w_coordination', type=float, default=DEFAULT_CONFIG['w_coordination'],
                             help='Peso para coordenação entre pernas')
    action_group.add_argument('--action_smoothing_alpha', type=float, default=DEFAULT_CONFIG['action_smoothing_alpha'],
                             help='Fator de suavização das ações')
    
    # Pesos de recompensa - Comportamento humanóide
    humanoid_group = parser.add_argument_group('Comportamento Humanóide')
    humanoid_group.add_argument('--w_posture', type=float, default=DEFAULT_CONFIG['w_posture'],
                               help='Peso para penalidade de postura')
    humanoid_group.add_argument('--step_up_thresh', type=float, default=DEFAULT_CONFIG['step_up_thresh'],
                               help='Limiar para detecção de passo')
    humanoid_group.add_argument('--r_step_base', type=float, default=DEFAULT_CONFIG['r_step_base'],
                               help='Recompensa base por passo detectado')
    humanoid_group.add_argument('--alternation_bonus', type=float, default=DEFAULT_CONFIG['alternation_bonus'],
                               help='Bônus por alternância de pernas')
    humanoid_group.add_argument('--w_knee', type=float, default=DEFAULT_CONFIG['w_knee'],
                               help='Peso para uso dos joelhos')
    humanoid_group.add_argument('--knee_min_activation', type=float, default=DEFAULT_CONFIG['knee_min_activation'],
                               help='Ativação mínima dos joelhos')
    
    # Penalidades
    penalty_group = parser.add_argument_group('Penalidades')
    penalty_group.add_argument('--sliding_penalty', type=float, default=DEFAULT_CONFIG['sliding_penalty'],
                              help='Penalidade por deslizamento')
    penalty_group.add_argument('--sliding_forward_thresh', type=float, default=DEFAULT_CONFIG['sliding_forward_thresh'],
                              help='Limiar forward para deslizamento')
    penalty_group.add_argument('--sliding_action_thresh', type=float, default=DEFAULT_CONFIG['sliding_action_thresh'],
                              help='Limiar de ação para deslizamento')
    penalty_group.add_argument('--min_vertical_movement', type=float, default=DEFAULT_CONFIG['min_vertical_movement'],
                              help='Movimento vertical mínimo')
    penalty_group.add_argument('--stagnation_penalty', type=float, default=DEFAULT_CONFIG['stagnation_penalty'],
                              help='Penalidade por estagnação')
    penalty_group.add_argument('--stagnation_threshold', type=int, default=DEFAULT_CONFIG['stagnation_threshold'],
                              help='Limiar de passos para estagnação')
    penalty_group.add_argument('--min_movement', type=float, default=DEFAULT_CONFIG['min_movement'],
                              help='Movimento mínimo para não estagnar')
    penalty_group.add_argument('--early_termination_angle', type=float, default=DEFAULT_CONFIG['early_termination_angle'],
                              help='Ângulo máximo antes de terminar episódio')
    
    return parser.parse_args()


def print_training_info(args):
    """Imprime informações sobre a configuração de treinamento."""
    print("=" * 80)
    print("🤖 TREINAMENTO PPO - BIPEDALWALKER OTIMIZADO")
    print("=" * 80)
    print(f"📊 Timesteps totais: {args.timesteps:,}")
    print(f"📁 Diretório de modelos: {args.outdir}")
    print(f"📈 Logs TensorBoard: {args.logdir or 'Desabilitado'}")
    print(f"🖥️ Device: {args.device}")
    print(f"👁️ Visualização: {'Ativada' if args.visual else 'Desativada'}")
    print(f"💾 Salvamento automático a cada: {args.save_freq:,} passos")
    print()
    
    print("🎯 HIPERPARÂMETROS PPO:")
    print(f"  • Learning Rate: {args.learning_rate}")
    print(f"  • Clip Range: {args.clip_range}")
    print(f"  • Batch Size: {args.batch_size}")
    print(f"  • N Steps: {args.n_steps}")
    print()
    
    print("⚖️ PRINCIPAIS PESOS DE RECOMPENSA:")
    print(f"  • Forward: {args.w_fwd}")
    print(f"  • Postura Ereta: {args.w_upright}")
    print(f"  • Altura: {args.w_height}")
    print(f"  • Passo: {args.r_step_base}")
    print("=" * 80)


def main():
    """Função principal do script."""
    try:
        # Processa argumentos
        args = parse_arguments()
        
        # Exibe informações
        print_training_info(args)
        
        # Inicia treinamento
        train_bipedal_walker(args)
        
    except KeyboardInterrupt:
        print(f"\n⏹️ Treinamento interrompido pelo usuário")
    except Exception as e:
        print(f"\n❌ Erro durante execução: {e}")
        traceback.print_exc()
    finally:
        print(f"\n🏁 Execução finalizada")


if __name__ == '__main__':
    main()
