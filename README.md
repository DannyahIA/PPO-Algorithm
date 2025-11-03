# PPO for BipedalWalker - Optimized Training

This project implements a highly optimized PPO (Proximal Policy Optimization) agent for the Gymnasium BipedalWalker environment, with advanced reward shaping for humanoid-like behavior and robust automatic checkpointing.

## 🚀 Key Features

### 🤖 Advanced Reward Shaping
- **Forward Movement**: Encourages efficient forward progress
- **Upright Posture**: Keeps the agent standing with exponential rewards
- **Step Detection**: Recognizes and rewards alternating steps
- **Leg Coordination**: Promotes natural leg-to-leg motion
- **Energy Efficiency**: Penalizes excessive energy use
- **Slip Prevention**: Detects and penalizes improper behaviors

### 🔧 Technical Features
- **Automatic Checkpointing**: Regular backups during training
- **State Recovery**: Resume training from the last saved state
- **Environment Normalization**: VecNormalize for stability
- **TensorBoard Logs**: Real-time monitoring
- **GPU/CPU Support**: Optimized for different hardware

## 📦 Installation

### 1. Automatic Method (Recommended)

```bash
# Clone or navigate to the directory
cd "Proximal Policy Optimization (PPO)"

# Run the dependency fix script
chmod +x fix_dependencies.sh
./fix_dependencies.sh
```

### 2. Manual Installation

```bash
# Install system dependencies (Ubuntu/Debian)
sudo apt update
sudo apt install -y python3-dev build-essential swig cmake

# Install Python dependencies
pip3 install -r requirements.txt
```

### 3. Installation Check

```bash
python3 -c "
import gymnasium as gym
import stable_baselines3
import torch
print('✅ Installation successful!')
"
```

## 🎮 How to Use

### Basic Commands

```bash
# Basic training (recommended for production)
python3 ppo_bipede.py --timesteps 500000

# Training with rendering (for debug/demo)
python3 ppo_bipede.py --visual --timesteps 50000

# Train from scratch with new hyperparameters
python3 ppo_bipede.py --fresh_start --timesteps 100000

# Training with custom parameters
python3 ppo_bipede.py \
    --timesteps 1000000 \
    --learning_rate 0.0003 \
    --batch_size 128 \
    --device cpu \
    --outdir ./my_models
```

### Main Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--visual` | Enable real-time rendering | False |
| `--fresh_start` | Force creation of a new model (ignore saved model) | False |
| `--timesteps` | Total number of training steps | 500000 |
| `--device` | Execution device (auto/cpu/cuda) | auto (cpu) |
| `--outdir` | Directory to save models | models |
| `--learning_rate` | PPO learning rate | 3e-4 |
| `--batch_size` | Batch size | 64 |

### Reward Tuning

```bash
# Increase incentive for forward movement
python3 ppo_bipede.py --w_fwd 6.0 --visual

# Improve postural stability
python3 ppo_bipede.py --w_upright 8.0 --w_balance 3.0

# Adjust step detection
python3 ppo_bipede.py --r_step_base 1.0 --alternation_bonus 0.8
```

## 📊 Monitoring

### TensorBoard
```bash
# Start TensorBoard (in another terminal)
tensorboard --logdir ./models/logs

# Open in browser
http://localhost:6006
```

### Generated Files
- `models/ppo_bipede.zip`: Main model
- `models/ppo_bipede_backup_*.zip`: Automatic backups
- `models/logs/`: TensorBoard logs

## ⚠️ Important: Rendering vs Performance

### 🐌 With `--visual`
- **Use**: Debugging, demonstration, behavior checks
- **Performance**: ~10-50x slower
- **Recommendation**: Only for short tests

### 🚀 Without `--visual`
- **Use**: Serious training and production
- **Performance**: Maximum speed
- **Recommendation**: For timesteps > 100,000

## 🛠️ Troubleshooting

### Error: "NumPy 2.x incompatibility"
```bash
./fix_dependencies.sh
```

### Error: "TensorBoard not found"
```bash
pip3 install tensorboard
```

### Error: "Box2D not working"
```bash
sudo apt install swig build-essential
pip3 install box2d-py
```

### Error: "'float' object is not callable" (clip_range)
```bash
# Use --fresh_start to create a new model
python3 ppo_bipede.py --fresh_start --timesteps 50000

# Or clean old models
./clean_models.sh
```

### Warning: "GPU is not ideal for PPO+MLP"
```bash
# Use CPU for better performance
python3 ppo_bipede.py --device cpu
```

### Old model with different hyperparameters
```bash
# Option 1: Use --fresh_start (keeps backups)
python3 ppo_bipede.py --fresh_start --learning_rate 0.001

# Option 2: Remove models completely
./clean_models.sh
```

## 📈 Recommended Settings

### For Quick Testing (10-30 min)
```bash
python3 ppo_bipede.py --visual --timesteps 50000 --save_freq 10000
```

### For Serious Training (2-6 hours)
```bash
python3 ppo_bipede.py --timesteps 1000000 --device cpu --batch_size 128
```

### For Behavior Analysis
```bash
python3 ppo_bipede.py --visual --timesteps 100000 --w_fwd 5.0 --w_upright 8.0
```

## 🔧 Project Structure

```
├── ppo_bipede.py           # Main code
├── requirements.txt        # Python dependencies
├── fix_dependencies.sh     # Dependency fix script
├── clean_models.sh         # Model cleanup script
├── install.sh              # Installation script
├── USAGE_EXAMPLES.md       # Detailed examples
├── README.md               # This file
└── models/                 # Saved models and logs
    ├── ppo_bipede.zip
    ├── ppo_bipede_backup_*.zip
    └── logs/
```

## 📚 More Information

- **Detailed Examples**: `USAGE_EXAMPLES.md`
- **Stable Baselines3**: [Official documentation](https://stable-baselines3.readthedocs.io/)
- **Gymnasium**: [BipedalWalker-v3](https://gymnasium.farama.org/environments/box2d/bipedal_walker/)

## 🤝 Contributing

Feel free to:
- Report bugs
- Suggest improvements
- Tweak reward parameters
- Share results

---

**🎯 Tip**: Always start with `--visual --timesteps 50000` to verify everything is working, then remove `--visual` for serious training!
