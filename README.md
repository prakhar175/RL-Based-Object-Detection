<p align="center">
  <h1 align="center">🎯 RL-Based Object Detection</h1>
  <p align="center">
    <b>Active Object Localization using Deep Reinforcement Learning</b>
    <br/>
    <i>An agent that learns to find objects by sequentially adjusting a bounding box — no labeled action data needed.</i>
  </p>
  <p align="center">
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python"></a>
    <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.11+-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"></a>
    <a href="https://github.com/prakhar175/RL-Based-Object-Detection/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
    <a href="https://github.com/prakhar175/RL-Based-Object-Detection"><img src="https://img.shields.io/github/stars/prakhar175/RL-Based-Object-Detection?style=social" alt="Stars"></a>
  </p>
</p>

---

## 📖 Overview

Traditional object detectors (YOLO, Faster R-CNN) process an entire image in a single forward pass. This project takes a fundamentally different approach inspired by **how humans search for objects** — through **sequential decision-making**:

1. Start with a **random bounding box** on the image
2. The agent **observes** the current state (its box position + target position)
3. It **takes an action** — move left, right, up, down, zoom in, zoom out, or stop
4. It receives a **reward** based on whether it moved closer to the target
5. Repeat until the box matches the target or time runs out

The agent learns entirely through **trial and error** using **Deep Q-Networks (DQN)**, requiring no manually labeled action data.

<p align="center">
  <img src="output/demo/demo_1.png" width="350" alt="Demo detection result">
  <br/>
  <em>Red = Initial (random), Green = Agent's final prediction, Blue = Ground truth</em>
</p>

---

## ✨ Key Features

- **DQN Agent** with experience replay, target networks, epsilon-greedy exploration, and gradient clipping
- **Dual-mode training** — synthetic shapes (zero-setup) or Pascal VOC 2007 real images
- **Multi-component reward system** — IoU improvement, distance-based shaping, success bonuses, and step penalties
- **Rich visualizations** — training curves, annotated demo images, and step-by-step MP4 videos
- **Lightweight architecture** — only ~18K parameters, trains in minutes on CPU

---

## 🧠 How It Works

### MDP Formulation

The problem is formulated as a **Markov Decision Process**:

| Component | Description |
|-----------|-------------|
| **State** | 8-dim vector: `[cx, cy, w, h, gt_cx, gt_cy, gt_w, gt_h]` — agent's box + ground truth, normalized to `[0, 1]` |
| **Actions** | 7 discrete: Move ←/→/↑/↓, Zoom In/Out, Trigger (stop) |
| **Reward** | IoU improvement × 10 + distance reward × 5 + bonuses/penalties |
| **Transition** | Each move/zoom shifts coordinates by a step size of `0.03` |
| **Episode** | Ends on: IoU > 0.5 (success), trigger action, or 50-step limit |

### Reward Breakdown

```
Base reward     = (new_IoU - old_IoU) × 10.0       # Did overlap improve?
Distance reward = (old_dist - new_dist) × 5.0       # Did center get closer?
IoU bonus       = +5.0   if IoU > 0.5               # Reached success threshold
Step penalty    = -0.01  per step                    # Encourages efficiency
Trigger bonus   = +10.0  if trigger AND IoU > 0.5    # Correct stop
Trigger penalty = -2.0   if trigger AND IoU ≤ 0.5    # Premature stop
```

### DQN Architecture

```
Input(8) → Linear(128) → ReLU → Linear(128) → ReLU → Linear(7)
```

Key techniques: **Experience Replay** (50K buffer), **Target Network** (updated every 200 steps), **Huber Loss**, **Gradient Clipping** (max norm 1.0), **Epsilon Decay** (1.0 → 0.05).

---

## 📊 Training Results

<p align="center">
  <img src="output/training_curves.png" width="700" alt="Training curves">
</p>

| Phase | Episodes | Success Rate | Behavior |
|-------|----------|-------------|----------|
| **Exploration** | 1–100 | 0–5% | Random actions, building replay buffer |
| **Learning** | 100–400 | 10–50% | Agent discovers useful action patterns |
| **Mature** | 400–700 | 50–65% | Reliably moves toward objects |
| **Plateau** | 700+ | 40–60% | Performance stabilizes |

---

## 🚀 Getting Started

### Prerequisites

- Python ≥ 3.11
- [uv](https://docs.astral.sh/uv/) package manager (recommended) or pip

### Installation

```bash
# Clone the repository
git clone https://github.com/prakhar175/RL-Based-Object-Detection.git
cd RL-Based-Object-Detection

# Install dependencies with uv (recommended)
uv sync

# Or with pip
pip install -e .
```

### Train the Agent

```bash
# Train on synthetic data (no dataset download needed)
uv run python run_train.py

# Train with more episodes
uv run python run_train.py --episodes 5000 --max-steps 50

# Train on Pascal VOC 2007
uv run python run_train.py --dataset voc --voc-dir data/VOCdevkit/VOC2007

# Train on a specific class
uv run python run_train.py --dataset voc --voc-dir data/VOCdevkit/VOC2007 --voc-class cat
```

### Generate Demo Visualizations

```bash
# Generate demo images + step video (using saved model)
uv run python run_demo.py

# Demo with VOC images
uv run python run_demo.py --dataset voc --voc-dir data/VOCdevkit/VOC2007 --voc-class cat

# Customize output
uv run python run_demo.py --model output/dqn_model.pth --num-images 10 --save-dir output/demo
```

### Using Pascal VOC 2007

Download and extract the dataset:

```bash
mkdir -p data && cd data
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar
tar -xf VOCtrainval_06-Nov-2007.tar
```

Expected directory structure:
```
data/VOCdevkit/VOC2007/
├── JPEGImages/          # Photo files
├── Annotations/         # XML bounding box labels
└── ImageSets/Main/      # Train/val split files
```

---

## 📁 Project Structure

```
RL-Based-Object-Detection/
├── rl_object_search/           # Core package
│   ├── __init__.py
│   ├── utils.py                # IoU computation, bbox conversion, clamping
│   ├── env.py                  # RL environment (state, actions, rewards)
│   ├── model.py                # DQN neural network (MLP, ~18K params)
│   ├── agent.py                # DQN agent (replay buffer, training logic)
│   ├── train.py                # Training loop + plotting
│   ├── visualize.py            # Demo images + step-by-step video generation
│   └── voc_dataset.py          # Pascal VOC 2007 data loader
├── run_train.py                # Training entry point (CLI)
├── run_demo.py                 # Demo generation entry point (CLI)
├── output/                     # Generated outputs
│   ├── dqn_model.pth           # Saved model weights
│   ├── training_curves.png     # Training metrics plot
│   └── demo/                   # Demo images + step video
├── pyproject.toml              # Project config & dependencies
└── EXPLANATION.md              # In-depth technical explanation
```

---

## 🔧 Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--episodes` | 1000 | Number of training episodes |
| `--max-steps` | 50 | Max steps per episode |
| `--save-dir` | `output` | Output directory for model & plots |
| `--dataset` | `synthetic` | `synthetic` or `voc` |
| `--voc-dir` | `data/VOCdevkit/VOC2007` | Path to VOC dataset |
| `--voc-class` | `None` (all) | Filter to a specific class (e.g., `cat`, `dog`) |

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 📚 References

- [Mnih et al., "Human-level control through deep reinforcement learning", Nature 2015](https://www.nature.com/articles/nature14236) — Original DQN paper
- [Caicedo & Lazebnik, "Active Object Localization with Deep Reinforcement Learning", ICCV 2015](https://arxiv.org/abs/1511.06015) — Active localization with RL
- [Pascal VOC 2007 Dataset](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/)

---

<p align="center">
  Made with ❤️ by <a href="https://github.com/prakhar175">prakhar175</a>
</p>
