# Connect4 RL — From MCTS to Deep Reinforcement Learning

This repo covers two connected projects from RM294 (Optimization & Reinforcement Learning) that progressively build stronger AI agents for Connect 4.

---

## Project 1 — CNN & Transformer via MCTS Imitation (`project1-cnn-mcts/`)

The goal was to train supervised models to mimic a strong MCTS player.

**Pipeline:**
1. Built a full Connect 4 game engine with win detection and legal move generation
2. Implemented Monte Carlo Tree Search (UCT) to generate self-play training data
3. Trained two architectures to predict the move MCTS would choose:
   - **CNN v2** — Conv2D feature extractor with horizontal-flip augmentation
   - **Transformer v2** — Multi-head attention with conv stem + augmentation
4. Evaluated models by playing them against a weaker MCTS opponent, with ply-level loss analysis

**Results:** Both models generalize beyond their training distribution. The CNN and Transformer were benchmarked head-to-head on win rate vs. MCTS at varying simulation counts.

**Files:**
| File | Description |
|------|-------------|
| `Connect4.ipynb` | Game engine, MCTS implementation, interactive play |
| `Optimization_Final_Task.ipynb` | Dataset generation, CNN/Transformer training & evaluation |
| `connect4_backend.py` | Backend game logic |
| `models/cnn_v2.keras` | Trained CNN model |
| `models/transformer_v2.keras` | Trained Transformer model |
| `data/X1.npy`, `data/y1.npy` | MCTS-generated training dataset |
| `Dockerfile` / `docker-compose.yml` | Containerized backend for interactive play |

**Running with Docker:**
```bash
cd project1-cnn-mcts
docker-compose up --build
```

---

## Project 3 — Policy Gradient vs. Double DQN (`project3-dqn-pg/`)

Built two RL agents from scratch and pit them against each other in a 200-game tournament.

**Policy Gradient (M1):**
- Initialized from the CNN trained in Project 1 (MCTS-mimicking weights)
- Trained via iterative self-play: each iteration picks a random opponent from a growing snapshot pool, plays a batch of games, and takes a PG gradient step
- Entropy regularization + gradient norm clipping for training stability
- Achieved a stable **~67% win rate** against original MCTS models by iteration 25

**Double DQN:**
- Warm-started from PG weights, then specialized via Q-learning
- Experience replay buffer (20k capacity), epsilon-greedy exploration (1.0 → 0.05)
- Double DQN architecture decouples action selection (online net) from value estimation (target net) to reduce Q-value overestimation
- Target network hard-updated every 20 episodes

**Head-to-Head Results (200 games):**
| Agent | Win Rate |
|-------|----------|
| Policy Gradient | **74%** |
| Double DQN | 23.5% |
| Draw | 2.5% |

PG's advantage came from its strong initialization — starting from MCTS-mimicking weights gave it a significant head start over DQN's random init.

**Files:**
| File | Description |
|------|-------------|
| `Opti_proj3_G18.ipynb` | Full training pipeline: PG (Steps 1–3), DQN (Step 4), evaluation (Step 5) |
| `models/m1_pg_trained.keras` | Final trained PG model |
| `models/m1_pg_best.keras` | Best checkpoint during PG training |
| `models/dqn_trained.keras` | Final trained DQN model |
| `models/dqn_best_checkpoint.keras` | Best checkpoint during DQN training |
| `results/` | Training curves, win rate plots, head-to-head visualization |

---

## Tech Stack
- Python, NumPy, TensorFlow / Keras
- Docker (Project 1 backend)
- Matplotlib (visualizations)
