# PPO (Proximal Policy Optimization) Agent for Chinese Checkers

## Table of Contents
1. [Algorithm Overview](#algorithm-overview)
2. [Implementation Details](#implementation-details)
3. [Input/Output Specification](#inputoutput-specification)
4. [Training Data](#training-data)
5. [Reward Structure](#reward-structure)
6. [Training Process](#training-process)
7. [Evaluation Metrics](#evaluation-metrics)
8. [Architecture](#architecture)
9. [Usage Guide](#usage-guide)

---

## Algorithm Overview

### What is PPO?

**Proximal Policy Optimization (PPO)** is a modern reinforcement learning algorithm that trains an agent to make decisions by maximizing cumulative rewards. Unlike older policy gradient methods that could have large, destabilizing updates, PPO uses a clipping mechanism to ensure updates stay within a reasonable range, making training more stable and efficient.

#### Key Principles:

1. **Policy Gradient Methods**: PPO directly optimizes the policy (decision-making function) by taking gradient steps in the direction of higher rewards.

2. **Trust Region Optimization**: PPO limits how much the policy can change in each update (via a clipping coefficient), preventing catastrophic failures.

3. **Advantage Estimation**: PPO uses Generalized Advantage Estimation (GAE) to estimate how much better an action is compared to the baseline (value function).

### PPO in Chinese Checkers Context

In this implementation, PPO is used to train an agent that plays Chinese Checkers with the goal of:
- Reaching the opposite side of the board as quickly as possible
- Learning to win games by positioning all 10 pieces in the goal triangle
- Adapting to different game scenarios (2, 4, or 6 players)

---

## Implementation Details

### Core Components

#### 1. **ActorCritic Network**
```
Input (Observation) → Shared Encoder → Policy Head (Action Logits)
                   ↘                ↗ Value Head (State Value)
```

- **Shared Encoder**: Two hidden layers (512 units each) with Tanh activation
- **Policy Head**: Outputs logits for action distribution
- **Value Head**: Outputs scalar value estimate for the current state
- **Initialization**: Orthogonal initialization with specific gain values for stability

#### 2. **Invalid Action Masking**
Actions that would be illegal in the current game state are masked out by setting their logits to -1e9, effectively giving them zero probability in the policy distribution.

#### 3. **Generalized Advantage Estimation (GAE)**
GAE provides a better estimate of advantages by balancing bias and variance:

$$A_t = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}$$

where:
- $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ (TD residual)
- $\gamma = 0.99$ (discount factor)
- $\lambda = 0.95$ (GAE parameter)

This produces returns: $R_t = A_t + V(s_t)$

---

## Input/Output Specification

### Input: State Observation

The observation is a **dense vector** of size **1081** (for a 61-cell board with 6 colors):

```
Observation Structure:
├─ Feature Planes (0-304)
│  ├─ Plane 0: Own pieces positions (61 cells)
│  ├─ Plane 1: Opponent pieces positions (61 cells)
│  ├─ Plane 2: Empty cells (61 cells)
│  ├─ Plane 3: Own starting triangle (61 cells)
│  └─ Plane 4: Target triangle (61 cells)
├─ Color One-Hot Encoding (305-310)
│  └─ 6 values: [red, lawn_green, yellow, blue, gray0, purple]
└─ Normalized Move Count (311)
   └─ Single value: current_move_count / max_steps (0.0 - 1.0)
```

**Encoding Details**:
- Each plane is a binary vector (1.0 for presence, 0.0 for absence)
- Planes are flattened into a single vector
- From the perspective of the current active player

### Output: Action Selection

The agent outputs an **integer action ID** in range **[0, 610]**:

```
Action Encoding:
action_id = pin_id * board_size + destination_index
          = pin_id * 61 + destination_index

where:
  pin_id ∈ [0, 9]           (which of 10 pieces to move)
  destination_index ∈ [0, 60] (which cell to move to)
```

**Decoded Action**:
- **pin_id**: Identifies which piece (numbered 0-9) to move
- **to_index**: Destination cell index on the hexagonal board

Only valid moves (determined by game rules) are allowed through the action mask.

---

## Training Data

### Environment Setup

**Game Configuration**:
- **Board Type**: Hexagonal board with 61 cells
- **Pieces per Player**: 10
- **Game Variants**: 2-player, 4-player, or 6-player configurations
- **Max Steps per Game**: 1000 (can be extended)

### Scenario Generation

The training curriculum starts with specific player configurations and progresses:

```
Default: 2-player games (red vs blue)
Optional: 
  - 4-player: All two-pair combinations
  - 6-player: All three pairs
```

**Example for 2-player**:
- (red, blue)
- (lawn_green, gray0)
- (yellow, purple)

**Example for 4-player**:
- (red, blue, lawn_green, gray0)
- (red, blue, yellow, purple)
- (lawn_green, gray0, yellow, purple)

### Data Collection

**Training Loop**:
1. Collect experience for 512 steps (rollout)
2. Compute advantages using GAE
3. Update policy 4 times with different minibatches (PPO update epochs)
4. Evaluate periodically (every 10 updates) on held-out scenarios
5. Save best model based on game completion rate

**Total Training**:
- **Target**: 5,000,000 environment steps
- **Rollout**: 512 steps per batch
- **Updates**: ~9,766 PPO updates

---

## Reward Structure

### Dense Reward Components

The reward is carefully designed to encourage winning behavior while providing learning signals:

#### 1. **Distance Reward** (scales movement toward goal)
```
distance_reward = (distance_from - distance_to) * 0.50
```
- Positive when piece moves closer to opponent's starting triangle
- Multiplier of 0.50 encourages steady progress

#### 2. **Goal Entry Reward** (encourages reaching goal)
```
goal_entry_reward = pins_entering_goal * 5.0
```
- +5.0 for each piece that enters the goal triangle

#### 3. **Move Span Bonus** (rewards longer jumps)
```
move_span_reward = min(distance_moved, 6) * 0.05
```
- Encourages multi-step jumps (more efficient play)
- Capped at distance 6

#### 4. **Step Penalty** (discourages long games)
```
step_penalty = -0.01
```
- Applied every step
- Encourages solving games quickly

#### 5. **Goal Exit Penalty** (prevents backtracking)
```
goal_exit_penalty = -8.0
```
- Applied when a piece leaves the goal region
- Prevents waste of progress

#### 6. **Repetition Penalty** (discourages cycling)
```
repeat_penalty = -0.05 per repetition (beyond 2 repeats)
```
- Tracks when same move is repeated
- Penalizes inefficient looping

#### 7. **Win Reward** (terminal reward for completion)
```
win_reward = +50.0
```
- Applied when all pieces reach the goal
- Strongest signal for desired behavior

#### 8. **Truncation Penalty** (penalizes timeout)
```
truncation_penalty = -5.0
```
- Applied when max steps exceeded without winning
- Signals failure to complete

#### 9. **Inactivity Penalty** (penalizes stalling)
```
inactivity_penalty = -10.0
```
- Applied after 100 steps without progress
- Terminates stalled episodes

### Composite Reward Example

```
reward = distance_reward 
       + goal_entry_reward 
       + move_span_reward 
       - step_penalty
       [- goal_exit_penalty if applicable]
       [- repetition_penalty if applicable]
       [+ win_reward if game won]
       [+ truncation_penalty if game timeout]
       [+ inactivity_penalty if inactivity timeout]
```

**Typical Step Reward**: -0.01 to +0.50 (per step)
**Win Episode Bonus**: +50.0 (terminal)

---

## Training Process

### Algorithm Flow

```
for each training iteration:
  1. ROLLOUT PHASE (collect experience)
     ├─ For 512 steps:
     │  ├─ Get observation from environment
     │  ├─ Compute action mask (valid moves only)
     │  ├─ Sample action from policy
     │  ├─ Execute action in environment
     │  ├─ Collect reward and next observation
     │  └─ Store (obs, action, reward, mask, value) in buffer
     └─ When episode ends, start new game with different scenario
  
  2. ADVANTAGE COMPUTATION (GAE)
     ├─ Compute value estimates for all states
     ├─ Compute TD residuals (temporal difference)
     └─ Compute advantages using GAE formula
  
  3. PPO UPDATE (optimize policy)
     ├─ Normalize advantages (zero mean, unit variance)
     ├─ For 4 epochs:
     │  └─ For each minibatch (128 samples):
     │     ├─ Compute new log probabilities with current policy
     │     ├─ Compute policy loss (clipped importance sampling)
     │     ├─ Compute value loss (MSE between predicted and target)
     │     ├─ Compute entropy bonus (encourage exploration)
     │     ├─ Backpropagate: loss = policy_loss + 0.5*value_loss + 0.01*entropy
     │     └─ Clip gradients to max norm of 0.5
     └─ Adam optimizer with lr=1e-4
  
  4. EVALUATION (assess progress)
     ├─ Every 10 updates:
     │  ├─ Run 8 deterministic evaluation episodes
     │  ├─ Compute completion rate (% games won)
     │  ├─ Save model if best completion rate found
     │  └─ Log metrics to CSV
     └─ Use completion_rate as primary metric for best model
```

### Hyperparameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `learning_rate` | 1e-4 | Adam optimizer learning rate (conservative for stability) |
| `gamma` | 0.99 | Discount factor (long-term planning) |
| `gae_lambda` | 0.95 | GAE parameter (bias-variance tradeoff) |
| `clip_coef` | 0.2 | PPO clipping range (±20%) |
| `ent_coef` | 0.01 | Entropy bonus coefficient (encourages exploration) |
| `vf_coef` | 0.5 | Value function loss weight |
| `max_grad_norm` | 0.5 | Gradient clipping threshold |
| `update_epochs` | 4 | PPO update passes per rollout |
| `minibatch_size` | 128 | Size of each PPO minibatch |
| `rollout_steps` | 512 | Steps collected before update |

---

## Evaluation Metrics

### Episode-Level Metrics

| Metric | Description |
|--------|-------------|
| `episode_return` | Sum of rewards in episode |
| `episode_length` | Number of moves taken |
| `episode_completion` | Outcome: WIN / TRUNCATED / DRAW / INACTIVITY |
| `pins_in_goal` | Number of pieces in goal region (at episode end) |
| `total_distance` | Sum of distances of non-goal pieces to goal |

### Evaluation-Level Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| `eval_completion_rate` | Fraction of evaluation games won | > 80% |
| `eval_games_completed` | Number of wins | High |
| `eval_mean_return` | Average episode reward | > 30.0 |
| `eval_mean_length` | Average game length (moves) | < 200 |
| `eval_wins` | Dict of winner counts by color | Balanced |
| `eval_completions` | Dict: {WIN, TRUNCATED, DRAW, INACTIVITY} | Maximize WIN |

### Training Convergence

**Expected Convergence** (varies with setup):
- **Initial** (step 0): Win rate ~0%, random exploration
- **Early** (step 500K): Win rate ~5-20%, learning basic movement
- **Mid** (step 2M): Win rate ~40-60%, understanding goal
- **Late** (step 5M): Win rate > 70-90%, efficient play

**Signs of Successful Training**:
- Steadily increasing completion rate
- Decreasing episode length for wins
- Consistent performance across scenarios
- No reward oscillation

---

## Architecture

### Network Architecture Details

```
INPUT: observation (1081-dim vector)
  ↓
ENCODER:
  Linear(1081 → 512) + Tanh
  Linear(512 → 512) + Tanh
  ↓
POLICY HEAD:
  Linear(512 → 611) → policy_logits
  [Masked to valid actions only]
  Categorical(policy_logits) → action_distribution
  ↓
OUTPUT: action_id ∈ [0, 610]

SEPARATELY:
VALUE HEAD:
  Linear(512 → 1) → value_estimate (scalar)
  ↓
OUTPUT: state_value (float)
```

### Network Properties

- **Total Parameters**: ~650K (512² × 2 + linear heads)
- **Weight Initialization**: Orthogonal with gain=√2 for encoder, gain=0.01 for policy, gain=1.0 for value
- **Bias Initialization**: Zero
- **Activation**: Tanh (bounded, good for policy learning)

### Memory Management

- Periodic garbage collection every 5 updates
- Evaluation environment recreated to free memory
- Batch processing with gradient accumulation

---

## Usage Guide

### Quick Start

#### Basic 2-Player Training

```bash
cd rl/
python train_ppo.py
```

This trains for 5M steps with default configuration:
- 2 players (red vs blue)
- Max 1000 steps per game
- Saves checkpoints and logs to `../checkpoints/` and `../training_logs/`

#### Training with Specific Player Counts

```python
from train_ppo import train, TrainConfig

# Train for 2, 4, and 6 players
config = TrainConfig(
    total_timesteps=5_000_000,
    num_of_players=(2, 4, 6),
    max_episode_steps=1000,
    eval_episodes=12,
)
agent = train(config)
```

#### Loading and Evaluating a Trained Model

```python
from ppo_agent import PPOAgent
from env import RLChineseCheckersEnv

# Load best model
agent = PPOAgent(1081, 611)
agent.load_best()  # or agent.load_latest()

# Evaluate on a game
env = RLChineseCheckersEnv(colours=("red", "blue"), max_steps=1000)
obs = env.reset()
done = False
while not done:
    mask = env.get_valid_actions()
    action, _, _ = agent.act(obs, mask, deterministic=True)
    obs, reward, done, info = env.step(action)

print(f"Winner: {env.winner}")
print(f"Moves: {env.move_count}")
```

### Configuration Options

```python
TrainConfig(
    # Total training steps
    total_timesteps=5_000_000,
    
    # Experience collection
    rollout_steps=512,          # Steps per batch
    max_episode_steps=1000,     # Max moves per game
    
    # Scenarios: which player counts to train on
    num_of_players=(2, 4, 6),   # List of even numbers 2-6
    
    # Evaluation
    save_interval=10,           # Save every N PPO updates
    eval_episodes=8,            # Games to evaluate per checkpoint
    deterministic_eval=True,    # Greedy action selection in eval
    
    # Learning
    learning_rate=1e-4,         # Adam learning rate
    update_epochs=4,            # PPO update passes
    minibatch_size=128,         # PPO minibatch size
    
    # Visualization
    visualize=False,            # Show training with GUI
    visualize_every=50,         # Update visualization every N steps
    tensorboard=False,          # Log to TensorBoard
    
    # Paths
    checkpoint_dir="./checkpoints",
    log_dir="./training_logs",
)
```

### Output Files

After training, you'll find:

```
training_logs/
├─ ppo_training.csv           # Episode statistics
│  └─ Columns: total_steps, episode, episode_return, episode_length, 
│             episode_completion, winner, players, colours, ...
├─ ppo_evaluation.csv         # Evaluation metrics
│  └─ Columns: total_steps, update, eval_completion_rate, 
│             eval_games_completed, eval_mean_return, ...
└─ ppo_updates.csv            # Training update statistics
   └─ Columns: total_steps, update, loss, policy_loss, value_loss, 
              entropy, best_completion_rate, ...

checkpoints/
├─ ppo_latest.pt              # Latest checkpoint (always saved)
└─ best_model.pt              # Best by completion rate
```

### Analyzing Results

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load training logs
training = pd.read_csv("training_logs/ppo_training.csv")
evaluation = pd.read_csv("training_logs/ppo_evaluation.csv")
updates = pd.read_csv("training_logs/ppo_updates.csv")

# Plot win rate over time
evaluation_wins = evaluation['eval_games_completed'].values
plt.plot(evaluation['total_steps'], evaluation_wins)
plt.xlabel("Training Steps")
plt.ylabel("Games Won (out of eval_episodes)")
plt.title("Evaluation Performance Over Training")
plt.show()

# Analyze episode lengths by completion type
for completion_type in training['episode_completion'].unique():
    mask = training['episode_completion'] == completion_type
    avg_length = training[mask]['episode_length'].mean()
    print(f"{completion_type}: avg length = {avg_length:.1f} moves")
```

---

## Troubleshooting

### Issue: Agent not learning (win rate stays near 0%)

**Possible Causes**:
1. Learning rate too high (causes divergence)
   - Solution: Reduce `learning_rate` to 5e-5
2. Reward scale incorrect
   - Solution: Check reward values in `env.py` init
3. Insufficient training time
   - Solution: Increase `total_timesteps` to 10M+

### Issue: Training is unstable (high variance in rewards)

**Solutions**:
1. Increase `gae_lambda` to 0.98 for less bias
2. Decrease `clip_coef` to 0.1 for tighter clipping
3. Reduce `ent_coef` to 0.001 to focus less on exploration

### Issue: Agent learns but then forgets (performance drops)

**Causes**:
1. Continuing to train after convergence
   - Solution: Monitor validation set, stop when plateauing
2. Learning rate too high for fine-tuning
   - Solution: Reduce by 10x once at 70%+ win rate

---

## References

- Schulman et al., "Proximal Policy Optimization Algorithms" (https://arxiv.org/abs/1707.06347)
- Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation" (https://arxiv.org/abs/1506.02438)
- OpenAI PPO Implementation: https://github.com/openai/baselines

---

## License & Notes

This implementation is designed for the University of Agder Chinese Checkers RL project. The algorithm and reward structure are tailored specifically for the hexagonal board and 10-piece variant.

**Key Design Decisions**:
- Dense rewards to provide learning signal every step
- Modular player count support via scenario generation
- Invalid action masking for hard constraints
- Completion rate as primary evaluation metric
- Conservative learning rate for stability

---

**Last Updated**: May 2026
**Version**: 2.0 (Complete Game Learning)
