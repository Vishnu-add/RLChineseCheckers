# Complete Training Guide - Chinese Checkers RL Agent

## Getting Started

### Step 1: Verify Setup

Before training, ensure you have:

```bash
# Check Python version
python --version  # Should be 3.8+

# Check dependencies
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import numpy; print(f'NumPy: {numpy.__version__}')"
```

### Step 2: Start Simple Training

**For initial testing (recommended)**:

```bash
cd multi\ system\ single\ machine\ minimal/
python quick_train.py
```

This will:
- Train on 2-player games only
- Run for 5 million steps
- Take ~24-48 hours depending on hardware
- Show progress updates every 10 updates
- Save checkpoints to `checkpoints/` every 10 updates
- Log results to `training_logs/`

**Expected Output** (first few seconds):
```
Training scenarios: red,blue; lawn green,gray0; yellow,purple
Starting training...
Step 0 | Episode 0 | Best completion_rate=0.0000 | Recent return=0.0000
[Step 512] Episode 3 | Best completion_rate=0.0000 | Recent return=-15.3421
```

### Step 3: Monitor Training Progress

While training runs, monitor the logs:

```bash
# Watch evaluation metrics
tail -f training_logs/ppo_evaluation.csv

# Watch update statistics
tail -f training_logs/ppo_updates.csv

# Watch individual episodes
tail -f training_logs/ppo_training.csv
```

**Expected Progression** (ppo_evaluation.csv):

```
Update 10:  completion_rate=0.0000  (agent just learning)
Update 50:  completion_rate=0.0625  (first wins!)
Update 100: completion_rate=0.1250  (steady improvement)
Update 200: completion_rate=0.3750
Update 500: completion_rate=0.6250  (good progress)
Update 1000: completion_rate=0.8750 (near convergence)
```

## Advanced Training Configurations

### Configuration 1: Quick Test (1M steps)

For rapid testing of the new system:

```python
from rl.train_ppo import train, TrainConfig

config = TrainConfig(
    total_timesteps=1_000_000,      # Quick test
    num_of_players=(2,),            # 2-player only
    max_episode_steps=1000,
    eval_episodes=4,                # Minimal evaluation
    save_interval=5,
    learning_rate=1e-4,
)

train(config)
```

**Expected Time**: 2-4 hours
**Expected Outcome**: ~50-70% win rate

### Configuration 2: Standard Training (5M steps)

For production training on 2-player:

```python
config = TrainConfig(
    total_timesteps=5_000_000,      # Full training
    num_of_players=(2,),
    max_episode_steps=1000,
    eval_episodes=8,
    save_interval=10,
)
```

**Expected Time**: 24-48 hours
**Expected Outcome**: >80% win rate

### Configuration 3: Multi-Player Training (10M steps)

For 2, 4, and 6 player variants:

```python
config = TrainConfig(
    total_timesteps=10_000_000,     # Extended training
    num_of_players=(2, 4, 6),       # All variants
    max_episode_steps=1000,
    eval_episodes=12,               # More evaluation
    save_interval=10,
    learning_rate=1e-4,
)
```

**Expected Time**: 4-5 days
**Expected Outcomes**:
- 2-player: >85%
- 4-player: >75%
- 6-player: >65%

### Configuration 4: Aggressive Learning (faster convergence)

```python
config = TrainConfig(
    total_timesteps=3_000_000,
    num_of_players=(2,),
    max_episode_steps=800,          # Shorter episodes
    rollout_steps=256,              # Smaller batches
    update_epochs=3,                # Fewer updates
    minibatch_size=64,              # Smaller minibatches
    learning_rate=5e-5,             # Lower learning rate
    eval_episodes=6,
    save_interval=5,
)
```

**Expected Time**: 12-18 hours
**Trade-off**: Slightly lower final performance for faster convergence

### Configuration 5: Stable Training (maximum convergence)

```python
config = TrainConfig(
    total_timesteps=8_000_000,
    num_of_players=(2,),
    max_episode_steps=1200,         # Longer episodes
    rollout_steps=512,              # Large batches
    update_epochs=5,                # More updates
    minibatch_size=128,
    learning_rate=5e-5,             # Conservative
    gae_lambda=0.98,                # Less bias
    eval_episodes=12,
    save_interval=15,
)
```

**Expected Time**: 4-5 days
**Trade-off**: Slower but very stable convergence

## Understanding Training Metrics

### Key Metrics Explained

#### 1. `eval_completion_rate`
- **Definition**: Fraction of evaluation games won
- **Range**: 0.0 (never wins) to 1.0 (always wins)
- **Target**: > 0.8 (80%)
- **Example**: 
  - 0.25 = 2 wins out of 8 evaluation games
  - 0.75 = 6 wins out of 8 evaluation games

#### 2. `eval_mean_return`
- **Definition**: Average total reward per game
- **Expected Range**: -50 to +70
- **Interpretation**:
  - Negative = mostly truncated/inactivity games
  - -10 to +10 = games won and lost mixed
  - +30+ = mostly winning games

#### 3. `eval_mean_length`
- **Definition**: Average number of moves per game
- **Expected Range**: 50 to 500
- **Interpretation**:
  - 50-100 = very efficient play (good!)
  - 200-300 = decent play
  - 400+ = inefficient play (needs improvement)

#### 4. Episode Completions Breakdown

**From ppo_training.csv**:
```
episode_completion | Count | Meaning
WIN                | 150   | Reached goal
TRUNCATED          | 50    | Hit max steps without winning
DRAW               | 10    | All players stuck
INACTIVITY         | 5     | No progress for 100 steps
```

**Good Distribution**:
- WIN: 80%+
- TRUNCATED: <15%
- DRAW: <5%
- INACTIVITY: <5%

### Plotting Training Progress

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load evaluation log
eval_log = pd.read_csv("training_logs/ppo_evaluation.csv")

# Plot completion rate over time
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(eval_log['total_steps'], eval_log['eval_completion_rate'], 'b-')
plt.xlabel("Training Steps")
plt.ylabel("Completion Rate")
plt.title("Win Rate Over Training")
plt.grid()

# Plot mean return
plt.subplot(1, 2, 2)
plt.plot(eval_log['total_steps'], eval_log['eval_mean_return'], 'r-')
plt.xlabel("Training Steps")
plt.ylabel("Mean Return")
plt.title("Average Reward Over Training")
plt.grid()

plt.tight_layout()
plt.show()
```

## Evaluating Results

### After Training Completes

```bash
# Run evaluation
python evaluate.py

# Or in Python
from evaluate import evaluate_agent

evaluate_agent(
    num_episodes=20,
    player_counts=(2,),  # or (2, 4, 6)
    max_steps=1000,
    deterministic=True,
)
```

### Expected Output:

```
Testing 2-player games
============================================================

Results (20 games):
  Completion rate:
    WIN                : 17 ( 85.0%)
    TRUNCATED          :  2 ( 10.0%)
    DRAW               :  1 (  5.0%)
    INACTIVITY         :  0 (  0.0%)

  Winners (out of 17 wins):
    red                :  9 ( 52.9%)
    blue               :  8 ( 47.1%)

  Statistics:
    Mean game length: 94.3 moves
    Median game length: 87.0 moves
    Max game length: 156.0 moves
    Mean return: 42.3456
    Std return: 8.9123

  Winning game lengths:
    Mean: 89.4 moves
    Median: 85.0 moves
    Min: 65.0 moves
```

## Troubleshooting During Training

### Issue 1: Win Rate Not Increasing

**Symptom**: `eval_completion_rate` stays near 0% for hours

**Diagnosis**:
1. Check `ppo_training.csv` for episode completion breakdown
2. Count WIN vs TRUNCATED vs DRAW

**Solutions**:

If mostly TRUNCATED:
```python
# Episode running out of time, increase limit
config.max_episode_steps = 1500  # was 1000
```

If mostly DRAW:
```python
# Agents getting stuck, lower step penalty
# Edit env.py, reduce step_penalty from 0.01 to 0.005
```

If mostly INACTIVITY:
```python
# Agents hitting inactivity threshold too early
# Edit env.py, increase inactivity_threshold from 100 to 200
```

### Issue 2: Reward Oscillating

**Symptom**: `eval_mean_return` bounces between +50 and -30

**Diagnosis**: Learning rate too high or network instability

**Solutions**:
```python
# Reduce learning rate
config.learning_rate = 5e-5  # was 1e-4

# Or increase batch size
config.minibatch_size = 256  # was 128
```

### Issue 3: Very Slow Training

**Symptom**: Takes 100+ hours for 5M steps

**Causes**:
1. Running on CPU instead of GPU
2. Old GPU with low memory
3. Too large network

**Check**:
```python
# In training, should see GPU usage
nvidia-smi watch -n 1

# Or check PyTorch device
import torch
print(torch.cuda.is_available())  # Should be True
print(torch.cuda.current_device())
```

**Solutions**:
- Reduce network size: `hidden_sizes=(256, 256)` in PPOConfig
- Reduce eval frequency: `save_interval=20`
- Reduce total steps for testing

### Issue 4: Model Training But Performance Plateaus

**Symptom**: Win rate reaches ~60% then doesn't improve

**Diagnosis**: Algorithm reached local maximum or learning rate too high

**Solutions**:
```python
# Option 1: Lower learning rate for fine-tuning
# Stop current training
# Modify saved checkpoint learning rate and continue

# Option 2: Increase exploration
config.ent_coef = 0.02  # was 0.01
config.update_epochs = 5  # more updates

# Option 3: Add curriculum - restart training on different scenarios
config.num_of_players = (4,)  # Train on 4-player games
```

## Continuing Training

### Resume from Checkpoint

Training automatically resumes if you run the same config again:

```bash
# Training will load from checkpoints/ppo_latest.pt
python quick_train.py
```

### Switch Configurations

```python
# Train on 2-player for 5M steps
config1 = TrainConfig(
    total_timesteps=5_000_000,
    num_of_players=(2,),
)
agent = train(config1)

# Continue training, add 4-player games
config2 = TrainConfig(
    total_timesteps=8_000_000,  # 3M more steps
    num_of_players=(2, 4),      # Added 4-player
)
agent = train(config2)
```

## Performance Optimization

### Using GPU

Ensure GPU is used (automatic if CUDA available):

```python
# Check in training output - should see GPU in use
# If not, install GPU PyTorch:
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Batch Processing

```python
# Process multiple independent training runs
import multiprocessing

def run_training(seed):
    config = TrainConfig(seed=seed + 1000)
    train(config)

with multiprocessing.Pool(2):  # 2 parallel trainings
    seeds = [1, 2]
    pool.map(run_training, seeds)
```

## Best Practices

1. **Start Simple**: Test with 2-player, low step count (1M) first
2. **Monitor Carefully**: Check logs every 1-2 hours initially
3. **Document Settings**: Save configurations that work well
4. **Version Control**: Track best checkpoints separately
5. **Evaluate Regularly**: Run evaluation every 50M training steps
6. **Patience**: Full convergence takes time; expect 24-48 hours minimum

## Next Steps After Training

1. **Test Multi-Player**: If training on 2-player, evaluate on 4/6-player
2. **Benchmark Performance**: Run extended evaluation (100+ games)
3. **Analyze Failures**: Check what games the agent loses
4. **Fine-Tune**: Adjust rewards based on failure analysis
5. **Deploy**: Use best_model.pt for production

## Files Created/Modified

**New Files**:
- `quick_train.py` - Training launcher
- `evaluate.py` - Evaluation script
- `PPO_README.md` - Algorithm documentation
- `IMPLEMENTATION_SUMMARY.md` - Change summary
- `TRAINING_GUIDE.md` - This file

**Modified Files**:
- `rl/env.py` - Enhanced rewards and termination
- `rl/train_ppo.py` - Modular configuration
- `rl/ppo_agent.py` - Network adjustments

## Support Resources

1. **PPO_README.md**: Detailed algorithm explanation
2. **IMPLEMENTATION_SUMMARY.md**: Overview of changes
3. **quick_train.py**: Working training example
4. **evaluate.py**: Evaluation example
5. Training logs in `training_logs/`: Real training data

---

**Happy Training! 🎮🤖**

For questions or issues, refer to the comprehensive PPO_README.md or check the training logs for specific metrics.
