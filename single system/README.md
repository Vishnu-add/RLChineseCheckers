## README: What was implemented

### Summary

I added an AlphaZero-style self-play training path for the `single system` Chinese Checkers implementation.

### Key changes

- `single system/rl/az_agent.py`
  - Added `AZAgent`, a policy/value agent wrapper using the existing `PPOAgent` model architecture
  - Supports policy/value prediction and an AlphaZero-style training step

- `single system/rl/train_az.py`
  - Added self-play training with MCTS
  - Added scenario sampling for 2/4/6-player training combinations
  - Added replay generation from self-play episodes
  - Added batch training on policy targets and value targets
  - Added logging to CSV and checkpoint saving

- `single system/checkers_main.py`
  - Added CLI mode `--rl-mode train-az`
  - Added `run_training_az_from_args(...)` to start AZ training from command-line options

- `single system/rl/__init__.py`
  - Exported `AZAgent` and `AZConfig` for module imports

### Fixes made

- Added missing `gamma` field to `AZTrainConfig`
- Added `--gamma` CLI parser option
- Fixed checkpoint path defaults for `train_az` to use the local `single system` folder instead of the multi-system folder
- Added safe checkpoint load handling so incompatible checkpoints do not crash training

---

## How to run

From the repository root:

```bash
python "single system/checkers_main.py" --rl-mode train-az
```

Optional arguments:

- `--checkpoint-dir` to choose where models are saved
- `--log-dir` to choose where training logs are written
- `--total-timesteps` to control training duration
- `--rollout-steps` to control batch size / number of self-play games
- `--max-episode-steps` to cap episode length
- `--player-counts` to specify 2/4/6 player scenarios
- `--learning-rate`, `--batch-size`, `--epochs`, `--entropy-coef`, `--value-loss-coef`, `--weight-decay`, `--c-puct`

Example with explicit folders:

```bash
python "single system/checkers_main.py" --rl-mode train-az \
  --checkpoint-dir "single system/checkpoints" \
  --log-dir "single system/training_logs"
```

---

## Notes

- Checkpoints and logs now default to:
  - `single system/checkpoints/`
  - `single system/training_logs/`

- If a checkpoint is incompatible with the current environment shape, training will start from scratch instead of failing.

