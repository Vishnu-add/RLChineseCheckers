FINAL Chinese Checkers PPO RL Setup

Files:
- env.py
- ppo_model.py
- train_ppo.py
- eval.py

Run training:
python train_ppo.py

Run training with GUI:
python train_ppo.py --render

Resume:
python train_ppo.py --resume checkpoints/ppo_update_50.pt

Evaluate:
python eval.py --render
