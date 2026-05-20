"""
Quick start training script for Chinese Checkers PPO agent.

This script demonstrates how to train the agent with different player counts
and configurations.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from rl.train_ppo import train, TrainConfig


def main():
    """Run training with configurable player counts."""
    
    # ========== CONFIGURATION OPTIONS ==========
    
    # Option 1: Train for 2 players only (fastest, good for initial testing)
    config = TrainConfig(
        total_timesteps=3_000_000,
        num_of_players=(2,),           # Change this to (2, 4, 6) for all variants
        max_episode_steps=1000,
        eval_episodes=8,
        save_interval=10,
        learning_rate=5e-5,
        entropy_coef=0.08,
    )
    
    # Option 2: Train for 2 and 4 players
    # config = TrainConfig(
    #     total_timesteps=5_000_000,
    #     num_of_players=(2, 4),
    #     max_episode_steps=1000,
    #     eval_episodes=10,
    # )
    
    # Option 3: Train for all variants (2, 4, 6 players)
    # config = TrainConfig(
    #     total_timesteps=10_000_000,
    #     num_of_players=(2, 4, 6),
    #     max_episode_steps=1000,
    #     eval_episodes=12,
    # )
    
    # Option 4: Custom configuration
    # config = TrainConfig(
    #     total_timesteps=3_000_000,
    #     num_of_players=(2,),
    #     max_episode_steps=800,
    #     rollout_steps=256,
    #     eval_episodes=6,
    #     learning_rate=5e-5,         # Lower for more stable learning
    #     update_epochs=3,            # Fewer updates
    #     minibatch_size=256,
    #     save_interval=5,
    #     visualize=False,            # Set to True for training visualization
    #     tensorboard=True,           # Enable TensorBoard logging
    # )
    
    print(f"Starting training with config:")
    print(f"  Total timesteps: {config.total_timesteps:,}")
    print(f"  Player counts: {config.num_of_players}")
    print(f"  Max episode steps: {config.max_episode_steps}")
    print(f"  Learning rate: {config.learning_rate}")
    print()
    
    # Start training
    agent = train(config)
    print("Training complete!")


if __name__ == "__main__":
    main()
