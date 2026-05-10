"""
Evaluation script for trained PPO agent.

Loads a trained model and evaluates it on games, displaying statistics.
"""

import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from rl.ppo_agent import PPOAgent
from rl.env import RLChineseCheckersEnv, COLOUR_ORDER


def evaluate_agent(
    num_episodes: int = 20,
    player_counts: tuple = (2,),
    max_steps: int = 1000,
    deterministic: bool = True,
    checkpoint_path: str = None,
):
    """
    Evaluate a trained agent over multiple games.
    
    Args:
        num_episodes: Number of games to evaluate
        player_counts: Tuple of player counts to test
        max_steps: Maximum steps per game
        deterministic: Use greedy action selection
        checkpoint_path: Path to checkpoint (None = use default)
    """
    
    # Load agent
    agent = PPOAgent(1081, 611)
    checkpoint = agent.load_best() if not checkpoint_path else agent.load(checkpoint_path)
    
    if not checkpoint:
        print("ERROR: No checkpoint found. Train a model first!")
        return
    
    print(f"Loaded agent from checkpoint (step {checkpoint.get('total_steps', 'unknown')})")
    print()
    
    # Test each player count
    for player_count in player_counts:
        print(f"\n{'='*60}")
        print(f"Testing {player_count}-player games")
        print(f"{'='*60}")
        
        # Generate scenarios for this player count
        if player_count == 2:
            scenarios = [
                ("red", "blue"),
                ("lawn green", "gray0"),
                ("yellow", "purple"),
            ]
        elif player_count == 4:
            scenarios = [
                ("red", "blue", "lawn green", "gray0"),
                ("red", "blue", "yellow", "purple"),
                ("lawn green", "gray0", "yellow", "purple"),
            ]
        elif player_count == 6:
            scenarios = [("red", "lawn green", "yellow", "blue", "gray0", "purple")]
        else:
            print(f"Skipping unsupported player count: {player_count}")
            continue
        
        # Evaluate on each scenario
        completions = defaultdict(int)
        wins_by_player = defaultdict(int)
        lengths = []
        returns = []
        
        for scenario in scenarios:
            for episode in range(num_episodes // len(scenarios)):
                env = RLChineseCheckersEnv(
                    colours=scenario,
                    max_steps=max_steps,
                    seed=42 + episode,
                )
                
                obs = env.reset()
                done = False
                total_reward = 0.0
                
                while not done:
                    mask = env.get_valid_actions()
                    if not mask.any():
                        break
                    action, _, _ = agent.act(obs, mask, deterministic=deterministic)
                    obs, reward, done, info = env.step(action)
                    total_reward += reward
                
                # Record results
                completion = info.get("episode_completion", "UNKNOWN")
                completions[completion] += 1
                lengths.append(env.move_count)
                returns.append(total_reward)
                
                if env.winner:
                    wins_by_player[env.winner] += 1
        
        # Print statistics
        total_games = len(returns)
        print(f"\nResults ({total_games} games):")
        print(f"  Completion rate:")
        for completion_type in ["WIN", "TRUNCATED", "DRAW", "INACTIVITY"]:
            count = completions[completion_type]
            pct = 100.0 * count / total_games if total_games > 0 else 0.0
            print(f"    {completion_type:12s}: {count:3d} ({pct:5.1f}%)")
        
        if completions["WIN"] > 0:
            print(f"\n  Winners (out of {completions['WIN']} wins):")
            for player, count in sorted(wins_by_player.items(), key=lambda x: -x[1]):
                pct = 100.0 * count / completions["WIN"]
                print(f"    {player:15s}: {count:3d} ({pct:5.1f}%)")
        
        print(f"\n  Statistics:")
        print(f"    Mean game length: {np.mean(lengths):.1f} moves")
        print(f"    Median game length: {np.median(lengths):.1f} moves")
        print(f"    Max game length: {np.max(lengths):.1f} moves")
        print(f"    Mean return: {np.mean(returns):.4f}")
        print(f"    Std return: {np.std(returns):.4f}")
        
        # Win-only statistics
        win_lengths = [lengths[i] for i, c in enumerate([completions[k] for k in ["WIN"]*total_games]) if i < completions["WIN"]]
        if win_lengths:
            print(f"\n  Winning game lengths:")
            print(f"    Mean: {np.mean(win_lengths):.1f} moves")
            print(f"    Median: {np.median(win_lengths):.1f} moves")
            print(f"    Min: {np.min(win_lengths):.1f} moves")


def test_specific_game():
    """Test a specific game with detailed output."""
    
    agent = PPOAgent(1081, 611)
    agent.load_best()
    
    env = RLChineseCheckersEnv(
        colours=("red", "blue"),
        max_steps=1000,
        seed=123,
    )
    
    print("Playing a detailed game: Red vs Blue")
    print("-" * 60)
    
    obs = env.reset()
    done = False
    move_count = 0
    
    while not done:
        mask = env.get_valid_actions()
        if not mask.any():
            print("No legal moves available!")
            break
        
        action, log_prob, value = agent.act(obs, mask, deterministic=True)
        obs, reward, done, info = env.step(action)
        move_count += 1
        
        # Print every 50 moves or on important events
        if move_count % 50 == 0 or info.get("winner"):
            print(
                f"Move {move_count:3d} | Player: {env.current_colour:15s} | "
                f"Reward: {reward:7.4f} | Pins in goal: {info['pins_in_goal']}/10 | "
                f"Distance: {info['total_distance']}"
            )
    
    print("-" * 60)
    completion = info.get("episode_completion", "UNKNOWN")
    print(f"\nGame Result: {completion}")
    if env.winner:
        print(f"Winner: {env.winner}")
    print(f"Total moves: {move_count}")
    print(f"Total reward: {sum([reward]):.4f}")


def main():
    """Main evaluation function."""
    
    print("Chinese Checkers PPO Agent Evaluation")
    print("=" * 60)
    print()
    
    # Evaluate on different player counts
    evaluate_agent(
        num_episodes=12,              # Total episodes
        player_counts=(2,),           # Change to (2, 4, 6) for all variants
        max_steps=1000,
        deterministic=True,
    )
    
    # Play a detailed game
    print("\n" + "=" * 60)
    print("Playing a detailed example game:")
    print("=" * 60)
    # test_specific_game()


if __name__ == "__main__":
    main()
