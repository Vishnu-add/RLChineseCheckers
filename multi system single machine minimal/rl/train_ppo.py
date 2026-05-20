"""Self-play PPO trainer for the existing Chinese Checkers engine."""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import copy
import random

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from rl.env import RLChineseCheckersEnv
    from rl.ppo_agent import PPOAgent, PPOConfig
else:
    from .env import RLChineseCheckersEnv
    from .ppo_agent import PPOAgent, PPOConfig


OPPOSITE_PAIRS = (
    ("red", "blue"),
    ("lawn green", "gray0"),
    ("yellow", "purple"),
)
REWARD_VERSION = "dense_target_v2"


@dataclass
class TrainConfig:
    total_timesteps: int = 5_000_000
    rollout_steps: int = 512
    max_episode_steps: int = 1000
    num_of_players: Sequence[int] = (2,)
    all_combinations: bool = False
    seed: int = 7
    checkpoint_dir: Optional[str] = None
    log_dir: Optional[str] = None
    save_interval: int = 10
    eval_episodes: int = 8
    deterministic_eval: bool = True
    tensorboard: bool = False
    visualize: bool = False
    visualize_every: int = 50
    learning_rate: float = 5e-5
    update_epochs: int = 4
    minibatch_size: int = 128
    entropy_coef: float = 0.08
    memory_cleanup_interval: int = 5
    strict_training: bool = True
    opponent_pool_size: int = 5
    opponent_pool_size: int = 5


def build_colour_scenarios(config: TrainConfig) -> List[Tuple[str, ...]]:
    """
    Build colour/player combinations for training.
    
    If num_of_players is provided, generates all valid combinations for those counts.
    Otherwise generates combinations for all even player counts from 2 to 6.
    
    Args:
        config: TrainConfig with num_of_players list
        
    Returns:
        List of colour tuples representing player scenarios
    """
    scenarios: List[Tuple[str, ...]] = []
    
    # Use num_of_players if provided, otherwise default to (2,)
    player_counts = list(config.num_of_players) if config.num_of_players else [2]
    
    for player_count in sorted(set(player_counts)):
        # Validate player count
        if player_count % 2 != 0 or player_count < 2 or player_count > 6:
            print(f"Warning: skipping invalid player count {player_count} (must be even, 2-6)")
            continue
        
        pair_count = player_count // 2
        
        # Generate all combinations of opposite pairs
        for pair_group in itertools.combinations(OPPOSITE_PAIRS, pair_count):
            scenario = tuple(colour for pair in pair_group for colour in pair)
            scenarios.append(scenario)
    
    # If no valid scenarios, default to 2-player
    if not scenarios:
        print("Warning: no valid scenarios generated, defaulting to 2-player red vs blue")
        scenarios = [("red", "blue")]
    
    return scenarios


class ScenarioSampler:
    """Cycles through scenarios in shuffled rounds so all combinations are seen."""

    def __init__(self, scenarios: Sequence[Tuple[str, ...]], seed: int):
        self.scenarios = list(scenarios)
        self.rng = np.random.default_rng(seed)
        self.order: List[int] = []
        self.position = 0
        self._reshuffle()

    def _reshuffle(self):
        self.order = list(range(len(self.scenarios)))
        self.rng.shuffle(self.order)
        self.position = 0

    def next(self) -> Tuple[str, ...]:
        if self.position >= len(self.order):
            self._reshuffle()
        scenario = self.scenarios[self.order[self.position]]
        self.position += 1
        return scenario


class TrainingVisualizer:
    """Non-blocking Tkinter visualizer for self-play training."""

    def __init__(self, env: RLChineseCheckersEnv):
        from checkers_gui import BoardGUI
        import tkinter as tk

        self.tk = tk
        self.gui = BoardGUI(env.board, env.all_pins())
        self.status_var = tk.StringVar(value="Training visualization starting...")
        self.status_label = tk.Label(
            self.gui.root,
            textvariable=self.status_var,
            anchor="w",
            padx=8,
            pady=4,
            bg="white",
        )
        self.status_label.pack(side="bottom", fill="x")
        self.closed = False
        self.gui.root.protocol("WM_DELETE_WINDOW", self.close)

    def close(self):
        self.closed = True
        try:
            self.gui.root.destroy()
        except Exception:
            pass

    def update(self, env: RLChineseCheckersEnv, total_steps: int, episode: int, scenario):
        if self.closed:
            return
        try:
            self.gui.board = env.board
            self.gui.refresh(env.all_pins())
            self.status_var.set(
                f"step={total_steps} episode={episode} "
                f"players={len(scenario)} colours={','.join(scenario)} "
                f"turn={env.current_colour} move={env.move_count}"
            )
            self.gui.root.update_idletasks()
            self.gui.root.update()
        except self.tk.TclError:
            self.closed = True


def compute_gae(rewards, dones, values, last_value, gamma, gae_lambda):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        next_non_terminal = 1.0 - float(dones[t])
        next_value = float(last_value) if t == len(rewards) - 1 else float(values[t + 1])
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def append_csv(path: str, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def evaluate(agent: PPOAgent, config: TrainConfig, scenarios: Sequence[Tuple[str, ...]]) -> dict:
    """Run deterministic self-play evaluation with the current policy."""
    if not scenarios:
        return {
            "eval_mean_return": 0.0,
            "eval_mean_length": 0.0,
            "eval_wins": {},
            "eval_scenarios": {},
            "eval_completion_rate": 0.0,
            "eval_games_completed": 0,
        }
    
    first_scenario = scenarios[0]
    env = RLChineseCheckersEnv(
        colours=first_scenario,
        max_steps=config.max_episode_steps,
        seed=config.seed + 10_000,
    )
    
    wins = {}
    completions = {"WIN": 0, "TRUNCATED": 0, "DRAW": 0, "INACTIVITY": 0}
    lengths: List[int] = []
    returns: List[float] = []
    scenario_counts = {",".join(scenario): 0 for scenario in scenarios}
    eval_count = max(1, config.eval_episodes, len(scenarios))
    eval_plan = list(scenarios)
    if eval_count > len(eval_plan):
        for i in range(eval_count - len(eval_plan)):
            eval_plan.append(scenarios[i % len(scenarios)])

    for scenario in eval_plan[:eval_count]:
        scenario_key = ",".join(scenario)
        scenario_counts[scenario_key] = scenario_counts.get(scenario_key, 0) + 1
        obs = env.reset(colours=scenario)
        done = False
        total_reward = 0.0
        while not done:
            mask = env.get_valid_actions()
            if not mask.any():
                break
            action, _, _ = agent.act(obs, mask, deterministic=config.deterministic_eval)
            obs, reward, done, info = env.step(action)
            total_reward += reward
        
        if env.winner:
            wins[env.winner] = wins.get(env.winner, 0) + 1
        
        completion_type = info.get("episode_completion", "UNKNOWN")
        if completion_type in completions:
            completions[completion_type] += 1
        
        lengths.append(env.move_count)
        returns.append(total_reward)
    
    del env
    
    total_games = eval_count if eval_count > 0 else 1
    completion_rate = float(completions["WIN"]) / float(total_games) if total_games > 0 else 0.0
    
    return {
        "eval_mean_return": float(np.mean(returns)) if returns else 0.0,
        "eval_mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "eval_wins": wins,
        "eval_completions": completions,
        "eval_scenarios": scenario_counts,
        "eval_completion_rate": completion_rate,
        "eval_games_completed": completions["WIN"],
    }


def train(config: TrainConfig) -> PPOAgent:
    root = Path(__file__).resolve().parents[1]
    checkpoint_dir = config.checkpoint_dir or str(root / "checkpoints")
    log_dir = config.log_dir or str(root / "training_logs")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    writer = None
    if config.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=os.path.join(log_dir, "tensorboard"))
        except Exception as exc:
            print(f"TensorBoard disabled: {exc}")

    scenarios = build_colour_scenarios(config)
    sampler = ScenarioSampler(scenarios, config.seed)
    current_scenario = sampler.next()
    print(
        "Training scenarios: "
        + "; ".join(",".join(scenario) for scenario in scenarios)
    )

    env = RLChineseCheckersEnv(
        colours=current_scenario,
        max_steps=config.max_episode_steps,
        seed=config.seed,
    )
    visualizer = TrainingVisualizer(env) if config.visualize else None
    agent = PPOAgent(
        env.observation_dim,
        env.action_space.n,
        config=PPOConfig(
            learning_rate=config.learning_rate,
            update_epochs=config.update_epochs,
            minibatch_size=config.minibatch_size,
            ent_coef=config.entropy_coef,
        ),
        checkpoint_dir=checkpoint_dir,
    )
    checkpoint = agent.load()
    total_steps = int(checkpoint.get("total_steps", 0)) if checkpoint else 0
    update = int(checkpoint.get("update", 0)) if checkpoint else 0
    best_metric = checkpoint.get("best_metric") if checkpoint else None
    checkpoint_reward_version = (checkpoint.get("extra") or {}).get("reward_version") if checkpoint else None
    if checkpoint and checkpoint_reward_version != REWARD_VERSION:
        print(
            "Checkpoint weights loaded, but reward shaping changed; "
            "resetting best_model comparison metric."
        )
        best_metric = None
    if checkpoint:
        print(f"Resumed PPO from {agent.latest_path()} at step {total_steps}")
    else:
        print("No PPO checkpoint found; starting fresh")

    obs = env.reset(seed=config.seed, colours=current_scenario)
    training_colour = current_scenario[0]
    episode_return = 0.0
    episode_length = 0
    episode = 0
    csv_path = os.path.join(log_dir, "ppo_training.csv")
    eval_csv_path = os.path.join(log_dir, "ppo_evaluation.csv")
    opponent_pool = []

    while total_steps < config.total_timesteps:
        obs_buf = []
        mask_buf = []
        action_buf = []
        logprob_buf = []
        reward_buf = []
        done_buf = []
        value_buf = []

        for _ in range(config.rollout_steps):
            if env.done:
                current_scenario = sampler.next()
                training_colour = current_scenario[0]
                obs = env.reset(colours=current_scenario)
                episode_return = 0.0
                episode_length = 0
                if len(opponent_pool) < config.opponent_pool_size:
                    opponent_pool.append(copy.deepcopy(agent))

            obs = env.get_observation()
            mask = env.get_valid_actions()
            prev_colour = env.current_colour
            if prev_colour == training_colour:
                action, log_prob, value = agent.act(obs, mask, deterministic=False)
                obs_buf.append(obs)
                mask_buf.append(mask)
                action_buf.append(action)
                logprob_buf.append(log_prob)
                value_buf.append(value)
            else:
                opp_agent = random.choice(opponent_pool) if opponent_pool else agent
                action, _, _ = opp_agent.act(obs, mask, deterministic=True)

            next_obs, reward, done, info = env.step(action)
            obs = next_obs

            if prev_colour == training_colour:
                reward_buf.append(reward)
                done_buf.append(done)

            total_steps += 1
            episode_return += reward
            episode_length += 1
            obs = next_obs

            if done:
                episode += 1
                completion = info.get("episode_completion", "UNKNOWN")
                row = {
                    "total_steps": total_steps,
                    "update": update,
                    "episode": episode,
                    "episode_return": round(episode_return, 6),
                    "episode_length": episode_length,
                    "episode_completion": completion,
                    "winner": info.get("winner") or "",
                    "players": len(current_scenario),
                    "colours": ",".join(current_scenario),
                    "pins_in_goal": info.get("pins_in_goal", ""),
                    "total_distance": info.get("total_distance", ""),
                    "inactivity": 1 if completion == "INACTIVITY" else 0,
                }
                append_csv(csv_path, row)
                if writer:
                    writer.add_scalar("episode/return", episode_return, total_steps)
                    writer.add_scalar("episode/length", episode_length, total_steps)
                    writer.add_scalar("episode/completion_win", 1.0 if completion == "WIN" else 0.0, total_steps)
                    writer.add_scalar("episode/inactivity", 1 if completion == "INACTIVITY" else 0, total_steps)
                current_scenario = sampler.next()
                training_colour = current_scenario[0]
                obs = env.reset(colours=current_scenario)
                episode_return = 0.0
                episode_length = 0
                if len(opponent_pool) < config.opponent_pool_size:
                    opponent_pool.append(copy.deepcopy(agent))

            if visualizer and total_steps % max(1, config.visualize_every) == 0:
                visualizer.update(env, total_steps, episode, current_scenario)

            if total_steps >= config.total_timesteps:
                break

        values = np.asarray(value_buf, dtype=np.float32)
        rewards = np.asarray(reward_buf, dtype=np.float32)
        dones = np.asarray(done_buf, dtype=np.bool_)
        last_value = 0.0 if len(dones) and dones[-1] else agent.value(obs)
        advantages, returns = compute_gae(
            rewards,
            dones,
            values,
            last_value,
            agent.config.gamma,
            agent.config.gae_lambda,
        )

        batch = {
            "obs": np.asarray(obs_buf, dtype=np.float32),
            "masks": np.asarray(mask_buf, dtype=np.bool_),
            "actions": np.asarray(action_buf, dtype=np.int64),
            "log_probs": np.asarray(logprob_buf, dtype=np.float32),
            "advantages": advantages,
            "returns": returns.astype(np.float32),
        }
        metrics = agent.update(batch)
        update += 1

        eval_stats = {}
        if update % config.save_interval == 0 or total_steps >= config.total_timesteps:
            eval_stats = evaluate(agent, config, scenarios)
            # Use completion rate as primary metric (win rate), then return as tiebreaker
            metric = eval_stats.get("eval_completion_rate", 0.0)
            metric_secondary = eval_stats.get("eval_mean_return", 0.0)
            
            if best_metric is None or metric > best_metric[0] or (metric == best_metric[0] and metric_secondary > best_metric[1]):
                best_metric = (metric, metric_secondary)
                agent.save(
                    agent.best_path(),
                    total_steps=total_steps,
                    update=update,
                    best_metric=best_metric,
                    extra={"eval": eval_stats, "reward_version": REWARD_VERSION},
                )
                print(f"  New best model: completion_rate={metric:.4f}, return={metric_secondary:.4f}")
            
            agent.save(
                agent.latest_path(),
                total_steps=total_steps,
                update=update,
                best_metric=best_metric,
                extra={"eval": eval_stats, "reward_version": REWARD_VERSION},
            )
            
            # Log evaluation stats
            eval_row = {
                "total_steps": total_steps,
                "update": update,
                "eval_completion_rate": round(eval_stats.get("eval_completion_rate", 0.0), 4),
                "eval_games_completed": eval_stats.get("eval_games_completed", 0),
                "eval_mean_return": round(eval_stats.get("eval_mean_return", 0.0), 6),
                "eval_mean_length": round(eval_stats.get("eval_mean_length", 0.0), 2),
                "eval_wins": str(eval_stats.get("eval_wins", {})),
                "eval_completions": str(eval_stats.get("eval_completions", {})),
            }
            append_csv(eval_csv_path, eval_row)

        log_row = {
            "total_steps": total_steps,
            "update": update,
            **{key: round(value, 6) for key, value in metrics.items()},
            "best_completion_rate": "" if best_metric is None else round(float(best_metric[0]), 4),
            "best_return": "" if best_metric is None else round(float(best_metric[1]), 6),
        }
        append_csv(os.path.join(log_dir, "ppo_updates.csv"), log_row)
        if writer:
            for key, value in metrics.items():
                writer.add_scalar(f"ppo/{key}", value, total_steps)
            if best_metric:
                writer.add_scalar("best/completion_rate", best_metric[0], total_steps)
                writer.add_scalar("best/return", best_metric[1], total_steps)
        
        # Periodic progress printing
        if update % (config.save_interval * 2) == 0:
            best_rate = best_metric[0] if best_metric else 0.0
            print(
                f"[Step {total_steps:,}] Episode {episode} | "
                f"Best completion_rate={best_rate:.4f} | "
                f"Recent return={episode_return:.4f}"
            )
            if writer:
                if eval_stats:
                    writer.add_scalar("eval/mean_return", eval_stats["eval_mean_return"], total_steps)
                writer.flush()

        print(
            f"step={total_steps} update={update} "
            f"loss={metrics['loss']:.4f} entropy={metrics['entropy']:.4f} "
            f"players={len(current_scenario)} colours={','.join(current_scenario)} "
            f"best={best_metric if best_metric is not None else 'n/a'}"
        )

        del batch, obs_buf, mask_buf, action_buf, logprob_buf, reward_buf, done_buf, value_buf
        del values, rewards, dones, advantages, returns
        if update % max(1, config.memory_cleanup_interval) == 0:
            agent.cleanup_memory()
            gc.collect()

    agent.save(
        agent.latest_path(),
        total_steps=total_steps,
        update=update,
        best_metric=best_metric,
        extra={"reward_version": REWARD_VERSION},
    )
    if writer:
        writer.close()
    if visualizer:
        visualizer.close()
    return agent


def parse_args(argv=None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a masked PPO self-play agent.")
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument(
        "--colours",
        default="all",
        help="Comma-separated colours for one setup, or 'all' for sampled 2/4/6-player combinations.",
    )
    parser.add_argument(
        "--player-counts",
        default="2,4,6",
        help="Player counts to include when --colours all is used.",
    )
    parser.add_argument(
        "--single-colour-scenario",
        action="store_true",
        help="Use exactly --colours instead of all valid combinations.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--save-interval", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--visualize-every", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--entropy-coef", type=float, default=0.08)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--memory-cleanup-interval", type=int, default=1)
    parser.add_argument("--opponent-pool-size", type=int, default=5)
    args = parser.parse_args(argv)
    colours = tuple(colour.strip() for colour in args.colours.split(",") if colour.strip())
    player_counts = tuple(
        int(count.strip())
        for count in args.player_counts.split(",")
        if count.strip()
    )
    return TrainConfig(
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        max_episode_steps=args.max_episode_steps,
        num_of_players=player_counts,
        all_combinations=not args.single_colour_scenario,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        save_interval=args.save_interval,
        eval_episodes=args.eval_episodes,
        tensorboard=args.tensorboard,
        visualize=args.visualize,
        visualize_every=args.visualize_every,
        learning_rate=args.learning_rate,
        entropy_coef=args.entropy_coef,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        memory_cleanup_interval=args.memory_cleanup_interval,
        opponent_pool_size=args.opponent_pool_size,
    )


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
