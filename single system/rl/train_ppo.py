"""Self-play PPO trainer for the existing Chinese Checkers engine."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from rl.env import RLChineseCheckersEnv
    from rl.ppo_agent import PPOAgent, PPOConfig
else:
    from .env import RLChineseCheckersEnv
    from .ppo_agent import PPOAgent, PPOConfig


@dataclass
class TrainConfig:
    total_timesteps: int = 20_000
    rollout_steps: int = 1024
    max_episode_steps: int = 500
    colours: Sequence[str] = ("red", "blue")
    seed: int = 7
    checkpoint_dir: Optional[str] = None
    log_dir: Optional[str] = None
    save_interval: int = 5
    eval_episodes: int = 4
    deterministic_eval: bool = True
    tensorboard: bool = False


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


def evaluate(agent: PPOAgent, config: TrainConfig) -> dict:
    """Run short deterministic self-play evaluation with the current policy."""
    env = RLChineseCheckersEnv(
        colours=config.colours,
        max_steps=config.max_episode_steps,
        seed=config.seed + 10_000,
    )
    wins = {colour: 0 for colour in config.colours}
    lengths: List[int] = []
    returns: List[float] = []
    for _ in range(config.eval_episodes):
        obs = env.reset()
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
        lengths.append(env.move_count)
        returns.append(total_reward)
    return {
        "eval_mean_return": float(np.mean(returns)) if returns else 0.0,
        "eval_mean_length": float(np.mean(lengths)) if lengths else 0.0,
        "eval_wins": wins,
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

    env = RLChineseCheckersEnv(
        colours=config.colours,
        max_steps=config.max_episode_steps,
        seed=config.seed,
    )
    agent = PPOAgent(
        env.observation_dim,
        env.action_space.n,
        config=PPOConfig(),
        checkpoint_dir=checkpoint_dir,
    )
    checkpoint = agent.load()
    total_steps = int(checkpoint.get("total_steps", 0)) if checkpoint else 0
    update = int(checkpoint.get("update", 0)) if checkpoint else 0
    best_metric = checkpoint.get("best_metric") if checkpoint else None
    if checkpoint:
        print(f"Resumed PPO from {agent.latest_path()} at step {total_steps}")
    else:
        print("No PPO checkpoint found; starting fresh")

    obs = env.reset(seed=config.seed)
    episode_return = 0.0
    episode_length = 0
    episode = 0
    csv_path = os.path.join(log_dir, "ppo_training.csv")

    while total_steps < config.total_timesteps:
        obs_buf = []
        mask_buf = []
        action_buf = []
        logprob_buf = []
        reward_buf = []
        done_buf = []
        value_buf = []

        for _ in range(config.rollout_steps):
            mask = env.get_valid_actions()
            if not mask.any():
                obs = env.reset()
                episode_return = 0.0
                episode_length = 0
                mask = env.get_valid_actions()

            action, log_prob, value = agent.act(obs, mask, deterministic=False)
            next_obs, reward, done, info = env.step(action)

            obs_buf.append(obs)
            mask_buf.append(mask)
            action_buf.append(action)
            logprob_buf.append(log_prob)
            reward_buf.append(reward)
            done_buf.append(done)
            value_buf.append(value)

            total_steps += 1
            episode_return += reward
            episode_length += 1
            obs = next_obs

            if done:
                episode += 1
                row = {
                    "total_steps": total_steps,
                    "update": update,
                    "episode": episode,
                    "episode_return": round(episode_return, 6),
                    "episode_length": episode_length,
                    "winner": info.get("winner") or "",
                }
                append_csv(csv_path, row)
                if writer:
                    writer.add_scalar("episode/return", episode_return, total_steps)
                    writer.add_scalar("episode/length", episode_length, total_steps)
                obs = env.reset()
                episode_return = 0.0
                episode_length = 0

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
            eval_stats = evaluate(agent, config)
            metric = eval_stats["eval_mean_return"]
            if best_metric is None or metric > best_metric:
                best_metric = metric
                agent.save(
                    agent.best_path(),
                    total_steps=total_steps,
                    update=update,
                    best_metric=best_metric,
                    extra={"eval": eval_stats},
                )
            agent.save(
                agent.latest_path(),
                total_steps=total_steps,
                update=update,
                best_metric=best_metric,
                extra={"eval": eval_stats},
            )

        log_row = {
            "total_steps": total_steps,
            "update": update,
            **{key: round(value, 6) for key, value in metrics.items()},
            "best_metric": "" if best_metric is None else round(float(best_metric), 6),
        }
        append_csv(os.path.join(log_dir, "ppo_updates.csv"), log_row)
        if writer:
            for key, value in metrics.items():
                writer.add_scalar(f"ppo/{key}", value, total_steps)
            if eval_stats:
                writer.add_scalar("eval/mean_return", eval_stats["eval_mean_return"], total_steps)

        print(
            f"step={total_steps} update={update} "
            f"loss={metrics['loss']:.4f} entropy={metrics['entropy']:.4f} "
            f"best={best_metric if best_metric is not None else 'n/a'}"
        )

    agent.save(agent.latest_path(), total_steps=total_steps, update=update, best_metric=best_metric)
    if writer:
        writer.close()
    return agent


def parse_args(argv=None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a masked PPO self-play agent.")
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--colours", default="red,blue")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--save-interval", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args(argv)
    colours = tuple(colour.strip() for colour in args.colours.split(",") if colour.strip())
    return TrainConfig(
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        max_episode_steps=args.max_episode_steps,
        colours=colours,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        save_interval=args.save_interval,
        eval_episodes=args.eval_episodes,
        tensorboard=args.tensorboard,
    )


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()

