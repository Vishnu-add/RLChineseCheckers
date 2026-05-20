"""AlphaZero-style self-play trainer for single-system Chinese Checkers."""

from __future__ import annotations

import argparse
import csv
import copy
import gc
import itertools
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from rl.action_space import ChineseCheckersActionSpace
    from rl.az_agent import AZAgent, AZConfig
    from rl.env import RLChineseCheckersEnv
    from rl.train_ppo import TrainingVisualizer
else:
    from .action_space import ChineseCheckersActionSpace
    from .az_agent import AZAgent, AZConfig
    from .env import RLChineseCheckersEnv
    from .train_ppo import TrainingVisualizer


OPPOSITE_PAIRS = (
    ("red", "blue"),
    ("lawn green", "gray0"),
    ("yellow", "purple"),
)
COLOUR_ORDER = ["red", "lawn green", "yellow", "blue", "gray0", "purple"]


@dataclass
class AZTrainConfig:
    total_iterations: int = 100
    games_per_iteration: int = 32
    num_simulations: int = 32
    max_episode_steps: int = 700
    player_counts: Sequence[int] = (2, 3, 4, 5, 6)
    colours: Sequence[str] = tuple(COLOUR_ORDER)
    eval_games: int = 16
    seed: int = 7
    checkpoint_dir: Optional[str] = None
    log_dir: Optional[str] = None
    learning_rate: float = 5e-5
    batch_size: int = 128
    epochs: int = 2
    hidden_sizes: Sequence[int] = (256, 256)
    entropy_coef: float = 0.01
    value_loss_coef: float = 1.0
    weight_decay: float = 1e-4
    c_puct: float = 1.2
    gamma: float = 0.99
    temperature: float = 1.0
    temperature_decay: float = 0.99
    tensorboard: bool = False
    memory_cleanup_interval: int = 1


class MCTSNode:
    def __init__(self, prior: float = 0.0):
        self.visit_count = 0
        self.value_sum = 0.0
        self.prior = prior
        self.children: Dict[int, MCTSNode] = {}

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / float(self.visit_count)

    @property
    def is_expanded(self) -> bool:
        return bool(self.children)

    def expand(self, action_priors: Dict[int, float]):
        for action, prior in action_priors.items():
            if action not in self.children:
                self.children[action] = MCTSNode(prior=prior)

    def backup(self, value: float):
        self.visit_count += 1
        self.value_sum += value


def build_scenarios(config: AZTrainConfig) -> List[Tuple[str, ...]]:
    colours = [colour for colour in config.colours if colour]
    scenarios: List[Tuple[str, ...]] = []
    valid_counts = sorted({int(count) for count in config.player_counts if 2 <= int(count) <= len(colours)})
    for count in valid_counts:
        for combo in itertools.combinations(colours, count):
            scenarios.append(combo)
    return scenarios or [("red", "blue")]


class ScenarioSampler:
    def __init__(self, scenarios: Sequence[Tuple[str, ...]], seed: int):
        self.scenarios = list(scenarios)
        self.rng = np.random.default_rng(seed)
        self.order = list(range(len(self.scenarios)))
        self.rng.shuffle(self.order)
        self.position = 0

    def next(self) -> Tuple[str, ...]:
        if self.position >= len(self.order):
            self.rng.shuffle(self.order)
            self.position = 0
        scenario = self.scenarios[self.order[self.position]]
        self.position += 1
        return scenario


def append_csv(path: str, row: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def softmax_masked(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float64)
    logits[~mask] = -1e9
    max_logits = np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(logits - max_logits)
    exps *= mask.astype(np.float64)
    total = np.sum(exps, axis=-1, keepdims=True)
    total[total == 0.0] = 1.0
    return exps / total


def run_mcts(root_env: RLChineseCheckersEnv, agent: AZAgent, action_space: ChineseCheckersActionSpace, num_simulations: int, c_puct: float) -> np.ndarray:
    root = MCTSNode()
    root_mask = root_env.get_valid_actions()
    root_obs = root_env.get_observation()
    school_probs, _ = agent.policy_value(root_obs, root_mask)
    legal_actions = np.flatnonzero(root_mask)
    priors = {int(a): float(school_probs[a]) for a in legal_actions}
    root.expand(priors)

    for _ in range(num_simulations):
        node = root
        sim_env = copy.deepcopy(root_env)
        search_path = [node]
        while node.is_expanded and not sim_env.done:
            total_visits = float(sum(child.visit_count for child in node.children.values()) + 1)
            best_score = -float("inf")
            best_action = -1
            for action, child in node.children.items():
                u = c_puct * child.prior * math.sqrt(total_visits) / (1 + child.visit_count)
                score = child.q_value + u
                if score > best_score:
                    best_score = score
                    best_action = action
            if best_action < 0:
                break
            _, _, done, _ = sim_env.step(best_action)
            node = node.children[best_action]
            search_path.append(node)
            if done:
                break

        if sim_env.done:
            if sim_env.winner is None:
                leaf_value = 0.0
            else:
                leaf_value = 1.0 if sim_env.winner == root_env.current_colour else -1.0
        else:
            obs = sim_env.get_observation()
            mask = sim_env.get_valid_actions()
            probs, value = agent.policy_value(obs, mask)
            legal_actions = np.flatnonzero(mask)
            action_priors = {int(a): float(probs[a]) for a in legal_actions}
            node.expand(action_priors)
            leaf_value = value

        for node in reversed(search_path):
            node.backup(leaf_value)
            leaf_value = -leaf_value

    counts = np.zeros(action_space.n, dtype=np.float32)
    for action, child in root.children.items():
        counts[action] = float(child.visit_count)
    if counts.sum() <= 0.0:
        counts[root_mask] = 1.0
    return counts / float(counts.sum())


def play_selfplay_episode(agent: AZAgent, env: RLChineseCheckersEnv, action_space: ChineseCheckersActionSpace, config: AZTrainConfig) -> Tuple[List[np.ndarray], List[np.ndarray], List[float], dict]:
    # print(f"[AZ] Starting self-play game with {len(env.colours)} players: {env.colours}")
    observations: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    target_pis: List[np.ndarray] = []
    current_players: List[str] = []
    temperature = config.temperature

    while not env.done:
        obs = env.get_observation()
        mask = env.get_valid_actions()
        target_pi = run_mcts(env, agent, action_space, config.num_simulations, config.c_puct)
        observations.append(obs)
        masks.append(mask)
        target_pis.append(target_pi)
        current_players.append(env.current_colour)

        action = int(np.random.choice(np.arange(action_space.n), p=target_pi))
        env.step(action)
        temperature *= config.temperature_decay

    if env.winner is None:
        values = [0.0] * len(current_players)
    else:
        values = [1.0 if player == env.winner else -1.0 for player in current_players]

    return observations, masks, target_pis, values, {
        "winner": env.winner,
        "length": env.move_count,
        "truncated": env.move_count >= config.max_episode_steps,
    }


def train(config: AZTrainConfig):
    root = Path(__file__).resolve().parents[1]
    checkpoint_dir = Path(config.checkpoint_dir or (root / "checkpoints"))
    log_dir = Path(config.log_dir or (root / "training_logs"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print(f"[AZ] Starting AlphaZero training with {config.total_iterations} iterations, {config.games_per_iteration} games per iteration")
    print(f"[AZ] Checkpoints: {checkpoint_dir}")
    print(f"[AZ] Logs: {log_dir}")

    writer = None
    if config.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(log_dir=str(log_dir / "tensorboard"))
        except Exception as exc:
            print(f"[AZ] TensorBoard disabled: {exc}")

    scenarios = build_scenarios(config)
    sampler = ScenarioSampler(scenarios, config.seed)
    first_scenario = sampler.next()
    env = RLChineseCheckersEnv(colours=first_scenario, max_steps=config.max_episode_steps, seed=config.seed)
    action_space = env.action_space
    visualizer = None  # Disable GUI visualization in headless environment
    agent = AZAgent(
        env.observation_dim,
        env.action_space.n,
        config=AZConfig(
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            gamma=config.gamma,
            c_puct=config.c_puct,
            num_simulations=config.num_simulations,
            batch_size=config.batch_size,
            epochs=config.epochs,
            hidden_sizes=config.hidden_sizes,
            entropy_coef=config.entropy_coef,
            value_loss_coef=config.value_loss_coef,
        ),
        checkpoint_dir=str(checkpoint_dir),
    )
    try:
        agent.load()
        print("[AZ] Loaded existing checkpoint")
    except ValueError as exc:
        print(f"[AZ] Checkpoint load skipped: {exc}. Starting from scratch.")

    for iteration in range(1, config.total_iterations + 1):
        print(f"[AZ] Starting iteration {iteration}/{config.total_iterations}")
        scenario = sampler.next()
        env.reset(seed=config.seed + iteration, colours=scenario)
        batch_observations = []
        batch_masks = []
        batch_target_pi = []
        batch_target_values = []
        stats = {
            "games": 0,
            "wins": {},
            "lengths": [],
        }

        print(f"[AZ] Collecting self-play data for {config.games_per_iteration} games...")
        for _game_index in range(config.games_per_iteration):
            scenario = sampler.next()
            env.reset(seed=config.seed + iteration, colours=scenario)
            observations, masks, target_pis, values, info = play_selfplay_episode(agent, env, action_space, config)
            batch_observations.extend(observations)
            batch_masks.extend(masks)
            batch_target_pi.extend(target_pis)
            batch_target_values.extend(values)
            stats["games"] += 1
            stats["wins"][info["winner"]] = stats["wins"].get(info["winner"], 0) + 1
            stats["lengths"].append(info["length"])

        print(f"[AZ] Collected {len(batch_observations)} training samples from {stats['games']} games")

        batch = {
            "obs": np.asarray(batch_observations, dtype=np.float32),
            "masks": np.asarray(batch_masks, dtype=np.bool_),
            "target_pi": np.asarray(batch_target_pi, dtype=np.float32),
            "target_values": np.asarray(batch_target_values, dtype=np.float32),
        }

        num_samples = len(batch["obs"])
        indices = np.arange(num_samples)
        np.random.shuffle(indices)

        print(f"[AZ] Training network on {num_samples} samples...")
        iteration_metrics: List[Dict[str, float]] = []
        for epoch in range(config.epochs):
            for start in range(0, num_samples, config.batch_size):
                batch_idx = indices[start : start + config.batch_size]
                train_batch = {
                    "obs": batch["obs"][batch_idx],
                    "masks": batch["masks"][batch_idx],
                    "target_pi": batch["target_pi"][batch_idx],
                    "target_values": batch["target_values"][batch_idx],
                }
                metrics = agent.train_step(train_batch)
                iteration_metrics.append(metrics)

        mean_loss = float(np.mean([m["loss"] for m in iteration_metrics])) if iteration_metrics else 0.0
        mean_policy_loss = float(np.mean([m["policy_loss"] for m in iteration_metrics])) if iteration_metrics else 0.0
        mean_value_loss = float(np.mean([m["value_loss"] for m in iteration_metrics])) if iteration_metrics else 0.0
        mean_entropy = float(np.mean([m["entropy"] for m in iteration_metrics])) if iteration_metrics else 0.0

        update = iteration
        total_steps = stats["games"] * config.max_episode_steps
        print(f"[AZ] Saving checkpoint...")
        agent.save(agent.latest_path(), total_steps=total_steps, update=update, best_metric=None, extra={"reward_version": "az_selfplay"})

        row = {
            "iteration": iteration,
            "games": stats["games"],
            "mean_length": float(np.mean(stats["lengths"])) if stats["lengths"] else 0.0,
            "mean_loss": mean_loss,
            "mean_policy_loss": mean_policy_loss,
            "mean_value_loss": mean_value_loss,
            "mean_entropy": mean_entropy,
            "unique_wins": len(stats["wins"]),
            "best_model_path": agent.latest_path(),
        }
        append_csv(str(log_dir / "az_training.csv"), row)
        print(
            f"[AZ] iter={iteration} games={stats['games']} mean_length={row['mean_length']:.2f} "
            f"loss={mean_loss:.4f} policy={mean_policy_loss:.4f} value={mean_value_loss:.4f} "
            f"entropy={mean_entropy:.4f} wins={stats['wins']}"
        )

        if iteration % max(1, config.memory_cleanup_interval) == 0:
            print("[AZ] Cleaning up memory...")
            agent.agent.cleanup_memory()
            gc.collect()

    print("[AZ] Training completed!")
    if writer is not None:
        writer.close()

    return agent


def parse_args(argv=None) -> AZTrainConfig:
    parser = argparse.ArgumentParser(description="Train an AlphaZero-style Chinese Checkers agent.")
    parser.add_argument("--total-iterations", type=int, default=100)
    parser.add_argument("--games-per-iteration", type=int, default=32)
    parser.add_argument("--num-simulations", type=int, default=32)
    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument("--player-counts", default="2,3,4,5,6")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-loss-coef", type=float, default=1.0)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--memory-cleanup-interval", type=int, default=1)
    args = parser.parse_args(argv)
    return AZTrainConfig(
        total_iterations=args.total_iterations,
        games_per_iteration=args.games_per_iteration,
        num_simulations=args.num_simulations,
        max_episode_steps=args.max_episode_steps,
        player_counts=tuple(int(c.strip()) for c in args.player_counts.split(",") if c.strip()),
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        entropy_coef=args.entropy_coef,
        value_loss_coef=args.value_loss_coef,
        weight_decay=args.weight_decay,
        c_puct=args.c_puct,
        gamma=args.gamma,
        tensorboard=args.tensorboard,
        memory_cleanup_interval=args.memory_cleanup_interval,
    )


def main(argv=None):
    train(parse_args(argv))


if __name__ == "__main__":
    main()
