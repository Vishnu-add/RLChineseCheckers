import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from checkers_board import HexBoard
from checkers_pins import Pin


COLOURS = ["red", "blue", "lawn green", "gray0", "yellow", "purple"]
DEFAULT_PLAYERS = ("red", "blue")
Action = Tuple[int, int]


@dataclass
class PPOConfig:
    gamma: float = 0.99
    lam: float = 0.95
    clip_ratio: float = 0.2
    actor_lr: float = 0.015
    critic_lr: float = 0.04
    train_epochs: int = 4
    entropy_coef: float = 0.01
    max_grad_norm: float = 2.0
    seed: Optional[int] = None


@dataclass
class Transition:
    state: np.ndarray
    action_features: np.ndarray
    legal_features: np.ndarray
    action_index: int
    old_log_prob: float
    value: float
    reward: float
    done: bool


def axial_distance(a, b) -> int:
    dq = abs(a.q - b.q)
    dr = abs(a.r - b.r)
    ds = abs((-a.q - a.r) - (-b.q - b.r))
    return max(dq, dr, ds)


def legal_actions(board_pins: Sequence[Pin], colour: str) -> List[Action]:
    actions: List[Action] = []
    for pin in board_pins:
        if pin.color == colour:
            for destination in pin.getPossibleMoves():
                actions.append((pin.id, destination))
    return actions


def find_pin(board_pins: Sequence[Pin], colour: str, pin_id: int) -> Optional[Pin]:
    return next((p for p in board_pins if p.color == colour and p.id == int(pin_id)), None)


def create_board_and_pins(players: Sequence[str] = DEFAULT_PLAYERS):
    board = HexBoard(R=4, hole_radius=16, spacing=34)
    board_pins: List[Pin] = []
    for colour in players:
        starts = board.axial_of_colour(colour)
        board_pins.extend(Pin(board, starts[i], id=i, color=colour) for i in range(10))
    return board, board_pins


def check_winner(board: HexBoard, board_pins: Sequence[Pin], players: Sequence[str]):
    for colour in players:
        target = set(board.axial_of_colour(board.colour_opposites[colour]))
        pins = [pin for pin in board_pins if pin.color == colour]
        if pins and all(pin.axialindex in target for pin in pins):
            return True, colour

    players_with_moves = [colour for colour in players if legal_actions(board_pins, colour)]
    if len(players_with_moves) <= 1:
        return True, players_with_moves[0] if players_with_moves else None
    return False, None


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if not np.isfinite(total) or total <= 0:
        return np.ones(len(logits), dtype=np.float64) / max(len(logits), 1)
    return exps / total


class ChineseCheckersPPOAgent:
    """
    NumPy PPO actor-critic for Chinese Checkers.

    The actor scores only legal actions, so illegal moves are never sampled.
    The policy is intentionally light-weight for this coursework codebase:
    a linear softmax actor over move features plus a linear critic over board
    features. It trains quickly and has no dependencies beyond NumPy.
    """

    action_feature_size = 12

    def __init__(self, config: Optional[PPOConfig] = None):
        self.config = config or PPOConfig()
        self.rng = np.random.default_rng(self.config.seed)
        if self.config.seed is not None:
            random.seed(self.config.seed)

        self.actor_w = self.rng.normal(0.0, 0.02, self.action_feature_size)
        self.critic_w: Optional[np.ndarray] = None
        self.training_steps = 0

    def _ensure_critic(self, state_size: int):
        if self.critic_w is None or len(self.critic_w) != state_size:
            self.critic_w = self.rng.normal(0.0, 0.02, state_size)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(
            path,
            actor_w=self.actor_w,
            critic_w=self.critic_w if self.critic_w is not None else np.array([], dtype=np.float64),
            training_steps=np.array([self.training_steps], dtype=np.int64),
        )

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        data = np.load(path, allow_pickle=False)
        self.actor_w = data["actor_w"].astype(np.float64)
        critic = data["critic_w"].astype(np.float64)
        self.critic_w = critic if critic.size else None
        if "training_steps" in data:
            self.training_steps = int(data["training_steps"][0])
        return True

    def state_features(self, board: HexBoard, board_pins: Sequence[Pin], colour: str) -> np.ndarray:
        target_colour = board.colour_opposites[colour]
        own = np.zeros(len(board.cells), dtype=np.float64)
        opponents = np.zeros(len(board.cells), dtype=np.float64)
        goal = np.zeros(len(board.cells), dtype=np.float64)

        for i, cell in enumerate(board.cells):
            if cell.postype == target_colour:
                goal[i] = 1.0

        own_total_dist = 0.0
        own_in_goal = 0
        opp_total_dist = 0.0
        target_cells = [board.cells[i] for i in board.axial_of_colour(target_colour)]

        for pin in board_pins:
            if pin.color == colour:
                own[pin.axialindex] = 1.0
                if board.cells[pin.axialindex].postype == target_colour:
                    own_in_goal += 1
                own_total_dist += min(axial_distance(board.cells[pin.axialindex], t) for t in target_cells)
            else:
                opponents[pin.axialindex] = 1.0
                opp_target = board.colour_opposites.get(pin.color)
                if opp_target:
                    opp_targets = [board.cells[i] for i in board.axial_of_colour(opp_target)]
                    opp_total_dist += min(axial_distance(board.cells[pin.axialindex], t) for t in opp_targets)

        colour_onehot = np.zeros(len(COLOURS), dtype=np.float64)
        if colour in COLOURS:
            colour_onehot[COLOURS.index(colour)] = 1.0

        globals_ = np.array(
            [
                own_in_goal / 10.0,
                own_total_dist / 80.0,
                opp_total_dist / 80.0,
                len(legal_actions(board_pins, colour)) / 100.0,
                1.0,
            ],
            dtype=np.float64,
        )
        return np.concatenate([own, opponents, goal, colour_onehot, globals_])

    def action_features(self, board: HexBoard, board_pins: Sequence[Pin], colour: str, action: Action) -> np.ndarray:
        pin_id, destination = action
        pin = find_pin(board_pins, colour, pin_id)
        if pin is None:
            return np.zeros(self.action_feature_size, dtype=np.float64)

        source_cell = board.cells[pin.axialindex]
        dest_cell = board.cells[int(destination)]
        target_colour = board.colour_opposites[colour]
        targets = [board.cells[i] for i in board.axial_of_colour(target_colour)]
        before = min(axial_distance(source_cell, t) for t in targets)
        after = min(axial_distance(dest_cell, t) for t in targets)
        move_distance = axial_distance(source_cell, dest_cell)

        own_home = 1.0 if source_cell.postype == colour else 0.0
        dest_goal = 1.0 if dest_cell.postype == target_colour else 0.0
        leaves_home = 1.0 if own_home and dest_cell.postype != colour else 0.0
        is_hop = 1.0 if move_distance > 1 else 0.0

        return np.array(
            [
                source_cell.q / 8.0,
                source_cell.r / 8.0,
                (-source_cell.q - source_cell.r) / 8.0,
                dest_cell.q / 8.0,
                dest_cell.r / 8.0,
                (-dest_cell.q - dest_cell.r) / 8.0,
                (before - after) / 8.0,
                move_distance / 8.0,
                dest_goal,
                leaves_home,
                is_hop,
                1.0,
            ],
            dtype=np.float64,
        )

    def value(self, state: np.ndarray) -> float:
        self._ensure_critic(len(state))
        return float(np.dot(self.critic_w, state))

    def action_probabilities(self, legal_features: np.ndarray) -> np.ndarray:
        logits = legal_features @ self.actor_w
        return _softmax(logits)

    def choose_action(
        self,
        board: HexBoard,
        board_pins: Sequence[Pin],
        colour: str,
        deterministic: bool = False,
    ):
        actions = legal_actions(board_pins, colour)
        if not actions:
            return None

        legal_features = np.vstack([self.action_features(board, board_pins, colour, action) for action in actions])
        probs = self.action_probabilities(legal_features)
        if deterministic:
            action_index = int(np.argmax(probs))
        else:
            action_index = int(self.rng.choice(len(actions), p=probs))

        state = self.state_features(board, board_pins, colour)
        return {
            "action": actions[action_index],
            "state": state,
            "legal_features": legal_features,
            "action_features": legal_features[action_index],
            "action_index": action_index,
            "log_prob": float(np.log(max(probs[action_index], 1e-12))),
            "value": self.value(state),
        }

    def choose_action_from_json(
        self,
        state: Dict,
        legal_moves: Dict,
        colour: str,
        board: Optional[HexBoard] = None,
        deterministic: bool = True,
    ) -> Optional[Action]:
        board = board or HexBoard(R=4, hole_radius=16, spacing=34)
        actions: List[Action] = []
        pseudo_pins = []
        for pin_id, index in enumerate(state.get("pins", {}).get(colour, [])):
            pseudo_pins.append(_JsonPin(board, int(index), int(pin_id), colour))
        for other_colour, indices in state.get("pins", {}).items():
            if other_colour == colour:
                continue
            for pin_id, index in enumerate(indices):
                pseudo_pins.append(_JsonPin(board, int(index), int(pin_id), other_colour))

        for raw_pin_id, destinations in legal_moves.items():
            for destination in destinations:
                actions.append((int(raw_pin_id), int(destination)))

        if not actions:
            return None

        legal_features = np.vstack([self.action_features(board, pseudo_pins, colour, action) for action in actions])
        probs = self.action_probabilities(legal_features)
        idx = int(np.argmax(probs)) if deterministic else int(self.rng.choice(len(actions), p=probs))
        return actions[idx]

    def update(self, transitions: Sequence[Transition]):
        if not transitions:
            return

        states = [t.state for t in transitions]
        self._ensure_critic(len(states[0]))
        rewards = np.array([t.reward for t in transitions], dtype=np.float64)
        values = np.array([t.value for t in transitions], dtype=np.float64)
        dones = np.array([t.done for t in transitions], dtype=np.float64)

        advantages = np.zeros(len(transitions), dtype=np.float64)
        last_gae = 0.0
        next_value = 0.0
        for t in reversed(range(len(transitions))):
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.config.gamma * next_value * non_terminal - values[t]
            last_gae = delta + self.config.gamma * self.config.lam * non_terminal * last_gae
            advantages[t] = last_gae
            next_value = values[t]

        returns = advantages + values
        adv_std = float(np.std(advantages))
        if adv_std > 1e-8:
            advantages = (advantages - np.mean(advantages)) / (adv_std + 1e-8)

        for _ in range(self.config.train_epochs):
            for i, transition in enumerate(transitions):
                probs = self.action_probabilities(transition.legal_features)
                new_log_prob = float(np.log(max(probs[transition.action_index], 1e-12)))
                ratio = float(np.exp(new_log_prob - transition.old_log_prob))
                advantage = float(advantages[i])

                clipped_ratio = float(np.clip(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio))
                use_gradient = (ratio * advantage) <= (clipped_ratio * advantage)
                if use_gradient:
                    expected = probs @ transition.legal_features
                    grad_log_prob = transition.action_features - expected
                    entropy_push = expected - transition.action_features
                    actor_grad = ratio * advantage * grad_log_prob - self.config.entropy_coef * entropy_push
                    actor_grad = np.clip(actor_grad, -self.config.max_grad_norm, self.config.max_grad_norm)
                    self.actor_w += self.config.actor_lr * actor_grad

                estimate = float(np.dot(self.critic_w, transition.state))
                critic_error = float(returns[i] - estimate)
                critic_grad = np.clip(critic_error * transition.state, -self.config.max_grad_norm, self.config.max_grad_norm)
                self.critic_w += self.config.critic_lr * critic_grad

        self.training_steps += len(transitions)


class _JsonPin:
    def __init__(self, board: HexBoard, axialindex: int, id: int, color: str):
        self.board = board
        self.axialindex = axialindex
        self.id = id
        self.color = color


def shaped_reward(board: HexBoard, board_pins: Sequence[Pin], colour: str, before_total_distance: float, done: bool, winner):
    if done:
        if winner == colour:
            return 100.0
        if winner is None:
            return -10.0
        return -100.0

    target_colour = board.colour_opposites[colour]
    targets = [board.cells[i] for i in board.axial_of_colour(target_colour)]
    current_total_distance = 0.0
    pins_in_goal = 0
    for pin in board_pins:
        if pin.color == colour:
            cell = board.cells[pin.axialindex]
            current_total_distance += min(axial_distance(cell, target) for target in targets)
            if cell.postype == target_colour:
                pins_in_goal += 1

    progress = before_total_distance - current_total_distance
    return -0.05 + progress + (pins_in_goal * 0.1)


def total_goal_distance(board: HexBoard, board_pins: Sequence[Pin], colour: str) -> float:
    target_colour = board.colour_opposites[colour]
    targets = [board.cells[i] for i in board.axial_of_colour(target_colour)]
    return float(
        sum(
            min(axial_distance(board.cells[pin.axialindex], target) for target in targets)
            for pin in board_pins
            if pin.color == colour
        )
    )


def train_self_play(
    episodes: int = 200,
    checkpoint: str = "ppo_chinese_checkers.npz",
    players: Sequence[str] = DEFAULT_PLAYERS,
    max_turns: int = 1500,
    seed: Optional[int] = None,
):
    agent = ChineseCheckersPPOAgent(PPOConfig(seed=seed))
    agent.load(checkpoint)

    for episode in range(1, episodes + 1):
        board, board_pins = create_board_and_pins(players)
        memories: Dict[str, List[Transition]] = {colour: [] for colour in players}
        winner = None
        done = False
        turn_index = 0

        for _ in range(max_turns):
            colour = players[turn_index % len(players)]
            decision = agent.choose_action(board, board_pins, colour, deterministic=False)
            if decision is None:
                done, winner = check_winner(board, board_pins, players)
                if done:
                    break
                turn_index += 1
                continue

            before_distance = total_goal_distance(board, board_pins, colour)
            pin_id, destination = decision["action"]
            pin = find_pin(board_pins, colour, pin_id)
            moved = pin.placePin(destination) if pin is not None else False
            done, winner = check_winner(board, board_pins, players)
            reward = shaped_reward(board, board_pins, colour, before_distance, done, winner) if moved else -5.0

            memories[colour].append(
                Transition(
                    state=decision["state"],
                    action_features=decision["action_features"],
                    legal_features=decision["legal_features"],
                    action_index=decision["action_index"],
                    old_log_prob=decision["log_prob"],
                    value=decision["value"],
                    reward=reward,
                    done=done,
                )
            )

            if done:
                break
            turn_index += 1

        if not done:
            winner = None
            for memory in memories.values():
                if memory:
                    memory[-1].done = True
                    memory[-1].reward -= 10.0

        for colour in players:
            agent.update(memories[colour])

        if episode == 1 or episode % 10 == 0:
            print(f"episode={episode} winner={winner} transitions={sum(len(m) for m in memories.values())}")

    agent.save(checkpoint)
    print(f"Saved PPO checkpoint to {checkpoint}")
    return agent


def main():
    parser = argparse.ArgumentParser(description="Train a PPO Chinese Checkers agent with NumPy.")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--checkpoint", default="ppo_chinese_checkers.npz")
    parser.add_argument("--max-turns", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    train_self_play(
        episodes=args.episodes,
        checkpoint=args.checkpoint,
        max_turns=args.max_turns,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
