"""RL-friendly wrappers around the existing Chinese Checkers game objects."""

from __future__ import annotations

import contextlib
import io
import random
from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from checkers_board import HexBoard
from checkers_pins import Pin

from .action_space import ChineseCheckersActionSpace


COLOUR_ORDER = ["red", "lawn green", "yellow", "blue", "gray0", "purple"]


def make_quiet_board() -> HexBoard:
    """Create a board without letting debug prints pollute training logs."""
    with contextlib.redirect_stdout(io.StringIO()):
        return HexBoard(R=4, hole_radius=16, spacing=34)


class ChineseCheckersStateEncoder:
    """
    Encodes the current board into a vector observation for a shared policy.

    The representation is from the active player's point of view:
      - own pins
      - all opponent pins
      - empty cells
      - own starting triangle
      - target triangle
      - current-player colour one-hot
      - normalized move count
      - progress features: own_pins_in_goal, own_avg_distance, opp_pins_in_goal, opp_avg_distance
    """

    feature_planes = 5

    def __init__(self, board: Optional[HexBoard] = None, max_steps: int = 500):
        self.board = board if board is not None else make_quiet_board()
        self.max_steps = max(1, int(max_steps))
        self.board_size = len(self.board.cells)
        # Additional progress features: own_pins_in_goal, own_avg_distance, opp_pins_in_goal, opp_avg_distance
        self.observation_dim = self.board_size * self.feature_planes + len(COLOUR_ORDER) + 1 + 4

    def _entry_to_index(self, entry) -> int:
        if hasattr(entry, "axialindex"):
            return int(entry.axialindex)
        return int(entry)

    def _indices(self, entries: Iterable) -> List[int]:
        return [self._entry_to_index(entry) for entry in entries]

    def _axial_distance(self, a_idx: int, b_idx: int) -> int:
        a = self.board.cells[a_idx]
        b = self.board.cells[b_idx]
        dq = abs(a.q - b.q)
        dr = abs(a.r - b.r)
        ds = abs((-a.q - a.r) - (-b.q - b.r))
        return max(dq, dr, ds)

    def _pin_distance_to_target(self, colour: str, pin_index: int) -> int:
        """Return the nearest distance from a pin/cell to its target triangle."""
        target_colour = self.board.colour_opposites[colour]
        target_indices = self.board.axial_of_colour(target_colour)
        return min(self._axial_distance(pin_index, target) for target in target_indices)

    def _progress_features(self, pins_by_colour: Mapping[str, Iterable], current_colour: str) -> Tuple[float, float, float, float]:
        """Compute progress features: own_pins_in_goal, own_avg_distance, opp_pins_in_goal, opp_avg_distance."""
        own_pins = list(pins_by_colour.get(current_colour, []))
        opp_colours = [c for c in pins_by_colour if c != current_colour]
        opp_pins = [pin for c in opp_colours for pin in pins_by_colour[c]]

        # Own progress
        own_in_goal = sum(1 for pin in own_pins if self.board.cells[pin.axialindex].postype == self.board.colour_opposites[current_colour])
        own_total_dist = sum(self._pin_distance_to_target(current_colour, pin.axialindex) for pin in own_pins)
        own_avg_dist = own_total_dist / len(own_pins) if own_pins else 0.0
        own_in_goal_norm = own_in_goal / 10.0  # 10 pins max
        own_avg_dist_norm = own_avg_dist / 20.0  # rough max distance

        # Opponent progress (average across opponents)
        if opp_pins:
            opp_in_goal = sum(1 for pin in opp_pins if self.board.cells[pin.axialindex].postype == self.board.colour_opposites[pin.color])
            opp_total_dist = sum(self._pin_distance_to_target(pin.color, pin.axialindex) for pin in opp_pins)
            opp_avg_dist = opp_total_dist / len(opp_pins)
            opp_in_goal_norm = opp_in_goal / (len(opp_colours) * 10.0)
            opp_avg_dist_norm = opp_avg_dist / 20.0
        else:
            opp_in_goal_norm = opp_avg_dist_norm = 0.0

        return own_in_goal_norm, own_avg_dist_norm, opp_in_goal_norm, opp_avg_dist_norm

    def encode(
        self,
        pins_by_colour: Mapping[str, Iterable],
        current_colour: str,
        move_count: int = 0,
    ) -> np.ndarray:
        """Return a float32 observation vector for the supplied public state."""
        obs = np.zeros(self.observation_dim, dtype=np.float32)
        board_size = self.board_size

        indexed = {
            colour: self._indices(entries)
            for colour, entries in (pins_by_colour or {}).items()
        }
        own = set(indexed.get(current_colour, []))
        occupied = {
            idx
            for indices in indexed.values()
            for idx in indices
            if 0 <= idx < board_size
        }
        opponents = occupied - own

        def set_plane(plane: int, indices: Iterable[int], value: float = 1.0):
            offset = plane * board_size
            for idx in indices:
                if 0 <= idx < board_size:
                    obs[offset + idx] = value

        set_plane(0, own)
        set_plane(1, opponents)
        set_plane(2, (idx for idx in range(board_size) if idx not in occupied))
        set_plane(3, self.board.axial_of_colour(current_colour))
        target_colour = self.board.colour_opposites.get(current_colour)
        if target_colour:
            set_plane(4, self.board.axial_of_colour(target_colour))

        colour_offset = board_size * self.feature_planes
        if current_colour in COLOUR_ORDER:
            obs[colour_offset + COLOUR_ORDER.index(current_colour)] = 1.0
        obs[-5] = min(float(move_count) / float(self.max_steps), 1.0)
        
        # Add progress features
        own_in_goal, own_avg_dist, opp_in_goal, opp_avg_dist = self._progress_features(pins_by_colour, current_colour)
        obs[-4] = own_in_goal
        obs[-3] = own_avg_dist
        obs[-2] = opp_in_goal
        obs[-1] = opp_avg_dist
        
        return obs


class RLChineseCheckersEnv:
    """
    Self-play environment using the existing board, pins, and move generator.

    This is intentionally not a full rewrite into Gym/PettingZoo. It provides
    the small interface the PPO trainer needs while keeping current game logic
    untouched: reset(), step(action), get_valid_actions(), get_observation().
    """

    def __init__(
        self,
        colours: Sequence[str] = ("red", "blue"),
        max_steps: int = 1000,
        win_reward: float = 50.0,
        illegal_reward: float = -5.0,
        step_penalty: float = 0.02,
        distance_reward_scale: float = 0.75,
        goal_entry_reward: float = 8.0,
        goal_exit_penalty: float = 10.0,
        repeat_position_penalty: float = 0.15,
        truncation_progress_scale: float = -10.0,
        inactivity_threshold: int = 150,
        inactivity_penalty: float = -15.0,
        seed: Optional[int] = None,
    ):
        if len(colours) < 2:
            raise ValueError("RL self-play requires at least two colours")
        self.colours = tuple(colours)
        self.max_steps = int(max_steps)
        self.win_reward = float(win_reward)
        self.illegal_reward = float(illegal_reward)
        self.step_penalty = float(step_penalty)
        self.distance_reward_scale = float(distance_reward_scale)
        self.goal_entry_reward = float(goal_entry_reward)
        self.goal_exit_penalty = float(goal_exit_penalty)
        self.repeat_position_penalty = float(repeat_position_penalty)
        self.truncation_progress_scale = float(truncation_progress_scale)
        self.inactivity_threshold = int(inactivity_threshold)
        self.inactivity_penalty = float(inactivity_penalty)
        self.rng = random.Random(seed)

        self.board: HexBoard = make_quiet_board()
        self.encoder = ChineseCheckersStateEncoder(self.board, max_steps=self.max_steps)
        self.action_space = ChineseCheckersActionSpace(self.encoder.board_size)
        self.observation_dim = self.encoder.observation_dim

        self.pins_by_colour: Dict[str, List[Pin]] = {}
        self.turn_order: List[str] = []
        self.current_turn_index = 0
        self.move_count = 0
        self.done = False
        self.winner: Optional[str] = None
        self.position_visit_counts = defaultdict(int)
        self.reset(seed=seed)

    def reset(
        self,
        seed: Optional[int] = None,
        colours: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Start a new self-play game and return the first observation."""
        if seed is not None:
            self.rng.seed(seed)
        if colours is not None:
            if len(colours) < 2:
                raise ValueError("RL self-play requires at least two colours")
            self.colours = tuple(colours)
        self.board = make_quiet_board()
        self.encoder = ChineseCheckersStateEncoder(self.board, max_steps=self.max_steps)
        self.action_space = ChineseCheckersActionSpace(self.encoder.board_size)
        self.pins_by_colour = {}
        self.position_visit_counts = defaultdict(int)
        for colour in self.colours:
            starts = self.board.axial_of_colour(colour)[:10]
            self.pins_by_colour[colour] = [
                Pin(self.board, starts[i], id=i, color=colour)
                for i in range(len(starts))
            ]
        self.turn_order = self._compute_turn_order(self.colours)
        self.current_turn_index = 0
        self.move_count = 0
        self.done = False
        self.winner = None
        self.inactivity_steps = 0
        self.last_progress_score = {colour: 0.0 for colour in self.colours}
        self.state_visit_counts = defaultdict(int)
        for colour, pins in self.pins_by_colour.items():
            for pin in pins:
                self.position_visit_counts[(colour, pin.id, pin.axialindex)] += 1
        self._record_state_visit()
        return self.get_observation()

    def _compute_turn_order(self, colours: Sequence[str]) -> List[str]:
        present = list(colours)
        first = present[0]
        if first in COLOUR_ORDER:
            start = COLOUR_ORDER.index(first)
            rotated = COLOUR_ORDER[start:] + COLOUR_ORDER[:start]
            return [colour for colour in rotated if colour in present]
        return present

    @property
    def current_colour(self) -> str:
        return self.turn_order[self.current_turn_index]

    def _advance_turn(self):
        self.current_turn_index = (self.current_turn_index + 1) % len(self.turn_order)

    def get_observation(self, colour: Optional[str] = None) -> np.ndarray:
        """Return an observation for colour, defaulting to the active player."""
        return self.encoder.encode(
            self.pins_by_colour,
            colour or self.current_colour,
            move_count=self.move_count,
        )

    def get_valid_actions(self, colour: Optional[str] = None) -> np.ndarray:
        """Return the legal-action mask for colour, defaulting to current turn."""
        return self.action_space.mask_from_legal_moves(self.legal_moves(colour))

    def action_mask(self) -> np.ndarray:
        """Compatibility alias used by inference/training code."""
        return self.get_valid_actions()

    def legal_moves(self, colour: Optional[str] = None) -> Dict[int, List[int]]:
        """Return existing-engine legal moves as {pin_id: [to_index, ...]}."""
        selected = colour or self.current_colour
        return {
            pin.id: pin.getPossibleMoves()
            for pin in self.pins_by_colour.get(selected, [])
        }

    def _has_any_legal_move(self, colour: str) -> bool:
        return any(bool(moves) for moves in self.legal_moves(colour).values())

    def _axial_distance(self, a_idx: int, b_idx: int) -> int:
        a = self.board.cells[a_idx]
        b = self.board.cells[b_idx]
        dq = abs(a.q - b.q)
        dr = abs(a.r - b.r)
        ds = abs((-a.q - a.r) - (-b.q - b.r))
        return max(dq, dr, ds)

    def pin_distance_to_target(self, colour: str, pin_index: int) -> int:
        """Return the nearest distance from a pin/cell to its target triangle."""
        target_colour = self.board.colour_opposites[colour]
        target_indices = self.board.axial_of_colour(target_colour)
        return min(self._axial_distance(pin_index, target) for target in target_indices)

    def _state_signature(self) -> Tuple[str, Tuple[Tuple[str, int, int], ...]]:
        state = []
        for colour in sorted(self.pins_by_colour):
            for pin in sorted(self.pins_by_colour[colour], key=lambda pin: pin.id):
                state.append((colour, pin.id, pin.axialindex))
        return (self.current_colour, tuple(state))

    def _record_state_visit(self) -> None:
        self.state_visit_counts[self._state_signature()] += 1

    def target_stats(self, colour: str) -> Dict[str, float]:
        """Return interpretable progress stats for reward shaping and logging."""
        target_colour = self.board.colour_opposites[colour]
        pins = self.pins_by_colour[colour]
        pins_in_goal = 0
        total_distance = 0
        for pin in pins:
            if self.board.cells[pin.axialindex].postype == target_colour:
                pins_in_goal += 1
            else:
                total_distance += self.pin_distance_to_target(colour, pin.axialindex)
        return {
            "pins_in_goal": float(pins_in_goal),
            "total_distance": float(total_distance),
        }

    def progress_score(self, colour: str) -> float:
        """Dense shaping signal: target occupancy plus distance progress."""
        stats = self.target_stats(colour)
        return float(stats["pins_in_goal"] * 5.0 - stats["total_distance"] * 0.25)

    def check_win(self, colour: str) -> bool:
        target_colour = self.board.colour_opposites[colour]
        return all(
            self.board.cells[pin.axialindex].postype == target_colour
            for pin in self.pins_by_colour[colour]
        )

    def step(self, action_id: int):
        """
        Apply a discrete action and return (obs, reward, done, info).

        Invalid moves are impossible when callers use get_valid_actions(); they
        still receive a terminal penalty so training failures are visible.
        """
        if self.done:
            raise RuntimeError("step() called after the episode has finished")

        colour = self.current_colour
        mask = self.get_valid_actions(colour)
        if not mask.any():
            self.done = True
            return self.get_observation(colour), -0.25, True, {
                "colour": colour,
                "draw": True,
                "winner": None,
            }

        action_id = int(action_id)
        if action_id < 0 or action_id >= self.action_space.n or not bool(mask[action_id]):
            self.done = True
            return self.get_observation(colour), self.illegal_reward, True, {
                "colour": colour,
                "illegal_action": action_id,
                "winner": None,
            }

        decoded = self.action_space.decode(action_id)
        pin = self.pins_by_colour[colour][decoded.pin_id]
        before = self.target_stats(colour)
        from_index = pin.axialindex
        from_distance = self.pin_distance_to_target(colour, from_index)
        was_in_goal = self.board.cells[from_index].postype == self.board.colour_opposites[colour]
        with contextlib.redirect_stdout(io.StringIO()):
            moved_ok = pin.placePin(decoded.to_index)

        if not moved_ok:
            self.done = True
            return self.get_observation(colour), self.illegal_reward, True, {
                "colour": colour,
                "illegal_action": action_id,
                "winner": None,
            }

        self.move_count += 1
        after = self.target_stats(colour)
        to_distance = self.pin_distance_to_target(colour, decoded.to_index)
        is_in_goal = self.board.cells[decoded.to_index].postype == self.board.colour_opposites[colour]
        distance_delta = from_distance - to_distance
        goal_delta = after["pins_in_goal"] - before["pins_in_goal"]
        move_span = self._axial_distance(from_index, decoded.to_index)

        # Base reward structure
        distance_reward = distance_delta * self.distance_reward_scale
        goal_reward = goal_delta * self.goal_entry_reward
        move_reward = min(move_span, 6) * 0.20

        reward = distance_reward + goal_reward + move_reward - self.step_penalty

        if was_in_goal and not is_in_goal:
            reward -= self.goal_exit_penalty

        # Penalize repetitive moves
        visit_key = (colour, decoded.pin_id, decoded.to_index)
        repeat_count = self.position_visit_counts[visit_key]
        if repeat_count > 0:
            reward -= min(1.0, repeat_count * self.repeat_position_penalty)
        self.position_visit_counts[visit_key] += 1

        # Penalize repeated board states to discourage circular play
        state_key = self._state_signature()
        state_repeat_count = self.state_visit_counts[state_key]
        if state_repeat_count > 0:
            reward -= min(1.0, state_repeat_count * 0.25)
        self.state_visit_counts[state_key] += 1

        info = {
            "colour": colour,
            "pin_id": decoded.pin_id,
            "from_index": from_index,
            "to_index": decoded.to_index,
            "winner": None,
            "pins_in_goal": int(after["pins_in_goal"]),
            "total_distance": int(after["total_distance"]),
        }

        # Check for win condition
        if self.check_win(colour):
            self.done = True
            self.winner = colour
            reward += self.win_reward
            info["winner"] = colour
            info["episode_completion"] = "WIN"
        # Check for truncation (max steps exceeded)
        elif self.move_count >= self.max_steps:
            self.done = True
            info["truncated"] = True
            # Heavy penalty for not completing
            reward += self.truncation_progress_scale
            info["episode_completion"] = "TRUNCATED"
        else:
            # Check for inactivity (no progress)
            current_progress = self.progress_score(colour)
            if current_progress <= self.last_progress_score[colour]:
                self.inactivity_steps += 1
            else:
                self.inactivity_steps = 0
                self.last_progress_score[colour] = current_progress
            
            if self.inactivity_steps >= self.inactivity_threshold:
                self.done = True
                reward += self.inactivity_penalty
                info["inactivity_termination"] = True
                info["episode_completion"] = "INACTIVITY"
            else:
                # Advance turn
                skipped = 0
                self._advance_turn()
                while not self._has_any_legal_move(self.current_colour) and skipped < len(self.turn_order):
                    self._advance_turn()
                    skipped += 1
                if skipped >= len(self.turn_order):
                    self.done = True
                    info["draw"] = True
                    info["episode_completion"] = "DRAW"

        return self.get_observation(), float(reward), self.done, info

    def all_pins(self) -> List[Pin]:
        """Return all live pins, useful for GUI visualization."""
        return [pin for pins in self.pins_by_colour.values() for pin in pins]

    def render_ascii(self):
        """Print the current board with the existing ASCII renderer."""
        self.board.print_ascii(pins=self.all_pins())
