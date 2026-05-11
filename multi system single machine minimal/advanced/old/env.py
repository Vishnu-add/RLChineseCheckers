from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from checkers_board import HexBoard
from checkers_pins import Pin


@dataclass
class StepResult:
    observation: np.ndarray
    reward: float
    done: bool
    info: Dict


class ChineseCheckersEnv:
    """
    Minimal local RL environment for Chinese Checkers.

    This version trains ONE agent color against one automatic opponent color.
    The opponent acts randomly from its legal moves after each agent step.

    Action encoding:
        action = pin_id * num_cells + destination_index

    Observation:
        flat vector of per-cell features + turn/step features.
    """

    CELL_TYPES = ["board", "red", "blue", "yellow", "purple", "lawn green", "gray0"]
    TYPE_TO_IDX = {name: i for i, name in enumerate(CELL_TYPES)}

    def __init__(
        self,
        agent_colour: str = "red",
        opponent_colour: Optional[str] = None,
        max_steps: int = 250,
        invalid_action_penalty: float = -5.0,
        step_penalty: float = -0.01,
        seed: Optional[int] = None,
    ):
        self.agent_colour = agent_colour
        self.board = HexBoard()
        self.opponent_colour = opponent_colour or self.board.colour_opposites[agent_colour]
        self.max_steps = int(max_steps)
        self.invalid_action_penalty = float(invalid_action_penalty)
        self.step_penalty = float(step_penalty)
        self.rng = random.Random(seed)

        # Populated in reset()
        self.agent_pins: List[Pin] = []
        self.opponent_pins: List[Pin] = []
        self.steps = 0
        self.done = False

        self.num_cells = len(self.board.cells)
        self.action_dim = self.num_cells * 10  # 10 pins x all possible destination cells
        self.obs_dim = self.num_cells * 10 + 3  # per-cell features + turn + step fraction

        self.reset(seed=seed)

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        if seed is not None:
            self.rng.seed(seed)

        self.board = HexBoard()
        self.agent_pins = self._init_pins(self.agent_colour)
        self.opponent_pins = self._init_pins(self.opponent_colour)

        self.steps = 0
        self.done = False

        obs = self._get_observation()
        mask = self.legal_action_mask()
        return obs, mask

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        if self.done:
            return self._get_observation(), 0.0, True, {"error": "episode already finished"}

        reward = self.step_penalty
        info: Dict = {}

        # If no legal moves exist for the agent, end the episode.
        if self._count_legal_agent_actions() == 0:
            self.done = True
            info["status"] = "DRAW"
            return self._get_observation(), -1.0, True, info

        pin_id, to_index = self._decode_action(action)
        legal = self._legal_moves_for_agent()

        if pin_id not in legal or to_index not in legal[pin_id]:
            self.steps += 1
            reward += self.invalid_action_penalty
            if self.steps >= self.max_steps:
                self.done = True
                info["status"] = "MAX_STEPS"
            return self._get_observation(), reward, self.done, info

        before_dist = self._distance_to_goal(self.agent_colour)
        before_goal_count = self._pins_in_goal(self.agent_colour)

        self._apply_move(self.agent_colour, pin_id, to_index)

        after_dist = self._distance_to_goal(self.agent_colour)
        after_goal_count = self._pins_in_goal(self.agent_colour)

        reward += float(before_dist - after_dist) * 0.5
        reward += float(after_goal_count - before_goal_count) * 2.0

        self.steps += 1

        agent_status = self._check_status(self.agent_colour)
        if agent_status == "WIN":
            self.done = True
            reward += 100.0
            info["status"] = "WIN"
            info["winner"] = self.agent_colour
            return self._get_observation(), reward, True, info

        if agent_status == "DRAW":
            self.done = True
            reward -= 5.0
            info["status"] = "DRAW"
            return self._get_observation(), reward, True, info

        # Opponent turn: one random legal move.
        opp_legal = self._legal_moves_for_colour(self.opponent_colour)
        if not opp_legal:
            self.done = True
            reward += 50.0
            info["status"] = "WIN"
            info["winner"] = self.agent_colour
            return self._get_observation(), reward, True, info

        opp_pin_id = self.rng.choice(list(opp_legal.keys()))
        opp_to = self.rng.choice(opp_legal[opp_pin_id])
        self._apply_move(self.opponent_colour, opp_pin_id, opp_to)

        self.steps += 1
        opp_status = self._check_status(self.opponent_colour)
        if opp_status == "WIN":
            self.done = True
            reward -= 100.0
            info["status"] = "LOSS"
            info["winner"] = self.opponent_colour
        elif opp_status == "DRAW":
            self.done = True
            reward -= 2.0
            info["status"] = "DRAW"

        if self.steps >= self.max_steps and not self.done:
            self.done = True
            info["status"] = "MAX_STEPS"

        obs = self._get_observation()
        mask = self.legal_action_mask()
        info["action_mask"] = mask
        print(
            f"[ENV] action={action} "
            f"reward={reward:.3f} "
            f"done={self.done} "
            f"INfo : {info}"
        )
        return obs, reward, self.done, info

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def render_ascii(self) -> None:
        pins = self.agent_pins + self.opponent_pins
        self.board.print_ascii(pins=pins)

    def legal_action_mask(self) -> np.ndarray:
        mask = np.zeros(self.action_dim, dtype=np.float32)
        legal = self._legal_moves_for_agent()
        for pin_id, dests in legal.items():
            for dest in dests:
                mask[pin_id * self.num_cells + dest] = 1.0
        return mask

    def legal_actions(self) -> List[int]:
        mask = self.legal_action_mask()
        return np.flatnonzero(mask).tolist()

    def sample_random_legal_action(self) -> int:
        actions = self.legal_actions()
        if not actions:
            return 0
        return int(self.rng.choice(actions))

    def _init_pins(self, colour: str) -> List[Pin]:
        indices = self.board.axial_of_colour(colour)[:10]
        return [Pin(self.board, idx, id=i, color=colour) for i, idx in enumerate(indices)]

    def _decode_action(self, action: int) -> Tuple[int, int]:
        action = int(action)
        pin_id = action // self.num_cells
        to_index = action % self.num_cells
        return pin_id, to_index

    def _apply_move(self, colour: str, pin_id: int, to_index: int) -> bool:
        pins = self.agent_pins if colour == self.agent_colour else self.opponent_pins
        if not (0 <= pin_id < len(pins)):
            return False
        pin = pins[pin_id]
        if to_index not in pin.getPossibleMoves():
            return False
        return pin.placePin(to_index)

    def _legal_moves_for_colour(self, colour: str) -> Dict[int, List[int]]:
        pins = self.agent_pins if colour == self.agent_colour else self.opponent_pins
        return {i: pin.getPossibleMoves() for i, pin in enumerate(pins) if pin.getPossibleMoves()}

    def _legal_moves_for_agent(self) -> Dict[int, List[int]]:
        return self._legal_moves_for_colour(self.agent_colour)

    def _count_legal_agent_actions(self) -> int:
        legal = self._legal_moves_for_agent()
        return sum(len(v) for v in legal.values())

    def _check_status(self, colour: str) -> str:
        opposite = self.board.colour_opposites[colour]
        pins = self.agent_pins if colour == self.agent_colour else self.opponent_pins

        if all(self.board.cells[p.axialindex].postype == opposite for p in pins):
            return "WIN"
        if all(len(p.getPossibleMoves()) == 0 for p in pins):
            return "DRAW"
        return "PLAYING"

    def _axial_dist(self, a, b) -> int:
        dq = abs(a.q - b.q)
        dr = abs(a.r - b.r)
        ds = abs((-a.q - a.r) - (-b.q - b.r))
        return max(dq, dr, ds)

    def _distance_to_goal(self, colour: str) -> float:
        opposite = self.board.colour_opposites[colour]
        target_idxs = self.board.axial_of_colour(opposite)
        target_cells = [self.board.cells[i] for i in target_idxs]
        pins = self.agent_pins if colour == self.agent_colour else self.opponent_pins

        total = 0.0
        for p in pins:
            cell = self.board.cells[p.axialindex]
            if cell.postype != opposite:
                total += min(self._axial_dist(cell, tgt) for tgt in target_cells)
        return total

    def _pins_in_goal(self, colour: str) -> int:
        opposite = self.board.colour_opposites[colour]
        pins = self.agent_pins if colour == self.agent_colour else self.opponent_pins
        return sum(1 for p in pins if self.board.cells[p.axialindex].postype == opposite)

    def _get_observation(self) -> np.ndarray:
        feats: List[float] = []
        agent_positions = {p.axialindex for p in self.agent_pins}
        opp_positions = {p.axialindex for p in self.opponent_pins}

        # Cell-wise features
        for idx, cell in enumerate(self.board.cells):
            occ = 0
            if cell.occupied:
                if idx in agent_positions:
                    occ = 1
                elif idx in opp_positions:
                    occ = 2
                else:
                    occ = 0

            # Occupancy one-hot: empty / agent / opponent
            occ_feat = [0.0, 0.0, 0.0]
            occ_feat[occ] = 1.0
            feats.extend(occ_feat)

            # Cell type one-hot
            type_feat = [0.0] * len(self.CELL_TYPES)
            type_feat[self.TYPE_TO_IDX.get(cell.postype, 0)] = 1.0
            feats.extend(type_feat)

        # Turn and progress features
        feats.append(1.0)  # agent always acts next in this environment
        feats.append(float(self.steps) / float(max(1, self.max_steps)))
        feats.append(float(self._distance_to_goal(self.agent_colour)) / 100.0)

        return np.asarray(feats, dtype=np.float32)
