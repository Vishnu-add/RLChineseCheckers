"""Inference helpers that plug PPO policies into existing move selection."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from .action_space import ChineseCheckersActionSpace
from .env import ChineseCheckersStateEncoder
from .ppo_agent import PPOAgent


class RLMoveSelector:
    """
    Selects legal moves from either live Pin objects or multi-system JSON state.

    If no checkpoint is present, the selector falls back to random legal moves.
    This keeps gameplay usable before the first training run.
    """

    def __init__(
        self,
        board=None,
        checkpoint_dir: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        deterministic: bool = True,
        allow_random_fallback: bool = True,
        seed: Optional[int] = None,
    ):
        package_root = Path(__file__).resolve().parents[1]
        self.checkpoint_dir = checkpoint_dir or str(package_root / "checkpoints")
        self.checkpoint_path = checkpoint_path
        self.deterministic = deterministic
        self.allow_random_fallback = allow_random_fallback
        self.rng = random.Random(seed)

        self.encoder = ChineseCheckersStateEncoder(board=board)
        self.action_space = ChineseCheckersActionSpace(self.encoder.board_size)
        self.agent = PPOAgent(
            self.encoder.observation_dim,
            self.action_space.n,
            checkpoint_dir=self.checkpoint_dir,
        )
        self.loaded_checkpoint = self.agent.load(checkpoint_path)

    @property
    def using_trained_policy(self) -> bool:
        return self.loaded_checkpoint is not None

    def _random_legal_action(self, mask: np.ndarray) -> int:
        actions = np.flatnonzero(mask)
        if len(actions) == 0:
            raise ValueError("No legal actions available")
        return int(self.rng.choice(actions))

    def select_action(
        self,
        observation: np.ndarray,
        legal_moves: Mapping[int, Sequence[int]],
        deterministic: Optional[bool] = None,
    ) -> int:
        """Select a legal discrete action id from an observation and legal moves."""
        mask = self.action_space.mask_from_legal_moves(legal_moves)
        if not mask.any():
            raise ValueError("No legal moves available")
        if self.loaded_checkpoint is None:
            if not self.allow_random_fallback:
                raise FileNotFoundError(
                    f"No PPO checkpoint found in {self.checkpoint_dir}"
                )
            return self._random_legal_action(mask)
        action_id, _, _ = self.agent.act(
            observation,
            mask,
            deterministic=self.deterministic if deterministic is None else deterministic,
        )
        return int(action_id)

    def select_from_pins(
        self,
        board,
        pins,
        colour: str,
        legal_moves: Optional[Mapping[int, Sequence[int]]] = None,
    ) -> Tuple[int, int]:
        """Return (pin_id, to_index) for live single-system Pin objects."""
        if self.encoder.board is not board:
            self.encoder = ChineseCheckersStateEncoder(board=board)
            self.action_space = ChineseCheckersActionSpace(self.encoder.board_size)
        pins_by_colour: Dict[str, list] = {}
        for pin in pins:
            pins_by_colour.setdefault(pin.color, []).append(pin)
        legal = legal_moves or {
            pin.id: pin.getPossibleMoves()
            for pin in pins_by_colour.get(colour, [])
        }
        obs = self.encoder.encode(pins_by_colour, colour)
        return self.action_space.move_tuple(self.select_action(obs, legal))

    def select_from_state(
        self,
        state: Mapping,
        colour: str,
        legal_moves: Mapping[int, Sequence[int]],
    ) -> Tuple[int, int]:
        """Return (pin_id, to_index) for the multi-system JSON state."""
        obs = self.encoder.encode(
            state.get("pins", {}),
            colour,
            move_count=int(state.get("move_count", 0) or 0),
        )
        return self.action_space.move_tuple(self.select_action(obs, legal_moves))

