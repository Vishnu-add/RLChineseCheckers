"""Discrete action mapping and legal-action masks for Chinese Checkers."""

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class MoveAction:
    """A decoded move selected by a policy."""

    pin_id: int
    to_index: int


class ChineseCheckersActionSpace:
    """
    Maps the existing move format to a fixed discrete action space.

    Action id:
        pin_id * board_size + destination_cell_index

    This keeps the neural policy fixed-size while preserving the current
    game engine's natural move representation: (pin number, destination).
    """

    def __init__(self, board_size: int, pins_per_player: int = 10):
        self.board_size = int(board_size)
        self.pins_per_player = int(pins_per_player)
        self.n = self.board_size * self.pins_per_player

    def encode(self, pin_id: int, to_index: int) -> int:
        """Return a discrete action id for an executable move."""
        pin_id = int(pin_id)
        to_index = int(to_index)
        if not 0 <= pin_id < self.pins_per_player:
            raise ValueError(f"pin_id out of range: {pin_id}")
        if not 0 <= to_index < self.board_size:
            raise ValueError(f"to_index out of range: {to_index}")
        return pin_id * self.board_size + to_index

    def decode(self, action_id: int) -> MoveAction:
        """Decode a discrete action id back to the existing move format."""
        action_id = int(action_id)
        if not 0 <= action_id < self.n:
            raise ValueError(f"action_id out of range: {action_id}")
        pin_id, to_index = divmod(action_id, self.board_size)
        return MoveAction(pin_id=pin_id, to_index=to_index)

    def mask_from_legal_moves(self, legal_moves: Mapping[int, Sequence[int]]) -> np.ndarray:
        """
        Build a boolean mask with True exactly where an action is legal.

        legal_moves may have int or string keys because the multi-system
        JSON client receives dictionary keys as strings.
        """
        mask = np.zeros(self.n, dtype=np.bool_)
        for raw_pin_id, destinations in legal_moves.items():
            try:
                pin_id = int(raw_pin_id)
            except (TypeError, ValueError):
                continue
            if not 0 <= pin_id < self.pins_per_player:
                continue
            for raw_to_index in destinations or ():
                try:
                    to_index = int(raw_to_index)
                except (TypeError, ValueError):
                    continue
                if 0 <= to_index < self.board_size:
                    mask[self.encode(pin_id, to_index)] = True
        return mask

    def legal_actions(self, legal_moves: Mapping[int, Sequence[int]]) -> np.ndarray:
        """Return all legal action ids for a legal-move dictionary."""
        return np.flatnonzero(self.mask_from_legal_moves(legal_moves))

    def move_tuple(self, action_id: int) -> Tuple[int, int]:
        """Return (pin_id, to_index) for convenience at integration points."""
        action = self.decode(action_id)
        return action.pin_id, action.to_index

