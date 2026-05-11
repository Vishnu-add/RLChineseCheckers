# env.py

import numpy as np
import random
import time

from checkers_board import HexBoard
from checkers_pins import Pin
from checkers_gui import BoardGUI


class ChineseCheckersEnv:
    """
    Advanced PPO Environment
    - PPO-friendly
    - Action masking
    - Reward shaping
    - GUI rendering
    - Heuristic opponent
    """

    def __init__(
        self,
        agent_colour="red",
        opponent_colour="blue",
        max_steps=250,
        render=False,
        render_delay=0.05
    ):

        self.agent_colour = agent_colour
        self.opponent_colour = opponent_colour

        self.max_steps = max_steps

        self.render_enabled = render
        self.render_delay = render_delay

        self.gui = None

        self.board = None
        self.pins_by_colour = {}

        self.step_count = 0

        self.goal_rewarded = set()

        # action mapping
        self.action_map = []
        self.action_size = 0

        self._build_action_map()

        self.reset()

    # ==========================================================
    # ACTION SPACE
    # ==========================================================

    def _build_action_map(self):

        board = HexBoard()

        total_cells = len(board.cells)

        self.action_map = []

        for pin_id in range(10):
            for dst in range(total_cells):
                self.action_map.append((pin_id, dst))

        self.action_size = len(self.action_map)

    # ==========================================================
    # RESET
    # ==========================================================

    def reset(self):

        self.board = HexBoard()

        self.step_count = 0

        self.goal_rewarded = set()

        self.pins_by_colour = {}

        for colour in [self.agent_colour, self.opponent_colour]:

            idxs = self.board.axial_of_colour(colour)[:10]

            self.pins_by_colour[colour] = [
                Pin(self.board, idxs[i], id=i, color=colour)
                for i in range(10)
            ]

        if self.render_enabled:

            all_pins = (
                self.pins_by_colour[self.agent_colour]
                + self.pins_by_colour[self.opponent_colour]
            )

            if self.gui is None:
                self.gui = BoardGUI(self.board, all_pins)
                self.gui.root.update()

            else:
                self.gui.refresh(all_pins)
                self.gui.root.update()

        return self._get_obs()

    # ==========================================================
    # OBSERVATION
    # ==========================================================

    def _get_obs(self):

        obs = np.zeros(len(self.board.cells), dtype=np.float32)

        # board encoding
        for pin in self.pins_by_colour[self.agent_colour]:
            obs[pin.axialindex] = 1.0

        for pin in self.pins_by_colour[self.opponent_colour]:
            obs[pin.axialindex] = -1.0

        return obs

    # ==========================================================
    # ACTION MASK
    # ==========================================================

    def get_action_mask(self):

        mask = np.zeros(self.action_size, dtype=np.float32)

        total_cells = len(self.board.cells)

        for pin_id, pin in enumerate(
            self.pins_by_colour[self.agent_colour]
        ):

            legal_moves = pin.getPossibleMoves()

            for dst in legal_moves:

                action_idx = pin_id * total_cells + dst

                mask[action_idx] = 1.0

        return mask

    # ==========================================================
    # DISTANCE TO GOAL
    # ==========================================================

    def _distance_to_goal(self, colour):

        opposite = self.board.colour_opposites[colour]

        target_idxs = self.board.axial_of_colour(opposite)

        total_distance = 0

        for pin in self.pins_by_colour[colour]:

            src = self.board.cells[pin.axialindex]

            best = 999999

            for idx in target_idxs:

                tgt = self.board.cells[idx]

                dq = abs(src.q - tgt.q)
                dr = abs(src.r - tgt.r)
                ds = abs((-src.q - src.r) - (-tgt.q - tgt.r))

                dist = max(dq, dr, ds)

                best = min(best, dist)

            total_distance += best

        return total_distance

    # ==========================================================
    # WIN CHECK
    # ==========================================================

    def _check_win(self, colour):

        opposite = self.board.colour_opposites[colour]

        return all(
            self.board.cells[p.axialindex].postype == opposite
            for p in self.pins_by_colour[colour]
        )

    # ==========================================================
    # HEURISTIC OPPONENT
    # ==========================================================

    def _heuristic_opponent_move(self):

        best_progress = -999999

        best_move = None

        before = self._distance_to_goal(self.opponent_colour)

        for pin_id, pin in enumerate(
            self.pins_by_colour[self.opponent_colour]
        ):

            legal = pin.getPossibleMoves()

            for dst in legal:

                old_idx = pin.axialindex

                # simulate
                self.board.cells[old_idx].occupied = False
                self.board.cells[dst].occupied = True

                pin.axialindex = dst

                after = self._distance_to_goal(
                    self.opponent_colour
                )

                progress = before - after

                # undo
                pin.axialindex = old_idx

                self.board.cells[old_idx].occupied = True
                self.board.cells[dst].occupied = False

                if progress > best_progress:

                    best_progress = progress

                    best_move = (pin, dst)

        if best_move is not None:

            pin, dst = best_move

            pin.placePin(dst)

    # ==========================================================
    # GUI REFRESH
    # ==========================================================

    def _refresh_gui(self):

        if not self.render_enabled:
            return

        all_pins = (
            self.pins_by_colour[self.agent_colour]
            + self.pins_by_colour[self.opponent_colour]
        )

        self.gui.refresh(all_pins)

        self.gui.root.update()

        time.sleep(self.render_delay)

    # ==========================================================
    # STEP
    # ==========================================================

    def step(self, action):

        self.step_count += 1

        reward = -0.05

        done = False

        info = {}

        pin_id, dst = self.action_map[action]

        pin = self.pins_by_colour[self.agent_colour][pin_id]

        legal = pin.getPossibleMoves()

        # ------------------------------------------------------
        # invalid move
        # ------------------------------------------------------

        if dst not in legal:

            reward -= 10.0

            done = True

            return self._get_obs(), reward, done, {
                "invalid_move": True,
                "action_mask": self.get_action_mask()
            }

        # ------------------------------------------------------
        # move agent
        # ------------------------------------------------------

        before = self._distance_to_goal(
            self.agent_colour
        )

        pin.placePin(dst)

        self._refresh_gui()

        after = self._distance_to_goal(
            self.agent_colour
        )

        progress = before - after

        # ------------------------------------------------------
        # small shaping reward
        # ------------------------------------------------------

        if progress > 0:
            reward += 0.05

        # ------------------------------------------------------
        # reward entering goal
        # ------------------------------------------------------

        opposite = self.board.colour_opposites[
            self.agent_colour
        ]

        if (
            self.board.cells[dst].postype == opposite
            and dst not in self.goal_rewarded
        ):

            reward += 5.0

            self.goal_rewarded.add(dst)

        # ------------------------------------------------------
        # win
        # ------------------------------------------------------

        if self._check_win(self.agent_colour):

            reward += 300.0

            done = True

            print(
                f"\n[GAME END] WINNER: "
                f"{self.agent_colour}"
            )

            return self._get_obs(), reward, done, {
                "winner": self.agent_colour,
                "action_mask": self.get_action_mask()
            }

        # ------------------------------------------------------
        # opponent move
        # ------------------------------------------------------

        self._heuristic_opponent_move()

        self._refresh_gui()

        # ------------------------------------------------------
        # opponent win
        # ------------------------------------------------------

        if self._check_win(self.opponent_colour):

            reward -= 300.0

            done = True

            print(
                f"\n[GAME END] WINNER: "
                f"{self.opponent_colour}"
            )

        # ------------------------------------------------------
        # max steps
        # ------------------------------------------------------

        if self.step_count >= self.max_steps:

            done = True

            print("\n[GAME END] DRAW / MAX STEPS")

        # ------------------------------------------------------
        # info
        # ------------------------------------------------------

        info["action_mask"] = self.get_action_mask()

        return self._get_obs(), reward, done, info

# import numpy as np
# import random
# from checkers_board import HexBoard
# from checkers_pins import Pin
# from checkers_gui import BoardGUI

# class ChineseCheckersEnv:
#     """
#     PPO-friendly local environment.
#     Single trainable agent vs random opponent.
#     """

#     # def __init__(self, agent_colour="red", opponent_colour="blue", max_steps=1500,     render=False):
#     def __init__(self, agent_colour="red", opponent_colour="blue", max_steps=400,     render=False):
#         self.agent_colour = agent_colour
#         self.opponent_colour = opponent_colour
#         self.max_steps = max_steps

#         self.board = None
#         self.pins_by_colour = {}
#         self.step_count = 0

#         self.action_map = []
#         self.action_size = 0
    
#         self.render_enabled = render
#         self.gui = None

#         self._build_action_map()
#         self.reset()

#     def _build_action_map(self):
#         # 10 pins × all board cells
#         board = HexBoard()
#         total_cells = len(board.cells)

#         self.action_map = []
#         for pin_id in range(10):
#             for dst in range(total_cells):
#                 self.action_map.append((pin_id, dst))

#         self.action_size = len(self.action_map)

#     def reset(self):
#         self.goal_rewarded = set()
#         self.board = HexBoard()
#         self.step_count = 0

#         self.pins_by_colour = {}

#         for colour in [self.agent_colour, self.opponent_colour]:
#             idxs = self.board.axial_of_colour(colour)[:10]
#             self.pins_by_colour[colour] = [
#                 Pin(self.board, idxs[i], id=i, color=colour)
#                 for i in range(10)
#             ]
        
#         all_pins = (
#             self.pins_by_colour[self.agent_colour] +
#             self.pins_by_colour[self.opponent_colour]
#         )
#         if self.render_enabled:
#             if self.gui is None:
#                 self.gui = BoardGUI(self.board, all_pins)
#                 self.gui.root.update()
#             else:
#                 self.gui.refresh(all_pins)
#                 self.gui.root.update()
        
#         if (
#             self.board.cells[dst].postype == opposite
#             and dst not in self.goal_rewarded
#         ):
#             reward += 5.0
#             self.goal_rewarded.add(dst)

#         return self._get_obs()

#     def _get_obs(self):
#         mapping = {
#             "board": 0,
#             self.agent_colour: 1,
#             self.opponent_colour: -1,
#         }

#         obs = np.zeros(len(self.board.cells), dtype=np.float32)

#         for i, cell in enumerate(self.board.cells):
#             obs[i] = mapping.get(cell.postype, 0)

#         # occupancy
#         for p in self.pins_by_colour[self.agent_colour]:
#             obs[p.axialindex] = 2

#         for p in self.pins_by_colour[self.opponent_colour]:
#             obs[p.axialindex] = -2

#         return obs

#     def get_action_mask(self):
#         mask = np.zeros(self.action_size, dtype=np.float32)

#         for pin_id, pin in enumerate(self.pins_by_colour[self.agent_colour]):
#             legal = pin.getPossibleMoves()

#             for dst in legal:
#                 action_idx = pin_id * len(self.board.cells) + dst
#                 mask[action_idx] = 1.0

#         return mask

#     def _distance_to_goal(self, colour):
#         opposite = self.board.colour_opposites[colour]
#         target_idxs = self.board.axial_of_colour(opposite)

#         total = 0

#         for pin in self.pins_by_colour[colour]:
#             src = self.board.cells[pin.axialindex]

#             best = 999999
#             for idx in target_idxs:
#                 tgt = self.board.cells[idx]

#                 dq = abs(src.q - tgt.q)
#                 dr = abs(src.r - tgt.r)
#                 ds = abs((-src.q - src.r) - (-tgt.q - tgt.r))

#                 dist = max(dq, dr, ds)

#                 if dist < best:
#                     best = dist

#             total += best

#         return total

#     def _check_win(self, colour):
#         opposite = self.board.colour_opposites[colour]

#         return all(
#             self.board.cells[p.axialindex].postype == opposite
#             for p in self.pins_by_colour[colour]
#         )

#     def _random_opponent_move(self):
#         movable = []

#         for pin_id, pin in enumerate(self.pins_by_colour[self.opponent_colour]):
#             legal = pin.getPossibleMoves()

#             if legal:
#                 movable.append((pin_id, pin, legal))

#         if not movable:
#             return

#         pin_id, pin, legal = random.choice(movable)
#         dst = random.choice(legal)

#         pin.placePin(dst)

#     def step(self, action):
#         self.step_count += 1

#         # reward = -0.02
#         reward = -0.05
#         done = False
#         info = {}

#         pin_id, dst = self.action_map[action]

#         pin = self.pins_by_colour[self.agent_colour][pin_id]

#         legal = pin.getPossibleMoves()

#         if dst not in legal:
#             reward -= 5.0
#             done = True

#             return self._get_obs(), reward, done, {
#                 "invalid_move": True,
#                 "action_mask": self.get_action_mask()
#             }

#         before = self._distance_to_goal(self.agent_colour)

#         pin.placePin(dst)
#         if self.render_enabled:
#             all_pins = (
#                 self.pins_by_colour[self.agent_colour] +
#                 self.pins_by_colour[self.opponent_colour]
#             )

#             self.gui.refresh(all_pins)
#             self.gui.root.update()

#         after = self._distance_to_goal(self.agent_colour)

#         progress = before - after

#         # reward += progress * 2.0

#         # if progress <= 0:
#         #     reward -= 0.5

#         # Small shaping reward only
#         # if progress > 0:
#         #     reward += 0.1
#         # elif progress < 0:
#         #     reward -= 0.1
        
#         if progress > 0:
#             reward += 0.05

        
#         # bonus for entering goal
#         opposite = self.board.colour_opposites[self.agent_colour]
#         if self.board.cells[dst].postype == opposite:
#             # reward += 10.0
#             reward += 2.0

#         if self._check_win(self.agent_colour):
#             reward += 100.0
#             done = True
#             print(f"\n[GAME END] WINNER: {self.agent_colour}")

#             return self._get_obs(), reward, done, {
#                 "winner": self.agent_colour,
#                 "action_mask": self.get_action_mask()
#             }

#         # opponent move
#         self._random_opponent_move()
#         if self.render_enabled:
#             all_pins = (
#                 self.pins_by_colour[self.agent_colour] +
#                 self.pins_by_colour[self.opponent_colour]
#             )

#             self.gui.refresh(all_pins)
#             self.gui.root.update()

#         if self._check_win(self.opponent_colour):
#             reward -= 100.0
#             done = True
#             print(f"\n[GAME END] WINNER: {self.opponent_colour}")

#         if self.step_count >= self.max_steps:
#             done = True
#             print("\n[GAME END] DRAW / MAX STEPS")

#         return self._get_obs(), reward, done, {
#             "action_mask": self.get_action_mask()
#         }
