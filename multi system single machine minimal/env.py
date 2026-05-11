# env.py

import numpy as np
import time

from checkers_board import HexBoard
from checkers_pins import Pin
from checkers_gui import BoardGUI


class ChineseCheckersEnv:

    def __init__(
        self,
        agent_colour="red",
        opponent_colour="blue",
        max_steps=600,
        render=False,
        render_delay=0.03,
    ):

        self.agent_colour = agent_colour
        self.opponent_colour = opponent_colour

        self.max_steps = max_steps

        self.render_enabled = render
        self.render_delay = render_delay

        self.gui = None

        self.board = None

        self.pins_by_colour = {}

        self.goal_rewarded = set()

        self.step_count = 0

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

        self.used_pins = set()

        self.goal_rewarded = set()

        self.step_count = 0

        self.pins_by_colour = {}

        for colour in [self.agent_colour, self.opponent_colour]:

            idxs = self.board.axial_of_colour(colour)[:10]

            self.pins_by_colour[colour] = [
                Pin(self.board, idxs[i], id=i, color=colour)
                for i in range(10)
            ]

        self._refresh_gui()

        return self._get_obs()

    # ==========================================================
    # OBSERVATION
    # ==========================================================

    def _get_obs(self):

        num_cells = len(self.board.cells)

        obs = np.zeros((4, num_cells), dtype=np.float32)

        # agent pieces
        for pin in self.pins_by_colour[self.agent_colour]:
            obs[0][pin.axialindex] = 1.0

        # opponent pieces
        for pin in self.pins_by_colour[self.opponent_colour]:
            obs[1][pin.axialindex] = 1.0

        # agent target cells
        target = self.board.colour_opposites[
            self.agent_colour
        ]

        for idx in self.board.axial_of_colour(target):
            obs[2][idx] = 1.0

        # opponent target cells
        target2 = self.board.colour_opposites[
            self.opponent_colour
        ]

        for idx in self.board.axial_of_colour(target2):
            obs[3][idx] = 1.0

        return obs.flatten()

    # ==========================================================
    # ACTION MASK
    # ==========================================================

    def get_action_mask(self, colour=None):

        if colour is None:
            colour = self.agent_colour

        mask = np.zeros(self.action_size, dtype=np.float32)

        total_cells = len(self.board.cells)

        for pin_id, pin in enumerate(
            self.pins_by_colour[colour]
        ):

            legal = pin.getPossibleMoves()

            for dst in legal:

                idx = pin_id * total_cells + dst

                mask[idx] = 1.0

        return mask

    # ==========================================================
    # DISTANCE TO GOAL
    # ==========================================================

    def _distance_to_goal(self, colour):

        opposite = self.board.colour_opposites[colour]

        target_idxs = self.board.axial_of_colour(opposite)

        total = 0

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

            total += best

        return total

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
    # STRONG HEURISTIC OPPONENT
    # ==========================================================

    def _strong_heuristic_opponent_move(self):

        best_score = -999999

        best_move = None

        before = self._distance_to_goal(
            self.opponent_colour
        )

        for pin_id, pin in enumerate(
            self.pins_by_colour[self.opponent_colour]
        ):

            legal = pin.getPossibleMoves()

            for dst in legal:

                old = pin.axialindex

                self.board.cells[old].occupied = False
                self.board.cells[dst].occupied = True

                pin.axialindex = dst

                after = self._distance_to_goal(
                    self.opponent_colour
                )

                progress = before - after

                pin.axialindex = old

                self.board.cells[old].occupied = True
                self.board.cells[dst].occupied = False

                if progress > best_score:

                    best_score = progress

                    best_move = (pin, dst)

        if best_move:

            pin, dst = best_move

            pin.placePin(dst)

    # ==========================================================
    # WEAK HEURISTIC OPPONENT
    # ==========================================================
    def _heuristic_opponent_move(self):

        # ======================================================
        # WEAK OPPONENT
        # ======================================================

        # 60% chance to completely skip move
        if np.random.rand() < 0.6:
            return

        # 50% chance to play random move
        play_random = np.random.rand() < 0.5

        movable = []

        for pin_id, pin in enumerate(
            self.pins_by_colour[self.opponent_colour]
        ):

            legal = pin.getPossibleMoves()

            if legal:
                movable.append((pin, legal))

        if not movable:
            return

        # ======================================================
        # RANDOM MOVE
        # ======================================================

        if play_random:

            pin, legal = movable[
                np.random.randint(len(movable))
            ]

            dst = legal[
                np.random.randint(len(legal))
            ]

            pin.placePin(dst)

            return

        # ======================================================
        # SIMPLE HEURISTIC MOVE
        # ======================================================

        best_score = -999999

        best_move = None

        before = self._distance_to_goal(
            self.opponent_colour
        )

        for pin, legal in movable:

            for dst in legal:

                old = pin.axialindex

                # simulate
                self.board.cells[old].occupied = False
                self.board.cells[dst].occupied = True

                pin.axialindex = dst

                after = self._distance_to_goal(
                    self.opponent_colour
                )

                progress = before - after

                # undo
                pin.axialindex = old

                self.board.cells[old].occupied = True
                self.board.cells[dst].occupied = False

                if progress > best_score:

                    best_score = progress

                    best_move = (pin, dst)

        if best_move:

            pin, dst = best_move

            pin.placePin(dst)
    
    # ==========================================================
    # GUI
    # ==========================================================

    def _refresh_gui(self):

        if not self.render_enabled:
            return

        all_pins = (
            self.pins_by_colour[self.agent_colour]
            + self.pins_by_colour[self.opponent_colour]
        )

        if self.gui is None:

            self.gui = BoardGUI(
                self.board,
                all_pins
            )

        else:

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

        pin_id, dst = self.action_map[action]

        pin = self.pins_by_colour[
            self.agent_colour
        ][pin_id]

        legal = pin.getPossibleMoves()

        # ------------------------------------------------------
        # invalid move
        # ------------------------------------------------------

        if dst not in legal:

            reward -= 10

            done = True

            return (
                self._get_obs(),
                reward,
                done,
                {
                    "invalid_move": True,
                    "action_mask": self.get_action_mask()
                }
            )
    
        # diversity reward : for moving all pieces, not just one or two
        if pin_id not in self.used_pins:
            reward += 2.0
            self.used_pins.add(pin_id)

        # ------------------------------------------------------
        # BASE EXIT REWARD
        # ------------------------------------------------------

        starting_zone = self.board.axial_of_colour(
            self.agent_colour
        )

        was_in_base = (
            pin.axialindex in starting_zone
        )

        # ------------------------------------------------------
        # DISTANCE BEFORE
        # ------------------------------------------------------

        before = self._distance_to_goal(
            self.agent_colour
        )

        # ------------------------------------------------------
        # MOVE
        # ------------------------------------------------------

        pin.placePin(dst)

        self._refresh_gui()

        # ------------------------------------------------------
        # DISTANCE AFTER
        # ------------------------------------------------------

        after = self._distance_to_goal(
            self.agent_colour
        )

        progress = before - after

        # ------------------------------------------------------
        # SMALL PROGRESS REWARD
        # ------------------------------------------------------

        if progress > 0:
            reward += 0.05

        # ------------------------------------------------------
        # BASE EXIT BONUS
        # ------------------------------------------------------

        now_in_base = (
            pin.axialindex in starting_zone
        )

        if was_in_base and not now_in_base:

            # reward += 3.0
            reward += 15.0

        # ------------------------------------------------------
        # BASE CAMPING PENALTY
        # ------------------------------------------------------

        remaining_in_base = 0

        for p in self.pins_by_colour[
            self.agent_colour
        ]:

            if p.axialindex in starting_zone:
                remaining_in_base += 1

        # reward -= remaining_in_base * 0.02
        reward -= remaining_in_base * 0.3

        # ------------------------------------------------------
        # GOAL ENTRY BONUS
        # ------------------------------------------------------

        opposite = self.board.colour_opposites[
            self.agent_colour
        ]

        if (
            self.board.cells[dst].postype == opposite
            and dst not in self.goal_rewarded
        ):

            reward += 5

            self.goal_rewarded.add(dst)

        # ------------------------------------------------------
        # WIN
        # ------------------------------------------------------

        if self._check_win(self.agent_colour):

            reward += 300

            done = True

            print(
                f"\n[GAME END] WINNER: "
                f"{self.agent_colour}"
            )

            return (
                self._get_obs(),
                reward,
                done,
                {
                    "winner": self.agent_colour,
                    "action_mask": self.get_action_mask()
                }
            )

        # ------------------------------------------------------
        # HEURISTIC OPPONENT MOVE
        # ------------------------------------------------------

        self._heuristic_opponent_move()

        self._refresh_gui()

        # ------------------------------------------------------
        # OPPONENT WIN
        # ------------------------------------------------------

        if self._check_win(self.opponent_colour):

            # reward -= 300
            reward -= 80

            done = True

            print(
                f"\n[GAME END] WINNER: "
                f"{self.opponent_colour}"
            )

        # ------------------------------------------------------
        # MAX STEPS
        # ------------------------------------------------------

        if self.step_count >= self.max_steps:

            done = True

            print("\n[GAME END] DRAW / MAX STEPS")

        if done:
            final_distance = self._distance_to_goal(
                self.agent_colour
            )

            print(
                f"[EPISODE END] "
                f"Distance={final_distance}"
            )

        # ------------------------------------------------------
        # RETURN
        # ------------------------------------------------------

        return (
            self._get_obs(),
            reward,
            done,
            {
                "action_mask": self.get_action_mask()
            }
        )


# # Final env file generated in chat response.
# import numpy as np
# import random
# import time

# from checkers_board import HexBoard
# from checkers_pins import Pin
# from checkers_gui import BoardGUI


# class ChineseCheckersEnv:
#     """
#     Advanced Self-Play Environment
#     """

#     def __init__(
#         self,
#         agent_colour="red",
#         opponent_colour="blue",
#         max_steps=250,
#         render=False,
#         render_delay=0.03,
#     ):

#         self.agent_colour = agent_colour
#         self.opponent_colour = opponent_colour

#         self.max_steps = max_steps

#         self.render_enabled = render
#         self.render_delay = render_delay

#         self.gui = None

#         self.board = None
#         self.pins_by_colour = {}

#         self.goal_rewarded = set()

#         self.step_count = 0

#         self.action_map = []
#         self.action_size = 0

#         self._build_action_map()

#         self.reset()

#     # ==========================================================
#     # ACTION SPACE
#     # ==========================================================

#     def _build_action_map(self):

#         board = HexBoard()

#         total_cells = len(board.cells)

#         self.action_map = []

#         for pin_id in range(10):
#             for dst in range(total_cells):
#                 self.action_map.append((pin_id, dst))

#         self.action_size = len(self.action_map)

#     # ==========================================================
#     # RESET
#     # ==========================================================

#     def reset(self):

#         self.board = HexBoard()

#         self.goal_rewarded = set()

#         self.step_count = 0

#         self.pins_by_colour = {}

#         for colour in [self.agent_colour, self.opponent_colour]:

#             idxs = self.board.axial_of_colour(colour)[:10]

#             self.pins_by_colour[colour] = [
#                 Pin(self.board, idxs[i], id=i, color=colour)
#                 for i in range(10)
#             ]

#         self._refresh_gui()

#         return self._get_obs()

#     # ==========================================================
#     # OBSERVATION
#     # ==========================================================

#     def _get_obs(self):

#         num_cells = len(self.board.cells)

#         obs = np.zeros((4, num_cells), dtype=np.float32)

#         # agent pieces
#         for pin in self.pins_by_colour[self.agent_colour]:
#             obs[0][pin.axialindex] = 1.0

#         # opponent pieces
#         for pin in self.pins_by_colour[self.opponent_colour]:
#             obs[1][pin.axialindex] = 1.0

#         # agent target
#         target = self.board.colour_opposites[self.agent_colour]

#         for idx in self.board.axial_of_colour(target):
#             obs[2][idx] = 1.0

#         # opponent target
#         target2 = self.board.colour_opposites[self.opponent_colour]

#         for idx in self.board.axial_of_colour(target2):
#             obs[3][idx] = 1.0

#         return obs.flatten()

#     # ==========================================================
#     # ACTION MASK
#     # ==========================================================

#     def get_action_mask(self, colour=None):

#         if colour is None:
#             colour = self.agent_colour

#         mask = np.zeros(self.action_size, dtype=np.float32)

#         total_cells = len(self.board.cells)

#         for pin_id, pin in enumerate(
#             self.pins_by_colour[colour]
#         ):

#             legal = pin.getPossibleMoves()

#             for dst in legal:

#                 idx = pin_id * total_cells + dst

#                 mask[idx] = 1.0

#         return mask

#     # ==========================================================
#     # DISTANCE
#     # ==========================================================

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

#                 best = min(best, dist)

#             total += best

#         return total

#     # ==========================================================
#     # WIN
#     # ==========================================================

#     def _check_win(self, colour):

#         opposite = self.board.colour_opposites[colour]

#         return all(
#             self.board.cells[p.axialindex].postype == opposite
#             for p in self.pins_by_colour[colour]
#         )

#     # ==========================================================
#     # OPPONENT POLICY
#     # ==========================================================

#     def _heuristic_opponent_move(self):

#         best_score = -999999

#         best_move = None

#         before = self._distance_to_goal(
#             self.opponent_colour
#         )

#         for pin_id, pin in enumerate(
#             self.pins_by_colour[self.opponent_colour]
#         ):

#             legal = pin.getPossibleMoves()

#             for dst in legal:

#                 old = pin.axialindex

#                 self.board.cells[old].occupied = False
#                 self.board.cells[dst].occupied = True

#                 pin.axialindex = dst

#                 after = self._distance_to_goal(
#                     self.opponent_colour
#                 )

#                 progress = before - after

#                 pin.axialindex = old

#                 self.board.cells[old].occupied = True
#                 self.board.cells[dst].occupied = False

#                 if progress > best_score:

#                     best_score = progress

#                     best_move = (pin, dst)

#         if best_move:

#             pin, dst = best_move

#             pin.placePin(dst)

#     # ==========================================================
#     # GUI
#     # ==========================================================

#     def _refresh_gui(self):

#         if not self.render_enabled:
#             return

#         all_pins = (
#             self.pins_by_colour[self.agent_colour]
#             + self.pins_by_colour[self.opponent_colour]
#         )

#         if self.gui is None:

#             self.gui = BoardGUI(
#                 self.board,
#                 all_pins
#             )

#         else:

#             self.gui.refresh(all_pins)

#         self.gui.root.update()

#         time.sleep(self.render_delay)

#     # ==========================================================
#     # STEP
#     # ==========================================================

#     def step(self, action):

#         self.step_count += 1

#         reward = -0.05

#         done = False

#         pin_id, dst = self.action_map[action]

#         pin = self.pins_by_colour[
#             self.agent_colour
#         ][pin_id]

#         legal = pin.getPossibleMoves()

#         # invalid move
#         if dst not in legal:

#             reward -= 10

#             done = True

#             return (
#                 self._get_obs(),
#                 reward,
#                 done,
#                 {
#                     "invalid_move": True,
#                     "action_mask": self.get_action_mask()
#                 }
#             )

#         before = self._distance_to_goal(
#             self.agent_colour
#         )

#         pin.placePin(dst)

#         self._refresh_gui()

#         after = self._distance_to_goal(
#             self.agent_colour
#         )

#         progress = before - after

#         if progress > 0:
#             reward += 0.05

#         opposite = self.board.colour_opposites[
#             self.agent_colour
#         ]

#         if (
#             self.board.cells[dst].postype == opposite
#             and dst not in self.goal_rewarded
#         ):

#             reward += 5

#             self.goal_rewarded.add(dst)

#         if self._check_win(self.agent_colour):

#             reward += 300

#             done = True

#             print(
#                 f"\n[GAME END] WINNER: "
#                 f"{self.agent_colour}"
#             )

#             return (
#                 self._get_obs(),
#                 reward,
#                 done,
#                 {
#                     "winner": self.agent_colour,
#                     "action_mask": self.get_action_mask()
#                 }
#             )

#         # heuristic opponent
#         self._heuristic_opponent_move()

#         self._refresh_gui()

#         if self._check_win(self.opponent_colour):

#             reward -= 300

#             done = True

#             print(
#                 f"\n[GAME END] WINNER: "
#                 f"{self.opponent_colour}"
#             )

#         if self.step_count >= self.max_steps:

#             done = True

#             print("\n[GAME END] DRAW / MAX STEPS")

#         return (
#             self._get_obs(),
#             reward,
#             done,
#             {
#                 "action_mask": self.get_action_mask()
#             }
#         )
