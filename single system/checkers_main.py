
# ------------------------------------------------------------
# Demo
# ------------------------------------------------------------
from checkers_board import BoardPosition,HexBoard
from checkers_pins import Pin
from checkers_gui import BoardGUI
import numpy as np
import re
import random
from collections import defaultdict, deque
import pickle
import os

# RL Agent Class
class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

    def get_state(self, board, boardPins, current_player):
        state = [0] * len(board.cells)
        for pin in boardPins:
            idx = pin.axialindex
            if pin.color == current_player:
                state[idx] = 1
            else:
                state[idx] = -1
        player_onehot = [0] * 6
        colors = ['red', 'blue', 'lawn green', 'yellow', 'purple', 'gray0']
        if current_player in colors:
            player_idx = colors.index(current_player)
            player_onehot[player_idx] = 1
        state.extend(player_onehot)
        return tuple(state)

    def get_actions(self, boardPins, current_player):
        actions = []
        for pin in boardPins:
            if pin.color == current_player:
                for dest in pin.getPossibleMoves():
                    actions.append((pin.id, dest))
        return actions

    def choose_action(self, state, actions):
        if not actions:
            return None
        if random.random() < self.epsilon:
            return random.choice(actions)
        else:
            q_values = [self.q_table[state][action] for action in actions]
            max_q = max(q_values)
            best_actions = [a for a, q in zip(actions, q_values) if q == max_q]
            return random.choice(best_actions)

    def update_q(self, state, action, reward, next_state, next_actions):
        if action is None:
            return
        current_q = self.q_table[state][action]
        max_next_q = max([self.q_table[next_state][a] for a in next_actions], default=0)
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[state][action] = new_q

    def save_q_table(self, filename='q_table.pkl'):
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
        print(f"Q-table saved to {filename}")

    def load_q_table(self, filename='q_table.pkl'):
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                self.q_table = defaultdict(lambda: defaultdict(float), pickle.load(f))
            print(f"Q-table loaded from {filename}")
        else:
            print(f"No Q-table file found at {filename}, starting fresh")

# Reward Function
def calculate_reward(board, boardPins, player, prev_positions, game_over, winner):
    if game_over:
        if winner == player:
            return 100
        else:
            return -100
    reward = -0.1  # small step penalty to discourage stagnation
    opponent_base = board.axial_of_colour(board.colour_opposites[player])
    for pin in boardPins:
        if pin.color == player:
            current_dist = min(abs(pin.axialindex - opp) for opp in opponent_base)
            prev_dist = prev_positions.get(pin.id, current_dist)
            if current_dist < prev_dist:
                reward += 1  # Closer to goal
            elif current_dist > prev_dist:
                reward -= 0.5  # Moved away
    return reward

# Win Check Function
def check_win(board, boardPins, assigned):
    for player in assigned:
        opponent_base = set(board.axial_of_colour(board.colour_opposites[player]))
        player_pins = [pin for pin in boardPins if pin.color == player]
        if all(pin.axialindex in opponent_base for pin in player_pins):
            return True, player
    # Check for draw: all players except one have no moves
    players_with_moves = []
    for player in assigned:
        actions = []
        for pin in boardPins:
            if pin.color == player:
                actions.extend(pin.getPossibleMoves())
        if actions:
            players_with_moves.append(player)
    if len(players_with_moves) <= 1:
        return True, players_with_moves[0] if players_with_moves else None
    return False, None

running = True
num_players = 0
assigned = []
half_colours1 = ['red', 'lawn green', 'yellow']
half_colours2 = ['blue', 'gray0', 'purple']

if __name__ == "__main__":
    rl_mode = True  # Set to True for RL training
    episodes = 1 if rl_mode else 1
    agents = {colour: QLearningAgent() for colour in ['red', 'blue']} if rl_mode else None
    if rl_mode:
        for colour, agent in agents.items():
            agent.load_q_table(filename=f"q_table_{colour}.pkl")

    for episode in range(episodes):
        print(f"Episode {episode + 1}" if rl_mode else "")
        board = HexBoard(R=4, hole_radius=16, spacing=34)
        boardPins = []
        num_turns = 0
        turn = ['']
        input_message = "Type 'exit' to exit. Type 'assign' and press enter for first player: "
        help_mode = True
        game_over = False
        winner = None
        prev_positions = {}  # For reward calculation
        no_progress_counter = 0
        last_positions = None
        position_history = deque(maxlen=100)

        # Assign players automatically for RL
        if rl_mode:
            assigned = ['red', 'blue']
            for colour_set in assigned:
                axials_colour = board.axial_of_colour(colour_set)
                pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
                boardPins += pins
            gui = BoardGUI(board, boardPins)
            candidate_turn = 0
            turn[0] = assigned[candidate_turn]
        else:
            # Human assignment loop
            assignment_done = False
            while not assignment_done and running:
                command = input(input_message)
                if command == 'exit':
                    running = False
                    break
                if command == 'show':
                    continue  # No gui yet
                if command == 'assign' and num_players % 2 == 0 and num_turns == 0:
                    available_colours = [c for c in half_colours1 + half_colours2 if c not in assigned]
                    choice = np.random.choice(available_colours)
                    print('Assigning:', choice)
                    num_players += 1
                    colour_set = choice
                    assigned.append(choice)
                    axials_colour = board.axial_of_colour(colour_set)
                    pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
                    boardPins += pins
                    print("\nASCII hex board (R=4):\n")
                    board.print_ascii(pins=boardPins, empty='·')
                    input_message = "Type 'assign' and press enter for second player: "
                    continue
                if command == 'assign' and num_players % 2 == 1 and num_turns == 0:
                    choice = board.colour_opposites[assigned[-1]]
                    print('Assigning', choice)
                    num_players += 1
                    colour_set = choice
                    assigned.append(choice)
                    axials_colour = board.axial_of_colour(colour_set)
                    pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
                    boardPins += pins
                    print("\nASCII hex board (R=4):\n")
                    board.print_ascii(pins=boardPins, empty='·')
                    input_message = "Type 'assign' and press enter for more players, else type 'start game': "
                    continue
                if command == 'start game' and num_turns == 0:
                    gui = BoardGUI(board, boardPins)
                    candidate_turn = num_turns % len(assigned)
                    turn[0] = assigned[candidate_turn]
                    turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color == turn[0]]
                    print(assigned[candidate_turn].upper() + "'s Turn")
                    print(assigned[candidate_turn] + "'s current positions : format (pin_id, pin_axialindex)\n" + str(turn_pins_positions))
                    if help_mode:
                        helping = True
                        while helping:
                            pin_try_inp = input("Helpmode:Which pin will you move? ")
                            if pin_try_inp == 'exit':
                                running = False
                                break
                            try:
                                try_Pin = [pin for pin in boardPins if pin.color == turn[0] and str(pin.id) == pin_try_inp][0]
                                print("Possible moves:", try_Pin.getPossibleMoves())
                                help_continue = input("Need more help? Yes/No ")
                                if 'Yes' == help_continue:
                                    continue
                                elif 'No' == help_continue:
                                    helping = False
                            except:
                                print("Invalid pin")
                    input_message = 'Enter ' + assigned[candidate_turn] + "'s move: (pin_number, dest_axial): "
                    assignment_done = True
                    break
                # Invalid command
                continue
        
        max_steps = 1500
        steps = 0

        while not game_over and running:
            steps += 1
            if steps > max_steps:
                print("Max steps reached → forcing termination")
                break
            if rl_mode:
                current_player = turn[0]
                current_agent = agents[current_player]
                actions = current_agent.get_actions(boardPins, current_player)
                state = current_agent.get_state(board, boardPins, current_player)
                prev_positions = {pin.id: pin.axialindex for pin in boardPins if pin.color == current_player}
                action = current_agent.choose_action(state, actions)

                if not actions:
                    other_player = assigned[(candidate_turn + 1) % len(assigned)]
                    other_actions = current_agent.get_actions(boardPins, other_player)
                    if not other_actions:
                        print("No moves for both players — ending game")
                        game_over = True
                        winner = None
                        break
                    command = "pass"
                else:
                    if action:
                        pin_num, dest = action
                        command = f"({pin_num},{dest})"
                    else:
                        command = "pass"
            else:
                command = input(input_message)

            if command == 'exit':
                running = False
                break
            if command == 'show':
                if 'gui' in locals():
                    gui.run()
                continue

            # Handle assignments (for human mode)
            if not rl_mode and command == 'assign' and num_players % 2 == 0 and num_turns == 0:
                available_colours = [c for c in half_colours1 + half_colours2 if c not in assigned]
                choice = np.random.choice(available_colours)
                print('Assigning:', choice)
                num_players += 1
                colour_set = choice
                assigned.append(choice)
                axials_colour = board.axial_of_colour(colour_set)
                pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
                boardPins += pins
                print("\nASCII hex board (R=4):\n")
                board.print_ascii(pins=boardPins, empty='·')
                input_message = "Type 'assign' and press enter for second player: "
                continue
            if not rl_mode and command == 'assign' and num_players % 2 == 1 and num_turns == 0:
                choice = board.colour_opposites[assigned[-1]]
                print('Assigning', choice)
                num_players += 1
                colour_set = choice
                assigned.append(choice)
                axials_colour = board.axial_of_colour(colour_set)
                pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
                boardPins += pins
                print("\nASCII hex board (R=4):\n")
                board.print_ascii(pins=boardPins, empty='·')
                input_message = "Type 'assign' and press enter for more players, else type 'start game': "
                continue
            if not rl_mode and command == 'start game' and num_turns == 0:
                gui = BoardGUI(board, boardPins)
                candidate_turn = num_turns % len(assigned)
                turn[0] = assigned[candidate_turn]
                turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color == turn[0]]
                print(assigned[candidate_turn].upper() + "'s Turn")
                print(assigned[candidate_turn] + "'s current positions : format (pin_id, pin_axialindex)\n" + str(turn_pins_positions))
                if help_mode:
                    helping = True
                    while helping:
                        pin_try_inp = input("Helpmode:Which pin will you move? ")
                        if pin_try_inp == 'exit':
                            running = False
                            break
                        try:
                            try_Pin = [pin for pin in boardPins if pin.color == turn[0] and str(pin.id) == pin_try_inp][0]
                            print("Possible moves:", try_Pin.getPossibleMoves())
                            help_continue = input("Need more help? Yes/No ")
                            if 'Yes' == help_continue:
                                continue
                            elif 'No' == help_continue:
                                helping = False
                        except:
                            print("Invalid pin")
                input_message = 'Enter ' + assigned[candidate_turn] + "'s move: (pin_number, dest_axial): "
                continue

            # Move processing
            if "'s move: " in input_message or rl_mode:
                if command == 'exit':
                    running = False
                    break
                current_player = turn[0]
                regex = r"\(\d+,\d+\)"
                if command == 'pass':
                    turn_success = True  # Allow pass for no moves
                elif not re.match(regex, command):
                    print('Format wrong, needs (pin_number, pin_axialposition)')
                    turn_success = False
                else:
                    pin_num = command.split(',')[0].replace('(', '')
                    dest = int(command.split(',')[1].replace(')', ''))
                    turn_Pin = [pin for pin in boardPins if pin.color == turn[0] and str(pin.id) == pin_num]
                    if turn_Pin:
                        turn_Pin = turn_Pin[0]
                        turn_success = turn_Pin.placePin(dest)
                    else:
                        turn_success = False
                print(turn_success)
                if turn_success:
                    game_over, winner = check_win(board, boardPins, assigned)
                    current_positions = tuple(sorted((pin.color, pin.id, pin.axialindex) for pin in boardPins))
                    if last_positions == current_positions:
                        no_progress_counter += 1
                    else:
                        no_progress_counter = 0
                    repetition_count = position_history.count(current_positions)
                    position_history.append(current_positions)
                    last_positions = current_positions
                    if no_progress_counter > 20 or repetition_count >= 1:
                        print("No progress or repeated state detected — terminating episode")
                        game_over = True
                        winner = None
                    if game_over:
                        print(f"Game over! Winner: {winner}")
                        if rl_mode:
                            current_agent = agents[current_player]
                            reward = calculate_reward(board, boardPins, current_player, prev_positions, game_over, winner)
                            next_state = current_agent.get_state(board, boardPins, current_player)
                            next_actions = current_agent.get_actions(boardPins, current_player)
                            current_agent.update_q(state, action, reward, next_state, next_actions)
                        break
                    if rl_mode:
                        current_agent = agents[current_player]
                        reward = calculate_reward(board, boardPins, current_player, prev_positions, game_over, winner)
                        next_state = current_agent.get_state(board, boardPins, current_player)
                        next_actions = current_agent.get_actions(boardPins, current_player)
                        current_agent.update_q(state, action, reward, next_state, next_actions)
                    turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color == turn[0]]
                    print(assigned[candidate_turn].upper() + "'s Turn")
                    print(assigned[candidate_turn] + "'s current positions : format (pin_id, pin_axialindex)\n" + str(turn_pins_positions))
                    print("\nASCII hex board (R=4):\n")
                    board.print_ascii(pins=boardPins, empty='·')
                    if not rl_mode:
                        gui.refresh(boardPins)
                    num_turns += 1
                    candidate_turn = num_turns % len(assigned)
                    turn[0] = assigned[candidate_turn]
                    turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color == turn[0]]
                    print(assigned[candidate_turn].upper() + "'s Turn")
                    print(assigned[candidate_turn] + "'s current positions : format (pin_id, pin_axialindex)\n" + str(turn_pins_positions))
                    if help_mode and not rl_mode:
                        helping = True
                        while helping:
                            pin_try_inp = input("Helpmode:Which pin will you move? ")
                            if pin_try_inp == 'exit':
                                running = False
                                break
                            try:
                                try_Pin = [pin for pin in boardPins if pin.color == turn[0] and str(pin.id) == pin_try_inp][0]
                                print("Possible moves:", try_Pin.getPossibleMoves())
                                help_continue = input("Need more help? Yes/No ")
                                if 'Yes' == help_continue:
                                    continue
                                elif 'No' == help_continue:
                                    helping = False
                            except:
                                print("Invalid pin")
                    input_message = "Enter " + assigned[candidate_turn] + "'s move: (pin_number, dest_axial): "
                else:
                    print(assigned[candidate_turn] + " Try Again")
                    turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color == turn[0]]
                    print(assigned[candidate_turn] + "'s current positions : format (pin_id, pin_axialindex)\n" + str(turn_pins_positions))
                    if help_mode and not rl_mode:
                        helping = True
                        while helping:
                            pin_try_inp = input("Helpmode:Which pin will you move? ")
                            if pin_try_inp == 'exit':
                                running = False
                                break
                            try:
                                try_Pin = [pin for pin in boardPins if pin.color == turn[0] and str(pin.id) == pin_try_inp][0]
                                print("Possible moves:", try_Pin.getPossibleMoves())
                                help_continue = input("Need more help? Yes/No ")
                                if 'Yes' == help_continue:
                                    continue
                                elif 'No' == help_continue:
                                    helping = False
                            except:
                                print("Invalid pin")
                    input_message = "Enter " + assigned[candidate_turn] + "'s move: (pin_number, dest_axial): "
                continue

    if rl_mode:
        for colour, agent in agents.items():
            agent.save_q_table(filename=f"q_table_{colour}.pkl")
