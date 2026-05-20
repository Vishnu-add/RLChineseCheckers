
# ------------------------------------------------------------
# Demo
# ------------------------------------------------------------
from checkers_board import BoardPosition,HexBoard
from checkers_pins import Pin
from checkers_gui import BoardGUI
import argparse
import numpy as np
import random
import re
import sys
import time

from rl.env import RLChineseCheckersEnv
from rl.inference import RLMoveSelector
from rl.train_ppo import TrainConfig, train as train_ppo_agent
from rl.train_az import AZTrainConfig, train as train_az_agent

running = True
num_players = 0
assigned = []
half_colours1 = ['red', 'lawn green', 'yellow']
half_colours2 = ['blue', 'gray0', 'purple']


def parse_cli_args():
    """Parse optional RL flags while preserving the original no-arg CLI."""
    parser = argparse.ArgumentParser(description="Chinese Checkers single-system runner")
    parser.add_argument(
        "--rl-mode",
        choices=["human", "train", "train-az", "ai-vs-ai"],
        default="human",
        help="human keeps the original prompt flow; train runs PPO; train-az runs AlphaZero-style self-play; ai-vs-ai runs an autonomous match.",
    )
    parser.add_argument(
        "--ai-colours",
        default="",
        help="Comma-separated colours controlled by PPO during normal human mode, e.g. red,blue.",
    )
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--log-dir", default=None)
    parser.add_argument("--deterministic", action="store_true", help="Use greedy PPO inference.")
    parser.add_argument("--no-random-fallback", action="store_true")
    parser.add_argument("--ai-delay", type=float, default=0.0)
    parser.add_argument("--max-ai-turns", type=int, default=300)
    parser.add_argument("--total-timesteps", type=int, default=20_000)
    parser.add_argument("--rollout-steps", type=int, default=1024)
    parser.add_argument("--max-episode-steps", type=int, default=700)
    parser.add_argument(
        "--train-colours",
        default="all",
        help="Comma-separated colours for one setup, or 'all' for sampled 2/4/6-player combinations.",
    )
    parser.add_argument("--player-counts", default="2,4,6")
    parser.add_argument("--single-colour-scenario", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--visualize-training", action="store_true")
    parser.add_argument("--visualize-every", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--memory-cleanup-interval", type=int, default=1)
    return parser.parse_args()


def parse_colour_list(raw_colours):
    return [colour.strip() for colour in raw_colours.split(",") if colour.strip()]


def legal_moves_for_colour(board_pins, colour):
    return {
        pin.id: pin.getPossibleMoves()
        for pin in board_pins
        if pin.color == colour
    }


def select_ai_move(board, board_pins, colour, selector):
    legal_moves = legal_moves_for_colour(board_pins, colour)
    if selector is not None:
        return selector.select_from_pins(board, board_pins, colour, legal_moves)

    movable = [(pin_id, moves) for pin_id, moves in legal_moves.items() if moves]
    if not movable:
        raise ValueError(f"No legal moves available for {colour}")
    pin_id, moves = random.choice(movable)
    return int(pin_id), int(random.choice(moves))


def run_training_from_args(args):
    colours = tuple(parse_colour_list(args.train_colours))
    player_counts = tuple(int(count.strip()) for count in args.player_counts.split(",") if count.strip())
    config = TrainConfig(
        total_timesteps=args.total_timesteps,
        rollout_steps=args.rollout_steps,
        max_episode_steps=args.max_episode_steps,
        colours=colours,
        player_counts=player_counts,
        all_combinations=not args.single_colour_scenario,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        save_interval=args.save_interval,
        eval_episodes=args.eval_episodes,
        tensorboard=args.tensorboard,
        visualize=args.visualize_training,
        visualize_every=args.visualize_every,
        learning_rate=args.learning_rate,
        update_epochs=args.update_epochs,
        minibatch_size=args.minibatch_size,
        memory_cleanup_interval=args.memory_cleanup_interval,
    )
    train_ppo_agent(config)


def run_training_az_from_args(args):
    colours = tuple(parse_colour_list(args.train_colours))
    player_counts = tuple(int(count.strip()) for count in args.player_counts.split(",") if count.strip())
    config = AZTrainConfig(
        total_iterations=args.total_timesteps // 20 if args.total_timesteps > 20 else args.total_timesteps,
        games_per_iteration=max(4, args.rollout_steps // 128),
        num_simulations=32,
        max_episode_steps=args.max_episode_steps,
        player_counts=player_counts,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir,
        learning_rate=args.learning_rate,
        batch_size=args.minibatch_size,
        epochs=args.update_epochs,
        tensorboard=args.tensorboard,
    )
    train_az_agent(config)


def run_ai_vs_ai_from_args(args):
    colours = tuple(parse_colour_list(args.train_colours) or ["red", "blue"])
    env = RLChineseCheckersEnv(
        colours=colours,
        max_steps=args.max_ai_turns,
        seed=args.seed,
    )
    selector = RLMoveSelector(
        board=env.board,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_path=args.checkpoint_path,
        deterministic=args.deterministic,
        allow_random_fallback=not args.no_random_fallback,
        seed=args.seed,
    )
    obs = env.reset(seed=args.seed)
    print(
        "AI-vs-AI started "
        f"({', '.join(colours)}), policy="
        f"{'checkpoint' if selector.using_trained_policy else 'random fallback'}"
    )
    done = False
    while not done:
        colour = env.current_colour
        legal_moves = env.legal_moves(colour)
        action_id = selector.select_action(obs, legal_moves)
        pin_id, to_index = env.action_space.move_tuple(action_id)
        obs, reward, done, info = env.step(action_id)
        print(
            f"turn={env.move_count:03d} {colour}: "
            f"pin {pin_id} -> {to_index} reward={reward:.3f}"
        )
        if args.ai_delay > 0:
            time.sleep(args.ai_delay)
    env.render_ascii()
    if env.winner:
        print(f"Winner: {env.winner}")
    else:
        print("Finished without a winner.")


if __name__ == "__main__":
    args = parse_cli_args()
    if args.rl_mode == "train":
        run_training_from_args(args)
        sys.exit(0)
    if args.rl_mode == "train-az":
        run_training_az_from_args(args)
        sys.exit(0)
    if args.rl_mode == "ai-vs-ai":
        run_ai_vs_ai_from_args(args)
        sys.exit(0)

    board = HexBoard(R=4, hole_radius=16, spacing=34)
    boardPins = []
    num_turns = 0
    turn = ['']
    input_message = "Type 'exit' to exit. Type 'assign' and press enter for first player: "
    help_mode = True
    ai_colours = set(parse_colour_list(args.ai_colours))
    ai_selector = None
    if ai_colours:
        ai_selector = RLMoveSelector(
            board=board,
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_path=args.checkpoint_path,
            deterministic=args.deterministic,
            allow_random_fallback=not args.no_random_fallback,
            seed=args.seed,
        )
        print(
            "PPO move selection enabled for "
            f"{sorted(ai_colours)} using "
            f"{'checkpoint' if ai_selector.using_trained_policy else 'random fallback'}."
        )

    

    while running==True:
        if "'s move: " in input_message and turn[0] in ai_colours:
            if args.ai_delay > 0:
                time.sleep(args.ai_delay)
            command = "__ppo_ai__"
            print(input_message, end="")
        else:
            command = input(input_message)
        if command == 'exit':
            exit()
        if command == 'show':
            gui.run()
        if command == 'assign' and num_players %2 == 0 and num_turns==0:
            available_colours = [c for c in half_colours1+half_colours2 if c not in assigned]
            print('Av:',available_colours)
            choice = np.random.choice(available_colours)
            print('Assigning:',choice)
            num_players+=1
            colour_set=choice
            assigned.append(choice)

            axials_colour = board.axial_of_colour(colour_set)
            pins = []   
            pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
            boardPins+= pins
            print(boardPins)

            print("\nASCII hex board (R=4):\n")
            board.print_ascii(pins=boardPins, empty='·')
            input_message = "Type 'assign' and press enter for second player: "
            continue
        if command == 'assign' and num_players % 2 ==1 and num_turns==0:
            choice = board.colour_opposites[assigned[-1]]
            print('Assigning', choice)
            num_players+=1
            colour_set=choice
            assigned.append(choice)

            axials_colour = board.axial_of_colour(colour_set)
            pins = []   
            pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
            boardPins+= pins

            print("\nASCII hex board (R=4):\n")
            board.print_ascii(pins=boardPins, empty='·')
            input_message = "Type 'assign' and press enter for more players, else type 'start game': "
            continue
        '''if command == 'assign' and num_players > 2 and num_turns==0:
            temp = [h for h in half_colours1+half_colours2 if h not in assigned]
            choice = np.random.choice(temp)
            print('Assigning', choice)
            num_players+=1
            colour_set=choice
            assigned.append(choice)

            axials_colour = board.axial_of_colour(colour_set)
            pins = []   
            pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]
            boardPins+= pins

            print("\nASCII hex board (R=4):\n")
            board.print_ascii(pins=boardPins, empty='·')
            input_message = "Type 'assign' and press enter for more players, else type 'start game': "
            continue'''
        if command == 'start game' and num_turns==0:
            gui = BoardGUI(board, boardPins)
            candidate_turn = num_turns%len(assigned)
            turn[0] = assigned[candidate_turn]
            turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color==turn[-1]]
            print(assigned[candidate_turn].upper() +"'s Turn")
            print(assigned[candidate_turn] +"'s current positions : format (pin_id, pin_axialindex)\n"+str(turn_pins_positions))
            if help_mode and turn[0] not in ai_colours:
                helping = True
                while helping:
                    pin_try_inp = input("Helpmode:Which pin will you move? " )
                    if pin_try_inp == 'exit':
                        exit()
                    try_Pin = [pin for pin in boardPins if pin.color==turn[0] and str(pin.id) ==pin_try_inp][0]
                    print("Possible moves:", try_Pin.getPossibleMoves())
                    help_continue = input("Need more help? Yes/No ")
                    if 'Yes'==help_continue:
                        continue
                    elif 'No'==help_continue:
                        helping = False
                        continue
                    else:
                        continue
            input_message = 'Enter '+assigned[candidate_turn] +"'s move: (pin_number, dest_axial): "
            continue
        if "'s move: " in input_message:
            if command == 'exit':
                exit()
            if command == "__ppo_ai__":
                try:
                    pin_num, dest = select_ai_move(board, boardPins, turn[0], ai_selector)
                    command = f"({pin_num},{dest})"
                    print(command)
                except Exception as exc:
                    print(f"AI move selection failed: {exc}")
                    turn_success = False
            regex = r"\(\d+,\d+\)"
            if command != "__ppo_ai__" and not re.match(regex, command):
                print('Format wrong, needs (pin_number, pin_axialposition)')
                turn_success = False
            elif re.match(regex, command):
                pin_num = command.split(',')[0].replace('(','')
                dest = int(command.split(',')[1].replace(')',''))
                turn_Pin = [pin for pin in boardPins if pin.color==turn[0] and str(pin.id) ==pin_num][0]
                turn_success = turn_Pin.placePin(dest)
            print(turn_success)
            if turn_success:
                turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color==turn[-1]]
                print(assigned[candidate_turn].upper() +"'s Turn")
                print(assigned[candidate_turn] +"'s current positions : format (pin_id, pin_axialindex)\n"+str(turn_pins_positions))
                print("\nASCII hex board (R=4):\n")
                board.print_ascii(pins=boardPins, empty='·')
                gui.refresh(boardPins)
                num_turns+=1
                candidate_turn = num_turns%len(assigned)
                turn[0] = assigned[candidate_turn]
                turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color==turn[-1]]
                print(assigned[candidate_turn].upper() +"'s Turn")
                print(assigned[candidate_turn] +"'s current positions : format (pin_id, pin_axialindex)\n"+str(turn_pins_positions))
                if help_mode and turn[0] not in ai_colours:
                    helping = True
                    while helping:
                        pin_try_inp = input("Helpmode:Which pin will you move? " )
                        if pin_try_inp == 'exit':
                            exit()
                        try_Pin = [pin for pin in boardPins if pin.color==turn[0] and str(pin.id) ==pin_try_inp][0]
                        print("Possible moves:", try_Pin.getPossibleMoves())
                        help_continue = input("Need more help? Yes/No ")
                        if 'Yes'==help_continue:
                            continue
                        elif 'No'==help_continue:
                            helping = False
                            continue
                        else:
                            continue
                input_message = "Enter "+assigned[candidate_turn] +"'s move: (pin_number, dest_axial): "
            else:
                print(assigned[candidate_turn] +" Try Again")
                turn_pins_positions = [(pin.id, pin.axialindex) for pin in boardPins if pin.color==turn[-1]]
                print(assigned[candidate_turn] +"'s current positions : format (pin_id, pin_axialindex)\n"+str(turn_pins_positions))
                if help_mode and turn[0] not in ai_colours:
                    helping = True
                    while helping:
                        pin_try_inp = input("Helpmode:Which pin will you move? " )
                        if pin_try_inp == 'exit':
                            exit()
                        try_Pin = [pin for pin in boardPins if pin.color==turn[0] and str(pin.id) ==pin_try_inp][0]
                        print("Possible moves:", try_Pin.getPossibleMoves())
                        help_continue = input("Need more help? Yes/No ")
                        if 'Yes'==help_continue:
                            continue
                        elif 'No'==help_continue:
                            helping = False
                            continue
                        else:
                            continue
                input_message = "Enter "+assigned[candidate_turn] +"'s move: (pin_number, dest_axial): "
            continue








            







    '''colour_set='red'
    axials_colour = board.axial_of_colour(colour_set)
    print(axials_colour)
    pins = []   
    pins = [Pin(board, axials_colour[i], id=i, color=colour_set) for i in range(10)]

    print("\nASCII hex board (R=4):\n")
    board.print_ascii(pins=pins, empty='·')

    #board.axial 

    gui = BoardGUI(board, pins)
    gui.run()'''
