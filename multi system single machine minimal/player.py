# =============================================================
# player.py — simplified client that relies ONLY on JSON state
# =============================================================

import os
import argparse
import json
import random
import socket
import time
from typing import Dict, Any

from rl.inference import RLMoveSelector

HOST = "127.0.0.1"
PORT = 50555
DEBUG_NET = os.getenv("DEBUG_NET", "0") not in ("0", "", "false", "False")


def debug(*args):
    if DEBUG_NET:
        print("[NET]", *args)


def rpc(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Send JSON to server and receive JSON reply."""
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(10.0)
    try:
        s.connect((HOST, PORT))
    except Exception as e:
        return {"ok": False, "error": f"connect-failed: {e}"}

    s.sendall(json.dumps(payload).encode("utf-8"))
    data = s.recv(1_000_000)
    s.close()

    if not data:
        return {"ok": False, "error": "no-response"}

    try:
        return json.loads(data.decode("utf-8"))
    except Exception as e:
        return {"ok": False, "error": f"bad-json: {e}"}


# =============================================================
# Simple renderer for the server's JSON board (optional)
# =============================================================
def render_json_board(state):
    """
    Rudimentary visualization using only JSON information.
    Does NOT require HexBoard or Pin.
    """
    pins = state.get("pins", {})
    print("=== BOARD STATE ===")
    for colour, indices in pins.items():
        print(f"{colour}: {indices}")
    print("===================")


def parse_args():
    parser = argparse.ArgumentParser(description="Chinese Checkers network player")
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--agent",
        choices=["ppo", "random", "human"],
        default="ppo",
        help="ppo uses the trained masked policy with random fallback; random preserves a simple baseline.",
    )
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--no-random-fallback", action="store_true")
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--move-delay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def select_human_move(legal_moves):
    print("Legal moves:")
    for pin_id, moves in legal_moves.items():
        if moves:
            print(f"  pin {pin_id}: {moves}")
    while True:
        raw = input("Enter move as pin_id,to_index: ").strip()
        try:
            pin_id_raw, to_index_raw = raw.split(",", 1)
            pin_id = int(pin_id_raw)
            to_index = int(to_index_raw)
        except ValueError:
            print("Use format pin_id,to_index, for example 2,66")
            continue
        if to_index in [int(x) for x in legal_moves.get(str(pin_id), legal_moves.get(pin_id, []))]:
            return pin_id, to_index
        print("That move is not legal.")


def select_random_move(legal_moves, rng):
    movable = [(pid, moves) for pid, moves in legal_moves.items() if moves]
    if not movable:
        raise ValueError("No legal moves available")
    pid, moves = rng.choice(movable)
    return int(pid), int(rng.choice(moves))


# =============================================================
# Main client loop
# =============================================================
def main():
    args = parse_args()
    rng = random.Random(args.seed)
    selector = None
    timeoutnotice_move = -1
    print("==== Player ====")
    name = args.name or input("Enter name: ").strip()
    if not name:
        return
    if "random" in name.lower():
        args.agent = "random"

    # JOIN GAME
    r = rpc({"op": "join", "player_name": name})
    if not r.get("ok"):
        print("JOIN ERROR:", r.get("error"))
        return

    game_id = r["game_id"]
    player_id = r["player_id"]
    colour = r["colour"]

    print(f"Joined game {game_id} as {colour}")

    # Wait until game ready
    while True:
        st = rpc({"op": "get_state", "game_id": game_id})
        if st.get("state", {}).get("status") in ("READY_TO_START", "PLAYING"):
            break
        print("Waiting for players...")
        time.sleep(0.5)

    if not args.auto_start:
        input("Press ENTER to send START...")
    rpc({"op": "start", "game_id": game_id, "player_id": player_id})
    print("Sent START")

    # Wait until PLAYING
    while True:
        st = rpc({"op": "get_state", "game_id": game_id})
        if st.get("state", {}).get("status") == "PLAYING":
            break
        time.sleep(0.5)

    print("=== GAME STARTED ===\n")
    if args.agent == "ppo":
        selector = RLMoveSelector(
            checkpoint_dir=args.checkpoint_dir,
            checkpoint_path=args.checkpoint_path,
            deterministic=args.deterministic,
            allow_random_fallback=not args.no_random_fallback,
            seed=args.seed,
        )
        print(
            "Agent mode: PPO "
            f"({'checkpoint' if selector.using_trained_policy else 'random fallback'})"
        )
    else:
        print(f"Agent mode: {args.agent}")

    last_move_seen = 0

    while True:
        st = rpc({"op": "get_state", "game_id": game_id})
        if not st.get("ok"):
            print("Error:", st.get("error"))
            return

        state = st["state"]

        # Timeout messages
        if state.get("turn_timeout_notice") and timeoutnotice_move< state.get("move_count"):
            print("⚠ TIMEOUT:", state["turn_timeout_notice"])
            timeoutnotice_move =  state.get("move_count")


        # Finished?
        if state["status"] == "FINISHED":
            print("\n=== GAME FINISHED ===")
            print("FINAL SCORES:")
            for pl in state["players"]:
                sc = pl.get("score")
                if sc:
                    print(
                        f"{pl['name']} ({pl['colour']}): "
                        f"{sc['final_score']:.1f} "
                        f"[time={sc['time_score']:.1f}, "
                        f"moves({sc['moves']})={sc['move_score']:.1f}, "
                        f"pins={sc['pin_goal_score']:.1f}, "
                        f"dist={sc['distance_score']:.1f}]"
                    )
            print("======================")
            break

        # Render board from JSON-only
        

        # Show last move
        if state["move_count"] > last_move_seen:
            mv = state.get("last_move")
            if mv:
                print(
                    f"MOVE: {mv['by']} ({mv['colour']}) "
                    f"{mv['from']}→{mv['to']}  [{mv['move_ms']:.1f}ms]"
                )
            last_move_seen = state["move_count"]

        
        # If it's our turn, choose a move
        if state.get("current_turn_colour") == colour and state["status"] == "PLAYING":
            print("\nMy turn")
            '''------------PLAYING LOGIC-----------'''
            # Request legal moves for each pin from server
            legal_req = rpc({
                "op": "get_legal_moves",
                "game_id": game_id,
                "player_id": player_id
            })

            if not legal_req.get("ok"):
                print("Error requesting legal moves:", legal_req.get("error"))
                time.sleep(0.5)
                continue

            legal_moves = legal_req.get("legal_moves", {})

            # legal_moves example structure:
            # { pin_id: [to_index1, to_index2, ...], ... }

            movable = [(pid, moves) for pid, moves in legal_moves.items() if moves]
            if not movable:
                print("No legal moves available.")
                time.sleep(0.5)
                continue

            try:
                if args.agent == "ppo":
                    pid, to_index = selector.select_from_state(state, colour, legal_moves)
                elif args.agent == "human":
                    pid, to_index = select_human_move(legal_moves)
                else:
                    pid, to_index = select_random_move(legal_moves, rng)
            except Exception as exc:
                print("Could not select move:", exc)
                time.sleep(0.5)
                continue

            if args.move_delay > 0:
                print("Move delay:", args.move_delay)
                time.sleep(args.move_delay)
            '''-----------------PLAYING LOGIC----------------'''

            mv = rpc({
                "op": "move",
                "game_id": game_id,
                "player_id": player_id,
                "pin_id": pid,
                "to_index": to_index
            })
            render_json_board(state)
            if not mv.get("ok"):
                print("Move rejected:", mv.get("error"))
            else:
                if mv.get("status") == "WIN":
                    print("YOU WIN!")
                    print(mv.get("msg"))
                elif mv.get("status") == "DRAW":
                    print("DRAW")
                    print(mv.get("msg"))

        time.sleep(0.5)


if __name__ == "__main__":
    main()
