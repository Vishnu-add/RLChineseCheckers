"""Live Tkinter spectator for a multi-system Chinese Checkers game."""

import argparse
import json
import socket
import tkinter as tk
from typing import Any, Dict, Optional

from checkers_board import HexBoard
from checkers_gui import BoardGUI
from checkers_pins import Pin


HOST = "127.0.0.1"
PORT = 50555


def rpc(payload: Dict[str, Any], host: str, port: int) -> Dict[str, Any]:
    """Send one JSON RPC request to the game server."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(3.0)
    try:
        sock.connect((host, port))
        sock.sendall(json.dumps(payload).encode("utf-8"))
        data = sock.recv(1_000_000)
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        sock.close()

    if not data:
        return {"ok": False, "error": "no-response"}
    try:
        return json.loads(data.decode("utf-8"))
    except Exception as exc:
        return {"ok": False, "error": f"bad-json: {exc}"}


def build_pins_from_state(board: HexBoard, state: Dict[str, Any]):
    """Create Pin objects from the server's public JSON state."""
    for cell in board.cells:
        cell.occupied = False

    pins = []
    for colour, positions in state.get("pins", {}).items():
        for pin_id, position in enumerate(positions):
            try:
                idx = int(position)
            except (TypeError, ValueError):
                continue
            if 0 <= idx < len(board.cells):
                pins.append(Pin(board, idx, id=pin_id, color=colour))
    return pins


class GameVisualizer:
    """Polls the server and refreshes the existing board GUI."""

    def __init__(
        self,
        host: str = HOST,
        port: int = PORT,
        game_id: Optional[str] = None,
        poll_ms: int = 500,
    ):
        self.host = host
        self.port = port
        self.game_id = game_id
        self.poll_ms = max(100, int(poll_ms))

        self.board = HexBoard()
        self.gui = BoardGUI(self.board, [])
        self.status_var = tk.StringVar(value="Waiting for game state...")
        self.status_label = tk.Label(
            self.gui.root,
            textvariable=self.status_var,
            anchor="w",
            padx=8,
            pady=4,
            bg="white",
        )
        self.status_label.pack(side="bottom", fill="x")
        self.gui.root.title("Chinese Checkers Visualizer")

    def _select_game_id(self) -> Optional[str]:
        if self.game_id:
            return self.game_id
        response = rpc({"op": "status"}, self.host, self.port)
        if not response.get("ok"):
            self.status_var.set(f"Server unavailable: {response.get('error')}")
            return None

        games = response.get("games", [])
        if not games:
            self.status_var.set("No games found. Create a game in game.py first.")
            return None

        preferred = ("PLAYING", "READY_TO_START", "waiting for other player", "AVAILABLE")
        for status in preferred:
            for game in games:
                if game.get("status") == status:
                    self.game_id = game.get("game_id")
                    return self.game_id
        self.game_id = games[0].get("game_id")
        return self.game_id

    def _format_status(self, state: Dict[str, Any]) -> str:
        players = ", ".join(
            f"{player.get('name')} ({player.get('colour')})"
            for player in state.get("players", [])
        )
        last_move = state.get("last_move") or {}
        last_move_text = ""
        if last_move:
            last_move_text = (
                f" | Last: {last_move.get('by')} "
                f"{last_move.get('from')}->{last_move.get('to')}"
            )
        return (
            f"Game {state.get('game_id')} | {state.get('status')} | "
            f"Turn: {state.get('current_turn_colour')} | "
            f"Move: {state.get('move_count')} | Players: {players}{last_move_text}"
        )

    def poll_once(self):
        game_id = self._select_game_id()
        if not game_id:
            return

        response = rpc({"op": "get_state", "game_id": game_id}, self.host, self.port)
        if not response.get("ok"):
            self.status_var.set(f"Could not load game {game_id}: {response.get('error')}")
            return

        state = response.get("state", {})
        pins = build_pins_from_state(self.board, state)
        self.gui.refresh(pins)
        status = self._format_status(state)
        self.status_var.set(status)
        self.gui.root.title(
            f"Chinese Checkers - {state.get('status')} - move {state.get('move_count')}"
        )

    def start(self):
        def tick():
            self.poll_once()
            self.gui.root.after(self.poll_ms, tick)

        tick()
        self.gui.run()


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize a running multi-system game.")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--game-id", default=None)
    parser.add_argument("--poll-ms", type=int, default=500)
    return parser.parse_args()


def main():
    args = parse_args()
    GameVisualizer(
        host=args.host,
        port=args.port,
        game_id=args.game_id,
        poll_ms=args.poll_ms,
    ).start()


if __name__ == "__main__":
    main()

