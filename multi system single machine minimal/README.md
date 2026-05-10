game.py :: server side

player.py :: client side


# game.py

Run game.py in terminal 1
Options are Create/Status/Quit

Typing Create + Enter - creates new game
Typing Status + Enter - shows status of games in current session

----
Relevant constants:
```
TURN_TIMEOUT_SEC = 10 
GAME_TIME_LIMIT_SEC = 1 * 60
```

TURN_TIMEOUT_SEC :: turn moves on to the next player if no move recieved within TURN_TIMEOUT_SEC seconds. This is currently set arbitrarily, may change for final version.

GAME_TIME_LIMIT_SEC :: Total allowed game time. This is currently set arbitrarily, may change for final version.

** Please let me know your average time taken per move and average total time to finish a game. Once I recieve responses from atleast 5 different teams, I will base the final values of these parameters accordingly. **


# player.py

Run player.py in terminal 2/3/4...
Once you create required number of players, press Enter in each terminal to start playing.

Current player logic requests legal moves from the server and selects from those moves only.
By default `player.py` uses the masked PPO policy if a checkpoint exists, and otherwise falls back to random legal moves.
Use `--agent random` for the old baseline, or `--agent human` for manual network play.

[You'll need to replace the code inside 'PLAYING LOGIC' to your logic.]

# PPO / RL commands

Train or resume PPO locally in this folder:
```
python rl/train_ppo.py --total-timesteps 20000
```

By default the PPO trainer now samples all valid opposite-pair player combinations:
- 2 players: each opposite pair
- 4 players: every two-pair combination
- 6 players: all three pairs

To force one setup only:
```
python rl/train_ppo.py --single-colour-scenario --colours red,blue
```

To visualize self-play while training:
```
python rl/train_ppo.py --visualize --visualize-every 10
```

For lower memory use, reduce rollout/minibatch size:
```
python rl/train_ppo.py --rollout-steps 256 --minibatch-size 128
```

Run a PPO-controlled network player:
```
python player.py --agent ppo --name Bot --auto-start
```

Run a human-controlled network player:
```
python player.py --agent human --name Human
```

# Live GUI visualization

Start the server and create a game, then run the visualizer in another terminal:
```
python visualizer.py
```

The visualizer polls the server and follows the first active game automatically.
To watch a specific game:
```
python visualizer.py --game-id YOUR_GAME_ID
```

