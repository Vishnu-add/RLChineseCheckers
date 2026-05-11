from __future__ import annotations

import argparse
import os
import random
from typing import Dict

import numpy as np
import torch

from env import ChineseCheckersEnv
from ppo_model import ActorCritic


def load_model(path: str, device: torch.device):
    ckpt = torch.load(path, map_location=device)
    model = ActorCritic(ckpt["obs_dim"], ckpt["action_dim"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def evaluate(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model, ckpt = load_model(args.model_path, device)

    env = ChineseCheckersEnv(
        agent_colour=ckpt.get("agent_colour", args.agent_colour),
        max_steps=args.max_steps,
        seed=args.seed,
    )

    wins = 0
    losses = 0
    draws = 0
    rewards = []

    for ep in range(args.episodes):
        obs, mask = env.reset(seed=args.seed + ep if args.seed is not None else None)
        done = False
        total_reward = 0.0

        if args.render:
            print(f"\n=== Episode {ep + 1} ===")
            env.render_ascii()

        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                action, _, _, _, _ = model.policy(obs_t, mask_t, deterministic=True)

            obs, reward, done, info = env.step(int(action.item()))
            mask = info.get("action_mask", env.legal_action_mask())
            total_reward += reward

            if args.render:
                print("reward:", round(reward, 3), "status:", info.get("status"))
                env.render_ascii()

        rewards.append(total_reward)
        status = info.get("status")
        if status == "WIN":
            wins += 1
        elif status == "LOSS":
            losses += 1
        else:
            draws += 1

        print(f"episode={ep + 1} total_reward={total_reward:.2f} status={status}")

    print("\n=== Evaluation Summary ===")
    print(f"Wins   : {wins}/{args.episodes}")
    print(f"Losses : {losses}/{args.episodes}")
    print(f"Draws  : {draws}/{args.episodes}")
    print(f"Avg reward: {float(np.mean(rewards)):.3f}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", type=str, default=os.path.join("checkpoints", "ppo_chinese_checkers.pt"))
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--agent-colour", type=str, default="red")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--render", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
