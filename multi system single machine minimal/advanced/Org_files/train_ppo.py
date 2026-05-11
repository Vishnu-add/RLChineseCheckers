# Run training:

# python train_ppo.py

# Resume from checkpoint:

# python train_ppo.py --resume checkpoints/ppo_update_50.pt

# Run evaluation:

# python eval.py


import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from env import ChineseCheckersEnv
from ppo_model import PPOModel

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    advantages = []
    gae = 0
    next_value = 0

    for step in reversed(range(len(rewards))):
        delta = rewards[step] + gamma * next_value * (1 - dones[step]) - values[step]
        gae = delta + gamma * lam * (1 - dones[step]) * gae

        advantages.insert(0, gae)

        next_value = values[step]

    returns = [a + v for a, v in zip(advantages, values)]

    return advantages, returns

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = ChineseCheckersEnv()

    obs_size = len(env.reset())
    action_size = env.action_size

    model = PPOModel(obs_size, action_size).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr)

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        print(f"Loaded checkpoint: {args.resume}")

    for update in range(args.updates):
        obs_buf = []
        action_buf = []
        logprob_buf = []
        reward_buf = []
        done_buf = []
        value_buf = []
        mask_buf = []

        obs = env.reset()

        ep_reward = 0

        for step in range(args.steps_per_update):
            mask = env.get_action_mask()

            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                action, logprob, entropy, value = model.act(obs_t, mask_t)

            action_int = action.item()

            next_obs, reward, done, info = env.step(action_int)

            obs_buf.append(obs)
            action_buf.append(action_int)
            logprob_buf.append(logprob.item())
            reward_buf.append(reward)
            done_buf.append(done)
            value_buf.append(value.item())
            mask_buf.append(mask)

            obs = next_obs

            ep_reward += reward

            if done:
                print(
                    f"[UPDATE {update}] "
                    f"Episode finished | "
                    f"Reward={ep_reward:.2f} | "
                    f"AvgReward={np.mean(reward_buf):.3f} | "
                    f"MaxReward={np.max(reward_buf):.3f} | "
                )

                obs = env.reset()
                ep_reward = 0

        advantages, returns = compute_gae(
            reward_buf,
            value_buf,
            done_buf
        )

        obs_tensor = torch.tensor(np.array(obs_buf), dtype=torch.float32, device=device)
        actions_tensor = torch.tensor(action_buf, dtype=torch.long, device=device)
        old_logprobs_tensor = torch.tensor(logprob_buf, dtype=torch.float32, device=device)
        returns_tensor = torch.tensor(returns, dtype=torch.float32, device=device)
        advantages_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)
        masks_tensor = torch.tensor(np.array(mask_buf), dtype=torch.float32, device=device)

        advantages_tensor = (
            (advantages_tensor - advantages_tensor.mean()) /
            (advantages_tensor.std() + 1e-8)
        )

        for epoch in range(args.ppo_epochs):
            logprobs, entropy, values = model.evaluate(
                obs_tensor,
                actions_tensor,
                masks_tensor
            )

            ratios = torch.exp(logprobs - old_logprobs_tensor)

            surr1 = ratios * advantages_tensor
            surr2 = torch.clamp(
                ratios,
                1 - args.clip,
                1 + args.clip
            ) * advantages_tensor

            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = F.mse_loss(values, returns_tensor)

            entropy_loss = -entropy.mean()

            loss = (
                actor_loss +
                0.5 * critic_loss +
                0.01 * entropy_loss
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)

            optimizer.step()

        print(
            f"Update={update} "
            f"Loss={loss.item():.4f} "
            f"Actor={actor_loss.item():.4f} "
            f"Critic={critic_loss.item():.4f}"
        )

        if update % args.save_interval == 0:
            path = os.path.join(
                CHECKPOINT_DIR,
                f"ppo_update_{update}.pt"
            )

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "update": update
            }, path)

            print(f"Checkpoint saved: {path}")

    final_path = os.path.join(CHECKPOINT_DIR, "ppo_final.pt")

    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, final_path)

    print(f"Final model saved: {final_path}")

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--updates", type=int, default=200)
    parser.add_argument("--steps_per_update", type=int, default=4096)
    parser.add_argument("--ppo_epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default="")

    return parser.parse_args()

if __name__ == "__main__":
    train(parse_args())
