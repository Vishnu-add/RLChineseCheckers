from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch import nn

from env import ChineseCheckersEnv
from ppo_model import ActorCritic


@dataclass
class TrajectoryBatch:
    observations: List[np.ndarray]
    actions: List[int]
    logprobs: List[float]
    rewards: List[float]
    dones: List[bool]
    values: List[float]
    masks: List[np.ndarray]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95):
    advantages = np.zeros(len(rewards), dtype=np.float32)
    last_adv = 0.0
    next_value = 0.0

    for t in reversed(range(len(rewards))):
        non_terminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        last_adv = delta + gamma * gae_lambda * non_terminal * last_adv
        advantages[t] = last_adv
        next_value = values[t]

    returns = advantages + np.asarray(values, dtype=np.float32)
    return advantages, returns


def collect_trajectories(env, model, device, batch_steps: int):
    data = TrajectoryBatch([], [], [], [], [], [], [])
    total_steps = 0

    # Collect complete episodes only. This avoids bootstrapping errors when a
    # rollout batch ends in the middle of an episode.
    while total_steps < batch_steps:
        obs, mask = env.reset()
        done = False

        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)

            with torch.no_grad():
                action, logprob, entropy, value, _ = model.policy(obs_t, mask_t, deterministic=False)

            action_int = int(action.item())
            next_obs, reward, done, info = env.step(action_int)
            print(
                f"Step={len(data.observations)} "
                f"Action={action_int} "
                f"Reward={reward:.3f} "
                f"Done={done}"
            )
            next_mask = info.get("action_mask", env.legal_action_mask())

            data.observations.append(obs.copy())
            data.actions.append(action_int)
            data.logprobs.append(float(logprob.item()))
            data.rewards.append(float(reward))
            data.dones.append(bool(done))
            data.values.append(float(value.item()))
            data.masks.append(mask.copy())

            obs = next_obs
            mask = next_mask
            total_steps += 1

            if done:
                print(
                    f"Episode finished | "
                    f"Winner={info.get('winner')} | "
                    f"Episode Reward={reward:.2f}"
                )
                break

    return data


def train(args):
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    env = ChineseCheckersEnv(
        agent_colour=args.agent_colour,
        max_steps=args.max_steps,
        invalid_action_penalty=args.invalid_action_penalty,
        step_penalty=args.step_penalty,
        seed=args.seed,
    )

    model = ActorCritic(env.obs_dim, env.action_dim, hidden_sizes=(args.hidden1, args.hidden2)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)
    save_path = os.path.join(args.save_dir, args.save_name)

    for update in range(1, args.updates + 1):
        print(f"\n========== UPDATE {update} ==========")
        batch = collect_trajectories(env, model, device, args.batch_steps)

        adv_list = []
        ret_list = []

        # Compute GAE episode-by-episode.
        start = 0
        n = len(batch.rewards)
        while start < n:
            end = start
            while end < n and not batch.dones[end]:
                end += 1
            if end < n:
                end += 1  # include terminal step

            rewards = batch.rewards[start:end]
            values = batch.values[start:end]
            dones = batch.dones[start:end]
            adv, ret = compute_gae(rewards, values, dones, gamma=args.gamma, gae_lambda=args.gae_lambda)
            adv_list.extend(adv.tolist())
            ret_list.extend(ret.tolist())
            start = end

        obs_t = torch.tensor(np.asarray(batch.observations), dtype=torch.float32, device=device)
        actions_t = torch.tensor(batch.actions, dtype=torch.long, device=device)
        old_logprobs_t = torch.tensor(batch.logprobs, dtype=torch.float32, device=device)
        adv_t = torch.tensor(np.asarray(adv_list), dtype=torch.float32, device=device)
        returns_t = torch.tensor(np.asarray(ret_list), dtype=torch.float32, device=device)
        masks_t = torch.tensor(np.asarray(batch.masks), dtype=torch.float32, device=device)

        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0

        idxs = np.arange(len(batch.actions))
        for _ in range(args.ppo_epochs):
            np.random.shuffle(idxs)
            for start_idx in range(0, len(idxs), args.minibatch_size):
                mb_idx = idxs[start_idx:start_idx + args.minibatch_size]
                mb_idx_t = torch.tensor(mb_idx, dtype=torch.long, device=device)

                new_logprob, entropy, value = model.evaluate_actions(
                    obs_t[mb_idx_t],
                    actions_t[mb_idx_t],
                    masks_t[mb_idx_t],
                )

                ratio = torch.exp(new_logprob - old_logprobs_t[mb_idx_t])
                surr1 = ratio * adv_t[mb_idx_t]
                surr2 = torch.clamp(ratio, 1.0 - args.clip_range, 1.0 + args.clip_range) * adv_t[mb_idx_t]
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = nn.functional.mse_loss(value, returns_t[mb_idx_t])
                entropy_bonus = entropy.mean()

                loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy_bonus

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

                total_policy_loss += float(policy_loss.item())
                total_value_loss += float(value_loss.item())
                total_entropy += float(entropy_bonus.item())

        if update % args.log_every == 0:
            avg_reward = float(np.mean(batch.rewards))
            print(
                f"update={update:04d} "
                f"avg_reward={avg_reward:.3f} "
                f"policy_loss={total_policy_loss:.3f} "
                f"value_loss={total_value_loss:.3f} "
                f"entropy={total_entropy:.3f}"
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "obs_dim": env.obs_dim,
                    "action_dim": env.action_dim,
                    "agent_colour": args.agent_colour,
                },
                save_path,
            )
            print(f"saved -> {save_path}")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "obs_dim": env.obs_dim,
            "action_dim": env.action_dim,
            "agent_colour": args.agent_colour,
        },
        save_path,
    )
    print(f"final saved -> {save_path}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--agent-colour", type=str, default="red")
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--invalid-action-penalty", type=float, default=-5.0)
    p.add_argument("--step-penalty", type=float, default=-0.01)

    p.add_argument("--updates", type=int, default=500)
    p.add_argument("--batch-steps", type=int, default=4096)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=256)

    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-range", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=3e-4)

    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)

    p.add_argument("--hidden1", type=int, default=512)
    p.add_argument("--hidden2", type=int, default=256)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")

    p.add_argument("--save-dir", type=str, default="checkpoints")
    p.add_argument("--save-name", type=str, default="ppo_chinese_checkers.pt")
    p.add_argument("--log-every", type=int, default=10)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
