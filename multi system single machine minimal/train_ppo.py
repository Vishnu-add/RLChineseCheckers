# Final training file generated in chat response.
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F

from torch.optim import Adam

from env import ChineseCheckersEnv
from ppo_model import PPOModel
import gc

CHECKPOINT_DIR = "checkpoints"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)


def compute_gae(
    rewards,
    values,
    dones,
    gamma=0.99,
    lam=0.95
):

    advantages = []

    gae = 0

    next_value = 0

    for step in reversed(range(len(rewards))):

        delta = (
            rewards[step]
            + gamma * next_value * (1 - dones[step])
            - values[step]
        )

        gae = (
            delta
            + gamma * lam * (1 - dones[step]) * gae
        )

        advantages.insert(0, gae)

        next_value = values[step]

    returns = [
        a + v for a, v in zip(advantages, values)
    ]

    return advantages, returns


def train(args):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    env = ChineseCheckersEnv(
        render=args.render
    )

    obs_size = len(env.reset())

    action_size = env.action_size

    model = PPOModel(
        obs_size,
        action_size
    ).to(device)

    optimizer = Adam(
        model.parameters(),
        lr=args.lr
    )

    start_update = 0

    if args.resume:

        ckpt = torch.load(
            args.resume,
            map_location=device
        )

        model.load_state_dict(
            ckpt["model"]
        )

        optimizer.load_state_dict(
            ckpt["optimizer"]
        )

        start_update = ckpt["update"]

        print(f"Loaded: {args.resume}")

    for update in range(
        start_update,
        args.updates
    ):

        obs_buf = []
        action_buf = []
        reward_buf = []
        done_buf = []
        value_buf = []
        logprob_buf = []
        mask_buf = []

        obs = env.reset()

        ep_reward = 0

        for step in range(args.steps_per_update):
            print(f"Update {update+1}/{args.updates} - Step {step+1}/{args.steps_per_update}", end="\r")
            mask = env.get_action_mask()

            obs_t = torch.tensor(
                obs,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            mask_t = torch.tensor(
                mask,
                dtype=torch.float32,
                device=device
            ).unsqueeze(0)

            with torch.no_grad():

                action, logprob, entropy, value = (
                    model.act(obs_t, mask_t)
                )

            action_int = action.item()

            next_obs, reward, done, info = (
                env.step(action_int)
            )

            obs_buf.append(obs)
            action_buf.append(action_int)
            reward = np.clip(reward, -20, 20)
            reward_buf.append(reward)
            done_buf.append(done)
            value_buf.append(value.item())
            logprob_buf.append(logprob.item())
            mask_buf.append(mask)

            obs = next_obs

            ep_reward += reward

            if done:

                print(
                    f"[UPDATE {update}] "
                    f"Reward={ep_reward:.2f}"
                )

                obs = env.reset()

                ep_reward = 0

        advantages, returns = compute_gae(
            reward_buf,
            value_buf,
            done_buf
        )

        obs_tensor = torch.tensor(
            np.array(obs_buf),
            dtype=torch.float32,
            device=device
        )

        action_tensor = torch.tensor(
            action_buf,
            dtype=torch.long,
            device=device
        )

        old_logprob_tensor = torch.tensor(
            logprob_buf,
            dtype=torch.float32,
            device=device
        )

        advantage_tensor = torch.tensor(
            advantages,
            dtype=torch.float32,
            device=device
        )

        return_tensor = torch.tensor(
            returns,
            dtype=torch.float32,
            device=device
        )

        mask_tensor = torch.tensor(
            np.array(mask_buf),
            dtype=torch.float32,
            device=device
        )

        advantage_tensor = (
            (advantage_tensor - advantage_tensor.mean())
            / (advantage_tensor.std() + 1e-8)
        )

        for epoch in range(args.ppo_epochs):
            print(f"Epoch {epoch+1}/{args.ppo_epochs}")
            logprobs, entropy, values = (
                model.evaluate(
                    obs_tensor,
                    action_tensor,
                    mask_tensor
                )
            )

            ratios = torch.exp(
                logprobs - old_logprob_tensor
            )

            surr1 = ratios * advantage_tensor

            surr2 = torch.clamp(
                ratios,
                1 - args.clip,
                1 + args.clip
            ) * advantage_tensor

            actor_loss = (
                -torch.min(surr1, surr2).mean()
            )

            critic_loss = F.mse_loss(
                values,
                return_tensor
            )

            entropy_loss = -entropy.mean()

            loss = (
                actor_loss
                + 0.5 * critic_loss
                + 0.03 * entropy_loss
                # + 0.01 * entropy_loss
            )

            optimizer.zero_grad()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                0.5
            )

            optimizer.step()

        print(
            f"Update={update} "
            f"Loss={loss.item():.4f} "
            f"Actor={actor_loss.item():.4f} "
            f"Critic={critic_loss.item():.4f}"
        )
        # =========================
        # MEMORY CLEANUP
        # =========================

        del logprobs
        del entropy
        del values
        del ratios
        del surr1
        del surr2
        del actor_loss
        del critic_loss
        del entropy_loss
        del loss

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if update % args.save_interval == 0:

            path = os.path.join(
                CHECKPOINT_DIR,
                f"ppo_update_{update}.pt"
            )

            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "update": update,
                },
                path
            )

            print(f"Saved checkpoint: {path}")
            # =================================
            # CLEAR ROLLOUT MEMORY
            # =================================

            del obs_buf
            del action_buf
            del reward_buf
            del done_buf
            del value_buf
            del logprob_buf
            del mask_buf

            del obs_tensor
            del action_tensor
            del old_logprob_tensor
            del advantage_tensor
            del return_tensor
            del mask_tensor

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    final_path = os.path.join(
        CHECKPOINT_DIR,
        "ppo_final.pt"
    )

    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update": args.updates,
        },
        final_path
    )

    print(f"Saved final model: {final_path}")


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--updates",
        type=int,
        default=300
    )

    parser.add_argument(
        "--steps_per_update",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--ppo_epochs",
        type=int,
        default=4
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4
    )

    parser.add_argument(
        "--clip",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--save_interval",
        type=int,
        default=10
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=""
    )

    parser.add_argument(
        "--render",
        action="store_true"
    )

    return parser.parse_args()


if __name__ == "__main__":

    train(parse_args())
