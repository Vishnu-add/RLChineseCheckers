# Final eval file generated in chat response.
import argparse
import torch

from env import ChineseCheckersEnv
from ppo_model import PPOModel


def evaluate(args):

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

    ckpt = torch.load(
        args.checkpoint,
        map_location=device
    )

    model.load_state_dict(
        ckpt["model"]
    )

    model.eval()

    wins = 0

    for game in range(args.games):

        obs = env.reset()

        done = False

        total_reward = 0

        while not done:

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

                logits, value = model(obs_t)

                logits[mask_t == 0] = -1e9

                action = torch.argmax(
                    logits,
                    dim=-1
                )

            obs, reward, done, info = (
                env.step(action.item())
            )

            total_reward += reward

        winner = info.get("winner")

        if winner == env.agent_colour:
            wins += 1

        print(
            f"Game={game} "
            f"Reward={total_reward:.2f} "
            f"Winner={winner}"
        )

    print(
        f"\nWin Rate: "
        f"{wins}/{args.games}"
    )


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/ppo_final.pt"
    )

    parser.add_argument(
        "--games",
        type=int,
        default=10
    )

    parser.add_argument(
        "--render",
        action="store_true"
    )

    return parser.parse_args()


if __name__ == "__main__":

    evaluate(parse_args())
