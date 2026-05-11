# Final PPO model file generated in chat response.
import torch
import torch.nn as nn
from torch.distributions import Categorical


class PPOModel(nn.Module):

    def __init__(self, obs_size, action_size):

        super().__init__()

        self.encoder = nn.Sequential(

            nn.Linear(obs_size, 1024),
            nn.ReLU(),
            nn.LayerNorm(1024),

            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.LayerNorm(512),

            nn.Linear(512, 256),
            nn.ReLU(),
        )

        self.policy = nn.Sequential(

            nn.Linear(256, 256),
            nn.ReLU(),

            nn.Linear(256, action_size)
        )

        self.value = nn.Sequential(

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 1)
        )

    def forward(self, x):

        h = self.encoder(x)

        logits = self.policy(h)

        value = self.value(h)

        return logits, value

    def act(self, obs, action_mask):

        logits, value = self.forward(obs)

        logits[action_mask == 0] = -1e9

        dist = Categorical(logits=logits)

        action = dist.sample()

        logprob = dist.log_prob(action)

        entropy = dist.entropy()

        return action, logprob, entropy, value

    def evaluate(self, obs, actions, action_masks):

        logits, value = self.forward(obs)

        logits[action_masks == 0] = -1e9

        dist = Categorical(logits=logits)

        logprobs = dist.log_prob(actions)

        entropy = dist.entropy()

        return logprobs, entropy, value.squeeze(-1)
