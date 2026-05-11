from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.distributions import Categorical


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes=(512, 256)):
        super().__init__()
        h1, h2 = hidden_sizes

        self.shared = nn.Sequential(
            nn.Linear(obs_dim, h1),
            nn.Tanh(),
            nn.Linear(h1, h2),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(h2, action_dim)
        self.value_head = nn.Linear(h2, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        x = self.shared(obs)
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value

    @staticmethod
    def _apply_mask(logits: torch.Tensor, action_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if action_mask is None:
            return logits
        if action_mask.dim() == 1:
            action_mask = action_mask.unsqueeze(0)
        # Invalid actions get a very large negative logit.
        return logits.masked_fill(action_mask <= 0, -1e9)

    def policy(
        self,
        obs: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ):
        logits, value = self.forward(obs)
        logits = self._apply_mask(logits, action_mask)
        dist = Categorical(logits=logits)

        if deterministic:
            action = torch.argmax(dist.probs, dim=-1)
        else:
            action = dist.sample()

        logprob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, logprob, entropy, value, dist

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        actions: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ):
        logits, value = self.forward(obs)
        logits = self._apply_mask(logits, action_mask)
        dist = Categorical(logits=logits)

        logprob = dist.log_prob(actions)
        entropy = dist.entropy()
        return logprob, entropy, value
