"""AlphaZero-style policy/value agent for Chinese Checkers."""

from __future__ import annotations

import os
import gc
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .action_space import ChineseCheckersActionSpace
from .ppo_agent import PPOAgent, PPOConfig


@dataclass
class AZConfig:
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    gamma: float = 0.99
    c_puct: float = 1.2
    num_simulations: int = 32
    batch_size: int = 128
    epochs: int = 2
    hidden_sizes: Sequence[int] = (256, 256)
    entropy_coef: float = 0.01
    value_loss_coef: float = 1.0
    max_grad_norm: float = 0.5
    device: Optional[str] = None


class AZAgent:
    """Shared-policy policy/value learner with AlphaZero-style search."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: Optional[AZConfig] = None,
        checkpoint_dir: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.config = config or AZConfig()
        self.device = torch.device(device or self.config.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        base_config = PPOConfig(
            learning_rate=self.config.learning_rate,
            gamma=self.config.gamma,
            gae_lambda=0.95,
            clip_coef=0.2,
            ent_coef=self.config.entropy_coef,
            vf_coef=self.config.value_loss_coef,
            max_grad_norm=self.config.max_grad_norm,
            update_epochs=self.config.epochs,
            minibatch_size=self.config.batch_size,
            hidden_sizes=self.config.hidden_sizes,
        )
        self.agent = PPOAgent(observation_dim, action_dim, config=base_config, checkpoint_dir=checkpoint_dir, device=self.device)
        self.action_dim = action_dim
        self.observation_dim = observation_dim
        self.action_space = ChineseCheckersActionSpace(action_dim // 10 if action_dim % 10 == 0 else action_dim)
        self.checkpoint_dir = checkpoint_dir

        self.agent.optimizer = torch.optim.Adam(
            self.agent.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

    def policy_value(self, obs: np.ndarray, legal_mask: np.ndarray) -> tuple[np.ndarray, float]:
        self.agent.model.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(legal_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.agent.model(obs_t)
            masked_logits = logits.masked_fill(~mask_t, -1e9)
            probs = F.softmax(masked_logits, dim=-1)
        return probs.squeeze(0).cpu().numpy(), float(value.squeeze(0).item())

    def save(self, path: Optional[str] = None, *, total_steps: int = 0, update: int = 0, best_metric: Optional[float] = None, extra: Optional[Dict] = None) -> str:
        return self.agent.save(path, total_steps=total_steps, update=update, best_metric=best_metric, extra=extra)

    def latest_path(self) -> str:
        return self.agent.latest_path()

    def load(self, path: Optional[str] = None) -> Optional[Dict]:
        return self.agent.load(path)

    def train_step(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        self.agent.model.train()
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        mask = torch.as_tensor(batch["masks"], dtype=torch.bool, device=self.device)
        target_pi = torch.as_tensor(batch["target_pi"], dtype=torch.float32, device=self.device)
        target_values = torch.as_tensor(batch["target_values"], dtype=torch.float32, device=self.device)

        logits, values = self.agent.model(obs)
        masked_logits = logits.masked_fill(~mask, -1e9)
        log_probs = F.log_softmax(masked_logits, dim=-1)
        policy_loss = -torch.sum(target_pi * log_probs, dim=-1).mean()

        value_loss = F.mse_loss(values.squeeze(-1), target_values)
        policy = torch.softmax(masked_logits, dim=-1)
        entropy = -(policy * log_probs).sum(dim=-1).mean()

        loss = policy_loss + self.config.value_loss_coef * value_loss - self.config.entropy_coef * entropy

        self.agent.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.agent.model.parameters(), self.config.max_grad_norm)
        self.agent.optimizer.step()

        metrics = {
            "loss": float(loss.item()),
            "policy_loss": float(policy_loss.item()),
            "value_loss": float(value_loss.item()),
            "entropy": float(entropy.item()),
        }
        self.agent.cleanup_memory()
        return metrics
