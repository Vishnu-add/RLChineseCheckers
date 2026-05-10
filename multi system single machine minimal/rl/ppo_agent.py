"""PyTorch PPO implementation with invalid-action masking."""

from __future__ import annotations

import os
import gc
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    learning_rate: float = 1e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 128
    hidden_sizes: Sequence[int] = (512, 512)


class ActorCritic(nn.Module):
    """Shared encoder with policy and value heads."""

    def __init__(self, observation_dim: int, action_dim: int, hidden_sizes: Sequence[int]):
        super().__init__()
        layers = []
        last_dim = observation_dim
        for hidden_dim in hidden_sizes:
            layers.extend([nn.Linear(last_dim, hidden_dim), nn.Tanh()])
            last_dim = hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.policy_head = nn.Linear(last_dim, action_dim)
        self.value_head = nn.Linear(last_dim, 1)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
                nn.init.constant_(module.bias, 0.0)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)

    def forward(self, obs: torch.Tensor):
        features = self.encoder(obs)
        return self.policy_head(features), self.value_head(features).squeeze(-1)


def masked_categorical(logits: torch.Tensor, action_mask: torch.Tensor) -> Categorical:
    """Create a categorical distribution that assigns zero mass to illegal actions."""
    mask = action_mask.bool().clone()
    if mask.dim() == 1:
        mask = mask.unsqueeze(0)
    empty_rows = ~mask.any(dim=-1)
    if empty_rows.any():
        mask[empty_rows] = True
    masked_logits = logits.masked_fill(~mask, -1e9)
    return Categorical(logits=masked_logits)


class PPOAgent:
    """PPO agent with checkpointing and masked action selection."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: Optional[PPOConfig] = None,
        checkpoint_dir: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.observation_dim = int(observation_dim)
        self.action_dim = int(action_dim)
        self.config = config or PPOConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = ActorCritic(
            self.observation_dim,
            self.action_dim,
            self.config.hidden_sizes,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.checkpoint_dir = checkpoint_dir

    def act(self, obs, action_mask, deterministic: bool = False):
        """Return (action, log_probability, value) for one observation."""
        self.model.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        mask_t = torch.as_tensor(action_mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits, value = self.model(obs_t)
            dist = masked_categorical(logits, mask_t)
            if deterministic:
                masked_logits = logits.masked_fill(~mask_t, -1e9)
                action = torch.argmax(masked_logits, dim=-1)
            else:
                action = dist.sample()
            log_prob = dist.log_prob(action)
        return int(action.item()), float(log_prob.item()), float(value.item())

    def value(self, obs) -> float:
        """Estimate the scalar value of one observation."""
        self.model.eval()
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            _, value = self.model(obs_t)
        return float(value.item())

    def evaluate_actions(self, obs, actions, action_masks):
        logits, values = self.model(obs)
        dist = masked_categorical(logits, action_masks)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, values

    def update(self, batch: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Run PPO minibatch optimization and return aggregate metrics."""
        self.model.train()
        obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        old_log_probs = torch.as_tensor(batch["log_probs"], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch["returns"], dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(batch["advantages"], dtype=torch.float32, device=self.device)
        masks = torch.as_tensor(batch["masks"], dtype=torch.bool, device=self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        batch_size = obs.shape[0]
        minibatch_size = min(self.config.minibatch_size, batch_size)

        metrics = {
            "loss": 0.0,
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "approx_kl": 0.0,
            "clip_fraction": 0.0,
        }
        updates = 0

        for _ in range(self.config.update_epochs):
            permutation = torch.randperm(batch_size, device=self.device)
            for start in range(0, batch_size, minibatch_size):
                idx = permutation[start : start + minibatch_size]
                new_log_probs, entropy, values = self.evaluate_actions(
                    obs[idx],
                    actions[idx],
                    masks[idx],
                )
                log_ratio = new_log_probs - old_log_probs[idx]
                ratio = log_ratio.exp()

                pg_loss_1 = -advantages[idx] * ratio
                pg_loss_2 = -advantages[idx] * torch.clamp(
                    ratio,
                    1.0 - self.config.clip_coef,
                    1.0 + self.config.clip_coef,
                )
                policy_loss = torch.max(pg_loss_1, pg_loss_2).mean()
                value_loss = 0.5 * (returns[idx] - values).pow(2).mean()
                entropy_loss = entropy.mean()
                loss = policy_loss + self.config.vf_coef * value_loss - self.config.ent_coef * entropy_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > self.config.clip_coef).float().mean()

                metrics["loss"] += float(loss.item())
                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy_loss.item())
                metrics["approx_kl"] += float(approx_kl.item())
                metrics["clip_fraction"] += float(clip_fraction.item())
                updates += 1

        averaged = {key: value / max(updates, 1) for key, value in metrics.items()}
        del obs, actions, old_log_probs, returns, advantages, masks
        self.cleanup_memory()
        return averaged

    def cleanup_memory(self):
        """Release cached accelerator memory after rollout/update cycles."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def latest_path(self) -> str:
        if not self.checkpoint_dir:
            raise ValueError("checkpoint_dir was not configured")
        return os.path.join(self.checkpoint_dir, "ppo_latest.pt")

    def best_path(self) -> str:
        if not self.checkpoint_dir:
            raise ValueError("checkpoint_dir was not configured")
        return os.path.join(self.checkpoint_dir, "best_model.pt")

    def save(
        self,
        path: Optional[str] = None,
        *,
        total_steps: int = 0,
        update: int = 0,
        best_metric: Optional[float] = None,
        extra: Optional[Dict] = None,
    ) -> str:
        """Save model and optimizer state for resumable training."""
        path = path or self.latest_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "config": asdict(self.config),
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "total_steps": int(total_steps),
            "update": int(update),
            "best_metric": best_metric,
            "extra": extra or {},
        }
        tmp_path = f"{path}.tmp"
        torch.save(payload, tmp_path)
        os.replace(tmp_path, path)
        return path

    def load(self, path: Optional[str] = None) -> Optional[Dict]:
        """Load a checkpoint if one exists; return its metadata or None."""
        if path is None:
            if not self.checkpoint_dir:
                return None
            latest = self.latest_path()
            best = self.best_path()
            if os.path.exists(latest):
                path = latest
            elif os.path.exists(best):
                path = best
            else:
                return None
        if not os.path.exists(path):
            return None

        checkpoint = torch.load(path, map_location=self.device)
        if checkpoint.get("observation_dim") != self.observation_dim:
            raise ValueError("Checkpoint observation_dim does not match this environment")
        if checkpoint.get("action_dim") != self.action_dim:
            raise ValueError("Checkpoint action_dim does not match this environment")
        self.model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        return checkpoint
