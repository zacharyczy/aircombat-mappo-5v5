"""Shared-actor MAPPO with a centralized, single-team critic.

Adapted from chasing_rl's MAPPO, GAE and actor-critic implementation,
originally derived from onpolicy. Copyright (c) 2021 MAPPO contributors.
MIT License; see third_party/MAPPO_LICENSE.
"""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


ACTION_SIZES = (13, 9, 2, 2)


def mlp(input_dim, output_dim, output_gain):
    layers = []
    for in_dim in (input_dim, 64):
        linear = nn.Linear(in_dim, 64)
        nn.init.orthogonal_(linear.weight, np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers.extend([linear, nn.Tanh()])
    output = nn.Linear(64, output_dim)
    nn.init.orthogonal_(output.weight, output_gain)
    nn.init.zeros_(output.bias)
    return nn.Sequential(*layers, output)


def gae(rewards, values, done, gamma=0.99, lam=0.95):
    """Compute team advantages and returns, resetting at episode boundaries."""
    if values.shape != (len(rewards) + 1,) or done.shape != rewards.shape:
        raise ValueError("inconsistent rollout shapes")
    advantages = np.zeros_like(rewards, dtype=np.float32)
    carry = 0.0
    for step in reversed(range(len(rewards))):
        mask = 1.0 - float(done[step])
        delta = rewards[step] + gamma * values[step + 1] * mask - values[step]
        carry = delta + gamma * lam * mask * carry
        advantages[step] = carry
    return advantages, advantages + values[:-1]


class MAPPO:
    def __init__(self, obs_dim, state_dim):
        self.actor = mlp(obs_dim, sum(ACTION_SIZES), 0.01)
        self.critic = mlp(state_dim, 1, 1.0)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4, eps=1e-5)
        self.clip_ratio = 0.2
        self.ppo_epochs = 5
        self.entropy_coef = 0.01
        self.max_grad_norm = 0.5

    def _policy_stats(self, obs, actions=None, deterministic=False):
        """Sample or evaluate live agents, excluding AC2's disabled fourth branch."""
        distributions = [Categorical(logits=logits) for logits in self.actor(obs).split(ACTION_SIZES, dim=-1)]
        active = obs[:, -2] > 0.5
        chosen = []
        logp = torch.zeros(len(obs))
        entropy = torch.zeros(len(obs))
        for index, dist in enumerate(distributions):
            if actions is not None:
                action = actions[:, index]
            elif deterministic:
                action = dist.logits.argmax(dim=-1)
            else:
                action = dist.sample()
            if index == 3:
                action = torch.where(active, action, 0)
                logp = logp + torch.where(active, dist.log_prob(action), 0.0)
                entropy = entropy + torch.where(active, dist.entropy(), 0.0)
            else:
                logp = logp + dist.log_prob(action)
                entropy = entropy + dist.entropy()
            chosen.append(action)
        return torch.stack(chosen, dim=-1), logp, entropy

    @torch.no_grad()
    def act(self, obs, state, deterministic=False):
        obs = torch.as_tensor(obs, dtype=torch.float32)
        alive = obs[:, -1] > 0.5
        actions = torch.zeros((len(obs), len(ACTION_SIZES)), dtype=torch.long)
        logp = torch.zeros(len(obs), dtype=torch.float32)
        if alive.any():
            actions[alive], logp[alive], _ = self._policy_stats(obs[alive], deterministic=deterministic)
        return actions.numpy(), logp.numpy(), self.value(state)

    @torch.no_grad()
    def value(self, state):
        return self.critic(torch.as_tensor(state, dtype=torch.float32)).item()

    def update(self, batch, last_value):
        values = np.append(batch["value"], np.float32(last_value))
        advantages, returns = gae(batch["reward"], values, batch["done"])
        normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-5)

        obs = torch.as_tensor(batch["obs"], dtype=torch.float32)
        alive = obs[..., -1] > 0.5
        live_obs = obs[alive]
        live_actions = torch.as_tensor(batch["actions"], dtype=torch.long)[alive]
        old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32)[alive]
        # Each live agent uses its own likelihood ratio and the same team advantage.
        individual_advantages = torch.as_tensor(normalized)[:, None].expand_as(alive)[alive]
        states = torch.as_tensor(batch["state"], dtype=torch.float32)
        targets = torch.as_tensor(returns, dtype=torch.float32)

        metrics = []
        for _ in range(self.ppo_epochs):
            policy_loss = torch.tensor(0.0)
            entropy = torch.tensor(0.0)
            if len(live_obs):
                _, logp, agent_entropy = self._policy_stats(live_obs, live_actions)
                ratio = torch.exp(logp - old_logp)
                clipped = ratio.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
                policy_loss = -torch.minimum(ratio * individual_advantages, clipped * individual_advantages).mean()
                entropy = agent_entropy.mean()
                self.actor_optimizer.zero_grad()
                (policy_loss - self.entropy_coef * entropy).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

            # One value error per team transition, including terminal transitions.
            prediction = self.critic(states).squeeze(-1)
            value_loss = (prediction - targets).square().mean()
            self.critic_optimizer.zero_grad()
            value_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.critic_optimizer.step()

            row = (policy_loss.item(), value_loss.item(), entropy.item())
            if not np.isfinite(row).all():
                raise FloatingPointError("non-finite training diagnostics")
            metrics.append(row)

        return dict(zip(("policy_loss", "value_loss", "entropy"), map(float, np.mean(metrics, axis=0))))
