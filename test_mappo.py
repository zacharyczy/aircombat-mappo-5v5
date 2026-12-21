import unittest
from copy import deepcopy

import numpy as np
import torch

from mappo import ACTION_SIZES, MAPPO, gae


class MAPPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.rng = np.random.default_rng(42)
        self.model = MAPPO(obs_dim=6, state_dim=8)
        self.obs = self.rng.normal(size=(4, 6)).astype(np.float32)
        self.obs[:, -2:] = [[1, 1], [0, 1], [1, 0], [0, 0]]
        self.state = self.rng.normal(size=8).astype(np.float32)

    def make_batch(self):
        obs = np.repeat(self.obs[None], 3, axis=0)
        states = self.rng.normal(size=(3, 8)).astype(np.float32)
        samples = [self.model.act(o, s) for o, s in zip(obs, states)]
        actions, logp, values = zip(*samples)
        return {
            "obs": obs,
            "state": states,
            "actions": np.stack(actions),
            "logp": np.stack(logp),
            "value": np.array(values, dtype=np.float32),
            "reward": np.array([0.5, -0.1, 2.0], dtype=np.float32),
            "done": np.array([False, True, False]),
        }

    def test_act_interface_and_inactive_actions(self):
        for deterministic in (True, False):
            actions, logp, value = self.model.act(self.obs, self.state, deterministic)
            self.assertEqual(actions.shape, (4, 4))
            self.assertEqual(actions.dtype, np.int64)
            self.assertEqual(logp.shape, (4,))
            self.assertEqual(logp.dtype, np.float32)
            self.assertIsInstance(value, float)
            self.assertEqual(value, self.model.value(self.state))
            self.assertTrue(np.all((actions >= 0) & (actions < ACTION_SIZES)))
            self.assertEqual(actions[1, 3], 0)
            np.testing.assert_array_equal(actions[2:], 0)
            np.testing.assert_array_equal(logp[2:], 0)
            self.assertTrue(np.isfinite(logp).all())

    def test_ac2_disabled_branch_has_no_probability_or_entropy(self):
        obs = torch.as_tensor(self.obs[1:2])
        actions = torch.zeros((1, 4), dtype=torch.long)
        _, old_logp, old_entropy = self.model._policy_stats(obs, actions)
        with torch.no_grad():
            self.model.actor[-1].bias[-2:] = torch.tensor([10.0, -10.0])
        actions[:, 3] = 1
        chosen, logp, entropy = self.model._policy_stats(obs, actions)
        torch.testing.assert_close(logp, old_logp)
        torch.testing.assert_close(entropy, old_entropy)
        self.assertEqual(chosen[0, 3], 0)
        (logp + entropy).sum().backward()
        torch.testing.assert_close(self.model.actor[-1].bias.grad[-2:], torch.zeros(2))

    def test_gae_bootstrap_and_terminal_reset(self):
        rewards = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        values = np.array([0.5, 0.75, 0.25, 1.0], dtype=np.float32)
        done = np.array([False, True, False])
        advantages, returns = gae(rewards, values, done, gamma=0.9, lam=0.8)
        expected = np.array([0.5 + 0.9 * 0.75 + 0.9 * 0.8 * 1.25, 1.25, 3.65])
        np.testing.assert_allclose(advantages, expected, rtol=1e-6)
        np.testing.assert_allclose(returns, expected + values[:-1], rtol=1e-6)

    def test_update_ignores_dead_samples_and_trains_both_networks(self):
        batch = self.make_batch()
        modified = deepcopy(batch)
        modified["obs"][:, 2:, :-1] = np.nan
        modified["actions"][:, 2:] = -100
        modified["logp"][:, 2:] = np.nan
        modified["actions"][:, 1, 3] = 1

        duplicate = deepcopy(self.model)
        before_actor = deepcopy(self.model.actor.state_dict())
        before_critic = deepcopy(self.model.critic.state_dict())
        metrics = self.model.update(batch, last_value=0.2)
        duplicate_metrics = duplicate.update(modified, last_value=0.2)
        self.assertEqual(metrics, duplicate_metrics)
        self.assertEqual(set(metrics), {"policy_loss", "value_loss", "entropy"})
        self.assertTrue(all(isinstance(value, float) and np.isfinite(value) for value in metrics.values()))
        for network, copy, before in (
            (self.model.actor, duplicate.actor, before_actor),
            (self.model.critic, duplicate.critic, before_critic),
        ):
            after = network.state_dict()
            self.assertTrue(any(not torch.equal(before[key], after[key]) for key in before))
            for key, tensor in copy.state_dict().items():
                torch.testing.assert_close(after[key], tensor)

    def test_all_dead_batch_only_updates_critic(self):
        batch = self.make_batch()
        self.model.update(batch, last_value=0.2)
        batch["obs"][..., -1] = 0
        before = deepcopy(self.model.actor.state_dict())
        metrics = self.model.update(batch, last_value=0.2)
        self.assertEqual(metrics["policy_loss"], 0.0)
        self.assertEqual(metrics["entropy"], 0.0)
        for key, tensor in self.model.actor.state_dict().items():
            torch.testing.assert_close(tensor, before[key], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
