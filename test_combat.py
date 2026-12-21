import unittest

import numpy as np

from combat import Combat


class EnvironmentTests(unittest.TestCase):
    def test_roles_boundaries_and_shapes(self):
        for n in (2, 5):
            env = Combat(n)
            for seed in range(40):
                obs, state = env.reset(seed)
                self.assertEqual(obs.shape, (n, 29))
                self.assertEqual(state.shape, (20*n+1,))
                self.assertTrue(np.isfinite(obs).all() and np.isfinite(state).all())
                np.testing.assert_array_equal(obs[:, -2], np.array(env.types[:n]) == 1)
                self.assertEqual(len(env.frame()), 2*n)
                self.assertTrue(all(0 < u["x"] < 1 and 0 < u["y"] < 1 for u in env.frame()))
                for i, opp in env.opp_to_attack.items():
                    if i <= n:
                        self.assertGreater(opp, n)

    def test_dead_agent_and_timeout(self):
        env = Combat(5, horizon=2)
        env.reset(100)
        env.sim.remove_unit(2)
        env.alive_agents -= 1
        a = np.zeros((5,4), dtype=np.int64)
        obs, state, _, done = env.step(a)
        self.assertFalse(done)
        self.assertFalse(obs[1].any())
        self.assertFalse(state[10:20].any())
        self.assertTrue(env.step(a)[3])
        self.assertEqual(env.result, "timeout")
        with self.assertRaises(RuntimeError):
            env.step(a)

    def test_deterministic_replay_and_counters(self):
        env = Combat(5)
        def episode():
            env.reset(42)
            rng = np.random.default_rng(190)
            rewards = []
            while not env.result:
                obs, state, r, _ = env.step(rng.integers(0,[13,9,2,2], (5,4)))
                self.assertEqual(int(obs[:,-1].sum()),env.alive_agents)
                self.assertEqual(len(env.frame()),env.alive_agents+env.alive_opps)
                rewards.append((state.tobytes(),r))
            return rewards
        self.assertEqual(episode(),episode())


if __name__ == "__main__":
    unittest.main()

