"""Headless cooperative adapter for IDSIA/hhmarl_2D low-level fight mode."""
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "upstream"))
sys.path.insert(0, str(ROOT / "upstream" / "warsim"))
from envs.env_base import HHMARLBaseEnv
from envs.env_hetero import LowLevelEnv


class Combat(LowLevelEnv):
    """One environment per process. The upstream physics uses Python's random module."""
    headless = True
    obs_dim = 29

    def __init__(self, n=5, horizon=300):
        if n not in (2, 5) or horizon < 1:
            raise ValueError("Expected n=2 or 5 and a positive horizon")
        self.n = n
        self.state_dim = 2 * n * 10 + 1
        self.args = SimpleNamespace(num_agents=n, num_opps=n, total_num=n*2,
            level=3, agent_mode="fight", map_size=0.3, horizon=horizon,
            friendly_kill=True, friendly_punish=False, rew_scale=1., glob_frac=0.,
            eval_info=False)
        self.agent_mode = self.opp_mode = "fight"
        # Skip the two-aircraft RLlib space declarations, keep the simulator.
        HHMARLBaseEnv.__init__(self, self.args.map_size)

    def _sample_state(self, agent, i, r):
        x, y, heading = super()._sample_state(agent, i, r)
        if self.n == 5:
            # Retain original horizontal distribution and heading, space rows inside map.
            y = 5.0 + self.map_size * (i + 1 + random.uniform(-.18, .18)) / 6
        return x, y, heading

    def reset(self, seed):
        random.seed(int(seed))
        self.opponent_rng = random.Random(int(seed) + 10_000_000)
        HHMARLBaseEnv.reset(self, options={"mode": "LowLevel"})
        self.sim.rnd_gen.seed(int(seed) + 20_000_000)
        self.result = None
        self.rewards = {}
        self.types = [self.sim.get_unit(i).ac_type for i in range(1,2*self.n+1)]
        return self.state()

    def state(self):
        obs = np.zeros((self.n, self.obs_dim), np.float32)
        global_state = np.zeros((2*self.n, 10), np.float32)
        time_left = 1 - self.steps / self.args.horizon
        for idx in range(1, 2*self.n+1):
            if not self.sim.unit_exists(idx):
                continue
            u = self.sim.get_unit(idx)
            lat, lon = self.map_limits.relative_position(u.position.lat, u.position.lon)
            ac1 = u.ac_type == 1
            global_state[idx-1] = (lat, lon, u.heading/360, u.speed/u.max_speed,
                u.cannon_remain_secs/u.cannon_max, u.missile_remain/max(1, u.rocket_max),
                bool(u.actual_missile), self.missile_wait[idx]/17, ac1, 1)
            if idx > self.n:
                continue
            opps = self._nearby_object(idx)
            self.opp_to_attack[idx] = opps[0][0] if opps else None
            if opps:
                friends = self._nearby_object(idx, friendly=True)
                closest = friends[0][0] if friends else None
                row = self.fight_state_values(idx, u, opps[0], closest)
                if not ac1:
                    row[9:9] = [0., 0.]  # align AC2 with AC1's two extra fields
                obs[idx-1, :26] = row
            obs[idx-1, -3:] = (time_left, ac1, 1.)
        state = np.append(global_state.ravel(), np.float32(time_left))
        return obs, state

    def _get_rewards(self, rewards, events, opp_stats):
        # Preserve upstream fight scores, including a delayed event after removal.
        components, _, _ = self._combat_rewards(events, opp_stats)
        return {i: rewards.get(i, 0.) + sum(parts) for i, parts in components.items()}

    def step(self, actions):
        if self.result is not None:
            raise RuntimeError("Episode ended. Reset before stepping again.")
        if actions.shape != (self.n, 4):
            raise ValueError("Expected one padded action per aircraft")
        command = {i: actions[i-1, :4 if self.types[i-1] == 1 else 3].tolist()
                   for i in range(1, self.n+1) if self.sim.unit_exists(i)}
        self._take_action(command)
        a, b = self.alive_agents, self.alive_opps
        if not a or not b:
            self.result = "draw" if a == b else ("win" if a else "loss")
        elif self.steps >= self.args.horizon:
            self.result = "timeout"
        obs, state = self.state()
        # Fixed finite horizon is visible to both networks. Do not bootstrap on timeout.
        return obs, state, float(sum(self.rewards.values())), self.result is not None

    def frame(self):
        frame = []
        for i in range(1, 2*self.n+1):
            if self.sim.unit_exists(i):
                u = self.sim.get_unit(i)
                frame.append(dict(id=i, type=u.ac_type, heading=float(u.heading),
                    x=(u.position.lon-7)/self.map_size, y=(u.position.lat-5)/self.map_size))
        return frame

