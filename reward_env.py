"""Team event scores on the original 5v5 dynamics and terminal conditions."""
from combat import Combat

BONUS = {None: 0, "win": 10, "loss": -10, "timeout": 0, "draw": 0}


class RewardCombat(Combat):
    def reset(self, seed):
        self.kills = self.deaths = 0
        return super().reset(seed)

    def _get_rewards(self, rewards, events, opp_stats):
        # This upstream call also removes out-of-bounds aircraft and updates both
        # alive counts. Discard ALL score components including action penalties.
        events = tuple(events)
        before = self.alive_agents
        self._combat_rewards(events, opp_stats)
        kills = len({e.unit_destroyed.id for e in events
                     if 1 <= e.unit_killer.id <= self.n < e.unit_destroyed.id <= 2*self.n})
        deaths = before - self.alive_agents
        self.kills += kills
        self.deaths += deaths
        return {"team": kills - deaths}

    def step(self, actions):
        obs, state, points, done = super().step(actions)
        self.rewards["terminal"] = BONUS[self.result]
        return obs, state, points + BONUS[self.result], done

    def audit(self, total):
        assert self.result is not None
        assert 0 <= self.kills <= self.n - self.alive_opps <= self.n
        assert self.deaths == self.n - self.alive_agents
        assert total == self.kills - self.deaths + BONUS[self.result]
        return dict(kills=self.kills, deaths=self.deaths, terminal=BONUS[self.result])
