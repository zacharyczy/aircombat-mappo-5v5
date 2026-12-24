"""Equivalent rollout shortcuts for the fixed-map experiment. No PPO update changes."""
from types import MethodType
import torch
from mappo import MAPPO, ACTION_SIZES
from reward_env import RewardCombat


def _screen(self, other):
    # On this map both latitudes are near 5 degrees. The WGS84 chord
    # alone exceeds 95 km per degree of latitude or longitude separation
    # for |latitude|<10, |delta longitude|<2. Fall back outside this domain.
    p,q = self.position,other.position
    dx = abs(p.lon-q.lon)
    if abs(p.lat)<10 and abs(q.lat)<10 and dx<2:
        limit = self.cannon_range_km/95.
        if dx>limit or abs(p.lat-q.lat)>limit:
            return False
    return type(self)._unit_in_cannon_range(self,other)


class FastEnv(RewardCombat):
    def reset(self,seed):
        result = super().reset(seed)
        for idx in range(1,self.n*2+1):
            u = self.sim.get_unit(idx)
            u._unit_in_cannon_range = MethodType(_screen,u)
        return result


class Sampler(MAPPO):
    @torch.inference_mode()
    def act(self,obs,state,deterministic=False):
        if deterministic:
            return super().act(obs,state,deterministic=True)
        # Same normalized logits and four multinomial calls as Categorical.
        # Training still uses the original _policy_stats (including entropy).
        x = torch.from_numpy(obs)
        alive = x[:,-1]>.5
        active_obs = x[alive]
        actions = torch.zeros((len(x),4),dtype=torch.long)
        logp = torch.zeros(len(x))
        if len(active_obs):
            logits = self.actor(active_obs).split(ACTION_SIZES,dim=-1)
            selected = []
            total = torch.zeros(len(active_obs))
            for i,z in enumerate(logits):
                lp = z-z.logsumexp(dim=-1,keepdim=True)
                a = torch.multinomial(lp.softmax(-1),1,True)
                score = lp.gather(1,a).squeeze(1)
                if i==3:
                    inactive = active_obs[:,-2]<=.5
                    a[inactive]=0
                    score[inactive]=0.
                selected.append(a)
                total += score
            actions[alive]=torch.cat(selected,dim=1)
            logp[alive]=total
        return actions.numpy(), logp.numpy(), self.value(state)
