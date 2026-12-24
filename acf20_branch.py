"""One-step branch copy for AC1/AC2/Rocket. Dynamics and action generation stay in air_cf."""
import copy,random
from types import MethodType
import numpy as np
import air_cf as c

def clone_rng(rng):
    new=random.Random(0)
    new.setstate(rng.getstate())
    return new

def clone_unit(u,seen):
    if u is None:return None
    if id(u) in seen:return seen[id(u)]
    v=object.__new__(type(u))
    seen[id(u)]=v
    v.__dict__=vars(u).copy()
    v.position=u.position.copy()
    if hasattr(u,'source'):
        v.source=clone_unit(u.source,seen)
        v.target=clone_unit(u.target,seen)
    else:
        v.actual_missile=clone_unit(u.actual_missile,seen)
        v._unit_in_cannon_range=MethodType(u._unit_in_cannon_range.__func__,v)
    return v

def clone_env(env,memo):
    assert not env.sim._tick_callbacks and not env.sim.trace_record_units
    b=copy.copy(env)
    b.sim=copy.copy(env.sim)
    b.sim.rnd_gen=clone_rng(env.sim.rnd_gen)
    b.opponent_rng=clone_rng(env.opponent_rng)
    b.rewards=env.rewards.copy()
    b.opp_to_attack=env.opp_to_attack.copy()
    b.missile_wait=env.missile_wait.copy()
    b.types=env.types.copy()
    b.sim.trace_record_units={}
    b.sim._tick_callbacks=[]
    b.sim.active_units={k:clone_unit(u,memo) for k,u in env.sim.active_units.items()}
    b.state=MethodType(critic_only,b)
    return b

def critic_only(self):
    # The branch is discarded immediately after the centralized critic reads s.
    result=np.zeros((2*self.n,10),np.float32)
    for idx in range(1,2*self.n+1):
        u=self.sim.active_units.get(idx)
        if u is None:continue
        lat,lon=self.map_limits.relative_position(u.position.lat,u.position.lon)
        result[idx-1]=(lat,lon,u.heading/360,u.speed/u.max_speed,u.cannon_remain_secs/u.cannon_max,
            u.missile_remain/max(1,u.rocket_max),bool(u.actual_missile),self.missile_wait[idx]/17,u.ac_type==1,1)
    return None,np.append(result.ravel(),np.float32(1-self.steps/self.args.horizon))

def enable():
    assert c.DEPTH['short']==1
    c.Terminal.__deepcopy__=clone_env
