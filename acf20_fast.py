"""Equivalent CPU shortcuts for the 5v5 headless experiment only."""
from functools import lru_cache
from math import cos,sin,pi,acos
import numpy as np
import air_cf as c
from envs import env_base
from utils import map_limits

class ScalarOps:
    """Only scalar unit-interval fields and angles in env_base and map_limits."""
    @staticmethod
    def clip(x,lo,hi):
        if isinstance(x,(float,np.float64)):
            return np.float64(lo if x<lo else hi if x>hi else x)
        return np.clip(x,lo,hi)
    def __getattr__(self,k):
        return getattr(np,k)

@lru_cache(8192)
def direction(heading):
    a=((90-heading)%360)*(pi/180)
    v=np.array([cos(a),sin(a)])
    return v,np.linalg.norm(v)

def angle(v,n,w,m,norm):
    x=v.dot(w)/(n*m+1e-10)
    deg=acos(-1 if x< -1 else 1 if x>1 else x)*(180/pi)
    return np.float64(deg/180) if norm else deg

def focus(self,agent_id,opp_id,norm=False):
    units=self.sim.active_units
    a=units[agent_id]
    p,q=a.position,units[opp_id].position
    v,n=direction(a.heading)
    w=np.array([q.lon-p.lon,q.lat-p.lat])
    return angle(v,n,w,np.sqrt(w.dot(w)),norm)

def heading(self,agent_id,opp_id,norm=True):
    units=self.sim.active_units
    v,n=direction(units[agent_id].heading)
    w,m=direction(units[opp_id].heading)
    return angle(v,n,w,m,norm)

original_reset=c.Terminal.reset
def reset(self,seed):
    out=original_reset(self,seed)
    # Only appended to by the viewer, never read by the simulator or policy.
    self.sim.trace_record_units.clear()
    return out

def enable():
    c.Terminal.reset=reset
    c.Terminal._focus_angle=focus
    c.Terminal._heading_diff=heading
    env_base.np=map_limits.np=ScalarOps()
