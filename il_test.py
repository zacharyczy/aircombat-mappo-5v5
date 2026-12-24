"""Exercise sampled rollouts, gamma=lambda=1, and deterministic continuation."""
from il_finetune import *
from il_demo import teacher
from reward_env import RewardCombat
import random


def test():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    for k in FILES:assert (ROOT/k).is_file(),k
    env=Terminal()
    o,s=env.reset(7000005)
    acts=[]
    generator=random.Random(950)
    while not env.result:
        a=teacher(env,generator)
        o,s,r,d=env.step(a)
        assert r==(POINTS[env.result] if d else 0)
        acts.append((a,s))
    slow=RewardCombat()
    slow.reset(7000005)
    for a,b in acts:
        _,s,_,_=slow.step(a)
        assert np.array_equal(s,b)
    assert env.result==slow.result
    net=Sampler(29,101)
    actions=np.array([0.,0.,1.,0.,-1.,0.],np.float32)
    _,ret=gae(actions,np.arange(7,dtype=np.float32),np.array([0,0,1,0,1,0]),1,1)
    np.testing.assert_allclose(ret,[1,1,1,-1,-1,6])
    with ProcessPoolExecutor(max_workers=LANES) as pool:
        c=[initial_lane(i) for i in range(LANES)]
        nxt,ep,metrics=batch_step(pool,net,c,2048)
        print("initial batch",metrics,flush=True)
        a=pool.submit(collect,0,nxt[0],512,weights(net)).result()
        b=collect(0,nxt[0],512,weights(net))
        for x,y in zip(a[0],b[0]):np.testing.assert_array_equal(x,y)
        assert a[1]==b[1] and a[2]["digest"]==b[2]["digest"]
        nxt,ep,metrics=batch_step(pool,net,nxt,2048)
        print("second batch",metrics,flush=True)
    print("OK",flush=True)


if __name__=="__main__":test()
