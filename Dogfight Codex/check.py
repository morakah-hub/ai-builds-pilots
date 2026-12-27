"""Exercise the exported public interface, then time it on actual observations."""
import numpy as np
from dogfight_arena import DogfightArenaEnv
from fighter_submission import FighterSubmission
import time,hashlib
from pathlib import Path

p=FighterSubmission().load_policy()
env=DogfightArenaEnv(opponent='ace')
frames=[]
for seed in range(81100,81105):
    ob,_=env.reset(seed=seed)
    for k in range(2252):
        frames.append((ob.copy(),k==0))
        a=p(ob,reset=k==0)
        assert a.shape==(4,) and a.dtype==np.float32 and env.action_space.contains(a)
        obs,r,t,u,info=env.step(a)
        ob=obs
        if t or u:break

def run():
    return np.array([p(o,reset=b) for o,b in frames])

assert np.array_equal(run(),run())
timings=[]
for _ in range(30):
    for ob,b in frames:
        t=time.perf_counter_ns()
        a=p(ob,reset=b)
        timings.append((time.perf_counter_ns()-t)*1e-6)
print('weights sha256',hashlib.sha256(Path('weights/fighter.npz').read_bytes()).hexdigest())
print('samples',len(timings),'ms mean p50 p95 p99 max',np.mean(timings),*np.percentile(timings,[50,95,99,100]))
print('PASS float32 shape, bounds, reset repeatability')
