"""Batched evaluations on the unmodified arena, logging both pilots."""
import numpy as np
from fighter_submission import Policy
from dogfight_arena import DogfightArenaEnv
from multiprocessing import Pool
from functools import lru_cache
import sys, csv, time

@lru_cache(None)
def player(path):
    return Policy(path)

def match(job):
    path,enemy,seed,limit=job
    a=player(path)
    b=Policy(enemy) if enemy.endswith('.npz') else enemy
    env=DogfightArenaEnv(opponent=b,max_seconds=limit)
    obs,_=env.reset(seed=seed)
    for k in range(int(50*limit)+3):
        act=a(obs,reset=k==0)
        obs,rew,t,u,i=env.step(act)
        if t or u:break
    return [path,enemy,seed,i['winner'],i['reason'],round(i['t'],2),*i['hits_landed'],*i['shots_fired']]

if __name__=='__main__':
    path,n,seed,limit,log,*opps=sys.argv[1:]
    n=int(n); seed=int(seed)
    t=time.time()
    with Pool(4) as pool, open('logs/'+log+'.csv','w',newline='') as file:
        w=csv.writer(file)
        w.writerow('actor enemy seed winner reason seconds hits_a hits_b shots_a shots_b'.split())
        for opp in opps:
            rows=pool.map(match,[(path,opp,seed+j,float(limit)) for j in range(n)],chunksize=1)
            w.writerows(rows);file.flush()
            win=[r[3] for r in rows]
            h,g,s,v=np.sum([r[6:] for r in rows],0)
            print(opp,win.count(0),win.count(1),win.count(-1),h,g,s,v,round(h/max(s,1),3),round(time.time()-t,1),flush=True)

