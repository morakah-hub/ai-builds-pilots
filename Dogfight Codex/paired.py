"""Compare recurrent checkpoints under side swaps on identical neutral starts."""
import csv,sys,time
from multiprocessing import Pool
from functools import lru_cache
import numpy as np
from fighter_submission import Policy
from dogfight_arena.airframe import DogfightArena,BlasterConfig
from dogfight_arena.opponents import make_opponent

@lru_cache(None)
def pilot(name,seat):
    if name in ('drone','rookie','ace'):return make_opponent(name)
    return Policy('checkpoints/'+name+'.npz')

def game(job):
    cand,opp,seed,side,limit=job
    a,b=pilot(cand,0),pilot(opp,1)
    if side:a,b=b,a
    env=DogfightArena(BlasterConfig(),wind_level=1,max_seconds=limit)
    x,y=env.reset(seed=seed,scenario='neutral')
    for k in range(int(limit*50)+5):
        x,y,i=env.step(a(x,reset=k==0),b(y,reset=k==0))
        if i['done']:break
    return [cand,opp,seed,side,1 if env.winner==side else (0 if env.winner==-1 else -1),
            round(env.t,2),env.hits_landed[side],env.hits_landed[1-side],env.shots_fired[side],env.shots_fired[1-side],env.reason]

if __name__=='__main__':
    name,seed,n,limit,opps,*models=sys.argv[1:]
    seed=int(seed);n=int(n)
    start=time.time()
    with Pool(4) as pool,open('logs/'+name+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('actor enemy seed side result seconds hits taken shots enemy_shots reason'.split())
        for model in models:
            total=[]
            for j,op in enumerate(opps.split(',')):
                jobs=[(model,op,seed+j*500+k,side,float(limit)) for k in range(n) for side in range(2)]
                rows=pool.map(game,jobs,chunksize=1)
                w.writerows(rows);f.flush()
                total.extend(rows)
                r=np.array([a[4:10] for a in rows])
                print(model,op,'W/L/D',*(int((r[:,0]==i).sum()) for i in [1,-1,0]),
                      'hits/taken/shots',*r[:,2:5].sum(0).astype(int),'time',round(time.time()-start,2),flush=True)
            print(model,'score',np.mean([(r[4]+1)/2 for r in total]),flush=True)
