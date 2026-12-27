"""Mirrored evolution strategies in the arcade env. CPU pool of four."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from fighter_submission import Policy
from dogfight_arena import DogfightArenaEnv
import numpy as np, sys,time,csv
from functools import lru_cache
from multiprocessing import Pool

@lru_cache(maxsize=24)
def opponent(path):
    return Policy(path)

def play(actor, enemy, seed, limit):
    other=opponent(enemy) if enemy.endswith('.npz') else enemy
    env=DogfightArenaEnv(opponent=other,max_seconds=limit)
    obs,_=env.reset(seed=seed)
    points=0.
    for k in range(int(limit*50)+4):
        a=actor(obs,reset=k==0)
        obs,rew,t,u,i=env.step(a)
        h,g=i['hits']
        points+=(h-.56*g)*np.exp(-.27*i['t'])
        if t or u:break
    h,g=i['hits_landed']
    s=i['shots_fired'][0]
    w=i['winner']
    value=points+.15*(h-.7*g)+(1.6 if w==0 else -1.6 if w==1 else 0.)-.009*s
    if w==0:value+=.95*np.exp(-.7*(i['t']-1.5))
    return value,int(w==0),int(w==1),h,g,s,i['t']

def evaluate(job):
    w,cases=job
    p=Policy.__new__(Policy)
    p.w=w;p.h=None
    return np.mean([play(p,*case) for case in cases],0)

def unpack(v,keys,shapes,ends):
    return {k:a.reshape(s) for k,s,a in zip(keys,shapes,np.split(v,ends))}

if __name__=='__main__':
    init,name,nsteps,seed=sys.argv[1:]
    nsteps=int(nsteps);seed=int(seed)
    rng=np.random.default_rng(seed)
    w=Policy(init).w
    keys=list(w)
    shapes=[a.shape for a in w.values()]
    ends=np.cumsum([a.size for a in w.values()])[:-1]
    center=np.concatenate([a.ravel() for a in w.values()])
    scale={k:np.full_like(a,.0011 if k.startswith('gru') else .0017) for k,a in w.items()}
    scale['head.weight'][:]=np.array([.005,.002,.006,.012])[:,None]
    scale['head.bias'][:]=[.004,.002,.008,.02]
    sigma=np.concatenate([a.ravel() for a in scale.values()])
    def decode(v):
        return unpack(v,keys,shapes,ends)
    league=['checkpoints/bc.npz',init]
    start=time.time()
    with Pool(4) as pool,open('logs/'+name+'.csv','w',newline='') as log:
        writer=csv.writer(log);writer.writerow('gen opponent score win loss hits taken shots duration elapsed'.split())
        m=np.zeros_like(center)
        for j in range(nsteps):
            if j<9:
                enemy=['drone','rookie','ace'][j//3]
            elif j%12==0:enemy='ace'
            else:enemy=league[-1] if j%3 else str(rng.choice(league))
            cases=[(enemy,seed+10*j+i,5.4 if j<9 else 4.) for i in range(3)]
            z=rng.standard_normal((8,len(center)),dtype=np.float32)
            step=sigma*(1-.42*j/nsteps)
            population=[(decode(center+sign*step*delta),cases) for delta in z for sign in (1,-1)]
            stats=np.array(pool.map(evaluate,population,chunksize=1))
            diff=stats[::2,0]-stats[1::2,0]
            grad=np.clip(diff/(.20+diff.std()),-1.7,1.7).astype(np.float32)@z/np.sqrt(8.)
            m=.48*m+.52*grad.astype(np.float32)
            center+=.42*step*m
            row=[j,enemy,*np.round(stats.mean(0),4),round(time.time()-start,1)]
            writer.writerow(row);log.flush()
            if (j+1)%10==0 or j==nsteps-1 or j==8:
                path=f'checkpoints/{name}{j+1}.npz'
                np.savez(path,**decode(center))
                league.append(path)
                print(*row,flush=True)

