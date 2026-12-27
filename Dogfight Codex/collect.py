from demo import Demo,DogfightArenaEnv,np
import sys,os
from multiprocessing import Pool

def rollout(c):
    opp,seed,student,frac=c
    rng=np.random.default_rng(seed)
    if student or opp.endswith('.npz'):
        from fighter_submission import Policy
    enemy=Policy(opp) if opp.endswith('.npz') else opp
    env=DogfightArenaEnv(opponent=enemy,max_seconds=14.)
    expert=Demo()
    actor=Policy(student) if student else None
    ob,_=env.reset(seed=seed)
    obs=[]; acts=[]; hits=[]
    for k in range(705):
        a=expert(ob)
        b=actor(ob) if actor else a
        obs.append(ob.copy()); acts.append(a.copy())
        ctrl=frac*b+(1-frac)*a
        ctrl[:3]+=rng.normal(size=3)*[.034,.012,.025]
        ctrl[3]=float(rng.random()<.84)
        ob,r,t,u,i=env.step(ctrl)
        hits.append(i['hits'][0])
        if t or u:break
    x=np.array(obs); y=np.array(acts)
    y[:,3]=x[:,22]*(np.sum(x[:,23:25]**2,axis=1)<(.22+.25*np.exp(-5*x[:,30]))**2)
    for bolt in env.arena.bolt_log:
        if bolt['o']==0 and bolt['hit']:
            j=int(round(bolt['t0']*50))
            y[max(0,j-2):j+2,3]=1
    return x,y,i['winner'],sum(hits),i['shots_fired'][0]

if __name__=='__main__':
    name,n,seed=sys.argv[1:4]; n=int(n); seed=int(seed)
    student=sys.argv[4] if len(sys.argv)>4 else ''
    opponents=['drone','rookie','ace']+sys.argv[5:]
    with Pool(4) as p:
        for j,o in enumerate(opponents):
            d=p.map(rollout,[(o,seed+1000*j+k,student,[1.,.8,1.,.5][k%4] if student else 0.) for k in range(n)],chunksize=1)
            x,y,w,h,s=zip(*d)
            print(name,o,sum(map(len,x)),w.count(0),w.count(1),sum(h),sum(s),flush=True)
            np.savez(f'data/{name}{j}',x=np.concatenate(x),y=np.concatenate(y),lens=list(map(len,x)))

