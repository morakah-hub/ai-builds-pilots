"""Cross-entropy search over row/column subspaces of the neural policy."""
from league import Policy, Pool, np, evaluate, sys, time, csv

def sample(base,z):
    # A compact family of simultaneous parameter-space mutations.
    v={k:a.copy() for k,a in base.items()}
    v['enc.weight']*=np.exp(z[:24]*np.array([
        .115,.12,.09,.14,.15,.1,.05,.10,.055,.055,
        .024,.16,.10,.18,.14,.09,.09,.09,.05,.17,.08,.08,.05,.08],np.float32))
    v['head.weight']*=np.exp(z[24:28]*np.array([.17,.13,.35,.2],np.float32))[:,None]
    v['head.bias']+=z[28:32]*np.array([.009,.008,.42,.65],np.float32)
    v['dec.weight'][:,:64]*=np.exp(z[32]*.05)
    v['dec.weight'][:,64:]*=np.exp(z[33]*.06)
    v['gru.bias_ih_l0'][64:128]+=z[34]*.4
    return v

if __name__=='__main__':
    init,name,it,seed,*archive=sys.argv[1:]
    seed=int(seed);it=int(it)
    base=Policy(init).w
    rng=np.random.default_rng(seed)
    mean=np.zeros(35,dtype=np.float32);std=np.ones_like(mean)
    start=time.time()
    league=[init]+archive
    with Pool(4) as pool,open('logs/'+name+'.csv','w',newline='') as log:
        writer=csv.writer(log)
        writer.writerow('generation enemy score wins losses hits taken shots duration best elapsed'.split())
        for j in range(it):
            op=league[-1] if j%2==0 else str(rng.choice(league))
            seeds=[seed+100*j+i for i in range(5)]
            cases=[(op,k,4.4) for k in seeds]
            if j%3==0:cases[-1]=('ace',seeds[-1],5.)
            x=rng.standard_normal((10,len(mean)),dtype=np.float32)
            pop=mean+std*np.vstack([x,-x])
            results=np.array(pool.map(evaluate,[(sample(base,z),cases) for z in pop],chunksize=1))
            fitness=results[:,0]-.003*(pop**2).sum(1)
            order=np.argsort(-fitness)
            elite=pop[order[:6]]
            mean=.42*mean+.58*elite.mean(0)
            std=np.clip(.73*std+.27*elite.std(0),.23 if j<it*.7 else .105,1.)
            row=[j,op,*np.round(results.mean(0),4),round(fitness.max(),3),round(time.time()-start,2)]
            writer.writerow(row);log.flush()
            if (j+1)%5==0 or j==it-1:
                path=f'checkpoints/{name}{j+1}.npz'
                np.savez(path,**sample(base,mean))
                league.append(path)
                print(*row,flush=True)

