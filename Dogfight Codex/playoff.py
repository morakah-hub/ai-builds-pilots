"""Common-seed validation, separate from training and from the official rounds."""
from score import match, Pool, np, csv, time, sys

def path(key):
    return key if key in ('drone','rookie','ace') else 'checkpoints/'+key+'.npz'

if __name__=='__main__':
    name,seed,n,opps,*models=sys.argv[1:]
    seed=int(seed);n=int(n)
    start=time.time()
    with Pool(4) as pool,open('logs/'+name+'.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('actor enemy seed winner reason seconds hits_a hits_b shots_a shots_b'.split())
        for model in models:
            out=[model]; tot=0; count=0
            for j,op in enumerate(opps.split(',')):
                size=n if op not in ('drone','rookie','ace') else max(8,n//3)
                jobs=[(path(model),path(op),seed+200*j+k,8. if op in ('ace','drone','rookie') else 5.) for k in range(size)]
                rows=pool.map(match,jobs,chunksize=1)
                w.writerows(rows);f.flush()
                win=[r[3] for r in rows]
                h,g,s,v=np.sum([r[6:] for r in rows],0)
                out.append(f'{op} {win.count(0)}-{win.count(1)}({h}-{g})')
                tot+=win.count(0)+.5*win.count(-1)+.05*(h-g); count+=size
            print(*out,'score',round(tot/count,3),'elapsed',round(time.time()-start,1),flush=True)

