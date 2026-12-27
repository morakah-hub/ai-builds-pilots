from demo import test
from multiprocessing import Pool
import sys
if __name__=='__main__':
    with Pool(4) as p:
        for opp in sys.argv[1:]:
            cases=p.starmap(test,[(opp,1400+i,0,10) for i in range(14)])
            for c in cases:print(c,flush=True)

