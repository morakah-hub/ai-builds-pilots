"""Compare the NumPy recurrence against the trained PyTorch graph on saved sequences."""
from learn import Actor, features
from fighter_submission import Policy
import sys, numpy as np, torch

torch.set_num_threads(1)
for path in sys.argv[1:]:
    p=Policy(path)
    net=Actor().eval()
    net.load_state_dict({k:torch.from_numpy(a) for k,a in p.w.items()})
    with np.load('data/agg3.npz') as f:
        eps=np.split(f['x'],np.cumsum(f['lens'])[:-1])
    errors=[]
    with torch.no_grad():
        for ep in eps:
            x=torch.tensor(np.array([features(o,float(ep[0,16])) for o in ep]))
            y=net(x[:,None])[:,0].numpy()
            y[:,2:]=.5+.5*y[:,2:]
            out=np.array([p(o,reset=i==0) for i,o in enumerate(ep)])
            errors.append(abs(out-y).max())
    print(path,len(eps),sum(map(len,eps)),'max absolute error',max(errors))
    assert max(errors)<2e-5
