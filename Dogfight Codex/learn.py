"""Sequence imitation / dataset aggregation for the frozen arcade game."""
from fighter_submission import features
import numpy as np
import torch
from torch import nn
import sys, glob, time

class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Linear(24,64)
        self.gru=nn.GRU(64,64)
        self.dec=nn.Linear(128,64)
        self.head=nn.Linear(64,4)

    def forward(self,x):
        z=self.enc(x).tanh()
        h,_=self.gru(z)
        return self.head(self.dec(torch.cat([z,h],-1)).tanh()).tanh()

def data(groups):
    chunks=[]
    for group in groups:
        for path in sorted(glob.glob('data/'+group+'*.npz')):
            with np.load(path) as f:
                x,y,l=f['x'],f['y'],f['lens']
            y[:,2:]=2*y[:,2:]-1
            vs=np.repeat(x[np.cumsum(l)-l,16],l)
            f=np.array([features(o,float(v)) for o,v in zip(x,vs)])
            seq=np.column_stack((f,y,np.ones(len(x),np.float32)))
            for episode in np.split(seq,np.cumsum(l)[:-1]):
                chunks.append(episode)
    return chunks

if __name__=='__main__':
    start=time.time()
    torch.set_num_threads(1)
    torch.manual_seed(6303)
    name,init,steps,*groups=sys.argv[1:]
    steps=int(steps)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=Actor()
    if init!='-':
        with np.load(init) as f:net.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files})
    net.to(device)
    print('device',device,'params',sum(p.numel() for p in net.parameters()),flush=True)
    episodes=data(groups)
    # Windows start at launch or mid-episode with a masked burn-in.
    T=80
    blocks=[]; masks=[]
    for ep in episodes:
        for i in range(0,len(ep),52):
            b=ep[i:i+T]
            if i>0 and len(b)<28:continue
            b=np.pad(b,((0,T-len(b)),(0,0)))
            if i:b[:20,-1]=0
            blocks.append(b)
            if i==0:blocks.append(b)
    buf=torch.tensor(np.stack(blocks),device=device)
    print('episodes',len(episodes),'steps',sum(map(len,episodes)),'blocks',len(blocks),flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=.002 if init=='-' else .00065,weight_decay=.0005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.000055)
    wt=torch.tensor([1.,5.,.16,.009],device=device)
    for i in range(1,steps+1):
        block=buf[torch.randint(len(buf),(64,),device=device)].transpose(0,1).contiguous()
        pred=net(block[:,:,:24])
        mask=block[:,:,28:29]
        mse=(((pred-block[:,:,24:28])**2)*mask).sum((0,1))/mask.sum()
        loss=(mse*wt).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        sched.step()
        if i%250==0 or i==steps:
            print(i,np.round(mse.detach().sqrt().cpu().numpy(),5),round(time.time()-start,2),flush=True)
            np.savez('checkpoints/'+name+'.npz',**{k:v.cpu().numpy() for k,v in net.state_dict().items()})

