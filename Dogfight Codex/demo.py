"""Training only. Arcade demonstrator and noisy rollouts in DogfightArenaEnv."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import math
from math import sin,cos,atan2,hypot
import numpy as np
from dogfight_arena import DogfightArenaEnv
from dogfight_arena.opponents import _euler_from_obs

def limit(x,m=1.):
    return min(m,max(-m,x))

class Demo:
    def __init__(self):
        self.n=0
        self.direction=0
        self.rb=0
        self.el=0
        self.last=-100
        self.va=22
        self.vz=0
        self.ang=0

    def __call__(self,ob):
        o=ob.tolist()
        r,p,y=_euler_from_obs(o)
        wx,wy,wz=o[13:16]
        z=o[2]
        v=self.va=.7*self.va+.3*o[16]
        self.vz+=.36*(o[5]-self.vz)
        if self.n==0:
            self.v0=v=o[16]
            self.va=v
            self.y=y
        self.y-=.02*9.81*math.tan(limit(r,1.32))/max(13,v)
        self.y+=.025*math.remainder(y-self.y,math.tau)
        self.n+=1
        if o[22]:
            a=-.65*o[23]*cos(r)-.477*o[24]*sin(r)
            b=-.65*o[23]*sin(r)+.477*o[24]*cos(r)
            az=y+atan2(a,cos(p)-b*sin(p))
            el=atan2(sin(p)+b*cos(p),hypot(a,cos(p)-b*sin(p)))
            if self.n-self.last>10:self.rb,self.el=az,el
            self.rb+=.38*math.remainder(az-self.rb,math.tau)
            self.el+=.36*(el-self.el)
            self.last=self.n
        visible=self.n-self.last<9
        err=math.remainder(self.rb-self.y,math.tau) if visible else atan2(o[27],o[28])
        if not visible and o[28]<-.90 and self.direction:err=abs(err)*self.direction
        if abs(err)>.15:self.direction=1 if err>0 else -1
        bank=-limit(err*4.9,1.03) if visible else -limit(err*2.3,1.24)
        if visible: bank-=.34*r
        if z<22:bank*=max(0,(z-13)/9)
        roll=.44*(bank-r)-.024*wx
        cr=max(.36,cos(r))
        ratio=(self.v0/max(14.,v))**2
        lev=.155*(ratio/cr-1)
        if visible:
            pitch=1.03*limit(self.el-p,.38)+lev+.036*wy
        else:
            climb=limit(6*o[29]+.13*(54-z),8)
            pitch=lev+.055*limit(climb-self.vz,7)*ratio+.036*wy
        if z<23:
            pitch=max(pitch,lev+.05*limit((24-z)*1.2-self.vz,7)+.036*wy)
        throttle=.33+.075*(18.8-v)+.09*(1/cr-1)+.022*self.vz
        return np.array([limit(roll),limit(pitch),limit(throttle-.5,.5)+.5,1.],np.float32)

def test(opp,seed,interval=0,horizon=18):
    env=DogfightArenaEnv(opponent=opp,max_seconds=horizon)
    demo=Demo()
    ob,_=env.reset(seed=seed)
    while True:
        a=demo(ob)
        ob,re,t,u,i=env.step(a)
        if interval and demo.n%interval==0:
            s=env.arena.sims[0]
            print(' '.join(f'{v:5.2f}' for v in (i['t'],*s.euler,s.pos[2],s.vel[2],s.airspeed,*a[:3],ob[22],ob[23],ob[24],ob[27],i['dist'])),i['hits_landed'])
        if t or u: break
    return (seed,opp,i['winner'],i['reason'],round(i['t'],2),i['hits_landed'],i['shots_fired'])

if __name__=='__main__':
    import sys
    print(test(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])))

