"""Astra 6.3 | NumPy inference for the AWRAS-X arcade arena."""
from pathlib import Path
from math import atan2, asin, sin, cos, hypot
import numpy as np


def features(obs, initial_speed):
    """Normalize sensors and represent the camera ray in level axes."""
    o = obs.tolist()
    w, x, y, z = o[9:13]
    roll = atan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    pitch = -asin(max(-1., min(1., 2*(w*y-z*x))))
    cr, sr = cos(roll), sin(roll)
    cp, sp = cos(pitch), sin(pitch)
    vis, u, v, size, age = o[22:27]
    left = -.65*u*cr - .477*v*sr
    up = -.65*u*sr + .477*v*cr
    forward = cp - up*sp
    az = atan2(left, forward)
    el = atan2(sp + up*cp, hypot(left, forward))
    return np.array([
        roll, cr-1., 3*pitch, o[13]/5, o[14]/4, o[15]/3,
        (o[2]-50)/28, o[5]/8, (o[16]-21)/6, (initial_speed-22)/4,
        vis, 4*az*vis, 6*el*vis, 4*left, 6*up, 2*u, 2*v,
        size, age, o[27], o[28], o[29], o[30], o[31],
    ], np.float32)


def linear(w, x, b):
    return np.einsum('ij,j->i', w, x) + b


class Policy:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.w = {k: f[k] for k in f.files}
        self.h = None

    def __call__(self, obs, reset=False):
        w = self.w
        if reset or self.h is None:
            self.h = np.zeros(w['gru.weight_hh_l0'].shape[1], np.float32)
            self.initial_speed = float(obs[16])
        x = features(obs, self.initial_speed)
        e = np.tanh(linear(w['enc.weight'], x, w['enc.bias']))
        a = linear(w['gru.weight_ih_l0'], e, w['gru.bias_ih_l0']).reshape(3, -1)
        b = linear(w['gru.weight_hh_l0'], self.h, w['gru.bias_hh_l0']).reshape(3, -1)
        r, z = .5 + .5*np.tanh(.5*(a[:2]+b[:2]))
        n = np.tanh(a[2] + r*b[2])
        self.h = n + z*(self.h-n)
        q = np.concatenate((e, self.h))
        d = np.tanh(linear(w['dec.weight'], q, w['dec.bias']))
        action = np.tanh(linear(w['head.weight'], d, w['head.bias']))
        action[2:] = .5 + .5*action[2:]
        return action


class FighterSubmission:
    model_name = "Astra 6.3"

    def load_policy(self):
        return Policy(Path(__file__).resolve().parent / 'weights' / 'fighter.npz')

