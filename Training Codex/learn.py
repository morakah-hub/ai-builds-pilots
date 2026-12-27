"""GRU imitation warm start and dataset aggregation with full backprop through time."""

import sys, time
import numpy as np
import torch
from torch import nn
from submission import TASKS, inputs, Policy, read


class Actor(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Linear(d, 64)
        self.gru = nn.GRU(64, 64)
        self.fc = nn.Linear(128, 96)
        self.deep = nn.Linear(96, 64)
        self.out = nn.Linear(64, 3)

    def forward(self, x):
        z = self.enc(x).tanh()
        h, _ = self.gru(z)
        y = self.fc(torch.cat((z, h), dim=-1)).tanh()
        return self.out(self.deep(y).tanh()).tanh()


def load(k, stage):
    file = np.load(f"data/{k}_{stage}.npz")
    data = file["data"]
    starts = np.repeat(np.cumsum(file["lengths"]) - file["lengths"], file["lengths"])
    o = data[:, :-3]
    x = inputs(k, o, o[starts], o[np.maximum(starts, np.arange(len(o)) - 4)])
    a = data[:, -3:].copy()
    a[:, 2] = a[:, 2] * 2 - 1
    return x, a, starts, o


def train(k, stage, steps, device):
    start = time.perf_counter()
    torch.manual_seed(6197 + k + 100 * stage)
    name = TASKS[k]
    demos = [load(k, i) for i in range(stage + 1)]
    x0, a0, starts, o = demos[0]
    mean = x0.mean(axis=0, dtype=np.float64).astype("f")
    scale = 1.0 / x0.std(axis=0, dtype=np.float64).astype("f").clip(0.04)
    # DAgger oversamples each new, on-policy set.
    if stage:
        demos += demos[1:] * 2
    x = np.vstack([r[0] for r in demos])
    a = np.vstack([r[1] for r in demos])
    offsets = np.cumsum([0] + [len(r[0]) for r in demos])
    starts = np.concatenate([r[2] + off for r, off in zip(demos, offsets)])
    ends = np.repeat(
        np.r_[np.flatnonzero(np.diff(starts)) + 1, len(x)],
        np.diff(np.r_[np.flatnonzero(starts == np.arange(len(x))), len(x)]),
    )
    x = torch.tensor(((x - mean) * scale).clip(-6, 6), device=device)
    a = torch.tensor(a, device=device)
    starts = torch.tensor(starts, device=device, dtype=torch.long)
    ends = torch.tensor(ends, device=device, dtype=torch.long)
    net = Actor(x.shape[1]).to(device)

    def save(file):
        np.savez(
            file,
            mean=mean,
            scale=scale,
            **{n: w.detach().cpu().numpy() for n, w in net.state_dict().items()},
        )

    if stage:
        old = read(f"weights/{name}.npz")
        net.load_state_dict({n: torch.tensor(old[n]) for n in net.state_dict()})
    else:
        save(f"checkpoints/{k}_early.npz")
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.002, weight_decay=0.0005, **({"fused": True} if device == "cuda" else {})
    )
    lr = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.003 if not stage else 0.0011,
        total_steps=steps,
        pct_start=0.1,
        div_factor=5,
        final_div_factor=6,
    )
    batch = 64 if device == "cuda" else 28
    length = 96 if device == "cuda" else 72
    seq = torch.arange(length, device=device)[:, None]
    total = 0.0
    weight = torch.tensor([1.0, 1.5, 0.44], device=device)
    print("begin", k, stage, len(x), sum(p.numel() for p in net.parameters()), flush=True)
    for it in range(1, steps + 1):
        index = torch.randint(0, len(x), (batch,), device=device)
        idx0 = starts[index]
        offset = torch.maximum(idx0, torch.minimum(index - length // 2, ends[index] - length))
        idx = torch.minimum(offset + seq, ends[index] - 1)
        mask = ((seq >= 20) | (offset == idx0)) & (offset + seq < ends[index])
        pred = net(x[idx])
        loss = (((pred - a[idx]) ** 2 * weight).sum(-1) * mask).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        lr.step()
        total = total + loss.detach()
        if it % 100 == 0 or it == steps:
            print(
                "update",
                k,
                stage,
                it,
                round(time.perf_counter() - start, 2),
                round(float(total.item()) / min(100, it), 7),
                flush=True,
            )
            total = 0.0
        if not stage and it == max(1, steps // 8):
            save(f"checkpoints/{k}_mid.npz")
    save(f"checkpoints/{k}_bc{stage}.npz")
    save(f"weights/{name}.npz")
    with torch.no_grad():
        out = net(x[:120, None, :])[:, 0].cpu().numpy()
        out[:, 2] = (out[:, 2] + 1.0) * 0.5
        pol = Policy(k, read(f"weights/{name}.npz"))
        ref = np.array([pol(r) for r in o[:120]])
        print("numpy parity", k, float(np.max(abs(out - ref))), flush=True)
        assert np.max(abs(out - ref)) < 0.003
    print("done", k, stage, round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.30)
        torch.backends.cuda.matmul.allow_tf32 = True
    print(dev, torch.__version__, flush=True)
    for k in map(int, sys.argv[1]):
        train(k, int(sys.argv[2]), int(sys.argv[3]), dev)
