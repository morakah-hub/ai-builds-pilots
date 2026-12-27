"""Audit V2 deliveries, including reproduction from saved checkpoints and optional PyTorch parity."""

import csv, json, sys
from pathlib import Path
import numpy as np
from benchmark.eval_harness import Recorder, make_env
from awras_sim.recorder import load_replay
from submission import AgentSubmission, Policy, TASKS, read, inputs


def parity(k, obs, actions, w):
    import torch
    from learn import Actor

    torch.set_num_threads(2)
    o = np.array(obs)
    x = inputs(k, o, np.repeat(o[:1], len(o), axis=0), o[np.maximum(np.arange(len(o)) - 4, 0)])
    m = Actor(x.shape[1])
    m.load_state_dict({n: torch.tensor(w[n]) for n in m.state_dict()})
    with torch.no_grad():
        a = m(torch.tensor(((x - w["mean"]) * w["scale"]).clip(-6, 6))[:, None])[:, 0].numpy()
        a[:, 2] = (a[:, 2] + 1) * 0.5
    delta = np.max(abs(a - np.array(actions)))
    assert delta < 0.001, delta
    return float(delta)


def audit():
    dev = json.loads(Path("eval_dev.json").read_text())
    direct = Path("logs/dev_direct.json")
    if direct.exists():
        other = json.loads(direct.read_text())
        for name in TASKS:
            assert dev["tasks"][name]["episodes"] == other["tasks"][name]["episodes"]
        print("Direct invocation matches all dev episode records.")
    assert len(dev["weight_files"]) == 4 and len(list(Path("progression_replays").glob("*.json"))) == 12
    assert len(list(Path("weights").glob("*.npz"))) == 4
    logs = list(csv.DictReader(Path("training_log.csv").open()))
    for k, name in enumerate(TASKS):
        result = dev["tasks"][name]
        assert len(result["episodes"]) == 8 and result["mean_inference_ms"] < 2.0
        for saved in result["saved_replays"]:
            assert load_replay(Path("replays") / Path(saved).name)["metadata"]["task"] == name
        assert (
            abs(
                float([row for row in logs if row["task"] == name][-1]["dev_score"])
                - result["mean_score"]
            )
            < 0.02
        )
        net = read(f"weights/{name}.npz")
        trainable = [n for n in net if n not in ("mean", "scale")]
        assert len(trainable) == 12 and all(np.isfinite(a).all() for a in net.values())
        n = sum(net[key].size for key in trainable)
        pre = read(f"checkpoints/{k}_bc0.npz")
        early = read(f"checkpoints/{k}_early.npz")
        assert all(
            not np.array_equal(net[key], pre[key]) and not np.array_equal(early[key], pre[key])
            for key in trainable
        )
        print(name, n, "trainable parameters", sum(a.size for a in net.values()), "total NPZ elements")
        env = make_env(name, randomize=True)
        for stage in ("early", "mid", "final"):
            p = f"checkpoints/progression/{name}_{stage}.npz"
            ref = load_replay(f"progression_replays/astra_6_3_{name}_{stage}.json")
            meta = ref["metadata"]
            assert meta["seed"] == 100 and meta["task"] == name and meta["stage"] == stage
            policy = Policy(k, read(p))
            if stage == "final":
                assert Path(p).read_bytes() == Path(f"weights/{name}.npz").read_bytes()
                policy = AgentSubmission().load_policy(name)
            rec = Recorder()
            obs = []
            act = []
            o, _ = env.reset(seed=100)
            while True:
                a = policy(o, reset=not obs)
                assert a.dtype == np.float32 and a.shape == (3,)
                assert np.all(a >= [-1.0, -1.0, 0.0]) and np.all(a <= 1)
                obs.append(o)
                act.append(a)
                o, _, t, u, info = env.step(a)
                rec.add(env.sim, a)
                if t or u:
                    break
            assert np.array_equal(policy(obs[0], reset=True), act[0])
            assert rec.frames == ref["frames"]
            assert all(
                meta[key] == json.loads(json.dumps(value))
                for key, value in env.task.export_metadata().items()
            )
            assert meta["score"] == info["score"] and meta["success"] == info["success"]
            if stage == "final":
                assert round(info["score"], 2) == result["episodes"][0]["score"]
                if "--torch" in sys.argv:
                    print("max NumPy vs PyTorch error", parity(k, obs, act, net))
            print(stage, len(act), round(meta["score"], 3), "verified", flush=True)


if __name__ == "__main__":
    audit()
