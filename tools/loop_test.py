"""Döngü testi (teşhis): eğitilmiş ajan, gittiği yeri hatırlatan bir cezayla döngüden çıkıyor mu?

Yeniden eğitim yok. Karar: argmax_a Q(s, a) − beta · (a'nın götürdüğü hücreye şimdiye kadarki ziyaret
sayısı), ε = 0,05. Karşılaştırma: RL'siz "en az gidilen komşu" kuralı ve Açgözlü sınır (aynı ε).
Haritalar: --maps val (eğitimdeki 20 doğrulama haritası) ya da yeni (hiçbir seçimde kullanılmamış
tohumlar). Dondurulmuş test haritaları kullanılmaz.

    python tools/loop_test.py runs/pilot20_H_rel --maps yeni
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.d3qn_agent import D3QNAgent                              # noqa: E402
from baselines.classical import GreedyFrontier                        # noqa: E402
from envs.grid_coverage_env import ACTIONS, GridCoverageEnv           # noqa: E402
import train as T                                                     # noqa: E402

NEW_SEED = 7_000_000


def maps(kind, size, n):
    cfg = {"eval_maps": n, "fixed_map": False, "size": size, "rho_choices": [0.1, 0.2, 0.3],
           "styles": ["debris", "rooms", "collapsed"]}
    old = T.VAL_SEED
    try:
        if kind == "yeni":
            T.VAL_SEED = NEW_SEED
        return T.make_validation_set(cfg)
    finally:
        T.VAL_SEED = old


def run(choose, val, size, channel, repeats, eps=0.05, seed=0, visit=False):
    """choose(obs listesi, maskeler, ortamlar, sayaçlar) → eylemler; tüm bölümler birlikte yürür."""
    rng = np.random.default_rng(seed)
    envs, obs, cnt = [], [], []
    for _ in range(repeats):
        for g, s in val:
            e = GridCoverageEnv(size=size, distance_channel=channel, visit_channel=visit)
            obs.append(e.reset(options={"grid": g, "start": s})[0])
            c = np.zeros((size, size))
            c[e.pos] = 1
            envs.append(e)
            cnt.append(c)
    active = list(range(len(envs)))
    while active:
        masks = np.stack([envs[i].action_masks() for i in active])
        acts = choose([obs[i] for i in active], masks, [envs[i] for i in active], [cnt[i] for i in active], rng)
        still = []
        for j, i in enumerate(active):
            a = int(rng.choice(np.flatnonzero(masks[j]))) if rng.random() < eps else int(acts[j])
            obs[i], _, term, trunc, _ = envs[i].step(a)
            cnt[i][envs[i].pos] += 1
            if not (term or trunc):
                still.append(i)
        active = still
    info = [e._info() for e in envs]
    return {k: round(float(np.mean([x[v] for x in info])), 3)
            for k, v in (("kapsama", "coverage"), ("basari", "success"), ("adim", "steps"))}


def visits(mask, env, c):
    y, x = env.pos
    return np.array([c[y + dy, x + dx] if mask[a] else 0.0 for a, (dy, dx) in enumerate(ACTIONS)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--maps", choices=("val", "yeni"), default="val")
    ap.add_argument("--n-maps", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.0, 0.1, 0.3, 1.0])
    a = ap.parse_args()
    cfg = json.loads((Path(a.run) / "config.json").read_text(encoding="utf-8"))
    size, channel = cfg["size"], cfg.get("distance_channel") or False
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    st = torch.load(Path(a.run) / "best.pt", map_location=dev, weights_only=False)
    ag = D3QNAgent(tuple(st["obs_shape"]), 4, dev, egocentric=bool(cfg.get("egocentric")),
                   distance_mode=channel or None, visit_channel=bool(cfg.get("visit_channel")))
    ag.online.load_state_dict(st["online"])
    ag.online.eval()
    val = maps(a.maps, size, a.n_maps)

    def rl(beta):
        def f(obs, masks, envs, cnts, rng):
            q = ag.q_values(np.stack(obs)).astype(float)
            pen = np.stack([visits(m, e, c) for m, e, c in zip(masks, envs, cnts)])
            return np.where(masks, q - beta * pen, -np.inf).argmax(1)
        return f

    def least_visited(obs, masks, envs, cnts, rng):
        pen = np.stack([visits(m, e, c) for m, e, c in zip(masks, envs, cnts)])
        return np.where(masks, -pen + 0.01 * rng.random(pen.shape), -np.inf).argmax(1)

    greedy = GreedyFrontier()
    jobs = [(f"RL, ceza {b}", rl(b), channel, ag.visit_channel) for b in a.betas]
    jobs += [("RL yok, en az gidilen komşu", least_visited, False, False),
             ("Açgözlü sınır", lambda obs, *_: [greedy.act(o) for o in obs], False, False)]
    for name, f, ch, vis in jobs:
        print(f"{Path(a.run).name} | {a.maps} | {name:28s} {run(f, val, size, ch, a.repeats, visit=vis)}", flush=True)


if __name__ == "__main__":
    main()
