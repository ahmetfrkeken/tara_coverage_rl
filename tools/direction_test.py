"""Yön bulma testi (teşhis): ağ, uzaktaki en yakın hedefin yönünü gözlemden çıkarabiliyor mu?

RL yok. Komşusunda yeni hücre olmayan (d ≥ 2) durumlar toplanır ve ajanın ağıyla aynı ağa
(egosentrik dueling CNN) doğru yön doğrudan öğretilir (cevap anahtarı: BFS kısa yolunun ilk adımı;
birden çok doğru yön varsa hepsi doğru sayılır). Üç gözlem karşılaştırılır:

    5k      : şimdiki 5 kanal
    6k      : + uzaklık kanalı, B koşusundaki gibi (komşu farkı 4/255 ≈ 0,016)
    6k_guclu: + robota göre uzaklık farkı, clip((d_robot − d) / 4, −1, 1) (komşu farkı 0,25)

Ölçümler: (1) görülmemiş haritalarda doğru yön oranı, (2) RL ajanının (A koşusu) kendi
durumlarında aynı oran, (3) "yeni komşu varsa ona git, yoksa ağın dediği yöne" kuralıyla
20 doğrulama haritasında tam kapsama oranı. Dondurulmuş test haritaları kullanılmaz.

Veri bir kez toplanıp --out içine kaydedilir; parçalar paralel çalıştırılabilir:

    python tools/direction_test.py --part veri
    python tools/direction_test.py --part 5k          # 6k, 6k_guclu, referans ile aynı anda
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.d3qn_agent import D3QNAgent                                          # noqa: E402
from agents.networks import DuelingQNetwork                                      # noqa: E402
from envs.grid_coverage_env import ACTIONS, GridCoverageEnv, distance_field, distance_plane  # noqa: E402
from train import make_validation_set                                            # noqa: E402

VARIANTS = ("5k", "6k", "6k_guclu")
BINS = ((2, 4), (5, 9), (10, 999))
TRAIN_SEED, TEST_SEED, AGENT_SEED = 1_000_000, 2_000_000, 3_000_000


def obs_field(obs):
    return distance_field(obs[0] < 0.5, obs[2] > 0.5, obs[3] > 0.5)


def label(field, pos, mask):
    """(d, doğru yönler): komşunun uzaklığı d − 1 ise o yön doğrudur."""
    d = int(field[pos])
    good = np.zeros(4, dtype=bool)
    for a, (dy, dx) in enumerate(ACTIONS):
        if mask[a]:
            good[a] = field[pos[0] + dy, pos[1] + dx] == d - 1
    return d, good


def new_neighbours(env, mask):
    y, x = env.pos
    return [a for a, (dy, dx) in enumerate(ACTIONS) if mask[a] and not env.covered[y + dy, x + dx]]


def pack(obs, field, mask, good, d):
    return obs[:5].astype(np.uint8), field.astype(np.int16), mask, good, d


def collect_map(seed):
    """Bir haritada kısmen rastgele bir gezginle d ≥ 2 durumları toplar. Boşlukta %50 kısa yolu
    izler, %50 rastgele yürür: hem yaklaşan hem uzaklaşan durumlar görülür."""
    rng = np.random.default_rng(seed)
    env = GridCoverageEnv(size=20)
    obs, _ = env.reset(seed=seed)
    out, follow = [], True
    while True:
        mask = env.action_masks()
        new = new_neighbours(env, mask)
        if new:
            a = int(rng.choice(new))
            follow = rng.random() < 0.5
        else:
            field = obs_field(obs)
            d, good = label(field, env.pos, mask)
            if rng.random() < 0.5:
                out.append(pack(obs, field, mask, good, d))
            if rng.random() < 0.1:
                follow = not follow
            a = int(rng.choice(np.flatnonzero(good if follow else mask)))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            return out


def stack(rows, limit, rng):
    if len(rows) > limit:
        rows = [rows[i] for i in rng.choice(len(rows), limit, replace=False)]
    keys = ("obs", "field", "mask", "good", "d")
    return {k: np.stack([r[i] for r in rows]) for i, k in enumerate(keys)}


def collect(seed0, n_maps, limit, procs):
    with mp.get_context("spawn").Pool(procs) as pool:
        rows = [r for m in pool.imap_unordered(collect_map, range(seed0, seed0 + n_maps), chunksize=8)
                for r in m]
    return stack(rows, limit, np.random.default_rng(seed0))


def make_input(variant, obs, field):
    """(B, 5, H, W) uint8 + (B, H, W) uzaklık → ağ girdisi (float32)."""
    x = obs.astype(np.float32)
    if variant == "5k":
        return x
    if variant == "6k":
        extra = distance_plane(field)
    else:
        b = len(obs)
        robot = obs[:, 4].reshape(b, -1).argmax(1)
        d = field.reshape(b, -1)[np.arange(b), robot][:, None, None]
        extra = np.where(field >= 0, np.clip((d - field) / 4.0, -1, 1), -1).astype(np.float32)
    return np.concatenate([x, extra[:, None]], axis=1)


def predict(net, variant, data, device, bs=1024):
    out = []
    with torch.no_grad():
        for i in range(0, len(data["d"]), bs):
            x = torch.from_numpy(make_input(variant, data["obs"][i:i + bs], data["field"][i:i + bs])).to(device)
            q = net(x).cpu().numpy()
            out.append(np.where(data["mask"][i:i + bs], q, -np.inf).argmax(1))
    return np.concatenate(out)


def score(pred, data):
    ok = data["good"][np.arange(len(pred)), pred]
    res = {"hepsi": float(ok.mean())}
    for lo, hi in BINS:
        m = (data["d"] >= lo) & (data["d"] <= hi)
        res[f"d{lo}-{hi}" if hi < 999 else f"d{lo}+"] = float(ok[m].mean()) if m.any() else None
    return res


def chance(data):
    p = data["good"].sum(1) / data["mask"].sum(1)
    res = {"hepsi": float(p.mean())}
    for lo, hi in BINS:
        m = (data["d"] >= lo) & (data["d"] <= hi)
        res[f"d{lo}-{hi}" if hi < 999 else f"d{lo}+"] = float(p[m].mean()) if m.any() else None
    return res


def load_agent(run, device):
    st = torch.load(Path(run) / "best.pt", map_location=device, weights_only=False)
    ag = D3QNAgent(tuple(st["obs_shape"]), n_actions=4, device=device, egocentric=True)
    ag.online.load_state_dict(st["online"])
    ag.online.eval()
    return ag


def collect_agent(agent, n_maps, limit):
    """RL ajanının (5 kanal, ε = 0,05) kendi gezdiği d ≥ 2 durumları; döngü tekrarlarını
    azaltmak için her ortamdan 10 adımda bir örnek alınır."""
    rng = np.random.default_rng(AGENT_SEED)
    envs = [GridCoverageEnv(size=20) for _ in range(n_maps)]
    obs = [e.reset(seed=AGENT_SEED + i)[0] for i, e in enumerate(envs)]
    active, rows, t = list(range(n_maps)), [], 0
    while active:
        masks = [envs[i].action_masks() for i in active]
        if t % 10 == 0:
            for i, m in zip(active, masks):
                if not new_neighbours(envs[i], m):
                    f = obs_field(obs[i])
                    d, good = label(f, envs[i].pos, m)
                    rows.append(pack(obs[i], f, m, good, d))
        acts = agent.act_batch(np.stack([obs[i] for i in active]), np.stack(masks), 0.05, rng)
        still = []
        for i, a in zip(active, acts):
            obs[i], _, term, trunc, _ = envs[i].step(int(a))
            if not (term or trunc):
                still.append(i)
        active, t = still, t + 1
    return stack(rows, limit, rng)


def rollout(direction, val_set, eps=0.05, seed=0):
    """Yeni komşu varsa rastgele birine, yoksa direction(data) yönüne git. ε = 0,05."""
    rng = np.random.default_rng(seed)
    envs = [GridCoverageEnv(size=20) for _ in val_set]
    obs = [e.reset(options={"grid": g, "start": s})[0] for e, (g, s) in zip(envs, val_set)]
    active, res = list(range(len(envs))), [None] * len(envs)
    while active:
        acts, ask, rows = {}, [], []
        for i in active:
            mask = envs[i].action_masks()
            new = new_neighbours(envs[i], mask)
            if rng.random() < eps:
                acts[i] = int(rng.choice(np.flatnonzero(mask)))
            elif new:
                acts[i] = int(rng.choice(new))
            else:
                f = obs_field(obs[i])
                d, good = label(f, envs[i].pos, mask)
                ask.append(i)
                rows.append(pack(obs[i], f, mask, good, d))
        if ask:
            for i, a in zip(ask, direction(stack(rows, len(rows), rng))):
                acts[i] = int(a)
        still = []
        for i in active:
            obs[i], _, term, trunc, info = envs[i].step(acts[i])
            if term or trunc:
                res[i] = info
            else:
                still.append(i)
        active = still
    return {"kapsama": float(np.mean([r["coverage"] for r in res])),
            "basari": float(np.mean([r["success"] for r in res])),
            "adim": float(np.mean([r["steps"] for r in res]))}


def train_variant(variant, train, tests, updates, batch, lr, device, seed, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = DuelingQNetwork(in_channels=5 if variant == "5k" else 6, size=20, n_actions=4,
                          egocentric=True).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n, t0, curve = len(train["d"]), time.time(), []
    sub = {k: v[:5000] for k, v in train.items()}
    for u in range(1, updates + 1):
        idx = rng.integers(n, size=batch)
        x = torch.from_numpy(make_input(variant, train["obs"][idx], train["field"][idx])).to(device)
        mask = torch.from_numpy(train["mask"][idx]).to(device)
        good = torch.from_numpy(train["good"][idx]).to(device)
        raw = net(x)
        q = raw.masked_fill(~mask, -1e9)
        # Doğru yönlerin toplam olasılığını büyüt. Bu kayıp Q'ların ortak seviyesine duyarsızdır;
        # Adam yuvarlama gürültüsünü büyütüp seviyeyi ~1e6'ya sürüklüyor ve farklar float32'de
        # kayboluyordu. Küçük kare ceza seviyeyi sıfır yakınında tutar.
        loss = (torch.logsumexp(q, 1) - torch.logsumexp(q.masked_fill(~good, -1e9), 1)).mean() \
            + 1e-3 * (raw ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        if u % max(1, updates // 10) == 0:
            net.eval()
            row = {"adim": u, "egitim": score(predict(net, variant, sub, device), sub)["hepsi"],
                   **{k: score(predict(net, variant, d, device), d) for k, d in tests.items()}}
            net.train()
            curve.append(row)
            el = time.time() - t0
            log(f"  {variant:9s} {u:6d}/{updates} (%{100 * u // updates}) | doğru yön: eğitim {row['egitim']:.3f} "
                f"yeni harita {row['yeni']['hepsi']:.3f} ajan durumları {row['ajan']['hepsi']:.3f} "
                f"| en büyük |Q| {raw.abs().max().item():.0f} "
                f"| kalan ~{el / u * (updates - u):.0f} s")
    net.eval()
    return net, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/direction_test")
    ap.add_argument("--train-maps", type=int, default=3000)
    ap.add_argument("--train-states", type=int, default=200_000)
    ap.add_argument("--test-states", type=int, default=10_000)
    ap.add_argument("--updates", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--part", required=True, choices=("veri", "referans") + VARIANTS)
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()

    def log(s):
        print(s, flush=True)

    if a.part == "veri":
        agent = load_agent("runs/pilot20_A_g1", device)
        for name, data in (("egitim", collect(TRAIN_SEED, a.train_maps, a.train_states, a.procs)),
                           ("yeni", collect(TEST_SEED, max(20, a.train_maps // 10), a.test_states, a.procs)),
                           ("ajan", collect_agent(agent, 100, a.test_states))):
            np.savez(out / f"{name}.npz", **data)
            log(f"{name}: {len(data['d']):,} durum | {time.time() - t0:.0f} s")
        return

    tests = {k: dict(np.load(out / f"{k}.npz")) for k in ("yeni", "ajan")}
    val = make_validation_set({"eval_maps": 20, "fixed_map": False, "size": 20,
                               "rho_choices": [0.1, 0.2, 0.3], "styles": ["debris", "rooms", "collapsed"]})

    def measure(net, v):
        r = {k: score(predict(net, v, d, device), d) for k, d in tests.items()}
        r["gezinti"] = rollout(lambda d: predict(net, v, d, device), val)
        return r

    res = {"args": vars(a)}
    if a.part == "referans":
        rand = np.random.default_rng(12345)
        res["sans"] = {k: chance(d) for k, d in tests.items()}
        res["RL_A"] = measure(load_agent("runs/pilot20_A_g1", device).online, "5k")
        res["RL_B"] = measure(load_agent("runs/pilot20_B_g1_dist", device).online, "6k")
        res["bfs"] = {"gezinti": rollout(lambda d: d["good"].argmax(1), val)}
        res["rastgele_yon"] = {"gezinti": rollout(
            lambda d: np.array([rand.choice(np.flatnonzero(m)) for m in d["mask"]]), val)}
    else:
        train = dict(np.load(out / "egitim.npz"))
        net, res["egri"] = train_variant(a.part, train, tests, a.updates, a.batch, a.lr, device, a.seed, log)
        torch.save(net.state_dict(), out / f"{a.part}.pt")
        res["sonuc"] = measure(net, a.part)
    for k, v in res.items():
        if k not in ("args", "egri"):
            log(f"{k}: {v}")
    (out / f"sonuc_{a.part}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"{a.part} bitti: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
