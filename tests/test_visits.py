"""Ziyaret kanalı ve ziyaretle büyüyen tekrar cezası (döngüden çıkma)."""
import numpy as np
import pytest
import torch

from agents import D3QNPolicy
from envs import GridCoverageEnv
from train import train

ROW = np.ones((5, 5), np.uint8)
ROW[2, :] = 0


def test_revisit_penalty_grows_and_saturates():
    grow, flat = GridCoverageEnv(size=5, revisit_growth=True), GridCoverageEnv(size=5)
    for e in (grow, flat):
        e.reset(seed=0, options={"grid": ROW, "start": (2, 1)})
        e.max_steps = 10_000
    assert grow.step(3)[1] == pytest.approx(0.99)            # yeni hücre: ceza yok
    flat.step(3)
    # Sola, sağa...: iki hücre sırayla 1, 1, 2, 2, 3, 3 ... kez gelinmişken yeniden girilir
    for i in range(30):
        a = 2 if i % 2 == 0 else 3
        assert grow.step(a)[1] == pytest.approx(-0.01 - 0.1 * min(i // 2 + 1, 10))
        assert flat.step(a)[1] == pytest.approx(-0.11)


def test_visit_channel_counts_and_last_position():
    env = GridCoverageEnv(size=20, distance_channel="relative", visit_channel=True)
    plain = GridCoverageEnv(size=20, distance_channel="relative")
    assert env.observation_space.shape == (7, 20, 20)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=3)
    ref, _ = plain.reset(seed=3)
    count = np.zeros((20, 20), int)
    count[env.pos] = 1
    for _ in range(300):
        assert np.array_equal(obs[:6], ref)
        assert np.array_equal(np.rint(obs[6] * 10), np.minimum(count, 10))
        assert np.array_equal(np.rint(obs[6] * 255).astype(np.uint8).astype(np.float32) / 255, obs[6])
        a = int(rng.choice(np.flatnonzero(env.action_masks())))
        obs, _, term, trunc, _ = env.step(a)
        ref, *_ = plain.step(a)
        count[env.pos] += 1
        if term or trunc:
            break
    assert count.max() > 3


@pytest.mark.parametrize("dist", ["relative", None])
def test_trains_resumes_and_policy_rebuilds_same_obs(tmp_path, dist):
    cfg = dict(size=8, fixed_map=True, total_steps=600, learning_starts=100, buffer_size=500,
               batch_size=16, target_update=100, eps_decay_steps=300, eval_every=300, eval_maps=4,
               ckpt_every=10_000, log_every=10_000, device="cpu", seed=5, gamma=0.9, shaping_gamma=1.0,
               stall_limit=20, distance_channel=dist, visit_channel=True, revisit_growth=True,
               egocentric=True)
    full = train({**cfg, "out": str(tmp_path / "full")}, verbose=False)
    part = tmp_path / "part"
    train({**cfg, "out": str(part), "stop_after": 250}, verbose=False)
    resumed = train({}, resume=part, verbose=False)
    assert full["agent"].obs_shape == ((7 if dist else 6), 8, 8)
    for (k, a), (_, b) in zip(full["agent"].online.state_dict().items(),
                              resumed["agent"].online.state_dict().items()):
        assert torch.equal(a, b), k
    assert full["eval_log"] == resumed["eval_log"]

    # 5 kanallı ortamda politika, 7 kanallı ortamın gözleminin aynısını kendisi kurmalı
    pol = D3QNPolicy(part / "best.pt", eps=0.0)
    assert bool(pol.agent.distance_mode) == bool(dist) and pol.agent.visit_channel
    seen = []
    orig = pol.agent.act
    pol.agent.act = lambda x, *a, **k: (seen.append(x), orig(x, *a, **k))[1]
    env5 = GridCoverageEnv(size=8)
    env7 = GridCoverageEnv(size=8, distance_channel=dist or False, visit_channel=True)
    for ep in range(2):                                      # ikinci bölümde sayaç sıfırlanmalı
        o5, _ = env5.reset(seed=ep)
        o7, _ = env7.reset(seed=ep)
        pol.reset(0)
        for _ in range(25):
            a = pol.act(o5)
            assert np.array_equal(seen[-1], o7)
            o5, _, term, trunc, _ = env5.step(a)
            o7, *_ = env7.step(a)
            if term or trunc:
                break
