"""2. hafta deneyi: uzaklık kanalı, F'de g = 1 şekillendirme ve durma kesmesi."""
import numpy as np
import pytest
import torch

from agents import PrioritizedReplayBuffer, UniformReplayBuffer, mask_from_obs
from envs import GridCoverageEnv
from envs.grid_coverage_env import add_distance_channel, nearest_target_distance
from train import train


def _rollout_states(env, n_resets=6, max_len=150, seed=0):
    rng = np.random.default_rng(seed)
    for s in range(n_resets):
        obs, _ = env.reset(seed=s)
        yield obs
        for _ in range(int(rng.integers(0, max_len))):
            obs, _, term, trunc, _ = env.step(int(rng.integers(4)))
            yield obs
            if term or trunc:
                break


def test_distance_channel_matches_bfs_and_obs_only_version():
    env = GridCoverageEnv(size=20, distance_channel=True)
    assert env.observation_space.shape == (6, 20, 20)
    for obs in _rollout_states(env):
        assert obs.shape == (6, 20, 20)
        # Robot konumundaki alan değeri tek kaynaklı BFS ile aynı
        d_ref = nearest_target_distance(env.known, env.grid, env.covered, env.pos)
        d = int(env._field[env.pos])
        assert (d if d >= 0 else None) == d_ref
        # Gözlemden hesaplanan kanal ortamınkiyle birebir aynı (yalnızca robotun bilgisi)
        assert np.array_equal(add_distance_channel(obs[:5]), obs)
        # Değerler k/255; hedef hücreler (bilinmeyen ya da kapsanmamış serbest) 1, bilinen engel 0
        assert np.array_equal(np.rint(obs[5] * 255) / 255, obs[5])
        target = (obs[2] < 0.5) & ((obs[0] > 0.5) | (obs[3] < 0.5))
        assert (obs[5][target] == 1).all() and (obs[5][obs[2] > 0.5] == 0).all()
        assert np.array_equal(mask_from_obs(obs), env.action_masks())


def test_potential_unchanged_by_distance_channel():
    """Kanal açıkken şekillendirme ödülü değişmemeli (aynı BFS uzaklığı, alandan okunur)."""
    a = GridCoverageEnv(size=20, potential_shaping=True)
    b = GridCoverageEnv(size=20, potential_shaping=True, distance_channel=True)
    rng = np.random.default_rng(1)
    for s in range(4):
        a.reset(seed=s)
        b.reset(seed=s)
        for _ in range(200):
            act = int(rng.integers(4))
            oa, ra, ta, tra, _ = a.step(act)
            ob, rb, tb, trb, _ = b.step(act)
            assert ra == rb and ta == tb and tra == trb
            assert np.array_equal(oa, ob[:5])
            if ta or tra:
                break


def test_shaping_gamma_one_makes_round_trip_zero():
    """Tek şeritli koridor; robot sınırdan 11 adım uzakta gidip geliyor. γ = 0,9 ile
    g = γ'da gidiş-dönüş artı şekillendirme getiriyordu (d > γ/(1−γ) = 9); g = 1'de toplam tam 0."""
    grid = np.ones((20, 20), np.uint8)
    grid[10, :] = 0
    for g in (1.0, None):
        shaped = GridCoverageEnv(size=20, potential_shaping=True, gamma=0.9, shaping_gamma=g)
        plain = GridCoverageEnv(size=20)
        for e in (shaped, plain):
            e.reset(seed=0, options={"grid": grid, "start": (10, 0)})
        for act in [3] * 12 + [2] * 10:            # sağa 12 (yeni hücre), sola 10 → d = 11
            shaped.step(act)
            plain.step(act)
        extra = []
        for act in (2, 3):                         # uzaklaş (d 11 → 12), yaklaş (12 → 11)
            _, rs, *_ = shaped.step(act)
            _, rp, *_ = plain.step(act)
            extra.append(rs - rp)
        if g == 1.0:
            assert extra[0] == pytest.approx(-1 / 8) and extra[1] == pytest.approx(1 / 8)
            assert abs(sum(extra)) < 1e-9
        else:
            assert extra[0] > 0                    # uzaklaşmak bile ödüllendiriliyordu
            assert sum(extra) == pytest.approx(0.1 * (12 + 11) / 8)


def test_stall_limit_truncates():
    grid = np.zeros((4, 4), np.uint8)
    env = GridCoverageEnv(size=4, stall_limit=5)
    env.reset(seed=0, options={"grid": grid, "start": (0, 0)})
    env.step(3)                                   # yeni hücre → sayaç 0
    trunc = False
    n = 0
    while not trunc:
        _, _, term, trunc, info = env.step(2 if n % 2 == 0 else 3)   # gidip gel
        n += 1
        assert not term
        assert n <= 5
    assert n == 5 and info["steps"] < info["max_steps"]
    # Kapalıyken kesme yok
    env = GridCoverageEnv(size=4)
    env.reset(seed=0, options={"grid": grid, "start": (0, 0)})
    env.step(3)
    for n in range(10):
        _, _, _, trunc, _ = env.step(2 if n % 2 == 0 else 3)
        assert not trunc


@pytest.mark.parametrize("cls", [UniformReplayBuffer, PrioritizedReplayBuffer])
def test_buffer_six_channels_lossless(cls):
    env = GridCoverageEnv(size=20, distance_channel=True)
    buf = cls(50, (6, 20, 20))
    stored = []
    prev = None
    for obs in _rollout_states(env, n_resets=2, max_len=40):
        if prev is not None and len(stored) < 50:      # halka dolmasın: indeks k = k. kayıt
            buf.add(prev, 1, 0.5, obs, False, np.ones(4, bool), 0.9)
            stored.append((prev, obs))
        prev = obs
    n = min(len(stored), 50)
    batch = buf._batch(np.arange(n), np.ones(n, np.float32))
    for k in range(n):
        assert np.array_equal(batch["obs"][k], stored[k][0])
        assert np.array_equal(batch["next_obs"][k], stored[k][1])
    buf2 = cls(50, (6, 20, 20))
    buf2.load_state_dict(buf.state_dict())
    b2 = buf2._batch(np.arange(n), np.ones(n, np.float32))
    assert np.array_equal(b2["obs"], batch["obs"]) and np.array_equal(b2["next_obs"], batch["next_obs"])


def test_resume_exact_with_new_options(tmp_path):
    cfg = dict(size=8, fixed_map=True, total_steps=600, learning_starts=100, buffer_size=500,
               batch_size=16, target_update=100, eps_decay_steps=300, eval_every=300, eval_maps=4,
               ckpt_every=10_000, log_every=10_000, device="cpu", seed=5, gamma=0.9,
               shaping_gamma=1.0, stall_limit=20, distance_channel=True, egocentric=True)
    full = train({**cfg, "out": str(tmp_path / "full")}, verbose=False)
    part = tmp_path / "part"
    train({**cfg, "out": str(part), "stop_after": 250}, verbose=False)
    resumed = train({}, resume=part, verbose=False)
    assert full["agent"].obs_shape == (6, 8, 8)
    for (k, a), (_, b) in zip(full["agent"].online.state_dict().items(),
                              resumed["agent"].online.state_dict().items()):
        assert torch.equal(a, b), k
    assert full["episodes_log"] == resumed["episodes_log"]
    assert full["eval_log"] == resumed["eval_log"]
    # Durma kesmesi eğitimde gerçekten devrede (8×8 sabit haritada ~50 erişilebilir hücre → sınır ~200)
    assert any(e["length"] < 150 and not e["success"] for e in full["episodes_log"])


def test_policy_runs_six_channel_model_on_five_channel_env(tmp_path):
    from agents import D3QNPolicy
    cfg = dict(size=8, fixed_map=True, total_steps=200, learning_starts=50, buffer_size=200,
               batch_size=8, eval_every=200, eval_maps=2, ckpt_every=10_000, log_every=10_000,
               device="cpu", distance_channel=True, out=str(tmp_path / "r"))
    train(cfg, verbose=False)
    pol = D3QNPolicy(tmp_path / "r" / "best.pt", eps=0.0)
    env = GridCoverageEnv(size=8)                  # klasik değerlendirme ortamı: 5 kanal
    obs, _ = env.reset(seed=0)
    pol.reset(0)
    for _ in range(20):
        a = pol.act(obs)
        assert env.action_masks()[a]
        obs, *_ = env.step(a)


# --------------------------------------------------------- belirgin (robota göre) uzaklık kanalı
def test_relative_channel_points_to_target():
    """Komşunun kanaldaki değeri: hedefe yaklaşıyorsa +0,25, uzaklaşıyorsa −0,25, engelde −1."""
    env = GridCoverageEnv(size=20, distance_channel="relative")
    checked = 0
    for obs in _rollout_states(env):
        assert np.array_equal(add_distance_channel(obs[:5], "relative"), obs)
        assert np.array_equal(np.rint(obs[5] * 255).astype(np.uint8).astype(np.float32) / 255, obs[5])
        d = int(env._field[env.pos])
        if d < 1:
            continue
        v = 2 * obs[5] - 1
        assert v[env.pos] == pytest.approx(0, abs=0.005)
        assert np.allclose(v[obs[2] > 0.5], -1)
        for a, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
            if env.action_masks()[a]:
                n = (env.pos[0] + dy, env.pos[1] + dx)
                assert v[n] == pytest.approx((d - env._field[n]) / 4, abs=0.005)
                checked += 1
    assert checked > 100


def test_relative_channel_network_decodes_to_signed():
    from agents.networks import DuelingQNetwork
    torch.manual_seed(0)
    signed = DuelingQNetwork(6, 20, 4, egocentric=True, signed_distance=True)
    plain = DuelingQNetwork(6, 20, 4, egocentric=True)
    plain.load_state_dict(signed.state_dict())
    env = GridCoverageEnv(size=20, distance_channel="relative")
    x = torch.from_numpy(env.reset(seed=0)[0])[None]
    y = x.clone()
    y[:, 5] = 2 * y[:, 5] - 1
    assert torch.allclose(signed(x), plain(y))
    assert not torch.allclose(signed(x), plain(x))


def test_relative_channel_trains_resumes_and_runs_as_policy(tmp_path):
    from agents import D3QNPolicy
    cfg = dict(size=8, fixed_map=True, total_steps=600, learning_starts=100, buffer_size=500,
               batch_size=16, target_update=100, eps_decay_steps=300, eval_every=300, eval_maps=4,
               ckpt_every=10_000, log_every=10_000, device="cpu", seed=5, gamma=0.9,
               shaping_gamma=1.0, stall_limit=20, distance_channel="relative", egocentric=True)
    full = train({**cfg, "out": str(tmp_path / "full")}, verbose=False)
    part = tmp_path / "part"
    train({**cfg, "out": str(part), "stop_after": 250}, verbose=False)
    resumed = train({}, resume=part, verbose=False)
    for (k, a), (_, b) in zip(full["agent"].online.state_dict().items(),
                              resumed["agent"].online.state_dict().items()):
        assert torch.equal(a, b), k
    assert full["eval_log"] == resumed["eval_log"]
    pol = D3QNPolicy(part / "best.pt", eps=0.0)
    assert pol.agent.distance_mode == "relative" and pol.agent.online.signed_distance
    env = GridCoverageEnv(size=8)
    obs, _ = env.reset(seed=0)
    pol.reset(0)
    for _ in range(20):
        a = pol.act(obs)
        assert env.action_masks()[a]
        obs, *_ = env.step(a)
