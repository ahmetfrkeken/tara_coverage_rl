import numpy as np
import pytest
import torch

from agents import D3QNAgent, DuelingQNetwork, mask_from_obs
from agents.networks import egocentric_view
from envs import GridCoverageEnv
from train import train


def test_network_shapes_and_dueling_identity():
    for size, n_flat in [(20, 1600), (8, 256)]:
        net = DuelingQNetwork(5, size, 4)
        assert net.n_flat == n_flat
        x = torch.rand(3, 5, size, size)
        q = net(x)
        assert q.shape == (3, 4)
        z = net.features(x)
        v, a = net.value(z), net.advantage(z)
        assert torch.allclose(q, v + a - a.mean(1, keepdim=True))


def test_mask_from_obs_matches_env():
    env = GridCoverageEnv(size=20)
    rng = np.random.default_rng(0)
    for s in range(5):
        obs, _ = env.reset(seed=s)
        for _ in range(60):
            assert np.array_equal(mask_from_obs(obs), env.action_masks())
            obs, *_ = env.step(int(rng.integers(4)))


def test_act_respects_mask():
    agent = D3QNAgent((5, 8, 8))
    rng = np.random.default_rng(1)
    obs = np.zeros((5, 8, 8), np.float32)
    obs[4, 0, 0] = 1
    mask = np.array([False, True, False, True])
    for eps in (0.0, 0.5, 1.0):
        acts = {agent.act(obs, mask, eps, rng) for _ in range(200)}
        assert acts <= {1, 3}


def test_double_dqn_target_and_masking():
    """Hedef: y = r + γ(1−term)·Q_target(s', argmax_{geçerli} Q_online(s'))."""
    torch.manual_seed(0)
    agent = D3QNAgent((5, 8, 8), gamma=0.9, lr=0.0)       # lr 0: ağ değişmez, yalnızca td'ye bak
    rng = np.random.default_rng(2)
    B = 6
    batch = {
        "obs": (rng.random((B, 5, 8, 8)) < 0.3).astype(np.float32),
        "next_obs": (rng.random((B, 5, 8, 8)) < 0.3).astype(np.float32),
        "actions": rng.integers(4, size=B),
        "rewards": rng.normal(size=B).astype(np.float32),
        "terminated": np.array([0, 1, 0, 0, 1, 0], np.float32),
        "next_masks": rng.random((B, 4)) < 0.6,
        "weights": np.ones(B, np.float32),
        "discounts": np.array([0.9, 0.9, 0.81, 0.9, 0.729, 0.729], np.float32),  # γ^k (n-adım)
    }
    batch["next_masks"][:, 0] = True
    # Hedef ağı farklı yap ki Double DQN ile ayırt edilebilsin
    with torch.no_grad():
        for p in agent.target.parameters():
            p.add_(0.05 * torch.randn_like(p))
    with torch.no_grad():
        q = agent.online(torch.as_tensor(batch["obs"])).numpy()
        qn_on = agent.online(torch.as_tensor(batch["next_obs"])).numpy()
        qn_tg = agent.target(torch.as_tensor(batch["next_obs"])).numpy()
    qn_on[~batch["next_masks"]] = -np.inf
    a_star = qn_on.argmax(1)
    y = batch["rewards"] + batch["discounts"] * (1 - batch["terminated"]) * qn_tg[np.arange(B), a_star]
    expected_td = y - q[np.arange(B), batch["actions"]]
    _, td = agent.update(batch)
    assert np.allclose(td, expected_td, atol=1e-5)


SMALL = dict(size=8, fixed_map=True, total_steps=600, learning_starts=100, buffer_size=500,
             batch_size=16, target_update=100, eps_decay_steps=300, eval_every=300, eval_maps=4,
             ckpt_every=10_000, log_every=10_000, device="cpu", seed=3)


@pytest.mark.parametrize("method,n_step", [("D3QN-PER", 1), ("D3QN", 1), ("D3QN-PER", 3)])
def test_resume_is_exact(tmp_path, method, n_step):
    """Kesintisiz 600 adım ile (250 adım + kesinti + devam) aynı sonucu vermeli."""
    cfg = {**SMALL, "method": method, "n_step": n_step}
    full = train({**cfg, "out": str(tmp_path / "full")}, verbose=False)
    part = tmp_path / "part"
    train({**cfg, "out": str(part), "stop_after": 250}, verbose=False)
    assert [p.name for p in part.glob("ckpt_*.pt")] == ["ckpt_00000250.pt"]
    resumed = train({}, resume=part, verbose=False)
    # 250 (kesinti), 300 ve 600 (doğrulama) kaydedildi; yalnızca son ikisi tutulur
    assert sorted(p.name for p in part.glob("ckpt_*.pt")) == ["ckpt_00000300.pt", "ckpt_00000600.pt"]
    assert not list(part.glob("*.tmp"))
    assert resumed["step"] == full["step"] == 600
    for (k, a), (_, b) in zip(full["agent"].online.state_dict().items(),
                              resumed["agent"].online.state_dict().items()):
        assert torch.equal(a, b), k
    assert full["episodes_log"] == resumed["episodes_log"]
    assert full["eval_log"] == resumed["eval_log"]
    assert (part / "best.pt").exists() and (part / "final.pt").exists()


def test_n_step_returns(tmp_path):
    """n = 3: geçişlerin indirimi γ³ (bölüm sonunda γ ya da γ²) ve getiri, aynı bölümdeki
    ardışık tek adımlı ödüllerden yeniden hesaplanabilmeli."""
    from agents import UniformReplayBuffer
    g = 0.99
    res = train({**SMALL, "method": "D3QN", "n_step": 3, "total_steps": 450, "potential_shaping": False,
                 "out": str(tmp_path / "n3")}, verbose=False)
    state = torch.load(sorted((tmp_path / "n3").glob("ckpt_*.pt"))[-1], weights_only=False)
    buf = UniformReplayBuffer(SMALL["buffer_size"], (5, 8, 8))
    buf.load_state_dict(state["buffer"])
    disc = buf.discounts[:buf.size]
    assert np.isclose(disc[:, None], [g, g ** 2, g ** 3], atol=1e-6).any(axis=1).all()
    assert np.mean(np.isclose(disc, g ** 3)) > 0.9
    # Ödüller: yeni hücre +1, tekrar −0,1, adım −0,01 → n-adım getiri bu kümelerin indirimli toplamı
    singles = np.array([0.99, -0.11])
    possible = {round(a + g * b + g * g * c, 4) for a in singles for b in singles for c in singles}
    r3 = buf.rewards[:buf.size][np.isclose(disc, g ** 3) & (buf.terminated[:buf.size] == 0)]
    assert len(r3) > 100
    assert all(min(abs(float(x) - v) for v in possible) < 1e-4 for x in r3)


def test_egocentric_view():
    env = GridCoverageEnv(size=20)
    rng = np.random.default_rng(4)
    obs_list = []
    for s in range(6):
        obs, _ = env.reset(seed=s)
        for _ in range(int(rng.integers(0, 40))):
            obs, *_ = env.step(int(rng.integers(4)))
        obs_list.append((obs, env.pos))
    x = torch.as_tensor(np.stack([o for o, _ in obs_list]))
    ego = egocentric_view(x).numpy()
    assert ego.shape == (6, 5, 39, 39)
    for k, (obs, (y, xx)) in enumerate(obs_list):
        assert ego[k, 4, 19, 19] == 1 and ego[k, 4].sum() == 1          # robot ortada
        # Her harita hücresi doğru yere taşınmış: (i, j) → (i − y + 19, j − x + 19)
        assert np.array_equal(ego[k][:, 19 - y:39 - y, 19 - xx:39 - xx], obs)
        # Harita dışı bilinen engel, bilinmeyen değil
        inside = np.zeros((39, 39), bool)
        inside[19 - y:39 - y, 19 - xx:39 - xx] = True
        assert (ego[k, 2][~inside] == 1).all() and (ego[k, 0][~inside] == 0).all()


def test_egocentric_network_shape():
    net = DuelingQNetwork(5, 20, 4, egocentric=True)
    assert net.n_flat == 6400
    assert net(torch.rand(2, 5, 20, 20)).shape == (2, 4)
