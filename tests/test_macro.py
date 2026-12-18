"""Makro eylem ("en yakın hedefe git"): ortam, maske, SMDP ödülü, politika tarafında açılım, devam."""
import copy

import numpy as np
import torch

from agents import D3QNPolicy, mask_from_obs
from envs import GridCoverageEnv
from envs.grid_coverage_env import MACRO, macro_next_action, nearest_target_distance
from train import train


def _new_neighbor_action(env):
    """Kapsanmamış serbest komşuya giden ilk geçerli eylem (yoksa None)."""
    m = env.action_masks()
    y, x = env.pos
    for a, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        if m[a] and not env.covered[y + dy, x + dx]:
            return a
    return None


def test_macro_mask_matches_obs_and_rule():
    env = GridCoverageEnv(size=20, macro_action=True)
    rng = np.random.default_rng(0)
    for s in range(5):
        obs, _ = env.reset(seed=s)
        for _ in range(150):
            m = env.action_masks()
            assert m.shape == (5,)
            assert np.array_equal(mask_from_obs(obs, macro=True), m)
            assert m[MACRO] == (_new_neighbor_action(env) is None)
            a = int(rng.choice(np.flatnonzero(m)))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break


def test_macro_follows_shortest_path_and_smdp_reward():
    """Makro: k = BFS uzaklığı adım, son adımda yeni hücre; ödül = Σ γ^j r_j (aynı ızgara
    adımlarının tek tek atılmasıyla birebir)."""
    env = GridCoverageEnv(size=20, macro_action=True, potential_shaping=True, gamma=0.9,
                          shaping_gamma=1.0)
    rng = np.random.default_rng(1)
    checked = 0
    for s in range(8):
        env.reset(seed=s)
        for _ in range(300):
            m = env.action_masks()
            if m[MACRO] and rng.random() < 0.5:
                d = nearest_target_distance(env.known, env.grid, env.covered, env.pos)
                twin = copy.deepcopy(env)
                cov0, steps0 = int(env.covered.sum()), env.steps
                _, r, term, trunc, info = env.step(MACRO)
                # Aynı adımları ikiz ortamda tek tek at
                ret, disc, k = 0.0, 1.0, 0
                while k < info["macro_steps"]:
                    a, _ = macro_next_action(twin.known, twin.known & (twin.grid == 1), twin.covered, twin.pos)
                    r1, *_ = twin._move(a)
                    ret += disc * r1
                    disc *= 0.9
                    k += 1
                assert np.isclose(r, ret, atol=1e-9)
                assert twin.pos == env.pos and np.array_equal(twin.covered, env.covered)
                if not trunc:
                    assert info["macro_steps"] == d == env.steps - steps0
                    assert int(env.covered.sum()) == cov0 + 1          # tam bir yeni hücre
                checked += 1
            else:
                valid = np.flatnonzero(m[:4])
                _, _, term, trunc, _ = env.step(int(rng.choice(valid)))
            if term or trunc:
                break
    assert checked > 20


def test_policy_expansion_matches_env_macro(tmp_path):
    """Değerlendirmede (4 eylemli ortam) D3QNPolicy makroyu ızgara adımlarına açar; yol,
    eğitimdeki makrolu ortamla aynı olmalı."""
    train(dict(size=8, fixed_map=True, total_steps=150, learning_starts=50, buffer_size=200,
               batch_size=8, eval_every=150, eval_maps=2, ckpt_every=10_000, log_every=10_000,
               device="cpu", macro_action=True, out=str(tmp_path / "r")), verbose=False)
    pol = D3QNPolicy(tmp_path / "r" / "best.pt", eps=0.0)
    assert pol.macro and pol.agent.n_actions == 5

    def rule(obs, mask, *_):        # makro geçerliyse makro, değilse ilk kapsanmamış komşu
        if mask[MACRO]:
            return MACRO
        h, w = obs.shape[1:]
        y, x = np.unravel_index(int(np.argmax(obs[4])), (h, w))
        for a, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
            if mask[a] and obs[3, y + dy, x + dx] < 0.5:
                return a
        raise AssertionError("makro geçersizken kapsanmamış komşu olmalı")

    pol.agent.act = rule
    for s in range(3):
        env5 = GridCoverageEnv(size=20, macro_action=True)
        env4 = GridCoverageEnv(size=20)
        obs5, _ = env5.reset(seed=s)
        obs4, _ = env4.reset(seed=s)
        pol.reset(s)
        done5 = done4 = False
        while not done5:
            obs5, _, t, tr, _ = env5.step(rule(obs5, env5.action_masks()))
            done5 = t or tr
        while not done4:
            obs4, _, t, tr, _ = env4.step(pol.act(obs4))
            done4 = t or tr
        assert env4.trajectory == env5.trajectory
        assert env4.covered[env4.reachable].all()                   # bu kural haritayı bitirir


def test_resume_exact_with_macro(tmp_path):
    cfg = dict(size=8, fixed_map=True, total_steps=600, learning_starts=100, buffer_size=500,
               batch_size=16, target_update=100, eps_decay_steps=300, eval_every=300, eval_maps=4,
               ckpt_every=10_000, log_every=10_000, device="cpu", seed=7, gamma=0.9,
               shaping_gamma=1.0, stall_limit=30, macro_action=True, egocentric=True)
    full = train({**cfg, "out": str(tmp_path / "full")}, verbose=False)
    part = tmp_path / "part"
    train({**cfg, "out": str(part), "stop_after": 250}, verbose=False)
    resumed = train({}, resume=part, verbose=False)
    for (k, a), (_, b) in zip(full["agent"].online.state_dict().items(),
                              resumed["agent"].online.state_dict().items()):
        assert torch.equal(a, b), k
    assert full["episodes_log"] == resumed["episodes_log"]
    assert full["eval_log"] == resumed["eval_log"]
    # Hafızadaki indirimler γ^k; makro kullanıldıysa k > 1 olanlar da var
    from agents import PrioritizedReplayBuffer
    state = torch.load(sorted((tmp_path / "full").glob("ckpt_*.pt"))[-1], weights_only=False)
    buf = PrioritizedReplayBuffer(500, (5, 8, 8), 5)
    buf.load_state_dict(state["buffer"])
    disc = buf.discounts[:buf.size]
    k = np.log(disc) / np.log(0.9)
    assert np.allclose(k, np.round(k), atol=1e-4) and (np.round(k) >= 1).all()
    assert (np.round(k) > 1).any()
    acts = buf.actions[:buf.size]
    assert (acts == MACRO).any() and (np.round(k)[acts != MACRO] == 1).all()


def test_force_macro_mask_and_no_loops():
    """Katı melez: yeni komşu varken yalnızca ona giden hamleler, yokken yalnızca makro.
    Her karar tam bir yeni hücre kapsar; rastgele kararlarla bile bölüm biter."""
    env = GridCoverageEnv(size=20, force_macro=True)
    assert env.macro_action and env.action_space.n == 5
    rng = np.random.default_rng(3)
    for s in range(4):
        obs, _ = env.reset(seed=s)
        done = False
        while not done:
            m = env.action_masks()
            assert np.array_equal(mask_from_obs(obs, force=True), m)
            y, x = env.pos
            new = [a for a, (dy, dx) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1)))
                   if 0 <= y + dy < 20 and 0 <= x + dx < 20 and not env.covered[y + dy, x + dx]
                   and not (env.known[y + dy, x + dx] and env.grid[y + dy, x + dx])]
            if new:
                assert not m[MACRO] and set(np.flatnonzero(m[:4])) == set(new)
            else:
                assert m[MACRO] and not m[:4].any()
            cov0 = int(env.covered.sum())
            obs, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(m))))
            done = term or trunc
            if not trunc:
                assert int(env.covered.sum()) == cov0 + 1
        assert term and env.covered[env.reachable].all()


def test_force_macro_policy_and_training(tmp_path):
    """Eğitim çalışır, yapılandırma kaydedilir; politika 4 eylemli ortamda katı maskeye uyar
    (makro dışındaki her hamle yeni bir hücreye) ve haritayı bitirir."""
    train(dict(size=8, fixed_map=True, total_steps=200, learning_starts=50, buffer_size=300,
               batch_size=8, eval_every=200, eval_maps=2, ckpt_every=10_000, log_every=10_000,
               device="cpu", force_macro=True, egocentric=True, out=str(tmp_path / "r")), verbose=False)
    pol = D3QNPolicy(tmp_path / "r" / "best.pt", eps=0.05)
    assert pol.force and pol.macro and pol.agent.n_actions == 5
    env = GridCoverageEnv(size=8)                  # model 8×8 eğitildi
    for s in range(3):
        obs, _ = env.reset(seed=s)
        pol.reset(s)
        done = False
        while not done:
            m4 = mask_from_obs(obs, force=True)
            in_macro = pol._in_macro
            a = pol.act(obs)
            if not in_macro and not m4[MACRO]:
                assert m4[a]                           # RL kararı: yalnızca yeni komşu
            obs, _, term, trunc, _ = env.step(a)
            done = term or trunc
        assert term
