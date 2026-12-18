import numpy as np
import pytest

from agents import PrioritizedReplayBuffer, SumTree, UniformReplayBuffer


# ----------------------------------------------------------------- sum-tree
@pytest.mark.parametrize("capacity", [1, 2, 5, 8, 13, 1000])
def test_sum_tree_total_and_partial_updates(capacity):
    rng = np.random.default_rng(0)
    t = SumTree(capacity)
    p = rng.random(capacity)
    t.update(np.arange(capacity), p)
    assert t.total == pytest.approx(p.sum())
    # Tek tek ve tekrarlı indekslerle güncelleme
    for _ in range(50):
        i = rng.integers(capacity, size=3)
        v = rng.random(3)
        t.update(i, v)
        for j, val in zip(i, v):
            p[j] = val
        # tekrarlı indekste son değer geçerli
        last = {int(j): val for j, val in zip(i, v)}
        for j, val in last.items():
            p[j] = val
        assert t.total == pytest.approx(p.sum())
        assert np.allclose(t.get(np.arange(capacity)), p)


def test_sum_tree_find_matches_cumsum():
    rng = np.random.default_rng(1)
    cap = 37
    t = SumTree(cap)
    p = rng.random(cap)
    p[[3, 10]] = 0.0                     # sıfır öncelikli yapraklar asla seçilmemeli
    t.update(np.arange(cap), p)
    cum = np.cumsum(p)
    v = rng.random(5000) * p.sum()
    expected = np.searchsorted(cum, v, side="right")
    assert np.array_equal(t.find(v), expected)
    assert not np.isin(t.find(v), [3, 10]).any()


def test_tree_index_bounds():
    with pytest.raises(IndexError):
        SumTree(4).update(4, 1.0)


# ----------------------------------------------------------------- hafıza
OBS_SHAPE = (5, 6, 6)


def _rand_obs(rng):
    return (rng.random(OBS_SHAPE) < 0.3).astype(np.float32)


def _fill(buf, n, rng):
    data = []
    for k in range(n):
        o, o2 = _rand_obs(rng), _rand_obs(rng)
        m = rng.random(4) < 0.7
        buf.add(o, k % 4, float(k), o2, k % 5 == 0, m, 0.99 ** (1 + k % 3))
        data.append((o, k % 4, float(k), o2, k % 5 == 0, m))
    return data


@pytest.mark.parametrize("cls", [UniformReplayBuffer, PrioritizedReplayBuffer])
def test_buffer_roundtrip_and_ring(cls):
    rng = np.random.default_rng(2)
    buf = cls(8, OBS_SHAPE)
    data = _fill(buf, 11, rng)          # 11 > 8: ilk 3 üzerine yazılır
    assert len(buf) == 8 and buf.pos == 3
    b = buf._batch(np.arange(8), np.ones(8))
    for i in range(8):
        k = i + 8 if i < 3 else i       # halka: 0..2 yuvalarında 8..10. deneyimler
        o, a, r, o2, term, m = data[k]
        assert np.array_equal(b["obs"][i], o) and np.array_equal(b["next_obs"][i], o2)
        assert b["actions"][i] == a and b["rewards"][i] == r
        assert b["terminated"][i] == float(term) and np.array_equal(b["next_masks"][i], m)
        assert b["discounts"][i] == np.float32(0.99 ** (1 + k % 3))


def test_per_sampling_proportional_to_priority():
    """Örnekleme olasılıkları p_i^α / Σ p_k^α ile orantılı olmalı."""
    rng = np.random.default_rng(3)
    n = 6
    buf = PrioritizedReplayBuffer(n, OBS_SHAPE, alpha=0.6, eps=1e-6)
    _fill(buf, n, rng)
    td = np.array([0.1, 0.5, 1.0, 2.0, 4.0, 8.0])
    buf.update_priorities(np.arange(n), td)
    p = (np.abs(td) + 1e-6) ** 0.6
    expected = p / p.sum()
    counts = np.zeros(n)
    for _ in range(4000):
        counts += np.bincount(buf.sample(16, rng)["idx"], minlength=n)
    freq = counts / counts.sum()
    assert np.allclose(freq, expected, atol=0.01)


def test_per_importance_weights():
    rng = np.random.default_rng(4)
    n = 5
    buf = PrioritizedReplayBuffer(n, OBS_SHAPE, alpha=0.6)
    _fill(buf, n, rng)
    td = np.array([0.2, 1.0, 3.0, 0.05, 2.0])
    buf.update_priorities(np.arange(n), td)
    beta = 0.4
    batch = buf.sample(32, rng, beta=beta)
    p = (np.abs(td) + buf.eps) ** 0.6
    P = p / p.sum()
    w = (n * P[batch["idx"]]) ** (-beta)
    expected = w / w.max()                     # parti içi normalizasyon
    assert np.allclose(batch["weights"], expected, rtol=1e-5)
    assert batch["weights"].max() == pytest.approx(1.0)


def test_per_tiny_priority_does_not_collapse_weights():
    """TD hatası ~0 olan tek bir geçiş, diğer örneklerin ağırlıklarını sıfıra çekmemeli."""
    rng = np.random.default_rng(7)
    n = 200
    buf = PrioritizedReplayBuffer(n, OBS_SHAPE, alpha=0.6)
    _fill(buf, n, rng)
    td = rng.random(n) + 0.5
    td[0] = 0.0                                 # öncelik ε_PER'e düşer
    buf.update_priorities(np.arange(n), td)
    w = buf.sample(64, rng, beta=0.85)["weights"]
    assert w.mean() > 0.5


def test_per_new_transition_gets_max_priority():
    rng = np.random.default_rng(5)
    buf = PrioritizedReplayBuffer(10, OBS_SHAPE, alpha=0.6)
    _fill(buf, 3, rng)
    buf.update_priorities([0, 1, 2], [0.5, 7.0, 0.1])
    i = buf.add(_rand_obs(rng), 0, 0.0, _rand_obs(rng), False, np.ones(4, bool), 0.99)
    assert buf.sum_tree.get(i) == pytest.approx((7.0 + buf.eps) ** 0.6)


@pytest.mark.parametrize("cls", [UniformReplayBuffer, PrioritizedReplayBuffer])
def test_buffer_state_dict_roundtrip(cls):
    rng = np.random.default_rng(6)
    buf = cls(20, OBS_SHAPE)
    _fill(buf, 13, rng)
    if buf.prioritized:
        buf.update_priorities(np.arange(13), rng.random(13) * 3)
    buf2 = cls(20, OBS_SHAPE)
    buf2.load_state_dict(buf.state_dict())
    r1, r2 = np.random.default_rng(9), np.random.default_rng(9)
    b1, b2 = buf.sample(8, r1), buf2.sample(8, r2)
    for k in b1:
        assert np.array_equal(b1[k], b2[k]), k
