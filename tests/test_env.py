import numpy as np
import pytest

from baselines.classical import BASELINES
from envs import GridCoverageEnv, generate_map, largest_free_component, STYLES
from make_test_maps import load_test_maps


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("rho", [0.1, 0.25, 0.4])
def test_generator_exact_rho_and_reachability(style, rho):
    rng = np.random.default_rng(0)
    for _ in range(5):
        g = generate_map(20, rho, style, rng)
        assert g.sum() == round(rho * 400)
        assert largest_free_component(g).sum() >= 0.6 * (400 - g.sum())


def _corridor():
    # 3x4 harita, ortada engel: tüm serbest hücreler bağlı
    return np.array([[0, 0, 0, 0],
                     [0, 1, 1, 0],
                     [0, 0, 0, 0]], dtype=np.uint8)


def test_reset_start_covered_and_sensor_window():
    env = GridCoverageEnv(size=4)
    obs, info = env.reset(options={"grid": _corridor(), "start": (0, 0)})
    assert env.covered[0, 0] and env.covered.sum() == 1
    assert env.known[:2, :2].all() and env.known.sum() == 4      # r=1 -> köşede 2x2
    assert obs.shape == (5, 3, 4)
    # Kanallar tutarlı: her hücre ya bilinmeyen ya bilinen serbest ya bilinen engel
    assert np.allclose(obs[0] + obs[1] + obs[2], 1)
    assert obs[4].sum() == 1 and obs[4, 0, 0] == 1
    assert info["n_reachable"] == 10


def test_collision_keeps_position_and_penalizes():
    env = GridCoverageEnv(size=4)
    env.reset(options={"grid": _corridor(), "start": (0, 0)})
    _, r, *_ , info = env.step(0)  # yukarı -> harita dışı
    assert env.pos == (0, 0) and info["collisions"] == 1 and info["path_length"] == 0
    assert r == pytest.approx(env.rw.step + env.rw.collision)
    env.step(3)                      # sağ -> (0,1)
    _, r, *_ , info = env.step(1)    # aşağı -> engel (1,1)
    assert env.pos == (0, 1) and info["collisions"] == 2


def test_termination_and_revisit():
    env = GridCoverageEnv(size=4)
    env.reset(options={"grid": _corridor(), "start": (0, 0)})
    _, r, *_ = env.step(3)
    assert r == pytest.approx(env.rw.step + env.rw.new_cell)
    _, r, *_ = env.step(2)           # geri dön -> tekrar ziyaret
    assert r == pytest.approx(env.rw.step + env.rw.revisit)
    # Çevreyi dolaş: (0,0)->sağ x3 -> aşağı x2 -> sol x3 -> yukarı (1,0)
    for a in [3, 3, 3, 1, 1, 2, 2, 2]:
        _, r, term, trunc, info = env.step(a)
    assert not term
    _, r, term, trunc, info = env.step(0)
    assert term and info["success"] and info["coverage"] == 1.0
    assert r == pytest.approx(env.rw.step + env.rw.new_cell + env.rw.complete)


def test_truncation_at_step_limit():
    env = GridCoverageEnv(size=4, max_steps_factor=0.5)   # 10 erişilebilir -> 5 adım
    env.reset(options={"grid": _corridor(), "start": (0, 0)})
    for t in range(5):
        _, _, term, trunc, _ = env.step(0)                 # hep duvara çarp
    assert trunc and not term


def test_action_mask():
    env = GridCoverageEnv(size=4)
    env.reset(options={"grid": _corridor(), "start": (0, 1)})
    assert env.action_masks().tolist() == [False, False, True, True]


def test_potential_shaping_runs():
    env = GridCoverageEnv(size=20, potential_shaping=True)
    env.reset(seed=3)
    for _ in range(50):
        _, r, term, trunc, _ = env.step(env.action_space.sample())
        assert np.isfinite(r)
        if term or trunc:
            break


def test_random_maps_reset():
    env = GridCoverageEnv(size=20)
    for s in range(10):
        obs, info = env.reset(seed=s)
        assert info["coverage"] > 0 and obs[4].sum() == 1


@pytest.mark.parametrize("method", ["Boustrophedon", "Açgözlü sınır"])
def test_classical_methods_reach_full_coverage_on_test_maps(method):
    env = GridCoverageEnv(size=20)
    for name, (grid, starts) in load_test_maps().items():
        for k in range(10):
            obs, _ = env.reset(options={"grid": grid, "start": tuple(starts[k])})
            pol = BASELINES[method]()
            pol.reset(k)
            done = False
            while not done:
                obs, _, term, trunc, info = env.step(pol.act(obs))
                done = term or trunc
            assert info["success"], f"{method} {name} başlangıç {k}"
            assert info["collisions"] == 0
