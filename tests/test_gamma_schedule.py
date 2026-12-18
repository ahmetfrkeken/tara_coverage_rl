"""γ takvimi (--gamma-schedule): γ eğitim boyunca G0'dan G1'e doğrusal artar ve hedefte o anki γ kullanılır."""
import numpy as np
import pytest
import torch

from agents import D3QNAgent
from train import gamma_at, parse_args, train
from tests.test_agent import SMALL


def test_gamma_at():
    s = [0.9, 0.99, 100, 400]
    assert gamma_at(s, 0) == 0.9 and gamma_at(s, 100) == 0.9
    assert gamma_at(s, 250) == pytest.approx(0.945)
    assert gamma_at(s, 400) == pytest.approx(0.99) and gamma_at(s, 10_000) == pytest.approx(0.99)
    assert vars(parse_args(["--gamma-schedule", "0.9", "0.99", "1e5", "4e5"]))["gamma_schedule"] == [
        0.9, 0.99, 100000.0, 400000.0]


def _batch(rng, discount):
    n = 8
    return {"obs": rng.integers(0, 2, (n, 5, 8, 8)).astype(np.float32),
            "next_obs": rng.integers(0, 2, (n, 5, 8, 8)).astype(np.float32),
            "actions": rng.integers(0, 4, n), "rewards": rng.normal(size=n).astype(np.float32),
            "terminated": np.zeros(n, np.float32), "next_masks": np.ones((n, 4), bool),
            "discounts": np.full(n, discount, np.float32), "weights": np.ones(n, np.float32)}


def _loss(gamma, dynamic, discount):
    torch.manual_seed(0)
    agent = D3QNAgent((5, 8, 8), device="cpu", gamma=gamma)
    agent.dynamic_gamma = dynamic
    loss, _ = agent.update(_batch(np.random.default_rng(0), discount))
    return loss


def test_dynamic_gamma_uses_current_gamma():
    """dynamic_gamma açıkken hafızadaki indirim yok sayılır, agent.gamma kullanılır."""
    ref = _loss(0.99, dynamic=False, discount=0.5)
    assert _loss(0.5, dynamic=True, discount=0.99) == pytest.approx(ref)
    assert _loss(0.9, dynamic=True, discount=0.5) != pytest.approx(ref)


def test_train_with_gamma_schedule(tmp_path):
    res = train({**SMALL, "gamma_schedule": [0.5, 0.9, 100, 400], "out": str(tmp_path / "g")},
                verbose=False)
    assert res["agent"].dynamic_gamma and res["agent"].gamma == pytest.approx(0.9)


def test_gamma_schedule_rejects_n_step(tmp_path):
    with pytest.raises(ValueError):
        train({**SMALL, "n_step": 3, "gamma_schedule": [0.5, 0.9, 100, 400],
               "out": str(tmp_path / "x")}, verbose=False)
