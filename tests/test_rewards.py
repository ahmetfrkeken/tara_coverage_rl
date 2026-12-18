"""--rewards seçeneği: ödül değerleri komut satırından değiştirilebilmeli ve ortama ulaşmalı."""
import argparse
import json

import numpy as np
import pytest
import torch

from envs import GridCoverageEnv
from train import parse_args, parse_rewards, train
from tests.test_agent import SMALL


def test_parse_rewards():
    assert parse_rewards("step=0,revisit=-0.2,complete=100") == {
        "step": 0.0, "revisit": -0.2, "complete": 100.0}
    with pytest.raises(argparse.ArgumentTypeError):
        parse_rewards("adim=0")            # bilinmeyen anahtar
    with pytest.raises(argparse.ArgumentTypeError):
        parse_rewards("step")              # değer yok
    assert vars(parse_args(["--rewards", "step=0"]))["rewards"] == {"step": 0.0}


def test_custom_rewards_change_step_rewards():
    """Şekillendirme kapalı: yeni hücre = new_cell + step, tekrar = revisit + step, son hücre + complete."""
    grid = np.zeros((1, 3), dtype=np.uint8)            # 1×3 koridor: robot ortada
    env = GridCoverageEnv(size=3, rewards={"step": 0.0, "revisit": -0.2, "complete": 100.0},
                          potential_shaping=False)
    env.reset(seed=0, options={"grid": grid, "start": (0, 1)})
    _, r, term, *_ = env.step(2)                       # sol: yeni hücre
    assert r == pytest.approx(1.0) and not term
    _, r, term, *_ = env.step(3)                       # sağ: başlangıç hücresi, tekrar
    assert r == pytest.approx(-0.2) and not term
    _, r, term, *_ = env.step(3)                       # sağ: son hücre, tamamlama
    assert r == pytest.approx(1.0 + 100.0) and term


def test_train_passes_rewards_to_env(tmp_path):
    rewards = {"step": 0.0, "revisit": -0.2, "complete": 100.0}
    res = train({**SMALL, "total_steps": 200, "rewards": rewards, "out": str(tmp_path / "r")},
                verbose=False)
    cfg = json.loads((tmp_path / "r" / "config.json").read_text(encoding="utf-8"))
    assert cfg["rewards"] == rewards
    assert res["step"] == 200
    state = torch.load(sorted((tmp_path / "r").glob("ckpt_*.pt"))[-1], weights_only=False)
    rw = state["env"].rw
    assert (rw.step, rw.revisit, rw.complete, rw.new_cell) == (0.0, -0.2, 100.0, 1.0)
