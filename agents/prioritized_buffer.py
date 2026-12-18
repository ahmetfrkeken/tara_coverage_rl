"""Öncelikli deneyim tekrarı (Schaul vd., 2016 — orantılı sürüm).

    p_i  = |δ_i| + ε_PER
    P(i) = p_i^α / Σ_k p_k^α
    w_i  = (N · P(i))^(−β) / max_{j ∈ parti} w_j

Normalizasyon partideki en büyük ağırlıkla yapılır (Dopamine vb. ile aynı). Tüm hafıza
üzerinden normalize etmek (min-tree ile) bu ortamda öğrenmeyi durduruyordu: deterministik
geçişlerin çoğu çabuk öğrenilip TD hatası ~0'a iniyor, önceliği ε_PER'e düşüyor ve bu tek
geçiş tüm ağırlıkları ~0,003'e çekiyordu (8×8 denemesinde ölçüldü; etkin öğrenme oranı ~300 kat küçük).

Yeni deneyim o ana kadarki en yüksek öncelikle eklenir, böylece en az bir kez örneklenir.
Örnekleme katmanlıdır: toplam öncelik B eşit dilime bölünür, her dilimden bir örnek.
"""
from __future__ import annotations

import numpy as np

from .sum_tree import SumTree
from .uniform_buffer import UniformReplayBuffer


class PrioritizedReplayBuffer(UniformReplayBuffer):
    prioritized = True

    def __init__(self, capacity: int, obs_shape: tuple, n_actions: int = 4,
                 alpha: float = 0.6, eps: float = 1e-6):
        super().__init__(capacity, obs_shape, n_actions)
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.sum_tree = SumTree(self.capacity)
        self.max_priority = 1.0  # ham öncelik (α uygulanmamış)

    def add(self, obs, action, reward, next_obs, terminated, next_mask, discount: float) -> int:
        i = super().add(obs, action, reward, next_obs, terminated, next_mask, discount)
        self.sum_tree.update(i, self.max_priority ** self.alpha)
        return i

    def sample(self, batch_size: int, rng: np.random.Generator, beta: float = 0.4) -> dict:
        if self.size == 0:
            raise ValueError("Hafıza boş")
        total = self.sum_tree.total
        segment = total / batch_size
        values = (np.arange(batch_size) + rng.random(batch_size)) * segment
        values = np.minimum(values, np.nextafter(total, 0.0))
        # Kayan nokta hatasıyla boş bir yaprağa düşülürse son dolu yaprağa kırp
        idx = np.minimum(self.sum_tree.find(values), self.size - 1)

        probs = self.sum_tree.get(idx) / total
        weights = (self.size * probs) ** (-beta)
        return self._batch(idx, weights / weights.max())

    def update_priorities(self, idx, td_errors) -> None:
        priorities = np.abs(np.asarray(td_errors, dtype=np.float64)) + self.eps
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self.sum_tree.update(idx, priorities ** self.alpha)

    def state_dict(self) -> dict:
        state = super().state_dict()
        state.update(alpha=self.alpha, eps=self.eps, max_priority=self.max_priority,
                     sum_tree=self.sum_tree.state_dict())
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        self.alpha, self.eps = float(state["alpha"]), float(state["eps"])
        self.max_priority = float(state["max_priority"])
        self.sum_tree.load_state_dict(state["sum_tree"])
