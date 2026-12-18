"""Düzgün dağılımlı deneyim hafızası (PER'siz ablasyon) ve ortak halka depolama.

Gözlemler ikili (0/1) olduğu için np.packbits ile bit düzeyinde saklanır:
5×20×20 = 2000 bit = 250 bayt. 100k deneyim (s ve s') ≈ 50 MB; float32 ile 1,6 GB olurdu.
Bu, checkpoint dosyalarını da küçük tutar.
İlk 5 kanaldan sonraki kanallar (ör. uzaklık kanalı, değerleri k/255) ikili değildir; bunlar
uint8 olarak ayrı dizide kayıpsız saklanır (20×20'de kanal başına 400 bayt).
"""
from __future__ import annotations

import numpy as np

BINARY_CHANNELS = 5


class UniformReplayBuffer:
    prioritized = False

    def __init__(self, capacity: int, obs_shape: tuple, n_actions: int = 4):
        self.capacity = int(capacity)
        self.obs_shape = tuple(obs_shape)
        self.n_actions = n_actions
        c, h, w = self.obs_shape
        self.n_bin = min(c, BINARY_CHANNELS)
        self.n_extra = c - self.n_bin
        self.n_bits = self.n_bin * h * w
        n_bytes = (self.n_bits + 7) // 8
        self.obs = np.zeros((self.capacity, n_bytes), dtype=np.uint8)
        self.next_obs = np.zeros((self.capacity, n_bytes), dtype=np.uint8)
        self._ARRAYS = self._BASE_ARRAYS
        if self.n_extra:
            self.obs_extra = np.zeros((self.capacity, self.n_extra * h * w), dtype=np.uint8)
            self.next_obs_extra = np.zeros((self.capacity, self.n_extra * h * w), dtype=np.uint8)
            self._ARRAYS = self._BASE_ARRAYS + ("obs_extra", "next_obs_extra")
        self.actions = np.zeros(self.capacity, dtype=np.int64)
        self.rewards = np.zeros(self.capacity, dtype=np.float32)
        self.terminated = np.zeros(self.capacity, dtype=np.float32)
        self.next_masks = np.zeros((self.capacity, n_actions), dtype=bool)
        self.discounts = np.zeros(self.capacity, dtype=np.float32)  # γ^k (n-adım getiride k ≤ n)
        self.pos = 0
        self.size = 0

    def __len__(self) -> int:
        return self.size

    # ------------------------------------------------------------ kodlama
    def _encode(self, obs: np.ndarray) -> np.ndarray:
        return np.packbits(np.asarray(obs)[:self.n_bin].reshape(-1) > 0.5)

    def _encode_extra(self, obs: np.ndarray) -> np.ndarray:
        return np.rint(np.asarray(obs)[self.n_bin:].reshape(-1) * 255).astype(np.uint8)

    def _decode(self, packed: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
        n = len(packed)
        h, w = self.obs_shape[1:]
        bits = np.unpackbits(packed, axis=1, count=self.n_bits)
        out = bits.reshape((n, self.n_bin, h, w)).astype(np.float32)
        if self.n_extra:
            ext = extra.reshape((n, self.n_extra, h, w)).astype(np.float32) / 255
            out = np.concatenate([out, ext], axis=1)
        return out

    # ------------------------------------------------------------ ekleme
    def add(self, obs, action, reward, next_obs, terminated, next_mask, discount: float) -> int:
        i = self.pos
        self.obs[i] = self._encode(obs)
        self.next_obs[i] = self._encode(next_obs)
        if self.n_extra:
            self.obs_extra[i] = self._encode_extra(obs)
            self.next_obs_extra[i] = self._encode_extra(next_obs)
        self.actions[i] = int(action)
        self.rewards[i] = float(reward)
        self.terminated[i] = float(terminated)
        self.next_masks[i] = next_mask
        self.discounts[i] = discount
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        return i

    # ------------------------------------------------------------ örnekleme
    def _batch(self, idx: np.ndarray, weights: np.ndarray) -> dict:
        return {
            "obs": self._decode(self.obs[idx], self.obs_extra[idx] if self.n_extra else None),
            "actions": self.actions[idx],
            "rewards": self.rewards[idx],
            "next_obs": self._decode(self.next_obs[idx],
                                     self.next_obs_extra[idx] if self.n_extra else None),
            "terminated": self.terminated[idx],
            "next_masks": self.next_masks[idx],
            "discounts": self.discounts[idx],
            "weights": weights.astype(np.float32),
            "idx": idx,
        }

    def sample(self, batch_size: int, rng: np.random.Generator, beta: float | None = None) -> dict:
        idx = rng.integers(0, self.size, size=batch_size)
        return self._batch(idx, np.ones(batch_size, dtype=np.float32))

    def update_priorities(self, idx, td_errors) -> None:
        """Düzgün hafızada öncelik yok; arayüz ortak olsun diye var."""

    # ------------------------------------------------------------ checkpoint
    _BASE_ARRAYS = ("obs", "next_obs", "actions", "rewards", "terminated", "next_masks", "discounts")

    def state_dict(self) -> dict:
        n = self.size  # yalnızca dolu kısım (halka dolmadıysa dosya küçük kalır)
        return {"capacity": self.capacity, "obs_shape": self.obs_shape,
                "pos": self.pos, "size": self.size,
                **{k: getattr(self, k)[:n].copy() for k in self._ARRAYS}}

    def load_state_dict(self, state: dict) -> None:
        if int(state["capacity"]) != self.capacity or tuple(state["obs_shape"]) != self.obs_shape:
            raise ValueError("Hafıza boyutu ya da gözlem şekli uyuşmuyor")
        self.pos, self.size = int(state["pos"]), int(state["size"])
        for k in self._ARRAYS:
            getattr(self, k)[:self.size] = state[k]
