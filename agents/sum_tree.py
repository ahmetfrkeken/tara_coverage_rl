"""Öncelikli deneyim tekrarı için sum-tree (genel segment ağacı üzerinde).

Ağaç dizi olarak tutulur: kök 1. indekste, i düğümünün çocukları 2i ve 2i+1.
Yaprak sayısı kapasiteden büyük ya da eşit en küçük ikinin kuvvetidir; böylece tüm
yapraklar aynı derinlikte olur ve hem güncelleme hem arama tüm parti için numpy ile
vektörleştirilebilir (her biri O(log N)).

Boş yapraklar sum-tree'de 0 değerindedir.
"""
from __future__ import annotations

import numpy as np


class SegmentTree:
    def __init__(self, capacity: int, op, neutral: float):
        if capacity < 1:
            raise ValueError("Kapasite en az 1 olmalı")
        self.capacity = int(capacity)
        self.depth = max(1, (self.capacity - 1).bit_length())
        self.n_leaves = 1 << self.depth
        self.op = op
        self.neutral = float(neutral)
        self.tree = np.full(2 * self.n_leaves, self.neutral, dtype=np.float64)

    def update(self, idx, values) -> None:
        """Yaprak değerlerini atar ve kökü dahil üst düğümleri yeniden hesaplar.
        Aynı indeks birden çok kez verilirse sonuncusu geçerli olur."""
        idx = np.atleast_1d(np.asarray(idx, dtype=np.int64))
        if idx.size == 0:
            return
        if idx.min() < 0 or idx.max() >= self.capacity:
            raise IndexError("Yaprak indeksi kapasite dışında")
        node = idx + self.n_leaves
        self.tree[node] = values
        for _ in range(self.depth):
            node = np.unique(node >> 1)
            self.tree[node] = self.op(self.tree[2 * node], self.tree[2 * node + 1])

    def get(self, idx) -> np.ndarray:
        return self.tree[np.asarray(idx, dtype=np.int64) + self.n_leaves]

    @property
    def root(self) -> float:
        return float(self.tree[1])

    def state_dict(self) -> dict:
        return {"capacity": self.capacity, "tree": self.tree.copy()}

    def load_state_dict(self, state: dict) -> None:
        if int(state["capacity"]) != self.capacity:
            raise ValueError("Kapasite uyuşmuyor")
        self.tree[:] = state["tree"]


class SumTree(SegmentTree):
    def __init__(self, capacity: int):
        super().__init__(capacity, np.add, 0.0)

    @property
    def total(self) -> float:
        return self.root

    def find(self, values) -> np.ndarray:
        """Her v için, kümülatif toplamı v'yi aşan ilk yaprağı döndürür.
        Yaprak i, [önceki yaprakların toplamı, + p_i) aralığını kaplar; v ∈ [0, toplam)."""
        v = np.array(values, dtype=np.float64, copy=True)
        node = np.ones(v.shape, dtype=np.int64)
        for _ in range(self.depth):
            left = 2 * node
            lv = self.tree[left]
            go_right = v >= lv
            v = np.where(go_right, v - lv, v)
            node = np.where(go_right, left + 1, left)
        return node - self.n_leaves
