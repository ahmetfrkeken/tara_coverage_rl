"""Bilinmeyen ortama uyarlanmış (çevrimiçi) klasik coverage yöntemleri.

Hepsi yalnızca robotun gözlemini kullanır (5 kanallı gözlem), gerçek haritayı görmez.
Böylece RL ajanıyla eşit koşullarda karşılaştırılırlar.

Ortak arayüz:
    policy.reset(seed)        -> bölüm başında çağrılır
    policy.act(obs) -> int    -> eylem (0 yukarı, 1 aşağı, 2 sol, 3 sağ)
"""
from __future__ import annotations

from collections import deque

import numpy as np

from envs.grid_coverage_env import ACTIONS

# Gözlem kanalları
UNKNOWN, FREE, OBST, COVERED, ROBOT = range(5)


def _robot_pos(obs):
    y, x = np.unravel_index(int(np.argmax(obs[ROBOT])), obs[ROBOT].shape)
    return int(y), int(x)


def _valid_moves(obs, pos):
    """Harita içinde ve bilinen engele gitmeyen eylemler."""
    h, w = obs.shape[1:]
    y, x = pos
    out = []
    for a, (dy, dx) in enumerate(ACTIONS):
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and obs[OBST, ny, nx] < 0.5:
            out.append(a)
    return out


def bfs_first_action(obs, pos):
    """Bilinen serbest hücreler üzerinden en yakın kapsanmamış serbest hücreye
    giden en kısa yolun ilk eylemi (BFS; ızgarada birim maliyetle A* ile aynı yolu verir).
    Hedef yoksa None döner."""
    h, w = obs.shape[1:]
    free = obs[FREE] > 0.5
    target = free & (obs[COVERED] < 0.5)
    first = np.full((h, w), -1, dtype=np.int8)
    seen = np.zeros((h, w), dtype=bool)
    seen[pos] = True
    q = deque()
    for a, (dy, dx) in enumerate(ACTIONS):
        ny, nx = pos[0] + dy, pos[1] + dx
        if 0 <= ny < h and 0 <= nx < w and free[ny, nx]:
            seen[ny, nx] = True
            first[ny, nx] = a
            q.append((ny, nx))
    while q:
        y, x = q.popleft()
        if target[y, x]:
            return int(first[y, x])
        for dy, dx in ACTIONS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and free[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                first[ny, nx] = first[y, x]
                q.append((ny, nx))
    return None


class RandomWalk:
    """Alt sınır: her adımda geçerli hamlelerden rastgele birini seçer."""
    name = "Rastgele"

    def __init__(self):
        self.rng = np.random.default_rng()

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        moves = _valid_moves(obs, _robot_pos(obs))
        return int(self.rng.choice(moves)) if moves else int(self.rng.integers(4))


class GreedyFrontier:
    """Açgözlü sınır yöntemi: her adımda en yakın kapsanmamış (bilinen serbest)
    hücreye BFS ile giden yolun ilk adımını atar.

    r >= 1 algılamayla tamdır: robotun durduğu her hücrenin komşuları bilinir,
    bu yüzden kapsanmış bölgeye komşu her erişilebilir hücre bir hedef olur."""
    name = "Açgözlü sınır"

    def reset(self, seed=None):
        pass

    def act(self, obs):
        pos = _robot_pos(obs)
        a = bfs_first_action(obs, pos)
        if a is None:  # kapsanacak bilinen hücre kalmadı (bölüm bitmiş olmalı)
            moves = _valid_moves(obs, pos)
            return moves[0] if moves else 0
        return a


class OnlineBoustrophedon:
    """Çevrimiçi Boustrophedon (BA* benzeri; Viet vd., 2013 sadeleştirilmiş).

    1) Zikzak hareket: yukarı > aşağı > sağ > sol önceliğiyle, kapsanmamış bilinen
       serbest bir komşu varsa ona git. Bu öncelik sütun sütun ileri-geri tarama üretir.
    2) Kritik nokta (hiçbir komşu kapsanmamış değil): en yakın kapsanmamış hücreye
       BFS (birim maliyetli A*) ile git, oradan zikzağa devam et."""
    name = "Boustrophedon"
    PRIORITY = (0, 1, 3, 2)  # yukarı, aşağı, sağ, sol

    def reset(self, seed=None):
        pass

    def act(self, obs):
        h, w = obs.shape[1:]
        pos = _robot_pos(obs)
        for a in self.PRIORITY:
            dy, dx = ACTIONS[a]
            ny, nx = pos[0] + dy, pos[1] + dx
            if (0 <= ny < h and 0 <= nx < w and obs[FREE, ny, nx] > 0.5
                    and obs[COVERED, ny, nx] < 0.5):
                return a
        a = bfs_first_action(obs, pos)
        if a is None:
            moves = _valid_moves(obs, pos)
            return moves[0] if moves else 0
        return a


BASELINES = {
    "Rastgele": RandomWalk,
    "Boustrophedon": OnlineBoustrophedon,
    "Açgözlü sınır": GreedyFrontier,
}
