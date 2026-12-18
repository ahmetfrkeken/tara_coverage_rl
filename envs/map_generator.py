"""Afet temalı 2D ızgara harita üreteci.

Harita gösterimi: numpy uint8 dizisi, 0 = serbest, 1 = engel.
Haritanın dışı duvar kabul edilir (sınır hücreleri ayrıca engel yapılmaz).

Üç yapı türü:
    "debris"    : açık alan + dağınık enkaz kümeleri            (kolay)
    "rooms"     : oda-koridor yapısı, bazı kapılar enkazla kapalı (orta)
    "collapsed" : yıkık bina; kırık duvarlar, büyük enkaz kümeleri,
                  duvar çıkıntıları -> dar geçit ve çıkmazlar      (zor)

Engel oranı rho = engel hücre sayısı / toplam hücre ve tam olarak tutturulur.
Robotun başladığı bölge, serbest hücrelerin en büyük 4-komşuluk bileşenidir;
bu bileşen serbest alanın %60'ından küçükse harita yeniden üretilir.
"""
from __future__ import annotations

from collections import deque

import numpy as np

STYLES = ("debris", "rooms", "collapsed")
_N4 = ((-1, 0), (1, 0), (0, -1), (0, 1))


# ----------------------------------------------------------------------------
# Yardımcılar
# ----------------------------------------------------------------------------
def largest_free_component(grid: np.ndarray) -> np.ndarray:
    """Serbest hücrelerin en büyük 4-komşuluk bileşenini bool maske olarak döndürür."""
    h, w = grid.shape
    label = np.full((h, w), -1, dtype=np.int32)
    best_id, best_size, cur = -1, 0, 0
    for r in range(h):
        for c in range(w):
            if grid[r, c] or label[r, c] >= 0:
                continue
            size = 0
            q = deque([(r, c)])
            label[r, c] = cur
            while q:
                y, x = q.popleft()
                size += 1
                for dy, dx in _N4:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and not grid[ny, nx] and label[ny, nx] < 0:
                        label[ny, nx] = cur
                        q.append((ny, nx))
            if size > best_size:
                best_id, best_size = cur, size
            cur += 1
    return label == best_id


def reachable_from(grid: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """start hücresinden 4-komşulukla erişilebilen serbest hücreler (flood-fill)."""
    h, w = grid.shape
    seen = np.zeros((h, w), dtype=bool)
    if grid[start]:
        return seen
    seen[start] = True
    q = deque([start])
    while q:
        y, x = q.popleft()
        for dy, dx in _N4:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not grid[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append((ny, nx))
    return seen


def _grow_blob(grid, rng, size, budget, protect):
    """Rastgele bir merkezden düzensiz bir enkaz kümesi büyütür. Eklenen hücre sayısını döndürür."""
    h, w = grid.shape
    free = np.argwhere((grid == 0) & ~protect)
    if len(free) == 0:
        return 0
    y, x = free[rng.integers(len(free))]
    cells = [(int(y), int(x))]
    grid[y, x] = 1
    added = 1
    while added < min(size, budget):
        # Kümenin rastgele bir hücresinden rastgele bir komşuya genişle
        cy, cx = cells[rng.integers(len(cells))]
        dy, dx = _N4[rng.integers(4)]
        ny, nx = cy + dy, cx + dx
        if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] == 0 and not protect[ny, nx]:
            grid[ny, nx] = 1
            cells.append((ny, nx))
            added += 1
        elif rng.random() < 0.05:  # sıkıştıysa küçük olasılıkla bırak
            break
    return added


def _wall_lines(size, n_lines, rng):
    """Odaları ayıran duvar çizgilerinin konumlarını eşit aralıkla, ±1 sapmayla seçer."""
    pos = []
    for i in range(1, n_lines + 1):
        p = round(i * size / (n_lines + 1)) + int(rng.integers(-1, 2))
        pos.append(int(np.clip(p, 2, size - 3)))
    return sorted(set(pos))


def _build_rooms(grid, rng, n_lines, door_block_p, wall_break_p):
    """Yatay ve dikey duvarlar çizer, her duvar parçasına bir kapı açar.

    door_block_p : kapının enkazla kapanma olasılığı (bağlantı en sonda kontrol edilir)
    wall_break_p : duvar hücresinin yıkılmış (serbest) olma olasılığı (yıkık bina)
    """
    size = grid.shape[0]
    rows = _wall_lines(size, n_lines, rng)
    cols = _wall_lines(size, n_lines, rng)
    for r in rows:
        grid[r, :] = 1
    for c in cols:
        grid[:, c] = 1

    # Her duvar parçasına (iki kesişim arası) 1-2 hücrelik kapı aç
    def segments(lines):
        cuts = [-1] + lines + [size]
        return [(cuts[i] + 1, cuts[i + 1] - 1) for i in range(len(cuts) - 1)]

    for r in rows:
        for a, b in segments(cols):
            if b - a < 1:
                continue
            d = int(rng.integers(a, b))
            width = 1 + int(rng.random() < 0.4)
            if rng.random() >= door_block_p:
                grid[r, d:d + width] = 0
    for c in cols:
        for a, b in segments(rows):
            if b - a < 1:
                continue
            d = int(rng.integers(a, b))
            width = 1 + int(rng.random() < 0.4)
            if rng.random() >= door_block_p:
                grid[d:d + width, c] = 0

    if wall_break_p > 0:
        wall = grid == 1
        broken = wall & (rng.random(grid.shape) < wall_break_p)
        grid[broken] = 0


def _add_stubs(grid, rng, n, protect):
    """Duvar çıkıntıları: 3-6 hücrelik düz engel çizgileri (çıkmaz ve dar geçit üretir)."""
    size = grid.shape[0]
    for _ in range(n):
        y, x = (int(v) for v in rng.integers(0, size, 2))
        dy, dx = _N4[rng.integers(4)]
        for k in range(int(rng.integers(3, 7))):
            yy, xx = y + k * dy, x + k * dx
            if 0 <= yy < size and 0 <= xx < size and not protect[yy, xx]:
                grid[yy, xx] = 1


def _fix_obstacle_count(grid, rng, target, protect):
    """Engel sayısını tam olarak target'a eşitler (fazlaysa rastgele siler, azsa enkaz ekler)."""
    n = int(grid.sum())
    if n > target:
        # Önce enkaz/duvar kenarlarındaki hücreleri sil ki yapı bozulmasın
        obs = np.argwhere(grid == 1)
        rng.shuffle(obs)
        for y, x in obs[: n - target]:
            grid[y, x] = 0
    guard = 0
    while grid.sum() < target and guard < 10_000:
        _grow_blob(grid, rng, int(rng.integers(2, 6)), target - int(grid.sum()), protect)
        guard += 1


# ----------------------------------------------------------------------------
# Ana fonksiyon
# ----------------------------------------------------------------------------
def generate_map(size: int = 20, rho: float = 0.2, style: str = "debris",
                 rng: np.random.Generator | None = None,
                 min_reachable_frac: float = 0.6, max_tries: int = 200) -> np.ndarray:
    """Hedef engel oranı rho olan bir harita üretir.

    Döndürülen haritada engel sayısı = round(rho * size * size) olur ve
    en büyük serbest bileşen serbest alanın en az min_reachable_frac kadarıdır.
    """
    if style not in STYLES:
        raise ValueError(f"Bilinmeyen yapı türü: {style}. Seçenekler: {STYLES}")
    if not 0.0 <= rho < 0.7:
        raise ValueError("rho 0 ile 0.7 arasında olmalı")
    rng = rng if rng is not None else np.random.default_rng()
    total = size * size
    target = int(round(rho * total))

    for _ in range(max_tries):
        grid = np.zeros((size, size), dtype=np.uint8)
        protect = np.zeros_like(grid, dtype=bool)

        if style == "debris":
            # Küçük-orta boy dağınık enkaz kümeleri
            while grid.sum() < target:
                _grow_blob(grid, rng, int(rng.integers(2, 9)), target - int(grid.sum()), protect)

        elif style == "rooms":
            # Duvar sayısını hedef engel oranını aşmayacak şekilde seç
            for n_lines in (2, 1, 0):
                if n_lines == 0:
                    break
                tmp = np.zeros_like(grid)
                _build_rooms(tmp, np.random.default_rng(0), n_lines, 0.0, 0.0)
                if tmp.sum() <= 0.75 * target:
                    break
            if n_lines:
                _build_rooms(grid, rng, n_lines, door_block_p=0.25, wall_break_p=0.0)
            while grid.sum() < target:
                _grow_blob(grid, rng, int(rng.integers(2, 7)), target - int(grid.sum()), protect)

        else:  # "collapsed"
            _build_rooms(grid, rng, n_lines=2, door_block_p=0.35, wall_break_p=0.15)
            _add_stubs(grid, rng, n=int(rng.integers(3, 7)), protect=protect)
            # Büyük enkaz kümeleri
            while grid.sum() < target:
                _grow_blob(grid, rng, int(rng.integers(8, 26)), target - int(grid.sum()), protect)

        _fix_obstacle_count(grid, rng, target, protect)
        if int(grid.sum()) != target:
            continue
        free = total - target
        comp = largest_free_component(grid)
        if free > 0 and comp.sum() >= min_reachable_frac * free:
            return grid
    raise RuntimeError(f"{max_tries} denemede uygun harita üretilemedi (rho={rho}, style={style})")


def sample_starts(grid: np.ndarray, n: int, rng: np.random.Generator,
                  replace: bool | None = None) -> np.ndarray:
    """En büyük serbest bileşenden n başlangıç noktası seçer. (n, 2) dizi döndürür."""
    cells = np.argwhere(largest_free_component(grid))
    if replace is None:
        replace = n > len(cells)
    idx = rng.choice(len(cells), size=n, replace=replace)
    return cells[idx].astype(np.int64)
