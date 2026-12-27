"""Bilinmeyen, engelli 2D ızgarada tam kapsama (coverage) ortamı — Gymnasium uyumlu.

Robot haritayı bilmeden başlar. Her adımda etrafındaki (2r+1)x(2r+1) kare
pencere görünür olur (r = sensor_radius). Gerçek harita yalnızca simülatörün
içinde durur; kapsama oranını, erişilebilir hücreleri ve görevin bittiğini
hesaplamak için kullanılır. Ajana giden gözleme yalnızca görülen hücreler girer.

Gözlem: (5, H, W) float32
    0: bilinmeyen hücreler
    1: bilinen serbest hücreler
    2: bilinen engeller
    3: kapsanmış hücreler
    4: robot konumu
    5: (yalnızca distance_channel=True) uzaklık alanı: her hücreden en yakın kapsanmamış ya da
       bilinmeyen hücreye BFS uzaklığı d, değer max(0, 255 − 4d) / 255 (hedefte 1, d ≥ 64'te ve
       bilinen engelde 0). Yalnızca robotun bilgisinden (kanal 0, 2, 3) hesaplanır; gerçek harita
       kullanılmaz. 2. hafta deneyi: ağ uzaktaki sınırın yönünü göremiyordu.
       distance_channel="relative" (belirgin): robota göre fark v = clip((d_robot − d) / 4, −1, 1),
       artı = hedefe yaklaşır; engel ve ulaşılamayan hücre −1. Gözlemde (v + 1) / 2 olarak durur
       (k/255), ağ girişinde yeniden −1…+1 aralığına çevrilir. Komşu farkı 0,016 yerine 0,25.
    son: (yalnızca visit_channel=True) ziyaret sayısı: min(n, 10) / 10, n = robotun o hücreye kaç kez
       geldiği (başlangıç 1). Politika deterministik olduğundan ajan döngüde aynı gözlemi görüp aynı
       kararı veriyordu; bu kanal döngüyü gözlemde görünür yapar.

Ödül seçeneği revisit_growth=True: tekrar cezası ziyaretle büyür, revisit · min(n, 10)
(n = hücreye önceki geliş sayısı: ilk dönüş −0,1, sonraki −0,2 ... en çok −1,0).

Eylemler: 0 = yukarı, 1 = aşağı, 2 = sol, 3 = sağ
          4 = (yalnızca macro_action=True) "en yakın hedefe git" makro eylemi: robot, bilinen
              engellerden geçmeyen en kısa yoldan en yakın kapsanmamış/bilinmeyen hücreye ilerler
              ve yeni bir hücre kapsayınca durur (her adımda yol yeniden hesaplanır). Yalnızca
              hiçbir komşu kapsanmamış serbest hücre değilken geçerli; yerel kararlar ajanda kalır.
              Ödül, makro boyunca adım ödüllerinin indirimli toplamı Σ γ^j r_j; info["macro_steps"]
              = k (ajan hedefte γ^k kullanır, SMDP). 2. hafta: düz DQN uzak sınıra dönmeyi öğrenemedi.
          force_macro=True (katı melez, makroyu da açar): kapsanmamış serbest komşu varken yalnızca
              bu komşulara giden hamleler, yokken yalnızca makro geçerli. Ajan yalnızca "hangi yeni
              komşu" kararını verir; döngü mümkün değil. 2. hafta: ajan makroyu seçmeyi öğrenemedi.
Engele ya da harita dışına gitme girişiminde robot yerinde kalır ve ceza alır.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, asdict

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .map_generator import STYLES, generate_map, largest_free_component, reachable_from

ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTION_NAMES = ("yukari", "asagi", "sol", "sag")
VISIT_CAP = 10   # ziyaret kanalı ve büyüyen tekrar cezası bu sayıda doyar
MACRO = 4   # "en yakın hedefe git" eyleminin numarası


@dataclass
class RewardConfig:
    new_cell: float = 1.0       # yeni hücre kapsandı
    revisit: float = -0.1       # daha önce kapsanmış hücreye gidildi
    collision: float = -1.0     # engele / sınıra çarpma girişimi
    step: float = -0.01         # her adım
    complete: float = 10.0      # tüm erişilebilir hücreler kapsandı


class GridCoverageEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 10}
    # Sınıf düzeyi varsayılanlar: bu seçeneklerden önce kaydedilmiş (pickle) ortamlar da çalışsın
    shaping_gamma = None
    stall_limit = None
    distance_channel = False
    macro_action = False
    force_macro = False
    _since_new = 0
    _field = None
    visit_channel = False
    revisit_growth = False
    visits = None

    def __init__(self, size: int = 20,
                 rho_choices=(0.10, 0.20, 0.30),
                 styles=STYLES,
                 sensor_radius: int = 1,
                 max_steps_factor: float = 4.0,
                 rewards: RewardConfig | dict | None = None,
                 potential_shaping: bool = False,
                 shaping_norm: float | None = 8.0,
                 gamma: float = 0.99,
                 shaping_gamma: float | None = None,
                 stall_limit: int | None = None,
                 distance_channel: bool | str = False,
                 macro_action: bool = False,
                 force_macro: bool = False,
                 visit_channel: bool = False,
                 revisit_growth: bool = False,
                 render_mode: str | None = None):
        super().__init__()
        self.size = size
        self.rho_choices = tuple(rho_choices)
        self.styles = tuple(styles)
        self.sensor_radius = sensor_radius
        self.max_steps_factor = max_steps_factor
        if isinstance(rewards, dict):
            rewards = RewardConfig(**rewards)
        self.rw = rewards or RewardConfig()
        self.potential_shaping = potential_shaping
        # Φ = −d / shaping_norm (varsayılan 8: hedefe her adım yaklaşmak ≈ +1/8, harita boyutundan
        # bağımsız). None → eski formül Φ = −d / (H·W). 2. hafta 8×8 deneyiyle seçildi.
        self.shaping_norm = shaping_norm
        self.gamma = gamma
        # F = g·Φ(s') − Φ(s) içindeki g. None → gamma (Ng vd. 1999, politika değişmezliği).
        # 1,0 → F = Φ(s') − Φ(s): γ < 1 iken uzak hedefte (d > γ/(1−γ)) hedeften uzaklaşmak bile
        # artı F veriyor ve gidip gelmek kârlı oluyordu; g = 1'de gidiş-dönüşün F toplamı tam 0.
        self.shaping_gamma = shaping_gamma
        # Bu kadar adım üst üste yeni hücre kapsanmazsa bölüm kesilir (sonlanma değil; hedef
        # bootstrap edilir). Yalnızca eğitimde: döngüde harcanan deneyimi azaltır. None → kapalı.
        self.stall_limit = stall_limit
        if distance_channel not in (False, True, "relative"):
            raise ValueError(f"distance_channel: False, True ya da 'relative' ({distance_channel!r})")
        self.distance_channel = distance_channel
        self.macro_action = macro_action or force_macro
        self.force_macro = force_macro
        self.visit_channel = visit_channel
        self.revisit_growth = revisit_growth
        self.render_mode = render_mode

        n_ch = 5 + bool(distance_channel) + bool(visit_channel)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(n_ch, size, size), dtype=np.float32)
        self.action_space = spaces.Discrete(5 if self.macro_action else 4)
        self._fig = None

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}

        grid = options.get("grid")
        if grid is None:
            rho = float(self.np_random.choice(self.rho_choices))
            style = str(self.np_random.choice(self.styles))
            grid = generate_map(self.size, rho, style, rng=self.np_random)
        self.grid = np.asarray(grid, dtype=np.uint8).copy()
        self.h, self.w = self.grid.shape

        start = options.get("start")
        if start is None:
            cells = np.argwhere(largest_free_component(self.grid))
            start = cells[self.np_random.integers(len(cells))]
        self.pos = (int(start[0]), int(start[1]))
        if self.grid[self.pos]:
            raise ValueError(f"Başlangıç noktası engel üzerinde: {self.pos}")

        # Gerçek haritadan, yalnızca simülatörün kullandığı bilgiler
        self.reachable = reachable_from(self.grid, self.pos)
        self.n_reachable = int(self.reachable.sum())
        self.max_steps = int(np.ceil(self.max_steps_factor * self.n_reachable))

        # Robotun bilgisi
        self.known = np.zeros_like(self.grid, dtype=bool)
        self.covered = np.zeros_like(self.grid, dtype=bool)
        self.covered[self.pos] = True
        self.visits = np.zeros(self.grid.shape, dtype=np.int32)
        self.visits[self.pos] = 1
        self._reveal()

        self.steps = 0
        self.path_length = 0
        self.collisions = 0
        self.revisits = 0
        self.trajectory = [self.pos]
        self._since_new = 0
        self._update_field()
        self._phi = self._potential() if self.potential_shaping else 0.0

        if self.render_mode == "human":
            self.render()
        return self._obs(), self._info()

    # ------------------------------------------------------------------- step
    def step(self, action: int):
        action = int(action)
        if action == MACRO:
            if not self.macro_action:
                raise ValueError("Makro eylem kapalı (macro_action=False)")
            reward, disc, k = 0.0, 1.0, 0
            terminated = False
            while True:
                a, _ = macro_next_action(self.known, self.known & (self.grid == 1), self.covered, self.pos)
                if a is None:                    # hedef yok (maske bunu engeller); boş adım say
                    if k == 0:
                        r, terminated, _ = self._wasted_step()
                        reward, k = r, 1
                    break
                r, terminated, new = self._move(a)
                reward += disc * r
                disc *= self.gamma
                k += 1
                if terminated or new or self.steps >= self.max_steps or k >= self.h * self.w:
                    break
        else:
            reward, terminated, _ = self._move(action)
            k = 1
        stalled = self.stall_limit is not None and self._since_new >= self.stall_limit
        truncated = (not terminated) and (self.steps >= self.max_steps or stalled)
        info = self._info()
        info["macro_steps"] = k
        return self._obs(), float(reward), terminated, truncated, info

    def _wasted_step(self):
        """Yerinde kalan, yalnızca adım ödülü alan bir adım (geçersiz makro için)."""
        self.steps += 1
        self._since_new += 1
        self.trajectory.append(self.pos)
        reward = self.rw.step
        if self.potential_shaping:
            g = self.gamma if self.shaping_gamma is None else self.shaping_gamma
            reward += (g - 1.0) * self._phi
        return reward, False, False

    def _move(self, action: int):
        """Tek ızgara adımı: (ödül, sonlandı mı, yeni hücre kapsandı mı)."""
        dy, dx = ACTIONS[action]
        ny, nx = self.pos[0] + dy, self.pos[1] + dx
        reward = self.rw.step
        self.steps += 1
        new = False

        if not (0 <= ny < self.h and 0 <= nx < self.w) or self.grid[ny, nx]:
            self.collisions += 1
            reward += self.rw.collision
        else:
            self.pos = (ny, nx)
            self.path_length += 1
            if self.covered[ny, nx]:
                self.revisits += 1
                n = min(int(self.visits[ny, nx]), VISIT_CAP) if self.revisit_growth else 1
                reward += self.rw.revisit * n
            else:
                self.covered[ny, nx] = True
                reward += self.rw.new_cell
                new = True
            if self.visits is not None:          # eski checkpoint'lerdeki ortamlarda yok
                self.visits[ny, nx] += 1
            self._reveal()
        self.trajectory.append(self.pos)
        self._since_new = 0 if new else self._since_new + 1
        self._update_field()

        terminated = bool(self.covered[self.reachable].all())
        if terminated:
            reward += self.rw.complete

        if self.potential_shaping:
            # F = g * phi(s') - phi(s); bölüm sonunda phi(s') = 0
            g = self.gamma if self.shaping_gamma is None else self.shaping_gamma
            phi_next = 0.0 if terminated else self._potential()
            reward += g * phi_next - self._phi
            self._phi = phi_next

        if self.render_mode == "human":
            self.render()
        return reward, terminated, new

    # -------------------------------------------------------------- yardımcılar
    def _reveal(self):
        r = self.sensor_radius
        y, x = self.pos
        self.known[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = True

    def _obs(self) -> np.ndarray:
        obs = np.zeros((5, self.h, self.w), dtype=np.float32)
        free = self.grid == 0
        obs[0] = ~self.known
        obs[1] = self.known & free
        obs[2] = self.known & ~free
        obs[3] = self.covered
        obs[4][self.pos] = 1.0
        if self.distance_channel:
            plane = (relative_distance_plane(self._field, self.pos) if self.distance_channel == "relative"
                     else distance_plane(self._field))
            obs = np.concatenate([obs, plane[None]])
        if self.visit_channel:
            obs = np.concatenate([obs, visit_plane(self.visits)[None]])
        return obs

    def _update_field(self):
        if self.distance_channel:
            self._field = distance_field(self.known, self.known & (self.grid == 1), self.covered)

    def _info(self) -> dict:
        n_cov = int((self.covered & self.reachable).sum())
        return {
            "coverage": n_cov / self.n_reachable,
            "covered_cells": n_cov,
            "n_reachable": self.n_reachable,
            "steps": self.steps,
            "path_length": self.path_length,
            "collisions": self.collisions,
            "revisits": self.revisits,
            "max_steps": self.max_steps,
            "success": n_cov == self.n_reachable,
        }

    def action_masks(self) -> np.ndarray:
        """Geçerli eylemler: harita içinde ve bilinen bir engele gitmeyen hamleler.
        r >= 1 olduğundan komşu hücreler her zaman bilinir. Makro (varsa): hiçbir komşu
        kapsanmamış serbest hücre değilse geçerli (bölüm sürdükçe ulaşılabilir hedef vardır).
        force_macro: yeni komşu varsa yalnızca ona giden hamleler, yoksa yalnızca makro."""
        mask = np.zeros(5 if self.macro_action else 4, dtype=bool)
        new = np.zeros(4, dtype=bool)
        y, x = self.pos
        for a, (dy, dx) in enumerate(ACTIONS):
            ny, nx = y + dy, x + dx
            if 0 <= ny < self.h and 0 <= nx < self.w:
                mask[a] = not (self.known[ny, nx] and self.grid[ny, nx])
                new[a] = mask[a] and not self.covered[ny, nx]
        if self.macro_action:
            mask[MACRO] = not new.any()
            if self.force_macro:
                mask[:4] = new
        return mask

    def _potential(self) -> float:
        """Phi(s) = -d(s) / shaping_norm; d(s): bilinen engellerden geçmeden en yakın
        kapsanmamış ya da bilinmeyen hücreye BFS uzaklığı (yalnızca robotun bilgisiyle)."""
        if self.distance_channel:            # aynı BFS uzaklığı, alan zaten hesaplı
            d = int(self._field[self.pos])
            d = d if d >= 0 else None
        else:
            d = nearest_target_distance(self.known, self.grid, self.covered, self.pos)
        d_max = self.h * self.w
        norm = self.shaping_norm or d_max
        return -(d if d is not None else d_max) / norm

    # ----------------------------------------------------------------- render
    def render(self):
        img = render_rgb(self.grid, self.known, self.covered, self.pos, self.trajectory)
        if self.render_mode == "human":
            import matplotlib.pyplot as plt
            if self._fig is None:
                self._fig, ax = plt.subplots(figsize=(5, 5))
                self._im = ax.imshow(img)
                ax.axis("off")
            else:
                self._im.set_data(img)
            self._fig.canvas.draw_idle()
            plt.pause(1.0 / self.metadata["render_fps"])
            return None
        return img

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None


# ---------------------------------------------------------------------------
# Ortak yardımcılar (klasik yöntemler de kullanır)
# ---------------------------------------------------------------------------
def nearest_target_distance(known, grid, covered, pos):
    """Bilinen engellerden geçmeden en yakın 'kapsanmamış serbest' ya da 'bilinmeyen'
    hücreye BFS uzaklığı. Hedef yoksa None."""
    h, w = known.shape
    passable = ~(known & (grid == 1))
    seen = np.zeros((h, w), dtype=bool)
    seen[pos] = True
    q = deque([(pos, 0)])
    while q:
        (y, x), d = q.popleft()
        if d > 0 and (not known[y, x] or not covered[y, x]):
            return d
        for dy, dx in ACTIONS:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and passable[ny, nx] and not seen[ny, nx]:
                seen[ny, nx] = True
                q.append(((ny, nx), d + 1))
    return None


def distance_field(known, blocked, covered) -> np.ndarray:
    """Çok kaynaklı BFS: her hücreden en yakın hedefe (bilinen engel olmayan ve bilinmeyen ya da
    kapsanmamış hücre) bilinen engellerden geçmeden uzaklık. Ulaşılamayan / engel hücre: −1.
    Robot konumundaki değer nearest_target_distance ile aynıdır."""
    h, w = known.shape
    passable = ~blocked
    target = passable & (~known | ~covered)
    dist = np.full(h * w, -1, dtype=np.int32)
    pas = passable.reshape(-1)
    q = deque(np.flatnonzero(target.reshape(-1)).tolist())
    for i in q:
        dist[i] = 0
    while q:
        i = q.popleft()
        d1 = dist[i] + 1
        y, x = divmod(i, w)
        if y > 0 and pas[i - w] and dist[i - w] < 0:
            dist[i - w] = d1; q.append(i - w)
        if y < h - 1 and pas[i + w] and dist[i + w] < 0:
            dist[i + w] = d1; q.append(i + w)
        if x > 0 and pas[i - 1] and dist[i - 1] < 0:
            dist[i - 1] = d1; q.append(i - 1)
        if x < w - 1 and pas[i + 1] and dist[i + 1] < 0:
            dist[i + 1] = d1; q.append(i + 1)
    return dist.reshape(h, w)


def macro_next_action(known, blocked, covered, pos):
    """Makro eylemin sonraki ızgara adımı: en yakın hedefe giden en kısa yolun ilk adımı
    (eşitlikte ACTIONS sırası). Dönüş (eylem, bu adım hedefe varıyor mu); hedef yoksa (None, True).
    Ortam (eğitim) ve D3QNPolicy (değerlendirme, 4 eylemli ortam) aynı fonksiyonu kullanır."""
    field = distance_field(known, blocked, covered)
    y, x = pos
    d = field[y, x]
    if d <= 0:
        return None, True
    h, w = field.shape
    for a, (dy, dx) in enumerate(ACTIONS):
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w and field[ny, nx] == d - 1:
            return a, d == 1
    return None, True


def distance_plane(field: np.ndarray) -> np.ndarray:
    """Gözlem kanalı 5: max(0, 255 − 4d) / 255; ulaşılamayan hücre 0. Değerler k/255 olduğu
    için hafızada uint8 olarak kayıpsız saklanır."""
    q = np.where(field >= 0, np.maximum(0, 255 - 4 * field), 0)
    return q.astype(np.float32) / 255


def relative_distance_plane(field: np.ndarray, pos) -> np.ndarray:
    """Belirgin uzaklık kanalı: v = clip((d_robot − d) / 4, −1, 1), (v + 1) / 2 olarak k/255'e
    yuvarlanır (hafızada uint8, kayıpsız). Ulaşılamayan / engel hücre v = −1."""
    v = np.where(field >= 0, np.clip((int(field[tuple(pos)]) - field) / 4.0, -1.0, 1.0), -1.0)
    return np.rint((v + 1.0) / 2.0 * 255.0).astype(np.float32) / 255


def visit_plane(visits: np.ndarray) -> np.ndarray:
    """Ziyaret kanalı: min(n, 10) / 10, k/255'e yuvarlanır (hafızada uint8, kayıpsız)."""
    return np.rint(np.minimum(visits, VISIT_CAP) / VISIT_CAP * 255.0).astype(np.float32) / 255


def add_distance_channel(obs: np.ndarray, mode: bool | str = True) -> np.ndarray:
    """5 kanallı gözleme uzaklık kanalını ekler (yalnızca gözlemdeki bilgiyle). Ortamın
    distance_channel=True ile ürettiği gözlemle aynıdır; klasik yöntemlerin koştuğu 5 kanallı
    ortamlarda (evaluate.py, make_gif.py) 6 kanallı ajanı çalıştırmak için."""
    field = distance_field(obs[0] < 0.5, obs[2] > 0.5, obs[3] > 0.5)
    if mode == "relative":
        pos = np.unravel_index(int(np.argmax(obs[4])), field.shape)
        return np.concatenate([obs, relative_distance_plane(field, pos)[None]])
    return np.concatenate([obs, distance_plane(field)[None]])


# Renkler (RGB)
_C_UNKNOWN = (55, 58, 64)
_C_FREE = (236, 233, 226)
_C_OBSTACLE = (20, 20, 22)
_C_OBSTACLE_HIDDEN = (95, 98, 104)
_C_COVERED = (150, 200, 235)
_C_ROBOT = (215, 60, 45)


def render_rgb(grid, known, covered, pos, trajectory=None, cell: int = 16,
               show_hidden: bool = True) -> np.ndarray:
    """Haritanın RGB görüntüsünü üretir. Bilinmeyen alanlar koyu gri; gerçek engeller
    (robot henüz görmediyse) biraz daha açık gri gösterilir ki izleyen kişi haritayı görsün."""
    h, w = grid.shape
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = _C_UNKNOWN
    if show_hidden:
        img[(~known) & (grid == 1)] = _C_OBSTACLE_HIDDEN
    img[known & (grid == 0)] = _C_FREE
    img[covered] = _C_COVERED
    img[known & (grid == 1)] = _C_OBSTACLE
    big = np.kron(img, np.ones((cell, cell, 1), dtype=np.uint8))
    # Izgara çizgileri
    big[::cell, :, :] = (big[::cell, :, :] * 0.85).astype(np.uint8)
    big[:, ::cell, :] = (big[:, ::cell, :] * 0.85).astype(np.uint8)
    # Robot
    y, x = pos
    m = cell // 5
    big[y * cell + m:(y + 1) * cell - m, x * cell + m:(x + 1) * cell - m] = _C_ROBOT
    return big
