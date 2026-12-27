"""Dueling Double DQN ajanı (PER'li ya da PER'siz; hafıza dışarıdan verilir).

Double DQN hedefi (van Hasselt vd., 2016), geçersiz eylemler −∞ ile maskeli:
    a* = argmax_a Q_online(s', a)      (yalnızca s' için geçerli eylemler arasında)
    y  = r + γ^k · (1 − terminated) · Q_target(s', a*)
n-adım getiride r = Σ_{j<k} γ^j r_j ve s' = s_{t+k} (k = n; bölüm daha önce biterse k < n).
γ^k her geçişle birlikte hafızada saklanır; n = 1'de bildik tek adımlı hedef.
Kayıp: Huber(δ) · w_i  (w_i: PER önem örnekleme ağırlığı; düzgün hafızada 1).
Kesme (truncation) bölüm sonu sayılmaz, hedef bootstrap edilir.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from envs.grid_coverage_env import ACTIONS, MACRO, add_distance_channel, macro_next_action, visit_plane
from .networks import DuelingQNetwork

OBST = 2  # gözlem kanalı: bilinen engel
ROBOT = 4
COVERED = 3


def mask_from_obs(obs: np.ndarray, macro: bool = False, force: bool = False) -> np.ndarray:
    """Gözlemden eylem maskesi (env.action_masks() ile aynı sonuç; r ≥ 1 olduğundan
    komşu hücreler her zaman bilinir). Değerlendirmede politika yalnızca gözlemi görür.
    macro=True: 5. eylem, hiçbir komşu kapsanmamış serbest hücre değilse geçerli.
    force=True (katı melez): yeni komşu varsa yalnızca ona giden hamleler, yoksa yalnızca makro."""
    macro = macro or force
    h, w = obs.shape[1:]
    y, x = np.unravel_index(int(np.argmax(obs[ROBOT])), (h, w))
    mask = np.zeros(len(ACTIONS) + int(macro), dtype=bool)
    new = np.zeros(len(ACTIONS), dtype=bool)
    for a, (dy, dx) in enumerate(ACTIONS):
        ny, nx = y + dy, x + dx
        mask[a] = 0 <= ny < h and 0 <= nx < w and obs[OBST, ny, nx] < 0.5
        new[a] = mask[a] and obs[COVERED, ny, nx] < 0.5
    if macro:
        mask[MACRO] = not new.any()
        if force:
            mask[:len(ACTIONS)] = new
    return mask


def _safe_mask(mask: torch.Tensor) -> torch.Tensor:
    """Hiç geçerli eylem yoksa (olmamalı) hepsini serbest bırak; aksi halde −∞ → NaN olurdu."""
    return mask | ~mask.any(dim=1, keepdim=True)


class D3QNAgent:
    def __init__(self, obs_shape=(5, 20, 20), n_actions: int = 4, device: str = "cpu",
                 gamma: float = 0.99, lr: float = 1e-4, grad_clip: float = 10.0,
                 egocentric: bool = False, distance_mode: bool | str | None = None,
                 visit_channel: bool = False):
        self.obs_shape = tuple(obs_shape)
        self.n_actions = n_actions
        self.device = torch.device(device)
        self.gamma = gamma
        # True: hedefte hafızadaki γ^k yerine o anki self.gamma kullanılır (γ takvimi; yalnızca k = 1)
        self.dynamic_gamma = False
        self.grad_clip = grad_clip
        c, h, w = self.obs_shape
        assert h == w, "Kare harita bekleniyor"
        self.egocentric = egocentric
        # Uzaklık kanalının türü (ortamın distance_channel değeri); verilmezse kanal sayısından
        self.distance_mode = (c - bool(visit_channel) > 5) if distance_mode is None else distance_mode
        self.visit_channel = visit_channel
        signed = self.distance_mode == "relative"
        self.online = DuelingQNetwork(c, h, n_actions, egocentric=egocentric,
                                      signed_distance=signed).to(self.device)
        self.target = DuelingQNetwork(c, h, n_actions, egocentric=egocentric,
                                      signed_distance=signed).to(self.device)
        self.sync_target()
        self.target.eval()
        # Birleşik (fused) Adam MPS/CUDA'da adımı ~3 kat hızlandırır (M1 Pro: 1,6 → 0,6 ms)
        fused = self.device.type in ("mps", "cuda")
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr, fused=fused or None)

    # ---------------------------------------------------------------- eylem
    @torch.no_grad()
    def q_values(self, obs_batch: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs_batch, dtype=torch.float32, device=self.device)
        return self.online(x).cpu().numpy()

    def act_batch(self, obs_batch: np.ndarray, masks: np.ndarray, eps: float,
                  rng: np.random.Generator) -> np.ndarray:
        """ε-greedy; hem rastgele hem açgözlü seçim yalnızca geçerli eylemler arasından."""
        masks = np.asarray(masks, dtype=bool)
        masks = masks | ~masks.any(axis=1, keepdims=True)
        n = len(obs_batch)
        explore = rng.random(n) < eps
        actions = np.empty(n, dtype=np.int64)
        if (~explore).any():
            q = self.q_values(obs_batch[~explore])
            q[~masks[~explore]] = -np.inf
            actions[~explore] = q.argmax(axis=1)
        for i in np.flatnonzero(explore):
            actions[i] = rng.choice(np.flatnonzero(masks[i]))
        return actions

    def act(self, obs: np.ndarray, mask: np.ndarray, eps: float, rng: np.random.Generator) -> int:
        return int(self.act_batch(obs[None], np.asarray(mask)[None], eps, rng)[0])

    # ---------------------------------------------------------------- öğrenme
    def update(self, batch: dict) -> tuple[float, np.ndarray]:
        dev = self.device
        obs = torch.as_tensor(batch["obs"], device=dev)
        actions = torch.as_tensor(batch["actions"], device=dev)
        rewards = torch.as_tensor(batch["rewards"], device=dev)
        next_obs = torch.as_tensor(batch["next_obs"], device=dev)
        terminated = torch.as_tensor(batch["terminated"], device=dev)
        if self.dynamic_gamma:
            discounts = torch.full_like(rewards, self.gamma)
        else:
            discounts = torch.as_tensor(batch["discounts"], device=dev)
        next_masks = _safe_mask(torch.as_tensor(batch["next_masks"], device=dev))
        weights = torch.as_tensor(batch["weights"], device=dev)

        q = self.online(obs).gather(1, actions[:, None]).squeeze(1)
        with torch.no_grad():
            q_next_online = self.online(next_obs).masked_fill(~next_masks, float("-inf"))
            a_star = q_next_online.argmax(dim=1, keepdim=True)
            q_next = self.target(next_obs).gather(1, a_star).squeeze(1)
            y = rewards + discounts * (1.0 - terminated) * q_next

        td = y - q
        loss = (weights * F.smooth_l1_loss(q, y, reduction="none")).mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()
        # Kayıp ve TD hatalarını tek aktarımla al (GPU'da her .cpu() bir eşitleme bekleyişi)
        out = torch.cat([loss.detach()[None], td.detach()]).cpu().numpy()
        return float(out[0]), out[1:]

    def sync_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    # ---------------------------------------------------------------- checkpoint
    def state_dict(self) -> dict:
        return {"online": self.online.state_dict(), "target": self.target.state_dict(),
                "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])


class D3QNPolicy:
    """evaluate.py arayüzü (reset(seed) / act(obs)) için eğitilmiş ajan sarmalayıcısı.
    Test sırasında ε_test = 0,05 (CLAUDE.md). Karar süresi CPU'da ölçülmeli."""
    name = "D3QN-PER"

    def __init__(self, model_path, eps: float = 0.05, device: str = "cpu"):
        state = torch.load(model_path, map_location=device, weights_only=False)
        cfg = state.get("config", {})
        self.force = bool(cfg.get("force_macro", False))
        self.macro = bool(cfg.get("macro_action", False)) or self.force
        self.agent = D3QNAgent(tuple(state["obs_shape"]), n_actions=5 if self.macro else 4,
                               device=device, egocentric=bool(cfg.get("egocentric", False)),
                               distance_mode=cfg.get("distance_channel") or None,
                               visit_channel=bool(cfg.get("visit_channel", False)))
        self.agent.online.load_state_dict(state["online"])
        self.agent.online.eval()
        self.eps = eps
        self.rng = np.random.default_rng()
        self._in_macro = False
        self._visits = None

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self._in_macro = False
        self._visits = None                  # ziyaret kanalı için politikanın kendi sayacı

    def _macro_step(self, obs: np.ndarray):
        """Makro eylemi 4 eylemli ortamda ızgara adımlarına açar (ortamdaki makroyla aynı yol)."""
        h, w = obs.shape[1:]
        pos = np.unravel_index(int(np.argmax(obs[ROBOT])), (h, w))
        a, ends = macro_next_action(obs[0] < 0.5, obs[OBST] > 0.5, obs[COVERED] > 0.5, pos)
        self._in_macro = a is not None and not ends
        return a

    def act(self, obs: np.ndarray) -> int:
        if self.agent.visit_channel:         # her karar anında bulunulan hücre bir kez sayılır
            if self._visits is None:
                self._visits = np.zeros(obs.shape[1:], dtype=np.int32)
            self._visits[np.unravel_index(int(np.argmax(obs[ROBOT])), obs.shape[1:])] += 1
        if self._in_macro:                    # makro sürerken ε uygulanmaz (eğitimdeki gibi)
            a = self._macro_step(obs)
            if a is not None:
                return a
        x = obs
        if obs.shape[0] == 5:                # ek kanallı modeli 5 kanallı ortamda çalıştır
            if self.agent.distance_mode:
                x = add_distance_channel(x, self.agent.distance_mode)
            if self.agent.visit_channel:
                x = np.concatenate([x, visit_plane(self._visits)[None]])
        a = self.agent.act(x, mask_from_obs(obs, self.macro, self.force), self.eps, self.rng)
        if a == MACRO:
            a = self._macro_step(obs)
            if a is None:                     # olmamalı (maske); güvenli bir eylem seç
                a = int(np.flatnonzero(mask_from_obs(obs))[0])
        return a
