"""CNN + dueling başlık (Wang vd., 2016).

    Girdi: 5×H×W (20×20 için)
    Conv(5→32, 3×3, pad 1) → ReLU
    Conv(32→64, 3×3, adım 2, pad 1) → ReLU      # 10×10
    Conv(64→64, 3×3, adım 2, pad 1) → ReLU      # 5×5
    Flatten (64·5·5 = 1600)
    ├─ değer kolu:   FC(1600→256) → ReLU → FC(256→1)  = V(s)
    └─ avantaj kolu: FC(1600→256) → ReLU → FC(256→4)  = A(s,a)
    Q(s,a) = V(s) + A(s,a) − ort_a A(s,a)

Harita boyutu parametredir (8×8 doğrulaması için Flatten 64·2·2 = 256 olur).

egocentric=True (deneysel seçenek): gözlem ağın içinde robot merkezli görünüme çevrilir.
H×W harita (2H−1)×(2W−1) tuvale, robot tam ortada kalacak şekilde yerleştirilir; harita dışı
bilinen engel (kanal 2) sayılır. Böylece "sol komşum" her konumda aynı piksele düşer ve tam
bağlantılı katman kuralı 400 konum için ayrı ayrı öğrenmek zorunda kalmaz.
20×20 için girdi 5×39×39, Flatten 64·10·10 = 6400 olur. Ortam ve hafıza 5×H×W ile çalışmaya devam eder.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

OBST, ROBOT, DIST = 2, 4, 5


def egocentric_view(x: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) → (B, C, 2H−1, 2W−1); robot (kanal 4) ortadaki hücrede."""
    b, c, h, w = x.shape
    xp = F.pad(x, (w - 1, w - 1, h - 1, h - 1))
    outside = F.pad(torch.zeros(1, h, w, device=x.device, dtype=x.dtype),
                    (w - 1, w - 1, h - 1, h - 1), value=1.0)
    xp[:, OBST] = xp[:, OBST] + outside
    flat = x[:, ROBOT].flatten(1).argmax(1)
    y, xx = flat // w, flat % w
    rows = y[:, None] + torch.arange(2 * h - 1, device=x.device)          # (B, 2H−1)
    cols = xx[:, None] + torch.arange(2 * w - 1, device=x.device)         # (B, 2W−1)
    bi = torch.arange(b, device=x.device)[:, None, None]
    out = xp[bi, :, rows[:, :, None], cols[:, None, :]]                   # (B, 2H−1, 2W−1, C)
    return out.permute(0, 3, 1, 2).contiguous()


class DuelingQNetwork(nn.Module):
    def __init__(self, in_channels: int = 5, size: int = 20, n_actions: int = 4, hidden: int = 256,
                 egocentric: bool = False, signed_distance: bool = False):
        super().__init__()
        # Belirgin uzaklık kanalı gözlemde (v + 1) / 2 olarak saklanır; burada v'ye geri çevrilir
        self.signed_distance = signed_distance
        self.egocentric = egocentric
        in_size = 2 * size - 1 if egocentric else size
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, in_channels, in_size, in_size)).shape[1]
        self.n_flat = n_flat
        self.value = nn.Sequential(nn.Linear(n_flat, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.advantage = nn.Sequential(nn.Linear(n_flat, hidden), nn.ReLU(), nn.Linear(hidden, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.signed_distance:
            x = torch.cat([x[:, :DIST], 2.0 * x[:, DIST:DIST + 1] - 1.0, x[:, DIST + 1:]], dim=1)
        if self.egocentric:
            x = egocentric_view(x)
        z = self.features(x)
        v = self.value(z)
        a = self.advantage(z)
        return v + a - a.mean(dim=1, keepdim=True)
