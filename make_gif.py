"""Yöntemleri aynı haritada, aynı başlangıç noktasından yan yana izleyen GIF üretir.

Çalıştırma:
    python make_gif.py --env orta --start 0                         # test haritası, klasik yöntemler
    python make_gif.py --env val5 --rl "D3QN-PER (tf4)=runs/pilot20_tf4/best.pt"
        # doğrulama haritası 5 + eğitilmiş ajan; RL ajanları ε_test = 0,05 ile koşar

Doğrulama haritaları (val0 … val19) train.py'deki doğrulama kümesidir: eğitimde de testte de
kullanılmaz. 4. haftadan önce RL ajanını test haritalarında izlememek için bunları kullanın.
Renkler: koyu gri = bilinmeyen, açık gri = henüz görülmemiş engel (yalnızca izleyici görür),
krem = görülen serbest, mavi = kapsanmış, siyah = görülen engel, kırmızı = robot.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from agents import D3QNPolicy
from baselines.classical import BASELINES
from envs.grid_coverage_env import GridCoverageEnv, render_rgb
from make_test_maps import load_test_maps


def rollout_frames(policy, grid, start, seed=0):
    env = GridCoverageEnv(size=grid.shape[0])
    obs, info = env.reset(seed=seed, options={"grid": grid, "start": tuple(start)})
    policy.reset(seed)
    cell = max(16, 320 // grid.shape[0])          # küçük haritalarda hücreleri büyüt
    frames = [(render_rgb(env.grid, env.known, env.covered, env.pos, cell=cell), info)]
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy.act(obs))
        frames.append((render_rgb(env.grid, env.known, env.covered, env.pos, cell=cell), info))
        done = term or trunc
    return frames


_FONTS = ("DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
          "/Library/Fonts/Arial Unicode.ttf", "C:/Windows/Fonts/arial.ttf")


def _font(size: int = 13):
    """Türkçe karakterleri (ç, ğ, ı, ö, ş, ü) içeren ilk bulunan TrueType font."""
    for name in _FONTS:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _label(img, lines):
    pad = 44
    canvas = Image.new("RGB", (img.shape[1], img.shape[0] + pad), (255, 255, 255))
    canvas.paste(Image.fromarray(img), (0, pad))
    d = ImageDraw.Draw(canvas)
    font = _font()
    for i, t in enumerate(lines):
        d.text((6, 4 + 18 * i), t, fill=(25, 25, 25), font=font)
    return np.asarray(canvas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="orta",
                    help="kolay | orta | zor (test), val0 … val19 (doğrulama) ya da sabit8 (8×8 doğrulama haritası)")
    ap.add_argument("--start", type=int, default=0,
                    help="test haritalarında 100 başlangıç noktasından hangisi (doğrulamada yok sayılır)")
    ap.add_argument("--methods", nargs="+", default=["Boustrophedon", "Açgözlü sınır"],
                    help="klasik yöntemler")
    ap.add_argument("--rl", action="append", default=[], metavar="ETİKET=YOL",
                    help="eğitilmiş ajan, ör. 'D3QN-PER=runs/pilot20_tf4/best.pt' (birden çok verilebilir)")
    ap.add_argument("--eps", type=float, default=0.05, help="RL ajanları için ε_test")
    ap.add_argument("--every", type=int, default=2, help="kaç adımda bir kare")
    ap.add_argument("--max-steps", type=int, default=600, help="GIF'te gösterilecek en çok adım")
    ap.add_argument("--out", default="results/gifs")
    args = ap.parse_args()

    if args.env == "sabit8":                      # 2. hafta 8×8 doğrulama haritası
        from train import DEFAULTS, make_validation_set
        grid, start = make_validation_set({**DEFAULTS, "size": 8, "fixed_map": True})[args.start]
        name = f"sabit8_baslangic{args.start}"
    elif args.env.startswith("val"):
        from train import DEFAULTS, make_validation_set
        grid, start = make_validation_set(DEFAULTS)[int(args.env[3:])]
        name = args.env
    else:
        grid, starts = load_test_maps()[args.env]
        start = starts[args.start]
        name = f"{args.env}_baslangic{args.start}"

    policies = {}
    for spec in args.rl:
        label, path = spec.split("=", 1)
        policies[label] = D3QNPolicy(path, eps=args.eps, device="cpu")
    policies.update({m: BASELINES[m]() for m in args.methods})
    runs = {m: rollout_frames(pol, grid, start, seed=args.start) for m, pol in policies.items()}
    for m, fr in runs.items():
        info = fr[-1][1]
        print(f"  {m:16s} kapsama %{100 * info['coverage']:5.1f} | "
              f"{'tamamlandı' if info['success'] else 'bitiremedi'} | {info['steps']} adım")
    T = min(max(len(f) for f in runs.values()), args.max_steps + 1)

    frames = []
    for t in list(range(0, T, args.every)) + [T - 1] * 15:  # sonda kısa bekleme
        panels = []
        for m, fr in runs.items():
            img, info = fr[min(t, len(fr) - 1)]
            state = f"tamamlandı · {info['steps']} adım" if info["success"] else f"adım {info['steps']}"
            panels.append(_label(img, [m, f"kapsama %{100 * info['coverage']:.1f} · {state}"]))
        gap = np.full((panels[0].shape[0], 8, 3), 255, dtype=np.uint8)
        row = panels[0]
        for p in panels[1:]:
            row = np.concatenate([row, gap, p], axis=1)
        frames.append(row)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}{'_rl' if args.rl else ''}.gif"
    imageio.mimsave(path, frames, duration=0.06, loop=0)
    print(f"GIF: {path} ({len(frames)} kare)")


if __name__ == "__main__":
    main()
