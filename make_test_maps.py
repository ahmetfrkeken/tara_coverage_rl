"""Kolay / orta / zor test haritalarını sabit tohumla bir kez üretir ve dondurur.

Bu haritalar EĞİTİMDE ASLA KULLANILMAZ. Her harita için erişilebilir hücrelerden
100 başlangıç noktası da sabit tohumla seçilir; tüm yöntemler aynı noktaları kullanır.

Çalıştırma:  python make_test_maps.py   (var olan dosyaların üzerine yazmaz; --force ile yazar)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from envs.map_generator import generate_map, largest_free_component, sample_starts

OUT = Path(__file__).parent / "envs" / "test_maps"

# Eğitim engel oranları: {0.10, 0.20, 0.30}
TEST_SPECS = {
    "kolay": {"rho": 0.15, "style": "debris", "seed": 1501,
              "aciklama": "Açık alan, dağınık küçük enkaz; iki eğitim oranının arası"},
    "orta": {"rho": 0.25, "style": "rooms", "seed": 2502,
             "aciklama": "Oda-koridor yapısı, kısmen kapalı kapılar; iki eğitim oranının arası"},
    "zor": {"rho": 0.40, "style": "collapsed", "seed": 4003,
            "aciklama": "Yıkık bina: dar geçitler, çıkmazlar, büyük enkaz; eğitim aralığının dışı"},
}
SIZE = 20
N_STARTS = 100


def sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def main(force: bool = False):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, spec in TEST_SPECS.items():
        grid_path, start_path = OUT / f"{name}.npy", OUT / f"{name}_starts.npy"
        if grid_path.exists() and not force:
            grid, starts = np.load(grid_path), np.load(start_path)
            print(f"{name}: zaten var, korunuyor")
        else:
            rng = np.random.default_rng(spec["seed"])
            grid = generate_map(SIZE, spec["rho"], spec["style"], rng=rng)
            starts = sample_starts(grid, N_STARTS, rng)
            np.save(grid_path, grid)
            np.save(start_path, starts)
        reach = largest_free_component(grid)
        meta[name] = {
            **spec,
            "boyut": SIZE,
            "engel_sayisi": int(grid.sum()),
            "gercek_engel_orani": float(grid.mean()),
            "erisilebilir_hucre": int(reach.sum()),
            "baslangic_sayisi": int(len(starts)),
            "sha256_harita": sha256(grid),
            "sha256_baslangic": sha256(starts),
        }
        print(f"{name}: rho={grid.mean():.3f}, erişilebilir={reach.sum()}, başlangıç={len(starts)}")
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


def load_test_maps():
    """{ad: (grid, starts)} sözlüğü döndürür ve dosya karmalarını doğrular."""
    meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
    out = {}
    for name in TEST_SPECS:
        grid, starts = np.load(OUT / f"{name}.npy"), np.load(OUT / f"{name}_starts.npy")
        if sha256(grid) != meta[name]["sha256_harita"]:
            raise RuntimeError(f"{name} test haritası değişmiş! (hash uyuşmuyor)")
        out[name] = (grid, starts)
    return out


def test_map_hashes() -> set[str]:
    """Eğitim sırasında test haritalarının üretilmediğini kontrol etmek için."""
    return {m["sha256_harita"] for m in json.loads((OUT / "meta.json").read_text(encoding="utf-8")).values()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="var olan test haritalarının üzerine yaz")
    main(ap.parse_args().force)
