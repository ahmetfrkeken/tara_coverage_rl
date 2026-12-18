"""Test protokolü: 3 dondurulmuş test haritası × yöntemler × 100 koşu.

Her yöntem aynı 100 başlangıç noktasını kullanır. RL ajanları eklendiğinde
(2. hafta) 100 koşu = eğitim tohumu sayısı × başlangıç noktası şeklinde dağıtılır.

Çıktılar (results/<etiket>/):
    runs.csv          koşu başına metrikler
    curves.npz        her (ortam, yöntem) için adım adım kapsama eğrileri
    summary.csv       ortam × yöntem medyan / ortalama / std / başarı oranı

Çalıştırma:  python evaluate.py --tag klasik
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from baselines.classical import BASELINES
from envs.grid_coverage_env import GridCoverageEnv
from make_test_maps import load_test_maps

ENV_LABELS = {"kolay": "Kolay", "orta": "Orta", "zor": "Zor"}


def run_episode(env: GridCoverageEnv, policy, grid, start, seed: int):
    """Tek koşu. Metrik sözlüğü ve kapsama eğrisini döndürür.

    zaman        : policy.act çağrılarının toplam süresi (karar verme süresi, saniye)
    izlem_suresi : %100 kapsamaya ulaşılan adım; ulaşılamadıysa adım sınırı (sansürlü)
    yol_uzunlugu : gerçekten yapılan hücre geçişi (çarpma girişimleri hariç)
    """
    obs, info = env.reset(seed=seed, options={"grid": grid, "start": tuple(start)})
    policy.reset(seed)
    curve = [info["coverage"]]
    decide_time = 0.0
    step95 = None
    done = False
    while not done:
        t0 = time.perf_counter()
        action = policy.act(obs)
        decide_time += time.perf_counter() - t0
        obs, _, terminated, truncated, info = env.step(action)
        curve.append(info["coverage"])
        if step95 is None and info["coverage"] >= 0.95:
            step95 = info["steps"]
        done = terminated or truncated

    n_cov = info["covered_cells"]
    rec = {
        "nihai_kapsama": info["coverage"],
        "basari": bool(info["success"]),
        "adim_95": step95 if step95 is not None else np.nan,
        "adim_100": info["steps"] if info["success"] else np.nan,
        "izlem_suresi": info["steps"],
        "yol_uzunlugu": info["path_length"],
        "tekrar_orani": info["revisits"] / n_cov,
        "carpma_sayisi": info["collisions"],
        "zaman_s": decide_time,
        "adim_basi_ms": 1000 * decide_time / max(info["steps"], 1),
        "erisilebilir_hucre": info["n_reachable"],
        "adim_siniri": info["max_steps"],
    }
    return rec, np.asarray(curve, dtype=np.float32)


def evaluate(methods: dict, test_maps: dict, n_runs: int = 100, seeds_per_method: dict | None = None):
    """methods: {ad: politika_üreten_fonksiyon(seed) }.
    seeds_per_method: {ad: [eğitim tohumları]} (RL için); verilmezse tek tohum (0)."""
    env = GridCoverageEnv(size=next(iter(test_maps.values()))[0].shape[0])
    rows, curves = [], {}
    for env_name, (grid, starts) in test_maps.items():
        starts = starts[:n_runs]
        for m_name, factory in methods.items():
            seeds = (seeds_per_method or {}).get(m_name, [0])
            per_seed = int(np.ceil(len(starts) / len(seeds)))
            t0 = time.perf_counter()
            run_curves = []
            for k, (sy, sx) in enumerate(starts):
                seed = seeds[min(k // per_seed, len(seeds) - 1)]
                policy = factory(seed)
                rec, curve = run_episode(env, policy, grid, (sy, sx), seed=1000 * seed + k)
                rows.append({"ortam": ENV_LABELS.get(env_name, env_name), "yontem": m_name,
                             "tohum": seed, "kosu": k, "baslangic_y": int(sy), "baslangic_x": int(sx),
                             **rec})
                run_curves.append(curve)
            L = max(len(c) for c in run_curves)
            arr = np.stack([np.pad(c, (0, L - len(c)), mode="edge") for c in run_curves])
            curves[f"{env_name}|{m_name}"] = arr
            sub = pd.DataFrame(rows[-len(starts):])
            print(f"  {env_name:5s} | {m_name:14s} | başarı {sub.basari.mean():5.0%} | "
                  f"medyan izlem {sub.izlem_suresi.median():6.0f} adım | "
                  f"yol {sub.yol_uzunlugu.median():6.0f} | {time.perf_counter() - t0:5.1f} s")
    return pd.DataFrame(rows), curves


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["izlem_suresi", "yol_uzunlugu", "zaman_s", "nihai_kapsama", "tekrar_orani", "adim_95"]
    g = df.groupby(["ortam", "yontem"], sort=False)
    out = g[metrics].agg(["median", "mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "basari_orani", g["basari"].mean())
    out.insert(1, "n", g.size())
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="klasik")
    ap.add_argument("--n-runs", type=int, default=100)
    args = ap.parse_args()

    test_maps = load_test_maps()
    methods = {name: (lambda seed, cls=cls: cls()) for name, cls in BASELINES.items()}
    # Rastgele yürüyüşte her koşu farklı tohum alır (run_episode içinde policy.reset(seed))

    print(f"Değerlendirme: {len(test_maps)} ortam × {len(methods)} yöntem × {args.n_runs} koşu")
    df, curves = evaluate(methods, test_maps, args.n_runs)

    out = Path("results") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "runs.csv", index=False)
    np.savez_compressed(out / "curves.npz", **curves)
    summarize(df).to_csv(out / "summary.csv", index=False)
    print(f"Kaydedildi: {out}/runs.csv, curves.npz, summary.csv")


if __name__ == "__main__":
    main()
