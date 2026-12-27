"""Yayın kalitesinde grafikler (PNG 300 dpi + PDF).

1) Kutu grafikleri (≥100 tekrar): izlem süresi, yol uzunluğu, zaman — Kolay/Orta/Zor panelleri
2) Çubuk grafik: zaman ve izlem süresi (ortalama ± std)
3) Kapsama oranı – adım çizgi grafiği (ortalama ve %95 güven bandı)
Ek: test haritaları figürü

Çalıştırma:  python plots.py --tag klasik
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ENV_ORDER = ["Kolay", "Orta", "Zor"]
ENV_KEYS = {"Kolay": "kolay", "Orta": "orta", "Zor": "zor"}

# Renk yöntemi (varlığı) izler, sırayı değil: bir yöntem hangi grafikte olursa olsun aynı renktir.
METHOD_COLORS = {
    "D3QN-PER": "#257de0",        # ana ajan (2. hafta)
    "D3QN": "#6a4ce2",            # PER'siz ablasyon (3. hafta)
    "Boustrophedon": "#f47230",
    "Açgözlü sınır": "#00b894",
    "Rastgele": "#9a9a9a",        # alt sınır, nötr gri
}
METHOD_ORDER = list(METHOD_COLORS)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

METRIC_LABELS = {
    "izlem_suresi": "İzlem süresi [adım]",
    "yol_uzunlugu": "Yol uzunluğu [hücre]",
    "zaman_ms": "Zaman (karar süresi) [ms]",
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
})


def _methods_in(df):
    present = list(dict.fromkeys(df["yontem"]))
    return [m for m in METHOD_ORDER if m in present] + [m for m in present if m not in METHOD_ORDER]


def _color(m):
    return METHOD_COLORS.get(m, INK2)


def _save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def boxplots(df, out, exclude=("Rastgele",)):
    """Her metrik için bir figür; Kolay/Orta/Zor yan yana paneller."""
    d = df[~df["yontem"].isin(exclude)]
    methods = _methods_in(d)
    rng = np.random.default_rng(0)
    for metric, label in METRIC_LABELS.items():
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
        for ax, env in zip(axes, ENV_ORDER):
            e = d[d["ortam"] == env]
            data = [e.loc[e["yontem"] == m, metric].dropna().to_numpy() for m in methods]
            bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                            medianprops=dict(color=INK, linewidth=1.6),
                            whiskerprops=dict(color=INK2, linewidth=1),
                            capprops=dict(color=INK2, linewidth=1))
            for patch, m in zip(bp["boxes"], methods):
                patch.set_facecolor(_color(m)); patch.set_alpha(0.35)
                patch.set_edgecolor(_color(m)); patch.set_linewidth(1.5)
            for i, (vals, m) in enumerate(zip(data, methods), start=1):
                jitter = rng.uniform(-0.17, 0.17, len(vals))
                ax.scatter(np.full(len(vals), i) + jitter, vals, s=7, color=_color(m),
                           alpha=0.55, linewidths=0, zorder=3)
            ax.set_xticks(range(1, len(methods) + 1), methods, rotation=25, ha="right",
                          rotation_mode="anchor")
            ax.set_title(f"{env} (n = {len(data[0]) if data else 0}/yöntem)")
            ax.grid(axis="x", visible=False)
        axes[0].set_ylabel(label)
        note = "Bitirilemeyen koşular adım sınırındaki değerle gösterilir. "
        if exclude:
            note += (f"{', '.join(exclude)} gösterilmedi (hiçbir koşuda %100'e ulaşmadığı için "
                     "değerleri adım sınırında sabit).")
        fig.text(0.01, -0.03, note, fontsize=8, color=INK2)
        fig.tight_layout()
        _save(fig, out, f"kutu_{metric}")


def bar_time_tracking(df, out, exclude=("Rastgele",)):
    """İki panel: (a) zaman [ms], (b) izlem süresi [adım]. Ortalama ± std."""
    d = df[~df["yontem"].isin(exclude)]
    methods = _methods_in(d)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    width = 0.8 / len(methods)
    x = np.arange(len(ENV_ORDER))
    for ax, metric, title in zip(axes, ["zaman_ms", "izlem_suresi"], ["(a) Zaman", "(b) İzlem süresi"]):
        for j, m in enumerate(methods):
            g = d[d["yontem"] == m].groupby("ortam")[metric]
            mean = g.mean().reindex(ENV_ORDER); std = g.std().reindex(ENV_ORDER)
            pos = x - 0.4 + width * (j + 0.5)
            ax.bar(pos, mean, width * 0.9, color=_color(m), label=m, edgecolor="white", linewidth=1)
            ax.errorbar(pos, mean, yerr=std, fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        ax.set_xticks(x, ENV_ORDER)
        ax.set_ylabel(METRIC_LABELS[metric]); ax.set_title(title, loc="left")
        if metric == "zaman_ms":              # RL ile klasikler arasında ~100 kat fark var
            ax.set_yscale("log"); ax.set_ylim(1, None)
            ax.set_ylabel(METRIC_LABELS[metric] + ", log ölçek")
        ax.grid(axis="x", visible=False)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.text(0.01, -0.03, "Çubuk: ortalama, hata çubuğu: standart sapma (her yöntem ve ortam için 100 koşu).",
             fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, out, "cubuk_zaman_izlem")


def coverage_lines(curves, df, out):
    """Kapsama [%] – adım; 100 koşunun ortalaması ve %95 güven bandı."""
    methods = _methods_in(df)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, env in zip(axes, ENV_ORDER):
        key = ENV_KEYS[env]
        xmax = 0
        ends = []
        for m in methods:
            arr = curves.get(f"{key}|{m}")
            if arr is None:
                continue
            arr = 100 * arr
            n = arr.shape[0]
            mean = arr.mean(0)
            ci = 1.96 * arr.std(0, ddof=1) / np.sqrt(n)
            steps = np.arange(len(mean))
            ax.plot(steps, mean, color=_color(m), linewidth=2, label=m)
            ax.fill_between(steps, mean - ci, np.minimum(mean + ci, 100), color=_color(m),
                            alpha=0.18, linewidth=0)
            if m != "Rastgele":
                # Ortalama eğrinin %100'e oturduğu yere kadar göster
                reach = np.argmax(mean >= 99.999) if (mean >= 99.999).any() else len(mean)
                xmax = max(xmax, reach)
            ends.append((m, mean))
        longest = max((len(mean) for _, mean in ends), default=0)
        xmax = min(int(xmax * 1.6), longest) if xmax else None
        if xmax:
            ax.set_xlim(0, xmax)
        ax.set_ylim(0, 102)
        ax.set_title(env)
        ax.set_xlabel("Adım")
    axes[0].set_ylabel("Kapsama oranı [%]")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.text(0.01, -0.03, "Çizgi: 100 koşunun ortalaması; gölgeli alan: %95 güven aralığı. "
             "Görevi bitiren koşular %100'de sabit tutulur.", fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, out, "kapsama_adim")


def test_maps_figure(out):
    from make_test_maps import TEST_SPECS, load_test_maps
    from envs.map_generator import largest_free_component
    maps = load_test_maps()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    for ax, (name, (grid, starts)) in zip(axes, maps.items()):
        img = np.ones((*grid.shape, 3))
        img[grid == 1] = (0.1, 0.1, 0.11)
        unreachable = (grid == 0) & ~largest_free_component(grid)
        img[unreachable] = (0.78, 0.78, 0.78)
        ax.imshow(img)
        ax.scatter(starts[:, 1], starts[:, 0], s=8, color="#ec4647", label="başlangıç noktası")
        spec = TEST_SPECS[name]
        ax.set_title(f"{name.capitalize()}: ρ = {grid.mean():.2f}")
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.02), fontsize=8)
    fig.text(0.01, -0.06, "Siyah: engel, açık gri: robotun ulaşamadığı serbest hücre, kırmızı: 100 başlangıç noktası.",
             fontsize=8, color=INK2)
    fig.tight_layout()
    _save(fig, out, "test_haritalari")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="klasik")
    args = ap.parse_args()
    res = Path("results") / args.tag
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(res / "runs.csv")
    df["zaman_ms"] = 1000 * df["zaman_s"]
    curves = dict(np.load(res / "curves.npz"))

    boxplots(df, out)
    bar_time_tracking(df, out)
    coverage_lines(curves, df, out)
    test_maps_figure(out)
    print(f"Grafikler: {out}")


if __name__ == "__main__":
    main()
