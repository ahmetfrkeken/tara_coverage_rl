"""Rapor grafikleri (İngilizce etiketli, IEEE sütun genişliğinde PDF). Çıktı: report/figures/

    python report/make_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agents import D3QNPolicy                                         # noqa: E402
from envs.grid_coverage_env import GridCoverageEnv                    # noqa: E402
from envs.map_generator import largest_free_component                 # noqa: E402
from make_test_maps import load_test_maps                             # noqa: E402
from plots import METHOD_COLORS                                       # noqa: E402
from tools.loop_test import maps                                      # noqa: E402

OUT = ROOT / "report" / "figures"
EN = {"D3QN-PER": "D3QN-PER", "D3QN": "D3QN", "Boustrophedon": "Boustrophedon",
      "Açgözlü sınır": "Greedy frontier", "Rastgele": "Random"}
ENVS = {"Kolay": "Easy", "Orta": "Medium", "Zor": "Hard"}
MAIN = ["D3QN-PER", "D3QN", "Boustrophedon", "Açgözlü sınır"]
FINAL = {"D3QN-PER": ["pilot20_J_visit"] + [f"final_d3qn_per_s{i}" for i in (1, 2, 3)],
         "D3QN": [f"final_d3qn_s{i}" for i in range(4)]}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.titleweight": "bold", "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def curve(run, col):
    e = pd.read_csv(ROOT / "runs" / run / "eval.csv")
    return e["step"].to_numpy() / 1000, e[col].to_numpy()


def test_maps():
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.35))
    for ax, (grid, _), name in zip(axes, load_test_maps().values(), ENVS.values()):
        img = np.ones((*grid.shape, 3))
        img[(grid == 0) & ~largest_free_component(grid)] = 0.75
        img[grid == 1] = 0.1
        ax.imshow(img)
        ax.set_title(fontsize=7, label=f"{name} ($\\rho$ = {grid.mean():.2f})")
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
    fig.tight_layout(w_pad=0.5)
    save(fig, "test_maps")


def loops():
    """Ziyaret sayısı haritası: ziyaret bilgisi olmadan ve varken aynı yeni haritada tek koşu."""
    grid, start = maps("yeni", 20, 20)[LOOP_MAP]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.95))
    for ax, run, name in zip(axes, ("pilot20_H_rel", "pilot20_J_visit"), ("Without visit information", "With visit information")):
        env = GridCoverageEnv(size=20)
        pol = D3QNPolicy(ROOT / "runs" / run / "best.pt")
        obs, info = env.reset(options={"grid": grid, "start": start})
        pol.reset(0)
        done = False
        while not done:
            obs, _, term, trunc, info = env.step(pol.act(obs))
            done = term or trunc
        v = np.ma.masked_where((grid == 1) | (env.visits == 0), env.visits)
        ax.imshow(np.where(grid == 1, 0.1, 1.0), cmap="gray", vmin=0, vmax=1)
        im = ax.imshow(v, cmap="YlOrRd", norm=matplotlib.colors.LogNorm(1, 200))
        miss = np.argwhere(env.reachable & (env.visits == 0))
        ax.scatter(miss[:, 1], miss[:, 0], marker="x", s=9, color="#257de0", linewidths=0.9)
        ax.set_title(f"{name}\n{100 * info['coverage']:.1f}% in {info['steps']} steps", fontsize=7)
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
        print("loops", LOOP_MAP, run, info["coverage"], info["steps"], env.visits.max())
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Visits per cell", fontsize=7)
    save(fig, "loops")


def ablation():
    runs = {"No compass, no visits": ("pilot20_A_g1", "#9a9a9a"), "Compass only": ("pilot20_H_rel", "#f47230"),
            "Visits only": ("pilot20_K_nocompass", "#00b894"), "Compass + visits": ("pilot20_J_visit", "#257de0")}
    fig, ax = plt.subplots(figsize=(3.5, 2.1))
    for name, (run, c) in runs.items():
        x, y = curve(run, "success_rate")
        ax.plot(x[x <= 500], 100 * y[x <= 500], color=c, label=name, linewidth=1.5)
    ax.set_xlabel("Environment steps [$\\times 10^3$]"), ax.set_ylabel("Validation success [%]"), ax.set_ylim(-3, 103)
    ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.27), ncol=2)
    save(fig, "ablation")


def training():
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.1), sharex=True)
    for ax, col, k, lab in zip(axes, ("success_rate", "mean_steps"), (100, 1), ("Success [%]", "Mean steps")):
        for m, runs in FINAL.items():
            x = curve(runs[0], col)[0]
            y = k * np.stack([curve(r, col)[1] for r in runs])
            ax.plot(x, y.mean(0), color=METHOD_COLORS[m], linewidth=1.5, label=EN[m])
            ax.fill_between(x, y.min(0), y.max(0), color=METHOD_COLORS[m], alpha=0.15, linewidth=0)
        ax.set_ylabel(lab)
    axes[0].legend(loc="lower right", ncol=2)
    axes[1].set_xlabel("Environment steps [$\\times 10^3$]")
    fig.tight_layout()
    save(fig, "training")


def box(df):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2))
    for ax, (tr, en) in zip(axes, ENVS.items()):
        data = [df[(df.ortam == tr) & (df.yontem == m)].izlem_suresi.to_numpy() for m in MAIN]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False, medianprops=dict(color="#191919"))
        for p, m in zip(bp["boxes"], MAIN):
            p.set(facecolor=METHOD_COLORS[m], alpha=0.35, edgecolor=METHOD_COLORS[m])
        for i, (v, m) in enumerate(zip(data, MAIN), 1):
            ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=3, color=METHOD_COLORS[m], alpha=0.5, linewidths=0, zorder=3)
        ax.set_xticks(range(1, 5), [EN[m] for m in MAIN], rotation=22, ha="right", rotation_mode="anchor", fontsize=7)
        ax.set_title(en), ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Tracking time [steps]")
    fig.tight_layout()
    save(fig, "box_steps")


def bars(df):
    df = df.assign(ms=1000 * df.zaman_s)
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.1))
    x = np.arange(3)
    for ax, col, lab in zip(axes, ("ms", "izlem_suresi"), ("Decision time per run [ms]", "Tracking time [steps]")):
        for j, m in enumerate(MAIN):
            g = df[df.yontem == m].groupby("ortam")[col]
            ax.bar(x - 0.3 + 0.2 * j, g.mean().reindex(ENVS), 0.18, yerr=g.std().reindex(ENVS), color=METHOD_COLORS[m],
                   label=EN[m], error_kw=dict(elinewidth=0.8, capsize=2))
        ax.set_xticks(x, ENVS.values()), ax.set_ylabel(lab), ax.grid(axis="x", visible=False)
    axes[0].set_yscale("log"), axes[0].set_ylim(1, None)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "bars")


def coverage(curves):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.1), sharey=True)
    for ax, (tr, en), xmax in zip(axes, ENVS.items(), (800, 1000, 784)):
        for m in MAIN + ["Rastgele"]:
            a = 100 * curves[f"{tr.lower()}|{m}"]
            mean, ci = a.mean(0), 1.96 * a.std(0, ddof=1) / np.sqrt(len(a))
            mean, ci = (np.pad(z, (0, max(0, xmax + 1 - len(z))), mode="edge")[:xmax + 1] for z in (mean, ci))
            ax.plot(mean, color=METHOD_COLORS[m], linewidth=1.4, label=EN[m])
            ax.fill_between(np.arange(xmax + 1), mean - ci, np.minimum(mean + ci, 100), color=METHOD_COLORS[m], alpha=0.18, linewidth=0)
        ax.set_title(en), ax.set_xlabel("Step"), ax.set_xlim(0, xmax), ax.set_ylim(0, 103)
    axes[0].set_ylabel("Coverage [%]")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "coverage")


LOOP_MAP = 3
if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "results/final/runs.csv")
    test_maps(), loops(), ablation(), training(), box(df), bars(df)
    coverage(np.load(ROOT / "results/final/curves.npz"))
