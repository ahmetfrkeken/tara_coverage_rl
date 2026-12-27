"""Mann-Whitney U testi: 100 tekrarlı testte yöntem çiftleri arasındaki fark şans eseri mi?

Her ortam ve metrik için iki yönlü test; p değerleri Holm yöntemiyle düzeltilir (metrik başına tüm
karşılaştırmalar birlikte). A12: ilk yöntemin rastgele bir koşusunun ikinciden küçük (daha iyi) çıkma
olasılığı (beraberlik 0,5 sayılır; 0,5 = fark yok). Bitirilemeyen koşular adım sınırındaki değerle girer.
Not: aynı eğitim tohumunun 25 koşusu birbirinden tam bağımsız değildir; tohum başına medyanlar da yazılır.

    python tools/mann_whitney.py --tag final
"""
import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import mannwhitneyu

METRICS = ["izlem_suresi", "yol_uzunlugu", "zaman_s"]


def holm(p):
    order = sorted(range(len(p)), key=lambda i: p[i])
    out, worst = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(p) - rank) * p[i]))
        out[i] = worst
    return out


def compare(df, methods):
    rows = []
    for metric in METRICS:
        part = []
        for env, e in df.groupby("ortam", sort=False):
            for a, b in combinations(methods, 2):
                x, y = (e.loc[e.yontem == m, metric].to_numpy() for m in (a, b))
                u, p = mannwhitneyu(x, y, alternative="two-sided")
                part.append({"metrik": metric, "ortam": env, "A": a, "B": b, "medyan_A": pd.Series(x).median(),
                             "medyan_B": pd.Series(y).median(), "A12": 1 - u / (len(x) * len(y)), "U": u, "p": p})
        for row, ph in zip(part, holm([r["p"] for r in part])):
            rows.append({**row, "p_holm": ph, "anlamli": ph < 0.05})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    res = Path("results") / ap.parse_args().tag
    df = pd.read_csv(res / "runs.csv")
    methods = [m for m in dict.fromkeys(df.yontem) if m != "Rastgele"]
    out = compare(df, methods)
    out.to_csv(res / "mann_whitney.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_columns", 20)
    print(out.round(4).to_string(index=False))
    print("\nTohum başına medyan izlem süresi ve başarı:")
    rl = df[df.yontem.str.startswith("D3QN")]
    print(rl.groupby(["ortam", "yontem", "tohum"], sort=False)
          .agg(izlem=("izlem_suresi", "median"), basari=("basari", "mean")).unstack("tohum").to_string())


if __name__ == "__main__":
    main()
