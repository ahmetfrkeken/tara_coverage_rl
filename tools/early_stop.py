"""Koşan eğitimleri izleyip doğrulamada ilerleme durunca erken durdurur.

Kural: adım ≥ --min-step iken, son --patience doğrulamada en iyi ortalama adım (tam kapsamada)
en az --min-delta adım iyileşmediyse süreç durdurulur (SIGTERM). Checkpoint ve best.pt diskte
kaldığı için koşu istenirse `train.py --resume` ile sürdürülebilir.

    python tools/early_stop.py runs/pilot20_C_macro_g90 runs/pilot20_D_macro_g99
"""
import argparse
import os
import signal
import subprocess
import time
from pathlib import Path

import pandas as pd


def pid_of(run: str):
    """Koşunun python sürecinin pid'i (caffeinate / kabuk sarmalayıcıları değil)."""
    out = subprocess.run(["pgrep", "-f", "--", f"train.py.*--out {run}( |$)"],
                         capture_output=True, text=True).stdout
    for p in (int(x) for x in out.split()):
        cmd = subprocess.run(["ps", "-o", "command=", "-p", str(p)], capture_output=True, text=True).stdout
        first = os.path.basename(cmd.split()[0]) if cmd.split() else ""
        if first not in ("caffeinate", "zsh", "bash", "sh", "nohup"):
            return p
    return None


def check(run: str, min_step: int, patience: int, min_delta: float):
    f = Path(run) / "eval.csv"
    if not f.exists():
        return None
    e = pd.read_csv(f)
    score = e.mean_steps.where(e.mean_coverage >= 0.999, float("inf"))
    if e.step.iloc[-1] < min_step or len(e) <= patience:
        return None
    best_before = score.iloc[:-patience].min()
    best_recent = score.iloc[-patience:].min()
    if best_recent > best_before - min_delta:
        return f"son {patience} doğrulamada iyileşme yok (en iyi {best_before:.1f}, son en iyi {best_recent:.1f})"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--min-step", type=int, default=300_000)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--min-delta", type=float, default=2.0)
    ap.add_argument("--every", type=int, default=60)
    a = ap.parse_args()
    active = list(a.runs)
    while active:
        for run in list(active):
            log = Path(run + ".log")
            if log.exists() and ("Bitti" in log.read_text(encoding="utf-8") or "Traceback" in log.read_text(encoding="utf-8")):
                print(f"{run}: bitti", flush=True)
                active.remove(run)
                continue
            reason = check(run, a.min_step, a.patience, a.min_delta)
            if reason:
                pid = pid_of(run)
                if pid:
                    os.kill(pid, signal.SIGTERM)
                with open(log, "a", encoding="utf-8") as fh:
                    fh.write(f"ERKEN DURDURULDU: {reason}\n")
                print(f"{run}: erken durduruldu — {reason}", flush=True)
                active.remove(run)
        time.sleep(a.every)
    for run in a.runs:
        e = pd.read_csv(Path(run) / "eval.csv")
        full = e[e.mean_coverage >= 0.999]
        b = full.loc[full.mean_steps.idxmin()] if len(full) else e.iloc[-1]
        print(f"{run}: son adım {int(e.step.iloc[-1]):,} | en iyi ort. adım {b.mean_steps:.1f} "
              f"(@{int(b.step):,}, başarı {b.success_rate:.2f})")
        print(e[["step", "mean_coverage", "success_rate", "mean_steps"]].iloc[::2].to_string(index=False))


if __name__ == "__main__":
    main()
