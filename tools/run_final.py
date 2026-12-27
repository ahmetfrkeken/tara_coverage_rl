"""3. hafta eğitimleri: D3QN-PER (J ayarları) tohum 1–3 ve PER'siz D3QN tohum 0–3.

Aynı anda --parallel koşu çalışır, biri bitince sıradaki başlar. Yarım kalan koşu (checkpoint'i olan)
--resume ile sürer, biten koşu atlanır; yani kesinti olursa aynı komutu yeniden çalıştırmak yeter.
D3QN-PER tohum 0, runs/pilot20_J_visit koşusudur (aynı ayarlar).

    python tools/run_final.py            # özet: runs/final_durum.log
"""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ["--size", "20", "--total-steps", "500000", "--egocentric", "--gamma", "0.9",
            "--shaping-gamma", "1.0", "--stall-limit", "100", "--distance-channel", "relative",
            "--visit-channel", "--revisit-growth"]
# İki yöntem dönüşümlü: kuyruk yarıda kesilse bile karşılaştırılabilir çiftler olsun
QUEUE = [("D3QN-PER", 1), ("D3QN", 0), ("D3QN-PER", 2), ("D3QN", 1), ("D3QN-PER", 3), ("D3QN", 2), ("D3QN", 3)]


def out_dir(method, seed):
    return ROOT / "runs" / f"final_{method.lower().replace('-', '_')}_s{seed}"


def log_path(out):
    return out.with_name(out.name + ".log")


def start(method, seed):
    out = out_dir(method, seed)
    cmd = [sys.executable, "train.py"]
    if any(out.glob("ckpt_*.pt")):
        cmd += ["--resume", str(out.relative_to(ROOT))]
    else:
        cmd += ["--method", method, "--seed", str(seed), "--out", str(out.relative_to(ROOT))] + SETTINGS
    with open(log_path(out), "a", encoding="utf-8") as f:
        return subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)


def status(out):
    """(adım, adım/s, son doğrulama satırı)"""
    if not log_path(out).exists():
        return 0, 0.0, ""
    text = log_path(out).read_text(encoding="utf-8")
    st = re.findall(r"\[\s*([\d,]+)/[\d,]+\]\s+(\d+) adım/s", text)
    val = re.findall(r"doğrulama @ [\d,]+: kapsama ([\d.]+).*?başarı ([\d.]+) \| ort\. adım (\d+)", text)
    step, sps = (int(st[-1][0].replace(",", "")), float(st[-1][1])) if st else (0, 0.0)
    return step, sps, (f"kapsama {val[-1][0]} başarı {val[-1][1]} adım {val[-1][2]}" if val else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--every", type=int, default=300, help="özet aralığı (saniye)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    waiting = [q for q in QUEUE if not (out_dir(*q) / "final.pt").exists()]
    running, failed, last = {}, [], 0.0
    while waiting or running:
        while waiting and len(running) < a.parallel:
            q = waiting.pop(0)
            running[q] = start(*q)
            print(f"{time.strftime('%H:%M')} başladı: {q[0]} tohum {q[1]}", flush=True)
        for q, p in list(running.items()):
            if p.poll() is not None:
                del running[q]
                ok = (out_dir(*q) / "final.pt").exists()
                if not ok:
                    failed.append(q)
                print(f"{time.strftime('%H:%M')} {'bitti' if ok else 'HATA (loga bak)'}: {q[0]} tohum {q[1]} | "
                      f"{status(out_dir(*q))[2]}", flush=True)
        if time.time() - last >= a.every:
            last = time.time()
            total = sum(500_000 if (out_dir(*q) / "final.pt").exists() else status(out_dir(*q))[0] for q in QUEUE)
            speed = sum(status(out_dir(*q))[1] for q in running)
            left = (len(QUEUE) * 500_000 - total) / speed / 3600 if speed and total > 80_000 else None
            print(f"{time.strftime('%H:%M')} TOPLAM %{100 * total / (len(QUEUE) * 500_000):.0f} | kalan "
                  f"{f'~{left:.1f} saat' if left else 'henüz belli değil'}", flush=True)
            for q in running:
                s, _, v = status(out_dir(*q))
                print(f"      {q[0]:9s} tohum {q[1]}: %{s / 5000:.0f} | son doğrulama: {v or '-'}", flush=True)
        time.sleep(5)
    print(f"{time.strftime('%H:%M')} KUYRUK BİTTİ" + (f" | hatalı: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
