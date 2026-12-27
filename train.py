"""D3QN-PER (ve PER'siz D3QN ablasyonu) eğitimi.

Her bölümde yeni rastgele harita (ρ ∈ {0,10; 0,20; 0,30}, üç yapı türü) ve rastgele
başlangıç. Test haritaları (envs/test_maps) burada hiç kullanılmaz; doğrulama, sabit
tohumla üretilen ayrı 20 haritada yapılır.

Çıktı klasörü (--out):
    config.json          eğitim ayarları
    ckpt_XXXXXXXX.pt     tam eğitim durumu (son iki tanesi tutulur; atomik yazılır)
    best.pt              en iyi doğrulama skorlu ağ ağırlıkları (evaluate için)
    final.pt             eğitim sonundaki ağ ağırlıkları
    episodes.csv         bölüm başına kayıt
    eval.csv             doğrulama kayıtları

Örnekler:
    caffeinate -i python train.py --seed 0 --out runs/d3qn_per_s0
    python train.py --resume runs/d3qn_per_s0                 # kaldığı yerden devam
    python train.py --method D3QN --seed 0 --out runs/d3qn_s0  # PER'siz ablasyon
    python train.py --size 8 --fixed-map --total-steps 60000 \\
        --eps-decay-steps 30000 --learning-starts 1000 --target-update 1000 \\
        --eval-every 5000 --out runs/sanity8                  # 8×8 doğrulama
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agents import D3QNAgent, PrioritizedReplayBuffer, UniformReplayBuffer
from envs import GridCoverageEnv, RewardConfig, STYLES, generate_map, sample_starts

VAL_SEED = 900_000          # doğrulama haritaları: eğitim akışından bağımsız sabit tohum
FIXED_MAP_SEED = 12_345     # --fixed-map için harita tohumu

DEFAULTS = dict(
    method="D3QN-PER", size=20, seed=0, total_steps=1_000_000,
    out=None, device="auto", threads=None, train_freq=4,
    gamma=0.99, lr=1e-4, batch_size=64, buffer_size=100_000,
    learning_starts=5_000, target_update=2_000,
    eps_start=1.0, eps_end=0.05, eps_decay_steps=300_000,
    alpha=0.6, beta_start=0.4, beta_end=1.0, per_eps=1e-6, grad_clip=10.0,
    gamma_schedule=None,   # [γ_başlangıç, γ_son, adım_başlangıç, adım_son]: γ bu aralıkta doğrusal artar
    rewards=None,   # None → RewardConfig varsayılanları; dict ile tek tek değiştirilebilir
    potential_shaping=True, shaping_norm=8.0, shaping_gamma=None, stall_limit=None,
    distance_channel=False, visit_channel=False, revisit_growth=False, macro_action=False, force_macro=False, n_step=1, egocentric=False, rho_choices=[0.10, 0.20, 0.30], styles=list(STYLES),
    fixed_map=False, fixed_map_rho=0.20, fixed_map_style="debris",
    eval_every=25_000, eval_maps=20, eval_eps=0.05,
    ckpt_every=50_000, log_every=5_000, stop_after=None,
)
# --resume ile kaydedilmiş ayarların üzerine yazılabilecek (davranışı değiştirmeyen) alanlar
RESUME_OVERRIDABLE = ("device", "threads", "total_steps", "stop_after", "log_every")


# --------------------------------------------------------------------------- yardımcılar
def linear(start: float, end: float, step: int, duration: int) -> float:
    frac = min(1.0, step / max(1, duration))
    return start + frac * (end - start)


def gamma_at(schedule, step: int) -> float:
    """γ takvimi: adım_başlangıç'a kadar γ_başlangıç, adım_son'a kadar doğrusal artış, sonra γ_son."""
    g0, g1, s0, s1 = schedule
    if step <= s0:
        return float(g0)
    return float(g0 + (g1 - g0) * min(1.0, (step - s0) / max(1.0, s1 - s0)))


def pick_device(name: str) -> str:
    if name != "auto":
        if name == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS kullanılamıyor")
        if name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA kullanılamıyor")
        return name
    # 10k adımlık deneme (M1 Pro, 20×20, train-freq 4): MPS ~315 adım/s, CPU ~63 adım/s.
    # macOS arm64 PyTorch'ta MKLDNN olmadığı için CPU'da konvolüsyon yavaş.
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_csv(rows: list, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, path)


def fixed_grid(cfg: dict) -> np.ndarray:
    rng = np.random.default_rng(FIXED_MAP_SEED)
    return generate_map(cfg["size"], cfg["fixed_map_rho"], cfg["fixed_map_style"], rng)


def make_validation_set(cfg: dict) -> list:
    """(harita, başlangıç) çiftleri. Tüm tohumlar ve yöntemler aynı kümeyi kullanır."""
    n = cfg["eval_maps"]
    if cfg["fixed_map"]:
        grid = fixed_grid(cfg)
        starts = sample_starts(grid, n, np.random.default_rng(VAL_SEED))
        return [(grid, tuple(s)) for s in starts]
    rhos, styles = cfg["rho_choices"], cfg["styles"]
    out = []
    for i in range(n):
        rng = np.random.default_rng(VAL_SEED + i)
        rho = rhos[i % len(rhos)]
        style = styles[(i // len(rhos)) % len(styles)]
        grid = generate_map(cfg["size"], rho, style, rng)
        out.append((grid, tuple(sample_starts(grid, 1, rng)[0])))
    return out


def run_validation(agent: D3QNAgent, val_set: list, eps: float, seed: int = 0,
                   force_macro: bool = False) -> dict:
    """Tüm doğrulama haritalarını aynı anda koşturur (ileri geçişler partilenir).
    Eğitimin RNG'lerine dokunmaz; kendi sabit tohumlu RNG'sini kullanır."""
    rng = np.random.default_rng(seed)
    # Doğrulamada kesme yok (stall_limit kapalı): metrik, değerlendirmedeki gibi tam adım sınırıyla
    dist = agent.distance_mode
    macro = agent.n_actions == 5
    envs = [GridCoverageEnv(size=g.shape[0], distance_channel=dist, visit_channel=agent.visit_channel,
                            macro_action=macro,
                            force_macro=force_macro, gamma=agent.gamma) for g, _ in val_set]
    obs = [e.reset(options={"grid": g, "start": s})[0] for e, (g, s) in zip(envs, val_set)]
    results = [None] * len(envs)
    active = list(range(len(envs)))
    agent.online.eval()
    while active:
        acts = agent.act_batch(np.stack([obs[i] for i in active]),
                               np.stack([envs[i].action_masks() for i in active]), eps, rng)
        still = []
        for i, a in zip(active, acts):
            obs[i], _, term, trunc, info = envs[i].step(int(a))
            if term or trunc:
                results[i] = info
            else:
                still.append(i)
        active = still
    agent.online.train()
    cov = np.array([r["coverage"] for r in results])
    steps = np.array([r["steps"] for r in results])
    succ = np.array([r["success"] for r in results])
    return {"mean_coverage": float(cov.mean()), "min_coverage": float(cov.min()),
            "success_rate": float(succ.mean()), "mean_steps": float(steps.mean()),
            "median_steps": float(np.median(steps))}


def rng_states(agent_rng: np.random.Generator) -> dict:
    st = {"python": random.getstate(), "numpy_global": np.random.get_state(),
          "torch_cpu": torch.get_rng_state(), "agent_rng": agent_rng.bit_generator.state}
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        st["torch_mps"] = torch.mps.get_rng_state()
    return st


def set_rng_states(st: dict, agent_rng: np.random.Generator) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy_global"])
    torch.set_rng_state(st["torch_cpu"])
    agent_rng.bit_generator.state = st["agent_rng"]
    if "torch_cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["torch_cuda"])
    if "torch_mps" in st and torch.backends.mps.is_available():
        torch.mps.set_rng_state(st["torch_mps"])


def latest_checkpoint(folder: Path) -> Path | None:
    ckpts = sorted(folder.glob("ckpt_*.pt"))
    return ckpts[-1] if ckpts else None


def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    return f"{sec // 3600:d}sa {sec % 3600 // 60:02d}dk"


# --------------------------------------------------------------------------- eğitim
def train(cfg: dict, resume: str | Path | None = None, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    ckpt = None
    if resume is not None:
        out = Path(resume)
        path = latest_checkpoint(out)
        if path is None:
            raise FileNotFoundError(f"{out} içinde checkpoint yok")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        saved = dict(ckpt["config"])
        for k in RESUME_OVERRIDABLE:
            if cfg.get(k) is not None:
                saved[k] = cfg[k]
        saved["stop_after"] = cfg.get("stop_after")
        cfg = saved
        log(f"Devam: {path.name} (adım {ckpt['step']:,})")
    else:
        cfg = {**DEFAULTS, **{k: v for k, v in cfg.items() if v is not None}}
        if cfg["out"] is None:
            cfg["out"] = f"runs/{cfg['method'].lower().replace('-', '_')}_{cfg['size']}x{cfg['size']}_s{cfg['seed']}"
        out = Path(cfg["out"])
        if latest_checkpoint(out) is not None:
            raise FileExistsError(f"{out} içinde checkpoint var; devam için --resume {out} kullanın")
    out.mkdir(parents=True, exist_ok=True)
    cfg["out"] = str(out)

    if cfg.get("threads"):
        torch.set_num_threads(int(cfg["threads"]))
    device = pick_device(cfg["device"])
    if cfg["method"] not in ("D3QN-PER", "D3QN"):
        raise ValueError("method: 'D3QN-PER' ya da 'D3QN'")
    use_per = cfg["method"] == "D3QN-PER"

    # Tohumlar (devamda checkpoint'teki RNG durumları bunların üzerine yazılır)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent_rng = np.random.default_rng(seed + 1)

    size = cfg["size"]
    obs_shape = (5 + bool(cfg.get("distance_channel")) + bool(cfg.get("visit_channel")), size, size)
    if cfg.get("force_macro"):
        cfg["macro_action"] = True           # katı melez makroyu gerektirir
    n_actions = 5 if cfg.get("macro_action") else 4
    sched = cfg.get("gamma_schedule")
    if sched:
        if int(cfg.get("n_step", 1)) != 1 or cfg.get("macro_action"):
            raise ValueError("γ takvimi yalnızca n-adım 1 ve makrosuz eğitimde destekleniyor")
        cfg["gamma"] = float(sched[0])
    agent = D3QNAgent(obs_shape, n_actions=n_actions, device=device, gamma=cfg["gamma"], lr=cfg["lr"],
                      grad_clip=cfg["grad_clip"], egocentric=bool(cfg.get("egocentric", False)),
                      distance_mode=cfg.get("distance_channel") or None,
                      visit_channel=bool(cfg.get("visit_channel")))
    agent.dynamic_gamma = bool(sched)
    if use_per:
        buffer = PrioritizedReplayBuffer(cfg["buffer_size"], obs_shape, n_actions,
                                         alpha=cfg["alpha"], eps=cfg["per_eps"])
    else:
        buffer = UniformReplayBuffer(cfg["buffer_size"], obs_shape, n_actions)
    reset_opts = {"grid": fixed_grid(cfg)} if cfg["fixed_map"] else None
    val_set = make_validation_set(cfg)

    if ckpt is None:
        env = GridCoverageEnv(size=size, rho_choices=cfg["rho_choices"], styles=cfg["styles"],
                              rewards=cfg.get("rewards"),
                              potential_shaping=cfg["potential_shaping"],
                              shaping_norm=cfg.get("shaping_norm"), gamma=cfg["gamma"],
                              shaping_gamma=cfg.get("shaping_gamma"), stall_limit=cfg.get("stall_limit"),
                              distance_channel=cfg.get("distance_channel") or False,
                              visit_channel=bool(cfg.get("visit_channel")),
                              revisit_growth=bool(cfg.get("revisit_growth")),
                              macro_action=bool(cfg.get("macro_action")),
                              force_macro=bool(cfg.get("force_macro")))
        obs, _ = env.reset(seed=seed, options=reset_opts)
        pending = deque()   # n-adım getiri için henüz hafızaya yazılmamış (s, a, r) üçlüleri
        step = episode = 0
        ep_ret, ep_len, loss_sum, loss_n = 0.0, 0, 0.0, 0
        best_score = None
        episodes_log, eval_log = [], []
        elapsed = 0.0
        with open(out / "config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    else:
        agent.load_state_dict(ckpt["agent"])
        buffer.load_state_dict(ckpt["buffer"])
        set_rng_states(ckpt["rng"], agent_rng)
        env, obs = ckpt["env"], ckpt["obs"]
        pending = deque(ckpt.get("pending", []))
        step, episode = ckpt["step"], ckpt["episode"]
        ep_ret, ep_len, loss_sum, loss_n = ckpt["episode_state"]
        best_score = ckpt["best_score"]
        episodes_log, eval_log = ckpt["episodes_log"], ckpt["eval_log"]
        elapsed = ckpt["elapsed"]

    total = int(cfg["total_steps"])
    stop_after = cfg.get("stop_after")
    sg = cfg.get("shaping_gamma")
    sg_txt = f" (F içinde g = {sg})" if sg is not None else ""
    rw = RewardConfig(**(cfg.get("rewards") or {}))
    log(f"Ödül: yeni {rw.new_cell} | tekrar {rw.revisit}{' × ziyaret (en çok 10)' if cfg.get('revisit_growth') else ''} | çarpma {rw.collision} | "
        f"adım {rw.step} | tamamlama {rw.complete}")
    log(f"Yöntem {cfg['method']} | {size}×{size} | tohum {seed} | cihaz {device} | "
        f"iş parçacığı {torch.get_num_threads()} | train-freq {cfg['train_freq']} | "
        f"şekillendirme {'açık' if cfg['potential_shaping'] else 'kapalı'}"
        f"{' (norm ' + str(cfg.get('shaping_norm')) + ')' if cfg.get('shaping_norm') else ''}"
        f"{sg_txt} | "
        f"γ {cfg['gamma'] if not sched else f'{sched[0]} → {sched[1]} ({int(sched[2]):,}–{int(sched[3]):,})'} | kesme {cfg.get('stall_limit') or 'yok'} | "
        f"{obs_shape[0]} kanal{' (belirgin uzaklık)' if cfg.get('distance_channel') == 'relative' else ''}{' (ziyaret sayısı)' if cfg.get('visit_channel') else ''} | {n_actions} eylem{' (katı melez)' if cfg.get('force_macro') else ''} | n-adım {cfg.get('n_step', 1)} | {'egosentrik' if cfg.get('egocentric') else 'mutlak'} gözlem | çıktı {out}")

    n_step, gamma = int(cfg.get("n_step", 1)), cfg["gamma"]

    def store(next_obs, terminated, done, next_mask):
        """n-adım geçişleri hafızaya yazar: (s_t, a_t, Σ γ^j r_{t+j}, s_{t+k}, γ^k).
        Makro eylem k ızgara adımı sürer; ödülü zaten Σ γ^j r_j, indirimi γ^k (SMDP). Kuyrukta
        (s, a, r, k) tutulur; indirimler ızgara adımı sayısına göre birikir.
        Bölüm bitince (sonlanma ya da kesme) kuyruktaki tüm kısa geçişler boşaltılır."""
        while pending and (done or len(pending) >= n_step):
            ret, disc = 0.0, 1.0
            for item in pending:
                ret += disc * item[2]
                disc *= gamma ** (item[3] if len(item) > 3 else 1)
            o, a = pending.popleft()[:2]
            buffer.add(o, a, ret, next_obs, terminated, next_mask, disc)
            if not done:
                break

    def eps_at(s):
        return linear(cfg["eps_start"], cfg["eps_end"], s, cfg["eps_decay_steps"])

    def beta_at(s):
        return linear(cfg["beta_start"], cfg["beta_end"], s, total)

    def write_logs():
        if episodes_log:
            atomic_csv(episodes_log, out / "episodes.csv")
        if eval_log:
            atomic_csv(eval_log, out / "eval.csv")

    def save_checkpoint():
        state = {
            "config": cfg, "step": step, "episode": episode,
            "eps": eps_at(step), "beta": beta_at(step),
            "agent": agent.state_dict(), "buffer": buffer.state_dict(),
            "rng": rng_states(agent_rng), "env": env, "obs": obs, "pending": list(pending),
            "episode_state": (ep_ret, ep_len, loss_sum, loss_n),
            "best_score": best_score, "episodes_log": episodes_log, "eval_log": eval_log,
            "elapsed": elapsed + (time.perf_counter() - t_start),
        }
        atomic_save(state, out / f"ckpt_{step:08d}.pt")
        for old in sorted(out.glob("ckpt_*.pt"))[:-2]:
            old.unlink()
        write_logs()

    def save_weights(name, extra=None):
        atomic_save({"online": {k: v.cpu() for k, v in agent.online.state_dict().items()},
                     "obs_shape": obs_shape, "config": cfg, "step": step, **(extra or {})},
                    out / name)

    t_start = time.perf_counter()
    t_win, s_win = t_start, step
    steps_this_run = 0
    saved_at = step

    while step < total:
        if stop_after is not None and steps_this_run >= int(stop_after):
            break
        eps = eps_at(step)
        a = agent.act(obs, env.action_masks(), eps, agent_rng)
        next_obs, r, term, trunc, info = env.step(a)
        pending.append((obs, a, r, info.get("macro_steps", 1)))
        store(next_obs, term, term or trunc, env.action_masks())
        step += 1
        steps_this_run += 1
        ep_ret += r
        ep_len += info.get("macro_steps", 1)

        if term or trunc:
            episodes_log.append({
                "step": step, "episode": episode, "return": round(ep_ret, 4),
                "coverage": round(info["coverage"], 4), "length": ep_len,
                "success": int(info["success"]), "collisions": info["collisions"],
                "eps": round(eps, 4), "beta": round(beta_at(step), 4),
                "loss": round(loss_sum / loss_n, 6) if loss_n else np.nan,
            })
            episode += 1
            ep_ret, ep_len, loss_sum, loss_n = 0.0, 0, 0.0, 0
            obs, _ = env.reset(options=reset_opts)
        else:
            obs = next_obs

        if sched:
            agent.gamma = env.gamma = gamma_at(sched, step)
        if step > cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            batch = buffer.sample(cfg["batch_size"], agent_rng, beta=beta_at(step))
            loss, td = agent.update(batch)
            buffer.update_priorities(batch["idx"], td)
            loss_sum += loss
            loss_n += 1

        if step % cfg["target_update"] == 0:
            agent.sync_target()

        if step % cfg["log_every"] == 0:
            now = time.perf_counter()
            sps = (step - s_win) / max(now - t_win, 1e-9)
            t_win, s_win = now, step
            recent = episodes_log[-100:]
            cov = np.mean([e["coverage"] for e in recent]) if recent else float("nan")
            suc = np.mean([e["success"] for e in recent]) if recent else float("nan")
            log(f"[{step:>9,}/{total:,}] {sps:6.0f} adım/s | kalan ~{fmt_time((total - step) / sps)} | "
                f"bölüm {episode} | son100 kapsama {cov:.3f} başarı {suc:.2f} | "
                f"ε {eps:.3f} β {beta_at(step):.3f}{f' γ {agent.gamma:.3f}' if sched else ''}", flush=True)
            write_logs()

        if step % cfg["eval_every"] == 0 or step == total:
            t0 = time.perf_counter()
            res = run_validation(agent, val_set, cfg["eval_eps"], force_macro=bool(cfg.get("force_macro")))
            score = [res["mean_coverage"], -res["mean_steps"]]
            is_best = best_score is None or score > best_score
            if is_best:
                best_score = score
                save_weights("best.pt", {"val": res})
            eval_log.append({"step": step, **{k: round(v, 4) for k, v in res.items()},
                             "best": int(is_best), "eps": round(eps, 4)})
            log(f"  doğrulama @ {step:,}: kapsama {res['mean_coverage']:.3f} "
                f"(min {res['min_coverage']:.3f}) | başarı {res['success_rate']:.2f} | "
                f"ort. adım {res['mean_steps']:.0f} | {time.perf_counter() - t0:.1f} s"
                f"{'  ★ en iyi' if is_best else ''}", flush=True)
            save_checkpoint()
            saved_at = step
        elif step % cfg["ckpt_every"] == 0:
            save_checkpoint()
            saved_at = step

    if saved_at != step:
        save_checkpoint()
    if step >= total:
        save_weights("final.pt")
    write_logs()
    wall = elapsed + time.perf_counter() - t_start
    log(f"Bitti: adım {step:,} | toplam süre {fmt_time(wall)} | çıktı {out}")
    return {"out": str(out), "step": step, "best_score": best_score, "agent": agent,
            "episodes_log": episodes_log, "eval_log": eval_log}


# --------------------------------------------------------------------------- CLI
def parse_rewards(text: str) -> dict:
    """'step=0,revisit=-0.2,complete=100' → {'step': 0.0, 'revisit': -0.2, 'complete': 100.0}.
    Anahtarlar RewardConfig alanları: new_cell, revisit, collision, step, complete."""
    allowed = set(RewardConfig.__dataclass_fields__)
    out = {}
    for part in text.split(","):
        key, sep, val = part.partition("=")
        key = key.strip()
        if not sep or key not in allowed:
            raise argparse.ArgumentTypeError(
                f"geçersiz ödül '{part}'; biçim anahtar=değer, anahtarlar: {sorted(allowed)}")
        out[key] = float(val)
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="D3QN-PER / D3QN eğitimi")
    ap.add_argument("--method", choices=["D3QN-PER", "D3QN"])
    ap.add_argument("--resume", metavar="KLASÖR", help="klasördeki son checkpoint'ten devam et")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--size", type=int)
    ap.add_argument("--total-steps", type=int)
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--threads", type=int, help="torch.set_num_threads (paralel koşular için)")
    ap.add_argument("--train-freq", type=int, help="kaç ortam adımında bir gradyan güncellemesi (1 ya da 4)")
    ap.add_argument("--gamma", type=float, help="indirim faktörü γ (varsayılan 0,99)")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--buffer-size", type=int)
    ap.add_argument("--learning-starts", type=int)
    ap.add_argument("--target-update", type=int)
    ap.add_argument("--eps-decay-steps", type=int)
    ap.add_argument("--eval-every", type=int)
    ap.add_argument("--eval-maps", type=int)
    ap.add_argument("--ckpt-every", type=int)
    ap.add_argument("--log-every", type=int)
    ap.add_argument("--stop-after", type=int, help="bu süreçte en çok bu kadar adım at, kaydet ve çık")
    ap.add_argument("--no-shaping", dest="potential_shaping", action="store_false", default=None,
                    help="potansiyel tabanlı şekillendirmeyi kapat")
    ap.add_argument("--n-step", type=int, help="n-adım getiri (varsayılan 1)")
    ap.add_argument("--gamma-schedule", type=float, nargs=4, metavar=("G0", "G1", "S0", "S1"),
                    help="γ takvimi: S0 adımına kadar G0, S1'e kadar doğrusal G1'e çıkar (ör. 0.9 0.99 100000 400000)")
    ap.add_argument("--rewards", type=parse_rewards, metavar="ANAHTAR=DEĞER,...",
                    help="ödül değerlerini değiştir, ör. step=0,revisit=-0.2,complete=100")
    ap.add_argument("--shaping-norm", type=float,
                    help="Φ = −d / shaping-norm (varsayılan 8); küçük değer güçlü şekillendirme")
    ap.add_argument("--shaping-gamma", type=float,
                    help="F = g·Φ(s') − Φ(s) içindeki g (varsayılan: γ); 1,0 gidip gelmeyi kârsız yapar")
    ap.add_argument("--stall-limit", type=int,
                    help="eğitimde bu kadar adım yeni hücre yoksa bölümü kes (varsayılan: kapalı)")
    ap.add_argument("--distance-channel", nargs="?", const=True, choices=["relative"], default=None,
                    help="gözleme 6. kanal: en yakın hedefe BFS uzaklık alanı (deneysel); "
                         "'relative': robota göre belirgin fark")
    ap.add_argument("--visit-channel", action="store_true", default=None,
                    help="gözleme son kanal: her hücreye kaç kez gelindiği, min(n, 10) / 10")
    ap.add_argument("--revisit-growth", action="store_true", default=None,
                    help="tekrar cezası ziyaretle büyür: revisit · min(n, 10)")
    ap.add_argument("--macro-action", action="store_true", default=None,
                    help="5. eylem: en yakın kapsanmamış/bilinmeyen hücreye en kısa yoldan git")
    ap.add_argument("--force-macro", action="store_true", default=None,
                    help="katı melez: yeni komşu varken yalnızca ona giden hamleler, yoksa yalnızca makro")
    ap.add_argument("--egocentric", action="store_true", default=None,
                    help="ağ girdisini robot merkezli görünüme çevir (deneysel)")
    ap.add_argument("--fixed-map", action="store_true", default=None,
                    help="tek sabit harita (8×8 doğrulaması için)")
    return ap.parse_args(argv)


def main(argv=None):
    # Windows'ta çıktı dosyaya yönlendirilince varsayılan kodlama UTF-8 değil; γ, Φ, ★ gibi
    # karakterler hata vermesin
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = vars(parse_args(argv))
    resume = args.pop("resume")
    train(args, resume=resume)


if __name__ == "__main__":
    sys.exit(main())
