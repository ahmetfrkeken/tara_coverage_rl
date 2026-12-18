# Windows masaüstüne geçiş (RTX 2060 Super)

Kod GitHub'daki özel (private) depodan çekilir. Eğitim çıktıları (`runs/`) depoya girmez;
sonuçlar `CLAUDE.md`'ye yazılır. Komutlar **PowerShell** içindir.

## 0. Bir kez kurulacaklar

1. **NVIDIA sürücüsü:** NVIDIA uygulamasından (ya da nvidia.com) en güncel Game Ready / Studio sürücüsü.
   Kontrol: `nvidia-smi` → sağ üstteki "CUDA Version" **12.6 veya üstü** olmalı.
2. **Git for Windows:** https://git-scm.com/download/win (varsayılan seçenekler yeterli).
3. **Python 3.11 (64 bit):** https://www.python.org/downloads/ → kurulumda **"Add python.exe to PATH"** işaretli.
   Kontrol: `py -3.11 --version`
4. **Claude masaüstü uygulaması** (Code sekmesi için): https://claude.ai/download

## 1. Depoyu indir

```powershell
cd $HOME\Documents
git clone https://github.com/KULLANICI_ADI/tara-coverage-rl.git
cd tara-coverage-rl
```
İlk `git clone`'da GitHub girişi için tarayıcı penceresi açılır; oradan giriş yapılır.

## 2. Python ortamı

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
setx PYTHONUTF8 1
```
- Sıra önemli: önce **CUDA'lı torch**, sonra `requirements.txt` (yoksa pip CPU sürümünü kurar).
- `setx PYTHONUTF8 1`: Türkçe karakterli dosya/çıktılar için UTF-8 kipini kalıcı açar.
  **Yeni bir PowerShell penceresi aç** ki etkili olsun.
- `.venv\Scripts\activate` ile etkinleştirme istenirse ve "running scripts is disabled" hatası çıkarsa:
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`. Etkinleştirmeden de `.venv\Scripts\python` ile çalışır.

## 3. Kontroller

```powershell
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
.venv\Scripts\python -m pytest -q
```
Beklenen: `True NVIDIA GeForce RTX 2060 SUPER` ve `65 passed`.

## 4. Hız ölçümü (10 bin adım, ~2–5 dk)

```powershell
.venv\Scripts\python train.py --egocentric --shaping-gamma 1.0 --stall-limit 100 --train-freq 4 --total-steps 10000 --seed 0 --device cuda --out runs/hiz_cuda
```
Logdaki `adım/s` değeri Mac ile karşılaştırılır (Mac, tek koşu: ~157–315 adım/s; dört paralel: ~85 adım/s her biri).

## 5. Uyku ayarı

Eğitim sürerken bilgisayar uyumamalı (Mac'teki `caffeinate` Windows'ta yok):
```powershell
powercfg /change standby-timeout-ac 0
```
Ekran kapanabilir, eğitim sürer. Eski hale döndürmek için `0` yerine dakika yazılır (ör. `30`).

## 6. Uzun eğitimi başlatma

Her koşu ayrı bir PowerShell penceresinde (pencere kapanırsa koşu durur, `--resume` ile sürer):
```powershell
.venv\Scripts\python train.py --egocentric --shaping-gamma 1.0 --stall-limit 100 --train-freq 4 --total-steps 500000 --seed 0 --rewards step=0,revisit=-0.2,complete=100 --gamma-schedule 0.9 0.99 150000 400000 --shaping-norm 8 --device cuda --out runs/pilot20_G1_sched
```
Kaldığı yerden devam: `.venv\Scripts\python train.py --resume runs/pilot20_G1_sched`

## 7. Claude Code ile devam

Claude masaüstü uygulamasında Code sekmesi → klasör olarak `tara-coverage-rl` seçilir. `CLAUDE.md` projenin
tüm bağlamını (kararlar, deneyler, sonuçlar, çalışma biçimi) içerir; yeni oturum oradan devam eder.
Mac'teki konuşma geçmişi taşınmaz.

## 8. Mac ↔ Windows eşitleme

- Kod/not değişikliği yapılan makinede: `git add -A`, `git commit -m "..."`, `git push`.
- Diğer makinede çalışmaya başlamadan önce: `git pull`.
- İki makinede aynı anda aynı dosyayı değiştirmemeye dikkat.
