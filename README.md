# Afet Sonrası Bilinmeyen Ortamda RL ile Tam Kapsama (coverage_rl)

Mobil Robotlar ve Uygulamaları dersi projesi. Robot, haritasını bilmediği engelli bir
2D ızgarada (20×20) tüm erişilebilir alanı taramaya çalışır. Ana ajan (2. hafta):
**Dueling Double DQN + Öncelikli Deneyim Tekrarı (D3QN-PER)**.

## Durum: 2. hafta sürüyor

- [x] Afet temalı harita üreteci (enkaz, oda-koridor, yıkık bina)
- [x] Gymnasium ortamı (bilinmeyen ortam, r = 1 algılama, 5 kanallı gözlem, eylem maskesi)
- [x] Dondurulmuş 3 test haritası (kolay / orta / zor) + her biri için 100 başlangıç noktası
- [x] Klasik yöntemler: Rastgele, Çevrimiçi Boustrophedon (BA* benzeri), Açgözlü sınır
- [x] Değerlendirme (3 ortam × yöntem × 100 koşu → CSV) ve grafikler
- [x] D3QN-PER ajanı (`agents/`), `train.py` (checkpoint + `--resume`)
- [ ] 8×8 doğrulaması, 20×20 eğitimi

## Kurulum

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Komutlar

```bash
python -m pytest                       # birim testleri (56 test)
python make_test_maps.py               # test haritaları (zaten var; üzerine yazmaz)
python evaluate.py --tag klasik        # 3 ortam × 3 yöntem × 100 koşu  (~10 s)
python plots.py --tag klasik           # grafikler -> results/klasik/figures/
python make_gif.py --env zor --start 0 # yöntemleri yan yana izleyen GIF -> results/gifs/
```

Ortamı canlı izlemek için:

```python
from envs import GridCoverageEnv
from baselines.classical import OnlineBoustrophedon
env = GridCoverageEnv(render_mode="human")
obs, info = env.reset(seed=0)
pol = OnlineBoustrophedon()
done = False
while not done:
    obs, r, term, trunc, info = env.step(pol.act(obs))
    done = term or trunc
```

## Ortam

| Öğe | Tanım |
|---|---|
| Harita | 20×20; 0 = serbest, 1 = engel; haritanın dışı duvar |
| Bilinmeyen ortam | Robot haritayı bilmeden başlar; her adımda etrafındaki 3×3 pencere görünür (r = 1). Gerçek harita yalnızca simülatörde; kapsama oranı ve bitiş koşulu için kullanılır. |
| Erişilebilir hücreler | Başlangıçtan flood-fill ile; kapsama oranı bunlara göre |
| Gözlem (5×20×20) | bilinmeyen, bilinen serbest, bilinen engel, kapsanmış, robot konumu |
| Eylemler | 0 yukarı, 1 aşağı, 2 sol, 3 sağ; engele çarpınca yerinde kalır |
| Ödül | yeni hücre +1; tekrar −0,1; çarpma −1; adım −0,01; tamamlama +10; potansiyel şekillendirme Φ = −d/8 (eğitimde açık) |
| Bölüm sonu | tüm erişilebilir hücreler kapsandı (başarı) ya da 4 × erişilebilir hücre adım |

Eğitim haritaları: ρ ∈ {0,10; 0,20; 0,30}, üç yapı türünden rastgele.

## Test haritaları (eğitimde asla kullanılmaz)

| Ortam | Yapı | ρ | Erişilebilir hücre |
|---|---|---|---|
| Kolay | dağınık enkaz | 0,15 | 335 |
| Orta | oda-koridor, kısmen kapalı kapılar | 0,25 | 300 |
| Zor | yıkık bina, dar geçit ve çıkmazlar | 0,40 (eğitim aralığı dışı) | 196 |

Dosyalar `envs/test_maps/` altında; `meta.json` SHA-256 karmalarını tutar ve
`load_test_maps()` her yüklemede doğrular.

## Metrikler (`results/<etiket>/runs.csv`)

| Sütun | Tanım |
|---|---|
| `zaman_s` | Karar verme süresi: bir görev boyunca `policy.act` çağrılarının toplamı (s) |
| `izlem_suresi` | Görevin süresi [adım]: başarılıysa %100'e ulaşılan adım, değilse adım sınırı |
| `yol_uzunlugu` | Gerçekten yapılan hücre geçişi (çarpmalar hariç) |
| `adim_95` | %95 kapsamaya ulaşılan adım |
| `nihai_kapsama`, `basari`, `tekrar_orani`, `carpma_sayisi` | yardımcı metrikler |

Klasik yöntemler deterministiktir; 100 koşunun çeşitliliği 100 farklı başlangıç noktasından gelir.
RL ajanları için 100 koşu = eğitim tohumu × başlangıç noktası olarak dağıtılır (`evaluate.evaluate`
fonksiyonunun `seeds_per_method` parametresi).

## Eğitim (D3QN-PER)

```bash
caffeinate -i python train.py --seed 0 --out runs/d3qn_per_s0          # ana ajan
caffeinate -i python train.py --method D3QN --seed 0 --out runs/d3qn_s0 # PER'siz ablasyon
python train.py --resume runs/d3qn_per_s0                               # kesintiden sonra devam
```

| Parametre | Anlamı |
|---|---|
| `--device auto\|cpu\|mps\|cuda` | Hesap cihazı |
| `--train-freq 1\|4` | Kaç ortam adımında bir gradyan güncellemesi |
| `--threads N` | `torch.set_num_threads`; aynı anda birkaç koşu için |
| `--no-shaping` | Potansiyel tabanlı şekillendirmeyi kapat (varsayılan: açık, Φ = −d/8) |
| `--shaping-norm K` | Φ = −d / K (varsayılan 8) |
| `--shaping-gamma G` | F = G·Φ(s′) − Φ(s); varsayılan γ. 1,0 uzak hedefte gidip gelmeyi kârsız yapar |
| `--stall-limit N` | Eğitimde N adım yeni hücre yoksa bölümü kes (doğrulamada kapalı) |
| `--macro-action` | 5. eylem: en yakın kapsanmamış/bilinmeyen hücreye en kısa yoldan git (SMDP, γ^k) |
| `--distance-channel` | Gözleme 6. kanal: en yakın hedefe BFS uzaklık alanı (deneysel) |
| `--egocentric` | Ağ girdisini robot merkezli görünüme çevir (deneysel) |
| `--gamma G` | İndirim faktörü (varsayılan 0,99) |
| `--n-step N` | n-adım getiri (varsayılan 1; 8×8'de n = 3 kötüleştirdi) |
| `--stop-after N` | Bu süreçte N adım at, checkpoint al ve çık |

Çıktı klasörü: `config.json`, `ckpt_XXXXXXXX.pt` (tam durum: ağlar, optimizer, PER hafızası ve
sum-tree, tüm RNG'ler, ortam, kayıtlar; son ikisi tutulur, atomik yazılır), `best.pt` (en iyi
doğrulama), `final.pt`, `episodes.csv`, `eval.csv`. Doğrulama her 25k adımda, eğitim ve testten
ayrı 20 haritada (sabit tohum 900000+i) ε = 0,05 ile yapılır; skor ortalama kapsama
(eşitlikte daha az adım).

## Klasör yapısı

```
agents/          sum_tree, prioritized_buffer, uniform_buffer, networks, d3qn_agent
train.py         eğitim döngüsü, checkpoint / devam
runs/            eğitim çıktıları
envs/            ortam, harita üreteci, test_maps/
baselines/       klasik yöntemler
make_test_maps.py, evaluate.py, plots.py, make_gif.py
tests/           birim testleri
results/klasik/  runs.csv, summary.csv, curves.npz, figures/
results/gifs/    karşılaştırma GIF'leri
```
