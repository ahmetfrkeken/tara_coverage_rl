# CLAUDE.md — TARA projesi bağlamı

Bu dosya, projede çalışan Claude oturumları için bağlamdır. Kullanıcıyla Türkçe konuş;
kodda değişken adları İngilizce, yorumlar ve grafik etiketleri Türkçe.

**Çalışma biçimi:** Kullanıcı Q-learning biliyor, sinir ağlarını bu projede öğreniyor; kavramları
Q-learning benzetmeleriyle ve somut sayılarla anlat. Eğitim, uzun iş ya da büyük değişikliği
**kullanıcıya sormadan başlatma** ("devam edelim mi?" sorusu onay değildir). Beklerken ne yapıldığını,
yüzdesini ve kalan süreyi yaz; uzun eğitimlerde logu izlemek için Terminal sekmesi aç.
Commit mesajlarına ve PR açıklamalarına **Claude ortak yazar satırı (`Co-Authored-By: Claude ...`) ya da
"Generated with Claude Code" ekleme**: kullanıcı GitHub katkılarında Claude'un adını istemiyor.

## Proje
**TARA (Tam Alan Robotik Arama):** Afet sonrası bilinmeyen, engelli 2D ızgarada
(20×20) pekiştirmeli öğrenme ile tam kapsama (coverage path planning).
Mobil Robotlar ve Uygulamaları dersi projesi; ileride makaleye dönüşebilir.
Toplam süre 4 hafta. **1. hafta bitti, şimdi 2. hafta** (ajan yazıldı, 8×8 doğrulandı, 20×20 pilot eğitim sürüyor).

## Sabit kararlar (değiştirmeden önce kullanıcıya sor)
- Ana ajan: **Dueling Double DQN + Öncelikli Deneyim Tekrarı (D3QN-PER)**, PyTorch ile sıfırdan.
  PER, Schaul vd. 2016 orantılı sürüm, sum-tree. α = 0,6; β 0,4 → 1,0; ε_PER = 1e-6.
- Tek ablasyon: PER'siz D3QN (aynı ağ, düzgün dağılımlı hafıza).
- Pil / enerji kısıtı YOK (kapsam dışı).
- Ortam bilinmeyen: robot yalnızca r = 1 (3×3) penceresini görür. Gerçek harita yalnızca simülatörde.
- Gözlem 5×20×20: bilinmeyen, bilinen serbest, bilinen engel, kapsanmış, robot.
- Eylemler: 0 yukarı, 1 aşağı, 2 sol, 3 sağ. Eylem maskesi: `env.action_masks()`.
- Ödül: yeni hücre +1, tekrar −0,1, çarpma −1, adım −0,01, tamamlama +10.
  Potansiyel tabanlı şekillendirme `potential_shaping=True` ile açılır; **Φ = −BFS uzaklığı / 8**
  (`shaping_norm=8`, eğitimde varsayılan açık). Kullanıcı onayıyla 2. haftada Φ = −d / (H·W)'den
  değiştirildi: eski formülde sinyal 20×20'de adım başına 1/400'e düşüyordu. 8×8 deneyinde −d/8
  daha hızlı öğrendi (%90+ başarı 80k'da, en kötü başlangıç kapsaması %96).
- Eğitim: ρ ∈ {0,10; 0,20; 0,30}, üç yapı türü (debris, rooms, collapsed), her bölüm yeni harita.
- Test: `envs/test_maps/` altındaki dondurulmuş kolay (0,15), orta (0,25), zor (0,40) haritalar.
  **Eğitimde asla kullanılmaz.** `load_test_maps()` hash doğrular.
- 100 tekrar: RL için 4 eğitim tohumu × 25 başlangıç noktası (`evaluate.evaluate(seeds_per_method=...)`).
  Test sırasında ε_test = 0,05.
- Metrikler: zaman (karar süresi), izlem süresi (adım), yol uzunluğu.
  Grafikler: kutu (100 tekrar), çubuk (zaman + izlem süresi), kapsama %–adım çizgisi.
- Klasik karşılaştırmalar (hazır): Rastgele, Çevrimiçi Boustrophedon (BA* benzeri), Açgözlü sınır.
- Renkler `plots.py` içindeki METHOD_COLORS'ta; ana ajanın adı tam olarak "D3QN-PER", ablasyonun "D3QN".

**PER ağırlık normalizasyonu:** w_i parti içindeki en büyük ağırlığa bölünür (tüm hafıza
üzerinden min-tree ile değil). Global normalizasyon bu ortamda ortalama ağırlığı ~0,003'e
düşürüp öğrenmeyi durduruyordu (2. hafta, 8×8 denemesi).

## Hiperparametreler (başlangıç)
γ 0,99 · Adam lr 1e-4 · batch 64 · hafıza 100k · öğrenmeye başlama 5k adım ·
hedef ağ her 2k adımda kopya · ε 1,0 → 0,05 (ilk 300k adım) · gradyan kırpma 10 ·
Huber kayıp · toplam 0,5–1M adım (yetmezse harita 15×15).

Ağ: Conv(5→32,3×3) → Conv(32→64,3×3,s2) → Conv(64→64,3×3,s2) → Flatten 1600 →
değer kolu FC256→1, avantaj kolu FC256→4; Q = V + A − ort(A). Geçersiz eylemler
seçimde ve Double DQN hedefinde −∞ ile maskelenir.

## Eğitim altyapısı kuralları
- **Donanım (18 Aralık'tan itibaren):** eğitim kullanıcının **Windows masaüstünde** (RTX 2060 Super
  8 GB, CUDA) yapılıyor; MacBook M1 Pro (MPS) ikinci makine. Kod iki makine arasında **GitHub'daki özel
  depo** ile taşınıyor (`git pull` / `git push`); `runs/` depoya girmez, sonuçlar bu dosyaya yazılır.
  Kurulum ve komutlar: `docs/windows_kurulum.md`. Colab kurulmadı.
- **Python ortamı:** proje kökündeki `.venv`. Mac: `.venv/bin/python` (sistem Python 3.9.6, `python`
  komutu yok). Windows: `.venv\Scripts\python` (Python 3.11, CUDA'lı torch), `PYTHONUTF8=1` ayarlı.
  Kod 3.9 uyumlu kalmalı; dosya okuma/yazmada `encoding="utf-8"` açıkça verilmeli.
- **Cihaz (ölçüldü, 2. hafta):** `--device auto` → cuda > mps > cpu. 20×20, 10k adımlık deneme:
  MPS train-freq 1 ≈ 88 adım/s, MPS train-freq 4 ≈ 315 adım/s, CPU (1 iş parçacığı) train-freq 4
  ≈ 63 adım/s. macOS arm64 PyTorch'ta MKLDNN yok, CPU konvolüsyonu yavaş; çok iş parçacığı
  CPU'da daha da yavaşlatıyor. MPS'te güncelleme ~10 ms (çekirdek başlatma yükü), fused Adam açık.
- **Hız ölçümü:** `train.py` her `--log-every` adımda adım/saniye ve tahmini kalan süreyi yazar.
  `--train-freq` varsayılanı 4 (Mnih vd. 2015 ile aynı; 1M adım MPS'te ~1 saat). Ancak 8×8'de
  train-freq 4 ile 60k adım (15k güncelleme) yetmedi, train-freq 1 ile 90k adımda %100'e ulaşıldı.
  20×20 için seçim, tohum 0 pilot koşularıyla (tf1 ve tf4 paralel) yapılacak.
- **Paralel MPS:** 4 koşu aynı anda MPS'te neredeyse doğrusal ölçekleniyor (8×8 tf1: tek başına
  ~100, dördü birlikte her biri ~95 adım/s). GPU yükü değil çekirdek başlatma gecikmesi darboğaz.
- **Ekran:** `caffeinate -i` sistem uykusunu engeller ama ekran kararır (eğitim sürer). Kapak
  kapatılırsa (harici ekran yoksa) Mac uyur ve eğitim duraklar; `--resume` ile devam edilir.
- **Checkpoint ve devam (zorunlu):** `train.py`, belirli aralıklarla (ör. her 50k adımda ve
  her doğrulamada) tam eğitim durumunu kaydetmeli ve `--resume <klasör>` ile kaldığı
  yerden devam edebilmeli. Kaydedilecekler:
  ağ ve hedef ağ ağırlıkları, optimizer durumu, adım sayacı, ε ve β değerleri,
  PER hafızası (deneyimler + sum-tree öncelikleri), tüm RNG durumları
  (numpy, torch, python `random`, ortamın `np_random`), en iyi doğrulama skoru, kayıt CSV'si.
  Kayıt atomik olmalı (geçici dosyaya yaz, sonra yeniden adlandır) ki kesinti dosyayı bozmasın.
  Son iki checkpoint tutulsun.
- **Çıktı klasörü:** `--out` parametresi; Colab'da Google Drive yolu verilebilsin
  (ör. `/content/drive/MyDrive/tara_runs/...`).
- **Paralel koşu:** Her eğitim kendi tohumu ve kendi çıktı klasörüyle bağımsız süreç olarak
  çalışabilmeli; `torch.set_num_threads` parametresi olsun ki 3–4 koşu aynı anda dönebilsin.
- **Uyku:** Mac'te uzun eğitimler `caffeinate -i python train.py ...` ile başlatılmalı. Windows'ta
  `caffeinate` yok: `powercfg /change standby-timeout-ac 0` ile uyku kapatılır.
- **Colab yedeği (gerekirse):** `notebooks/colab_train.ipynb` — Drive'ı bağla, depoyu
  GitHub'dan çek, `pip install -r requirements.txt`, `--resume` ile eğitimi başlat/sürdür.
  Claude Code Colab'ı doğrudan çalıştıramaz; kod GitHub üzerinden aktarılır.

## 4 haftalık plan
1. ✅ Ortam, harita üreteci, test haritaları, klasik yöntemler, değerlendirme, grafikler.
2. ⏳ D3QN-PER: `agents/` altında sum_tree.py, prioritized_buffer.py, uniform_buffer.py,
   networks.py, d3qn_agent.py; `train.py`. ✅ 8×8 doğrulandı (tek sabit harita, 20 başlangıcın
   hepsinde %100 kapsama, 90k adım, `runs/exp8/A_temel`). ✅ Sum-tree birim testleri.
   20×20 pilot, mutlak gözlem (5×20×20, şimdiki sabit karar): **başarısız**. tf4 300k adımda
   doğrulama kapsaması ~%10, ε düştükçe eğitim kapsaması %65 → %19. Ajan yeni komşu hücreyi
   eskiye yalnızca %47 oranında tercih ediyor (8×8'de %87): tam bağlantılı katman yerel kuralı
   her robot konumu için ayrı öğrenmek zorunda kalıyor. Koşular durduruldu (`runs/pilot20_tf1|tf4`).
   ⏳ Deneysel `--egocentric` (ağ içinde robot merkezli 5×39×39 görünüm, Flatten 6400):
   γ 0,99 ile 300k'da doğrulama %47 (mutlak gözlemde %12), ama döngüdeki durumlar için Q ≈ 75–100
   (gerçekte negatif) → UDUD döngüleri. γ denemesi (egosentrik, tf4, `--gamma`):
   γ 0,99 → 425k'da %51 · γ 0,95 → 300k'da %81 · **γ 0,9 → 300k'da %84** (en iyi; ε düştükçe
   eğitim kapsaması artıyor, γ 0,99'da azalıyordu). 1M sonucu (`runs/pilot20_ego_g90`, 2 sa):
   en iyi doğrulama 950k'da **%92,8** (min %70), ama **başarı oranı ~%0–5**: ajan %85–93'e
   hızlı çıkıp son hücreler uzaktayken döngüye giriyor, bölüm adım sınırında bitiyor. Doğrulama
   gürültülü (komşu ölçümler %80–93 arası). γ 0,95 1M'de en iyi %86,9 (650k). Darboğaz artık
   "uzaktaki sınıra gitme"; olası çözüm: BFS uzaklık alanını gözleme 6. kanal olarak eklemek
   (sabit karar değişikliği → onay), daha güçlü şekillendirme, 15×15.
   GIF'ler (best.pt, 950k): `results/gifs/val{1,4,8}_rl.gif` (doğrulama haritaları, test değil).
   **Döngünün kök nedeni (hesapla bulundu):** F = γΦ(s') − Φ(s), Φ = −d/8 ile hedeften uzaklaşmanın
   F'si (d(1−γ) − γ)/8; γ 0,9'da d > 9 iken artı. Çıkmaz sokakta / uzak sınırda gidip gelmek kârlı.
   Kullanıcı onayıyla A/B deneyi (egosentrik, γ 0,9, tf4, `--stall-limit 100`, 4 Aralık başladı):
   **A** `--shaping-gamma 1.0` (F = Φ(s') − Φ(s); gidiş-dönüş toplamı 0) → `runs/pilot20_A_g1`;
   **B** A + `--distance-channel` (6. kanal: BFS uzaklık alanı max(0, 255−4d)/255, gözlemden
   hesaplanır, hafızada uint8) → `runs/pilot20_B_g1_dist`. Hız: A ~157, B ~148 adım/s (paralel).
   `--stall-limit`: eğitimde 100 adım yeni hücre yoksa bölüm kesilir; doğrulamada kapalı.
   `D3QNPolicy` 6 kanallı modeli 5 kanallı ortamda (evaluate/make_gif) kanalı kendisi ekleyerek çalıştırır.
   **A/B sonucu (1M, ~2 sa): iyileşme yok.** En iyi doğrulama A %90,9 (875k), B %91,4 (850k);
   son 10 ölçüm ort. A %87,9, B %86,1 (γ 0,9 eski: en iyi %92,8). Başarı hâlâ ~%0–5.
   Teşhis (doğrulama haritaları): d ≥ 2 iken ajan d'yi azaltan yönü ~%50 seçiyor (rastgele yürüyüş),
   B'de uzaklık kanalı varken bile. Q(doğru) − Q(yanlış) ort. ~0 (|fark| ~0,3 gürültü), oysa anlık
   ödül farkı bile +0,25. ε = 0'da kapsama ε = 0,05'tekinden düşük (%72 vs %87): deterministik döngü.
   Sonuç: uçtan uca DQN "uzak sınıra dönme" alt problemini 1M adımda öğrenemiyor. Kullanıcıya sunulan
   seçenekler: (1) BFS kaçış yedeği (d ≥ 2 iken en yakın hedefe kısa yol, yerelde RL), (2) "en yakın
   sınıra git" makro eylemi (5. eylem, SMDP indirimi γ^k; hafıza zaten geçiş başına γ^k tutuyor),
   (3) daha güçlü şekillendirme (norm 2). **Kullanıcı (2) makro eylemi seçti (4 Aralık).**
   **Makro eylem** (`--macro-action`, eylem 4 = `MACRO`): en yakın hedefe BFS kısa yolu, yeni hücre
   kapsayınca durur; yalnızca kapsanmamış serbest komşu yokken geçerli (yerel kararlar ajanda).
   Ödül Σ γ^j r_j, hafızada indirim γ^k (SMDP; `store` kuyruğu (s, a, r, k) tutar). Eğitim adım
   sayacı ve ε takvimi ajan kararı sayar (ızgara adımı değil). `D3QNPolicy` makroyu 4 eylemli
   ortamda aynı `macro_next_action` ile ızgara adımlarına açar (evaluate/make_gif değişmedi; test var).
   Referans (20 doğrulama haritası, ort. adım): "makro + ilk kapsanmamış komşu" kuralı = Açgözlü sınır
   381,1 (birebir aynı) · Boustrophedon 382,9. RL'nin katkısı ancak bunun altına inerse var.
   Koşular (egosentrik, g = 1, kesme 100, tf4): **C** γ 0,9 `runs/pilot20_C_macro_g90`,
   **D** γ 0,99 `runs/pilot20_D_macro_g99` (4 Aralık başladı, ~1 sa 40 dk). Rastgele eylemle bile
   başarı %100; artık ölçüt doğrulamadaki ortalama adım.
   **C/D sonucu: başarısız, 300k'da `tools/early_stop.py` ile durduruldu** (300k'dan sonra 6
   doğrulama iyileşme yoksa SIGTERM). Ort. adım eğitimle **kötüleşti**: C 499 (25k, ~rastgele) →
   ~700–800; D 433 → ~1100 ve başarı %15–60. Teşhis (300k ckpt): makro geçerliyken ajan makroyu
   yalnızca %5–6 seçiyor (≈ ε), Q(makro) < en iyi ızgara Q'su. Neden: makronun gerçek değeri en iyi
   ızgara adımları dizisine eşit (aynı yol), yani beraberlik; ızgara Q'ları döngülü bootstrap ve max
   yanlılığıyla şişince makro kaybediyor. γ 0,99'da Q ~40–60 ve yeni komşuyu seçme %56 (γ 0,9'da %87).
   Öneri: hedef yokken makroyu zorunlu kıl (ızgara eylemleri maskeli; RL yalnızca yeni komşu
   varken karar verir) → seçenek 1'e yakın melez. Kullanıcı onayı bekleniyor.
   Kalıcı yapmak (egosentrik + γ 0,9) gözlem/ağ sabit kararını değiştirir → **kullanıcı onayı gerekli**.
   **Ödül deneyi (18 Aralık, kullanıcının hocasının önerileriyle, saf RL'ye son şans):** yeni `--rewards`
   seçeneği (ör. `step=0,revisit=-0.2,complete=100`). Gerekçe: adım cezası tekrar cezasıyla gereksiz;
   +100 tamamlama yalnızca γ 0,99'da görünür (γ 0,9'da 100 adım uzaktan 0,003); şekillendirme yön veriyor.
   2×2 (egosentrik, g = 1, kesme 100, tf4, 500k, tohum 0, hepsi aynı ödül): **R1** γ 0,9 Φ = −d/8
   `runs/pilot20_R1_g90_n8` · **R2** γ 0,9 Φ = −d/2 `runs/pilot20_R2_g90_n2` · **R3** γ 0,99 −d/8
   `runs/pilot20_R3_g99_n8` · **R4** γ 0,99 −d/2 `runs/pilot20_R4_g99_n2`. Dördü paralel ~90 adım/s (~1,5 sa).
   Ölçüt: doğrulama başarı oranı; hiçbiri belirgin artmazsa (< %30) melez yönteme geçilecek.
   **150k'da pil nedeniyle durduruldu** (checkpoint'ler var, `--resume` ile sürer). Doğrulama kapsaması
   25k → 150k: R1 %78,7 → %80,9 · R2 %67,7 → %76,1 · R3 %78,8 → %47,8 · R4 %69,0 → %49,7; başarı hepsinde 0.
   γ 0,9 koşuları eski koşularla aynı düzeyde (150k'da A %72,6, ego_g90 %77,8); γ 0,99 koşuları yine
   ε düştükçe kötüleşiyor (+100 tamamlama ve güçlü şekillendirme bunu önlemedi). Kullanıcı ayrıca
   γ takvimi (0,9 → 0,99) önerdi: `--gamma-schedule G0 G1 S0 S1` eklendi (S0'a kadar G0, S1'e kadar doğrusal G1; hedefte o anki γ kullanılır, `agent.dynamic_gamma`; yalnızca n-adım 1 ve makrosuz). 18 Aralık akşamı R1–R4 150k'dan `--resume` ile 500k'ya sürdürüldü.
   **R1–R4 sonucu (500k, başarısız):** en iyi doğrulama / 425–500k ortalaması / en kötü haritada ort.:
   R1 %91,4 (350k) / %82,4 / %35 · R2 %83,1 / %78,9 / %16 · R3 %78,8 (25k) / %56,5 / %17 ·
   R4 %69,0 (25k) / %61,3 / %16; **başarı hepsinde 0**. Karşılaştırma: eski A %89,0 / %83,2 / %34.
   Yani hocanın ödülü (adım 0, tekrar −0,2, tamamlama +100) eskiyle aynı (R1 ≈ A); güçlü şekillendirme
   (−d/2) γ 0,9'da kötüleştirdi; γ 0,99 ödül değişikliğine rağmen çöktü (%79 → %45, sonra %60'a toparlandı).
   %30 başarı ölçütü karşılanmadı. Sıradaki (kullanıcı istedi): Windows'ta γ takvimi koşusu G1
   (`--gamma-schedule 0.9 0.99 150000 400000`, R1 ayarları); o da başarısızsa melez yönteme geçiş konuşulacak.
   Sonraki olası kollar: daha güçlü şekillendirme (γ 0,9'da), 15×15 harita, daha uzun eğitim.
   8×8 deneyleri (`runs/exp8/`): n-adım getiri (n = 3) belirgin şekilde kötüleştirdi; kodda
   `--n-step` seçeneği var ama varsayılanı 1 ve kullanılmıyor.
3. Ana ajanı 4 tohumla, PER'siz D3QN'i 4 tohumla eğit. Doğrulama: her 25k adımda
   20 ayrı haritada ortalama kapsama, en iyi model kaydı. Eğitim eğrileri.
4. 100 tekrarlı test, grafikler, Mann-Whitney U testi, kısa rapor.

## Komutlar
```bash
python -m pytest                      # 65 test (γ takvimi, ödül seçeneği, sum-tree, PER, ajan, n-adım, birebir devam testi dahil)
caffeinate -i python train.py --seed 0 --out runs/d3qn_per_s0
python train.py --resume runs/d3qn_per_s0
python evaluate.py --tag klasik
python plots.py --tag klasik
python make_gif.py --env zor --start 0
```

## 1. hafta sonuçları (medyan izlem süresi, adım; %100 başarı)
Kolay: Boustrophedon 402, Açgözlü 409 · Orta: 390, 407 · Zor: 287, 290.
Rastgele hiçbir koşuda bitiremedi. Klasik yöntemler güçlü rakipler.

## Belgeler
`docs/yol_haritasi_rl_coverage.md`: ayrıntılı yol haritası (10–12 haftalık ilk sürüm;
güncel plan yukarıdaki 4 haftalık plandır).
