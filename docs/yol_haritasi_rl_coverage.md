# Afet Sonrası Bilinmeyen Ortamda RL ile Tam Kapsama — Proje Yol Haritası

**Ders:** Mobil Robotlar ve Uygulamaları
**Problem:** Afet sonrası arama-kurtarma alanında, bilinmeyen ve engelli bir ortamın robot tarafından eksiksiz taranması. Klasik coverage algoritmaları bu belirsizliğe uyum sağlamakta zorlanıyor.
**Kapsam dışı (şimdilik):** Pil / enerji kısıtı.
**Ana ajan:** Dueling Double DQN + Öncelikli Deneyim Tekrarı (D3QN-PER)
**Ortam:** Python, 2D ızgara (Gymnasium uyumlu)

---

## 1. RL algoritması kararı

| Seçenek | PER ile uyumlu mu? | Görülmemiş haritaya genelleme | Karar |
|---|---|---|---|
| Tablo tabanlı Q-Learning (PERM-QN gibi) | Evet | Hayır (Q tablosu konuma bağlı) | Elendi |
| PPO / A2C | Hayır (on-policy, hafıza yok) | Evet | İsteğe bağlı, PER'siz karşılaştırma |
| DQN | Evet | Evet | Ablasyon basamağı |
| Double DQN | Evet | Evet | Ablasyon basamağı |
| **Dueling Double DQN + PER** | **Evet** | **Evet** | **Ana ajan** |
| Rainbow (tam) | Evet | Evet | Öğrenci projesi için fazla karmaşık |

**Gerekçe:**

- PER bir deneyim hafızası gerektirir; bu yalnızca off-policy yöntemlerde vardır. Bu yüzden PPO/A2C ana ajan olamaz.
- Testler hiç görülmemiş haritalarda yapılacağı için ajan haritayı bir görüntü gibi okuyabilmeli (CNN). Tablo tabanlı yöntemler bu yüzden elenir.
- Double DQN, Q değerlerinin aşırı tahminini azaltır. Dueling yapı, eylemlerin çoğu zaman benzer değerde olduğu coverage görevinde öğrenmeyi kolaylaştırır.
- 4 ayrık eylem (yukarı, aşağı, sol, sağ) DQN ailesi için doğal bir eylem uzayıdır.

**Uygulama kararı:** Stable-Baselines3'ün DQN sürümünde PER ve Dueling bulunmadığı için ajan PyTorch ile sıfırdan yazılacak (yaklaşık 300 satır). Alternatif olarak PER destekli bir kütüphane (ör. Tianshou) kullanılabilir; bu durumda sürüm uyumluluğu kontrol edilmeli.

---

## 2. Varsayımlar (hocayla teyit edilmeli)

Metrik ve grafik adları için şu tanımlar varsayıldı:

| Ad | Varsayılan tanım | Birim |
|---|---|---|
| **Zaman** | Algoritmanın karar verme (hesaplama) süresi; bir görev boyunca toplam duvar saati | saniye |
| **İzlem süresi** | Görevin tamamlanması için geçen simülasyon süresi; %100 (ve ayrıca %95) kapsamaya ulaşılan adım sayısı | adım |
| **Yol uzunluğu** | Robotun gerçekten yaptığı hücre geçişi sayısı (tekrar ziyaretler dahil, çarpma girişimleri hariç) | hücre |
| "ban" grafiği | Çubuk (bar) grafik olarak yorumlandı | — |

Ek olarak raporlanacak yardımcı metrikler: nihai kapsama oranı, başarı oranı (%100'e ulaşan koşu yüzdesi) ve tekrar oranı = (yol uzunluğu − kapsanan hücre) / kapsanan hücre.

---

## 3. Ortam tasarımı

### 3.1 Harita
- Boyut: **20×20** ızgara (eğitim ve test aynı boyut; hızlı eğitim için).
- Hücre türleri (gerçek harita): serbest, engel.
- **Erişilebilir hücreler:** başlangıç noktasından flood-fill ile bulunur. Kapsama oranı yalnızca erişilebilir serbest hücrelere göre hesaplanır.
- Erişilebilir alan, serbest alanın %60'ından azsa harita yeniden üretilir.

### 3.2 Afet temalı harita üreteci
- **Enkaz kümeleri:** rastgele merkezlerden büyüyen düzensiz bloklar.
- **Oda-koridor yapısı:** duvarlar, kapılar; bazı kapılar enkazla kapalı.
- **Dar geçitler ve çıkmazlar.**
- Parametre: hedef engel oranı ρ (engel hücre sayısı / toplam hücre).

### 3.3 Algılama (bilinmeyen ortam)
- Robot başta haritayı bilmez; tüm hücreler "bilinmeyen".
- Her adımda robotun etrafındaki **r = 1** yarıçaplı (3×3) bölge görünür olur. r yapılandırılabilir olmalı.
- Kapsama tanımı: robotun üzerinden geçtiği hücre kapsanmış sayılır (1 hücrelik iz).

### 3.4 Gözlem (ajana verilen durum)
5 kanallı 20×20 tensör:

| Kanal | İçerik |
|---|---|
| 0 | Bilinmeyen hücreler |
| 1 | Bilinen serbest hücreler |
| 2 | Bilinen engeller |
| 3 | Kapsanmış hücreler |
| 4 | Robot konumu |

### 3.5 Eylemler
- 4 eylem: yukarı, aşağı, sol, sağ.
- Engele veya harita dışına gitme girişiminde robot yerinde kalır ve ceza alır.
- İsteğe bağlı **eylem maskeleme:** r ≥ 1 olduğu için komşu engeller bilinir; geçersiz eylemlerin Q değeri seçimde ve hedef hesabında −∞ yapılır.

### 3.6 Ödül fonksiyonu (başlangıç sürümü)

| Olay | Ödül |
|---|---|
| Yeni hücre kapsandı | +1,0 |
| Daha önce kapsanmış hücreye gidildi | −0,1 |
| Engele / sınıra çarpma girişimi | −1,0 |
| Her adım | −0,01 |
| Tüm erişilebilir hücreler kapsandı | +10 |

**Potansiyel tabanlı şekillendirme (önerilir):** Kapsamanın sonuna doğru DQN ajanları kalan uzak hücreleri bulamayıp döngüye girebilir. Bunu azaltmak için:

```
F(s, s') = γ·Φ(s') − Φ(s),   Φ(s) = −d(s) / d_max
```

Burada d(s), robotun en yakın kapsanmamış (bilinen serbest ya da bilinmeyen) hücreye BFS uzaklığıdır. Bu tür şekillendirme en iyi politikayı değiştirmez (Ng, Harada & Russell, 1999). Ablasyonda açık/kapalı karşılaştırılacak.

### 3.7 Bölüm sonu
- **Başarı:** tüm erişilebilir serbest hücreler kapsandı.
- **Kesme:** en çok adım sayısı = 4 × erişilebilir hücre sayısı.

### 3.8 Görselleştirme
- Matplotlib ile anlık görüntü ve kapsama ısı haritası.
- Pygame ile canlı izleme; GIF kaydı (hocaya erken çıktı için).

---

## 4. Ajan: D3QN-PER

### 4.1 Ağ mimarisi (öneri)
```
Girdi: 5×20×20
Conv(5→32, 3×3, pad=1) → ReLU
Conv(32→64, 3×3, stride=2, pad=1) → ReLU      # 10×10
Conv(64→64, 3×3, stride=2, pad=1) → ReLU      # 5×5
Flatten (64·5·5 = 1600)
├─ Değer kolu:   FC(1600→256) → ReLU → FC(256→1)      = V(s)
└─ Avantaj kolu: FC(1600→256) → ReLU → FC(256→4)      = A(s,a)
Q(s,a) = V(s) + A(s,a) − ortalama_a A(s,a)
```

### 4.2 Double DQN hedefi
```
a* = argmax_a Q_online(s', a)
y  = r + γ · (1 − done) · Q_target(s', a*)
```

### 4.3 PER (Schaul vd., 2016 — orantılı sürüm)
- Öncelik: p_i = |δ_i| + ε_PER (δ: TD hatası)
- Seçilme olasılığı: P(i) = p_i^α / Σ_k p_k^α
- Önem örnekleme ağırlığı: w_i = (N · P(i))^(−β) / max_j w_j
- Kayıp: Huber(δ) · w_i
- Veri yapısı: **sum-tree** (örnekleme ve güncelleme O(log N)).
- Yeni deneyim, o ana kadarki en yüksek öncelikle eklenir.

### 4.4 Hiperparametreler (başlangıç değerleri)

| Parametre | Değer |
|---|---|
| İndirim faktörü γ | 0,99 |
| Öğrenme oranı (Adam) | 1e-4 |
| Mini-batch | 64 |
| Hafıza boyutu | 100 000 |
| Öğrenmeye başlama | 5 000 adım |
| Hedef ağ güncellemesi | Her 2 000 adımda kopya (ya da yumuşak τ = 0,005) |
| ε-greedy | 1,0 → 0,05 (ilk 300 000 adımda doğrusal) |
| PER α | 0,6 |
| PER β | 0,4 → 1,0 (eğitim boyunca doğrusal) |
| ε_PER | 1e-6 |
| Gradyan kırpma | 10 |
| Toplam eğitim | 1–2 milyon adım |
| n-adım getiri | 1 (isteğe bağlı 3) |

---

## 5. Karşılaştırılacak yöntemler

### 5.1 Klasik (bilinmeyen ortama uyarlanmış)
1. **Rastgele yürüyüş:** alt sınır.
2. **Çevrimiçi Boustrophedon (zikzak):** zikzak tarar; sıkışınca en yakın kapsanmamış hücreye A* ile gider. Literatürdeki BA* / BSA yaklaşımının sadeleştirilmiş hali.
3. **Açgözlü sınır (frontier) yöntemi:** her adımda en yakın kapsanmamış/bilinmeyen hücreye BFS ile gider.

### 5.2 Ablasyon (PER'in ve bileşenlerin katkısı)
1. DQN
2. Double DQN
3. Dueling Double DQN (PER'siz)
4. **Dueling Double DQN + PER (ana ajan)**
5. Ana ajan − potansiyel şekillendirme

İsteğe bağlı: PPO (PER'siz, on-policy karşılaştırma).

---

## 6. Eğitim protokolü

- **Eğitim engel oranları:** ρ ∈ {0,10; 0,20; 0,30} (ayrık küme; her bölümde rastgele seçilir).
- Her bölümde yeni rastgele harita ve rastgele başlangıç noktası.
- **Müfredat (isteğe bağlı):** ilk %30'luk dilimde yalnızca ρ = 0,10, sonra tüm küme.
- **Tohumlar:** her yöntem için **5 bağımsız eğitim tohumu**.
- **Doğrulama:** her 25 000 adımda, eğitimden ayrı 20 doğrulama haritasında ortalama kapsama; en iyi model kaydedilir.
- Kayıt: TensorBoard veya CSV (bölüm ödülü, kapsama, adım sayısı, kayıp, ε, β).

---

## 7. Test protokolü

### 7.1 Üç görülmemiş test ortamı

| Ortam | Yapı | Engel oranı ρ | Eğitime göre durum |
|---|---|---|---|
| **Kolay** | Açık alan, dağınık küçük enkaz | 0,15 | İki eğitim oranının arası (iç değerleme) |
| **Orta** | Oda-koridor yapısı, kısmen kapalı kapılar | 0,25 | İki eğitim oranının arası, yeni yapı |
| **Zor** | Yıkık bina: dar geçitler, çıkmazlar, büyük enkaz kümeleri | 0,40 | Eğitim aralığının dışı (dış değerleme) |

- Üç harita sabit tohumla bir kez üretilir, `.npy` olarak dondurulur ve **eğitimde asla kullanılmaz**. Dosya karması (hash) kaydedilir.

### 7.2 100 tekrar
- Her test ortamı için **100 farklı başlangıç noktası** (erişilebilir hücrelerden sabit tohumla seçilir).
- Tüm yöntemler **aynı 100 başlangıç noktasını** kullanır.
- RL ajanları için: 5 eğitim tohumu × 20 başlangıç noktası = 100 koşu. Böylece eğitim belirsizliği de kutu grafiğe yansır.
- Deterministik açgözlü politika döngüye girebileceği için test sırasında ε_test = 0,05 kullanılır ve bu değer raporlanır.
- Not: Aynı harita ve aynı başlangıç noktasıyla deterministik bir politika 100 kez aynı sonucu verir; bu yüzden çeşitlilik başlangıç noktası ve tohumlarla sağlanır.

### 7.3 İstatistik
- Ana ajan ile her yöntem arasında **Mann-Whitney U** testi (ya da eşleştirilmiş başlangıçlar için **Wilcoxon işaretli sıra** testi), p < 0,05.
- Medyan ve çeyrekler arası aralık (IQR) tabloda raporlanır.

---

## 8. Metrikler ve grafikler

### 8.1 Koşu başına kaydedilecekler (CSV)
`ortam, yöntem, tohum, başlangıç_x, başlangıç_y, nihai_kapsama, adım_95, adım_100, yol_uzunluğu, tekrar_oranı, çarpma_sayısı, toplam_hesaplama_s, adım_başı_ms, başarı`

Ayrıca her koşu için adım adım kapsama eğrisi (`kapsama_egrisi.npy`).

### 8.2 Grafikler

**Grafik 1 — Kutu grafik (en az 100 tekrar)**
- 3 alt grafik (Kolay / Orta / Zor). Her birinde yöntemler yan yana.
- Ayrı figürler: izlem süresi, yol uzunluğu, zaman.
- Seaborn `boxplot` (+ isteğe bağlı `stripplot` ile noktalar).

**Grafik 2 — Çubuk grafik: zaman ve izlem süresi**
- x ekseni: test ortamı; renk: yöntem; çubuk: ortalama; hata çubuğu: standart sapma.
- İki panel: (a) zaman [s], (b) izlem süresi [adım].

**Grafik 3 — Kapsama oranı – zaman çizgi grafiği**
- x: adım; y: kapsama [%].
- Her yöntem için 100 koşunun ortalaması ve %95 güven bandı (gölgeli alan).
- 3 alt grafik (Kolay / Orta / Zor).

**Ek (önerilir):** eğitim eğrisi (bölüm ödülü ve kapsama – eğitim adımı, 5 tohum ortalaması ± std).

---

## 9. Klasör yapısı ve kütüphaneler

```
coverage_rl/
├── configs/
│   ├── train_d3qn_per.yaml
│   └── eval.yaml
├── envs/
│   ├── grid_coverage_env.py      # Gymnasium ortamı
│   ├── map_generator.py          # afet temalı harita üreteci
│   └── test_maps/                # kolay.npy, orta.npy, zor.npy (dondurulmuş)
├── agents/
│   ├── networks.py               # CNN + dueling başlık
│   ├── d3qn_agent.py             # Double DQN güncellemesi, ε-greedy, maske
│   └── replay/
│       ├── sum_tree.py
│       ├── prioritized_buffer.py
│       └── uniform_buffer.py     # ablasyon için
├── baselines/
│   ├── random_walk.py
│   ├── online_boustrophedon.py
│   └── greedy_frontier.py
├── train.py
├── evaluate.py                   # 3 ortam × yöntemler × 100 koşu → CSV
├── plots.py                      # kutu, çubuk, çizgi grafikleri
├── tests/                        # ortam ve sum-tree birim testleri
├── results/
└── README.md
```

**Kütüphaneler:** Python 3.10+, numpy, gymnasium, torch, pandas, matplotlib, seaborn, scipy (istatistik testleri), pygame (görselleştirme), imageio (GIF), PyYAML, tqdm, tensorboard.

---

## 10. Fazlar ve zaman çizelgesi (yaklaşık 10–12 hafta)

### Faz 0 — Kurulum (0,5 hafta)
- [ ] Git deposu, sanal ortam, `requirements.txt`
- [ ] Tohum yönetimi (numpy, torch, random)

### Faz 1 — Ortam (1,5 hafta)
- [ ] Harita üreteci (enkaz kümeleri, oda-koridor, dar geçit) ve ρ kontrolü
- [ ] Flood-fill ile erişilebilir hücre hesabı
- [ ] Algılama (r yarıçapı), 5 kanallı gözlem
- [ ] Ödül fonksiyonu, bölüm sonu koşulları, eylem maskesi
- [ ] Birim testleri (ör. tüm hücreler kapsanınca `terminated=True`)
- [ ] Pygame görselleştirme + GIF
- **Çıktı:** ortamın çalışan GIF'i

### Faz 2 — Klasik yöntemler ve değerlendirme altyapısı (1 hafta)
- [ ] Rastgele yürüyüş, çevrimiçi Boustrophedon, açgözlü sınır yöntemi
- [ ] `evaluate.py`: metrik toplama ve CSV
- [ ] `plots.py`: üç grafiğin ilk sürümü (yalnızca klasik yöntemlerle)
- **Çıktı (hocaya ilk sunum):** klasik yöntemlerin 3 test ortamındaki kutu/çubuk/çizgi grafikleri ve GIF'leri

### Faz 3 — Ajan (2 hafta)
- [ ] Sum-tree ve PER hafızası (+ birim testleri: örnekleme olasılıkları öncelikle orantılı mı?)
- [ ] CNN + dueling ağ
- [ ] DQN → Double DQN → Dueling → PER (her adımda küçük haritada (8×8) çalıştığını doğrula)
- [ ] Eylem maskeleme ve potansiyel şekillendirme

### Faz 4 — Eğitim (2 hafta)
- [ ] Hiperparametre ön taraması 10×10 haritada
- [ ] 20×20 haritada 5 tohumla tam eğitim (ana ajan)
- [ ] Eğitim eğrileri, en iyi modellerin kaydı
- **Çıktı:** eğitilmiş ajanın GIF'i ve eğitim eğrisi

### Faz 5 — Ablasyon eğitimleri (1,5 hafta)
- [ ] DQN, Double DQN, D3QN (PER'siz), şekillendirmesiz ana ajan — her biri 5 tohum

### Faz 6 — Test ve grafikler (1 hafta)
- [ ] 3 dondurulmuş test haritası × tüm yöntemler × 100 koşu
- [ ] Kutu, çubuk, çizgi grafikleri (yayın kalitesinde, 300 dpi, PDF/PNG)
- [ ] İstatistiksel testler ve özet tablo

### Faz 7 — Paketleme (1 hafta)
- [ ] README: kurulum, eğitim, test komutları
- [ ] Sonuç tablosu ve yorumlar
- [ ] (Makale için) yöntem ve deney bölümünün taslağı

---

## 11. Riskler ve önlemler

| Risk | Belirti | Önlem |
|---|---|---|
| Sonda döngüye girme | Kapsama %90 civarında takılıyor | Potansiyel tabanlı şekillendirme, ε_test = 0,05, n-adım getiri |
| DQN kararsızlığı | Kayıp patlıyor, ödül çöküyor | Huber kayıp, gradyan kırpma, hedef ağ, düşük öğrenme oranı |
| Zor ortamda (ρ = 0,40) genelleme başarısız | Zor ortamda kapsama çok düşük | Müfredat, harita yapısı çeşitliliği; sonuç olumsuzsa bile dürüstçe raporla (bulgu) |
| Eğitim yavaş | Saatte birkaç bin adım | Küçük harita, vektörleştirilmiş ortam, GPU, gözlemi numpy ile üret |
| PER yanlılığı | Eğitim sonunda performans düşüyor | β'yı 1'e doğru artır, önem örnekleme ağırlıklarını uygula |
| Kutu grafikte yapay düşük varyans | Tüm kutular tek çizgi | Farklı başlangıç noktaları ve eğitim tohumları (Bölüm 7.2) |
| Adil olmayan zaman karşılaştırması | RL'in zamanı GPU'da, klasiğin CPU'da | Tüm testleri aynı makinede, aynı cihazda (CPU) ölç ve donanımı raporla |

---

## 12. Kaynaklar

- Mnih, V. vd. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. *AAAI*.
- Wang, Z. vd. (2016). Dueling network architectures for deep reinforcement learning. *ICML*.
- Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016). Prioritized experience replay. *ICLR*. arXiv:1511.05952.
- Ng, A. Y., Harada, D., & Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *ICML*.
- Xue, Y., Tan, C. K., & Wong, W. P. (2025). An energy aware Q-learning framework for comprehensive coverage path planning in unknown complex environments. *Scientific Reports*, 15, 44724. https://doi.org/10.1038/s41598-025-28477-6
- Garrido-Castañeda, S. I., Vasquez, J. I., & Antonio-Cruz, M. (2025). Coverage path planning using actor–critic deep reinforcement learning. *Sensors*, 25(5), 1592. https://doi.org/10.3390/s25051592
- Chen, Y. vd. (2025). A complete coverage path planning algorithm for lawn mowing robots based on deep reinforcement learning. *Sensors*, 25(2), 416. https://doi.org/10.3390/s25020416
- Zhang, Y., Xie, J., Li, Y., & Liang, J. (2026). A deep reinforcement learning-based method for lawn full coverage path planning. *Applied Sciences*, 16(14), 6996. https://doi.org/10.3390/app16146996
