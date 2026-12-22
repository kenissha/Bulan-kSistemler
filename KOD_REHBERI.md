# Kod Rehberi — sunuma ve kod sorularına hazırlık

Bu belge, hocanın "kodu açıp soru sorduğu" bölüm için hazırlanmıştır. Her başlıkta önce **ne yaptığı**, sonra **nerede olduğu** (dosya:satır), sonra da **olası sorular ve cevapları** var.

> Sınıfta açılacak dosyalar (bu sırayla): `src/fuzzy_clustering.py` → `src/cbfcn.py` → `src/demo.py` (çalıştır) → `src/mamdani_triage.py` (kural tabanı) → gerekirse `src/kural_tabani.py`, `src/metrics.py`.

---

## 0. Büyük resim: veri nasıl akıyor?

```
data/fraud_oracle.csv
      │  data_prep.load_vifd()          → X (15.100 × 42), y (892 dolandırıcılık)
      ▼
CBFCNClassifier.fit(X, y)                (cbfcn.py)
  1) Z = [X | y]  →  FuzzyKMeansNoise.fit(Z)        (fuzzy_clustering.py)
  2) merkezlerin x kısmı → U = üyelikler (n × 9)
  3) her küme k için [X | μ, μ², e^μ, ln μ], μ > α olanlar
  4) her kümeye ayrı model  (models.base_models → LR, XGB, ...)
  5-6) predict_proba: P = Σ P_k·μ_k / Σ μ_k        (Eş. 13)
  7) best_threshold: eşik 0,00 … 1,00
      ▼
metrics.evaluate()  → AUC, H, Brier, duyarlılık, özgüllük, F1
      ▼
mamdani_triage.infer(skor, küme riski) → 9 kural → rutin / ek belge / uzman
```

Canlı gösterim için: `python src/demo.py` (~30 sn). Hepsini sırayla ekrana basar.

---

## 1. `src/fuzzy_clustering.py` — FKM ve gürültü kümesi (FKMN)

### 1.1 Uzaklık: `squared_distances` (satır 25)
`‖x − v‖² = ‖x‖² − 2·x·v + ‖v‖²` açılımıyla tüm örnek-merkez uzaklıklarını **döngüsüz** (matris çarpımıyla) hesaplar. Sonuç `(n, c)` matrisidir. Negatif/sıfır çıkmasın diye `EPS` ile alttan kırpılır.

### 1.2 Üyelik formülü: `memberships_from_distances` (satır 32–46)
Makale Eş. 8: `μ_k,i = 1 / Σ_l (d_k,i / d_l,i)^(2/(m−1))`.
Kodda eşdeğer yazımı: `w_ik = (d²_ik)^(−1/(m−1))`, sonra satır toplamına bölünür (satır 45–46).

- **Satır 44 (`R = D2 / D2.min(...)`)**: sayısal kararlılık. Her satırı en küçük uzaklığa bölmek oranları değiştirmez (pay ve payda aynı sayıyla bölünür) ama m → 1'e yaklaşınca üs büyür ve `d²^(−5)` gibi değerler taşabilir; bunu önler.
- Neden `2/(m−1)` değil `1/(m−1)`? Çünkü kodda uzaklığın **karesi** (`d²`) kullanılıyor: `(d²)^(1/(m−1)) = d^(2/(m−1))`.

### 1.3 FKM iterasyonu: `FuzzyKMeans._single_run` (satır 81–93)
1. `_init_centers` (satır 73): k-means++ benzeri başlangıç; uzak noktalar merkez seçilir.
2. Döngü (satır 84–91):
   - Satır 85: `Um = U[:, :c] ** m` → **gürültü sütunu merkez hesabına girmez** (gürültünün merkezi yok).
   - Satır 86: merkez güncelleme, makale Eş. 7: `v_k = Σ μ^m x / Σ μ^m`.
   - Satır 87: yeni üyelikler.
   - Satır 88–91: üyeliklerdeki en büyük değişim `tol`'un altına inince dur.
3. `fit` (satır 100): `n_init` farklı başlangıçla çalıştırır, **en küçük amaç fonksiyonu J**'yi seçer (yerel minimuma takılmamak için).

### 1.4 Gürültü kümesi: `FuzzyKMeansNoise` (satır 121)
- **Asıl fark tek satır: satır 147–148.** Uzaklık matrisine her satırda `δ²` olan bir sütun eklenir, sonra **aynı** üyelik formülü uygulanır. Böylece gürültü kümesi "her noktaya δ uzaklıkta hayali bir merkez" olur (Davé, 1991).
- δ nasıl seçiliyor? (satır 150–158) Önce klasik FKM çalıştırılır, örnek-merkez uzaklıklarının ortalaması alınır, `delta_scale` ile çarpılır. Bu, R `fclust` paketindeki `FKM.noise` varsayılanıdır. Makale δ'yı yazmıyor.
- `_objective` (satır 161): Davé'nin amaç fonksiyonu, gürültü terimi `Σ μ_gür^m · δ²` eklenir.

### 1.5 `fuzzy_silhouette` (satır 171)
Klasik siluet değerlerini, her örneğin en büyük iki üyeliği arasındaki farkla ağırlıklandırır (Campello & Hruschka, 2006). Uzaklık matrisi n² büyüdüğü için 3000–4000 örnekle alt örnekleme yapılır.

### Olası sorular
| Soru | Cevap |
|---|---|
| m ne işe yarıyor? | Bulanıklık derecesi. m → 1 iken keskin k-means'e yaklaşır, m büyüdükçe tüm üyelikler 1/c'ye eşitlenir. Makale m = 2 kullanıyor. |
| Bir satırın üyelik toplamı neden 1? | Kısıt: Σ_k μ_k,i = 1. Kodda satır 46'da satır toplamına bölündüğü için otomatik sağlanır. Gürültü kümesi varsa toplam **gürültü dahil** 1'dir; gerçek kümelerin toplamı 1 − μ_gür olur. |
| Gürültü kümesinin merkezi nerede? | Yok. Her noktaya uzaklığı sabit δ kabul edilir (satır 147). Merkez güncellemesinde de kullanılmaz (satır 85). |
| Test verisinde üyelik nasıl hesaplanıyor? | `predict_membership` (satır 111): eğitimde bulunan merkezler **sabit tutulur**, sadece üyelik formülü uygulanır. |
| Neden birden çok başlangıç? | FKM yerel minimuma takılabilir; en küçük J'yi veren çözüm seçilir (satır 104–107). |
| δ küçülürse ne olur? | Gürültü kümesi "açgözlü" olur, daha çok nokta gürültü sayılır. Ablasyonda δ × 0,25 ile ortalama gürültü üyeliği 0,004 → 0,045 oldu, AUC düştü. |

---

## 2. `src/cbfcn.py` — CBFCN algoritması

`CBFCNClassifier` scikit-learn uyumlu bir sınıftır (`fit`, `predict_proba`, `predict`). `noise=False` → CBFC, `noise=True` → CBFCN.

### 2.1 `fit` — Aşama 1 (satır 102–140)
| Makale adımı | Satır | Ne oluyor |
|---|---|---|
| Adım 1 | 109–116 | `Z = [X | y]`: **girdi ve çıktı birlikte** kümelenir (makale Eş. 7–9). FKMN veya FKM seçilir (satır 113). |
| Adım 2 | 117, 121 | `centers_x_ = merkezlerin ilk p sütunu` (y sütunu atılır). Üyelikler sadece x ile hesaplanır (Eş. 10–11), çünkü testte y bilinmez. |
| Adım 3 | 126–132 | Her küme için `μ > α` olan satırlar alt örneklem olur. Alt örneklem `n/c`'den küçükse **α = 0** (makaledeki kural, satır 131). Ek güvenlik: alt örneklemde iki sınıf da olmalı. |
| Adım 3 (özellikler) | 133 → `_augment` (satır 97) | `[X | μ, μ², e^μ, ln μ]` (`membership_transforms`, satır 39). |
| Adım 4 | 133 | `clone(base_estimator).fit(...)`: her küme için **ayrı** model. Gürültü kümesinin de kendi modeli var. |
| Adım 5–7 | 139 | Eğitim verisinde olasılık üretilir, `best_threshold` ile eşik seçilir. |

### 2.2 Aşama 2 — çıkarım
- `local_probas` (satır 143): her kümenin modelinden `P_k,i` (yerel olasılıklar) → `(n, 9)` matris.
- `predict_proba` (satır 151–154): **Eş. 13**, satır 153: `(P * U).sum(1) / U.sum(1)`.
- `predict` (satır 156): olasılık ≥ eşik → 1.

### 2.3 `best_threshold` (satır 45–57)
0,00 … 1,00 arası 101 eşik denenir. Her eşikte 0/1 tahminlerin AUC'si hesaplanır. 0/1 tahminde ROC eğrisi tek noktadır, bu yüzden AUC = (duyarlılık + özgüllük) / 2 (satır 56).

### 2.4 Bulanık mantık yorumu (dersle bağlantı)
Her küme bir **bulanık kural**dır:
> EĞER dosya K_k'ya μ_k derecesinde aitse O HALDE dolandırıcılık olasılığı = f_k(x, μ_k)

Kuralın sonucu sabit bir sayı değil, bir ML modelidir. Çıkış, ateşleme dereceleri (üyelikler) ile **ağırlıklı ortalama** alınarak berraklaştırılır. Bu **Sugeno tipi** çıkarımın genellemesidir (Takagi & Sugeno, 1985); Mamdani'den farkı, sonucun bulanık küme değil fonksiyon olmasıdır.

### Olası sorular
| Soru | Cevap |
|---|---|
| Kümelemeye y'yi neden katıyorsunuz? | Makale öyle yapıyor (Eş. 7–9, "interactive input-output memberships"). Böylece kümeler dolandırıcılık bilgisini de taşır. Testte y olmadığı için merkezlerin sadece x kısmı kullanılır (satır 117). |
| Testte y yok, kümeye nasıl atıyorsunuz? | Satır 117: `centers_x_` = merkezlerin y'siz kısmı. Üyelik sadece x uzaklıklarıyla hesaplanır (satır 89–95). |
| Kaç tane model eğitiliyor? | CBFCN'de c = 8 gerçek küme + 1 gürültü = **9 yerel model**. CBFC'de 4. |
| α-kesim ne işe yarıyor? | Her kümenin modelini o kümeye yeterince ait örneklerle eğitmek. Ablasyonda en belirleyici parametre çıktı: α = 0,25 XGB'yi bozdu (0,825), α = 0'da XGB ile başa baş (0,842). |
| μ, μ², e^μ, ln μ neden? | Türkşen ve Çelikyılmaz'ın "bulanık fonksiyonlar" yaklaşımı: modele üyeliğin doğrusal olmayan dönüşümlerini de vererek esneklik kazandırmak. ln(0) tanımsız olduğu için μ alttan 1e-10 ile kırpılır (satır 41). |
| Eş. 13'ün koda karşılığı? | Satır 153. Demo'nun 4. bölümünde elle hesaplanıp `predict_proba` ile aynı çıktığı gösteriliyor. |
| Üyelik x uzayında hesaplanırken δ aynı mı? | Evet, kümelemede (z = [x, y] uzayında) bulunan δ kullanılır (satır 94). y sütunu 0/1, ham x ise Deductible gibi yüzlerce birimlik değişkenler içerdiğinden y'nin uzaklığa katkısı ihmal edilebilir; bu bizim uygulama kararımız (makale belirtmiyor). |
| Standartlaştırma yapıyor musunuz? | Hayır (varsayılan `standardize=False`). Makale yazmıyor; ama SIL.F'i ancak ham veriyle makaleye yakın bulduk (k = 4 tepe). `standardize=True` seçeneği var, ablasyonda denendi. |
| Neden scikit-learn sınıfı? | Her temel modelle (LR, XGB, …) aynı arayüzle çalışsın, `clone` ile kopyalanabilsin. |

---

## 3. `src/metrics.py` — değerlendirme

- `h_measure` (satır 13): Hand (2009). Maliyet oranı c için Beta(a, b) dağılımı varsayılır, beklenen en küçük kayıp L, bilgisiz modelin kaybı L_max'a oranlanır: `H = 1 − L/L_max`. Varsayılan `b = 1 + π0/π1` (R `hmeasure` varsayılanı). Makale "Beta(2,2)" yazıyor ama raporladığı değerler bu varsayılanla uyumlu (Beta(2,2) ile H ≈ 0,08 çıkıyor, makale ≈ 0,30 diyor).
  - Not: kayıp ROC noktalarında doğrusal olduğu için minimum, ROC'nin dışbükey zarfındadır; tüm ROC noktaları üzerinden minimum almak yeterlidir.
- `evaluate` (satır 45): Accuracy, Brier, H, AUC, duyarlılık, özgüllük, precision, F1 ve karışıklık matrisi.
- `average_rank` (satır 68): Lessmann vd. (2015) ortalama sırası (Brier'da küçük iyi, diğerlerinde büyük iyi).

| Soru | Cevap |
|---|---|
| Neden doğruluk (accuracy) değil? | Veri %5,9 dolandırıcılık; hepsine "normal" diyen model %94,1 doğruluk alır. |
| AUC ile H farkı? | AUC eşikten bağımsız sıralama kalitesi; H, yanlış sınıflandırma maliyetlerini bir önsel dağılımla hesaba katar. |
| Brier? | Olasılık tahminlerinin kalibrasyonu: (1/n) Σ (P − y)². Küçük olan iyi. |

---

## 4. `src/data_prep.py` — veri

- `load_vifd` (satır 66): `Age = 0` olan 320 kayıt atılır → **15.100 / 892** (makale Tablo 3 ile birebir).
- 42 değişken makale Tablo 1'den: 27 kukla (`DUMMY_LEVELS`, satır 54), 6 ikili (`BINARY_MAPS`, satır 44), 2 sürekli (Age, Deductible), 7 sıralı (`ORDINAL_MAPS`, satır 30; "3 to 4" → 3 gibi).

| Soru | Cevap |
|---|---|
| Age = 0 neden atıldı? | 16 yaş altı sürücü olamaz; hatalı/eksik kayıt. Atınca makaledeki 15.100 sayısı tam tutuyor. |
| Değişken seçimini yaptınız mı? | Hayır; makalenin Fisher skoru + RFE ile seçtiği 42 değişkeni doğrudan kullandık. |

---

## 5. Kural tabanları (hocanın özellikle baktığı yer)

Projede **iki kural tabanı** var:

### 5.1 CBFCN'nin kural tabanı (makalenin yöntemi, Sugeno tipi) — `src/kural_tabani.py`
CBFCN'de kurallar açıkça yazılmaz ama **her küme bir kuraldır**:
> Kural k: EĞER dosya K_k kümesine μ_k derecesinde aitse O HALDE P_k = f_k(x, μ_k)
> Çıkış: P = Σ μ_k P_k / Σ μ_k (Eş. 13, `cbfcn.py:153`)

- `cbfcn_kural_tabani` (satır 29): eğitilmiş modelden 9 kuralı tabloya döker. Öncül = küme merkezinin dilsel özeti (satır 47: "Yaş orta yaşlı (≈42) VE Muafiyet yüksek (≈500 $)"); sonuç = o kümenin yerel modeli.
- Sonuç (seed = 0): 8 kural + gürültü kuralı. **K2 (500 $ muafiyet) %17,5 dolandırıcılık** ile en riskli kural; diğerleri %5,4–6,1. Gürültü kuralının ağırlığı ≈ 41 dosya (neredeyse boş).
- Demo'da 3. bölüm, slaytlarda "CBFCN'nin kural tabanı", raporda Bölüm 6.7.

### 5.2 Mamdani triyaj kural tabanı (kendi eklememiz) — `src/mamdani_triage.py`

| Ders kavramı | Kod |
|---|---|
| Üçgen ÜF (trimf) | `trimf`, satır 27 |
| Yamuk ÜF (trapmf) | `trapmf`, satır 35 |
| Dilsel terimler | `SKOR_TERIMLERI` (44), `RISK_TERIMLERI` (49), `ONCELIK_TERIMLERI` (55) |
| **Kural tabanı (3 × 3 = 9 kural)** | `KURALLAR`, satır 62 |
| Bulanıklaştırma | `bulaniklastir`, satır 86 |
| VE = min (T-normu) | satır 98 |
| Kırpma (min) | satır 100 |
| Birleşim = max (S-normu) | satır 101 |
| Alan merkezi (COA) berraklaştırma | satır 105: `Σ z·μ(z) / Σ μ(z)` |
| Küme riski girdisi | `kume_oranlari` (75), `kume_riski` (81): risk = Σ μ_k · r_k |

**Kural tablosu** (satır = skor, sütun = küme riski):

| | risk düşük | risk orta | risk yüksek |
|---|---|---|---|
| **skor düşük** | K1: rutin | K2: rutin | K3: ek belge |
| **skor orta** | K4: ek belge | K5: ek belge | K6: uzman |
| **skor yüksek** | K7: uzman | K8: uzman | K9: uzman |

Test verisinde ateşlenen dosya sayıları: K1 2.411 · K2 1.971 · K3 105 · K4 1.164 · K5 978 · K6 55 · K7 135 · K8 127 · K9 8 → **9 kuralın hepsi çalışıyor.**

**Adım adım örnek** (demo 5. bölüm): skor 0,128 → "orta" 0,78; risk 0,061 → "orta" 0,98, "yüksek" 0,02. K5 = min(0,78; 0,98) = 0,78, K6 = min(0,78; 0,02) = 0,02. Kırpma + max + COA → 50,6 → **ek belge**.

Sonuç (test, 3.020 dosya): rutin 2.128 (%2,3 dolandırıcılık), ek belge 819 (%12,6), **uzman 73 (%37,0)**.

| Soru | Cevap |
|---|---|
| Kural tabanınız nerede? | İki tane: (1) CBFCN'nin her kümesi bir Sugeno kuralı (`kural_tabani.py`); (2) Mamdani triyajın 3 × 3 = 9 kuralı (`mamdani_triage.py:62`). |
| Bu kurallar gerçekten ateşleniyor mu? | Evet, demo her kuralın kaç dosyada ateşlendiğini basıyor; en az K9: 8 dosya. |
| Neden ikinci girdi küme riski? | İlk tasarımda gürültü üyeliğiydi ama gürültü kümesi boş olduğu için o kurallar hiç ateşlenmedi (ölçtük: %0). Küme riski de bulanık kümelemeden geliyor ve gerçekten değişiyor. |
| Risk terimleri nereden? | Genel orana göre: düşük < %5,9, orta ≈ %5,9, yüksek ≥ 2 × %5,9 = %12. |
| Neden Mamdani, Sugeno değil? | Çıkış dilsel bir karar (rutin / ek belge / uzman). CBFCN zaten Sugeno tipi; ikisini birlikte göstermiş olduk. |
| Neden min / max? | Derste gördüğümüz standart Mamdani: VE için min T-normu, birleşim için max S-normu, kırpma yöntemi. |
| Parametreler nereden? | Uzman varsayımı; skor için CBFCN'nin optimize eşiği ≈ 0,1 dikkate alındı. Gerçek bir inceleme sürecinde doğrulanmadı (sınırlılık). |

---

## 5b. Makale ↔ kod eşleme tablosu

| Makale | Ne | Kod |
|---|---|---|
| Eş. 1 | FKM amaç fonksiyonu J | `fuzzy_clustering.py:95` (`_objective`) |
| Eş. 3 | Σ μ = 1 kısıtı | `fuzzy_clustering.py:46` (satır toplamına bölme) |
| Eş. 4–6 | Gürültü kümesi, d = δ | `fuzzy_clustering.py:145–148`, amaç: 161 |
| Eş. 7 | Merkez güncelleme | `fuzzy_clustering.py:85–86` |
| Eş. 8 | Üyelik güncelleme | `fuzzy_clustering.py:32–46` |
| Eş. 9 | z = (x, y) üzerinde uzaklık | `cbfcn.py:109` |
| Eş. 10–11 | Girdilerin üyeliği (merkezlerin x kısmı) | `cbfcn.py:89–95`, 117 |
| Eş. 12 | α-kesim alt örneklem | `cbfcn.py:128–132` |
| Adım 3 | μ, μ², e^μ, ln μ | `cbfcn.py:39–42` |
| Adım 4 | Küme başına model | `cbfcn.py:133` |
| Eş. 13 | Ağırlıklı ortalama | `cbfcn.py:153` |
| Adım 7 | Eşik seçimi | `cbfcn.py:45–57` |
| Tablo 3 | 15.100 / 892 | `data_prep.py:66` (Age = 0 atılır) |
| Tablo 4 | SIL.F ile k seçimi | `fuzzy_clustering.py:171`, `experiment.py:91` |
| Tablo 6 | 33 model karşılaştırması | `experiment.py` (bizde 18 model) |
| Bölüm 3.3 | H-measure | `metrics.py:13` |

## 5c. Kodda karşılaştırma nasıl yapılıyor?

- `experiment.py:38` `make_variants`: **aynı temel model** üç biçimde sarılır:
  - `ThresholdedClassifier(base)` → geleneksel ML (bulanık kısım yok, aynı eşik seçimi)
  - `CBFCNClassifier(base, n_clusters=4, noise=False)` → CBFC
  - `CBFCNClassifier(base, n_clusters=8, noise=True)` → CBFCN
- **CBFC ile CBFCN arasındaki tek kod farkı** `noise=True` parametresidir; bu, `FuzzyKMeansNoise`'u seçer (`cbfcn.py:113`) ve uzaklık matrisine δ² sütununu ekler (`fuzzy_clustering.py:147`).
- Aynı 5 bölme (`SEEDS`), aynı eğitim/test, aynı metrikler (`metrics.evaluate`) → adil karşılaştırma.
- Makale ile karşılaştırma: `data/makale/tablo6_vifd.csv` (makale değerleri elle aktarıldı) ↔ `results/tables/ozet_esik_*.csv` (bizim değerler). Demo 2. bölümde yan yana basılır.

---

## 6. Sonuçlarla ilgili olası sorular

| Soru | Cevap |
|---|---|
| Makaleyi yeniden üretebildiniz mi? | Veri (15.100/892), küme yapısı (k = 4) ve CBFCN sonuçları evet: RF dışında AUC farkı ±0,01 (CBFCN-XGB 0,838 / 0,840). |
| O zaman neden CBFCN kazanmadı? | Bizim geleneksel modellerimiz makaledekinden çok daha güçlü (XGB 0,845 / 0,822; RF 0,816 / 0,518). Makaledeki kazancın önemli kısmı zayıf karşılaştırma modellerinden geliyor olabilir. |
| Hangi küme riskli? | K2: muafiyeti 500 $ olan grup, %17,5 (ham veride 500 $ grubunun %17,9'u dolandırıcılık; 700 $ grubu %5,8, yani normal). |
| Gürültü kümesi işe yaradı mı? | Bu veride pratikte boş kaldı (dosyaların %3–6'sının üyeliği > 0,01). Ablasyon: c = 4'te CBFC ve CBFCN aynı (0,812). |
| Bulanık kısım hiç mi işe yaramadı? | LR'de yaradı: 0,805 → 0,817. Doğrusal modele kümeye özel yerel modellerle esneklik kazandırıyor. Ayrıca yorumlanabilirlik (kümelerdeki dolandırıcılık oranları) ve triyaj. |
| Duyarlılık makalede neden bu kadar düşük? | Makaledeki desen 0,5 eşiğinin tipik görüntüsü. Biz de 0,5'te %0–9 bulduk; Adım 7 ile eşik ≈ 0,1 olunca %55–96. |
| Farklar istatistiksel olarak anlamlı mı? | Bölmeler arası standart sapma 0,004–0,015; boosting'deki farklar bu mertebede. Resmî test yapmadık (sınırlılık). |
| Neden k = 4 ve 8? | Makale Tablo 4'teki SIL.F seçimi. Biz de SIL.F'i hesapladık; ham veride tepe k = 4. |

---

## 7. Sınıfta canlı demo akışı (önerilen, ~3 dk)

1. Terminal: `bash demo.sh` (Mac) veya `python src/demo.py`.
2. Çıktının 1. bölümü: "15100 kayıt, 892 dolandırıcılık" → makale Tablo 3 ile aynı.
3. 2. bölüm: LR / XGB için Geleneksel – CBFC – CBFCN, yanında makale değerleri.
4. 3. bölüm: **CBFCN kural tabanı**: 9 kural ve öncülleri (Yaş × Muafiyet), δ ≈ 67, K2 (500 $ muafiyet) %17,5, gürültü kuralı ≈ boş.
5. 4. bölüm: Eş. 13 elle = `predict_proba` → `src/cbfcn.py` satır 153'ü aç, göster.
6. 5. bölüm: **Mamdani 3 × 3 kural tablosu**, bir dosya için adım adım çıkarım, kural ateşlemeleri → `src/mamdani_triage.py` satır 62 (kurallar) ve 92–108'i aç (min / kırpma / max / COA).

Hoca belirli bir yeri sorarsa: **üyelik formülü → `fuzzy_clustering.py:32–46`**, **gürültü kümesi → `fuzzy_clustering.py:145–148`**, **CBFCN adımları → `cbfcn.py:102–140`**, **Eş. 13 → `cbfcn.py:153`**, **kural tabanı → `mamdani_triage.py:62` ve `kural_tabani.py:29`**.

Kuralların kodda geçtiği tüm satırlar: `python src/kural_goster.py nerede` (anında). Tüm kurallar tetiklenme sayılarıyla: `python src/kural_goster.py hepsi`. Belirli bir kural sorulursa ("8. kural nerede tetikleniyor?"): `python src/kural_goster.py 8`. Kuralın tanım satırını, ateşleme satırını (`mamdani_triage.py:98`, VE = min), kaç dosyada tetiklendiğini ve bir dosyada adım adım hesabı gösterir; CBFCN tarafında da aynı numaralı kuralı gösterir. Üyelik fonksiyonları ve "neden min?" sorularının cevabı: `KONUSMA_METNI.md` bölüm 5.

---

## 8. macOS hızlı komutlar

```bash
cd ~/Desktop/Bulan-kSistemler        # repo nerede ise
bash kurulum.sh                      # bir kez: .venv + paketler (+ brew install libomp)
bash demo.sh                         # canlı demo (~30 sn)
bash notebook_ac.sh                  # notebook
source .venv/bin/activate            # elle çalıştırmak için ortamı aç
python src/experiment.py             # tüm deney (~25 dk; sonuçlar zaten results/ içinde)
```

Sorun olursa: `xgboost` / `lightgbm` "libomp" hatası verirse `brew install libomp`. Homebrew yoksa kod yine çalışır, bu iki model yerine scikit-learn'ün `HistGradientBoostingClassifier`'ı kullanılır (uyarı basılır; sonuçlar birebir aynı olmaz).
