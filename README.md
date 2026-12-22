# Sigorta Dolandırıcılığı Tespitinde Gürültü Kümeli Bulanık Sınıflandırma (CBFCN)

Gürültü kümeli bulanık k-ortalamalar (FKMN) ile kümeleme tabanlı bulanık sınıflandırmanın (CBFCN) araç sigortası hasar dosyalarında **Python ile sıfırdan yeniden uygulanması**, makale sonuçlarıyla karşılaştırılması ve Mamdani kural tabanıyla hasar dosyası triyajı.

> **Ders:** Bulanık Sistemler ve Uygulamaları — Dr. Öğr. Üyesi Seçkin Arı
> **Hazırlayan:** Rıfat Öztürk — Y255012072 · Sakarya Üniversitesi
>
> **Sunum ve rapor:** [docs/](docs/) klasöründe (`.pptx` / `.docx` ve PDF halleri).
>
> **Temel alınan makale:** Koç, O., Başer, F., & Selçuk-Kestel, A. S. (2024). *Clustering based fuzzy classification with a noise cluster in detecting fraud in insurance.* **Applied Soft Computing**, 167, 112430. https://doi.org/10.1016/j.asoc.2024.112430 (SCI-Expanded + Scopus)

---

## ⚡ Hızlı kurulum

### macOS (MacBook)

1. **Python 3.12** kur: https://www.python.org/downloads/macos/ (veya `brew install python@3.12`).
2. **Homebrew** yoksa kur (önerilir): https://brew.sh. XGBoost ve LightGBM için `libomp` gerekiyor; kurulum betiği bunu otomatik yükler.
3. Terminal'de:

```bash
git clone https://github.com/kenissha/Bulan-kSistemler.git
cd Bulan-kSistemler
bash kurulum.sh        # bir kez: .venv sanal ortamı + paketler (+ brew install libomp)
bash demo.sh           # sınıf içi canlı demo (~30 sn)
bash notebook_ac.sh    # adım adım anlatım (Jupyter)
```

> Homebrew/libomp kurulamazsa kod yine çalışır: XGBoost ve LightGBM yerine scikit-learn'ün `HistGradientBoostingClassifier` modeli kullanılır ve ekrana uyarı basılır.

### Windows

```bat
git clone https://github.com/kenissha/Bulan-kSistemler.git
cd Bulan-kSistemler
kurulum.bat            & rem bir kez
demo_calistir.bat      & rem canlı demo
notebook_ac.bat        & rem notebook
```

### Notlar

- Kurulum, paketleri proje içindeki `.venv` klasörüne kurar; bilgisayardaki diğer Python projelerini etkilemez.
- **VS Code ile:** klasörü aç → notebook'u aç → çekirdek olarak `.venv` veya *Python (CBFCN odev)* seç.
- Tüm sonuçlar ve grafikler repoda **hazır** gelir (`results/`). Deneyleri baştan üretmek için (sanal ortam aktifken): `python src/experiment.py` (~25 dk) → `python src/ablation.py` (~15 dk) → `python src/plots.py`.
- **Sunum ve rapor:** `docs/` klasöründe (`.pptx` / `.docx` ve PDF halleri).
- **Kod soruları için hazırlık:** [KOD_REHBERI.md](KOD_REHBERI.md) (dosya:satır referanslı açıklamalar ve olası sorular).
- **Makale PDF'i** telif hakkı nedeniyle repoda yok: https://doi.org/10.1016/j.asoc.2024.112430

---

## 📌 Özet

Sigorta dolandırıcılığı nadirdir (veri setimizde %5,9) ve çok farklı biçimlerde ortaya çıkar. Bir hasar dosyası "kısmen normal, kısmen şüpheli" olabilir. Makale bu belirsizliği **bulanık kümeleme** ile modelliyor:

1. Dosyalar bulanık olarak kümelenir; her dosya her kümeye bir **üyelik derecesi μ ∈ [0,1]** ile aittir.
2. Hiçbir kümeye uymayan aykırı dosyalar ayrı bir **gürültü kümesine** toplanır (Davé, 1991).
3. Her küme için üyeliklerle zenginleştirilmiş ayrı bir ML modeli eğitilir; çıktılar üyeliklerle **ağırlıklı ortalanır**.

**Bu repoda:**
- FKM, FKMN ve bulanık siluet indeksi **numpy ile sıfırdan** yazıldı ([src/fuzzy_clustering.py](src/fuzzy_clustering.py)).
- CBFCN algoritması makaledeki 7 + 5 adıma birebir uyacak şekilde, scikit-learn uyumlu bir sınıf olarak yazıldı ([src/cbfcn.py](src/cbfcn.py)).
- Makalenin VIFD deneyi aynı veri, aynı temizlik ve aynı 42 değişkenle yeniden üretildi; sonuçlar makaledeki Tablo 4, 6 ve 8 ile karşılaştırıldı.
- **Kendi eklememiz:** hasar dosyası triyajı için Mamdani bulanık kural sistemi ([src/mamdani_triage.py](src/mamdani_triage.py)).

---

## 📂 Repo yapısı

```
Bulan-kSistemler/
├── KOD_REHBERI.md                  # kod soruları için rehber (dosya:satır + olası sorular)
├── SUNUM_REHBERI.md                # sunum akışı, konuşma notları, hocaya gönderilecekler
├── kurulum.sh / kurulum.bat        # kurulum (macOS-Linux / Windows)
├── demo.sh / demo_calistir.bat     # canlı demo (~30 sn)
├── notebook_ac.sh / notebook_ac.bat
├── docs/
│   ├── RifatOzturk_Y255012072_Sunum.pptx / .pdf
│   └── RifatOzturk_Y255012072_Rapor.docx / .pdf
├── data/
│   ├── fraud_oracle.csv            # VIFD ham veri (15.420 kayıt)
│   ├── makale/tablo4_silf.csv      # makale Tablo 4 (SIL.F)
│   ├── makale/tablo6_vifd.csv      # makale Tablo 6 (33 modelin sonuçları)
│   └── README.md
├── src/
│   ├── data_prep.py                # makaledeki veri temizliği + Tablo 1 değişkenleri
│   ├── fuzzy_clustering.py         # FKM, FKMN (gürültü kümesi), SIL.F
│   ├── cbfcn.py                    # CBFC / CBFCN sınıflandırıcı (makale Şekil 1)
│   ├── metrics.py                  # Accuracy, Brier, H-measure, AUC, Sens., Spec., F1, AvgR
│   ├── experiment.py               # ana deney: 5 bölme × 6 algoritma × 3 yöntem
│   ├── ablation.py                 # duyarlılık analizi (δ, α, c, ölçekleme)
│   ├── mamdani_triage.py           # Mamdani triyaj (kendi eklememiz)
│   ├── models.py                   # 6 temel model (+ macOS yedek modeli)
│   ├── kural_tabani.py             # CBFCN'nin kural tabanı tablosu
│   ├── demo.py                     # sınıf içi canlı demo
│   ├── kural_goster.py             # kurallar ve kodda geçtiği satırlar: nerede | hepsi | 1-9
│   └── plots.py                    # tüm grafikler
├── notebooks/
│   └── cbfcn_sigorta_dolandiricilik.ipynb   # adım adım anlatım (çıktılarıyla)
├── results/
│   ├── figures/                    # 14 grafik (sunumda kullanılanlar)
│   └── tables/                     # tüm sonuç tabloları (CSV)
└── requirements.txt
```

---

## 🧠 Yöntem

### 1. Bulanık k-ortalamalar (FKM)

Amaç fonksiyonu ve kısıt (makale Eş. 1–3):

$$J_{FKM}=\sum_{k=1}^{c}\sum_{i=1}^{n}\mu_{k,i}^{m}\,d^2(x_i,v_k),\qquad \sum_{k}\mu_{k,i}=1$$

İteratif güncellemeler (Eş. 7–8):

$$v_k=\frac{\sum_i \mu_{k,i}^m z_i}{\sum_i \mu_{k,i}^m},\qquad \mu_{k,i}=\left(\sum_{l}\left(\frac{d_{k,i}}{d_{l,i}}\right)^{2/(m-1)}\right)^{-1}$$

### 2. Gürültü kümesi (FKMN, Davé 1991)

c−1 gerçek kümeye ek olarak, merkezi olmayan ve **her noktaya uzaklığı sabit δ** olan bir gürültü kümesi eklenir (Eş. 4–6):

$$d(x_i,v_c)=\delta\ \ \forall i,\qquad \sum_{k=1}^{c-1}\mu_{k,i}=1-\mu_{c,i}$$

Tüm gerçek merkezlere δ'dan uzak olan bir dosya, üyeliğinin çoğunu gürültü kümesine verir ve merkezleri kendine doğru çekemez. Kodda bu, uzaklık matrisine δ² değerinden oluşan bir sütun eklenerek yapılır (`FuzzyKMeansNoise._membership`).

![FKM ve FKMN](results/figures/02_oyuncak_fkm_vs_fkmn.png)

### 3. CBFCN algoritması (makale Şekil 1)

| Aşama 1: eğitim | Kodda |
|---|---|
| 1. z = (x, y) uzayında FKMN kümeleme, m = 2 | `CBFCNClassifier.fit` → `FuzzyKMeansNoise.fit` |
| 2. Merkezlerin x kısmıyla girdilerin üyelikleri μ_k(x) (Eş. 10–11) | `membership()` |
| 3. Her küme için X + [μ, μ², e^μ, ln μ]; μ > α olan alt örneklem (Eş. 12) | `membership_transforms`, `_augment` |
| 4. Her alt örneklemde ayrı ML modeli | `self.models_` |
| 5. Yerel sonsal olasılıklar P_k,i | `local_probas()` |
| 6. Ağırlıklı ortalama P_i = Σ P_k,i μ_k,i / Σ μ_k,i (Eş. 13) | `predict_proba()` |
| 7. Eşik 0,00–1,00 arasında; eğitimde AUC'yi en büyükleyen | `best_threshold()` |

Aşama 2 (test) aynı adımları sabit merkezler ve eğitimde seçilen eşikle uygular.

**Ders bağlantısı:** Her küme bir bulanık kuraldır: *"EĞER dosya K_k'ya μ_k derecesinde aitse O HALDE P = f_k(x, μ_k)"*. Kuralların sonuçları ateşleme dereceleriyle ağırlıklı ortalanarak berraklaştırılır (Sugeno tipi; Türkşen'in "bulanık fonksiyonlar" yaklaşımı).

---

## ⚙️ Makaleye göre ne yaptık?

| Bileşen | Uygulama | Makaleye göre |
|---|---|---|
| Veri | VIFD (Angoss), `Age = 0` olan 320 kayıt atıldı → **15.100 kayıt / 892 dolandırıcılık** | ✅ Birebir (Tablo 3) |
| Değişkenler | Tablo 1'deki 42 değişken | ✅ Birebir |
| Kümeleme | FKM / FKMN, m = 2, CBFC için k = 4, CBFCN için k = 8 | ✅ Birebir (Tablo 4'teki seçim) |
| Ölçekleme | Kümeleme öncesi standartlaştırma **yok** | 🔎 Makalede yazmıyor; SIL.F ile çıkarıldı (aşağıda) |
| δ | Önce koşulan FKM'deki ortalama örnek-merkez uzaklığı (R `fclust` varsayılanı) | ⚠️ Makalede verilmemiş, bizim seçimimiz |
| α-kesim | 0,1 (alt örneklem < n/c ise α = 0; bu kural makaleden) | ⚠️ Sayısal değer makalede yok, bizim seçimimiz |
| Algoritmalar | LR, DT, RF, XGB, LGBM, CB (makalede 10) | ⚠️ **Basitleştirilmiş versiyon** |
| Hiperparametre | Tablo 5'teki ortalama değerlere yakın **sabit** değerler | ⚠️ **Basitleştirilmiş** (makale her bölme ve kümede ızgara araması yapıyor) |
| Değerlendirme | 5 farklı tabakalı %80/%20 bölme, ortalama; 6 metrik + AvgR | ✅ Birebir (+ Precision, F1) |
| H-measure | Beta(2, 1 + π0/π1), yani R `hmeasure` varsayılanı | 🔎 Makale "Beta(2,2)" yazıyor; ancak raporlanan değerler bu varsayılanla uyumlu (aşağıda) |
| Kodlama | Python (numpy + scikit-learn); makale R kullanıyor | — |

---

## 📊 Sonuçlar

### Bulgu 1: Makalenin kümeleri ölçeklemesiz veriden geliyor (Tablo 4)

| SIL.F, k = | 3 | **4** | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| Makale FKM | 0,624 | **0,731** | 0,453 | 0,659 | 0,604 | 0,557 | 0,533 | 0,527 |
| Bizim FKM (ham veri) | 0,560 | **0,609** | 0,533 | 0,471 | 0,430 | 0,385 | 0,370 | 0,370 |
| Bizim FKM (standartlaştırılmış) | 0,032 | 0,039 | 0,015 | −0,003 | −0,014 | −0,075 | −0,029 | −0,026 |

- Ham veriyle tepe noktası makaledeki gibi **k = 4**'te.
- Standartlaştırılmış veride SIL.F ≈ 0, yani belirgin bir küme yapısı yok.
- Ölçeklemesiz Öklid uzaklığını **Deductible (300–700)** ve **Age (16–80)** belirliyor; kümeler pratikte "muafiyet × yaş" grupları.

![SIL.F](results/figures/03_silf_makale_vs_bizim.png)
![Kümeler](results/figures/05_kume_profili_age_deductible.png)

### Bulgu 2: Dolandırıcılık belirli kümelerde birikiyor (makale Şekil 2 ile uyumlu)

Muafiyeti 500 $ olan dosyaların kümesinde (K2) dolandırıcılık oranı %17,5, genel oran ise %5,9 (ham veride 500 $ grubunun %17,9'u dolandırıcılık; 700 $ grubu %5,8).

![Küme oranları](results/figures/04_kume_dolandiricilik_oranlari.png)

### Bulgu 3: Gürültü kümesi bu veride neredeyse boş kalıyor

δ ortalama uzaklık alındığında 8 merkez veri uzayını zaten kapladığı için dosyaların yalnızca %3–6'sının gürültü üyeliği 0,01'i geçiyor. Bu durumda CBFCN fiilen "8 kümeli CBFC" gibi davranıyor. Yine de zayıf bir sinyal var: gürültü üyeliği > 0,01 olan dosya oranı dolandırıcılıkta %5,6, normallerde %3,2.

![Üyelikler](results/figures/06_uyelik_dagilimlari.png)

### Ana karşılaştırma (5 bölme ortalaması, eşik Adım 7 ile optimize)

| Model | AUC | H | Brier | Duyarlılık | Özgüllük | Precision | F1 | AvgR |
|---|---|---|---|---|---|---|---|---|
| XGB | 0,845 | 0,353 | 0,0483 | 0,762 | 0,749 | 0,160 | 0,265 | 4,67 |
| LGBM | 0,846 | 0,350 | 0,0483 | 0,740 | 0,769 | 0,167 | 0,273 | 4,83 |
| CBFC-XGB | 0,842 | 0,347 | 0,0483 | 0,675 | 0,794 | 0,171 | 0,272 | 5,50 |
| CBFCN-XGB | 0,838 | 0,336 | 0,0486 | 0,646 | 0,810 | 0,176 | **0,276** | 6,00 |
| CB | **0,847** | **0,353** | 0,0490 | **0,881** | 0,681 | 0,148 | 0,253 | 6,00 |
| CBFC-LGBM | 0,835 | 0,330 | 0,0490 | 0,609 | 0,820 | 0,175 | 0,271 | 6,50 |
| CBFCN-LGBM | 0,832 | 0,327 | 0,0492 | 0,554 | **0,845** | **0,183** | 0,275 | 7,33 |
| … | | | | | | | | |
| LR | 0,805 | 0,288 | 0,0512 | 0,874 | 0,639 | 0,132 | 0,229 | 13,33 |
| CBFC-LR | 0,817 | 0,295 | 0,0514 | 0,916 | 0,604 | 0,127 | 0,222 | 12,83 |
| CBFCN-LR | 0,812 | 0,289 | 0,0517 | 0,852 | 0,645 | 0,131 | 0,227 | 13,50 |

Tam tablo: [results/tables/ozet_esik_optimize.csv](results/tables/ozet_esik_optimize.csv)

**Yöntem ortalamaları (6 algoritma):**

| Yöntem | AUC | H | Brier | Duyarlılık | F1 |
|---|---|---|---|---|---|
| Geleneksel ML | **0,830** | **0,326** | **0,0496** | **0,840** | 0,247 |
| CBFC | 0,826 | 0,320 | 0,0501 | 0,777 | 0,246 |
| CBFCN | 0,819 | 0,305 | 0,0511 | 0,707 | **0,248** |

![Yöntem karşılaştırma](results/figures/07_yontem_karsilastirma.png)

### Makale ile karşılaştırma

| Model | AUC makale | AUC bizim | H makale | H bizim |
|---|---|---|---|---|
| LR | 0,776 | 0,805 | 0,237 | 0,288 |
| CBFCN-LR | 0,817 | 0,812 | 0,298 | 0,289 |
| RF | **0,518** | 0,816 | 0,034 | 0,309 |
| CBFCN-RF | 0,611 | 0,799 | 0,093 | 0,277 |
| XGB | 0,822 | 0,845 | 0,298 | 0,353 |
| CBFCN-XGB | **0,840** | **0,838** | 0,347 | 0,336 |
| LGBM | 0,824 | 0,846 | 0,305 | 0,350 |
| CBFCN-LGBM | **0,834** | **0,832** | 0,328 | 0,327 |
| CB | 0,786 | 0,847 | 0,242 | 0,353 |
| CBFCN-CB | 0,832 | 0,822 | 0,317 | 0,310 |

**Yorum:**
1. **CBFCN modellerini başarıyla yeniden ürettik.** RF dışında bizim CBFCN AUC değerlerimiz makaledekilere ±0,01 yakın.
2. **Fark geleneksel modellerde.** Bizim geleneksel modellerimiz makaledekinden belirgin biçimde güçlü: AUC +0,02 ile +0,06 arası, RF'de +0,30. Makaledeki RF'nin AUC'si 0,518, yani rastgele tahmine yakın; bu, karşılaştırma modelinin iyi ayarlanmadığını düşündürüyor. Makalede ML'den CBFCN'ye ortalama +0,037 AUC'lik kazanç var; bu kazancın büyük kısmı zayıf karşılaştırma modellerinden geliyor olabilir.
3. **Bulanık genişletme en çok doğrusal modele yarıyor.** LR → CBFC-LR: AUC 0,805 → 0,817. Kümeye özel yerel modeller doğrusal modele doğrusal olmayan bir yapı kazandırıyor. Ağaç tabanlı ve boosting modeller bu esnekliğe zaten sahip.
4. **CBFCN daha "temkinli".** Optimize eşikte en yüksek özgüllük ve precision CBFCN modellerinde (CBFCN-LGBM: özgüllük 0,845, precision 0,183), duyarlılık ise daha düşük.

![Makale vs biz](results/figures/08_makale_vs_bizim.png)

### Bulgu 4: Eşik seçimi, yöntem seçiminden daha belirleyici

0,5 eşiğinde tüm modellerin duyarlılığı %0–9, doğruluğu ise ≈ %94; bu, hiç "dolandırıcılık" demeyen bir modelin doğruluğuyla (%94,1) aynı. Makalenin Tablo 6'sındaki desen de bu (duyarlılık ≤ %20, doğruluk ≈ %94). Makaledeki Adım 7 ile eşik ≈ 0,1'e indiğinde duyarlılık %55–96'ya çıkıyor.

![Eşik etkisi](results/figures/11_esik_etkisi.png)
![Karışıklık matrisleri](results/figures/09_karisiklik_matrisleri_xgb.png)

### H-measure notu

Makale H-measure için "Beta(α, β), α = β = 2" yazıyor. Simetrik Beta(2,2) ile bizim XGB'nin H değeri ≈ 0,08 çıkıyor; makalenin raporladığı değerler ise 0,25–0,35 aralığında. R `hmeasure` paketinin varsayılanı olan **Beta(2, 1 + π0/π1)** ile H ≈ 0,35 çıkıyor ve makaleyle uyumlu. Bu yüzden bu varsayılanı kullandık ([src/metrics.py](src/metrics.py)).

### Bulgu 5: Ablasyon — neden fark çıkmadı? (kendi eklememiz)

[src/ablation.py](src/ablation.py): LR ve XGB temel modelleri, 3 bölme, test AUC ortalaması.

| Ayar | LR AUC | XGB AUC | Ort. gürültü üyeliği |
|---|---|---|---|
| Geleneksel ML (bulanık yok) | 0,804 | 0,841 | – |
| CBFC c=4, α=0,1 | **0,812** | 0,833 | – |
| CBFCN c=4, α=0,1 | **0,812** | 0,839 | 0,004 |
| CBFCN c=8, α=0,1 (ana deney) | 0,808 | 0,837 | 0,004 |
| CBFCN c=8, α=0 | 0,807 | **0,842** | 0,004 |
| CBFCN c=8, α=0,25 | 0,805 | 0,825 | 0,004 |
| CBFCN c=8, δ×0,5 | 0,810 | 0,836 | 0,013 |
| CBFCN c=8, δ×0,25 | 0,808 | 0,831 | 0,045 |
| CBFCN c=8, standartlaştırılmış | 0,804 | **0,842** | 0,111 |

- **Gürültü kümesi tek başına etkisiz:** aynı küme sayısında (c=4) CBFC ile CBFCN neredeyse aynı (LR: 0,8120 ve 0,8119).
- **Gürültü kümesini δ'yı küçülterek aktif hale getirmek işe yaramıyor:** XGB'de 0,837 → 0,831.
- **Asıl etken α-kesim:** α büyüdükçe her yerel model daha az veriyle eğitiliyor ve boosting zarar görüyor (α=0,25: 0,825). α=0'da CBFCN-XGB geleneksel XGB ile başa baş (0,842 ve 0,841).
- **LR'de bütün bulanık varyantlar geleneksel modelden iyi:** bulanık yerel modeller doğrusal modelin eksik kalan esnekliğini tamamlıyor.

![Ablasyon](results/figures/14_ablasyon.png)

---

## 🧾 Kural tabanları

### CBFCN'nin kural tabanı (makalenin yöntemi, Sugeno tipi)

Her küme bir bulanık kuraldır: *EĞER dosya K_k'ya μ_k derecesinde aitse O HALDE P_k = f_k(x, μ_k)*; çıkış Eş. 13 ile ağırlıklı ortalamadır. Eğitilmiş modelden `src/kural_tabani.py` ile çıkarılan kurallar (CBFCN-XGB, seed = 0): [results/tables/cbfcn_kural_tabani.csv](results/tables/cbfcn_kural_tabani.csv)

| Kural | EĞER (öncül: küme merkezi) | Ağırlık (≈dosya) | Dolandırıcılık % |
|---|---|---|---|
| K1 | Yaş orta yaşlı (≈48) VE Muafiyet standart (≈400 $) | 1.999 | 5,4 |
| **K2** | **Yaş orta yaşlı (≈42) VE Muafiyet yüksek (≈500 $)** | **203** | **17,5** |
| K3 | Yaş orta yaşlı (≈45) VE Muafiyet çok yüksek (≈700 $) | 236 | 5,8 |
| K4 | Yaş orta yaşlı (≈40) VE Muafiyet standart (≈400 $) | 2.418 | 5,6 |
| K5 | Yaş orta yaşlı (≈33) VE Muafiyet standart (≈400 $) | 2.773 | 6,0 |
| K6 | Yaş ileri yaşlı (≈71) VE Muafiyet standart (≈400 $) | 602 | 6,1 |
| K7 | Yaş ileri yaşlı (≈58) VE Muafiyet standart (≈400 $) | 1.470 | 5,4 |
| K8 | Yaş genç (≈27) VE Muafiyet standart (≈400 $) | 2.337 | 5,8 |
| Gürültü | dosya hiçbir tipik gruba benzemiyorsa | 41 | 7,3 |

## 🧭 Hasar dosyası triyajı: Mamdani kural tabanı (kendi eklememiz)

CBFCN bir olasılık üretir; ancak hasar uzmanının ihtiyacı "bu dosyayla ne yapayım?" sorusunun cevabıdır. Ders notlarındaki Mamdani yapısıyla:

- **Girdi 1:** CBFCN skoru (düşük / orta / yüksek)
- **Girdi 2:** küme riski = Σ_k μ_k · r_k, yani dosyanın benzediği kümelerin geçmiş dolandırıcılık oranı (düşük / orta / yüksek; genel orana göre)
- **Kural tabanı: 3 × 3 = 9 kural**; çıkarım VE = min, kırpma (min), birleşim (max); berraklaştırma alan merkezi (COA)

| Skor ↓ / Risk → | düşük | orta | yüksek |
|---|---|---|---|
| **düşük** | K1: rutin | K2: rutin | K3: ek belge |
| **orta** | K4: ek belge | K5: ek belge | K6: uzman |
| **yüksek** | K7: uzman | K8: uzman | K9: uzman |

Test verisinde **9 kuralın hepsi ateşleniyor** (K1 2.411 · K2 1.971 · K3 105 · K4 1.164 · K5 978 · K6 55 · K7 135 · K8 127 · K9 8 dosya).

> İlk tasarımda ikinci girdi gürültü kümesi üyeliğiydi; gürültü kümesi bu veride boş kaldığı için o girdiye bağlı kurallar hiç ateşlenmedi. Bu yüzden yine bulanık kümelemeden gelen ve gerçekten değişen küme riskine geçildi.

Test setinde (CBFCN-XGB, seed = 0):

| Triyaj kararı | Dosya sayısı | Gerçek dolandırıcılık oranı |
|---|---|---|
| rutin | 2.128 | %2,3 |
| ek belge | 819 | %12,6 |
| uzman incelemesi | 73 | **%37,0** |

"Uzman incelemesi" grubundaki dosyaların dolandırıcılık oranı genel oranın (%5,9) **≈ 6 katı**. Kararın gerekçesi dilsel kurallarla açıklanabiliyor; uzman neden o karara varıldığını görebiliyor.

![Mamdani ÜF](results/figures/12_mamdani_uyelik_fonksiyonlari.png)
![Karar yüzeyi](results/figures/13_mamdani_karar_yuzeyi.png)

> Bu modül makalede yoktur. Üyelik fonksiyonu parametreleri uzman varsayımıdır ve gerçek bir hasar inceleme sürecinde doğrulanmamıştır.

---

## 🚀 Çalıştırma

```bash
git clone https://github.com/kenissha/Bulan-kSistemler.git
cd Bulan-kSistemler
pip install -r requirements.txt          # veya kurulum.bat / kurulum.sh

python src/experiment.py     # ana deney + SIL.F tablosu  (~25 dk) -> results/tables/
python src/ablation.py       # duyarlılık analizi          (~15 dk) -> results/tables/ablasyon.csv
python src/plots.py          # tüm grafikler               (~1 dk)  -> results/figures/
jupyter notebook notebooks/cbfcn_sigorta_dolandiricilik.ipynb
```

Hızlı kullanım:

```python
import sys; sys.path.insert(0, "src")
from data_prep import load_vifd
from cbfcn import CBFCNClassifier
from xgboost import XGBClassifier

X, y = load_vifd()
model = CBFCNClassifier(XGBClassifier(n_estimators=20, max_depth=6, learning_rate=0.3),
                        n_clusters=8, noise=True, alpha_cut=0.1).fit(X.values, y)
proba = model.predict_proba(X.values)[:, 1]     # Eş. 13
U = model.membership(X.values)                  # son sütun = gürültü kümesi üyeliği
```

---

## ⚠️ Sınırlılıklar

- Yalnızca VIFD veri seti kullanıldı. Makalenin ikinci veri seti HPFD'de 558.211 satırın 81.468'e nasıl indirildiği makalede tarif edilmiyor.
- 10 yerine 6 algoritma kullanıldı ve hiperparametreler sabit tutuldu (ızgara araması yok).
- δ ve α-kesim değerleri makalede verilmiyor; seçimlerimiz sonucu etkileyebilir (bkz. ablasyon).
- Eşik, makaledeki gibi eğitim verisinde seçiliyor; ayrı bir doğrulama seti daha sağlıklı olurdu.
- Mamdani triyajın parametreleri uzman varsayımıdır.

## 📜 Kaynaklar

- Koç, O., Başer, F., & Selçuk-Kestel, A. S. (2024). Clustering based fuzzy classification with a noise cluster in detecting fraud in insurance. *Applied Soft Computing*, 167, 112430.
- Başer, F., Koç, O., & Selçuk-Kestel, A. S. (2023). Credit risk evaluation using clustering based fuzzy classification method. *Expert Systems with Applications*, 223, 119882.
- Davé, R. N. (1991). Characterization and detection of noise in clustering. *Pattern Recognition Letters*, 12, 657–664.
- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Springer.
- Campello, R. J. G. B., & Hruschka, E. R. (2006). A fuzzy extension of the silhouette width criterion for cluster analysis. *Fuzzy Sets and Systems*, 157, 2858–2875.
- Hand, D. J. (2009). Measuring classifier performance: a coherent alternative to the area under the ROC curve. *Machine Learning*, 77, 103–123.
- Ferraro, M. B., Giordani, P., & Serafini, A. (2019). fclust: An R package for fuzzy clustering. *The R Journal*, 11, 198–210.

## 🤖 Yapay zekâ kullanım beyanı

Kodun yazımında, makalenin okunup özetlenmesinde ve grafiklerin hazırlanmasında Claude (Anthropic) kullanılmıştır. Algoritmanın makaleye uygunluğu, deney sonuçları ve yorumlar tarafımdan kontrol edilmiştir.
