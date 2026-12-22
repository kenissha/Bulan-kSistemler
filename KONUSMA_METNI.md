# Sunum Konuşma Metni — slayt slayt ne söylenecek, ne gösterilecek

**Nasıl kullanılır:** Bu metni ezberleme. Her slaytta **ana fikri** anla, sonra kendi cümlelerinle söyle. Örnek cümleler sadece yol göstermek için.

İşaretler:

- 🎯 **Göster:** ekranda neyi işaret edeceksin (fare ile üzerine gel)
- 🗣️ **Söyle:** ne anlatacaksın (örnek cümleler)
- ⭐ **Vurgula:** hocanın aklında kalması gereken cümle
- ➡️ **Geçiş:** bir sonraki slayta geçerken söyleyeceğin cümle
- ⏱️ yaklaşık süre

**Toplam plan:** Slaytlar ~15 dk → Canlı demo ~3 dk → Kod gösterimi ~3 dk → Sorular.

---

## 0. Önce kendin anla: projenin 1 dakikalık özeti

Bunu anlarsan her slaytı rahat anlatırsın:

1. **Problem:** Sigorta şirketlerine gelen hasar dosyalarının küçük bir kısmı (%6) sahte. Bunları bulmak istiyoruz.
2. **Makale ne yapmış?** Dosyaları önce **benzerliklerine göre gruplara** ayırmış. Ama bir dosya bir gruba ya tam ait ya değil değil; **her gruba "biraz" ait** (bulanık mantık burada devreye giriyor). Örneğin %70 A grubuna, %25 B grubuna, %5 C grubuna benziyor.
3. Hiçbir gruba benzemeyen tuhaf dosyalar için ayrı bir **"gürültü kümesi"** (çöp sepeti gibi) açmış. Böylece tuhaf dosyalar grupları bozmuyor.
4. **Her grup için ayrı bir tahmin modeli** eğitmiş. Bir dosyanın sonucu, gruplara ait olma derecesine göre bu modellerin **ağırlıklı ortalaması**.
5. Makale "bu yöntem normal yöntemlerden daha iyi" demiş.
6. **Ben ne yaptım?** Aynı veriyle, aynı yöntemi Python'da sıfırdan yazdım ve sonuçları karşılaştırdım.
7. **Ne buldum?** Makalenin yöntemini doğru kurdum; sonuçlarım makaleyle neredeyse aynı (±0,01). **Ama** normal yöntemleri düzgün ayarlayınca, makaledeki "daha iyi" iddiası tutmadı. Nedenini de gösterdim.
8. **Ekstra:** Modelin verdiği olasılığı "bu dosyayı uzmana gönder / ek belge iste / rutin işle" kararına çeviren bir **bulanık kural sistemi (Mamdani)** ekledim. Dersteki çamaşır makinesi örneği gibi.

---

## 1. Terimler sözlüğü — her kısaltmanın sade anlamı

Hoca "bu ne?" derse bu cümlelerle cevap verebilirsin.

### Yöntemin adları
| Terim | Açılımı | Sade anlamı |
|---|---|---|
| **FKM / FCM** | Fuzzy k-Means / Fuzzy c-Means (Bulanık k-ortalamalar) | Dosyaları gruplara ayırır ama her dosya her gruba **bir derecede** aittir (ör. %70 A, %30 B). k-means'in bulanık hali. |
| **FKMN** | Fuzzy k-Means with Noise (Gürültü kümeli bulanık k-ortalamalar) | FKM + bir de **"çöp sepeti" grubu**: hiçbir gruba benzemeyen dosyalar buraya gider. Davé'nin 1991'deki fikri. |
| **CBFC** | Clustering Based Fuzzy Classification (Kümeleme tabanlı bulanık sınıflandırma) | Önce FKM ile grupla, **her grup için ayrı tahmin modeli** kur, sonuçları üyeliklerle ağırlıklı ortala. Yazarların 2023'te kredi riski için önerdiği yöntem. |
| **CBFCN** | CBFC with a Noise cluster (Gürültü kümeli CBFC) | CBFC'nin aynısı, sadece gruplama FKM yerine **FKMN** ile yapılıyor. **Makalenin önerdiği yöntem bu.** |
| **Mamdani** | Kişi adı (Mamdani, 1975) | Derste gördüğümüz bulanık çıkarım: "EĞER … VE … İSE …" kuralları, min-max, alan merkezi. Benim triyaj modülüm. |
| **Sugeno** | Kişi adı (Takagi–Sugeno, 1985) | Kuralın sonucu bulanık küme değil bir **fonksiyon/sayı**; çıkış ağırlıklı ortalama. CBFCN bu tipe benziyor. |

### Bulanık mantık kavramları
| Terim | Sade anlamı |
|---|---|
| **Üyelik derecesi (μ)** | Bir dosyanın bir gruba ne kadar ait olduğu; 0 hiç, 1 tamamen. Bir dosyanın tüm üyelikleri toplamı 1. |
| **m (bulanıklaştırıcı üs)** | Grupların ne kadar "yumuşak" olacağı. m = 1'e yakınsa klasik (keskin) gruplama, büyüdükçe herkes her gruba eşit ait olur. Makale **m = 2** kullanmış. |
| **Küme merkezi (v)** | Grubun "tipik dosyası"; gruptaki dosyaların üyelikle ağırlıklı ortalaması. |
| **δ (delta)** | Gürültü sepetinin her dosyaya olan sabit uzaklığı. Bir dosya bütün merkezlere δ'dan uzaksa çöp sepetine gider. |
| **α-kesim (alfa-kesim)** | "Bu gruba en az α kadar ait olanları al" eşiği. CBFCN'de her grubun modelini eğitmek için hangi dosyaların kullanılacağını seçer. Derste α-seviye kesim olarak geçti. |
| **Kural tabanı** | Bulanık sistemin "EĞER … İSE …" kurallarının listesi. |
| **Bulanıklaştırma** | Sayıyı dilsel terime çevirmek: skor 0,128 → "orta" (0,78 derecede). |
| **T-normu (min)** | Bulanık "VE": iki derecenin küçüğü alınır. |
| **S-normu (max)** | Bulanık "VEYA"/birleşim: büyüğü alınır. |
| **Kırpma** | Kuralın çıkış kümesini, kuralın ateşleme derecesinde "kesmek". |
| **COA (alan merkezi)** | Berraklaştırma: birleşen çıkış şeklinin ağırlık merkezi tek bir sayı olarak verilir. |
| **Üçgen / yamuk üyelik fonksiyonu** | Terimlerin şekli (trimf / trapmf), derste gördüğümüz gibi. |

### Ölçütler
| Terim | Sade anlamı |
|---|---|
| **AUC** | Modelin, dolandırıcı bir dosyaya normal bir dosyadan daha yüksek puan verme olasılığı. 0,5 = yazı-tura, 1 = mükemmel. **Eşikten bağımsız.** |
| **Duyarlılık (sensitivity, recall)** | Gerçek dolandırıcılıkların yüzde kaçını yakaladık. |
| **Özgüllük (specificity)** | Normal dosyaların yüzde kaçını doğru "normal" dedik. |
| **Doğruluk (accuracy)** | Toplamda yüzde kaç doğru. Dengesiz veride yanıltıcı (hiçbir şey yapmadan %94). |
| **H-measure** | AUC'ye benzer, ama yanlış sınıflandırmanın maliyetini de hesaba katan bir ölçü (Hand, 2009). Büyük olan iyi. |
| **Brier skoru** | Olasılık tahminlerinin ne kadar isabetli olduğu: (tahmin − gerçek)² ortalaması. Küçük olan iyi. |
| **Eşik** | Modelin verdiği olasılık kaçın üstündeyse "dolandırıcılık" diyeceğiz (0,5 mi, 0,1 mi?). |
| **SIL.F (bulanık siluet)** | Grupların ne kadar iyi ayrıştığını ölçer; küme sayısını seçmek için kullanılır. Büyük olan iyi. |
| **AvgR (ortalama sıra)** | Her ölçütte modelleri 1., 2., 3. diye sıralayıp sıraların ortalaması. Küçük olan iyi. |

### Deney ve kod terimleri
| Terim | Sade anlamı |
|---|---|
| **LR, DT, RF** | Lojistik regresyon, karar ağacı, rastgele orman: klasik makine öğrenmesi modelleri. |
| **XGB, LGBM, CB** | XGBoost, LightGBM, CatBoost: güçlü "boosting" modelleri (çok sayıda küçük ağacı sırayla birleştirir). |
| **Geleneksel ML** | Bulanık hiçbir şey eklenmemiş, modelin tek başına hali. |
| **VIFD / HPFD** | Makalenin iki veri seti: araç sigortası (VIFD, benim kullandığım) ve sağlık sigortası (HPFD). |
| **Bölme (split) %80/%20** | Verinin %80'i ile eğit, hiç görmediği %20'si ile test et. 5 farklı bölme yapıp ortalama aldık. |
| **seed** | Rastgeleliğin "tohumu"; aynı seed ile çalıştırınca aynı sonuç çıkar (tekrarlanabilirlik). |
| **Standartlaştırma** | Değişkenleri aynı ölçeğe getirmek (ortalama 0, sapma 1). |
| **Ablasyon** | Yöntemin parçalarını tek tek değiştirip/çıkarıp hangisinin işe yaradığını ölçmek. |
| **numpy** | Python'un matris/sayı hesap kütüphanesi. Formülleri bununla yazdım. |
| **scikit-learn** | Python'un makine öğrenmesi kütüphanesi (LR, DT, RF ve metrikler). |
| **R / fclust** | Makalenin kullandığı dil ve bulanık kümeleme paketi. |

---

## 2. "Neden böyle yaptın?" — kararlar ve gerekçeleri

Hoca en çok bunu sorar. Her kararın kısa gerekçesi:

### Yöntem ve kod
| Soru | Cevap |
|---|---|
| **Neden bulanık kümelemeyi hazır kütüphaneyle değil, numpy ile sıfırdan yazdın?** | Üç sebep: (1) Python'da Davé'nin gürültü kümeli yöntemini (FKMN) içeren yaygın bir kütüphane yok; scikit-fuzzy'de sadece klasik FCM var. (2) Formülleri makaledeki eşitliklerle **birebir** karşılaştırabilmek ve satır satır gösterebilmek istedim. (3) Gürültü kümesi gibi değişiklikleri kendim kontrol edebildim: sadece bir sütun ekleyerek. |
| **Makale R kullanmış, sen neden Python?** | Dersin ve benim çalıştığım ortam Python; makine öğrenmesi kütüphaneleri (scikit-learn, XGBoost) Python'da zengin. Makalenin R'daki fclust paketinin varsayılan ayarlarını Python'da aynen uyguladım. |
| **Neden kümelemeye dolandırıcılık bilgisini (y) de kattın?** | Makale öyle yapıyor (Eşitlik 7–9): girdi ve çıktı birlikte kümeleniyor. Testte y bilinmediği için merkezlerin sadece girdi kısmını kullanıyorum (`cbfcn.py` satır 117). |
| **Neden her grup için ayrı model?** | Makalenin yöntemi bu (Adım 4). Fikir: farklı tipteki dosyaların farklı kuralları olabilir; her grup kendi uzman modelini öğrenir. |

### Veri
| Soru | Cevap |
|---|---|
| **Neden araç sigortası verisi (VIFD), sağlık (HPFD) değil?** | VIFD'de makalenin bütün ön işlemesi yazılı: 42 değişken listesi var ve 15.100 / 892 sayılarını birebir tutturabildim. HPFD'de 558 bin satırın 81 bine nasıl indirildiği makalede anlatılmıyor; aynısını yapmam mümkün değildi. |
| **Neden yaşı 0 olan kayıtları attın?** | 16 yaşından küçük sürücü olamaz, hatalı kayıt. Atınca makaledeki 15.100 sayısı tam tuttu. |
| **Neden değişken seçimini tekrarlamadın?** | Makale zaten 42 değişkeni listelemiş; aynısını kullanmak karşılaştırmayı adil yapar. |

### Ayarlar
| Soru | Cevap |
|---|---|
| **Neden 10 değil 6 algoritma?** | Makalenin en iyi üçü (XGB, LGBM, CB) ve klasik karşılaştırmalar (LR, RF, DT) var. Çıkardıklarım (SVM, kNN, ANN, Naive Bayes) makalede de en kötü sıralarda; SVM bir deneyde 1 saatten uzun sürüyor. |
| **Neden hiperparametre araması (ızgara araması) yapmadın?** | Makale her bölme ve her grup için ayrı arama yapıyor; bu çok uzun sürer. Onun yerine makalenin Tablo 5'te raporladığı ortalama değerleri kullandım; böylece ayarlar makaleye yakın kaldı. |
| **Neden m = 2?** | Makale öyle almış (yaygın varsayılan). |
| **Neden FKM için 4, FKMN için 8 grup?** | Makalenin Tablo 4'teki seçimi. Ben de bulanık siluet ölçüsünü hesapladım, FKM için en iyi 4 çıktı; makaleyle aynı. |
| **Neden δ = ortalama uzaklık?** | Makale δ'yı yazmıyor. Makale R'da fclust paketini kullanmış; o paketin varsayılanı bu: önce normal FKM çalıştır, dosyaların merkezlere ortalama uzaklığını δ al. |
| **Neden α = 0,1?** | Makale sayı vermiyor. 8 grup + 1 gürültü = 9 grupta ortalama üyelik ≈ 1/9 ≈ 0,11; yani "gruba en az ortalama kadar ait olanları al" demek. Makaledeki "alt örneklem çok küçükse α = 0 al" kuralını da uyguladım. Ablasyonda 0 ve 0,25'i de denedim. |
| **Neden verileri ölçeklemedin (standartlaştırmadın)?** | Makale yazmıyor; ikisini de denedim. Makalenin siluet değerlerine **ancak ölçeklemeden** yaklaşabildim; ölçekleyince siluet ≈ 0 çıkıyor. fclust'un varsayılanı da ölçeklememek. |
| **Neden 5 bölme?** | Makale 5 farklı %80/%20 bölme yapıp ortalama almış; aynısını yaptım. |
| **Neden eşiği optimize ettin? Neden normal modellere de?** | Makalenin Adım 7'si bu. Adil olsun diye aynı eşik seçimini normal modellere de uyguladım; ayrıca 0,5 eşiğiyle de sonuçları kaydettim. |
| **H-measure'da neden farklı parametre?** | Makale "Beta(2,2)" yazıyor ama bu ayarla değerler makaledekinin dörtte biri çıkıyor (0,08 ve 0,30). R'daki hmeasure paketinin varsayılan ayarıyla makaleye çok yakın değerler çıktı; makale büyük ihtimalle onu kullanmış. |

---

## 3. Proje boyunca neleri değiştirdik ve neden? (iterasyonlar)

Hoca "ilk denemede ne oldu, neyi değiştirdin?" derse anlatabileceğin hikâye. Bu, düşünerek çalıştığını gösterir:

1. **Makaleyi tam okumadan önce basit bir versiyon düşündüm:** üyelikleri sadece ek değişken olarak eklemek. Makaleyi okuyunca yöntemin daha kapsamlı olduğunu gördüm (her grup için ayrı model, α-kesim, ağırlıklı ortalama) ve **makaledeki 7 adıma birebir uyan sürümü** yazdım.
2. **İlk denemede verileri standartlaştırdım; üyelikler neredeyse eşit çıktı** (her dosya her gruba ~aynı derecede ait), yani anlamlı grup yoktu. Makalenin siluet tablosuyla karşılaştırınca **makalenin ölçekleme yapmadığını** buldum ve öyle devam ettim.
3. **H-measure değerlerim makaleden çok düşük çıktı.** Ölçünün tanımını R paketinin koduyla karşılaştırıp makalenin farklı bir parametre kullandığını buldum.
4. **Sonuçlarım makaledeki "CBFCN daha iyi" iddiasını tutturmadı.** "Bende mi hata var?" diye kontrol ettim: CBFCN sonuçlarım makaleyle aynıydı, fark normal modellerdeydi. Nedenini anlamak için **ablasyon deneyi** yaptım.
5. **Ablasyonda gürültü kümesinin neredeyse boş kaldığını gördüm.** Bunu kümeleri tek tek inceleyerek doğruladım (gürültü kuralının ağırlığı ≈ 41 dosya).
6. **Mamdani triyajın ilk tasarımında ikinci girdi gürültü üyeliğiydi.** Kural ateşlenmelerini ölçünce bu girdiye bağlı 3 kuralın **hiç çalışmadığını** gördüm (%0), çünkü gürültü kümesi boş. Bu yüzden ikinci girdiyi **küme riski** yaptım ve kural tabanını 3×3 = 9 kurala genişlettim; şimdi 9 kuralın hepsi çalışıyor.
7. **Kural tabanını görünür yaptım:** CBFCN'nin her grubunu "EĞER … İSE …" kuralı olarak tabloya döken bir modül ekledim; bulanık sistemlerde kural tabanı temel olduğu için.

---

## 4. Bulanık mantık soruları — "Bulanık mantığı nerede, nasıl kullandın?"

### Tek cümlelik cevap (ezberle)
> "Bulanık mantığı iki yerde kullanıyorum: **modelin içinde** (bulanık kümeleme ve her kümenin bir Sugeno kuralı olması) ve **modelin çıkışında** (derste gördüğümüz Mamdani kural sistemi)."

### Dersteki her kavram projede nerede?
| Ders kavramı | Projede nerede | Kodda |
|---|---|---|
| **Bulanık küme, üyelik derecesi μ ∈ [0,1]** | Her hasar dosyasının her gruba bir üyelik derecesi var | `fuzzy_clustering.py` satır 32 |
| **Klasik kümenin genellemesi** | FKM, klasik k-means'in bulanık hali (m → 1 iken k-means olur) | `fuzzy_clustering.py` satır 81 |
| **Gürültü kümesi** | Hiçbir gruba uymayan dosyalar için ayrı küme | `fuzzy_clustering.py` satır 147 |
| **α-seviye kesim** (A_α = {x : μ(x) ≥ α}) | CBFCN'de her grubun modeli için dosya seçimi | `cbfcn.py` satır 128 |
| **Bulanık kural (EĞER … O HALDE)** | CBFCN'de her küme bir kural; Mamdani'de 9 kural | `kural_tabani.py`, `mamdani_triage.py` satır 62 |
| **Sugeno tipi çıkarım, ağırlıklı ortalama berraklaştırma** | CBFCN çıkışı: Σ μ·P / Σ μ (Eşitlik 13) | `cbfcn.py` satır 153 |
| **Üyelik fonksiyonu: üçgen (trimf), yamuk (trapmf)** | Mamdani girdileri ve çıkışı | `mamdani_triage.py` satır 27, 35, 44 |
| **Bulanıklaştırma** | Skor 0,128 → "orta" 0,78 | `mamdani_triage.py` satır 86 |
| **T-normu (min) = bulanık VE** | Kuralın ateşleme derecesi | `mamdani_triage.py` satır 98 |
| **Kırpma (Min-Max yöntemi)** | Çıkış kümesini ateşleme derecesinde kesmek | `mamdani_triage.py` satır 100 |
| **S-normu (max) = bulanık VEYA, birleşim** | Kuralların çıktılarını birleştirmek | `mamdani_triage.py` satır 101 |
| **Berraklaştırma: alan merkezi (COA)** | Tek bir öncelik puanı (0–100) | `mamdani_triage.py` satır 105 |
| **Dilsel değişken / dilsel terim** | "skor: düşük / orta / yüksek", "öncelik: rutin / ek belge / uzman" | `mamdani_triage.py` satır 44–60 |

### Olası bulanık mantık soruları ve cevapları
| Soru | Cevap |
|---|---|
| **Bulanık küme ile klasik küme farkı?** | Klasik kümede eleman ya içeride (1) ya dışarıda (0). Bulanık kümede 0 ile 1 arasında bir derecesi var. Bir dosya %70 bir gruba, %30 diğerine ait olabilir. |
| **Üyelik 0,7 demek %70 olasılık mı?** | Hayır. Derste şişe örneği vardı: "%50 ihtimalle saf su" olasılıktır, "%50 oranında saf su" bulanık üyeliktir. Üyelik bir benzerlik derecesidir, olasılık değil. |
| **Neden klasik k-means değil de bulanık kümeleme?** | Hasar dosyaları net gruplara ayrılmıyor; bir dosya birkaç tipe kısmen benzeyebiliyor. Bulanık kümeleme bu ara durumu üyelik derecesiyle ifade ediyor. Ayrıca CBFCN'de bu üyelikler modellerin ağırlığı oluyor. |
| **m ne demek?** | Bulanıklık derecesi. m → 1 iken klasik k-means (keskin), m büyüdükçe herkes her gruba eşit ait olur. Makale m = 2. |
| **Gürültü kümesi bulanık mantıkla nasıl ilişkili?** | Klasik bulanık kümelemede üyelik toplamı 1'e zorlanır; bu yüzden aykırı dosya da bir gruba girer. Gürültü kümesi bu kısıtı gevşetiyor: gerçek grupların toplamı 1'den küçük olabiliyor, kalan pay gürültüye gidiyor. |
| **Kural tabanını nasıl oluşturdun?** | Derste de anlatıldığı gibi uzman bilgisiyle. İki girdinin üçer terimi var; 3 × 3 = 9 kombinasyonun hepsi için bir kural yazdım (tam kural tablosu). Mantık şu: skor ya da risk arttıkça öncelik artıyor. |
| **Neden 9 kural?** | 2 girdi × 3 terim = 9 kombinasyon; tablonun her hücresi bir kural. Derste 7 × 7 = 49 kurallı örnek de vardı, aynı mantık. |
| **Kuralın ateşleme derecesi nasıl hesaplanıyor?** | "VE" bağlacı için minimum: K5 = min(skor-orta 0,78; risk-orta 0,98) = 0,78. |
| **Mamdani ile Sugeno farkı?** | Mamdani'de kuralın sonucu bir bulanık küme (ör. "uzman incelemesi"), sonra COA ile berraklaştırılır. Sugeno'da sonuç bir sayı/fonksiyon, çıkış ağırlıklı ortalama. Projede ikisi de var: CBFCN Sugeno tipi, triyaj Mamdani. |
| **Neden min ve max?** | En yaygın T-normu ve S-normu, derste de bunlar. Cebirsel çarpım gibi başka T-normları da kullanılabilirdi. |
| **Kırpma mı, ölçeklendirme mi?** | Kırpma (Min-Max) kullandım. Ölçeklendirme (Max-Dot) da olabilirdi; derste ikisi de gösterildi. |
| **Neden COA, MOM / SOM / LOM değil?** | COA tüm çıkış şeklini hesaba katıyor, en yaygın yöntem. Dersteki çamaşır makinesi örneğinde de MOM 800, COA ≈ 750 çıkmıştı; yöntem değişince sonuç değişir. |
| **Üyelik fonksiyonlarını neden üçgen ve yamuk seçtin?** | En yaygın ve en kolay yorumlanan fonksiyonlar. Uç terimler ("düşük", "yüksek") için yamuk, ortadaki terim için üçgen. |
| **Üyelik fonksiyonu sınırlarını nasıl belirledin?** | Skor için CBFCN'nin seçtiği eşik ≈ 0,1 olduğundan "orta" terimini 0,05–0,30 arasına koydum. Risk için genel dolandırıcılık oranını (%5,9) referans aldım: altı "düşük", iki katı ve üstü "yüksek". |
| **Bulanıklaştırma ve berraklaştırma nerede?** | Mamdani'de açıkça var: `bulaniklastir` (satır 86) ve COA (satır 105). CBFCN'de üyelik hesabı bir bulanıklaştırma, ağırlıklı ortalama bir berraklaştırma. |
| **Bulanık mantık sonucu iyileştirdi mi?** | Dürüst cevap: güçlü modellerde AUC'yi artırmadı, lojistik regresyonda artırdı (0,805 → 0,817). Asıl katkı **yorumlanabilirlik**: hangi grubun riskli olduğunu kural olarak görebiliyoruz ve bunu açıklanabilir bir triyaj kararına çevirebiliyoruz. |
| **Bulanık mantık olmadan aynı şeyi yapamaz mıydın?** | Tahmin kısmını yapabilirdim (normal XGBoost da iyi). Ama "bu dosya %70 bu gruba benziyor" ve "skor orta VE risk yüksek → uzman" gibi insanın okuyabileceği gerekçeler bulanık yapıdan geliyor. Hasar uzmanına "bu dosya neden uzmana gitti?" diye kararın gerekçesini açıklayabilmek için bu önemli. |

---

## 5. Hocanın sorduğu kod soruları: üyelik fonksiyonları, "8. kural", "neden min?"

### 5.1 "Üyelik fonksiyonları nerede, nerede çağrılıyor, nasıl çalışıyor?"

Projede **iki tür üyelik fonksiyonu** var. Önce bunu söyle:
> "İki tür üyelik fonksiyonu var hocam. Biri Mamdani tarafında, derste gördüğümüz **üçgen ve yamuk** fonksiyonlar. Diğeri bulanık kümelemede; orada şekli önceden verilmiyor, **uzaklıktan hesaplanıyor**."

#### (A) Üçgen ve yamuk üyelik fonksiyonları — `src/mamdani_triage.py`

**Nerede tanımlı:**
| Satır | Ne |
|---|---|
| **27** | `def trimf(x, a, b, c)`: üçgen fonksiyon |
| **35** | `def trapmf(x, a, b, c, d)`: yamuk fonksiyon |

**Nasıl çalışıyor:** Üçgen, iki doğrunun **küçüğüdür**: soldan yükselen doğru `(x − a)/(b − a)` ve sağa doğru inen doğru `(c − x)/(c − b)`. Satır **32**: `return np.clip(np.minimum(left, right), 0, 1)` → iki doğrunun minimumu üçgeni çizer, `clip` de sonucu 0–1 arasında tutar (dışarıda 0, tepede 1). Yamuk aynı mantık, ortada 1'de düz bir tavan var (satır **40**).

**Sayıyla örnek (hocaya göster):** skor = 0,128 için "orta" = `trimf(0.128, 0.05, 0.15, 0.30)`

- Sol doğru: (0,128 − 0,05)/(0,15 − 0,05) = **0,78**
- Sağ doğru: (0,30 − 0,128)/(0,30 − 0,15) = 1,15
- min(0,78; 1,15) = **0,78** → dosya "orta" terimine 0,78 derecede ait.

**Nerede kullanılıyor (dilsel terimler):**
| Satır | Ne |
|---|---|
| **45–47** | Skor terimleri: düşük = yamuk, orta = üçgen, yüksek = yamuk |
| **50–52** | Küme riski terimleri |
| **56–58** | Çıkış (öncelik) terimleri: rutin, ek belge, uzman incelemesi |

**Nerede çağrılıyor (zincir):**
```
infer()  (satır 92)
  └─ bulaniklastir(skor, risk)  (satır 94 → tanımı satır 86)
        └─ SKOR_TERIMLERI / RISK_TERIMLERI içindeki trimf / trapmf çağrılır (satır 88-89)
```
`infer` de `demo.py`'den ve `infer_many`'den (satır 117) her dosya için çağrılır.

🗣️ "Üyelik fonksiyonları satır 27 ve 35'te tanımlı. Satır 45'ten itibaren her dilsel terime bir fonksiyon atanıyor. `infer` bir dosyayı işlerken önce `bulaniklastir`'ı çağırıyor; o da bu fonksiyonları çalıştırıp her terimin üyelik derecesini veriyor. Mesela skor 0,128 'orta' terimine 0,78 derecede ait."

> Canlı göstermek istersen terminalde:
> ```bash
> python -c "import sys; sys.path.insert(0,'src'); import mamdani_triage as mt; print(mt.trimf(0.128, 0.05, 0.15, 0.30))"
> ```
> Ekrana `0.78` yazar.

#### (B) Bulanık kümelemedeki üyelik — `src/fuzzy_clustering.py`

**Nerede tanımlı:** satır **32** `memberships_from_distances(D2, m)`. Burada sabit bir şekil yok; üyelik **uzaklıktan** hesaplanıyor:

- Satır 45: her merkez için ağırlık = uzaklık^(−1/(m−1)); m = 2 iken bu **1/uzaklık²**. Yakın merkez → büyük ağırlık.
- Satır 46: ağırlıklar satır toplamına bölünüyor → bir dosyanın üyelikleri toplamı 1.

**Sayıyla örnek:** Bir dosyanın iki merkeze uzaklık kareleri 1 ve 4 olsun. Ağırlıklar 1/1 = 1 ve 1/4 = 0,25; toplam 1,25 → üyelikler **0,8 ve 0,2**. Yakın olan merkeze %80, uzak olana %20 ait.
Gürültü kümesi varsa (δ² = 9 gibi) bu sabit uzaklık da üçüncü bir "merkez" gibi hesaba katılır → 0,735 / 0,184 / 0,082. Dosya iki merkeze de çok uzaksa (100 ve 120) → üyeliğin **%86'sı gürültüye** gider.

**Nerede çağrılıyor:**
| Satır | Ne |
|---|---|
| `fuzzy_clustering.py` **71** | FKM'nin `_membership` fonksiyonu bunu çağırır |
| `fuzzy_clustering.py` **148** | FKMN'nin `_membership`'i önce δ² sütununu ekler (147), sonra bunu çağırır |
| `fuzzy_clustering.py` **83, 87** | Kümeleme döngüsünde her adımda üyelikler yeniden hesaplanır |
| `fuzzy_clustering.py` **114** | Test dosyaları için (merkezler sabit) |
| `cbfcn.py` **95** | CBFCN, merkezlerin x kısmıyla üyelikleri hesaplar |
| `cbfcn.py` **121, 146** | Eğitimde ve tahminde `self.membership(X)` ile çağrılır |

🗣️ "Kümelemede üyelik fonksiyonunun önceden bir şekli yok; dosyanın merkezlere uzaklığından hesaplanıyor. Satır 32'deki fonksiyon, yakın merkeze büyük, uzak merkeze küçük üyelik veriyor ve toplamı 1 yapıyor. Gürültü kümesi de satır 147'de sabit bir uzaklık sütunu olarak ekleniyor."

---

### 5.2 "8. kural nerede çalışıyor, nerede tetikleniyor?"

Önce sor ya da kendin belirt: "Mamdani'deki 8. kural mı, CBFCN'deki 8. kural mı?" İkisinin de cevabı:

#### Mamdani K8: "EĞER skor yüksek VE küme riski orta İSE uzman incelemesi"
| Ne | Nerede |
|---|---|
| **Tanımı** | `mamdani_triage.py` **satır 70** (KURALLAR listesinin 8. elemanı) |
| **Çalıştığı yer** | `infer` içindeki döngü, **satır 97–101**. Döngü 9 kuralı sırayla gezer; 8. turda K8 işlenir. |
| **Tetiklenme (ateşleme)** | **Satır 98**: `w = min(μ_skor[yüksek], μ_risk[orta])`. İki üyelik de 0'dan büyükse w > 0 olur, yani kural tetiklenir. |
| **Ne zaman tetiklenir** | Skor 0,20'nin üstünde VE küme riski 0,055–0,120 arasında olduğunda. |
| **Sonra** | Satır 100: "uzman incelemesi" kümesi w seviyesinde kırpılır. Satır 101: diğer kuralların çıktılarıyla max ile birleşir. |
| **Kaç dosyada** | Test setinde 127 / 3.020 dosyada tetikleniyor. |

**Örnek dosya** (canlı çıktıdan): skor 0,342, risk 0,059 → μ_skor[yüksek] = 0,94, μ_risk[orta] = 0,83 → **K8 = min(0,94; 0,83) = 0,83**. Aynı dosyada K7 de 0,17 ile tetikleniyor. COA = 83,9 → **uzman incelemesi** (ve bu dosya gerçekten dolandırıcılık).

#### CBFCN K8: "EĞER Yaş genç (≈27) VE Muafiyet standart (≈400 $) O HALDE P = f_K8(x, μ)"
| Ne | Nerede |
|---|---|
| **Kuralın modeli eğitilir** | `cbfcn.py` **satır 126–136**, döngüde k = 7 (0'dan saydığı için 8. kural). μ > 0,1 olan 4.665 dosyayla eğitilir. |
| **Tetiklenme derecesi** | Dosyanın 8. kümeye üyeliği μ (`cbfcn.py` satır 89–95). |
| **Kuralın çıktısı** | `cbfcn.py` **satır 147**: 8. modelin olasılığı P. |
| **Sonuca katkısı** | `cbfcn.py` **satır 153** (Eşitlik 13): P × μ, toplam üyeliğe bölünerek. |

**Canlı gösterim (herhangi bir kural için):**
```bash
python src/kural_goster.py 8
```
Bu komut 8. kuralı **iki kural tabanında da** gösterir: tanımlandığı satırı, ne zaman tetiklendiğini, kaç dosyada tetiklendiğini ve en güçlü tetiklendiği dosyada adım adım hesabı. Hoca başka bir kural sorarsa numarayı değiştir (1–9). Model eğitildiği için 30–60 saniye sürer.

---

### 5.3 "Kural için neden `min` kullandın? (return'de neden min var?)"

Kodda `min` **üç ayrı yerde** geçiyor ve üçünün sebebi farklı. Hoca hangisini gösterirse ona göre cevap ver:

| Nerede | Kod | Neden min? |
|---|---|---|
| **Üyelik fonksiyonunun return'ü** (trimf satır 32, trapmf satır 40) | `return np.clip(np.minimum(left, right), 0, 1)` | **Şekli çizmek için.** Üçgen, yükselen ve inen iki doğrunun minimumudur: tepenin solunda yükselen doğru, sağında inen doğru küçük kalır. Bu bir mantık işlemi değil, geometri. Yamukta `min(yükselen, 1, inen)` ile tavan 1'de düz kalır. |
| **Kuralın ateşlenmesi** (satır 98) | `w = min(μ_skor, μ_risk)` | **Bulanık "VE" = minimum (T-normu).** Kural "skor yüksek **VE** risk orta" diyor; kural en zayıf koşulu kadar doğru olabilir. Skor 0,94 derece "yüksek", risk 0,83 derece "orta" ise kural en fazla 0,83 doğrudur. Derste: μ_A∩B(x) = min(μ_A(x), μ_B(x)). |
| **Kırpma** (satır 100) | `np.minimum(w, ONCELIK_TERIMLERI[...])` | **Mamdani'nin min (kırpma) yöntemi.** Kuralın sonuç kümesi, kuralın ateşleme derecesi kadar yükseklikte kesilir. Derste "Kırpma (Min–Max)" yöntemi. |

Bağlantılı sorular:

- **"VEYA olsaydı ne kullanırdın?"** → max (S-normu). Kuralları birleştirirken zaten max kullanıyorum (satır 101).
- **"Min yerine başka bir şey olur muydu?"** → Evet, başka T-normları da var: cebirsel çarpım (a·b), sınırlı çarpım (max(0, a + b − 1)). Derste T_min en yaygını olarak geçti; ben onu seçtim. Çarpım kullansaydım K8 = 0,94 × 0,83 = 0,78 olurdu; sonuç biraz değişirdi ama yöntem aynı.
- **"Kırpma yerine ne kullanılabilirdi?"** → Ölçeklendirme (Max–Dot): çıkış kümesini kesmek yerine w ile çarpmak. Derste ikisi de var.

🗣️ "Return'deki min mantık işlemi değil hocam, üçgenin şeklini çiziyor: yükselen ve inen doğrunun küçüğü. Kuraldaki min ise bulanık VE: kural, en zayıf koşulu kadar doğru olabilir. Bu derste gördüğümüz minimum T-normu. Kırpmadaki min de Mamdani'nin min yöntemi: çıkış kümesini kuralın gücü kadar kesiyor."

---

### 5.4 "Tüm kurallar nerede, hangi satırda kullanılıyor?"

Bunu tek komutla bulabiliyoruz. `kural_goster.py`'nin üç kullanımı var:

| Komut | Ne yapar | Süre |
|---|---|---|
| `python src/kural_goster.py nerede` | Kuralların kodda geçtiği **bütün satırları** listeler: tanım, döngü, min, kırpma, max, COA ve kuralları kullanan diğer dosyalar. Model eğitmez. | anında |
| `python src/kural_goster.py hepsi` | 9 Mamdani + 9 CBFCN kuralını tablo halinde verir: her kural kaç dosyada tetiklendi, o dosyalarda gerçek dolandırıcılık oranı ne. Sonunda `nerede` çıktısını da ekler. | 30–60 sn |
| `python src/kural_goster.py 8` | Tek bir kural (1–9), adım adım hesabıyla (bkz. 5.2). | 30–60 sn |

Satır numaraları elle yazılmadı; komut **kaynak dosyalarda arayarak** buluyor. Kod değişse bile doğru satırı gösterir.

**`nerede` çıktısının özeti (hocaya söyleyeceğin yerler):**

| Ne | Mamdani (`mamdani_triage.py`) | CBFCN (`cbfcn.py`) |
|---|---|---|
| Kuralların tanımı | **62–71** (`KURALLAR`, her satır bir kural, K1…K9) | **113–117** kümeleme: merkezler = kuralların öncülleri |
| Kural sayısı | 3 × 3 = 9 | **122** `n_rules` = 8 küme + 1 gürültü |
| Üyelik / bulanıklaştırma | **44–58** terimler, **94** `bulaniklastir` | **89–95** `membership` (gürültü kuralı: **94**, δ sütunu) |
| Kuralların tek tek işlendiği yer | **97** döngü | **126** döngü (her kural için model, **133**) |
| Ateşleme | **98** `w = min(...)` (VE = min) | üyelik μ'nün kendisi |
| Kuralın çıktısı | **100** kırpma (min) | **147** P_k |
| Kuralların birleşimi | **101** max, **105** COA | **153** Eş. 13 (μ ile ağırlıklı ortalama) |
| Okunur kural tablosu | — | `kural_tabani.py` **29** |
| Başka nerede kullanılıyor | `demo.py` 89, 98, 103, 106; `plots.py` 379, 384, 385 | `demo.py` 72, 77; `plots.py` 374 |

**`hepsi` çıktısından önemli sonuç: Mamdani kuralları mantıklı çalışıyor.**

| Kural | EĞER skor | VE risk | İSE | Tetiklendiği dosya | Bu dosyalarda gerçek dolandırıcılık |
|---|---|---|---|---|---|
| K1 | düşük | düşük | rutin | 2.411 | %3,4 |
| K2 | düşük | orta | rutin | 1.971 | %3,4 |
| K3 | düşük | yüksek | ek belge | 105 | %2,9 |
| K4 | orta | düşük | ek belge | 1.164 | %12,1 |
| K5 | orta | orta | ek belge | 978 | %12,6 |
| K6 | orta | yüksek | uzman incelemesi | 55 | %14,5 |
| K7 | yüksek | düşük | uzman incelemesi | 135 | %24,4 |
| K8 | yüksek | orta | uzman incelemesi | 127 | %26,0 |
| K9 | yüksek | yüksek | uzman incelemesi | 8 | **%62,5** |

🗣️ "Rutin kurallarının tetiklendiği dosyalarda dolandırıcılık %3, uzman incelemesi kurallarında %24–62. Kurallar riski doğru sıralıyor. 9 kuralın hepsi test verisinde en az bir kez tetikleniyor."

> Komut olmadan da bulunur: VS Code'da **⌘ + ⇧ + F** (Windows'ta Ctrl + Shift + F) ile `KURALLAR` ara. Terminalde: `grep -n "KURALLAR" src/*.py`

---

## BÖLÜM A — GİRİŞ (slayt 1–5, ~3 dk)

### Slayt 1 — Kapak ⏱️ 20 sn
🗣️ "Merhaba hocam. Benim konum sigorta dolandırıcılığının tespitinde gürültü kümeli bulanık sınıflandırma. 2024'te Applied Soft Computing dergisinde yayımlanmış bir makaleyi inceledim, yöntemini Python'da sıfırdan yeniden yazdım ve sonuçlarımı makalenin sonuçlarıyla karşılaştırdım. Sonda da derste gördüğümüz Mamdani kural sistemiyle, modelin sonucunu bir karara nasıl çevirdiğimi göstereceğim."

➡️ "Önce sunumun akışını göstereyim."

### Slayt 2 — Sunumun akışı ⏱️ 15 sn
🎯 Beş kutuyu hızlıca göster.
🗣️ "Sunum beş bölümden oluşuyor. Önce problemi, sonra makaleyi, sonra benim uygulamamı anlatacağım. ⭐ **Asıl ağırlık dördüncü bölümde: makalenin sonuçları ile benim sonuçlarımın karşılaştırması.** En sonda da kodu çalıştırıp göstereceğim."

### Slayt 3 — Problem ⏱️ 45 sn
🎯 Soldaki üç sayıyı tek tek göster, sonra sağdaki grafiği.
🗣️ "Sigorta dolandırıcılığı çok pahalı bir problem: sözleşmelerin %10–20'si etkileniyor, sadece ABD'de yıllık maliyet 308 milyar dolar. Bizim veri setimizde 15.100 hasar dosyası var ve bunların sadece %5,9'u dolandırıcılık."
🎯 Grafikteki kısa çubuğu göster.
🗣️ "Burada önemli bir tuzak var: Bir model hiçbir dosyaya 'dolandırıcılık' demese bile %94 doğru çıkar, çünkü dosyaların %94'ü zaten normal. ⭐ **O yüzden doğruluk oranına değil, AUC ve duyarlılık gibi ölçülere bakıyoruz.**"
> AUC'yi sorarsa: "Modelin dolandırıcı dosyaya normal dosyadan daha yüksek puan verme becerisi. 0,5 rastgele, 1 mükemmel."

➡️ "Peki neden bulanık mantık?"

### Slayt 4 — Neden bulanık mantık? ⏱️ 45 sn
🎯 Önce soldaki kutu.
🗣️ "Klasik mantıkta bir dosya ya 'şüpheli' ya 'normal'dir; arası yok. Mesela 'muafiyet 500 dolardan büyükse şüpheli' dersek, 499 dolarlık dosya tamamen normal mi sayılacak? Bu mantıklı değil."
🎯 Sağdaki kutu.
🗣️ "Derste gördüğümüz bulanık küme mantığında ise her dosyanın her gruba 0 ile 1 arasında bir **üyelik derecesi** var. Yani dosya kısmen şüpheli olabilir."
🎯 Alttaki lacivert şeridi göster.
🗣️ "Mesela bu örnek dosya %70 K1 grubuna, %25 K2 grubuna benziyor; %5 de hiçbir gruba benzemiyor, yani sıra dışı. ⭐ **Makalenin katkısı tam bu son kısım: hiçbir gruba uymayan dosyaları ayrı bir 'gürültü kümesinde' toplamak.**"

### Slayt 5 — İlgili çalışmalar ⏱️ 30 sn
🎯 Tabloyu yukarıdan aşağı gez, en alttaki kalın satırda dur.
🗣️ "Literatürde sigorta dolandırıcılığında bulanık kümeleme kullanan çalışmalar var. Ama çoğu bulanık kümelemeyi aykırı dosyaları **atmak** için kullanmış. ⭐ **İncelediğim makale ise aykırı dosyaları atmıyor, gürültü kümesiyle modele dahil ediyor.** Literatürdeki boşluk bu."

➡️ "Şimdi makaleyi anlatayım."

---

## BÖLÜM B — MAKALE (slayt 6–12, ~5 dk)

### Slayt 6 — Makale ⏱️ 30 sn
🎯 Üstteki başlığı, sonra tablodaki "Katkı" ve "İddia" satırlarını göster.
🗣️ "Makale Koç, Başer ve Selçuk-Kestel'in, 2024. ODTÜ ve Ankara Üniversitesi'nden. Aynı yazarlar daha önce kredi riski için **CBFC**, yani *kümeleme tabanlı bulanık sınıflandırma* diye bir yöntem önermişler. Bu makalede o yöntemin kümeleme adımına gürültü kümesi ekliyorlar; adı da **CBFCN**, yani *gürültü kümeli CBFC* oluyor. İki veri seti, on algoritma, altı ölçüt kullanmışlar. ⭐ **İddiaları: CBFCN altı ölçütün beşinde en iyi.**"
> Kısaltmayı sorarsa: "CBFCN = Clustering Based Fuzzy Classification with a Noise cluster."

### Slayt 7 — FKM (bulanık k-ortalamalar) ⏱️ 50 sn
🎯 Soldaki formülleri göster ama formülleri tek tek okuma.
🗣️ "Yöntemin temeli **bulanık k-ortalamalar**, kısaca FKM. Bildiğimiz k-ortalamalar gruplamasının bulanık hali: klasik k-means'te her dosya tek bir gruba girer, burada her gruba bir derecede ait olur. Basitçe şöyle çalışıyor:"
🎯 Sağdaki maddeleri göster.
🗣️ "Önce birkaç grup merkezi seçiliyor. Her dosyanın her merkeze uzaklığı hesaplanıyor. **Yakın olduğu merkeze yüksek, uzak olduğuna düşük üyelik** veriliyor; bir dosyanın üyeliklerinin toplamı 1. Sonra merkezler, dosyaların üyelikleriyle ağırlıklı ortalama alınarak güncelleniyor. Bu iki adım, değişim bitene kadar tekrarlanıyor."
🗣️ "m sayısı bulanıklık derecesi; makalede 2 alınmış."
🎯 Sağ alttaki mavi kutuyu göster.
🗣️ "Bunu kodda `fuzzy_clustering.py` dosyasında, hazır kütüphane kullanmadan kendim yazdım."

### Slayt 8 — Gürültü kümesi ⏱️ 50 sn
🎯 Sağdaki iki grafiği göster; önce sol grafik, sonra sağ grafik.
🗣️ "Klasik yöntemin bir sorunu var: Her dosya mutlaka bir gruba ait olmak zorunda. Bu yüzden tuhaf, aykırı bir dosya da bir gruba giriyor ve o grubun merkezini kendine doğru çekiyor."
🎯 Sol grafikte merkezlerin (turuncu X) yukarı kaydığını göster.
🗣️ "Bu grafiği kendi kodumla oluşturdum. Gerçek merkezler y = 0'da, ama 15 aykırı nokta merkezleri yukarı çekmiş."
🎯 Sağ grafik.
🗣️ "Gürültü kümesinde her noktaya sabit bir δ uzaklıkta hayali bir 'çöp sepeti' ekleniyor. Hiçbir gruba yakın olmayan nokta üyeliğini bu sepete veriyor. ⭐ **Sonuç: merkezler gerçek yerinde kalıyor, aykırı noktalar mavi, yani yüksek gürültü üyeliği alıyor.**"

### Slayt 9 — CBFCN'nin 7 adımı ⏱️ 1 dk
🎯 Kutuları 1'den 7'ye sırayla göster.
🗣️ "Makalenin yöntemi 7 adım:

1. Dosyaları, dolandırıcılık bilgisiyle birlikte gürültü kümeli yöntemle grupluyoruz.
2. Her dosyanın her gruba üyeliğini hesaplıyoruz.
3. Her grup için o gruba yeterince ait dosyaları seçiyoruz (α-kesim).
4. **Her grup için ayrı bir tahmin modeli eğitiyoruz.**
5. Her model 'bu dosya ne kadar olası dolandırıcılık' diye bir olasılık veriyor.
6. ⭐ **Bu olasılıkları üyelik dereceleriyle ağırlıklı ortalıyoruz.** Dosya hangi gruba daha çok benziyorsa o grubun modeli daha çok söz sahibi.
7. Son olarak 'dolandırıcılık' demek için bir eşik seçiyoruz."
🎯 Sağ alttaki mavi kutu.
🗣️ "Derste gördüğümüz açıdan bakarsak her grup aslında bir bulanık kural. Bunu bir sonraki slaytta açık açık gösteriyorum."

### Slayt 10 — CBFCN'nin kural tabanı ⭐ ⏱️ 50 sn
🎯 Üstteki mavi şeridi göster.
🗣️ "Bulanık sistemlerin temeli kural tabanı. CBFCN'de kurallar açıkça yazılmıyor ama her grup aslında şöyle bir kural: **'EĞER dosya bu gruba μ derecesinde aitse, O HALDE dolandırıcılık olasılığı bu grubun modelinin söylediğidir.'** Çıkış da derste gördüğümüz ağırlıklı ortalama, yani Sugeno tipi berraklaştırma."
🎯 Tablodaki K2 satırını (kırmızı 17,5) göster.
🗣️ "Bu tabloyu kendi kodumla, eğittiğim modelden çıkardım. 9 kural var: 8 gerçek grup ve 1 gürültü grubu. Mesela K2: 'EĞER yaşı 42 civarında VE muafiyeti 500 dolar ise'. ⭐ **Bu grupta dolandırıcılık %17,5; genel oranın üç katı. En riskli kural bu.**"
🎯 En alttaki "Gürültü" satırını göster.
🗣️ "Gürültü kuralının ağırlığı sadece yaklaşık 41 dosya. Yani bu veride gürültü kümesi neredeyse boş kalıyor; bunu birazdan tekrar göreceğiz."

### Slayt 11 — Makalenin deney düzeni ⏱️ 30 sn
🎯 Dört kutuyu hızlıca gez.
🗣️ "Makale iki veri seti kullanmış; ben araç sigortası verisini seçtim. On algoritma, her biri üç şekilde: normal, CBFC ve CBFCN. Altı ölçüt ve beş farklı eğitim/test bölmesi. Küme sayısını bulanık siluet ölçüsüyle seçmişler."

### Slayt 12 — Makalenin bulguları ⏱️ 40 sn
🎯 Üstteki üç kutuyu göster.
🗣️ "Makaleye göre en iyi modeller CBFCN-XGBoost, CBFCN-LightGBM ve CBFCN-CatBoost. Mesela CBFCN-XGB'nin AUC'si 0,840, normal XGB'nin 0,822."
🎯 Tablodaki CBFCN satırı.
🗣️ "Ortalama sıralamada da CBFCN beş ölçütte birinci."
🎯 Alttaki kırmızı cümle.
🗣️ "⭐ **Ama bir şey dikkatimi çekti: makalede bütün modeller dolandırıcılıkların en fazla %20'sini yakalıyor ve doğruluk %94. Bu, hiçbir şey yapmayan modelin doğruluğuyla aynı.** Bunun nedenini kendi deneyimde göstereceğim."

➡️ "Şimdi benim uygulamama geçiyorum."

---

## BÖLÜM C — BENİM UYGULAMAM (slayt 13–15, ~2 dk)

### Slayt 13 — Yazılım mimarisi ⏱️ 40 sn
🎯 Üstteki dört kutuyu soldan sağa göster (oklarla).
🗣️ "Kodu Python'da yazdım. Ana akış şöyle: veri hazırlama, bulanık kümeleme, CBFCN algoritması ve ölçütler. ⭐ **Bulanık kümeleme için hazır kütüphane kullanmadım; formülleri doğrudan numpy ile yazdım.** Bunun iki sebebi var: Python'da gürültü kümeli bulanık kümelemeyi yapan yaygın bir kütüphane yok, ve makaledeki her eşitliği kodda satır satır gösterebilmek istedim."
> "Makale R kullanmış, sen neden Python?" derse: "Ders ve benim çalışma ortamım Python. Makalenin R paketinin varsayılan ayarlarını Python'da aynen uyguladım."
🎯 Alttaki kutular.
🗣️ "Bunun dışında ana deney, ablasyon deneyi, Mamdani kural sistemi ve sınıfta çalıştıracağım bir demo dosyası var."

### Slayt 14 — Makaleye sadakat ⏱️ 40 sn
🎯 Yeşil yazılar ("Birebir"), sonra turuncu yazılar ("Basitleştirilmiş").
🗣️ "Neyi makaleyle birebir yaptığımı, neyi basitleştirdiğimi açıkça belirttim. Veri, değişkenler, küme sayıları ve değerlendirme birebir aynı. Makalede yazmayan iki ayar vardı: gürültü uzaklığı δ ve α-kesim değeri. δ için makalenin kullandığı R paketinin varsayılanını aldım; α için de 0,1 seçtim, bu da 9 grupta ortalama üyeliğe denk geliyor. On algoritma yerine en önemli altısını kullandım: makalenin en iyi üçü ve klasik karşılaştırma modelleri. Çıkardıklarım makalede de en kötü sıralardaydı."
> Neden ızgara araması yok derse: "Makale her bölme ve her grup için ayrı arama yapıyor, çok uzun sürüyor. Onun yerine makalenin Tablo 5'te verdiği ortalama ayarları kullandım."

### Slayt 15 — Veri ⏱️ 30 sn
🎯 Soldaki sayıları yukarıdan aşağı göster.
🗣️ "Ham veride 15.420 dosya var. Yaşı 0 yazan 320 hatalı kaydı attığımda ⭐ **makaledekiyle tam olarak aynı sayıya ulaştım: 15.100 dosya, 892 dolandırıcılık.** Yani aynı veri üzerinde çalıştığımı doğruladım. Makalenin seçtiği 42 değişkeni kullandım."

➡️ "Şimdi asıl kısma, karşılaştırmaya geçiyorum."

---

## BÖLÜM D — KARŞILAŞTIRMA (slayt 16–21, ~5 dk) ⭐ EN ÖNEMLİ BÖLÜM

### Slayt 16 — Karşılaştırma 1: Küme yapısı ⏱️ 50 sn
🎯 Sol grafik: mavi çizgi (makale) ve turuncu çizgi (ben), ikisinin de k = 4'te tepe yaptığı yer.
🗣️ "İlk karşılaştırma küme sayısı. Makale grup sayısını bulanık siluet ölçüsüyle seçmiş ve 4'ü bulmuş. Ben de aynı ölçüyü hesapladım: ⭐ **benim sonucumda da en iyi grup sayısı 4 çıktı.**"
🎯 Alttaki tablonun son satırı (standartlaştırılmış, ≈ 0).
🗣️ "Ama ilginç bir şey buldum: Verileri aynı ölçeğe getirince, yani standartlaştırınca, ölçü sıfıra düşüyor; yani veride gerçek bir grup yapısı yok. Makale bunu yazmıyor, ama sonuçları ancak ölçeklemeden yaparsam tutuyor."
🎯 Sağdaki grafik.
🗣️ "Ölçeklemeden yapınca grupları aslında iki değişken belirliyor: yaş ve muafiyet tutarı. Çünkü bu iki sayı diğerlerinden çok büyük."

### Slayt 17 — Karşılaştırma 2: Dolandırıcılık belirli gruplarda ⏱️ 40 sn
🎯 Üst grafikte en uzun çubukları göster.
🗣️ "Makale, dolandırıcılığın belirli gruplarda biriktiğini söylüyor. Ben de aynısını buldum: ⭐ **muafiyeti 500 dolar olan grupta oran %17,5, genel oran ise %5,9.**"
🎯 Alt sağ grafik (gürültü).
🗣️ "Ama bir fark var: Gürültü kümesi neredeyse boş. Dosyaların sadece %3–6'sının gürültü üyeliği sıfırdan farklı. Yani bu veride CBFCN pratikte gürültüsüz CBFC gibi çalışıyor."

### Slayt 18 — Karşılaştırma 3: Model sonuçları ⭐⭐ ⏱️ 1 dk 15 sn
🗣️ "Bu, sunumun en önemli tablosu."
🎯 Kalın yazılı CBFCN satırlarını ve yanlarındaki yeşil farkları göster.
🗣️ "Solda makalenin AUC'si, yanında benimki. Kalın satırlar CBFCN modelleri. ⭐ **CBFCN modellerinde fark çok küçük, ±0,01 içinde. Mesela CBFCN-XGB makalede 0,840, bende 0,838. Yani makalenin önerdiği yöntemi doğru kurdum.**"
🎯 RF satırını göster (+0,299).
🗣️ "Asıl fark normal modellerde. Mesela makaledeki Random Forest'ın AUC'si 0,518; bu yazı tura atmakla neredeyse aynı. Bende aynı model 0,816. XGBoost da makalede 0,822, bende 0,845."
🗣️ "⭐ **Yani makalede 'CBFCN daha iyi' görünmesinin önemli bir sebebi, karşılaştırılan normal modellerin zayıf ayarlanmış olması olabilir.**"

### Slayt 19 — Karşılaştırma 4: Sıralama tersine döndü ⏱️ 40 sn
🎯 Sağdaki ilk tablo: makale sütunu (1., 2., 3.) ile bizim sütun.
🗣️ "Bunun sonucu olarak yöntemlerin sıralaması tersine döndü. ⭐ **Makalede CBFCN birinci, normal ML üçüncü; bende normal ML birinci, CBFCN üçüncü.**"
🎯 Alttaki tablo (0,755 ve 0,830).
🗣️ "Aynı altı algoritmanın ortalamasına bakınca makalenin normal modelleri 0,755, benimkiler 0,830. Fark buradan geliyor."
🎯 Soldaki grafik: köşegenin üstündeki mavi noktalar.
🗣️ "Grafikte de görülüyor: yeşil noktalar, yani CBFCN, çizgiye çok yakın, yani makaleyle aynı. Mavi noktalar, yani normal modeller, çizginin üstünde; benim değerlerim daha yüksek."

### Slayt 20 — Ablasyon: neden fark çıkmadı? ⏱️ 50 sn
🗣️ "Bu sonucu görünce nedenini anlamak için bir ablasyon deneyi yaptım. Yani yöntemin parçalarını tek tek değiştirip etkisini ölçtüm."
🎯 Alttaki üç kutuyu soldan sağa göster.
🗣️ "Üç şey buldum:

1. Gürültü kümesini eklemek tek başına hiçbir şey değiştirmiyor; aynı grup sayısında CBFC ile CBFCN aynı sonucu veriyor.
2. Gürültü kümesini zorla büyütünce sonuç kötüleşiyor.
3. ⭐ **Asıl belirleyici olan α-kesim**, yani her grubun modeline ne kadar veri verildiği. Bu değer büyüyünce modeller az veriyle eğitiliyor ve sonuç düşüyor."

### Slayt 21 — Eşik seçimi ⏱️ 40 sn
🗣️ "Bir de makaledeki düşük yakalama oranının nedenini buldum."
🎯 Soldaki grafik: mavi noktalar (solda) ve turuncu noktalar (sağda).
🗣️ "Model her dosyaya bir olasılık veriyor. 'Dolandırıcılık' demek için 0,5 eşiği kullanırsak, mavi noktalar, modeller dolandırıcılıkların sadece %5'ini yakalıyor; makaledeki düşük oranlar da buna benziyor. Makalenin kendi önerdiği yöntemle eşik 0,1 civarına inince, turuncu noktalar, yakalama oranı %76'ya çıkıyor."
🗣️ "⭐ **Yani dengesiz veride eşiği doğru seçmek, yöntemi değiştirmekten çok daha önemli.**"

➡️ "Son bölümde derste gördüğümüz Mamdani kural sistemini nasıl eklediğimi göstereceğim."

---

## BÖLÜM E — MAMDANİ KURAL TABANI ve SONUÇ (slayt 22–25, ~4 dk)

### Slayt 22 — Mamdani kural tabanı ⭐ ⏱️ 1 dk 15 sn
🗣️ "Bu bölüm makalede yok, benim eklemem. Model bir olasılık veriyor ama hasar uzmanının ihtiyacı bir karar: bu dosyayı rutin mi işleyeyim, ek belge mi isteyeyim, uzmana mı göndereyim? Bunun için derste gördüğümüz **Mamdani bulanık çıkarımını** kullandım."
🎯 Üstteki dört kutu (akış).
🗣️ "Akış şöyle: hasar dosyası geliyor, CBFCN puan veriyor, Mamdani kuralları bu puanı karara çeviriyor."
🎯 Soldaki üyelik fonksiyonu grafikleri.
🗣️ "İki girdi var. Birincisi CBFCN skoru: düşük, orta, yüksek. İkincisi **küme riski**, yani dosyanın benzediği grupların geçmişteki dolandırıcılık oranı. Bunlar derste gördüğümüz üçgen ve yamuk üyelik fonksiyonlarıyla tanımlı."
🎯 Sağdaki 3×3 tablo.
🗣️ "⭐ **Kural tabanı 3'e 3, toplam 9 kural; dersteki çamaşır makinesi örneğindeki gibi bir kural tablosu.** Mesela K6: 'EĞER skor orta VE risk yüksek İSE uzman incelemesi'."
🗣️ "Bir not: İlk tasarımda ikinci girdi gürültü üyeliğiydi. Ama gürültü kümesi boş olduğu için o kurallar hiç çalışmıyordu; bunu ölçtüm ve küme riskine geçtim."

### Slayt 23 — Triyaj sonuçları ⏱️ 50 sn
🎯 Ortadaki tablo (ateşlenen dosya sayıları).
🗣️ "Bu tabloda her kuralın kaç dosyada çalıştığı var. ⭐ **Dokuz kuralın hepsi gerçekten çalışıyor.**"
🎯 Alttaki italik örnek cümle.
🗣️ "Bir dosya için adım adım: skor 0,128, 'orta' terimine 0,78 derecesinde ait. Risk 0,061, 'orta' terimine 0,98 derecesinde ait. K5 kuralı, ikisinin minimumu olan 0,78 derecesinde çalışıyor. Çıkış kümeleri kırpılıp maksimumla birleştiriliyor, alan merkezi 50,6 çıkıyor ve karar 'ek belge'."
🎯 Sağdaki tablo (uzman incelemesi %37).
🗣️ "⭐ **Uzmana gönderilen 73 dosyanın %37'si gerçekten dolandırıcılık; genel oranın 6 katı. Rutin gruptakilerin %98'i temiz.** Kararın gerekçesi kural olarak okunabildiği için uzmana açıklanabilir."

### Slayt 24 — Sonuç ⏱️ 40 sn
🎯 Tabloyu yukarıdan aşağı: yeşil satırlar, sonra kırmızılar.
🗣️ "Özetle: Veriyi, grup yapısını ve CBFCN sonuçlarını makaleyle uyumlu şekilde yeniden ürettim; yeşil satırlar bunlar. Ama makalenin 'CBFCN daha iyi' iddiası, iyi ayarlanmış normal modeller karşısında tutmadı; kırmızı satırlar bunlar."
🎯 Alttaki kalın cümle.
🗣️ "⭐ **Bence bulanık yaklaşımın asıl katkısı yorumlanabilirlik: hangi grubun riskli olduğunu kural olarak görebiliyoruz ve bunu triyaj kararına çevirebiliyoruz.**"

### Slayt 25 — Sınırlılıklar ⏱️ 20 sn
🗣️ "Sınırlılıklar: sadece bir veri setini kullandım, on yerine altı algoritma kullandım ve makalede verilmeyen iki parametreyi kendim seçtim. Gelecekte ikinci veri setiyle ve gerçek bir hasar inceleme sürecinde denenebilir."

➡️ "Şimdi kodu çalıştırıp göstermek istiyorum."

---

## BÖLÜM F — CANLI DEMO (slayt 26, ~4 dk): çıktının her satırı ne demek?

### Demo nedir, neden çalıştırıyoruz?
`demo.py` (Mac'te `bash demo.sh` aynı şeyi yapar) bütün yöntemi baştan sona **gerçekten çalıştırır** ve sonuçları ekrana yazar. Bunun amacı hocaya "slaytlardaki sayılar kafadan değil, kod bunları şu an üretiyor" demek.

### Nasıl başlatılır?

26. slayta gelince ⌘ + Tab ile Terminal'e geç ve yaz:
```bash
python src/demo.py
```
🗣️ Çalışırken (30–90 saniye sürer): "Bu dosya veriyi yüklüyor, modelleri eğitiyor, kural tabanını çıkarıyor ve Mamdani çıkarımını yapıyor. Hepsini canlı çalıştırıyorum."

Ekranda önce `eğitildi: LR … eğitildi: CBFCN-XGB` satırları akar; bunlar modellerin sırayla eğitildiğini gösterir, üzerinde durma. Sonra 5 bölüm gelir. **Bölüm 1'den başlayarak ekranı yukarı kaydır ve her bölümü göster.**

> ⚠️ **Önemli:** Demo **tek bir** eğitim/test bölmesi kullanır (seed = 0). Slaytlardaki sayılar ise **5 bölmenin ortalaması**. Bu yüzden demodaki sayılar slayttakilerden biraz farklı (ör. CBFCN-XGB demoda 0,830, slaytta 0,838). Hoca sorarsa: **"Demo tek bölme, slaytlar beş bölmenin ortalaması; o yüzden küçük fark var."**

---

### Bölüm 1 — VERİ
```
1) VERİ: makale Tablo 3 -> 15100 kayıt, 892 dolandırıcılık (%5,90)
Bizim veri : 15100 kayıt, 42 değişken, 892 dolandırıcılık (%5.91)
Eğitim/test: 12080 / 3020 (tabakalı %80/%20, seed=0)
```
| Satır | Ne demek |
|---|---|
| Başlık satırı | Makalenin Tablo 3'te yazdığı sayılar: 15.100 dosya, 892 dolandırıcılık. |
| `Bizim veri` | Benim kodumun yüklediği veri: **aynı sayılar**. 42 = makalenin seçtiği değişken sayısı. |
| `Eğitim/test` | 12.080 dosyayla model eğitiliyor, modelin hiç görmediği 3.020 dosyayla test ediliyor. **Tabakalı**: dolandırıcılık oranı (%5,9) iki parçada da aynı tutuluyor. **seed = 0**: rastgele bölme sabit, her çalıştırmada aynı sonuç. |

🗣️ "İlk bölüm verinin makaleyle birebir aynı olduğunu gösteriyor: 15.100 dosya, 892 dolandırıcılık. Verinin %80'iyle eğitip %20'siyle test ediyorum."

---

### Bölüm 2 — MODELLER (canlı karşılaştırma)
```
             AUC  AUC (makale)      H  H (makale)  Duyarlılık  Özgüllük  eşik
LR         0.801         0.776  0.283       0.237       0.899     0.621  0.06
CBFC-LR    0.808         0.804  0.285       0.280       0.927     0.594  0.04
CBFCN-LR   0.807         0.817  0.276       0.298       0.882     0.615  0.05
XGB        0.844         0.822  0.356       0.298       0.742     0.753  0.09
CBFC-XGB   0.829         0.838  0.317       0.338       0.685     0.777  0.10
CBFCN-XGB  0.830         0.840  0.317       0.347       0.596     0.828  0.11
```
**Satırlar (modeller):** İki temel model var, lojistik regresyon (LR) ve XGBoost (XGB). Her biri üç şekilde:

- `LR` / `XGB`: modelin tek başına hali (bulanık hiçbir şey yok)
- `CBFC-…`: bulanık kümeleme + her grup için ayrı model (gürültü kümesi yok)
- `CBFCN-…`: aynısı, ama gürültü kümeli (**makalenin yöntemi**)

**Sütunlar:**
| Sütun | Ne demek |
|---|---|
| `AUC` | **Benim** sonucum: model dolandırıcı dosyaya normal dosyadan daha yüksek puan veriyor mu (0,5 rastgele, 1 mükemmel). |
| `AUC (makale)` | **Makalenin** aynı model için raporladığı değer. Yan yana koydum ki doğrudan karşılaştırılsın. |
| `H` / `H (makale)` | H-measure; aynı karşılaştırma, başka bir ölçüyle. |
| `Duyarlılık` | Gerçek dolandırıcılıkların yüzde kaçını yakaladık (0,742 = %74). |
| `Özgüllük` | Normal dosyaların yüzde kaçına doğru "normal" dedik. |
| `eşik` | Modelin seçtiği karar eşiği: olasılık bunun üstündeyse "dolandırıcılık". ≈ 0,1 civarında. |

🗣️ "Bu tablo canlı karşılaştırma. Solda benim AUC, yanında makalenin. CBFCN-XGB bende 0,830, makalede 0,840; yakın. Ama normal XGB bende 0,844, makalede 0,822; yani benim normal modelim daha güçlü. Slayt 18'de gösterdiğim farkın aynısı. Son sütunda modelin seçtiği eşik var, 0,1 civarında."

---

### Bölüm 3 — CBFCN'nin KURAL TABANI
```
Kural sayısı: 9 (8 gerçek küme + 1 gürültü kümesi),  δ = 67.44
Kural k: EĞER dosya K_k'ya μ_k derecesinde aitse O HALDE P = f_k(x, μ_k);  çıkış = Σ μ_k P_k / Σ μ_k

  Kural   EĞER (öncül)                                          Ağırlık  Dolandırıcılık %  Alt örneklem   α
     K1   Yaş orta yaşlı (≈48) VE Muafiyet standart (≈400 $)       1999        5.4             3915       0.1
     K2   Yaş orta yaşlı (≈42) VE Muafiyet yüksek (≈500 $)          203       17.5            12080       0.0
     ...
Gürültü   dosya hiçbir tipik gruba benzemiyorsa                       41        7.3            12080       0.0

Gürültü üyeliği > 0,01 olan dosya oranı: %3.3  (gürültü kümesi neredeyse boş)
```
| Satır / sütun | Ne demek |
|---|---|
| `Kural sayısı: 9` | 8 grup + 1 gürültü grubu = 9 kural. |
| `δ = 67.44` | Gürültü kümesinin her dosyaya olan sabit uzaklığı. Bir dosya bütün grup merkezlerine 67'den uzaksa gürültü sayılır. |
| `Kural k: EĞER … O HALDE …` | Her grubun bir bulanık kural olduğunu gösteren genel kalıp; çıkış üyeliklerle ağırlıklı ortalama. |
| `EĞER (öncül)` | Grubun tipik dosyasının özeti, yani grup merkezi. K2 = "yaş 42 civarı, muafiyet 500 $". |
| `Ağırlık (≈dosya)` | Gruba ait üyeliklerin toplamı, yani gruba yaklaşık kaç dosya düştüğü. (Derste gördüğümüz **bulanık kümenin kardinalitesi**: \|A\| = Σ μ.) |
| `Dolandırıcılık %` | O grupta dolandırıcılık oranı. Genel oran %5,9; **K2'de %17,5**, yani en riskli grup. |
| `Alt örneklem` | O kuralın modelini eğitmek için kullanılan dosya sayısı (α-kesimden geçenler). |
| `α` | 0,1 = "gruba en az 0,1 derecede ait olanlar alındı". **0,0** = grup küçük olduğu için makaledeki kural gereği tüm veri kullanıldı (bu yüzden alt örneklem 12.080). |
| Son satır | Dosyaların sadece %3,3'ünün gürültü üyeliği kayda değer, yani gürültü kümesi neredeyse boş. |

🗣️ "Bu bölüm CBFCN'nin kural tabanı. Her grup bir kural: 'EĞER dosya bu gruba benziyorsa O HALDE bu grubun modeli karar verir.' Öncül sütunu grubun tipik dosyası; mesela K2, yaşı 42 civarında ve muafiyeti 500 dolar olanlar. Bu grupta dolandırıcılık %17,5, genel oranın üç katı. Ağırlık sütunu, derste gördüğümüz bulanık kardinalite; gruba yaklaşık kaç dosyanın düştüğü. Gürültü kuralının ağırlığı sadece 41; yani gürültü kümesi neredeyse boş."

---

### Bölüm 4 — EŞİTLİK 13'ÜN DOĞRULANMASI
```
Elle  Σ P_k·μ_k / Σ μ_k : [0.0159 0.0736 0.0019]
predict_proba         : [0.0159 0.0736 0.0019]
```
| Satır | Ne demek |
|---|---|
| `Elle …` | Test setindeki ilk 3 dosya için, makaledeki Eşitlik 13'ü (her kuralın olasılığı × üyelik, toplam / üyelik toplamı) **ayrıca, elle** hesapladım. |
| `predict_proba` | Aynı 3 dosya için modelin kendi çıktısı. |
| Sayılar | 0,0159 = ilk dosyanın dolandırıcılık olasılığı %1,6; ikincisi %7,4; üçüncüsü %0,2. |

🗣️ "Bu bölüm formülü doğru uyguladığımı gösteriyor. Makaledeki Eşitlik 13'ü elle hesapladım, modelin çıktısıyla birebir aynı: 0,0159, 0,0736, 0,0019. Yani model, kuralların sonuçlarını üyeliklerle ağırlıklı ortalayarak karar veriyor."

---

### Bölüm 5 — MAMDANİ (kural tablosu + adım adım çıkarım)
**a) Kural tablosu**
```
                       risk düşük             risk orta           risk yüksek
skor düşük              K1: rutin             K2: rutin          K3: ek_belge
skor orta            K4: ek_belge          K5: ek_belge  K6: uzman_incelemesi
skor yüksek  K7: uzman_incelemesi  K8: uzman_incelemesi  K9: uzman_incelemesi
```
Satırlar birinci girdi (**CBFCN skoru**), sütunlar ikinci girdi (**küme riski**: dosyanın benzediği grupların geçmiş dolandırıcılık oranı). Her hücre bir kural. Örnek K6: "EĞER skor orta VE risk yüksek İSE uzman incelemesi".

🗣️ "Bu, derste gördüğümüz çamaşır makinesi örneğindeki gibi bir kural tablosu: iki girdinin üçer terimi var, 3'e 3, 9 kural."

**b) Bir dosya için adım adım**
```
Örnek dosya #1029: skor = 0.128, küme riski = 0.061, gerçek etiket = 0
  1) Bulanıklaştırma  skor: {'düşük': 0.0, 'orta': 0.78, 'yüksek': 0.0}  risk: {'düşük': 0.0, 'orta': 0.98, 'yüksek': 0.02}
  2) Ateşlenen kurallar (VE = min): K5=0.78, K6=0.02
  3) Kırpma (min) + birleşim (max) + alan merkezi (COA) -> öncelik = 50.6 -> ek_belge
```
| Satır | Ne demek |
|---|---|
| `Örnek dosya` | Test setinden bir dosya: CBFCN skoru 0,128, küme riski 0,061. `gerçek etiket = 0` → bu dosya aslında normal. |
| `1) Bulanıklaştırma` | Sayıları dilsel terimlere çevirme. Skor 0,128 → "orta" terimine **0,78** üyelik. Risk 0,061 → "orta" **0,98**, "yüksek" **0,02**. |
| `2) Ateşlenen kurallar` | Hangi kural ne kadar çalıştı. K5 (skor orta VE risk orta) = min(0,78; 0,98) = **0,78**. K6 (skor orta VE risk yüksek) = min(0,78; 0,02) = **0,02**. Diğerleri 0. "VE" için minimum alınıyor (T-normu). |
| `3) …COA` | Her kuralın çıkış kümesi ateşleme derecesinde kırpılıyor, hepsi maksimumla birleştiriliyor, şeklin ağırlık merkezi (alan merkezi) alınıyor: **50,6** → bu puan "ek belge" terimine düşüyor. |

🗣️ "Bir dosya üzerinde adım adım: Skor 0,128; bu 'orta' terimine 0,78 derecede ait. Risk 0,061; 'orta'ya 0,98 derecede ait. K5 kuralı ikisinin minimumu olan 0,78 derecesinde çalışıyor; K6 da çok az, 0,02. Çıkış kümeleri kırpılıp maksimumla birleştiriliyor, alan merkezi 50,6 çıkıyor ve karar 'ek belge'. Derste gördüğümüz Mamdani'nin birebir aynısı."

**c) Kuralların çalışması ve sonuç**
```
Her kuralın ateşlendiği test dosyası sayısı: K1=2411, K2=1971, K3=105, K4=1164, K5=978, K6=55, K7=135, K8=127, K9=8
                  dosya sayısı  gerçek dolandırıcılık oranı
ek_belge                   819                        0.126
rutin                     2128                        0.023
uzman_incelemesi            73                        0.370
```
| Satır | Ne demek |
|---|---|
| `Her kuralın ateşlendiği…` | 3.020 test dosyasının kaçında her kural sıfırdan büyük derecede çalıştı. **Hepsi en az 8 dosyada çalışıyor**, yani hiçbir kural boşta değil. (Bir dosyada birden fazla kural çalışabildiği için toplamları 3.020'den fazla.) |
| Alt tablo | Mamdani'nin verdiği karara göre gruplar. "uzman_incelemesi" denen **73** dosyanın **%37'si** gerçekten dolandırıcılık (genel oranın ≈ 6 katı); "rutin" denen 2.128 dosyada oran sadece **%2,3**. |

🗣️ "Son kısımda dokuz kuralın hepsinin gerçekten çalıştığı görülüyor. Sonuç olarak Mamdani'nin 'uzman incelemesi' dediği 73 dosyanın %37'si gerçekten dolandırıcılık, rutin dediklerinde ise sadece %2. Yani kurallar riskli dosyaları ayırabiliyor."

> Demo çalışmazsa: "Hocam sonuçların hepsi slaytlarda da var" de, slayt 10, 18 ve 23'e dön. Panik yok.

---

## BÖLÜM G — KODU GÖSTERME (~3 dk, ya da hoca sorduğunda)

**Sunumdan önce** VS Code'da `Bulan-kSistemler` klasörünü aç ve soldaki `src` klasöründen şu 3 dosyaya tıklayıp sekme olarak açık bırak: `fuzzy_clustering.py`, `cbfcn.py`, `mamdani_triage.py`. Başka bir dosya sorulursa yine `src` klasöründe, tek tıkla açılır.

VS Code'a geç (⌘ + Tab). Açılan sekmelerden dosyaya tıkla. **Satıra gitmek için ⌃ + G**, satır numarasını yaz, Enter.

**Burada kodun içini gösteriyorsun.** Her birinde 1–2 cümle söylemen yeterli:

### 1) `fuzzy_clustering.py` (bulanık kümeleme)
| Satır | Söyle |
|---|---|
| **32** | "Üyelik formülü, makaledeki Eşitlik 8. Bir merkeze ne kadar yakınsa üyelik o kadar büyük; satır toplamı 1'e bölünerek toplam 1 yapılıyor." |
| **81** | "Algoritmanın döngüsü: merkezleri güncelle, üyelikleri güncelle, değişim bitince dur." |
| **147** | "⭐ Gürültü kümesi bu tek satır: her dosyaya sabit δ uzaklıkta bir sütun ekliyorum, formül aynı kalıyor." |

### 2) `cbfcn.py` (makalenin yöntemi)
| Satır | Söyle |
|---|---|
| **102** | "Makaledeki 7 adım bu fonksiyonda; yorumlarda 'Adım 1, Adım 2…' yazıyor." |
| **109** | "Adım 1: dosyalar ve dolandırıcılık bilgisi birlikte kümeleniyor." |
| **128** | "Adım 3: α-kesim; her gruba yeterince ait dosyalar seçiliyor." |
| **133** | "Adım 4: her grup için ayrı model eğitiliyor." |
| **153** | "⭐ Eşitlik 13: modellerin çıktıları üyeliklerle ağırlıklı ortalanıyor." |

### 3) `mamdani_triage.py` (kural tabanı)
| Satır | Söyle |
|---|---|
| **44** | "Dilsel terimler: düşük, orta, yüksek; üçgen ve yamuk üyelik fonksiyonları." |
| **62** | "⭐ Kural tabanı: 9 kural, EĞER skor … VE risk … İSE karar." |
| **98** | "VE işlemi için minimum (T-normu)." |
| **100–101** | "Kırpma ve kuralları birleştirmek için maksimum (S-normu)." |
| **105** | "Alan merkezi (COA) ile berraklaştırma." |

Sonra sunuma dön, **29. slayt (Teşekkürler)**: "Teşekkür ederim hocam, sorularınızı bekliyorum."

---

## BÖLÜM H — SORULAR (sakin ol, ilgili satırı aç)

| Hoca sorarsa | Ne yap / ne söyle |
|---|---|
| "Kural tabanın nerede?" | `mamdani_triage.py` satır 62'yi aç: "9 kural burada. Bir de CBFCN'de her grup bir kural; slayt 10'da tablosu var." |
| "Bu kurallar çalışıyor mu?" | "Evet, demonun 5. bölümünde her kuralın kaç dosyada çalıştığı yazıyor; en azı 8 dosya." |
| "Üyelik nasıl hesaplanıyor?" | `fuzzy_clustering.py` satır 32. |
| "Gürültü kümesi kodda nerede?" | `fuzzy_clustering.py` satır 147. |
| "CBFC ile CBFCN'nin farkı kodda ne?" | "Sadece `noise=True` parametresi; bu, gürültü sütununu ekleyen sınıfı seçiyor." (`cbfcn.py` satır 113) |
| "Makaleyle neden aynı çıkmadı?" | "CBFCN aynı çıktı, ±0,01. Fark normal modellerde; benimkiler daha iyi ayarlı. Slayt 18." |
| "m neden 2?" | "Makale öyle almış; m büyüdükçe üyelikler birbirine yaklaşıyor, 1'e yaklaşınca klasik k-means'e dönüşüyor." |
| "δ'yı nasıl seçtin?" | "Makalede yok; R'daki fclust paketinin varsayılanını kullandım: gruplara olan ortalama uzaklık." |
| "Neden min ve max?" | "Derste gördüğümüz standart Mamdani: VE için min, birleşim için max, sonra alan merkezi." |
| "Hangi grup riskli?" | "Muafiyeti 500 dolar olanlar, %17,5." |
| "Yapay zekâ kullandın mı?" | "Evet hocam, raporda beyan ettim. Kodu kendim çalıştırdım, sonuçları kontrol ettim." |

**Bilmediğin bir şey sorarsa:** "Hocam bunu tam olarak kontrol etmedim, ama kodda şuraya bakarak söyleyebilirim…" deyip ilgili dosyayı aç. Uydurmaktan iyidir.

---

## Bu akşam kendine 1 prova yap

1. Sunumu baştan sona **sesli** bir kere anlat. Süre tut (~15 dk hedef).
2. Terminalde `python src/demo.py` çalıştır, 5 bölümü sırayla göster.
3. VS Code'da ⌃ + G ile 32, 147, 153, 62 satırlarına git.
4. `python src/kural_goster.py nerede` ve `python src/kural_goster.py 8` çalıştır, çıktıları bölüm 5.2 ve 5.4'teki tablolarla karşılaştır.

Bunu bir kere yaparsan yarın teklemezsin. 💪
