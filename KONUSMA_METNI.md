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
8. **Ekstra:** Sigorta Tahkim'de çalıştığım için, sonucu "bu dosyayı uzmana gönder / rutin işle" kararına çeviren bir **bulanık kural sistemi (Mamdani)** ekledim. Dersteki çamaşır makinesi örneği gibi.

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
| **Bulanık mantık olmadan aynı şeyi yapamaz mıydın?** | Tahmin kısmını yapabilirdim (normal XGBoost da iyi). Ama "bu dosya %70 bu gruba benziyor" ve "skor orta VE risk yüksek → uzman" gibi insanın okuyabileceği gerekçeler bulanık yapıdan geliyor. Tahkimde hakem ve bilirkişiye kararın gerekçesini açıklamak gerektiği için bu önemli. |

---

## BÖLÜM A — GİRİŞ (slayt 1–5, ~3 dk)

### Slayt 1 — Kapak ⏱️ 20 sn
🗣️ "Merhaba hocam. Benim konum sigorta dolandırıcılığının tespitinde gürültü kümeli bulanık sınıflandırma. 2024'te Applied Soft Computing dergisinde yayımlanmış bir makaleyi inceledim, yöntemini Python'da sıfırdan yeniden yazdım ve sonuçlarımı makalenin sonuçlarıyla karşılaştırdım. Sonda da yöntemi çalıştığım Sigorta Tahkim Komisyonu'ndaki hasar süreçlerine nasıl uygulayabileceğimizi göstereceğim."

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

➡️ "Son bölümde bunu tahkim sürecine nasıl uyguladığımı göstereceğim."

---

## BÖLÜM E — TAHKİM UYARLAMASI ve SONUÇ (slayt 22–25, ~4 dk)

### Slayt 22 — Mamdani kural tabanı ⭐ ⏱️ 1 dk 15 sn
🗣️ "Bu bölüm makalede yok, benim eklemem. Sigorta Tahkim Komisyonu'nda çalışıyorum. Model bir olasılık veriyor ama uzmanın ihtiyacı bir karar: bu dosyayı rutin mi işleyeyim, ek belge mi isteyeyim, uzmana mı göndereyim? Bunun için derste gördüğümüz **Mamdani bulanık çıkarımını** kullandım."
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
🗣️ "⭐ **Uzmana gönderilen 73 dosyanın %37'si gerçekten dolandırıcılık; genel oranın 6 katı. Rutin gruptakilerin %98'i temiz.** Kararın gerekçesi kural olarak okunabildiği için tahkimde hakem ve bilirkişiye açıklanabilir."

### Slayt 24 — Sonuç ⏱️ 40 sn
🎯 Tabloyu yukarıdan aşağı: yeşil satırlar, sonra kırmızılar.
🗣️ "Özetle: Veriyi, grup yapısını ve CBFCN sonuçlarını makaleyle uyumlu şekilde yeniden ürettim; yeşil satırlar bunlar. Ama makalenin 'CBFCN daha iyi' iddiası, iyi ayarlanmış normal modeller karşısında tutmadı; kırmızı satırlar bunlar."
🎯 Alttaki kalın cümle.
🗣️ "⭐ **Bence bulanık yaklaşımın asıl katkısı yorumlanabilirlik: hangi grubun riskli olduğunu kural olarak görebiliyoruz ve bunu triyaj kararına çevirebiliyoruz.**"

### Slayt 25 — Sınırlılıklar ⏱️ 20 sn
🗣️ "Sınırlılıklar: sadece bir veri setini kullandım, on yerine altı algoritma kullandım ve makalede verilmeyen iki parametreyi kendim seçtim. Gelecekte ikinci veri setiyle ve gerçek tahkim dosyalarıyla denenebilir."

➡️ "Şimdi kodu çalıştırıp göstermek istiyorum."

---

## BÖLÜM F — CANLI DEMO (slayt 26, ~3 dk)

### Slayt 26'da dur → Terminal'e geç
(⌘ + Tab ile Terminal penceresine geç.)

**Yazacağın tek komut:**
```bash
python src/demo.py
```
*(Ya da `bash demo.sh`; ikisi de aynı işi yapar.)*

🗣️ çalışırken: "Bu dosya bütün yöntemi otuz saniyede baştan çalıştırıyor."

Çıktı ekranda 5 bölüm halinde gelecek. **Evet, terminalde çıkan yazıları göstereceksin.** Her bölümde ekranı yukarı kaydırıp şunu söyle:

| Ekranda gördüğün başlık | Fare ile göster | Söyle |
|---|---|---|
| **1) VERİ** | "15100 kayıt … 892 dolandırıcılık" | "Veri makaleyle birebir aynı." |
| **2) MODELLER** | "AUC" ve "AUC (makale)" sütunları | "Bu tablo canlı karşılaştırma: solda benim AUC, yanında makalenin. CBFCN satırları makaleye çok yakın." |
| **3) KURAL TABANI** | K2 satırı (500 $, 17,5) | "Modelin 9 kuralı. K2 en riskli grup." |
| **4) EŞİTLİK 13** | İki satırdaki aynı sayılar | "Makaledeki Eşitlik 13'ü elle hesapladım; kodun çıktısıyla birebir aynı. Yani formülü doğru uyguladığımı gösteriyor." |
| **5) MAMDANİ** | Kural tablosu → "Örnek dosya" satırları → en alttaki tablo | "Kural tablosu bu. Bu dosya için önce bulanıklaştırma, sonra hangi kuralın kaç derecede çalıştığı: K5 = 0,78. Sonra COA ve karar. En altta da uzman grubunda %37." |

> Demo çalışmazsa: "Hocam sonuçlar slaytlarda da var" de ve slayt 18 ile 23'e dön. Panik yok.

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

Bunu bir kere yaparsan yarın teklemezsin. 💪
