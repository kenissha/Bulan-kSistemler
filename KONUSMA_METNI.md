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
🗣️ "Makale Koç, Başer ve Selçuk-Kestel'in, 2024. ODTÜ ve Ankara Üniversitesi'nden. Aynı yazarlar daha önce kredi riski için CBFC diye bir yöntem önermişler. Bu makalede o yöntemin kümeleme adımına gürültü kümesi ekliyorlar, adı da CBFCN oluyor. İki veri seti, on algoritma, altı ölçüt kullanmışlar. ⭐ **İddiaları: CBFCN altı ölçütün beşinde en iyi.**"

### Slayt 7 — FKM (bulanık k-ortalamalar) ⏱️ 50 sn
🎯 Soldaki formülleri göster ama formülleri tek tek okuma.
🗣️ "Yöntemin temeli bulanık k-ortalamalar. Basitçe şöyle çalışıyor:"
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
🗣️ "Kodu Python'da yazdım. Ana akış şöyle: veri hazırlama, bulanık kümeleme, CBFCN algoritması ve ölçütler. ⭐ **Bulanık kümeleme için hazır kütüphane kullanmadım; formülleri doğrudan numpy ile yazdım.**"
🎯 Alttaki kutular.
🗣️ "Bunun dışında ana deney, ablasyon deneyi, Mamdani kural sistemi ve sınıfta çalıştıracağım bir demo dosyası var."

### Slayt 14 — Makaleye sadakat ⏱️ 40 sn
🎯 Yeşil yazılar ("Birebir"), sonra turuncu yazılar ("Basitleştirilmiş").
🗣️ "Neyi makaleyle birebir yaptığımı, neyi basitleştirdiğimi açıkça belirttim. Veri, değişkenler, küme sayıları ve değerlendirme birebir aynı. Makalede yazmayan iki ayar vardı: gürültü uzaklığı δ ve α-kesim değeri. Bunlar için makul seçimler yaptım. On algoritma yerine en önemli altısını kullandım."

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
