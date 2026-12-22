# Sunum Rehberi: ne gönderilecek, nasıl sunulacak

Hocanın beklentisi: **(1) makaledeki çalışmayı ve sonuçlarını kendi sonuçlarınla karşılaştır, (2) sonra kodu açıp soru soracak; notu kod hakimiyeti belirliyor.** Ayrıca bulanık sistemlerde **kural tabanına** bakıyor. Bu rehber üçünü de karşılayacak şekilde hazırlandı.

---

## 1. Hocaya ne gönderilecek?

**Önerilen (e-posta ile):**

| Ek / bağlantı | Dosya | Neden |
|---|---|---|
| Rapor | `docs/RifatOzturk_Y255012072_Rapor.pdf` | Her bilgisayarda aynı açılır (35 sayfa) |
| Sunum | `docs/RifatOzturk_Y255012072_Sunum.pdf` | Yedek; asıl sunum .pptx ile yapılır |
| Kod | https://github.com/kenissha/Bulan-kSistemler | Kodun tamamı, README, notebook |
| (İsteğe bağlı) Paket | `RifatOzturk_Y255012072_BulanikSistemler.zip` | Hepsi tek dosyada (sunum, rapor, kod, makale) |

Örnek e-posta:

> Sayın Hocam,
> Bulanık Sistemler ve Uygulamaları dersi dönem projemi ekte sunuyorum. Koç, Başer ve Selçuk-Kestel (2024, Applied Soft Computing) makalesindeki CBFCN yöntemini Python ile yeniden uyguladım ve sonuçları makaleyle karşılaştırdım. Rapor ve sunum ektedir; kodun tamamına https://github.com/kenissha/Bulan-kSistemler adresinden ulaşabilirsiniz.
> Saygılarımla,
> Rıfat Öztürk – Y255012072

---

## 2. MacBook hazırlığı (sunumdan önceki akşam)

```bash
git clone https://github.com/kenissha/Bulan-kSistemler.git
cd Bulan-kSistemler
bash kurulum.sh          # bir kez; sonunda "Modüller tamam" yazmalı
bash demo.sh             # ~30 sn; hatasız bitmeli
```

Sunum günü açık olacak pencereler:
1. **PowerPoint**: `docs/RifatOzturk_Y255012072_Sunum.pptx` (Keynote'ta da açılır; sorun olursa PDF'i kullan)
2. **Terminal**: proje klasöründe, yazı boyutu büyük (⌘ +), `source .venv/bin/activate` yapılmış
3. **VS Code**: proje klasörü açık; şu sekmeler hazır:
   `src/fuzzy_clustering.py` · `src/cbfcn.py` · `src/mamdani_triage.py` · `src/kural_tabani.py` · `src/demo.py`
4. (Yedek) Tarayıcıda GitHub reposu

> İpucu: VS Code'da `⌘ + P` → dosya adı yaz → aç; `⌃ + G` → satır numarasına git. Hoca "şu satırı göster" derse bu ikisiyle saniyeler içinde gidersin.

---

## 3. Sunum akışı (~15 dk) ve konuşma notları

Her slaytta ne söyleneceği ayrıntılı olarak [KONUSMA_METNI.md](KONUSMA_METNI.md) dosyasında (yazdırılabilir hali: `docs/Konusma_Metni.pdf`). Sunum dosyasında bilerek konuşma notu yoktur.

| # | Slayt | Süre | Ne söylenecek (özet) |
|---|---|---|---|
| 1 | Kapak | 0:20 | Makale, ne yaptığım: yeniden ürettim + karşılaştırdım + Mamdani kural sistemi ekledim. Ağırlık karşılaştırmada. |
| 2 | Problem ve neden bulanık | 1:10 | Dolandırıcılık nadir (%5,9), doğruluk yanıltıcı (%94,1); klasik küme 0/1, bulanık μ ∈ [0,1]; gürültü kümesi. |
| 3 | Makale | 0:30 | Künye, ODTÜ/Ankara, iddia: CBFCN 6 metriğin 5'inde en iyi. |
| 4 | FKM | 0:50 | Amaç fonksiyonu, üyelik ve merkez güncelleme; m = 2. |
| 5 | FKMN | 0:50 | Gürültü kümesi: her noktaya sabit δ; oyuncak örnekte merkezler bozulmuyor. |
| 6 | CBFCN 7 adım | 1:00 | z = (x, y) ile kümeleme, x ile üyelik, α-kesim, küme başına model, Eş. 13, eşik. |
| 7 | **CBFCN kural tabanı** | 0:50 | **Her küme bir kural.** EĞER Yaş … VE Muafiyet … O HALDE f_k. K2 (500 $) %17,5. Sugeno tipi. |
| 8 | Makalenin bulguları | 0:50 | CBFCN-XGB 0,840; deney düzeni (33 model, 5 bölme); ama duyarlılık ≤ %20 (dikkat çek). |
| 9 | Uygulamamız | 1:00 | 15.100 / 892 **birebir**; neyi birebir, neyi basitleştirdim (δ, α makalede yok); numpy ile sıfırdan. |
| 10 | Karşılaştırma 1 | 0:50 | SIL.F: ham veride k = 4 tepe (makaleyle aynı); standartta ≈ 0 → makale ölçeklememiş. |
| 11 | Karşılaştırma 2 | 0:40 | Dolandırıcılık 500 $ kümesinde birikiyor (Şekil 2 ile uyumlu); gürültü kümesi boş. |
| 12 | **Karşılaştırma 3** | 1:15 | **Ana tablo.** CBFCN ±0,01 ile yeniden üretildi; fark geleneksel modellerde (RF 0,518 vs 0,816). |
| 13 | Karşılaştırma 4 | 0:40 | Sıralama tersine döndü: makale CBFCN > CBFC > ML, biz ML > CBFC > CBFCN. |
| 14 | Ablasyon | 0:50 | Gürültü kümesi tek başına etkisiz; belirleyici α-kesim. |
| 15 | Eşik | 0:40 | 0,5 eşiğinde %5, optimize eşikte %76 yakalama. |
| 16 | **Mamdani kural tabanı** | 1:15 | **3 × 3 = 9 kural tablosu**, girdiler, ÜF'ler; ilk tasarımda neden değiştirdik. |
| 17 | Triyaj sonuçları | 0:50 | 9 kuralın hepsi ateşleniyor; uzman grubunda %37 (6 kat); adım adım örnek. |
| 18 | Sonuç | 1:00 | Makale iddiası vs bulgumuz tablosu; sınırlılıklar ve gelecek çalışmalar. |
| 19 | Canlı demo | — | Buradan koda geç (aşağıdaki bölüm 4). |
| 20 | Kaynakça | 0:05 | "Kaynakçada 26 kaynak var" deyip geç. |
| 21 | Teşekkürler | — | Sorular. |

**Zaman sıkışırsa** atlanabilecekler: 5, 11, 13, 25 (bir cümleyle geç).

---

## 4. Kod gösterimi (~5 dk) — sırayla

1. **Terminal → `python src/demo.py`** (çalışırken konuşmaya devam et; ~30 sn)
   - 1. bölüm: "veri makaleyle aynı: 15.100 / 892"
   - 2. bölüm: "LR ve XGB için üç yöntem, yanında makale değerleri"
   - 3. bölüm: "**CBFCN'nin kural tabanı**: 9 kural, öncül ve sonuçlarıyla"
   - 4. bölüm: "Eşitlik 13'ü elle hesapladım, `predict_proba` ile aynı"
   - 5. bölüm: "**Mamdani kural tablosu**, bir dosya için adım adım: bulanıklaştırma → hangi kural kaç derecede ateşlendi → COA"
2. **`src/fuzzy_clustering.py`**
   - satır 32–46: üyelik formülü (Eş. 8), satır 44'teki sayısal kararlılık hilesi
   - satır 81–93: FKM iterasyonu (merkez → üyelik → yakınsama)
   - **satır 145–148: gürültü kümesi = tek satır, δ² sütunu**
3. **`src/cbfcn.py`**
   - satır 102–140: `fit` = makaledeki 7 adım (yorumlarda "Adım 1, 2, 3…" yazıyor)
   - satır 109: `Z = [X | y]` (girdi-çıktı birlikte kümeleme)
   - satır 117: merkezlerin x kısmı (testte y yok)
   - satır 128–132: α-kesim ve n/c kuralı
   - **satır 153: Eş. 13**
4. **`src/mamdani_triage.py`**
   - satır 44–60: dilsel terimler (trimf / trapmf)
   - **satır 62–72: kural tabanı (9 kural)**
   - satır 92–108: min (VE) → kırpma → max → COA
5. (Sorulursa) `src/experiment.py:38` `make_variants`: aynı modelin ML / CBFC / CBFCN olarak karşılaştırılması.

---

## 5. Hocanın sorabileceği detaylı sorular (kısa cevaplar)

Ayrıntılı cevaplar ve satır numaraları: [KOD_REHBERI.md](KOD_REHBERI.md).

| Soru | Kısa cevap |
|---|---|
| Kural tabanın nerede? | İki tane: CBFCN'nin her kümesi bir Sugeno kuralı (`kural_tabani.py`); Mamdani triyajın 3 × 3 = 9 kuralı (`mamdani_triage.py:62`). |
| Kurallar ateşleniyor mu? | Evet, hepsi; demo sayıları basıyor (en az K9: 8 dosya). |
| Üyelik formülünü göster. | `fuzzy_clustering.py:32–46`; d² kullandığım için üs 1/(m−1). |
| Gürültü kümesi kodda nerede? | `fuzzy_clustering.py:147–148`: uzaklık matrisine δ² sütunu. |
| δ nasıl seçildi? | Makalede yok; fclust varsayılanı: ön FKM'deki ortalama örnek-merkez uzaklığı. |
| m neden 2? | Makale öyle; m → 1 keskin, büyüdükçe üyelikler 1/c'ye eşitlenir. |
| Test verisinde üyelik nasıl? | Merkezler sabit, sadece formül (`predict_membership` / `membership`). |
| y'yi neden kümelemeye kattın? | Makale öyle (Eş. 7–9); testte merkezlerin x kısmı kullanılır (`cbfcn.py:117`). |
| CBFC ile CBFCN'nin kod farkı? | Sadece `noise=True` → `FuzzyKMeansNoise` → δ² sütunu. |
| Makaleyle neden aynı çıkmadı? | CBFCN aynı çıktı (±0,01); fark bizim daha güçlü geleneksel modellerimizde. |
| Gürültü kümesi işe yaradı mı? | Bu veride boş kaldı; ablasyon: tek başına etkisiz. |
| Neden doğruluk değil AUC? | %94,1 doğruluk hiçbir şey yapmadan alınıyor. |
| H-measure nedir? | Maliyet dağılımlı ölçüt; makale Beta(2,2) dese de değerler R varsayılanıyla tutarlı. |
| Mamdani'de neden min/max? | Derste gördüğümüz standart: VE = min, birleşim = max, kırpma, COA. |
| Neden önce gürültü sonra küme riski? | Gürültü girdili kuralların ateşlenme oranı %0 çıktı; ölçüp değiştirdim. |
| Hangi küme riskli? | K2: muafiyet 500 $; ham veride bu grubun %17,9'u dolandırıcılık. |
| Hazır kütüphane kullandın mı? | Bulanık kümeleme ve Mamdani için hayır (numpy); sınıflandırıcılar için scikit-learn/XGBoost. |
| Yapay zekâ kullandın mı? | Evet, raporda beyan ettim (Ek D); kodu çalıştırıp sonuçları kontrol ettim. |

---

## 6. Ana mesaj nasıl söylenir?

> "Makalenin önerdiği CBFCN'yi aynı veri ve değişkenlerle yeniden ürettim; CBFCN sonuçları makaleyle ±0,01 içinde tutuyor. Ancak geleneksel modelleri iyi ayarladığımda makaledeki üstünlük tekrarlanmadı. Ablasyonla nedenini gösterdim: bu veride gürültü kümesi boş kalıyor ve asıl belirleyici α-kesim. Bulanık yaklaşımın en güçlü katkısı yorumlanabilir kurallar ve triyajda."

Bu bir başarısızlık değil; hocanın istediği **karşılaştırmanın kendisi**. Savunurken sakin ve kanıtla (tablo, demo, satır numarası) konuş.

---

## 7. Son kontrol listesi

- [ ] Mac'te `bash kurulum.sh` ve `bash demo.sh` hatasız çalıştı
- [ ] Sunum Mac'te açıldı, fontlar ve tablolar düzgün
- [ ] VS Code'da 5 dosya sekmede açık
- [ ] KOD_REHBERI.md bir kez baştan sona okundu
- [ ] Raporun Ek D (yapay zekâ beyanı) okundu ve onaylandı
- [ ] Hocaya e-posta: rapor PDF + sunum PDF + GitHub linki
