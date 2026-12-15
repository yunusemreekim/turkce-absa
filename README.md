# Türkçe Müşteri Yorumlarında Çok Boyutlu Duygu Analizi

BIL485 Derin Öğrenme dönem projesi · İstanbul Medeniyet Üniversitesi, Bilgisayar Mühendisliği · Aralık 2026

**Ekip:** Yunus Emre Ekim · Yusuf Karali · Burak Eren Can

**Belgeler:** [Teknik rapor](rapor/rapor.pdf) · [Sunum](sunum/sunum.pdf)

Bir müşteri yorumu çoğu zaman tek bir duygu taşımaz: *"Ürün gerçekten çok kaliteli ama kargo tam 10 günde geldi, paketleme de berbattı."* Bu projede yorumun her boyutu (ürün, kargo, fiyat, paketleme...) için ayrı duygu tahmin eden bir sistem geliştirdik (aspect-based sentiment analysis, ABSA).

**Görev:** `(yorum, boyut)` → `negatif · nötr · pozitif · yok`

"Yok" sınıfı, yorumun o boyuttan hiç bahsetmediği durumdur. Böylece tek model hem boyutun geçip geçmediğini hem de duygusunu belirler.

## Sonuçlar

Test seti: 9.148 (yorum, boyut) çifti.

| Model | Doğruluk (4 sınıf) | Macro-F1 (4 sınıf) | Doğruluk (3 sınıf) | Macro-F1 (3 sınıf) | Nötr recall | Zor set |
|---|---|---|---|---|---|---|
| BiLSTM-Attention (kelime) | 0,651 | 0,549 | 0,621 | 0,537 | 0,199 | 10 / 22 |
| BiLSTM-Attention (subword) | 0,648 | 0,548 | 0,599 | 0,529 | 0,245 | – |
| **BERTurk (ana model)** | **0,887** | 0,748 | **0,846** | 0,686 | 0,195 | **15 / 22** |
| BERTurk + focal loss | 0,885 | **0,773** | 0,845 | **0,722** | **0,332** | – |

- *3 sınıf:* "yok" örnekleri çıkarılmış, yalnızca veri setindeki gerçek aspect'ler.
- *Zor set:* örtük olumsuzluk içeren 22 örnek (`results/challenge_set.csv`); yalnızca baseline ve ana model için raporlanmıştır. Depodaki notebook çıktısında görünen `zor_set_acc` sütunu, setin önceki 24 örneklik sürümüyle hesaplanmıştır; güncel değerler bu tablodadır.

**Öne çıkan bulgular**

- Önceden eğitilmiş Transformer, sıfırdan eğitilen BiLSTM + Attention'dan yaklaşık 24 puan daha doğru. Fark en çok "ama/fakat" içeren cümlelerde: 0,49'a karşı 0,81.
- Baseline'a subword tokenizer vermek sonucu iyileştirmedi (test kelimelerinin %16,3'ü kelime sözlüğünde olmamasına rağmen). Fark tokenizasyondan değil, ön eğitimden geliyor.
- En zayıf sınıf nötr (train'de %3,2). Focal loss, doğruluğu değiştirmeden nötr recall'u 0,19'dan 0,33'e çıkardı.
- Model yanlışlarında bile fazla emindi. Temperature scaling (T = 1,54) kalibrasyon hatasını (ECE) 0,070'ten 0,030'a indirdi.
- Açık bir olumsuz kelime içermeyen yorumlarda ("Kargo tam üç haftada elime ulaştı.") modeller zorlanıyor: ana model 22 zor örneğin 15'ini doğru biliyor.

| Zorluk türüne göre doğruluk | Güvenilirlik diyagramı |
|---|---|
| ![Zorluk türüne göre doğruluk](figs/flag_analysis.png) | ![Güvenilirlik diyagramı](figs/reliability.png) |

## Veri seti

[`ytu-ce-cosmos/absa-tr`](https://huggingface.co/datasets/ytu-ce-cosmos/absa-tr) (CC-BY-SA-4.0): e-ticaret, takviye ve film alanlarından 16.031 cümle, 24.439 aspect etiketi. Resmî train / validation / test ayrımı korunmuştur.

Ön işleme:

1. Her cümle `(cümle, aspect)` çiftlerine açılır.
2. Türkçe'ye uygun küçük harf dönüşümü yapılır (İ→i, I→ı).
3. Her cümleye, aynı alanın sık aspect'lerinden cümlede geçmeyen biri "yok" etiketiyle eklenir.

Sonuç: 27.959 / 1.906 / 9.148 örnek (train / validation / test).

![Keşifsel veri analizi](figs/eda.png)

## Modeller

**BiLSTM + Aspect-Attention (baseline).** Embedding (200) → BiLSTM (2 × 128) → aspect'e koşullu attention → MLP → 4 sınıf. Sıfırdan eğitilir, 2,35 M parametre. Attention ağırlıkları demoda ısı haritası olarak gösterilir.

**BERTurk (ana model).** `dbmdz/bert-base-turkish-cased`, girdi `[CLS] yorum [SEP] aspect [SEP]`, [CLS] üzerinde 4 sınıflı doğrusal katman. AdamW (lr 2e-5), %10 warmup, 3 epoch, fp16.

İki modelde de sınıf ağırlıklı çapraz entropi kullanılır ve en iyi validation macro-F1'e sahip epoch seçilir.

## Çalıştırma

**Eğitim ve değerlendirme (Google Colab):**

1. `notebooks/Turkce_ABSA_Proje.ipynb` dosyasını Colab'da açın.
2. Çalışma zamanı → Çalışma zamanı türünü değiştir → **T4 GPU**.
3. Çalışma zamanı → Tümünü çalıştır. T4'te yaklaşık 25–30 dakika sürer.
4. İkinci hücrenin çıktısında `Cihaz: cuda` yazdığını doğrulayın. `cpu` yazıyorsa eğitim saatler sürer.

Notebook sırasıyla veri hazırlığı, keşifsel analiz, iki modelin eğitimi, karşılaştırma ve hata analizi, kalibrasyon, zor örnek seti, iki ablasyon ve Gradio demosunu çalıştırır. Sonda modelleri Google Drive'a (`MyDrive/absa_demo`) kaydeder.

**Yalnızca demo:** Modeller Drive'a kaydedildikten sonra `notebooks/ABSA_Demo.ipynb` eğitim yapmadan arayüzü açar.

**Yerel çalıştırma:** `pip install -r requirements.txt`. Notebook'taki Drive ve dosya indirme hücreleri Colab'a özeldir, yerelde atlanmalıdır.

Seed 42 ile sabitlenmiştir. Depodaki notebook, tablodaki sonuçları üreten çalıştırmanın çıktılarını içerir.

## Depo yapısı

```
notebooks/
  Turkce_ABSA_Proje.ipynb   eğitim, değerlendirme ve ek deneyler (çıktılarıyla)
  ABSA_Demo.ipynb           kayıtlı modellerle Gradio demosu
figs/                       grafikler (EDA, loss/F1 eğrileri, karışıklık matrisleri, ...)
results/                    sonuç tabloları ve zor örnek seti (CSV)
rapor/                      teknik rapor (PDF)
sunum/                      sunum dosyası (PDF)
requirements.txt
```

Model ağırlıkları boyutları nedeniyle depoda yoktur (BERTurk yaklaşık 440 MB); notebook yeniden üretir.

## Sınırlılıklar

- Veri setinin etiketleri büyük dil modelleri tarafından üretilmiştir (train tek model, validation ve test üç modelin uzlaşısı).
- Nötr sınıfı çok az örnek içerir ve focal loss sonrasında da en zayıf sınıftır.
- "Yok" örnekleri, aspect kelimesi cümlede geçmeyecek şekilde üretildiği için görece kolaydır; bu yüzden 3 sınıflı skorlar da raporlanmıştır.
- Eğitim verisi kısa, çoğu tek cümlelik yorumlardan oluşur. Çok cümleli uzun yorumlarda ve örtük olumsuzlukta hata oranı yükselir.
- Zor örnek seti küçüktür (22 örnek); modeller arasındaki bir iki örneklik farklar anlamlı sayılmamalıdır.

## Kaynaklar

- Veri seti: ytu-ce-cosmos/absa-tr, Hugging Face.
- BERTurk: dbmdz/bert-base-turkish-cased.
- Devlin vd. (2019), *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.*
- Lin vd. (2017), *Focal Loss for Dense Object Detection.*
- Guo vd. (2017), *On Calibration of Modern Neural Networks.*
- Pontiki vd. (2016), *SemEval-2016 Task 5: Aspect Based Sentiment Analysis.*
- Mutlu ve Özgür (2022), *A Dataset and BERT-based Models for Targeted Sentiment Analysis on Turkish Texts.*
