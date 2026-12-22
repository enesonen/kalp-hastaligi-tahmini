# Kalp Hastalığı Tahmini

Bir kişinin 13 ölçümüne (yaş, tansiyon, kolesterol, efor testi sonuçları vb.) bakarak kalp hastalığı olasılığını tahmin eden lojistik regresyon modeli. Yapay Zeka dersi dönem projesidir.

> Eğitim amaçlıdır, teşhis için kullanılamaz.

![Demo ekranı](ciktilar/demo_ekrani.png)

## Çalıştırma

Python 3.10 veya üstü gerekir.

```
pip install -r requirements.txt
python model_egit.py
python grafikler.py
streamlit run demo.py
```

Eğitilmiş model `ciktilar` klasöründe hazır geldiği için yalnızca demoyu görmek isteyenler ilk kurulumdan sonra doğrudan son komutu çalıştırabilir. Windows'ta `demo_baslat.bat` dosyasına çift tıklamak da yeterlidir.

## Sonuçlar

| Ölçüt | Değer |
|---|---|
| Test doğruluğu (60 kişi) | %86,7 |
| Duyarlılık (28 hastanın 23'ü) | %82,1 |
| Özgüllük (32 sağlıklının 29'u) | %90,6 |
| ROC-AUC | 0,95 |
| 10 katlı çapraz doğrulama | %83,2 (standart sapma 7,6 puan) |

Aynı bölmelerle SVM %80,8, yapay sinir ağı %77,5 doğruluk verdi. İkisi için de ayar araması yapılmadı.

Test grubu küçük olduğu için modelin başarısı değerlendirilirken çapraz doğrulama sonucunu esas almak daha doğrudur.

## Modelin kaçırdığı bir hasta

Test grubundaki 5 kaçan hastadan biri 59 yaşında bir kadın. Model %44 olasılık verdi, 0,5 eşiğinin altında kaldığı için sağlıklı dedi.

![Modelin kaçırdığı hasta](ciktilar/demo_kacan_hasta.png)

Eşik 0,40 olsaydı bu kişi yakalanırdı, ama yanlış alarm da artardı. Çapraz doğrulamada 297 kişinin tamamı için:

| Eşik | Kaçan hasta | Yanlış alarm | Doğruluk |
|---|---|---|---|
| 0,3 | 15 | 43 | %80,5 |
| 0,4 | 24 | 28 | %82,5 |
| 0,5 | 28 | 22 | %83,2 |
| 0,7 | 45 | 8 | %82,2 |

## Dosyalar

| Dosya | Görevi |
|---|---|
| `veri.py` | Veri setini okur ve temizler |
| `model_egit.py` | Modeli eğitir, sınar, diğer yöntemlerle karşılaştırır |
| `grafikler.py` | Rapor ve sunumdaki grafikleri çizer |
| `demo.py` | Ölçümleri girip olasılığı gösteren arayüz |
| `veri/` | Veri setinin özgün dosyası |
| `ciktilar/` | Eğitilmiş model, sonuçlar ve grafikler |

## Veri seti

UCI Makine Öğrenmesi Deposu, Heart Disease veri setinin Cleveland bölümü (303 kişi). Eksik ölçümü olan 6 kişi çıkarıldı.

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Veri seti]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. Lisans: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Veriler Cleveland Clinic Foundation'da Dr. Robert Detrano tarafından toplanmıştır.
