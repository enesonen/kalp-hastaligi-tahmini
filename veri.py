"""Veri setini okur ve temizler. Diğer dosyalar veriyi buradan alır."""
from pathlib import Path

import pandas as pd

KLASOR = Path(__file__).resolve().parent
DOSYA = KLASOR / "veri" / "processed.cleveland.data"

# Dosyada başlık satırı yok. Sütun adlarını UCI açıklamasındaki sırayla veriyoruz.
SUTUNLAR = [
    "yas", "cinsiyet", "gogus_agrisi", "tansiyon", "kolesterol",
    "aclik_sekeri", "ekg", "maks_nabiz", "egzersiz_agrisi", "st_cokmesi",
    "st_egimi", "damar_sayisi", "talyum", "teshis",
]

# 13 ölçümü türüne göre ayırıyoruz, çünkü her tür modele farklı hazırlanıyor.
SAYISAL = ["yas", "tansiyon", "kolesterol", "maks_nabiz", "st_cokmesi", "damar_sayisi"]
KATEGORIK = ["gogus_agrisi", "ekg", "st_egimi", "talyum"]
IKILI = ["cinsiyet", "aclik_sekeri", "egzersiz_agrisi"]
OLCUMLER = SAYISAL + KATEGORIK + IKILI


def veriyi_oku():
    """303 kişiyi okur, eksik ölçümü olanları çıkarır, sonucu 0/1 yapar."""
    veri = pd.read_csv(DOSYA, names=SUTUNLAR, na_values="?")

    # 6 kişinin bir ölçümü eksik ("?"). Sayıları az olduğu için çıkarıyoruz.
    veri = veri.dropna().copy()

    # Teşhis sütunu 0-4 arası: 0 sağlıklı, 1-4 hastalığın dereceleri.
    # Biz sadece "var mı, yok mu" diye bakıyoruz.
    veri["hasta_mi"] = (veri["teshis"] > 0).astype(int)
    return veri.drop(columns="teshis")
