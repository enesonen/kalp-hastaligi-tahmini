"""Rapor ve sunumdaki grafikleri çizer. Önce model_egit.py çalıştırılmalı.

Çalıştırmak için:  python grafikler.py
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_curve

from veri import KLASOR, OLCUMLER, veriyi_oku

CIKTI = KLASOR / "ciktilar"

# Bütün grafiklerde aynı renkler: mavi = sağlıklı, turuncu = hasta
MAVI, TURUNCU = "#257de0", "#f47230"
KOYU, GRI, IZGARA, EKSEN = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 13,
    "axes.edgecolor": EKSEN,
    "axes.labelcolor": GRI,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": GRI,
    "ytick.color": GRI,
    "text.color": KOYU,
    "savefig.dpi": 200,
    "savefig.facecolor": "white",
})

# Grafikte görünecek okunaklı isimler
ISIMLER = {
    "sayisal__yas": "Yaş",
    "sayisal__tansiyon": "Dinlenme tansiyonu",
    "sayisal__kolesterol": "Kolesterol",
    "sayisal__maks_nabiz": "En yüksek nabız",
    "sayisal__st_cokmesi": "ST çökmesi",
    "sayisal__damar_sayisi": "Boyanan damar sayısı",
    "kategorik__gogus_agrisi_2.0": "Göğüs ağrısı: atipik",
    "kategorik__gogus_agrisi_3.0": "Göğüs ağrısı: kalp dışı",
    "kategorik__gogus_agrisi_4.0": "Göğüs ağrısı yok (belirtisiz)",
    "kategorik__ekg_1.0": "EKG: ST-T bozukluğu",
    "kategorik__ekg_2.0": "EKG: sol karıncık kalın",
    "kategorik__st_egimi_2.0": "ST eğimi: düz",
    "kategorik__st_egimi_3.0": "ST eğimi: aşağı",
    "kategorik__talyum_6.0": "Talyum testi: kalıcı kusur",
    "kategorik__talyum_7.0": "Talyum testi: geçici kusur",
    "ikili__cinsiyet": "Erkek olmak",
    "ikili__aclik_sekeri": "Açlık şekeri yüksek",
    "ikili__egzersiz_agrisi": "Eforda göğüs ağrısı",
}


def virgullu(basamak):
    """Ondalık sayıları Türkçe yazımla (virgülle) gösterir."""
    return FuncFormatter(lambda x, _: f"{x:.{basamak}f}".replace(".", ",").replace("-", "−"))


def kaydet(fig, ad):
    fig.tight_layout()
    fig.savefig(CIKTI / ad)
    plt.close(fig)
    print("çizildi:", ad)


def veri_dagilimi(veri):
    """Yaş ve nabza göre kişiler. İki grup iç içe: tek ölçüm yetmiyor."""
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    for deger, ad, renk, sekil in [(0, "Sağlıklı", MAVI, "o"), (1, "Hasta", TURUNCU, "^")]:
        grup = veri[veri["hasta_mi"] == deger]
        ax.scatter(grup["yas"], grup["maks_nabiz"], s=52, c=renk, marker=sekil,
                   edgecolor="white", linewidth=0.8, label=f"{ad} ({len(grup)} kişi)")
    ax.set(xlabel="Yaş", ylabel="Efor testinde en yüksek nabız")
    ax.grid(color=IZGARA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    kaydet(fig, "01_veri_dagilimi.png")


def sigmoid(model, test):
    """Modelin eğrisi ve test grubu. Yanlış tarafa düşenler modelin hataları."""
    z = model.decision_function(test[OLCUMLER])
    gercek = test["gercek"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 4.1))

    eksen = np.linspace(-6.5, 6.5, 300)
    ax.axvline(0, color=GRI, linewidth=1.3, linestyle=(0, (5, 3)))
    ax.plot(eksen, 1 / (1 + np.exp(-eksen)), color=KOYU, linewidth=2.2)

    # Noktalar üst üste binmesin diye çok az yukarı aşağı kaydırılıyor.
    kayma = np.random.default_rng(0).uniform(-0.035, 0.035, len(z))
    for deger, ad, renk, sekil in [(0, "Gerçekte sağlıklı", MAVI, "o"), (1, "Gerçekte hasta", TURUNCU, "^")]:
        secim = gercek == deger
        ax.scatter(z[secim], gercek[secim] + kayma[secim], s=58, c=renk, marker=sekil,
                   edgecolor="white", linewidth=0.8, label=ad, zorder=3)

    ax.text(-0.2, 0.60, "Model “sağlıklı” der", ha="right", color=GRI)
    ax.text(0.2, 0.40, "Model “hasta” der", ha="left", color=GRI)
    ax.set(xlabel="z: ölçümlerin ağırlıklı toplamı", ylabel="Hasta olma olasılığı",
           xlim=(-6.5, 6.5), ylim=(-0.1, 1.1), yticks=[0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(virgullu(2))
    ax.xaxis.set_major_formatter(virgullu(0))
    ax.grid(axis="y", color=IZGARA, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.9)
    kaydet(fig, "02_sigmoid.png")


def karmasiklik_matrisi(s):
    """Test sonucunun dört kutusu."""
    sayilar = np.array([[s["dogru_saglikli"], s["yanlis_alarm"]],
                        [s["kacan_hasta"], s["dogru_hasta"]]])
    aciklama = [["doğru", "yanlış alarm"], ["kaçan hasta", "doğru"]]
    fig, ax = plt.subplots(figsize=(4.9, 4.0))
    ax.imshow(sayilar, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "mavi", ["#eef5fe", "#257de0"]), vmin=0, vmax=sayilar.max())
    for i in range(2):
        for j in range(2):
            renk = "white" if sayilar[i, j] > sayilar.max() * 0.55 else KOYU
            ax.text(j, i - 0.06, str(sayilar[i, j]), ha="center", va="center",
                    fontsize=30, fontweight="bold", color=renk)
            ax.text(j, i + 0.27, aciklama[i][j], ha="center", va="center", fontsize=13, color=renk)
    ax.set_xticks([0, 1], ["Sağlıklı", "Hasta"], color=KOYU, fontsize=13)
    ax.set_yticks([0, 1], ["Sağlıklı", "Hasta"], color=KOYU, fontsize=13)
    ax.set(xlabel="Modelin tahmini", ylabel="Gerçek durum")
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=4)
    ax.tick_params(which="both", length=0)
    for kenar in ax.spines.values():
        kenar.set_visible(False)
    kaydet(fig, "03_karmasiklik_matrisi.png")


def roc(test, auc):
    """Eşik değiştikçe yakalanan hasta ve yanlış alarm oranları."""
    yanlis_alarm, yakalanan, _ = roc_curve(test["gercek"], test["olasilik"])
    fig, ax = plt.subplots(figsize=(4.9, 4.2))
    ax.plot([0, 1], [0, 1], color=GRI, linewidth=1.3, linestyle=(0, (5, 3)))
    ax.plot(yanlis_alarm, yakalanan, color=MAVI, linewidth=2.4)
    ax.text(0.30, 0.80, f"Lojistik regresyon\nAUC = {auc:.2f}".replace(".", ","), fontsize=12.5)
    ax.text(0.64, 0.42, "Rastgele tahmin\nAUC = 0,50", color=GRI, fontsize=12.5)
    ax.set(xlabel="Yanlış alarm oranı", ylabel="Yakalanan hasta oranı",
           xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    for eksen in (ax.xaxis, ax.yaxis):
        eksen.set_major_formatter(virgullu(1))
    ax.grid(color=IZGARA, linewidth=0.8)
    ax.set_axisbelow(True)
    kaydet(fig, "04_roc_egrisi.png")


def katsayilar(model):
    """Olasılığı en çok değiştiren 10 özellik."""
    k = pd.Series(model[-1].coef_[0], model[0].get_feature_names_out())
    k = k.loc[k.abs().sort_values(ascending=False).index[:10]].sort_values()
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.barh([ISIMLER[a] for a in k.index], k, height=0.58,
            color=[TURUNCU if d > 0 else MAVI for d in k])
    for i, d in enumerate(k):
        yazi = f"{d:+.2f}".replace(".", ",").replace("-", "−")
        ax.text(d + (0.03 if d > 0 else -0.03), i, yazi, va="center",
                ha="left" if d > 0 else "right", fontsize=11.5)
    ax.axvline(0, color=EKSEN, linewidth=1)
    ax.set(xlim=(k.min() - 0.35, k.max() + 0.3), xlabel="Katsayı  (artı: hasta yönünde, eksi: sağlıklı yönünde)")
    ax.set_xticks([])          # her çubuğun değeri yanında yazıyor
    ax.tick_params(axis="y", length=0, labelcolor=KOYU, labelsize=12.5)
    ax.spines[["left", "bottom"]].set_visible(False)
    kaydet(fig, "05_katsayilar.png")


def main():
    model = joblib.load(CIKTI / "model.joblib")
    test = pd.read_csv(CIKTI / "test_tahminleri.csv", index_col="kisi_no")
    sonuclar = json.loads((CIKTI / "sonuclar.json").read_text(encoding="utf-8"))

    veri_dagilimi(veriyi_oku())
    sigmoid(model, test)
    karmasiklik_matrisi(sonuclar["test"])
    roc(test, sonuclar["auc"])
    katsayilar(model)


if __name__ == "__main__":
    main()
