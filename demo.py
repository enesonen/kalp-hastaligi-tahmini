"""Kalp hastalığı tahmini demosu. Önce model_egit.py çalıştırılmış olmalı.

Çalıştırmak için:  streamlit run demo.py   (veya demo_baslat.bat dosyasına çift tıkla)
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from veri import KLASOR, OLCUMLER

CIKTI = KLASOR / "ciktilar"
MAVI, TURUNCU, GRI = "#257de0", "#f47230", "#666666"
matplotlib.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]

# Test grubundan üç kişi (dosyadaki sıra numaraları). Model eğitilirken bunları hiç görmedi.
ORNEKLER = {"A": 239, "B": 265, "C": 172}
# Sayı olarak saklanan seçeneklerin ekranda görünen adları
SECENEKLER = {
    "cinsiyet": {0: "Kadın", 1: "Erkek"},
    "gogus_agrisi": {1: "Tipik", 2: "Atipik", 3: "Kalp dışı", 4: "Yok (belirtisiz)"},
    "aclik_sekeri": {0: "120 ve altı", 1: "120'nin üstünde"},
    "ekg": {0: "Normal", 1: "ST-T bozukluğu", 2: "Sol karıncık kalınlaşması"},
    "egzersiz_agrisi": {0: "Yok", 1: "Var"},
    "st_egimi": {1: "Yukarı", 2: "Düz", 3: "Aşağı"},
    "talyum": {3: "Normal", 6: "Kalıcı kusur", 7: "Geçici kusur"},
}
ETIKETLER = {
    "yas": "Yaş", "cinsiyet": "Cinsiyet", "gogus_agrisi": "Göğüs ağrısı",
    "tansiyon": "Dinlenme tansiyonu", "kolesterol": "Kolesterol (mg/dl)",
    "aclik_sekeri": "Açlık şekeri (mg/dl)", "ekg": "Dinlenme EKG'si",
    "maks_nabiz": "En yüksek nabız", "egzersiz_agrisi": "Eforda göğüs ağrısı",
    "st_cokmesi": "ST çökmesi", "st_egimi": "ST eğimi",
    "damar_sayisi": "Boyanan damar sayısı", "talyum": "Talyum testi",
}


@st.cache_resource
def yukle():
    model = joblib.load(CIKTI / "model.joblib")
    test = pd.read_csv(CIKTI / "test_tahminleri.csv", index_col="kisi_no")
    return model, test


def ornek_adi(harf):
    kisi = test.loc[ORNEKLER[harf]]
    cinsiyet = SECENEKLER["cinsiyet"][kisi["cinsiyet"]].lower()
    return f"Örnek {harf}: {kisi['yas']:.0f} yaşında {cinsiyet}"


def ornek_getir():
    """Seçilen örnek kişinin ölçümlerini ekrandaki kutulara yazar."""
    kisi = test.loc[ORNEKLER[st.session_state["ornek"]]]
    for ad in OLCUMLER:
        st.session_state[ad] = float(kisi[ad]) if ad == "st_cokmesi" else int(kisi[ad])
    st.session_state["goster"] = False


def secim(ad, yatay=True):
    """Seçenekli ölçümler için ekran kutusu."""
    isimler = SECENEKLER[ad]
    if yatay:
        st.radio(ETIKETLER[ad], list(isimler), format_func=isimler.get, key=ad, horizontal=True)
    else:
        st.selectbox(ETIKETLER[ad], list(isimler), format_func=isimler.get, key=ad)


def egri_ciz(z, olasilik, esik, renk):
    """Sigmoid eğrisi ve kişinin eğri üzerindeki yeri."""
    fig = Figure(figsize=(6, 2.45))
    ax = fig.subplots()
    eksen = np.linspace(-7, 7, 300)
    ax.plot(eksen, 1 / (1 + np.exp(-eksen)), color="#191919", linewidth=2)
    ax.axhline(esik, color=GRI, linewidth=1.2, linestyle=(0, (5, 3)))
    ax.text(-6.9, esik + 0.04, f"eşik {esik:.2f}".replace(".", ","), color=GRI, fontsize=10)
    ax.scatter([np.clip(z, -6.9, 6.9)], [olasilik], s=190, color=renk, edgecolor="white", linewidth=2, zorder=3)
    ax.set(xlim=(-7, 7), ylim=(-0.06, 1.1), yticks=[0, 0.5, 1], yticklabels=["0", "0,5", "1"],
           xlabel="z: ölçümlerin ağırlıklı toplamı", ylabel="olasılık")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=GRI)
    ax.xaxis.label.set_color(GRI)
    ax.yaxis.label.set_color(GRI)
    fig.tight_layout()
    return fig


def yaz(ad, deger):
    """Ölçümü değeriyle birlikte yazar: "ST eğimi: Düz" gibi."""
    if ad in SECENEKLER:
        deger = SECENEKLER[ad][deger]
    return f"{ETIKETLER[ad].split(' (')[0]}: {deger}".replace(".", ",")


def katki_ciz(model, kisi):
    """Bu kişide kararı en çok etkileyen 5 ölçüm (katsayı x değer)."""
    katki = pd.Series(model[0].transform(kisi)[0] * model[-1].coef_[0], model[0].get_feature_names_out())
    # "kategorik__talyum_7.0" ve "kategorik__talyum_6.0" aynı ölçümün parçaları, topluyoruz.
    olcum = [next(o for o in OLCUMLER if ad.split("__")[1].startswith(o)) for ad in katki.index]
    katki = katki.groupby(olcum).sum()
    katki = katki.loc[katki.abs().sort_values(ascending=False).index[:5]][::-1]

    fig = Figure(figsize=(6, 2.0))
    ax = fig.subplots()
    ax.barh([yaz(o, kisi.at[0, o]) for o in katki.index], katki, height=0.55,
            color=[TURUNCU if k > 0 else MAVI for k in katki])
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    sinir = max(1.5, katki.abs().max() * 1.1)
    ax.set(xlim=(-sinir, sinir), xticks=[])
    ax.set_xlabel("← sağlıklı yönünde        hasta yönünde →", color=GRI)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    return fig


st.set_page_config(page_title="Kalp Hastalığı Tahmini", page_icon="🫀", layout="wide")
model, test = yukle()
if "ornek" not in st.session_state:
    st.session_state["ornek"] = next(iter(ORNEKLER))
    ornek_getir()

# Sunumda kaydırmak gerekmesin diye boşlukları azaltıyoruz.
# Kaydırma çubuğunun yeri hep ayrılı kalıyor: yoksa çubuk görünüp kayboldukça
# sayfa genişliği değişiyor ve ekran sağa sola titriyor.
st.markdown("""<style>
[data-testid="stMain"] {scrollbar-gutter: stable;}
[data-testid="stHeader"] {display: none;}
.block-container {padding-top: 1rem; padding-bottom: 0.5rem;}
[data-testid="stVerticalBlock"] {gap: 0.45rem;}
h1 {font-size: 1.9rem !important; padding: 0 0 0.5rem 0 !important;}
</style>""", unsafe_allow_html=True)

st.title("Kalp Hastalığı Tahmini")
st.caption("Lojistik regresyon modeli. Eğitim amaçlı bir ders projesidir, teşhis için kullanılmaz.")
sol, sag = st.columns([6, 5], gap="large")

with sol:
    st.selectbox("Örnek kişi", list(ORNEKLER), format_func=ornek_adi, key="ornek", on_change=ornek_getir)
    a, b = st.columns(2, gap="medium")
    with a:
        st.slider(ETIKETLER["yas"], 29, 77, key="yas")
        st.slider(ETIKETLER["tansiyon"], 90, 200, key="tansiyon")
        st.slider(ETIKETLER["kolesterol"], 120, 570, key="kolesterol")
        secim("cinsiyet")
        secim("aclik_sekeri")
        secim("gogus_agrisi", yatay=False)
        secim("ekg", yatay=False)
    with b:
        st.slider(ETIKETLER["maks_nabiz"], 70, 205, key="maks_nabiz")
        st.slider(ETIKETLER["st_cokmesi"], 0.0, 6.5, step=0.1, format="%.1f", key="st_cokmesi")
        st.slider(ETIKETLER["damar_sayisi"], 0, 3, key="damar_sayisi")
        secim("egzersiz_agrisi")
        secim("st_egimi")
        secim("talyum", yatay=False)
        st.slider("Karar eşiği", 0.10, 0.90, 0.50, step=0.05, key="esik")

# Ekrandaki değerlerle tahmin yap
kisi = pd.DataFrame([{ad: st.session_state[ad] for ad in OLCUMLER}])
olasilik = float(model.predict_proba(kisi)[0, 1])
z = float(model.decision_function(kisi)[0])
hasta = olasilik >= st.session_state["esik"]
karar, renk = ("HASTA", TURUNCU) if hasta else ("SAĞLIKLI", MAVI)

with sag:
    st.markdown(
        f"<div style='border-left:8px solid {renk};padding:2px 0 2px 18px;margin-bottom:12px'>"
        f"<div style='color:{GRI}'>Kalp hastalığı olasılığı</div>"
        f"<div style='font-size:56px;font-weight:700;line-height:1.1'>%{olasilik * 100:.0f}</div>"
        f"<div style='font-size:22px'>Modelin kararı: <b>{karar}</b></div></div>",
        unsafe_allow_html=True,
    )
    st.pyplot(egri_ciz(z, olasilik, st.session_state["esik"], renk), width="stretch")
    st.markdown("**Kararı en çok etkileyen 5 ölçüm**")
    st.pyplot(katki_ciz(model, kisi), width="stretch")

    ornek = test.loc[ORNEKLER[st.session_state["ornek"]]]
    if all(abs(kisi.at[0, ad] - ornek[ad]) < 1e-6 for ad in OLCUMLER):
        if st.toggle("Gerçek sonucu göster", key="goster"):
            gercek = "HASTA" if ornek["gercek"] == 1 else "SAĞLIKLI"
            if gercek == karar:
                st.success(f"Gerçekte: **{gercek}**. Model doğru bildi.", icon="✅")
            else:
                st.error(f"Gerçekte: **{gercek}**. Model yanıldı.", icon="❌")
    else:
        st.caption("Değerleri değiştirdin, bu artık örnek kişi değil. Gerçek sonucu bilinmiyor.")
