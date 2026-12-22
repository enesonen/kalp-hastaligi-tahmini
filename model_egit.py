"""Kalp hastalığı tahmini: lojistik regresyon modelini eğitir ve sınar.

Çalıştırmak için:  python model_egit.py
"""
import json

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_val_score,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from veri import IKILI, KATEGORIK, KLASOR, OLCUMLER, SAYISAL, veriyi_oku

CIKTI = KLASOR / "ciktilar"
CIKTI.mkdir(exist_ok=True)


def on_isleme():
    """Ölçümleri modelin anlayacağı sayılara çevirir."""
    return ColumnTransformer([
        # Yaş 50, kolesterol 250 civarında. Ölçekleyince hepsi aynı aralığa gelir.
        ("sayisal", StandardScaler(), SAYISAL),
        # Ağrı tipi 4, tip 2'nin iki katı demek değil. Her seçenek ayrı 0/1 sütunu olur.
        ("kategorik", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), KATEGORIK),
        # Bunlar zaten 0 veya 1, olduğu gibi geçer.
        ("ikili", "passthrough", IKILI),
    ])


def degerlendir(gercek, olasilik, esik=0.5):
    """Verilen eşiğe göre doğru ve yanlış tahminleri sayar."""
    tahmin = (olasilik >= esik).astype(int)
    dogru_saglikli, yanlis_alarm, kacan_hasta, dogru_hasta = (
        int(n) for n in confusion_matrix(gercek, tahmin).ravel()
    )
    return {
        "esik": esik,
        "dogruluk": float(accuracy_score(gercek, tahmin)),
        "duyarlilik": dogru_hasta / (dogru_hasta + kacan_hasta),          # hastaların kaçını buldu?
        "ozgulluk": dogru_saglikli / (dogru_saglikli + yanlis_alarm),     # sağlıklıların kaçını bildi?
        "dogru_saglikli": dogru_saglikli,
        "yanlis_alarm": yanlis_alarm,
        "kacan_hasta": kacan_hasta,
        "dogru_hasta": dogru_hasta,
    }


def main():
    # 1) Veriyi oku. X: 13 ölçüm, y: sonuç (0 = sağlıklı, 1 = hasta)
    veri = veriyi_oku()
    X = veri[OLCUMLER]
    y = veri["hasta_mi"]
    print(f"Kişi sayısı: {len(veri)}  (sağlıklı: {(y == 0).sum()}, hasta: {(y == 1).sum()})")

    # 2) Veriyi ayır: %80 eğitim, %20 test. stratify, hasta oranını iki tarafta da korur.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"Eğitim: {len(X_train)} kişi, test: {len(X_test)} kişi")

    # 3) Modeli kur ve eğit. Ölçekleme sadece eğitim verisinden öğrenilir,
    #    böylece test grubu hakkında modele bilgi sızmaz.
    model = make_pipeline(on_isleme(), LogisticRegression(max_iter=1000, random_state=42))
    model.fit(X_train, y_train)

    # 4) Modelin hiç görmediği 60 kişiyle sına.
    olasilik = model.predict_proba(X_test)[:, 1]     # hasta olma olasılığı
    test = degerlendir(y_test, olasilik)
    auc = float(roc_auc_score(y_test, olasilik))
    egitim_dogrulugu = float(model.score(X_train, y_train))

    print("\n--- TEST SONUCU (eşik 0,5) ---")
    print(f"Doğruluk   : %{test['dogruluk'] * 100:.1f}   (eğitimde %{egitim_dogrulugu * 100:.1f})")
    print(f"Duyarlılık : %{test['duyarlilik'] * 100:.1f}   (hastaların yakalanan kısmı)")
    print(f"Özgüllük   : %{test['ozgulluk'] * 100:.1f}   (sağlıklıların doğru bilinen kısmı)")
    print(f"ROC-AUC    : {auc:.3f}")
    print(f"Kaçan hasta: {test['kacan_hasta']}, yanlış alarm: {test['yanlis_alarm']}")

    # 5) 10 katlı çapraz doğrulama: veri 10 parçaya bölünür, her parça bir kez test olur.
    #    Aynı bölmelerle SVM ve yapay sinir ağını da deniyoruz.
    bolmeler = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    adaylar = {
        "Lojistik regresyon": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(random_state=42),
        "Yapay sinir ağı": MLPClassifier(hidden_layer_sizes=(16,), max_iter=3000, random_state=42),
    }
    karsilastirma = {}
    print("\n--- 10 KATLI ÇAPRAZ DOĞRULAMA ---")
    for ad, aday in adaylar.items():
        puanlar = cross_val_score(make_pipeline(on_isleme(), aday), X, y, cv=bolmeler)
        karsilastirma[ad] = {"ortalama": float(puanlar.mean()), "sapma": float(puanlar.std())}
        print(f"{ad:20}: %{puanlar.mean() * 100:.1f}  (+-{puanlar.std() * 100:.1f})")
    print(f"{'Herkese sağlıklı':20}: %{(y == 0).mean() * 100:.1f}")

    # 6) Eşiği düşürürsek daha az hasta kaçar ama yanlış alarm artar.
    #    Çapraz doğrulamada herkes bir kez test olduğu için 297 kişinin hepsine bakabiliyoruz.
    herkes = cross_val_predict(model, X, y, cv=bolmeler, method="predict_proba")[:, 1]
    esikler = [degerlendir(y, herkes, esik) for esik in (0.3, 0.4, 0.5, 0.7)]
    print("\n--- EŞİK DEĞERİNİN ETKİSİ (297 kişi) ---")
    for s in esikler:
        print(f"Eşik {s['esik']}: kaçan hasta {s['kacan_hasta']}, "
              f"yanlış alarm {s['yanlis_alarm']}, doğruluk %{s['dogruluk'] * 100:.1f}")

    # 7) Modeli, test tahminlerini ve sonuçları kaydet. Demo ve grafikler bunları kullanır.
    joblib.dump(model, CIKTI / "model.joblib")

    tahminler = X_test.copy()
    tahminler["gercek"] = y_test
    tahminler["olasilik"] = olasilik.round(4)
    tahminler.to_csv(CIKTI / "test_tahminleri.csv", index_label="kisi_no")

    sonuclar = {
        "kisi_sayisi": len(veri),
        "saglikli": int((y == 0).sum()),
        "hasta": int((y == 1).sum()),
        "egitim_sayisi": len(X_train),
        "test_sayisi": len(X_test),
        "egitim_dogrulugu": egitim_dogrulugu,
        "test": test,
        "auc": auc,
        "esikler": esikler,
        "capraz_dogrulama": karsilastirma,
        "herkese_saglikli": float((y == 0).mean()),
    }
    (CIKTI / "sonuclar.json").write_text(
        json.dumps(sonuclar, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nModel ve sonuçlar 'ciktilar' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
