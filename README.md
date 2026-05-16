# 🫀 Kalp Hastalığı Tahmin Sistemi

Makine öğrenmesi algoritmaları kullanarak Cleveland Heart Disease veri seti üzerinde kalp hastalığı riski tahmin eden interaktif bir Streamlit uygulaması.

---

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Özellikler](#-özellikler)
- [Kullanılan Teknolojiler](#-kullanılan-teknolojiler)
- [Veri Seti](#-veri-seti)
- [Modeller](#-modeller)
- [Uygulama Sekmeleri](#-uygulama-sekmeleri)

---

## 🔬 Proje Hakkında

Bu proje, Cleveland Heart Disease veri seti üzerinde üç farklı makine öğrenmesi modeli eğiterek kalp hastalığı riskini tahmin etmektedir. Kullanıcılar hasta bilgilerini girerek anlık tahmin alabilir; aynı zamanda model performanslarını ve özellik önem analizlerini interaktif grafiklerle inceleyebilir.

---

## ✨ Özellikler

- **Veri Ön İşleme** — IQR tabanlı aykırı değer temizleme ve Min-Max normalizasyon
- **Özellik Seçimi** — ANOVA F-Test, Mutual Information, Random Forest ve RFE yöntemlerini birleştiren oylama sistemi
- **Model Karşılaştırması** — Accuracy, Precision, Recall, F1-Score ve AUC metrikleri
- **ROC Eğrileri** — Eğitim ve test setleri için ayrı ayrı görselleştirme
- **Karışıklık Matrisi** — Her model için detaylı hata analizi
- **Kara Kutu Analizi** — Permutation Importance ile özellik önem sıralaması
- **Canlı Tahmin** — Hasta verisi girerek anında risk değerlendirmesi

---

## 🛠 Kullanılan Teknolojiler

| Kategori | Kütüphane |
|----------|-----------|
| Arayüz | `streamlit` |
| Veri İşleme | `pandas`, `numpy` |
| Görselleştirme | `matplotlib`, `seaborn` |
| Makine Öğrenmesi | `scikit-learn` |

**Scikit-learn bileşenleri:**
- `MinMaxScaler` — Normalizasyon
- `SelectKBest` + `f_classif` — Özellik seçimi
- `LogisticRegression`, `RandomForestClassifier`, `SVC` — Modeller
- `permutation_importance` — Kara kutu analizi

---



## 🗂 Veri Seti

**Cleveland Heart Disease Dataset** — UCI Machine Learning Repository

| Özellik | Açıklama |
|---------|----------|
| Toplam Kayıt | 303 |
| Özellik Sayısı | 13 |
| Hedef Değişken | `target` (0 = Sağlıklı, 1 = Hasta) |
| Sınıf Dağılımı | Sağlıklı: %54 — Hasta: %46 |

**Seçilen 7 Özellik (Oylama Yöntemi):**

| Özellik | Açıklama |
|---------|----------|
| `cp` | Göğüs ağrısı tipi (0–3) |
| `oldpeak` | Egzersiz sonrası ST depresyonu |
| `ca` | Floroskopide görünen büyük damar sayısı |
| `thal` | Talasemi tipi |
| `thalach` | Maksimum kalp atış hızı |
| `exang` | Egzersize bağlı anjina |
| `chol` | Serum kolesterol düzeyi |

---

## 🤖 Modeller

| Model | Açıklama |
|-------|----------|
| **Lojistik Regresyon** | `max_iter=1000`, `random_state=42` |
| **Random Forest** | `n_estimators=100`, `random_state=42` |
| **SVM** | `probability=True`, `random_state=42` |

Tüm modeller `%80 eğitim / %20 test` stratifiye ayrımı ile eğitilir.

---

## 🗃 Uygulama Sekmeleri

### 📊 Veri Seti
Ham veri önizlemesi, istatistiksel özet, hedef değişken dağılımı (pasta grafik) ve özellikler arası korelasyon ısı haritası.

### 🔍 Özellik Seçimi
ANOVA F-Skoru tablosu ve bar grafiği; seçilen özellikler mavi, elenenler gri olarak gösterilir.

### 🤖 Model Değerlendirme
Tüm modeller için karşılaştırma tablosu (Acc, Precision, Recall, F1, AUC), karışıklık matrisleri ve Permutation Importance kara kutu analizi.

### 📈 ROC & Recall
Eğitim ve test setleri için ROC eğrileri; Recall ve Precision karşılaştırma tablosu.

### 🔮 Tahmin Yap
Hasta bilgilerini (cp, thalach, exang, oldpeak, ca, chol, thal) girerek seçilen modelle anlık kalp hastalığı riski tahmini ve olasılık grafiği.




*Kalp Hastalığı Tahmin Sistemi | Cleveland Heart Disease Dataset | 2026*
