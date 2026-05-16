import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, roc_curve, auc)
from sklearn.inspection import permutation_importance
import warnings
warnings.filterwarnings('ignore')

# ── Sayfa ayarları ────────────────────────────────────────────
st.set_page_config(
    page_title="Kalp Hastalığı Tahmini",
    page_icon="🫀",
    layout="wide"
)

# ── Başlık ───────────────────────────────────────────────────
st.title("🫀 Kalp Hastalığı Tahmin Sistemi")
st.markdown("**Heart Disease Cleveland Dataset** — Makine Öğrenmesi ile Kalp Hastalığı Tahmini")
st.divider()

# ── Veri yükleme ─────────────────────────────────────────────
@st.cache_data
def veri_yukle_isle():
    df = pd.read_csv('heart.csv')

    # Aykırı değer temizleme
    sayisal = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    for kolon in sayisal:
        Q1  = df[kolon].quantile(0.25)
        Q3  = df[kolon].quantile(0.75)
        IQR = Q3 - Q1
        df[kolon] = df[kolon].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)

    X = df.drop('target', axis=1)
    y = df['target']

    # Normalizasyon
    scaler   = MinMaxScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    # Özellik seçimi
    SECILEN = ['cp', 'oldpeak', 'ca', 'thal', 'thalach', 'exang', 'chol']
    X_sec   = X_scaled[SECILEN]

    # Eğitim/test ayrımı
    X_train, X_test, y_train, y_test = train_test_split(
        X_sec, y, test_size=0.2, random_state=42, stratify=y
    )

    # Model eğitimi
    modeller = {
        'Lojistik Regresyon': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest'     : RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM'               : SVC(probability=True, random_state=42)
    }
    for m in modeller.values():
        m.fit(X_train, y_train)

    return df, X_train, X_test, y_train, y_test, modeller, scaler, SECILEN

df, X_train, X_test, y_train, y_test, modeller, scaler, SECILEN = veri_yukle_isle()

# ── Sekmeler ─────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Veri Seti",
    "🔍 Özellik Seçimi",
    "🤖 Model Değerlendirme",
    "📈 ROC & Recall",
    "🔮 Tahmin Yap"
])

# ═══════════════════════════════════════════════════════════
# SEKME 1 — VERİ SETİ
# ═══════════════════════════════════════════════════════════
with tab1:
    st.subheader("Veri Seti Genel Bakış")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Toplam Kayıt", 303)
    col2.metric("Özellik Sayısı", 13)
    col3.metric("Sağlıklı (%)", "54%")
    col4.metric("Hasta (%)", "46%")

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("İstatistiksel Özet")
    st.dataframe(df.describe().round(2), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Hedef Değişken Dağılımı")
        fig, ax = plt.subplots(figsize=(5, 4))
        sinif_sayilari = df['target'].value_counts()
        ax.pie(sinif_sayilari, labels=['Sağlıklı', 'Hasta'],
               autopct='%1.1f%%', colors=['#1565C0', '#C62828'],
               startangle=90)
        ax.set_title('Sınıf Dağılımı')
        st.pyplot(fig)
        plt.close()

    with col2:
        st.subheader("Korelasyon Isı Haritası")
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(df.corr(), annot=True, fmt='.2f', ax=ax,
                    cmap='RdBu_r', center=0, linewidths=0.5,
                    annot_kws={'size': 7})
        ax.set_title('Özellik Korelasyonları')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ═══════════════════════════════════════════════════════════
# SEKME 2 — ÖZELLİK SEÇİMİ
# ═══════════════════════════════════════════════════════════
with tab2:
    st.subheader("Seçilen Özellikler")
    st.success(f"**Oylama yöntemi ile seçilen 7 özellik:** {', '.join(SECILEN)}")

    st.markdown("""
    | Yöntem | Açıklama |
    |--------|----------|
    | **ANOVA F-Test** | İstatistiksel anlamlılık testi |
    | **Mutual Information** | Bilgi teorisi tabanlı bağımlılık |
    | **Random Forest Önem** | Ağaç tabanlı önem skoru |
    | **RFE** | Özyinelemeli özellik eleme |
    """)

    X_full = df.drop('target', axis=1)
    y_full = df['target']
    scaler2 = MinMaxScaler()
    X_sc2   = pd.DataFrame(scaler2.fit_transform(X_full), columns=X_full.columns)

    selector = SelectKBest(f_classif, k='all')
    selector.fit(X_sc2, y_full)
    anova_df = pd.DataFrame({
        'Özellik': X_full.columns,
        'F-Skoru': selector.scores_,
        'Seçildi': ['✅' if k in SECILEN else '❌' for k in X_full.columns]
    }).sort_values('F-Skoru', ascending=False)

    st.dataframe(anova_df, use_container_width=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    renkler = ['#1565C0' if k in SECILEN else '#B0BEC5' for k in anova_df['Özellik']]
    ax.bar(anova_df['Özellik'], anova_df['F-Skoru'], color=renkler)
    ax.set_title('ANOVA F-Skoru — Seçilenler mavi')
    ax.set_xlabel('Özellik')
    ax.set_ylabel('F-Skoru')
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ═══════════════════════════════════════════════════════════
# SEKME 3 — MODEL DEĞERLENDİRME
# ═══════════════════════════════════════════════════════════
with tab3:
    st.subheader("Model Karşılaştırması")

    satirlar = []
    for isim, model in modeller.items():
        ytr = model.predict(X_train)
        yte = model.predict(X_test)
        ytp = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, ytp)
        satirlar.append({
            'Model'         : isim,
            'Eğitim Acc'    : f"{accuracy_score(y_train, ytr):.3f}",
            'Test Acc'      : f"{accuracy_score(y_test,  yte):.3f}",
            'Test Precision': f"{precision_score(y_test, yte):.3f}",
            'Test Recall'   : f"{recall_score(y_test, yte):.3f}",
            'Test F1'       : f"{f1_score(y_test, yte):.3f}",
            'AUC'           : f"{auc(fpr, tpr):.3f}",
        })

    sonuc_df = pd.DataFrame(satirlar)
    st.dataframe(sonuc_df, use_container_width=True)

    st.subheader("Karışıklık Matrisleri")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, (isim, model) in enumerate(modeller.items()):
        cm = confusion_matrix(y_test, model.predict(X_test))
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[i],
                    cmap='Blues',
                    xticklabels=['Sağlıklı','Hasta'],
                    yticklabels=['Sağlıklı','Hasta'],
                    annot_kws={'size': 16, 'weight': 'bold'})
        axes[i].set_title(f'{isim}\nAcc: {accuracy_score(y_test, model.predict(X_test)):.3f}')
        axes[i].set_xlabel('Tahmin')
        axes[i].set_ylabel('Gerçek')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Kara Kutu Analizi
    st.subheader("🔲 Kara Kutu Analizi — Permutation Importance")
    st.info("Permutation Importance: Bir özellik karıştırıldığında modelin doğruluğu ne kadar düşüyor? Fazla düşüyorsa özellik kritik demektir.")

    en_iyi = 'Lojistik Regresyon'
    perm = permutation_importance(modeller[en_iyi], X_test, y_test,
                                  n_repeats=30, random_state=42)
    perm_df = pd.DataFrame({
        'Özellik' : SECILEN,
        'Önem'    : perm.importances_mean,
        'Std'     : perm.importances_std
    }).sort_values('Önem', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    renkler2 = ['#1565C0' if v > 0 else '#C62828' for v in perm_df['Önem']]
    ax.barh(perm_df['Özellik'], perm_df['Önem'],
            xerr=perm_df['Std'], color=renkler2, alpha=0.8, capsize=4)
    ax.axvline(x=0, color='gray', linestyle='--')
    ax.set_title(f'Kara Kutu Analizi — {en_iyi}')
    ax.set_xlabel('Ortalama Doğruluk Düşüşü')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ═══════════════════════════════════════════════════════════
# SEKME 4 — ROC & RECALL
# ═══════════════════════════════════════════════════════════
with tab4:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("ROC Eğrileri — Eğitim Seti")
        fig, ax = plt.subplots(figsize=(6, 5))
        renkler3 = {'Lojistik Regresyon': '#1565C0',
                    'Random Forest': '#2E7D32', 'SVM': '#E65100'}
        for isim, model in modeller.items():
            yp = model.predict_proba(X_train)[:, 1]
            fpr, tpr, _ = roc_curve(y_train, yp)
            ax.plot(fpr, tpr, color=renkler3[isim], lw=2,
                    label=f'{isim} (AUC={auc(fpr,tpr):.3f})')
        ax.plot([0,1],[0,1],'k--', lw=1)
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
        ax.set_title('ROC — Eğitim Seti')
        ax.legend(fontsize=8)
        st.pyplot(fig); plt.close()

    with col2:
        st.subheader("ROC Eğrileri — Test Seti")
        fig, ax = plt.subplots(figsize=(6, 5))
        for isim, model in modeller.items():
            yp = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, yp)
            ax.plot(fpr, tpr, color=renkler3[isim], lw=2,
                    label=f'{isim} (AUC={auc(fpr,tpr):.3f})')
        ax.plot([0,1],[0,1],'k--', lw=1)
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
        ax.set_title('ROC — Test Seti')
        ax.legend(fontsize=8)
        st.pyplot(fig); plt.close()

    st.subheader("Recall & Precision Analizi")
    satirlar2 = []
    for isim, model in modeller.items():
        satirlar2.append({
            'Model'          : isim,
            'Eğitim Recall'  : round(recall_score(y_train,   model.predict(X_train)), 3),
            'Test Recall'    : round(recall_score(y_test,    model.predict(X_test)),  3),
            'Eğitim Precision': round(precision_score(y_train, model.predict(X_train)), 3),
            'Test Precision' : round(precision_score(y_test,  model.predict(X_test)),  3),
        })
    st.dataframe(pd.DataFrame(satirlar2), use_container_width=True)

# ═══════════════════════════════════════════════════════════
# SEKME 5 — TAHMİN YAP
# ═══════════════════════════════════════════════════════════
with tab5:
    st.subheader("🔮 Hasta Bilgisi Gir — Kalp Hastalığı Tahmini")
    st.info("Formu doldurun ve hangi modeli kullanmak istediğinizi seçin.")

    secilen_model = st.selectbox("Model Seç:", list(modeller.keys()))

    col1, col2, col3 = st.columns(3)
    with col1:
        cp      = st.selectbox("Göğüs Ağrısı Tipi (cp)", [0, 1, 2, 3],
                               help="0=Tipik Angina, 1=Atipik, 2=Non-anginal, 3=Asemptomatik")
        thalach = st.slider("Maks. Kalp Atış Hızı (thalach)", 70, 210, 150)
        exang   = st.selectbox("Egzersize Bağlı Anjina (exang)", [0, 1],
                               help="0=Hayır, 1=Evet")
    with col2:
        oldpeak = st.slider("ST Depresyonu (oldpeak)", 0.0, 6.0, 1.0, step=0.1)
        ca      = st.selectbox("Floroskopi Damar Sayısı (ca)", [0, 1, 2, 3])
        chol    = st.slider("Kolesterol (chol)", 100, 400, 240)
    with col3:
        thal    = st.selectbox("Talasemi (thal)", [1, 2, 3],
                               help="1=Normal, 2=Sabit Kusur, 3=Geri Döndürülebilir Kusur")

    if st.button("🔍 Tahmin Et", type="primary"):
        girdi = pd.DataFrame([[cp, oldpeak, ca, thal, thalach, exang, chol]],
                             columns=SECILEN)

        df_full_dummy = pd.DataFrame(
            np.zeros((1, 13)),
            columns=df.drop('target', axis=1).columns
        )
        for k in SECILEN:
            df_full_dummy[k] = girdi[k].values

        df_scaled = pd.DataFrame(
            scaler.transform(df_full_dummy),
            columns=df_full_dummy.columns
        )[SECILEN]

        model = modeller[secilen_model]
        tahmin    = model.predict(df_scaled)[0]
        olasilik  = model.predict_proba(df_scaled)[0]

        st.divider()
        if tahmin == 1:
            st.error(f"⚠️ **Kalp Hastalığı Riski TESPİT EDİLDİ**")
        else:
            st.success(f"✅ **Kalp Hastalığı Riski TESPİT EDİLMEDİ**")

        col1, col2, col3 = st.columns(3)
        col1.metric("Sağlıklı Olasılığı",  f"{olasilik[0]*100:.1f}%")
        col2.metric("Hasta Olasılığı",     f"{olasilik[1]*100:.1f}%")
        col3.metric("Kullanılan Model",    secilen_model)

        fig, ax = plt.subplots(figsize=(5, 3))
        ax.bar(['Sağlıklı', 'Hasta'], olasilik,
               color=['#1565C0', '#C62828'], alpha=0.8)
        ax.set_ylim([0, 1])
        ax.set_ylabel('Olasılık')
        ax.set_title('Tahmin Olasılıkları')
        for i, v in enumerate(olasilik):
            ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

st.divider()
st.caption("Kalp Hastalığı Tahmin Sistemi | Cleveland Heart Disease Dataset | 2026")
