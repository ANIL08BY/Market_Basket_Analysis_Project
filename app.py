import joblib
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub import hf_hub_download

# Sayfa yapılandırması
st.set_page_config(
    page_title="Sepet Analizi ve Ürün Öneri Sistemi",
    page_icon="🛒",
    layout="wide"
)

REPO_ID = "Anl08By/Market_Basket_Analysis_Project"
SUBFOLDER = "saved_models_mba"


def hf_dosya_indir(dosya_adi):
    """Dosyayı Hugging Face ana dizininden veya alt klasörden indirir."""
    try:
        return hf_hub_download(repo_id=REPO_ID, filename=dosya_adi)
    except Exception:
        return hf_hub_download(repo_id=REPO_ID, filename=f"{SUBFOLDER}/{dosya_adi}")


def kume_metne_cevir(kume):
    """Apriori frozenset nesnelerini okunabilir metne çevirir."""
    if isinstance(kume, (set, frozenset, list, tuple)):
        return ", ".join(sorted([str(x) for x in kume]))
    return str(kume)


@st.cache_resource(show_spinner="Sepet analizi modelleri Hugging Face üzerinden yükleniyor...")
def modelleri_yukle():
    pm = joblib.load(hf_dosya_indir("popularity_products.joblib"))
    s_kumeler = joblib.load(hf_dosya_indir("frequent_itemsets.joblib"))
    kurallar = joblib.load(hf_dosya_indir("association_rules.joblib"))
    knn_sepet = joblib.load(hf_dosya_indir("knn_basket_model.joblib"))
    sepet_matrisi = pd.read_pickle(hf_dosya_indir("basket_matrix.pkl"))
    urun_fatura_matrisi = pd.read_pickle(hf_dosya_indir("item_invoice_binary_matrix.pkl"))
    return pm, s_kumeler, kurallar, knn_sepet, sepet_matrisi, urun_fatura_matrisi


st.title("🛒 Market Sepet Analizi (Apriori & Çapraz Satış Sistemi)")
st.markdown(
    "Perakende fatura geçmişi üzerinde **Apriori Birliktelik Kuralları (`support`, `confidence`, `lift`)**, "
    "**KNN (`NearestNeighbors`)** ve **Sepet Korelasyonu (`corrwith`)** kullanılarak geliştirilen ürün öneri sistemi."
)

pm, s_kumeler, kurallar, knn_sepet, sepet_matrisi, urun_fatura_matrisi = modelleri_yukle()

st.sidebar.header("⚙️ Analiz ve Öneri Ayarları")
oneri_sayisi = st.sidebar.slider("Önerilecek Ürün Sayısı", min_value=5, max_value=15, value=5)
urun_listesi = sorted(list(urun_fatura_matrisi.index))
varsayilan_urun = (
    urun_listesi.index("WHITE HANGING HEART T-LIGHT HOLDER")
    if "WHITE HANGING HEART T-LIGHT HOLDER" in urun_listesi
    else 0
)

tab1, tab2, tab3 = st.tabs([
    "🔗 Apriori Birliktelik Kuralları",
    "🛍️ Ürün Bazlı Çapraz Satış (KNN & Korelasyon)",
    "🏆 En Çok Satan Popüler Ürünler"
])

with tab1:
    st.subheader("Apriori Algoritması — Birlikte Satın Alma Kuralları")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        min_conf = st.slider("Minimum Güven (Confidence)", min_value=0.10, max_value=0.80, value=0.40, step=0.05)
    with col_f2:
        min_lift = st.slider("Minimum Lift Değeri", min_value=1.0, max_value=20.0, value=1.5, step=0.5)

    filtreli_kurallar = kurallar[
        (kurallar["confidence"] >= min_conf) & (kurallar["lift"] >= min_lift)
    ].copy()

    filtreli_kurallar["Sepetteki Ürün(ler)"] = filtreli_kurallar["antecedents"].apply(kume_metne_cevir)
    filtreli_kurallar["Önerilen Ürün(ler)"] = filtreli_kurallar["consequents"].apply(kume_metne_cevir)

    gosterim_kurallar = filtreli_kurallar[[
        "Sepetteki Ürün(ler)", "Önerilen Ürün(ler)", "support", "confidence", "lift"
    ]].rename(columns={
        "support": "Destek (Support)",
        "confidence": "Güven (Confidence)",
        "lift": "Lift Katsayısı"
    })
    gosterim_kurallar["Destek (Support)"] = gosterim_kurallar["Destek (Support)"].round(4)
    gosterim_kurallar["Güven (Confidence)"] = gosterim_kurallar["Güven (Confidence)"].round(4)
    gosterim_kurallar["Lift Katsayısı"] = gosterim_kurallar["Lift Katsayısı"].round(2)

    st.caption(f"Filtreye uyan toplam **{len(gosterim_kurallar)}** güçlü birliktelik kuralı bulundu.")
    st.dataframe(gosterim_kurallar.head(30), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Sepete Eklenen Ürüne Göre Tamamlayıcı Ürün Önerisi")
    secilen_urun = st.selectbox("Müşterinin sepete eklediği ürünü seçin:", urun_listesi, index=varsayilan_urun)

    # Seçilen ürünü içeren Apriori kuralları
    ilgili_kurallar = kurallar[
        kurallar["antecedents"].apply(lambda s: secilen_urun in s)
    ].copy()

    if not ilgili_kurallar.empty:
        st.markdown("#### 🎯 Apriori Kural Tabanlı Paket Önerileri")
        ilgili_kurallar["Sepetteki Kombinasyon"] = ilgili_kurallar["antecedents"].apply(kume_metne_cevir)
        ilgili_kurallar["Önerilen Ürün(ler)"] = ilgili_kurallar["consequents"].apply(kume_metne_cevir)
        ap_ozet = ilgili_kurallar[[
            "Sepetteki Kombinasyon", "Önerilen Ürün(ler)", "confidence", "lift"
        ]].head(oneri_sayisi).rename(columns={
            "confidence": "Birlikte Alınma Güveni",
            "lift": "Lift"
        })
        ap_ozet["Birlikte Alınma Güveni"] = ap_ozet["Birlikte Alınma Güveni"].round(4)
        ap_ozet["Lift"] = ap_ozet["Lift"].round(2)
        st.dataframe(ap_ozet, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🤝 KNN (Kosinüs Benzerliği) Tamamlayıcı Ürünler")
        idx = urun_fatura_matrisi.index.get_loc(secilen_urun)
        n_komsu = min(oneri_sayisi + 1, len(urun_fatura_matrisi))
        mesafeler, indeksler = knn_sepet.kneighbors([urun_fatura_matrisi.iloc[idx].values], n_neighbors=n_komsu)

        knn_df = pd.DataFrame({
            "Önerilen Tamamlayıcı Ürün": urun_fatura_matrisi.index[indeksler[0][1:]],
            "Sepet Benzerliği": np.round(1 - mesafeler[0][1:], 4),
            "Kosinüs Mesafesi": np.round(mesafeler[0][1:], 4)
        })
        st.dataframe(knn_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("#### 📈 Fatura Miktar Korelasyonu (corrwith)")
        urun_vektoru = sepet_matrisi[secilen_urun]
        korelasyon = sepet_matrisi.corrwith(urun_vektoru).dropna()
        korelasyon = korelasyon.drop(labels=[secilen_urun], errors="ignore").sort_values(ascending=False)

        kor_df = pd.DataFrame({
            "Önerilen Ürün": korelasyon.head(oneri_sayisi).index,
            "Korelasyon Skoru": korelasyon.head(oneri_sayisi).values.round(4)
        })
        st.dataframe(kor_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Kasa Önü ve Vitrin İçin En Çok Satan Ürünler")
    top_n = st.slider("Listelenecek Ürün Sayısı", min_value=5, max_value=50, value=15)
    pop_urun = pm.sort_values(by="rank", ascending=True).head(top_n).reset_index()
    pop_urun.columns = [
        "Ürün Adı", "Fatura Sayısı", "Toplam Satış Adedi",
        "Ortalama Adet", "Satış Payı (%)", "Sıra"
    ]
    pop_urun["Ortalama Adet"] = pop_urun["Ortalama Adet"].round(2)
    pop_urun["Satış Payı (%)"] = pop_urun["Satış Payı (%)"].round(4)
    pop_urun["Sıra"] = pop_urun["Sıra"].astype(int)
    st.dataframe(pop_urun, use_container_width=True, hide_index=True)
