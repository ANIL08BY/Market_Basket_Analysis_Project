# 🛒 Market Sepet Analizi ve Ürün Öneri Sistemi (Market Basket Analysis)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://anil-market-basket-analysis.streamlit.app/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-yellow)](https://huggingface.co/Anl08By/Market_Basket_Analysis_Project/tree/main)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Repository-181717?logo=github)](https://github.com/ANIL08BY/Market_Basket_Analysis_Project)

Bu proje, gerçek perakende fatura verileri üzerinde **Apriori Birliktelik Kuralları Analizi (Association Rule Mining)**, **KNN Tabanlı Sepet Benzerliği** ve **Fatura Miktar Korelasyonu** yöntemlerini birleştirerek çapraz satış (*cross-sell*), raf dizilimi ve paket kampanya kararlarını destekleyen uçtan uca bir öneri sistemidir.

---

## 🔗 Canlı Bağlantılar

- 🚀 **Canlı Uygulama (Streamlit):** [https://anil-market-basket-analysis.streamlit.app/](https://anil-market-basket-analysis.streamlit.app/)
- 🤗 **Eğitilmiş Modeller ve Kurallar (Hugging Face):** [https://huggingface.co/Anl08By/Market_Basket_Analysis_Project/tree/main](https://huggingface.co/Anl08By/Market_Basket_Analysis_Project/tree/main)
- 💻 **Kaynak Kodlar (GitHub):** [https://github.com/ANIL08BY/Market_Basket_Analysis_Project](https://github.com/ANIL08BY/Market_Basket_Analysis_Project)

---

## 🎯 Projenin Amacı ve İş Değeri

E-ticaret ve fiziksel mağazacılıkta müşterinin sepetine eklediği bir üründen yola çıkarak **"Bunu alanlar bunları da aldı"** kurgusunu veri odaklı çalıştırmak hedeflenmiştir:

1. **Apriori Birliktelik Kuralları (`mlxtend`):**
   - **Destek ($Support$):** Ürün kümesinin tüm faturalar içinde birlikte görülme sıklığı.
   - **Güven ($Confidence$):** $X$ ürününü alan müşterinin $Y$ ürününü de alma olasılığı (%50 - %70+ yüksek güven bandı).
   - **Kaldıraç ($Lift$):** İki ürünün tesadüfi satıştan kaç kat daha güçlü bir birliktelik sergilediği.
2. **KNN Tamamlayıcı Ürün Önerisi (`NearestNeighbors`):** Ürün-fatura ikili (*binary*) matrisi üzerinde kosinüs mesafesiyle aynı sepetlerde en sık buluşan komşu ürünleri listeler.
3. **Sepet Miktar Korelasyonu (`corrwith`):** Faturalardaki satın alma adetleri üzerinden birlikte artıp azalan tamamlayıcı ürünleri tespit eder.
4. **Popüler Ürün Analizi:** Kasa önü ve vitrin yerleşimi için fatura frekansı ve toplam satış payı en yüksek ürünleri sıralar.

---

## 🛠️ Veri Ön İşleme ve Metodoloji

- **Fatura Temizliği:** İptal edilen iade faturaları (`C` ile başlayan fatura numaraları), negatif/sıfır adetli kalemler, kargo/posta hizmet kalemleri (`POSTAGE`, `DOTCOM` vb.) ve eksik ürün açıklamaları veri setinden arındırılmıştır.
- **Sepet Matrisi (One-Hot / Binary Encoding):** Fatura × Ürün matrisi oluşturularak pozitif satın alma miktarları Apriori algoritmasına uygun ikili (`0/1` veya `True/False`) yapıya dönüştürülmüştür.
- **Bulut Mimarisi:** Çıkarılan sık öğe kümeleri (*frequent itemsets*), birliktelik kuralları ve KNN modelleri Hugging Face Hub üzerinde depolanmakta ve Streamlit arayüzünden dinamik filtrelerle (`confidence`, `lift`) sorgulanabilmektedir.

---

## 📂 Proje Dosya Yapısı

```text
Market_Basket_Analysis_Project/
├── app.py                                      # Streamlit interaktif çapraz satış paneli
├── Market_Basket_Analysis_with_Apriori.ipynb   # EDA, ön işleme ve Apriori modelleme süreci
├── requirements.txt                            # Gerekli Python kütüphaneleri
├── .gitignore                                  # Git takip dışı dosya kuralları
└── README.md                                   # Proje dokümantasyonu
```

### 🤗 Hugging Face Üzerinde Barındırılan Model Dosyaları
- `frequent_itemsets.joblib`: Apriori ile çıkarılan sık öğe kümeleri
- `association_rules.joblib`: `support`, `confidence` ve `lift` metriklerini içeren kurallar tablosu
- `knn_basket_model.joblib`: Ürün-fatura matrisi üzerinde eğitilmiş KNN modeli
- `popularity_products.joblib`: En çok satan popüler ürünler sıralaması
- `basket_matrix.pkl` & `item_invoice_binary_matrix.pkl`: Korelasyon ve KNN çıkarım matrisleri

---

## ⚙️ Yerel Kurulum ve Çalıştırma

Projeyi yerel ortamınızda çalıştırmak için:

```bash
# 1. Repoyu klonlayın
git clone https://github.com/ANIL08BY/Market_Basket_Analysis_Project.git
cd Market_Basket_Analysis_Project

# 2. Gerekli kütüphaneleri kurun
pip install -r requirements.txt

# 3. Uygulamayı başlatın
streamlit run app.py
```

---

## 🧰 Kullanılan Teknolojiler

- **Dil:** Python 3.12+
- **Birliktelik Kuralları & ML:** `mlxtend` (`apriori`, `association_rules`), `scikit-learn` (`NearestNeighbors`)
- **Veri İşleme:** `pandas`, `numpy`
- **Dağıtım ve Arayüz:** `streamlit`, `huggingface-hub`, `joblib`