# 🔬 DermAI — Açıklanabilir Yapay Zeka (Grad-CAM) Destekli Cilt Hastalıkları Ön Analiz Sistemi

> ⚠️ **Yasal Uyarı:** *Bu uygulama yalnızca eğitim ve araştırma amaçlıdır; kesin tıbbi teşhis yerine geçmez. Herhangi bir cilt lezyonu veya sağlık sorunu için mutlaka bir dermatoloji uzmanına danışınız.*

---

## 📌 Proje Özeti

**DermAI**, DermNet / Kaggle Skin Diseases veri seti taksonomisine uygun **7 farklı dermatolojik sınıfı** analiz eden, OpenCV tabanlı ileri düzey görüntü ön işleme tekniklerini Transfer Learning (MobileNetV2 / EfficientNetB0) ve Açıklanabilir Yapay Zeka (**Grad-CAM**) ile birleştiren uçtan uca bir web uygulamasıdır.

Ayrıca kullanıcının yüklediği görsele ek olarak sunduğu **klinik ön bilgileri** (bölge, süre, kaşıntı/ağrı/pullanma vb. belirtiler) görsel model tahminleriyle birleştirerek daha isabetli sıralama üretir ve her konuda soru yanıtlayabilen **etkileşimli AI Chatbot** sunar.

---

## 🎯 Kapsanan Sınıflar (DermNet / Kaggle Uyumlu)

| # | Türkçe Sınıf Adı | İngilizce Adı | DermNet Karşılığı |
|---|---|---|---|
| 1 | **Akne ve Kist** | Acne & Cysts | Acne and Rosacea Photos |
| 2 | **Egzama** | Eczema | Eczema / Atopic Dermatitis Photos |
| 3 | **Mantar Enfeksiyonları** | Fungal Infections | Tinea Ringworm Candidiasis and other Fungal Infections |
| 4 | **Sağlıklı Cilt** | Healthy Skin | Control / Normal Skin |
| 5 | **Ben / Melanom** | Melanoma/Nevi | Melanoma Skin Cancer Nevi and Moles |
| 6 | **Göz Çevresi / Pigmentasyon Lekeleri** | Pigmentation & Xanthelasma | Light Diseases and Disorders of Pigmentation |
| 7 | **Sedef** | Psoriasis | Psoriasis pictures Lichen Planus and related diseases |

Tüm sınıflar `disease_info.py` içerisinde **Türkçe/İngilizce açıklamalar**, **genel belirtiler**, **aciliyet düzeyi** ve **ön bilgilendirme notları** ile sözlük yapısında tanımlanmıştır.

---

## 🏗️ Teknik Mimari

### 1. Görüntü Ön İşleme (`preprocessing.py`)
- **Boyutlandırma:** Görüntü `224x224` çözünürlüğüne getirilir.
- **Kıl ve Gölge Giderme:** Gri tonlamada `cv2.MORPH_BLACKHAT` morfolojik filtresi ile kıl ve ince gölge parazitleri tespit edilir, ardından `cv2.inpaint` (Telea algoritması) ile doku bozulmadan temizlenir.
- **Gürültü Azaltma:** `cv2.GaussianBlur` ile sensör parazitleri yumuşatılır.
- **Kontrast Artırma:** Görüntü `LAB` renk uzayına dönüştürülerek yalnızca parlaklık (`L`) kanalına **CLAHE** uygulanır; böylece renk tonu bozulmadan leke, plak ve kist sınırları belirginleştirilir.

### 2. Transfer Learning & Data Augmentation (`train.py`)
- **Omurga (Backbone):** `MobileNetV2` (varsayılan) veya `EfficientNetB0`.
- **Veri Artırma (Data Augmentation):** Yatay çevirme (`RandomFlip`), döndürme (`RandomRotation`), yakınlaştırma (`RandomZoom`) ve parlaklık değişimi (`RandomBrightness`).
- **Değerlendirme Çıktıları (`outputs/`):**
  - `Accuracy`, `Precision`, `Recall`, `F1-Score` metrik raporu (`metrics_report.json`)
  - Karışıklık Matrisi (`confusion_matrix.png`)
  - Eğitim & Doğrulama Loss-Accuracy grafiği (`training_history.png`)
- **Model Dağıtımı:** Eğitilen model hem `models/skin_disease_model.keras` hem de masaüstüne (`skin_disease_model.keras`) kaydedilir.

### 3. Açıklanabilir Yapay Zeka (`gradcam.py`)
- Son evrişim katmanı gradyanları üzerinden **Grad-CAM** ısı haritası üretilir ve `COLORMAP_JET` ile orijinal görüntünün üzerine bindirilir. Böylece modelin yüzdeki kist, göz kapağındaki sarı leke veya ciltteki kızarıklığın tam olarak neresine odaklandığı görselleştirilir.

### 4. Klinik Bilgi Füzyonu & Evrensel Chatbot (`app.py`, `chatbot.py`)
- **Klinik Ön Bilgi Formu:** Kullanıcının girdiği bölge, belirti, süre ve serbest metin bilgileri olasılık vektörü ile birleştirilir.
- **Evrensel AI Chatbot:** Hem yüklenen görselin sonucunu yorumlar hem de dermatoloji, teknik mimari, matematik ve genel kültür sorularına yanıt verir (isteğe bağlı OpenAI/Ollama/uyumlu API anahtarı desteği + çevrimdışı/Wikipedia hibrit motor).

---

## 📂 Proje Dizin Yapısı

```text
cilt hastalıkları/
├── app.py                  # Streamlit web arayüzü (3 sütun XAI, ön bilgi, Top-3, chatbot)
├── chatbot.py              # Çok amaçlı AI sohbet motoru
├── disease_info.py         # 7 sınıf TR/EN sözlüğü ve klinik bilgi füzyonu
├── gradcam.py              # Grad-CAM ısı haritası üretici ve bindirme modülü
├── preprocessing.py        # OpenCV (BlackHat + Inpainting + Blur + LAB CLAHE)
├── sample_generator.py     # Sunum örnekleri ve sentetik DermNet veri üreteci
├── train.py                # Transfer Learning eğitim ve metrik/grafik kayıt betiği
├── requirements.txt        # Bulut uyumlu bağımlılıklar (opencv-python-headless dahil)
├── README.md               # Proje dokümantasyonu
├── models/                 # Eğitilen model (.keras)
├── outputs/                # Confusion Matrix, Loss-Accuracy grafikleri ve metrikler
└── samples/                # Yan menü hazır sunum örnekleri
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Bağımlılıkları Yükleyin
```bash
pip install -r requirements.txt
```

### 2. Modeli Eğitin
Gerçek DermNet / Kaggle veri setiniz varsa `--data_dir` parametresiyle verebilirsiniz; belirtilmezse dahili sentetik veri seti ile otomatik eğitim yapar, grafikleri kaydeder ve modeli masaüstüne de kopyalar:
```bash
# Dahili sentetik veri ile hızlı eğitim & test
python train.py --backbone mobilenetv2 --epochs 12

# Gerçek DermNet / Kaggle klasörü ile eğitim (altında train/ ve val/ sınıf klasörleri olmalı)
python train.py --data_dir /path/to/dermnet_dataset --backbone efficientnetb0 --epochs 20
```

### 3. Streamlit Uygulamasını Başlatın
```bash
streamlit run app.py
```

---

## ☁️ Streamlit Community Cloud ile Yayınlama

1. Projeyi GitHub deposuna yükleyin (`models/skin_disease_model.keras` ve `samples/` dahil).
2. [share.streamlit.io](https://share.streamlit.io) üzerinden `app.py` dosyasını seçerek deploy edin.
3. `requirements.txt` içinde `opencv-python-headless` kullanıldığı için Linux bulut sunucularında `libGL.so.1` hatası olmadan çalışır.
4. İsteğe bağlı olarak Streamlit Secrets içerisine `OPENAI_API_KEY = "..."` ekleyerek chatbotu tam LLM modunda çalıştırabilirsiniz.
