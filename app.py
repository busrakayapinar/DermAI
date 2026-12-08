"""Streamlit web application for DermAI — Educational Skin Lesion Analysis & Chatbot."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

from chatbot import generate_chatbot_response
from disease_info import (
    BODY_LOCATION_OPTIONS,
    CLASS_NAMES,
    DISEASE_CLASSES,
    DURATION_OPTIONS,
    SYMPTOM_OPTIONS,
    get_disease_by_index,
    refine_predictions_with_context,
)
from gradcam import compute_gradcam_heatmap, overlay_gradcam
from preprocessing import preprocess_image
from sample_generator import SAMPLE_PRESETS, ensure_sample_presets

DISCLAIMER_TEXT = "⚠️ Bu uygulama yalnızca eğitim amaçlıdır, tıbbi teşhis yerine geçmez"

st.set_page_config(
    page_title="DermAI | Cilt Hastalıkları Ön Analiz & Grad-CAM",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for clean medical-educational UI
st.markdown(
    """
    <style>
    .disclaimer-banner {
        background-color: #fff3cd;
        color: #664d03;
        border: 1px solid #ffecb5;
        border-radius: 8px;
        padding: 12px 16px;
        font-weight: 600;
        text-align: center;
        margin-bottom: 14px;
        margin-top: 8px;
    }
    .pred-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #0284c7;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .pred-card-top {
        border-left-color: #0d9488;
        background: #f0fdfa;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _find_model_path() -> Optional[Path]:
    """Locate trained Keras model in ./models/ or Desktop."""
    candidates = [
        Path("models/skin_disease_model.keras"),
        Path("models/skin_disease_model.h5"),
        Path.home() / "OneDrive" / "Desktop" / "skin_disease_model.keras",
        Path.home() / "Desktop" / "skin_disease_model.keras",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


@st.cache_resource(show_spinner="Yapay zeka modeli yükleniyor...")
def load_trained_model(model_path_str: Optional[str]) -> tuple[Optional[tf.keras.Model], str]:
    """Load saved Keras model; fallback to untrained MobileNetV2 head if missing."""
    if model_path_str and Path(model_path_str).exists():
        model = tf.keras.models.load_model(model_path_str)
        return model, f"Eğitilmiş model yüklendi: `{model_path_str}`"

    # Fallback demo architecture if model file is absent on fresh cloud deploy
    try:
        from train import build_transfer_model

        fallback_model = build_transfer_model("mobilenetv2", num_classes=len(CLASS_NAMES), trainable_backbone_layers=0)
        return fallback_model, "⚠️ Kayıtlı model bulunamadı; geçici demo iskeleti yüklendi. Lütfen `python train.py` çalıştırın."
    except Exception as exc:
        return None, f"Model yüklenemedi: {exc}"


def _render_disclaimer() -> None:
    st.markdown(f'<div class="disclaimer-banner">{DISCLAIMER_TEXT}</div>', unsafe_allow_html=True)


def main() -> None:
    ensure_sample_presets("samples")

    # Top mandatory disclaimer
    _render_disclaimer()

    st.title("🔬 DermAI — Açıklanabilir Cilt Hastalıkları Ön Analiz Sistemi")
    st.caption(
        "OpenCV Morfolojik Ön İşleme (BlackHat + Inpainting + LAB CLAHE) • "
        "Transfer Learning CNN • Klinik Bilgi Füzyonu • Grad-CAM XAI • Evrensel AI Chatbot"
    )

    # Sidebar: Preset samples & Chatbot API settings
    with st.sidebar:
        st.header("🧪 Hızlı Sunum Örnekleri")
        st.write("Kendi fotoğrafınız yoksa sunum sırasında hızlı test için hazır örnek seçebilirsiniz:")
        input_mode = st.radio(
            "Görüntü Kaynağı",
            options=["Hazır Örnek Seç", "Kendi Fotoğrafımı Yükle"],
            index=0,
        )

        selected_preset_label = None
        if input_mode == "Hazır Örnek Seç":
            selected_preset_label = st.selectbox(
                "Örnek Vaka Seçimi",
                options=list(SAMPLE_PRESETS.keys()),
            )

        st.divider()
        st.header("🤖 Chatbot Ayarları (İsteğe Bağlı)")
        st.caption(
            "API anahtarı olmadan da cilt hastalıkları, analiz sonuçları, matematik ve "
            "genel ansiklopedik soruları yanıtlar. Tam LLM deneyimi için OpenAI uyumlu anahtar girebilirsiniz."
        )
        api_key_input = st.text_input("OpenAI / Uyumlu API Key", type="password", value="")
        base_url_input = st.text_input(
            "Özel Base URL (isteğe bağlı)",
            placeholder="Örn: http://localhost:11434/v1",
            value="",
        )
        llm_model_input = st.text_input("Model Adı", value="gpt-4o-mini")

        st.divider()
        model_path = _find_model_path()
        model, model_status = load_trained_model(str(model_path) if model_path else None)
        st.info(model_status)

    # Session state init
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Merhaba! Ben **DermAI Çok Amaçlı Yapay Zeka Asistanı**. "
                    "Bana yüklediğiniz cilt görüntüsünün sonucunu, dermatolojik kavramları "
                    "veya **aklına gelebilecek her türlü genel soruyu** sorabilirsin!"
                ),
            }
        ]
    if "last_scan_context" not in st.session_state:
        st.session_state["last_scan_context"] = None

    tab_analyze, tab_chat, tab_docs = st.tabs(
        [
            "🔬 Cilt Analizi & Klinik Ön Bilgi",
            "💬 AI Chatbot (Her Şeyi Sor)",
            "📚 Hastalık Sözlüğü & Model Metrikleri",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: IMAGE UPLOAD / PRESET + CLINICAL FORM + 3-COL XAI + TOP-3
    # ------------------------------------------------------------------
    with tab_analyze:
        image_source: Any = None
        default_loc = "Belirtilmedi / Genel"

        if input_mode == "Kendi Fotoğrafımı Yükle":
            uploaded = st.file_uploader(
                "Cilt / Yüz / Göz Çevresi Fotoğrafı Yükleyin (JPG, PNG, WEBP)",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                image_source = Image.open(uploaded).convert("RGB")
        else:
            preset_meta = SAMPLE_PRESETS[selected_preset_label]
            preset_path = Path("samples") / preset_meta["filename"]
            if preset_path.exists():
                image_source = preset_path
                default_loc = preset_meta["default_location"]

        # Patient / User Clinical Information Field (Improves Prediction)
        with st.expander(
            "📝 Teşhis Hassasiyetini Artırmak İçin Klinik Ön Bilgi Verin (Önerilen)",
            expanded=True,
        ):
            st.caption(
                "Belirti, bölge ve süre bilgilerini paylaşmanız, görsel yapay zeka tahmininin "
                "klinik bağlamla birleştirilerek daha isabetli sonuç üretmesini sağlar."
            )
            c1, c2 = st.columns(2)
            with c1:
                loc_index = BODY_LOCATION_OPTIONS.index(default_loc) if default_loc in BODY_LOCATION_OPTIONS else 0
                body_location = st.selectbox("Lezyonun Bulunduğu Bölge", BODY_LOCATION_OPTIONS, index=loc_index)
                duration = st.selectbox("Şikayet Süresi", DURATION_OPTIONS, index=0)
            with c2:
                symptoms = st.multiselect("Eşlik Eden Belirtiler", SYMPTOM_OPTIONS)
                col_chk1, col_chk2 = st.columns(2)
                with col_chk1:
                    cholesterol_history = st.checkbox("Kolesterol / Lipid Yüksekliği Öyküsü")
                with col_chk2:
                    sun_exposure = st.checkbox("Yoğun Güneş Maruziyeti")

            extra_notes = st.text_area(
                "Ek Açıklama / Gözleminiz (İsteğe bağlı)",
                placeholder="Örn: 'Göz kapağımın iç köşesinde 6 aydır sarımsı leke var' veya 'Yüzümde ağrılı şişlik/kist çıktı'...",
                height=72,
            )

        user_context = {
            "location": body_location,
            "symptoms": symptoms,
            "duration": duration,
            "notes": extra_notes,
            "cholesterol_history": cholesterol_history,
            "sun_exposure": sun_exposure,
        }

        if image_source is None:
            st.info("Analiz başlatmak için bir fotoğraf yükleyin veya sol menüden hazır örnek seçin.")
        elif model is None:
            st.error("Model yüklenemediği için tahmin çalıştırılamıyor.")
        else:
            prep = preprocess_image(image_source, target_size=(224, 224))
            original_rgb = prep["original_resized"]
            preprocessed_rgb = prep["preprocessed_rgb"]
            model_input = prep["model_input"]

            # Inference & Grad-CAM
            heatmap, target_idx, raw_probs = compute_gradcam_heatmap(model, model_input)
            refined_probs, context_reasons = refine_predictions_with_context(raw_probs, user_context)

            # Recompute Grad-CAM targeting the top context-refined class so explanation aligns
            top_refined_idx = int(np.argmax(refined_probs))
            if top_refined_idx != target_idx:
                heatmap, _, _ = compute_gradcam_heatmap(model, model_input, class_index=top_refined_idx)
            gradcam_overlay = overlay_gradcam(original_rgb, heatmap, alpha=0.42)

            st.subheader("🖼️ Görsel İşleme ve Açıklanabilir Yapay Zeka (XAI)")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.image(original_rgb, caption="1. Orijinal Görüntü (224x224)", use_container_width=True)
            with col2:
                st.image(
                    preprocessed_rgb,
                    caption="2. Ön İşleme Uygulanmış (BlackHat+Inpaint + Blur + LAB CLAHE)",
                    use_container_width=True,
                )
            with col3:
                st.image(
                    gradcam_overlay,
                    caption="3. Grad-CAM Isı Haritası (Modelin Odaklandığı Bölge)",
                    use_container_width=True,
                )

            st.divider()
            st.subheader("📊 En Olası 3 Tahmin ve Ön Bilgilendirme")

            if context_reasons:
                st.success(
                    "Klinik ön bilgileriniz modele entegre edildi. Etkilenen sınıflar: "
                    + " | ".join(context_reasons)
                )

            top3_indices = np.argsort(refined_probs)[::-1][:3]
            top3_payload = []

            for rank, cls_idx in enumerate(top3_indices, start=1):
                info = get_disease_by_index(int(cls_idx))
                final_p = float(refined_probs[cls_idx])
                visual_p = float(raw_probs[cls_idx])
                top3_payload.append(
                    {
                        "key": info["key"],
                        "name_tr": info["name_tr"],
                        "name_en": info["name_en"],
                        "final_prob": final_p,
                        "visual_prob": visual_p,
                    }
                )

                card_cls = "pred-card pred-card-top" if rank == 1 else "pred-card"
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <h4 style="margin:0 0 6px 0;">#{rank} — {info['name_tr']} ({info['name_en']}) • <strong>%{final_p*100:.1f}</strong></h4>
                        <p style="margin:0 0 4px 0; font-size:0.9rem; color:#475569;">
                            Görsel CNN Olasılığı: %{visual_p*100:.1f} | Klinik Bilgi Sonrası Skor: %{final_p*100:.1f} |
                            Aciliyet: <strong>{info['urgency_tr']}</strong>
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.progress(min(max(final_p, 0.0), 1.0))

                with st.expander(f"ℹ️ {info['name_tr']} — Açıklama, Belirtiler ve Ön Bilgilendirme", expanded=(rank == 1)):
                    st.write(f"**Türkçe Açıklama:** {info['description_tr']}")
                    st.write(f"**English Description:** {info['description_en']}")
                    b_col1, b_col2 = st.columns(2)
                    with b_col1:
                        st.markdown("**Genel Belirtiler (TR):**")
                        for s in info["symptoms_tr"]:
                            st.markdown(f"- {s}")
                    with b_col2:
                        st.markdown("**Common Symptoms (EN):**")
                        for s in info["symptoms_en"]:
                            st.markdown(f"- {s}")
                    st.info(f"**Ön Bilgilendirme Notu:** {info['pre_info_note_tr']}")

            st.session_state["last_scan_context"] = {
                "top3": top3_payload,
                "user_context": user_context,
            }

    # ------------------------------------------------------------------
    # TAB 2: UNIVERSAL AI CHATBOT
    # ------------------------------------------------------------------
    with tab_chat:
        st.subheader("💬 DermAI Evrensel Sohbet Asistanı")
        st.caption(
            "Son analiz sonucunuz, cilt sağlığı, görüntü işleme/Grad-CAM teknikleri veya "
            "bilim, teknoloji, matematik ve genel kültür dahil **her konuda** soru sorabilirsiniz."
        )

        # Quick suggestion chips
        q_cols = st.columns(3)
        quick_prompt = None
        if q_cols[0].button("🔍 Son analiz sonucumu yorumla"):
            quick_prompt = "Son analiz sonucumu detaylı yorumlar mısın?"
        if q_cols[1].button("🧠 Grad-CAM ve CLAHE nasıl çalışır?"):
            quick_prompt = "Grad-CAM ve LAB CLAHE ön işleme bu projede nasıl çalışıyor?"
        if q_cols[2].button("☀️ ABCDE ben kriterleri nelerdir?"):
            quick_prompt = "Ben ve melanom takibinde ABCDE kriterleri nelerdir?"

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        typed_prompt = st.chat_input("Herhangi bir sorunuzu yazın (cilt sağlığı veya başka bir konu)...")
        active_prompt = quick_prompt or typed_prompt

        if active_prompt:
            st.session_state["chat_history"].append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Yanıt hazırlanıyor..."):
                    reply = generate_chatbot_response(
                        user_message=active_prompt,
                        chat_history=st.session_state["chat_history"][:-1],
                        scan_context=st.session_state.get("last_scan_context"),
                        api_key=api_key_input or os.getenv("OPENAI_API_KEY"),
                        base_url=base_url_input,
                        model_name=llm_model_input or "gpt-4o-mini",
                    )
                st.markdown(reply)

            st.session_state["chat_history"].append({"role": "assistant", "content": reply})

    # ------------------------------------------------------------------
    # TAB 3: CLASS DICTIONARY & TRAINING METRICS
    # ------------------------------------------------------------------
    with tab_docs:
        st.subheader("📚 Geniş Kapsamlı Cilt Hastalıkları Sözlüğü (7 Sınıf)")
        for key in CLASS_NAMES:
            d = DISEASE_CLASSES[key]
            with st.expander(f"{d['name_tr']} ({d['name_en']}) — {d['dermnet_category']}"):
                st.write(f"**TR:** {d['description_tr']}")
                st.write(f"**EN:** {d['description_en']}")
                st.write("**Ön Bilgilendirme (TR):**", d["pre_info_note_tr"])
                st.write("**Guidance Note (EN):**", d["pre_info_note_en"])

        st.divider()
        st.subheader("📈 Model Eğitim Metrikleri ve Grafikler")
        metrics_file = Path("outputs/metrics_report.json")
        if metrics_file.exists():
            mdata = json.loads(metrics_file.read_text(encoding="utf-8"))
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Accuracy", f"{mdata['accuracy']*100:.2f}%")
            mc2.metric("Precision", f"{mdata['precision_weighted']*100:.2f}%")
            mc3.metric("Recall", f"{mdata['recall_weighted']*100:.2f}%")
            mc4.metric("F1-Score", f"{mdata['f1_score_weighted']*100:.2f}%")

            p_col1, p_col2 = st.columns(2)
            cm_img = Path("outputs/confusion_matrix.png")
            hist_img = Path("outputs/training_history.png")
            if hist_img.exists():
                p_col1.image(str(hist_img), caption="Loss & Accuracy Eğitim Grafiği", use_container_width=True)
            if cm_img.exists():
                p_col2.image(str(cm_img), caption="Confusion Matrix (Karışıklık Matrisi)", use_container_width=True)
        else:
            st.info("Henüz eğitim raporu bulunamadı. Metrik ve grafikleri üretmek için `python train.py` çalıştırın.")

    # Bottom mandatory disclaimer
    _render_disclaimer()


if __name__ == "__main__":
    main()
