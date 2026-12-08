"""Universal interactive AI chatbot for DermAI Studio.

Answers ANY user question:
1. If an OpenAI-compatible API key is provided (env, secrets, or sidebar),
   uses full LLM chat completions with awareness of the user's current scan.
2. Without an API key, combines:
   - Rich dermatology & skincare knowledge base (all 7 classes + Grad-CAM + active scan)
   - Technical project Q&A (CLAHE, BlackHat, MobileNetV2, EfficientNetB0, Grad-CAM)
   - Safe AST math expression evaluator
   - Live Turkish/English Wikipedia knowledge lookup for arbitrary general topics
   - Natural conversational responses
"""

from __future__ import annotations

import ast
import datetime
import operator
import os
import re
from typing import Any, Optional
import urllib.parse

import requests

from disease_info import CLASS_NAMES, DISEASE_CLASSES

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval_math(expr: str) -> Optional[float]:
    """Safely evaluate basic arithmetic expressions via AST."""
    cleaned = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", ".")
    if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s%]+", cleaned):
        return None
    if not any(ch in cleaned for ch in "+-*/%"):
        return None
    try:
        node = ast.parse(cleaned, mode="eval").body
        def _eval(n: ast.AST) -> float:
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return float(n.value)
            if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
                return float(_SAFE_OPS[type(n.op)](_eval(n.left), _eval(n.right)))
            if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
                return float(_SAFE_OPS[type(n.op)](_eval(n.operand)))
            raise ValueError("Unsupported AST node")
        return _eval(node)
    except Exception:
        return None


def _wikipedia_lookup(query: str) -> Optional[str]:
    """Search Turkish Wikipedia (then English) for general-knowledge questions."""
    clean_q = re.sub(
        r"\b(nedir|kimdir|ne demek|hakkında bilgi|anlat|açıkla|what is|who is|tell me about)\b",
        "",
        query,
        flags=re.IGNORECASE,
    ).strip(" ?.!:,")
    if len(clean_q) < 2:
        return None

    headers = {"User-Agent": "DermAI-Educational-Chatbot/1.0"}
    for lang in ("tr", "en"):
        try:
            search_url = f"https://{lang}.wikipedia.org/w/api.php"
            resp = requests.get(
                search_url,
                params={
                    "action": "opensearch",
                    "search": clean_q,
                    "limit": 1,
                    "namespace": 0,
                    "format": "json",
                },
                headers=headers,
                timeout=4,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            if len(data) >= 2 and data[1]:
                title = data[1][0]
                encoded_title = urllib.parse.quote(title.replace(" ", "_"))
                sum_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{encoded_title}"
                sum_resp = requests.get(sum_url, headers=headers, timeout=4)
                if sum_resp.status_code == 200:
                    sdata = sum_resp.json()
                    extract = sdata.get("extract", "").strip()
                    page_url = sdata.get("content_urls", {}).get("desktop", {}).get("page", "")
                    if extract:
                        source_note = f"\n\n*(Kaynak: Wikipedia — [{title}]({page_url}))*" if page_url else ""
                        return f"**{title}**\n\n{extract}{source_note}"
        except Exception:
            continue
    return None


def _build_scan_context_summary(scan_context: Optional[dict[str, Any]]) -> str:
    """Format the latest skin analysis result for chatbot grounding."""
    if not scan_context or not scan_context.get("top3"):
        return "Henüz bir cilt görüntüsü analiz edilmedi."
    top3 = scan_context["top3"]
    lines = ["Kullanıcının son cilt görüntüsü analiz sonuçları:"]
    for rank, item in enumerate(top3, start=1):
        lines.append(
            f"{rank}. {item['name_tr']} ({item['name_en']}): %{item['final_prob'] * 100:.1f} "
            f"(Görsel Model: %{item['visual_prob'] * 100:.1f})"
        )
    user_info = scan_context.get("user_context", {})
    if user_info:
        lines.append(f"Kullanıcı ön bilgi formu: {user_info}")
    return "\n".join(lines)


def _offline_dermatology_and_general_reply(
    user_message: str,
    scan_context: Optional[dict[str, Any]],
) -> str:
    """Intelligent local & web-assisted fallback capable of answering diverse topics."""
    msg = user_message.strip()
    lower = msg.lower()

    # 1. Math expressions
    math_res = _safe_eval_math(msg)
    if math_res is not None:
        if math_res.is_integer():
            return f"Hesaplama sonucu: **{int(math_res)}**"
        return f"Hesaplama sonucu: **{math_res:.4f}**"

    # 2. Greetings / small talk
    if re.fullmatch(r"(merhaba|selam|slm|hey|hi|hello|günaydın|iyi akşamlar|nasılsın)[!?\.\s]*", lower):
        return (
            "Merhaba! Ben DermAI Çok Amaçlı Asistanıyım. Bana **cilt hastalıkları**, "
            "**yüklediğiniz görüntünün analiz sonucu**, **Grad-CAM / görüntü işleme teknikleri** "
            "veya **günlük/genel kültür, bilim, teknoloji, matematik** dahil aklınızdaki her şeyi "
            "sorabilirsiniz. Size nasıl yardımcı olabilirim?"
        )

    if any(k in lower for k in ("saat kaç", "bugün günlerden", "tarih ne")):
        now = datetime.datetime.now().strftime("%d.%m.%Y %H:%M")
        return f"Şu anki sistem tarihi ve saati: **{now}**"

    # 3. Questions about the user's current scan / result
    if any(k in lower for k in ("sonuç", "sonucum", "analiz", "tahmin", "ne çıktı", "bende ne var", "görüntü")):
        if scan_context and scan_context.get("top3"):
            top1 = scan_context["top3"][0]
            info = DISEASE_CLASSES[top1["key"]]
            return (
                f"Son analizinize göre en yüksek olasılık **%{top1['final_prob']*100:.1f}** ile "
                f"**{top1['name_tr']} ({top1['name_en']})** olarak görünüyor.\n\n"
                f"• **Açıklama:** {info['description_tr']}\n"
                f"• **Ön Bilgilendirme:** {info['pre_info_note_tr']}\n\n"
                "⚠️ *Hatırlatma: Bu sonuç yalnızca eğitim amaçlıdır, kesin teşhis için dermatoloji uzmanına danışınız.*"
            )
        return (
            "Henüz bir görüntü analizi yapılmadı. Sol menüden hazır bir örnek seçebilir veya "
            "yukarıdaki alandan kendi fotoğrafınızı yükleyip ön bilgi formunu doldurarak analiz başlatabilirsiniz."
        )

    # 4. Questions about specific skin conditions
    for key in CLASS_NAMES:
        d = DISEASE_CLASSES[key]
        kws = d["clinical_profile"]["keywords"] + [d["name_tr"].lower(), d["name_en"].lower()]
        if any(kw in lower for kw in kws):
            syms = "\n".join(f"- {s}" for s in d["symptoms_tr"])
            return (
                f"### {d['name_tr']} ({d['name_en']})\n"
                f"**DermNet Kategorisi:** `{d['dermnet_category']}`\n\n"
                f"{d['description_tr']}\n\n"
                f"**Genel Belirtiler:**\n{syms}\n\n"
                f"**Ön Bilgilendirme Notu:** {d['pre_info_note_tr']}\n\n"
                "⚠️ *Eğitim amaçlı bilgilendirmedir; tıbbi tanı yerine geçmez.*"
            )

    # 5. Technical / AI pipeline questions
    if any(k in lower for k in ("grad-cam", "gradcam", "ısı harita", "clahe", "blackhat", "inpaint", "ön işleme", "model", "mobilenet", "efficientnet")):
        return (
            "### Sistemin Teknik Mimarisi\n"
            "1. **Ön İşleme (`preprocessing.py`):** Görüntü `224x224` boyutuna getirilir. "
            "**BlackHat morfolojik filtresi + Telea Inpainting** ile kıl ve gölge parazitleri "
            "temizlenir, **Gaussian Blur** ile gürültü azaltılır ve **LAB renk uzayında CLAHE** "
            "ile lezyon/kist sınırları belirginleştirilir.\n"
            "2. **Model (`train.py`):** MobileNetV2 / EfficientNetB0 tabanlı Transfer Learning "
            "mimarisi ve Data Augmentation (döndürme, yakınlaştırma, parlaklık değişimi) kullanılır.\n"
            "3. **Klinik Füzyon (`disease_info.py`):** Kullanıcının belirttiği bölge, belirti ve süre "
            "bilgileri görsel olasılıklarla birleştirilerek teşhis hassasiyeti artırılır.\n"
            "4. **Grad-CAM (`gradcam.py`):** Son evrişim katmanının gradyanlarıyla modelin tam olarak "
            "hangi leke, kist veya kızarıklığa odaklandığı ısı haritası olarak gösterilir."
        )

    # 6. General skincare / ABCDE / doctor guidance
    if any(k in lower for k in ("abcde", "güneş kremi", "spf", "kortizon", "doktor", "ne zaman")):
        return (
            "**Dermatoloji Genel İpuçları & ABCDE Kriterleri:**\n"
            "- **A (Asimetri):** Benin iki yarısı birbirine benzemiyorsa,\n"
            "- **B (Border/Sınır):** Sınırları girintili, düzensiz veya bulanıksa,\n"
            "- **C (Color/Renk):** Tek bende birden fazla renk tonu (siyah, kahverengi, kırmızı, gri) varsa,\n"
            "- **D (Diameter/Çap):** 6 mm'den büyükse,\n"
            "- **E (Evolution/Değişim):** Boyut, şekil, renk değişimi veya kanama varsa **vakit kaybetmeden dermatoloğa başvurulmalıdır.**\n\n"
            "Ayrıca geniş spektrumlu (SPF 30-50+) güneş koruyucu kullanımı hem pigmentasyon lekeleri hem de melanom riskine karşı temel koruyucudur."
        )

    # 7. Universal General-Knowledge Fallback via Wikipedia REST API
    wiki_answer = _wikipedia_lookup(msg)
    if wiki_answer:
        return wiki_answer

    # 8. Final graceful response
    return (
        f"**\"{msg}\"** hakkında elimdeki yerel bilgi tabanında doğrudan eşleşen bir kayıt "
        "veya çevrimdışı modda ansiklopedik özet bulunamadı.\n\n"
        "💡 *İpucu:* Sol kenar çubuğundaki **Chatbot API Ayarları** bölümüne bir OpenAI (veya uyumlu Gemini/Groq/Ollama) "
        "API anahtarı girerseniz, tüm genel konularda tam kapsamlı üretken yapay zeka yanıtları alabilirsiniz. "
        "Şu anda da cilt hastalıkları, analiz sonuçları, matematik işlemleri ve ansiklopedik konuları yanıtlayabilirim!"
    )


def generate_chatbot_response(
    user_message: str,
    chat_history: list[dict[str, str]],
    scan_context: Optional[dict[str, Any]] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model_name: str = "gpt-4o-mini",
) -> str:
    """Generate a reply to ANY user prompt using LLM if configured, else smart hybrid fallback."""
    effective_key = (api_key or os.getenv("OPENAI_API_KEY") or "").strip()

    if effective_key:
        try:
            from openai import OpenAI

            client_kwargs: dict[str, Any] = {"api_key": effective_key}
            if base_url and base_url.strip():
                client_kwargs["base_url"] = base_url.strip()

            client = OpenAI(**client_kwargs)
            scan_summary = _build_scan_context_summary(scan_context)
            system_prompt = (
                "Sen yardımsever, bilgili ve nazik bir yapay zeka asistanısın. "
                "Kullanıcılar sana cilt hastalıkları, kendi yükledikleri görüntünün yapay zeka "
                "analizi hakkında soru sorabileceği gibi, bilim, yazılım, günlük hayat, yemek, "
                "tarih, matematik dahil HER KONUDA soru sorabilir. Her soruya net, doğru ve "
                "anlaşılır şekilde cevap ver. Sağlık/dermatoloji sorularında bunun eğitim amaçlı "
                "bilgilendirme olduğunu ve kesin tanı için doktora danışılması gerektiğini hatırlat.\n\n"
                f"{scan_summary}"
            )

            messages = [{"role": "system", "content": system_prompt}]
            for turn in chat_history[-10:]:
                if turn.get("role") in ("user", "assistant") and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})
            messages.append({"role": "user", "content": user_message})

            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.6,
                max_tokens=900,
            )
            content = completion.choices[0].message.content
            if content:
                return content.strip()
        except Exception as exc:
            # Gracefully fall back if API call fails (quota, invalid key, offline)
            fallback = _offline_dermatology_and_general_reply(user_message, scan_context)
            return f"{fallback}\n\n*(Not: Harici LLM bağlantısı kurulamadı: {exc})*"

    return _offline_dermatology_and_general_reply(user_message, scan_context)
