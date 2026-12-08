"""Comprehensive dermatology class definitions and clinical context fusion.

Aligned with DermNet / Kaggle Skin Diseases dataset categories.
Provides bilingual (Turkish & English) descriptions, symptoms,
preliminary guidance notes, and clinical context adjustment logic.
"""

from __future__ import annotations

from typing import Any
import numpy as np

CLASS_NAMES: list[str] = [
    "acne_and_cysts",
    "eczema",
    "fungal_infections",
    "healthy_skin",
    "melanoma_nevi",
    "pigmentation_xanthelasma",
    "psoriasis",
]

DISEASE_CLASSES: dict[str, dict[str, Any]] = {
    "acne_and_cysts": {
        "index": 0,
        "name_tr": "Akne ve Kist",
        "name_en": "Acne & Cysts",
        "dermnet_category": "Acne and Rosacea Photos",
        "urgency_tr": "Orta (İltihaplı/nodüler lezyonlarda dermatolog önerilir)",
        "description_tr": (
            "Kıl foliküllerinin ve yağ (sebase) bezlerinin aşırı sebum, ölü deri "
            "hücreleri ve bakterilerle tıkanması sonucu oluşan komedon, papül, püstül "
            "ve derin kistik lezyonları kapsar. Genellikle yüz, sırt ve göğüste görülür."
        ),
        "description_en": (
            "Inflammatory disorder of the pilosebaceous unit characterized by "
            "comedones, papules, pustules, nodules, and deeper cysts caused by "
            "excess sebum, follicular hyperkeratinization, and bacterial proliferation."
        ),
        "symptoms_tr": [
            "Siyah ve beyaz noktalar (açık/kapalı komedonlar)",
            "Kızarık, hassas şişlikler (papül) veya iltihaplı sivilceler (püstül)",
            "Deri altında sert, ağrılı kist veya nodüller",
            "Bölgesel yağlanma artışı ve akne sonrası iz/leke eğilimi",
        ],
        "symptoms_en": [
            "Open and closed comedones (blackheads and whiteheads)",
            "Erythematous papules and pus-filled pustules",
            "Deep, tender subcutaneous nodules or cysts",
            "Excess facial/truncal oiliness and post-inflammatory marks",
        ],
        "pre_info_note_tr": (
            "Lezyonları sıkmak veya patlatmak derin doku hasarına, enfeksiyonun "
            "yayılmasına ve kalıcı skar (iz) oluşumuna yol açabilir. Derin, ağrılı "
            "kistler için dermatoloji uzmanına danışılması önerilir."
        ),
        "pre_info_note_en": (
            "Avoid squeezing or picking lesions, as this increases scarring and "
            "secondary infection risk. Persistent nodular or cystic acne warrants "
            "evaluation by a dermatologist."
        ),
        "clinical_profile": {
            "locations": ["Yüz / Yanak / Alın / Çene", "Sırt / Göğüs", "Boyun"],
            "symptoms": [
                "Ağrı / Hassasiyet",
                "İltihap / Akıntı / Püstül",
                "Şişlik / Deri Altı Sertlik (Nodül/Kist)",
            ],
            "durations": ["Günlerdir (Akut)", "Haftalardır", "Aylardır (Kronik)"],
            "keywords": [
                "sivilce", "akne", "kist", "komedon", "yağlı", "iltihap",
                "irin", "yüz", "çene", "alın", "acne", "cyst", "pimple",
            ],
        },
    },
    "eczema": {
        "index": 1,
        "name_tr": "Egzama",
        "name_en": "Eczema",
        "dermnet_category": "Eczema Photos / Atopic Dermatitis Photos",
        "urgency_tr": "Orta (Şiddetli kaşıntı veya enfeksiyon belirtisinde uzman görüşü)",
        "description_tr": (
            "Cilt bariyerinin zayıflaması ve bağışıklık yanıtının tetiklenmesiyle "
            "ortaya çıkan; yoğun kaşıntı, kızarıklık, kuruluk ve zaman zaman "
            "kabarcıklanma ile seyreden inflamatuar bir deri durumudur."
        ),
        "description_en": (
            "A chronic relapsing inflammatory skin condition (including atopic and "
            "contact dermatitis) marked by skin barrier dysfunction, intense "
            "pruritus, erythema, dryness, and scaling."
        ),
        "symptoms_tr": [
            "Şiddetli kaşıntı (özellikle geceleri artabilir)",
            "Kuru, kızarık ve hassas cilt yamaları",
            "İnce pullanma, çatlama veya sızıntılı küçük kabarcıklar",
            "Kronik kaşınmaya bağlı deride kalınlaşma (likenifikasyon)",
        ],
        "symptoms_en": [
            "Intense pruritus (itching)",
            "Erythematous, dry, and sensitive patches",
            "Fine scaling, fissuring, or small weeping vesicles",
            "Skin thickening (lichenification) in chronic areas",
        ],
        "pre_info_note_tr": (
            "Parfümsüz yoğun nemlendiriciler ve ılık su kullanımı cilt bariyerini "
            "destekleyebilir. Yeni bir kozmetik/deterjan teması varsa not edilmelidir; "
            "sarı kabuklanma enfeksiyon işareti olabileceğinden doktora başvurulmalıdır."
        ),
        "pre_info_note_en": (
            "Frequent fragrance-free emollients and gentle cleansing help restore "
            "the skin barrier. Identify potential contact triggers and consult a "
            "physician if oozing or crusting worsens."
        ),
        "clinical_profile": {
            "locations": [
                "El / Bilek / Parmaklar",
                "Kol / Bacak Kıvrımları (Dirsek/Diz)",
                "Yüz / Yanak / Alın / Çene",
                "Boyun",
                "Göz Çevresi",
            ],
            "symptoms": [
                "Kaşıntı",
                "Kuruluk / Pullanma / Kabuklanma",
                "Kızarıklık / Döküntü",
            ],
            "durations": ["Günlerdir (Akut)", "Haftalardır", "Aylardır (Kronik)"],
            "keywords": [
                "egzama", "kaşıntı", "kuruluk", "kuru", "kızarık", "alerji",
                "temas", "döküntü", "eczema", "itch", "dermatitis", "dry",
            ],
        },
    },
    "fungal_infections": {
        "index": 2,
        "name_tr": "Mantar Enfeksiyonları",
        "name_en": "Fungal Infections",
        "dermnet_category": "Tinea Ringworm Candidiasis and other Fungal Infections",
        "urgency_tr": "Orta (Doğru antifungal tedavi için hekim değerlendirmesi önerilir)",
        "description_tr": (
            "Dermatofitler veya maya mantarlarının (Tinea, Candida vb.) derinin "
            "üst tabakasında çoğalmasıyla oluşan yüzeyel enfeksiyonlardır. Sıklıkla "
            "kenarları daha belirgin ve ortası soluk halkasal (annüler) plaklar yapar."
        ),
        "description_en": (
            "Superficial cutaneous infections caused by dermatophytes or yeasts "
            "(such as Tinea corporis, Tinea pedis, or Candidiasis), often presenting "
            "as annular plaques with active scaly borders and central clearing."
        ),
        "symptoms_tr": [
            "Kenarları belirgin, hafif kabarık ve pullu halka şeklinde kızarıklık",
            "Ortası nispeten soluklaşan genişleyici lezyon (ringworm görünümü)",
            "Özellikle nemli ve kıvrım bölgelerinde kaşıntı ve yanma",
            "Deride soyulma, maserasyon veya çatlaklar",
        ],
        "symptoms_en": [
            "Well-demarcated annular erythematous plaques with scaly active borders",
            "Central clearing with outward centrifugal spread",
            "Pruritus and burning, especially in warm moist skin folds",
            "Peeling, maceration, or interdigital fissuring",
        ],
        "pre_info_note_tr": (
            "Bölgeyi kuru ve temiz tutmak, havlu veya kişisel eşyaları paylaşmamak "
            "bulaşmayı azaltır. Mantar enfeksiyonları egzamayla karışabilir; bilinçsiz "
            "kortizonlu krem kullanımı mantarı yayabileceğinden hekim muayenesi önemlidir."
        ),
        "pre_info_note_en": (
            "Keep affected areas clean and dry and avoid sharing towels. Because "
            "topical steroids can worsen fungal infections (tinea incognito), "
            "confirmed diagnosis before treatment is essential."
        ),
        "clinical_profile": {
            "locations": [
                "El / Bilek / Parmaklar",
                "Ayak / Ayak Parmak Arası",
                "Gövde / Kasık / Kıvrım Bölgeleri",
                "Boyun",
                "Saçlı Deri",
            ],
            "symptoms": [
                "Kaşıntı",
                "Kuruluk / Pullanma / Kabuklanma",
                "Kızarıklık / Döküntü",
            ],
            "durations": ["Haftalardır", "Aylardır (Kronik)"],
            "keywords": [
                "mantar", "halka", "kaşıntı", "soyulma", "ayak", "kasık",
                "tırnak", "nem", "fungal", "ringworm", "tinea", "candida",
            ],
        },
    },
    "healthy_skin": {
        "index": 3,
        "name_tr": "Sağlıklı Cilt",
        "name_en": "Healthy Skin",
        "dermnet_category": "Normal / Healthy Skin (Control Class)",
        "urgency_tr": "Düşük (Rutin cilt bakımı ve güneş koruması önerilir)",
        "description_tr": (
            "Belirgin bir inflamatuar döküntü, şüpheli pigment düzensizliği, kistik "
            "lezyon veya aktif enfeksiyon bulgusu içermeyen normal deri görünümüdür."
        ),
        "description_en": (
            "Normal skin appearance without prominent inflammatory plaques, "
            "suspicious pigmented atypia, cystic lesions, or active infectious signs."
        ),
        "symptoms_tr": [
            "Homojen cilt tonu ve bütünlüğü bozulmamış epidermis",
            "Aktif kızarıklık, pullanma veya belirgin lezyon yokluğu",
            "Normal gözenek ve doku yapısı",
        ],
        "symptoms_en": [
            "Even skin tone with intact epidermal barrier",
            "Absence of active erythema, scaling, or suspicious lesions",
            "Uniform texture and normal pore distribution",
        ],
        "pre_info_note_tr": (
            "Görüntüde belirgin bir patoloji saptanmasa bile fiziksel olarak "
            "hissedilen bir ağrı, yeni çıkan bir ben veya geçmeyen kaşıntı varsa "
            "bir sağlık profesyoneline danışılmalıdır. Düzenli SPF kullanımı önerilir."
        ),
        "pre_info_note_en": (
            "Even when visual imaging looks normal, persistent tactile symptoms, "
            "pain, or new changing spots warrant in-person clinical evaluation. "
            "Daily broad-spectrum sunscreen is recommended."
        ),
        "clinical_profile": {
            "locations": ["Belirtilmedi / Genel"],
            "symptoms": ["Belirti Yok / Rutin Kontrol"],
            "durations": ["Belirtilmedi"],
            "keywords": [
                "normal", "sağlıklı", "temiz", "kontrol", "sorun yok",
                "healthy", "clear", "routine",
            ],
        },
    },
    "melanoma_nevi": {
        "index": 4,
        "name_tr": "Ben / Melanom",
        "name_en": "Melanoma/Nevi",
        "dermnet_category": "Melanoma Skin Cancer Nevi and Moles",
        "urgency_tr": "Yüksek (Dermoskopik muayene için dermatolog randevusu önerilir)",
        "description_tr": (
            "Melanosit hücrelerinden köken alan iyi huylu benler (nevüs) ile "
            "erken tanı açısından kritik öneme sahip melanom gibi pigmente lezyonları "
            "kapsar. ABCDE kriterleri (Asimetri, Sınır düzensizliği, Renk çeşitliliği, "
            "Çap >6mm, Değişim) değerlendirmede temeldir."
        ),
        "description_en": (
            "Pigmented melanocytic lesions encompassing benign nevi (moles) and "
            "malignant melanoma. Clinical triage relies on the ABCDE criteria "
            "(Asymmetry, Border irregularity, Color variation, Diameter >6mm, Evolution)."
        ),
        "symptoms_tr": [
            "Asimetrik şekil ve girintili-çıkıntılı belirsiz sınırlar",
            "Tek bir lezyonda birden fazla renk tonu (kahverengi, siyah, kırmızı, gri)",
            "Son haftalarda/aylarda boyut, şekil veya renk değişimi",
            "Kanama, kabuklanma veya çevre dokudan farklı ('çirkin ördek yavrusu') görünüm",
        ],
        "symptoms_en": [
            "Asymmetric shape and irregular or poorly defined borders",
            "Variegated pigmentation (multiple shades of brown, black, or red)",
            "Recent evolution in size, shape, elevation, or color",
            "Spontaneous bleeding, ulceration, or 'ugly duckling' appearance",
        ],
        "pre_info_note_tr": (
            "Pigmente lezyonlarda görsel yapay zeka kesinlikle dermoskopik muayenenin "
            "yerini tutamaz. Özellikle büyüyen, şekli değişen, çok renkli veya kanayan "
            "benler için gecikmeden dermatoloji uzmanına başvurulmalıdır."
        ),
        "pre_info_note_en": (
            "Visual AI cannot replace dermoscopy or biopsy. Any changing, "
            "asymmetric, multi-colored, or bleeding mole should be evaluated "
            "promptly by a board-certified dermatologist."
        ),
        "clinical_profile": {
            "locations": [
                "Sırt / Göğüs",
                "Kol / Bacak Kıvrımları (Dirsek/Diz)",
                "Yüz / Yanak / Alın / Çene",
                "Gövde / Kasık / Kıvrım Bölgeleri",
                "Boyun",
            ],
            "symptoms": [
                "Renk Değişimi / Asimetrik Ben",
                "Kanama / Ülserasyon",
            ],
            "durations": ["Aylardır (Kronik)", "Yıllardır Var / Yeni Değişti"],
            "keywords": [
                "ben", "melanom", "siyah", "kahverengi", "leke", "asimetrik",
                "büyüyor", "değişti", "kanama", "mole", "nevus", "melanoma", "abcde",
            ],
        },
    },
    "pigmentation_xanthelasma": {
        "index": 5,
        "name_tr": "Göz Çevresi / Pigmentasyon Lekeleri",
        "name_en": "Pigmentation & Xanthelasma",
        "dermnet_category": "Light Diseases and Disorders of Pigmentation / Xanthelasma",
        "urgency_tr": "Düşük-Orta (Ksantelazma durumunda lipid profili kontrolü önerilir)",
        "description_tr": (
            "Göz kapağı çevresinde sarımsı kolesterol/lipid birikimi (ksantelazma) "
            "ile melazma, güneş lekesi veya post-inflamatuar hiperpigmentasyon gibi "
            "melanin dağılım bozukluklarını kapsar."
        ),
        "description_en": (
            "Disorders of cutaneous pigmentation including melasma, solar lentigines, "
            "post-inflammatory hyperpigmentation, and periorbital xanthelasma "
            "(yellowish lipid-laden plaques near the eyelids)."
        ),
        "symptoms_tr": [
            "Göz kapakları iç köşesinde sarımsı, yumuşak veya hafif kabarık plaklar (ksantelazma)",
            "Yanak, alın veya üst dudakta kahverengi/grimsi simetrik lekeler (melazma)",
            "Güneş maruziyetiyle koyulaşan sınırları belirgin pigment alanları",
            "Genellikle kaşıntısız ve ağrısız renk farklılıkları",
        ],
        "symptoms_en": [
            "Soft yellowish plaques on upper or lower eyelids (xanthelasma)",
            "Symmetric brown or gray-brown patches on cheeks or forehead (melasma)",
            "Sun-darkened hyperpigmented macules",
            "Usually asymptomatic without significant itching or pain",
        ],
        "pre_info_note_tr": (
            "Göz çevresinde sarımsı plaklar (ksantelazma) görüldüğünde kan yağı "
            "(kolesterol/trigliserid) düzeylerinin kontrolü için dahiliye veya "
            "dermatolojiye başvurulması faydalıdır. Pigment lekelerinde güneş koruyucu kritiktir."
        ),
        "pre_info_note_en": (
            "Periorbital xanthelasma can be associated with elevated blood lipids; "
            "checking a fasting lipid panel is advisable. Broad-spectrum UV/visible "
            "light protection is essential for hyperpigmentation."
        ),
        "clinical_profile": {
            "locations": [
                "Göz Çevresi",
                "Yüz / Yanak / Alın / Çene",
                "El / Bilek / Parmaklar",
            ],
            "symptoms": [
                "Sarımsı Plak / Göz Kapağı Lekesi",
                "Renk Değişimi / Asimetrik Ben",
            ],
            "durations": ["Aylardır (Kronik)", "Yıllardır Var / Yeni Değişti"],
            "keywords": [
                "göz", "göz kapağı", "ksantelazma", "sarı", "leke", "pigment",
                "melazma", "güneş lekesi", "kolesterol", "xanthelasma", "eyelid",
                "pigmentation", "melasma",
            ],
        },
    },
    "psoriasis": {
        "index": 6,
        "name_tr": "Sedef",
        "name_en": "Psoriasis",
        "dermnet_category": "Psoriasis pictures Lichen Planus and related diseases",
        "urgency_tr": "Orta (Eklem ağrısı veya yaygın plaklarda dermatolog takibi gerekir)",
        "description_tr": (
            "Bağışıklık sisteminin deri hücre döngüsünü hızlandırması sonucu oluşan, "
            "keskin sınırlı kızarık zemin üzerinde gümüş-beyaz kalın pullanmalarla "
            "karakterize kronik inflamatuar bir hastalıktır. Bulaşıcı değildir."
        ),
        "description_en": (
            "A chronic immune-mediated inflammatory skin disease causing rapid "
            "epidermal turnover, presenting as sharply demarcated erythematous plaques "
            "covered with silvery-white micaceous scales. It is non-contagious."
        ),
        "symptoms_tr": [
            "Keskin sınırlı kırmızı plaklar üzerinde gümüş-beyaz kalın kepeklenme/pullanma",
            "Özellikle diz, dirsek, saçlı deri ve bel bölgesinde simetrik yerleşim",
            "Tırnaklarda çukurlaşma (yüksük tırnak) veya kalınlaşma",
            "Bazen kaşıntı, çatlama ve eşlik eden eklem sertliği",
        ],
        "symptoms_en": [
            "Well-demarcated erythematous plaques with thick silvery-white scales",
            "Symmetric involvement of elbows, knees, scalp, and lower back",
            "Nail pitting, discoloration, or subungual hyperkeratosis",
            "Occasional pruritus, fissuring, or associated joint stiffness",
        ],
        "pre_info_note_tr": (
            "Sedef hastalığı kesinlikle bulaşıcı değildir. Kabukları zorla koparmak "
            "kanamaya (Auspitz bulgusu) ve yeni plak oluşumuna (Koebner fenomeni) yol "
            "açabilir. Eklem ağrısı eşlik ediyorsa mutlaka dermatoloji/romatolojiye başvurun."
        ),
        "pre_info_note_en": (
            "Psoriasis is non-contagious. Forcefully picking scales can trigger "
            "bleeding and new plaques at trauma sites. Report any joint pain or "
            "stiffness to a specialist for psoriatic arthritis screening."
        ),
        "clinical_profile": {
            "locations": [
                "Kol / Bacak Kıvrımları (Dirsek/Diz)",
                "Saçlı Deri",
                "Sırt / Göğüs",
                "El / Bilek / Parmaklar",
            ],
            "symptoms": [
                "Kuruluk / Pullanma / Kabuklanma",
                "Kızarıklık / Döküntü",
                "Kaşıntı",
            ],
            "durations": ["Aylardır (Kronik)", "Yıllardır Var / Yeni Değişti"],
            "keywords": [
                "sedef", "gümüş", "kepek", "plak", "dirsek", "diz", "saçlı deri",
                "pullanma", "psoriasis", "silvery", "scale", "plaque",
            ],
        },
    },
}

BODY_LOCATION_OPTIONS: list[str] = [
    "Belirtilmedi / Genel",
    "Yüz / Yanak / Alın / Çene",
    "Göz Çevresi",
    "Saçlı Deri",
    "Boyun",
    "Sırt / Göğüs",
    "Kol / Bacak Kıvrımları (Dirsek/Diz)",
    "El / Bilek / Parmaklar",
    "Ayak / Ayak Parmak Arası",
    "Gövde / Kasık / Kıvrım Bölgeleri",
]

SYMPTOM_OPTIONS: list[str] = [
    "Kaşıntı",
    "Ağrı / Hassasiyet",
    "Kuruluk / Pullanma / Kabuklanma",
    "Kızarıklık / Döküntü",
    "İltihap / Akıntı / Püstül",
    "Şişlik / Deri Altı Sertlik (Nodül/Kist)",
    "Sarımsı Plak / Göz Kapağı Lekesi",
    "Renk Değişimi / Asimetrik Ben",
    "Kanama / Ülserasyon",
    "Belirti Yok / Rutin Kontrol",
]

DURATION_OPTIONS: list[str] = [
    "Belirtilmedi",
    "Günlerdir (Akut)",
    "Haftalardır",
    "Aylardır (Kronik)",
    "Yıllardır Var / Yeni Değişti",
]


def get_disease_by_index(index: int) -> dict[str, Any]:
    """Return disease metadata dict for a class index (0..6)."""
    class_key = CLASS_NAMES[index]
    info = dict(DISEASE_CLASSES[class_key])
    info["key"] = class_key
    return info


def refine_predictions_with_context(
    raw_probs: np.ndarray,
    user_context: dict[str, Any] | None,
) -> tuple[np.ndarray, list[str]]:
    """Fuse visual CNN probabilities with patient-reported clinical metadata.

    Uses a transparent multiplicative likelihood weighting (prior * likelihood)
    so strong clinical clues (body location, symptoms, duration, free-text notes)
    help disambiguate visually similar lesions while preserving visual evidence.

    Returns:
        refined_probs: Normalized probability vector of shape (num_classes,).
        notes: Human-readable Turkish explanations of applied clinical boosts.
    """
    probs = np.asarray(raw_probs, dtype=np.float64).copy()
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum()

    if not user_context:
        return probs, []

    location = str(user_context.get("location", "Belirtilmedi / Genel"))
    selected_symptoms: list[str] = list(user_context.get("symptoms", []))
    duration = str(user_context.get("duration", "Belirtilmedi"))
    notes_text = str(user_context.get("notes", "")).lower().strip()
    cholesterol_history = bool(user_context.get("cholesterol_history", False))
    sun_exposure = bool(user_context.get("sun_exposure", False))

    has_any_context = (
        location != "Belirtilmedi / Genel"
        or len(selected_symptoms) > 0
        or duration != "Belirtilmedi"
        or len(notes_text) > 0
        or cholesterol_history
        or sun_exposure
    )
    if not has_any_context:
        return probs, []

    likelihood = np.ones(len(CLASS_NAMES), dtype=np.float64)
    reasons: list[str] = []

    for idx, key in enumerate(CLASS_NAMES):
        profile = DISEASE_CLASSES[key]["clinical_profile"]
        name_tr = DISEASE_CLASSES[key]["name_tr"]
        matched_factors: list[str] = []

        if location != "Belirtilmedi / Genel" and location in profile["locations"]:
            likelihood[idx] *= 1.45
            matched_factors.append(f"bölge uyumu ({location})")

        symptom_matches = [s for s in selected_symptoms if s in profile["symptoms"]]
        if symptom_matches:
            # Cap symptom multiplier so clinical context assists rather than overrides.
            mult = min(2.4, 1.0 + 0.42 * len(symptom_matches))
            likelihood[idx] *= mult
            matched_factors.append(f"belirti uyumu ({', '.join(symptom_matches[:2])})")

        if duration != "Belirtilmedi" and duration in profile["durations"]:
            likelihood[idx] *= 1.22
            matched_factors.append(f"süre uyumu ({duration})")

        if notes_text:
            kw_hits = [kw for kw in profile["keywords"] if kw in notes_text]
            if kw_hits:
                likelihood[idx] *= min(1.8, 1.0 + 0.25 * len(kw_hits))
                matched_factors.append(f"açıklama anahtar kelimeleri ({', '.join(kw_hits[:2])})")

        if key == "pigmentation_xanthelasma" and cholesterol_history:
            likelihood[idx] *= 1.55
            matched_factors.append("kolesterol/lipid öyküsü")

        if key in ("melanoma_nevi", "pigmentation_xanthelasma") and sun_exposure:
            likelihood[idx] *= 1.25
            matched_factors.append("yoğun güneş maruziyeti")

        if key == "healthy_skin" and len(selected_symptoms) > 0 and "Belirti Yok / Rutin Kontrol" not in selected_symptoms:
            likelihood[idx] *= 0.45

        if matched_factors:
            reasons.append(f"**{name_tr}**: {', '.join(matched_factors)}")

    refined = probs * likelihood
    refined /= refined.sum()
    return refined, reasons
