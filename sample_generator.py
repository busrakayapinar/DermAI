"""Sample & synthetic dermatological image generator.

Creates realistic 224x224+ demo images for the 7 skin classes (including fine hair
and shadow artifacts so BlackHat + Inpainting and CLAHE enhancements are clearly
demonstrable in the UI), and supports generating a structured DermNet-like
training/validation directory when an external dataset is not supplied.
"""

from __future__ import annotations

from pathlib import Path
import random
import cv2
import numpy as np

from disease_info import CLASS_NAMES

SAMPLE_PRESETS: dict[str, dict[str, str]] = {
    "Göz Çevresi Lekesi (Ksantelazma)": {
        "filename": "goz_lekesi_ksantelazma.png",
        "class_key": "pigmentation_xanthelasma",
        "default_location": "Göz Çevresi",
    },
    "Yüz Kisti ve Akne (Acne & Cysts)": {
        "filename": "yuz_kisti_akne.png",
        "class_key": "acne_and_cysts",
        "default_location": "Yüz / Yanak / Alın / Çene",
    },
    "Egzama Kızarıklığı (Eczema)": {
        "filename": "egzama_kizariklik.png",
        "class_key": "eczema",
        "default_location": "Kol / Bacak Kıvrımları (Dirsek/Diz)",
    },
    "Mantar Enfeksiyonu (Ringworm)": {
        "filename": "mantar_halka.png",
        "class_key": "fungal_infections",
        "default_location": "Gövde / Kasık / Kıvrım Bölgeleri",
    },
    "Sedef Plağı (Psoriasis)": {
        "filename": "sedef_plak.png",
        "class_key": "psoriasis",
        "default_location": "Kol / Bacak Kıvrımları (Dirsek/Diz)",
    },
    "Şüpheli Ben / Melanom (Melanoma/Nevi)": {
        "filename": "ben_melanom.png",
        "class_key": "melanoma_nevi",
        "default_location": "Sırt / Göğüs",
    },
    "Sağlıklı Cilt (Healthy Skin)": {
        "filename": "saglikli_cilt.png",
        "class_key": "healthy_skin",
        "default_location": "Belirtilmedi / Genel",
    },
}


def _create_skin_base(size: int, rng: np.random.Generator) -> np.ndarray:
    """Create natural varied skin tone canvas with subtle pore texture."""
    # Base RGB skin tones ranging from fair to medium-olive
    base_r = int(rng.integers(195, 232))
    base_g = int(base_r - rng.integers(32, 52))
    base_b = int(base_g - rng.integers(18, 36))

    img = np.zeros((size, size, 3), dtype=np.float32)
    img[:, :, 0] = base_r
    img[:, :, 1] = base_g
    img[:, :, 2] = base_b

    # Smooth lighting gradient (subtle shadow)
    yy, xx = np.mgrid[0:size, 0:size]
    grad = ((xx - size * rng.uniform(0.3, 0.7)) / size) * rng.uniform(-18, 18)
    grad += ((yy - size * rng.uniform(0.3, 0.7)) / size) * rng.uniform(-14, 14)
    img += grad[:, :, None]

    # Fine skin grain
    noise = rng.normal(0, 3.8, size=(size, size, 3))
    img = np.clip(img + noise, 20, 248).astype(np.uint8)
    return img


def _add_fine_hairs(img: np.ndarray, rng: np.random.Generator, count: int = 8) -> np.ndarray:
    """Overlay thin dark hair strands to test BlackHat + Inpainting removal."""
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(count):
        x1 = int(rng.integers(10, w - 10))
        y1 = int(rng.integers(10, h - 10))
        angle = rng.uniform(0, 2 * np.pi)
        length = int(rng.integers(24, 68))
        x2 = int(np.clip(x1 + np.cos(angle) * length, 0, w - 1))
        y2 = int(np.clip(y1 + np.sin(angle) * length, 0, h - 1))
        cx = int(np.clip((x1 + x2) // 2 + rng.integers(-12, 13), 0, w - 1))
        cy = int(np.clip((y1 + y2) // 2 + rng.integers(-12, 13), 0, h - 1))
        pts = np.array([[x1, y1], [cx, cy], [x2, y2]], dtype=np.int32)
        cv2.polylines(out, [pts], isClosed=False, color=(38, 28, 24), thickness=1, lineType=cv2.LINE_AA)
    return out


def generate_synthetic_lesion(class_key: str, seed: int | None = None, size: int = 256) -> np.ndarray:
    """Generate a single synthetic RGB dermatology image for a given class."""
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    img = _create_skin_base(size, rng)

    cx = int(size * rng.uniform(0.36, 0.64))
    cy = int(size * rng.uniform(0.36, 0.64))

    if class_key == "acne_and_cysts":
        # Larger inflamed cyst + surrounding papules/pustules
        cyst_r = int(rng.integers(20, 34))
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), cyst_r + 12, (190, 68, 62), -1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), cyst_r, (175, 45, 45), -1, cv2.LINE_AA)
        img = cv2.addWeighted(overlay, 0.58, img, 0.42, 0)
        # Central pustular / cystic highlight
        cv2.circle(img, (cx - 2, cy - 2), max(5, cyst_r // 3), (236, 212, 168), -1, cv2.LINE_AA)
        for _ in range(int(rng.integers(4, 9))):
            px = int(np.clip(cx + rng.integers(-65, 66), 20, size - 20))
            py = int(np.clip(cy + rng.integers(-65, 66), 20, size - 20))
            pr = int(rng.integers(5, 11))
            cv2.circle(img, (px, py), pr + 3, (192, 76, 70), -1, cv2.LINE_AA)
            if py_rng.random() > 0.4:
                cv2.circle(img, (px, py), max(2, pr // 2), (240, 224, 185), -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        img = _add_fine_hairs(img, rng, count=6)

    elif class_key == "eczema":
        # Diffuse irregular erythematous patches + dry scaling dots
        mask = np.zeros((size, size), dtype=np.float32)
        for _ in range(7):
            rx = int(np.clip(cx + rng.integers(-45, 46), 30, size - 30))
            ry = int(np.clip(cy + rng.integers(-45, 46), 30, size - 30))
            ax1 = int(rng.integers(20, 48))
            ax2 = int(rng.integers(16, 40))
            ang = int(rng.integers(0, 180))
            cv2.ellipse(mask, (rx, ry), (ax1, ax2), ang, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        mask = np.clip(mask, 0, 1)[:, :, None]
        red_layer = np.zeros_like(img, dtype=np.float32)
        red_layer[:, :, 0] = 202
        red_layer[:, :, 1] = 88
        red_layer[:, :, 2] = 84
        img = np.clip(img * (1 - 0.52 * mask) + red_layer * (0.52 * mask), 0, 255).astype(np.uint8)
        # Dry crusty/scaly speckles
        for _ in range(45):
            sx = int(np.clip(cx + rng.integers(-58, 59), 5, size - 5))
            sy = int(np.clip(cy + rng.integers(-58, 59), 5, size - 5))
            cv2.circle(img, (sx, sy), int(rng.integers(1, 3)), (225, 198, 186), -1)
        img = _add_fine_hairs(img, rng, count=7)

    elif class_key == "fungal_infections":
        # Classic annular ring with active scaly red border and central clearing
        outer_r = int(rng.integers(46, 68))
        inner_r = int(outer_r * rng.uniform(0.60, 0.72))
        overlay = img.copy()
        cv2.circle(overlay, (cx, cy), outer_r, (186, 64, 58), -1, cv2.LINE_AA)
        img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
        # Central clearing slightly paler than border
        clear_overlay = _create_skin_base(size, rng)
        clear_mask = np.zeros((size, size), dtype=np.float32)
        cv2.circle(clear_mask, (cx, cy), inner_r, 1.0, -1)
        clear_mask = cv2.GaussianBlur(clear_mask, (19, 19), 0)[:, :, None]
        img = np.clip(img * (1 - 0.85 * clear_mask) + clear_overlay * (0.85 * clear_mask), 0, 255).astype(np.uint8)
        # Active scaly border dots along ring circumference
        for deg in range(0, 360, 10):
            rad = np.deg2rad(deg)
            rr = int((outer_r + inner_r) / 2 + rng.integers(-3, 4))
            bx = int(np.clip(cx + np.cos(rad) * rr, 4, size - 4))
            by = int(np.clip(cy + np.sin(rad) * rr, 4, size - 4))
            cv2.circle(img, (bx, by), int(rng.integers(2, 4)), (226, 200, 188), -1)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = _add_fine_hairs(img, rng, count=6)

    elif class_key == "pigmentation_xanthelasma":
        # Periorbital eye contour + yellowish xanthelasma plaques & pigment macules
        eye_cx, eye_cy = size // 2, size // 2 - 12
        # Subtle eyelid crease arc
        cv2.ellipse(img, (eye_cx, eye_cy), (68, 26), 0, 195, 345, (148, 110, 96), 2, cv2.LINE_AA)
        cv2.ellipse(img, (eye_cx, eye_cy + 8), (52, 18), 0, 15, 165, (158, 120, 106), 1, cv2.LINE_AA)
        # Eye region representation (closed or soft iris hint)
        cv2.ellipse(img, (eye_cx, eye_cy + 4), (42, 13), 0, 0, 360, (186, 148, 134), -1, cv2.LINE_AA)
        cv2.ellipse(img, (eye_cx, eye_cy + 4), (42, 13), 0, 0, 360, (92, 66, 56), 2, cv2.LINE_AA)

        # Yellowish lipid plaques (xanthelasma) near inner canthus / upper lid
        px = eye_cx - 42 + int(rng.integers(-6, 7))
        py = eye_cy - 10 + int(rng.integers(-5, 6))
        plaque_mask = np.zeros((size, size), dtype=np.float32)
        cv2.ellipse(plaque_mask, (px, py), (19, 10), -18, 0, 360, 1.0, -1)
        cv2.ellipse(plaque_mask, (px + 10, py + 24), (15, 8), 12, 0, 360, 0.9, -1)
        plaque_mask = cv2.GaussianBlur(plaque_mask, (9, 9), 0)[:, :, None]
        yellow_plaque = np.zeros_like(img, dtype=np.float32)
        yellow_plaque[:, :, 0] = 242
        yellow_plaque[:, :, 1] = 212
        yellow_plaque[:, :, 2] = 118
        img = np.clip(img * (1 - 0.78 * plaque_mask) + yellow_plaque * (0.78 * plaque_mask), 0, 255).astype(np.uint8)
        # Subtle surrounding hyperpigmentation patch
        cv2.ellipse(img, (eye_cx + 38, eye_cy + 36), (26, 14), 10, 0, 360, (162, 122, 98), -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (3, 3), 0)

    elif class_key == "psoriasis":
        # Sharply demarcated salmon-red plaque with silvery-white thick scales
        pts = []
        base_r = int(rng.integers(42, 62))
        for deg in range(0, 360, 24):
            rad = np.deg2rad(deg)
            r = base_r + int(rng.integers(-9, 10))
            pts.append([int(cx + np.cos(rad) * r), int(cy + np.sin(rad) * r)])
        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(img, [poly], (188, 56, 56), lineType=cv2.LINE_AA)
        # Silvery-white overlapping scale plates inside plaque
        for _ in range(28):
            sx = int(np.clip(cx + rng.integers(-base_r + 10, base_r - 10), 10, size - 10))
            sy = int(np.clip(cy + rng.integers(-base_r + 10, base_r - 10), 10, size - 10))
            ax = int(rng.integers(6, 16))
            ay = int(rng.integers(4, 11))
            ang = int(rng.integers(0, 180))
            cv2.ellipse(img, (sx, sy), (ax, ay), ang, 0, 360, (238, 236, 234), -1, cv2.LINE_AA)
            cv2.ellipse(img, (sx, sy), (ax, ay), ang, 0, 360, (205, 198, 195), 1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = _add_fine_hairs(img, rng, count=5)

    elif class_key == "melanoma_nevi":
        # Asymmetric, multi-tonal dark brown/black pigmented lesion with irregular border
        pts = []
        base_r = int(rng.integers(32, 52))
        for deg in range(0, 360, 20):
            rad = np.deg2rad(deg)
            asymmetry = 1.28 if (deg < 140) else 0.85
            r = int(base_r * asymmetry + rng.integers(-10, 12))
            pts.append([int(cx + np.cos(rad) * r), int(cy + np.sin(rad) * r)])
        poly = np.array(pts, dtype=np.int32)
        cv2.fillPoly(img, [poly], (88, 52, 38), lineType=cv2.LINE_AA)
        # Variegated internal pigment cores (dark brown, black, reddish rim)
        cv2.ellipse(img, (cx + 6, cy - 4), (base_r // 2, base_r // 3), 25, 0, 360, (42, 26, 22), -1, cv2.LINE_AA)
        cv2.ellipse(img, (cx - 10, cy + 8), (base_r // 3, base_r // 4), -15, 0, 360, (118, 68, 44), -1, cv2.LINE_AA)
        cv2.circle(img, (cx + 12, cy + 6), max(4, base_r // 6), (26, 18, 16), -1, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (5, 5), 0)
        img = _add_fine_hairs(img, rng, count=6)

    else:  # healthy_skin
        # Subtle natural variation + light vellus hairs (cleanable by preprocessing)
        img = cv2.GaussianBlur(img, (3, 3), 0)
        img = _add_fine_hairs(img, rng, count=5)

    return img


def ensure_sample_presets(samples_dir: Path | str = "samples") -> dict[str, Path]:
    """Generate default presentation preset images in `samples/` if missing."""
    target_dir = Path(samples_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    for idx, (label, meta) in enumerate(SAMPLE_PRESETS.items()):
        path = target_dir / meta["filename"]
        if not path.exists():
            rgb = generate_synthetic_lesion(meta["class_key"], seed=1000 + idx * 37, size=256)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(path), bgr)
        generated[label] = path
    return generated


def generate_synthetic_dataset(
    output_dir: Path | str = "data/synthetic_dermnet",
    train_per_class: int = 36,
    val_per_class: int = 12,
    size: int = 224,
) -> Path:
    """Create a DermNet-structured train/val folder hierarchy with synthetic images."""
    root = Path(output_dir)
    for split, count in (("train", train_per_class), ("val", val_per_class)):
        for c_idx, class_key in enumerate(CLASS_NAMES):
            cls_dir = root / split / class_key
            cls_dir.mkdir(parents=True, exist_ok=True)
            existing = list(cls_dir.glob("*.png"))
            if len(existing) >= count:
                continue
            for i in range(count):
                img_path = cls_dir / f"{class_key}_{split}_{i:03d}.png"
                if not img_path.exists():
                    seed = (0 if split == "train" else 50000) + c_idx * 1000 + i
                    rgb = generate_synthetic_lesion(class_key, seed=seed, size=size)
                    cv2.imwrite(str(img_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return root


if __name__ == "__main__":
    ensure_sample_presets("samples")
    print("Sample presets created in ./samples")
