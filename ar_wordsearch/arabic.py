from functools import lru_cache
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .vision import glyph, glyph_fit, binary, CELL, FONT_DIR

AR = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


def parts(mask):
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    body, ratio = glyph(mask)
    fit, _ = glyph_fit(mask)
    full = cv.resize(mask, (24, 24), interpolation=cv.INTER_AREA).astype("f").ravel()
    vector = np.r_[body * 0.55, fit * 0.55, full / max(1, np.linalg.norm(full)) * 0.63]
    dots = 0
    if n > 1:
        k = 1 + stats[1:, 4].argmax()
        for i in range(1, n):
            if i == k or stats[i, 4] < 2:
                continue
            w, h = stats[i, 2:4]
            number = 2 if w / h > 1.55 else 1
            dots += number if centers[i, 1] < centers[k, 1] else -number
    return vector, ratio, dots


def arabic_font(name, size):
    """يحمّل خطاً يدعم العربية: خط ويندوز (arial/tahoma) إن وُجد، وإلا DejaVu المرفق."""
    from pathlib import Path

    candidates = [name + ".ttf", name]
    for folder in ["/usr/share/fonts", "C:/Windows/Fonts"]:
        candidates += [str(p) for p in Path(folder).rglob(name + ".ttf")]
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    bundled = "DejaVuSans-Bold.ttf" if name.endswith("bd") else "DejaVuSans.ttf"
    return ImageFont.truetype(str(FONT_DIR / bundled), size)


def shape(text):
    """يوصل الحروف العربية ويرتبها من اليمين لليسار عند غياب محرك raqm في Pillow.

    يستعمل arabic-reshaper و python-bidi إن كانا مثبتين (اختياري)، وإلا يرجع النص كما هو.
    """
    from PIL import features

    if features.check("raqm"):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        return get_display(arabic_reshaper.reshape(text))
    except ImportError:
        return text


def render(ch, font, size=40):
    im = Image.new("L", (size, size))
    face = arabic_font(font, int(size * 0.61))
    d = ImageDraw.Draw(im)
    x, y, u, v = d.textbbox((0, 0), ch, font=face)
    d.text(((size - u - x) / 2, (size - y - v) / 2), ch, font=face, fill=255)
    return np.array(im)


@lru_cache(None)
def bank():
    refs = []
    for dx in [0, 0.5]:
        for f in ["arial", "tahoma", "arialbd", "tahomabd",
                      "NotoNaskhArabic-Regular", "NotoSansArabic-Regular"]:
            for ch in AR:
                a = cv.warpAffine(
                    render(ch, f), np.float32([[1, 0, dx], [0, 1, dx]]), (40, 40)
                )
                refs.append(parts(binary(255 - a)[2:-2, 2:-2]))
    return tuple(map(np.float32, zip(*refs)))


def read_ar(mask):
    r, c = np.array(mask.shape) // CELL
    cells = mask.reshape(r, CELL, c, CELL).transpose(0, 2, 1, 3)
    items = [parts(a[2:-2, 2:-2]) for row in cells for a in row]
    vectors, widths, dots = map(np.float32, zip(*items))
    ref, ratios, counts = bank()
    body = vectors @ ref.T - 0.05 * np.abs(widths[:, None] - ratios)
    score = body - 0.14 * np.minimum(2, np.abs(dots[:, None] - counts))
    return score.reshape(r, c, -1, len(AR)).max(2)


def label_ar(bar, text, x, y, color):
    im = Image.fromarray(bar)
    ImageDraw.Draw(im).text(
        (x, y - 21), shape(text), font=arabic_font("arial", 20), fill=color
    )
    bar[:] = np.asarray(im)
