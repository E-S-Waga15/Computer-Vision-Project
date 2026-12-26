from functools import lru_cache
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .vision import glyph, glyph_fit, binary, CELL, FONT_DIR

AR = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"


SIZE = 28                       # ضلع الوصف المطبّع
DOT_AREA, DOT_MISSING = 0.22, 0.03
DOT_SHAPE = 0.5                 # وزن شكل النقاط (يفصل ت عن ث)
FONTS = ["arial", "arialbd", "tahoma", "tahomabd", "segoeui", "segoeuib", "calibri", "calibrib",
         "times", "timesbd", "micross", "simpo", "NotoNaskhArabic-Regular", "NotoSansArabic-Regular"]


def _fit(mask, soft=1.0):
    """يقص الحبر ويضعه وسط مربع SIZE مع الحفاظ على النسبة، ثم ينعّم ويطبّع (NCC)."""
    out = np.zeros((SIZE, SIZE), "f")
    x, y, w, h = cv.boundingRect(mask)
    if not w or not h:
        return out.ravel()
    k = (SIZE - 4) / max(w, h)
    nw, nh = max(1, round(w * k)), max(1, round(h * k))
    out[(SIZE - nh) // 2:(SIZE - nh) // 2 + nh, (SIZE - nw) // 2:(SIZE - nw) // 2 + nw] = cv.resize(
        mask[y:y + h, x:x + w], (nw, nh), interpolation=cv.INTER_LINEAR)
    out = cv.GaussianBlur(out, (0, 0), soft).ravel()
    out -= out.mean()
    return out / max(1e-6, np.linalg.norm(out))


def parts(mask):
    """وصف الخلية: (الحرف كاملاً + جسمه لحاله)، ونسبة أبعاد الجسم، ومكان وحجم النقاط."""
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    empty = np.zeros(3 * SIZE * SIZE, "f"), 1.0, np.zeros(2, "f")
    if n < 2:
        return empty
    height, width = mask.shape
    k = 1 + stats[1:, 4].argmax()
    keep = [k]
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if i == k or area < 3:
            continue
        # بقايا حرف من خلية مجاورة: قطعة صغيرة ملتصقة بحافة الخلية
        if (x == 0 or y == 0 or x + w == width or y + h == height) and abs(centers[i, 0] - centers[k, 0]) > width * 0.3:
            continue
        keep.append(i)
    lut = np.zeros(n, "uint8")
    lut[keep] = 255
    whole = lut[labels]                                       # أسرع من np.isin
    body = (labels == k).astype("uint8") * 255
    w, h = stats[k, 2:4]
    size = max(w, h, 1)
    dots = np.zeros(2, "f")                                  # [فوق, تحت] نسبةً لحجم الجسم
    for i in keep[1:]:
        dots[int(centers[i, 1] > centers[k, 1])] += np.sqrt(stats[i, 4]) / size
    marks = ((labels > 0) & (whole > 0) & (body == 0)).astype("uint8") * 255   # شكل النقاط: 2 عريض، 3 مثلث
    return np.r_[_fit(whole) * 0.70, _fit(body) * 0.64, _fit(marks, 1.2) * DOT_SHAPE], w / h, dots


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
    """قوالب مولّدة من ملفات الخطوط، مع نسخ مبلورة ورفيعة وسميكة لتحاكي الكاميرا."""
    refs, letters, seen = [], [], set()
    kernel = np.ones((2, 2), np.uint8)
    for f in FONTS:
        face = arabic_font(f, 24)
        if face.getname() in seen:                           # خط غير موجود: رجع البديل نفسه
            continue
        seen.add(face.getname())
        for index, ch in enumerate(AR):
            a = 255 - render(ch, f)
            clean = binary(a)
            low = cv.resize(cv.resize(a, (20, 20), interpolation=cv.INTER_AREA), (40, 40))   # خلية صغيرة/بعيدة
            variants = [clean, binary(low), binary(cv.GaussianBlur(a, (0, 0), 1.0)),
                        cv.dilate(clean, kernel), cv.erode(clean, np.ones((2, 1), np.uint8))]
            for v in variants:
                refs.append(parts(v[2:-2, 2:-2]))
                letters.append(index)
    vectors, ratios, dots = map(np.float32, zip(*refs))
    letters = np.array(letters)
    order = np.argsort(letters, kind="stable")               # نجمع قوالب كل حرف متجاورة
    return vectors[order], ratios[order], dots[order], np.searchsorted(letters[order], np.arange(len(AR)))


def read_ar(mask):
    r, c = np.array(mask.shape) // CELL
    cells = mask.reshape(r, CELL, c, CELL).transpose(0, 2, 1, 3)
    # Trim two pixels from each edge to keep grid lines out of the glyph mask.
    items = [parts(a[2:-2, 2:-2]) for row in cells for a in row]
    vectors, widths, dots = map(np.float32, zip(*items))
    ref, ratios, marks, starts = bank()
    score = vectors @ ref.T                                  # NCC: كل خلية مع كل القوالب
    score -= 0.08 * np.minimum(1.0, np.abs(widths[:, None] - ratios))
    for side in (0, 1):                                      # اختلاف النقاط فوق/تحت
        d, m = dots[:, side, None], marks[:, side]
        score -= DOT_AREA * np.minimum(0.6, np.abs(d - m))
        score -= DOT_MISSING * ((d > 0.02) != (m > 0.02))
    return np.maximum.reduceat(score, starts, axis=1).reshape(r, c, len(AR))


def label_ar(bar, text, x, y, color):
    im = Image.fromarray(bar)
    ImageDraw.Draw(im).text(
        (x, y - 21), shape(text), font=arabic_font("arial", 20), fill=color
    )
    bar[:] = np.asarray(im)
