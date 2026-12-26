"""vision.py: كشف الشبكة، تصحيح المنظور، وقراءة الحروف (Classical CV فقط).

الفكرة بالمختصر (تشبيه): الورقة المائلة مثل صورة لوح خشبي مصوّر من الجانب.
1) detect()  : نفتّش عن "إطار" يحتوي صفوفاً وأعمدة منتظمة من الحبر.
2) warp()    : نبسط الورقة على الطاولة (Perspective Warp) فتصير الخلايا مربعات.
3) read()    : نقارن كل خلية بـ "أختام" الحروف (Templates) ونأخذ الأقرب.

الأدوات: OpenCV + NumPy فقط. مكتبة Pillow تُستعمل لرسم قوالب الحروف من ملفات
الخطوط (مسموح من الأستاذ) ولا تقرأ أي نص.
"""

import string
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CELL = 40                         # حجم الخلية بعد الـ Warp (بكسل)
ABC = string.ascii_uppercase
GLYPH = 24                        # الحرف يُوحَّد إلى صورة 24x24
FONT_DIR = Path(__file__).parent / "fonts"

# خطوط ويندوز (تُستعمل إن وُجدت) + خطوط مرفقة مع المشروع (متوفرة دائماً).
SYSTEM_FONTS = ["arialbd", "verdanab", "tahomabd", "calibrib", "arial", "consolab"]
BUNDLED_FONTS = [
    "LiberationSans-Bold.ttf",
    "LiberationSans-Regular.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans.ttf",
    "Carlito-Bold.ttf",
    "LiberationMono-Bold.ttf",
]
# أوزان المقارنة: شكل الحرف + عقوبة صغيرة لاختلاف نسبة العرض/الارتفاع.
ASPECT_STRETCH = 0.28
ASPECT_FIT = 0.10



# ----------------------------------------------------------------------------
# 1) هندسة: الزوايا، الـ Warp، والـ Threshold
# ----------------------------------------------------------------------------
def corners(rows, cols):
    """زوايا المستطيل الهدف بعد التصحيح: (0,0) (W,0) (W,H) (0,H)."""
    return np.float32([[0, 0], [cols, 0], [cols, rows], [0, rows]]) * CELL


def warp(gray, quad, rows, cols):
    """Perspective Warp: يحوّل الرباعي المائل quad إلى مستطيل rows x cols خلية.

    يعيد الصورة المصححة ومصفوفة الـ Homography H (معكوسها يرجعنا للصورة الأصلية).
    """
    H = cv.getPerspectiveTransform(quad, corners(rows, cols))
    return cv.warpPerspective(gray, H, (cols * CELL, rows * CELL)), H


def binary(gray, adaptive=True):
    """يفصل الحبر (255) عن الورق (0).

    Adaptive: يقارن كل بكسل بمتوسط جيرانه، فيتحمل الظل وعدم تجانس الإضاءة.
    Otsu    : عتبة واحدة للصورة كلها (للمقارنة في التجارب فقط).
    """
    if adaptive:
        return cv.adaptiveThreshold(
            gray, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 31, 14
        )
    return cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]


def period(profile):
    """يقدّر عدد الصفوف/الأعمدة من Projection Profile (مجموع الحبر على كل خط).

    تشبيه: نعدّ "دقّات الساعة". إذا تكرر الحبر 12 مرة عبر العرض فعندنا 12 عموداً.
    نجرب دورات من 8 إلى 16 ونختار أقوى تطابق مع موجة cos.
    يعيد (قوة التطابق، عدد الدورات).
    """
    x = (np.arange(len(profile)) + 0.5) / len(profile)
    return max(
        (float(-np.dot(profile, np.cos(2 * np.pi * n * x)) / (profile.sum() + 1)), n)
        for n in range(8, 17)
    )


def _inner(mask):
    """يقص شريط الإطار الأسود: الصفوف/الأعمدة التي معظمها حبر من كل جهة هي الإطار."""
    h, w = mask.shape
    fr = (mask > 0).mean(1)
    fc = (mask > 0).mean(0)
    top = 0
    while top < h // 3 and fr[top] > 0.5:
        top += 1
    bot = h
    while bot > 2 * h // 3 and fr[bot - 1] > 0.5:
        bot -= 1
    left = 0
    while left < w // 3 and fc[left] > 0.5:
        left += 1
    right = w
    while right > 2 * w // 3 and fc[right - 1] > 0.5:
        right -= 1
    return mask[top:bot, left:right]


def detect(gray, hard=False):
    """يبحث عن إطار الشبكة. يعيد (quad, rows, cols) أو None إذا لا توجد شبكة.

    الخطوات:
      * نصغّر الصورة (أسرع) ونستخرج Contours.
      * نحتفظ بالرباعيات المحدّبة فقط (Convex Quadrilaterals).
      * حافة الورقة أيضاً رباعي، لذلك نختار المرشح الذي فيه صفوف وأعمدة
        منتظمة من الحبر وليس الأكبر مساحة.
      * نحسّن الزوايا بدقة Sub-pixel بـ cornerSubPix.

    hard=True: محاولة أقوى للصور الصعبة (إضاءة ضعيفة/ضجيج/خلايا صغيرة):
    CLAHE يرفع التباين، تنعيم يزيل الضجيج، تكبير 1.5x يفصل الحروف،
    ثم نقص شريط الإطار قبل تقدير عدد الصفوف والأعمدة.
    """
    up = 1.5 if hard else 1.0
    if hard:
        gray = cv.createCLAHE(2.0, (8, 8)).apply(gray)
        gray = cv.GaussianBlur(gray, (0, 0), 1.0)
        gray = cv.resize(gray, None, fx=up, fy=up, interpolation=cv.INTER_CUBIC)
    scale = min(1.0, 850 / max(gray.shape))
    small = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    contours = cv.findContours(binary(small), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    best, result = 0.20, None
    for contour in sorted(contours, key=cv.contourArea, reverse=True):
        if cv.contourArea(contour) < small.size * 0.012:
            break                                    # الباقي أصغر من أن يكون شبكة
        q = cv.approxPolyDP(contour, 0.018 * cv.arcLength(contour, True), True)
        if len(q) != 4 or not cv.isContourConvex(q):
            continue
        q = q.reshape(4, 2).astype("f") / scale      # إحداثيات gray (المكبّرة إن hard)
        if cv.contourArea(q, oriented=True) < 0:     # اتجاه ثابت للزوايا
            q = q[::-1].copy()
        q = np.roll(q, -q.sum(1).argmin(), axis=0)   # أول زاوية = أعلى يسار
        cv.cornerSubPix(gray, q, (3, 3), (-1, -1), (3, 20, 0.03))
        # نصحح المرشح مؤقتاً على مربع 10x10 ونحسب دورية الحبر على المحورين
        mask = binary(warp(gray, q, 10, 10)[0])
        if hard:
            mask = _inner(mask)
            if mask.shape[0] < 80 or mask.shape[1] < 80:
                continue
        else:
            mask[:11] = mask[-11:] = 0               # نستبعد الإطار الأسود نفسه
            mask[:, :11] = mask[:, -11:] = 0
        sy, r = period(mask.sum(1))
        sx, c = period(mask.sum(0))
        cells = cv.resize(mask, (c, r), interpolation=cv.INTER_AREA)
        coverage = np.mean((cells > 6) & (cells < 120))   # نسبة الخلايا فيها حبر معقول
        score = min(sy, sx) * coverage
        if coverage > 0.72 and score > best:
            best, result = score, (q / up, r, c)     # نرجع الإحداثيات للصورة الأصلية
    return result


# ----------------------------------------------------------------------------
# 2) قراءة الحروف: Template Matching
# ----------------------------------------------------------------------------
def _largest_component(mask):
    """أكبر Connected Component بالصورة (هو الحرف). يعيد (قناع الحرف، w، h) أو None."""
    n, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    k = 1 + stats[1:, 4].argmax()
    x, y, w, h, _ = stats[k]
    return np.uint8(labels[y : y + h, x : x + w] == k) * 255, w, h


def glyph(mask):
    """وصف الحرف بطريقة "التمديد": نمدد الحرف ليملأ 24x24 (يُفقد نسبة الأبعاد).

    يعيد (متجه مطبّع طوله 576، نسبة العرض/الارتفاع).
    نسبة الأبعاد تُرجَع لنخصم منها لاحقاً (الحرف I نحيف والحرف W عريض).
    """
    found = _largest_component(mask)
    if found is None:
        return np.zeros(GLYPH * GLYPH, "f"), 0.0
    crop, w, h = found
    a = cv.resize(crop, (GLYPH, GLYPH), interpolation=cv.INTER_AREA).astype("f").ravel()
    return a / max(1.0, np.linalg.norm(a)), w / h


def glyph_fit(mask):
    """وصف الحرف بطريقة "التناسب": نصغّر الحرف مع حفظ نسبة أبعاده ونضعه بالمنتصف.

    تشبيه: نضع الحرف في إطار مربع دون أن نشدّه. الحرف I يبقى عموداً نحيفاً
    ولا يتحول إلى كتلة تشبه Z (هذا كان سبب خطأ I→Z في المثال الثاني).
    """
    found = _largest_component(mask)
    if found is None:
        return np.zeros(GLYPH * GLYPH, "f"), 0.0
    crop, w, h = found
    s = GLYPH / max(w, h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    small = cv.resize(crop, (nw, nh), interpolation=cv.INTER_AREA)
    canvas = np.zeros((GLYPH, GLYPH), "uint8")
    y0, x0 = (GLYPH - nh) // 2, (GLYPH - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = small
    a = canvas.astype("f").ravel()
    return a / max(1.0, np.linalg.norm(a)), w / h


def _letter_mask(char, face):
    """يرسم حرفاً بخط معيّن (Pillow) ويرجعه كقناع ثنائي 90x90."""
    im = Image.new("L", (90, 90))
    ImageDraw.Draw(im).text((45, 45), char, 255, font=face, anchor="mm")
    return np.uint8(np.array(im) > 127) * 255


def _serif_i():
    """الحرف I بـ "رجلين" (مثل Verdana). بعض الخطوط ترسمه هكذا فنضيف قالباً له."""
    a = np.zeros((90, 90), "uint8")
    cv.rectangle(a, (40, 20), (50, 68), 255, -1)    # الساق
    cv.rectangle(a, (30, 20), (60, 26), 255, -1)    # الرجل العلوية
    cv.rectangle(a, (30, 62), (60, 68), 255, -1)    # الرجل السفلية
    return a


def _load_faces():
    """يحمّل كل الخطوط المتاحة: خطوط ويندوز إن وُجدت ثم الخطوط المرفقة."""
    faces = []
    for name in SYSTEM_FONTS:
        try:
            faces.append(ImageFont.truetype(name + ".ttf", 48))
        except OSError:
            pass                                      # الخط غير موجود على هذا الجهاز
    bold = None
    for file in BUNDLED_FONTS:
        try:
            face = ImageFont.truetype(str(FONT_DIR / file), 48)
        except OSError:
            continue
        faces.append(face)
        if file == "DejaVuSans-Bold.ttf":
            bold = face                               # نستعمله لعائلة I بالأرجل
    return faces, bold


@lru_cache(None)
def templates():
    """بنك القوالب (Templates) لكل الأحرف A..Z من خطوط متعددة.

    الترتيب: عائلة خط كاملة (26 حرفاً) ثم عائلة أخرى... لذلك reshape(..., 26) بـ read().
    يعيد أربع مصفوفات: متجهات التمديد، نسبها، متجهات التناسب، نسبها.
    """
    faces, bold = _load_faces()
    stretch, fit = [], []

    def add(mask):
        stretch.append(glyph(mask))
        fit.append(glyph_fit(mask))

    for face in faces:
        for char in ABC:
            add(_letter_mask(char, face))
    if bold is not None:                              # عائلة فيها I بأرجل
        for char in ABC:
            add(_serif_i() if char == "I" else _letter_mask(char, bold))
    for font in [0, 2, 3, 4]:                         # خطوط OpenCV (Hershey)
        for char in ABC:
            im = np.zeros((90, 90), "uint8")
            cv.putText(im, char, (7, 68), font, 2, 255, 4)
            add(im)
    vs, ws = zip(*stretch)
    vf, wf = zip(*fit)
    return tuple(np.float32(a) for a in (vs, ws, vf, wf))


def read(mask, aspect=True):
    """يقرأ كل خلايا الشبكة. mask = الشبكة بعد الـ Warp (حبر=255).

    يعيد مصفوفة الدرجات شكلها (rows, cols, 26): درجة التشابه مع كل حرف.
    نجمع وصفين للحرف (تمديد + تناسب) ونأخذ متوسطهما: الأول يلتقط شكل الحرف
    والثاني يحمي الحروف النحيفة مثل I من الخلط مع Z.
    """
    rows, cols = np.array(mask.shape) // CELL
    cells = mask.reshape(rows, CELL, cols, CELL).transpose(0, 2, 1, 3)
    crops = [cell[4:-4, 4:-4] for row in cells for cell in row]   # نقص الحواف
    vs, ratios = zip(*(glyph(c) for c in crops))
    vf, _ = zip(*(glyph_fit(c) for c in crops))
    bank_s, width_s, bank_f, width_f = templates()
    ratios = np.float32(ratios)[:, None]
    # Compare each cell with A-Z templates using both stretched and aspect-preserving glyphs.
    sim_s = cv.gemm(np.float32(vs), bank_s, 1.0, None, 0.0, flags=cv.GEMM_2_T)
    sim_f = cv.gemm(np.float32(vf), bank_f, 1.0, None, 0.0, flags=cv.GEMM_2_T)
    if aspect:
        sim_s -= ASPECT_STRETCH * np.abs(ratios - width_s)
        sim_f -= ASPECT_FIT * np.abs(ratios - width_f)
    sim = 0.5 * (sim_s + sim_f)
    return sim.reshape(rows, cols, -1, 26).max(2)     # أفضل خط لكل حرف


def alphabet(scores):
    """الأبجدية حسب عدد الأعمدة بالدرجات: 26 إنكليزي أو 28 عربي."""
    if scores.shape[-1] == 28:
        from .arabic import AR

        return AR
    return ABC


def matrix(scores):
    """مصفوفة الحروف النصية: لكل خلية الحرف ذو أعلى درجة."""
    letters = alphabet(scores)
    return ["".join(letters[i] for i in row) for row in scores.argmax(2)]
