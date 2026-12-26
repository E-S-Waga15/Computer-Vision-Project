"""livesim.py: كاميرا حية وهمية + مولّد ألواح جديدة + حزمة اختبار دقة مستقلة.

الفكرة: بدل ما نجرب على ألواحنا فقط، نولّد ألواحاً جديدة بخطوط وأحجام وهوامش مختلفة،
ونعرضها أمام "كاميرا" افتراضية تتصرف مثل الكاميرا الحية:
  * ورقة بخلفية مكتب بنسيج وظل، حركة يد، دوران، ميلان، تقريب وتبعيد.
  * Motion Blur من سرعة الحركة، Focus Hunting، ضجيج يزيد بقلة الضوء، فلاش إضاءة، لمعان (Glare)، JPEG.
  * يد تغطي جزءاً من الورقة (قبل القفل أو بعده)، وتبديل الورقة بأخرى.
  * زمن افتراضي بـ 30 إطاراً/ث: إذا تأخرت المعالجة تضيع إطارات (مثل الكاميرا الحقيقية) فنقيس "التجمّد".

التشغيل:
    python tools/livesim.py                       # الحزمة الكاملة (ثابت + ديناميكي) وتقرير JSON
    python tools/livesim.py --quick               # نسخة أصغر
    python tools/livesim.py --only hand,swap      # سيناريوهات محددة
    python tools/livesim.py --tag baseline        # يحفظ results/livesim_baseline.json
    python tools/livesim.py --only handheld --show   # مشاهدة الكاميرا الوهمية بنافذة

ملاحظة صدق: هذا بديل قريب من الواقع وليس الواقع. لا يغني عن التجربة على ورقة مطبوعة وكاميرا حقيقية.
"""

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 30
W, H = 1280, 720
HERE = Path(__file__).resolve().parents[1]
FONT_DIR = HERE / "ar_wordsearch" / "fonts"
ABC = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CONFUSABLE = "OQDCGILJTUVNMHWBREFP"          # حروف متشابهة نكثّرها بالوضع الصعب
DIRS = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1)]
BANK = (
    "OPTICAL SENSOR SHUTTER FOCUS SCENE LENS APERTURE EXPOSURE CONTRAST BRIGHT SHADOW GRADIENT "
    "CONTOUR SEGMENT THRESHOLD HISTOGRAM DILATE ERODE BINARY MOTION TRACKER FEATURE PYRAMID "
    "SAMPLING NOISE SMOOTH SHARPEN INVERT ROTATE SCALE SHEAR AFFINE PLANAR POINT LINE CIRCLE "
    "ELLIPSE POLYGON VECTOR TENSOR BRIDGE GARDEN WINDOW PLANET ORANGE MARKET SILVER FOREST "
    "DRAGON CASTLE ROCKET VIOLIN TURTLE QUARTZ JUNGLE FABRIC HAMMER WIZARD ZEBRA"
).split()

AR = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
ARABIC = False                                   # يُضبط من --arabic: كل الألواح عربية
AR_CONFUSABLE = "بتثنيجحخسشصضطظعغفق"           # عائلات متشابهة بالجسم وتختلف بالنقاط
AR_BANK = [w for w in (
    "كتاب شمس قمر بيت بحر نجم مطر قلم ورق درس سفر مكتب باب نهر جبل نور ريح برد ثلج غيم رمل صخر شجر ورد زهر "
    "عين قدم قلب عظم لسان شعر وجه سيف سهم درب دار حقل بذر قمح تمر عنب خوخ موز تين لوز جوز زيت ملح سكر لبن "
    "جبن خبز ماء نار ظل ليل صبح فجر عصر حاسوب كاميرا مفتاح رسام طبيب طالب معلم دمشق حلب حمص حماة طرطوس "
    "درعا ادلب سوريا اسماعيل محمد احمد خالد سعيد عمر علي حسن"
).split() if all(ch in AR for ch in w)]


# ----------------------------------------------------------------------------
# 1) الخطوط
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class FontSpec:
    name: str                 # اسم خط نظام أو ملف داخل ar_wordsearch/fonts
    kind: str                 # sans = خط واضح غير مستعمل بالقوالب، variant = تشويه، odd = خط غريب
    shear: float = 0.0        # ميلان (Oblique)
    weight: int = 0           # + أثقل، - أنحف (بكسل)

    def face(self, px):
        for candidate in (self.name, str(FONT_DIR / self.name)):
            try:
                return ImageFont.truetype(candidate, px)
            except OSError:
                pass
        raise OSError(self.name)


def font_pool():
    """الخطوط المتاحة على هذا الجهاز: خطوط ويندوز غير المستعملة بالقوالب + تشويهات للخطوط المرفقة."""
    pool = []
    for name, kind in [
        ("segoeuib.ttf", "sans"), ("trebucbd.ttf", "sans"), ("verdana.ttf", "sans"),
        ("calibri.ttf", "sans"), ("tahoma.ttf", "sans"), ("corbel.ttf", "sans"),
        ("candarab.ttf", "sans"), ("bahnschrift.ttf", "sans"), ("seguisb.ttf", "sans"),
        ("georgiab.ttf", "odd"), ("courbd.ttf", "odd"), ("impact.ttf", "odd"),
        ("comicbd.ttf", "odd"), ("cambriab.ttf", "odd"),
    ]:
        spec = FontSpec(name, kind)
        try:
            spec.face(20)
            pool.append(spec)
        except OSError:
            pass
    pool += [
        FontSpec("LiberationSans-Bold.ttf", "variant", shear=0.18),
        FontSpec("DejaVuSans.ttf", "variant", weight=-1),
        FontSpec("DejaVuSans-Bold.ttf", "variant", weight=2),
        FontSpec("Carlito-Bold.ttf", "variant", shear=-0.12, weight=1),
    ]
    return pool


def ar_font_pool():
    """خطوط عربية متاحة: seen = موجودة بقوالب القارئ، unseen = لم يرها القارئ أبداً، variant = تشويه."""
    pool = []
    for name, kind in [
        ("arial.ttf", "seen"), ("arialbd.ttf", "seen"), ("tahoma.ttf", "seen"), ("tahomabd.ttf", "seen"),
        ("segoeui.ttf", "unseen"), ("segoeuib.ttf", "unseen"), ("calibri.ttf", "unseen"), ("calibrib.ttf", "unseen"),
        ("times.ttf", "unseen"), ("timesbd.ttf", "unseen"), ("simpo.ttf", "unseen"), ("micross.ttf", "unseen"),
        ("andlso.ttf", "odd"), ("majalla.ttf", "odd"), ("trado.ttf", "odd"),
    ]:
        spec = FontSpec(name, kind)
        try:
            spec.face(20)
            pool.append(spec)
        except OSError:
            pass
    pool += [
        FontSpec("arialbd.ttf", "variant", shear=0.14), FontSpec("tahoma.ttf", "variant", weight=-1),
        FontSpec("segoeuib.ttf", "variant", weight=1), FontSpec("DejaVuSans-Bold.ttf", "seen"),
    ]
    return [f for f in pool if _usable(f)]


def _usable(spec):
    try:
        spec.face(20)
        return True
    except OSError:
        return False


_INK = {}


def letter_ink(ch, spec, px):
    """قناع الحرف (255 = حبر) مرسوماً بالخط المطلوب مع الميلان والسماكة."""
    key = (ch, spec, px)
    if key not in _INK:
        big = int(px * 1.7) | 1
        im = Image.new("L", (big, big))
        ImageDraw.Draw(im).text((big // 2, big // 2), ch, 255, font=spec.face(px), anchor="mm")
        a = np.array(im)
        if spec.shear:
            a = cv.warpAffine(a, np.float32([[1, -spec.shear, spec.shear * big / 2], [0, 1, 0]]), (big, big))
        if spec.weight:
            k = cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * abs(spec.weight) + 1,) * 2)
            a = cv.dilate(a, k) if spec.weight > 0 else cv.erode(a, k)
        _INK[key] = a
    return _INK[key]


# ----------------------------------------------------------------------------
# 2) مولّد الألواح
# ----------------------------------------------------------------------------
@dataclass
class Puzzle:
    page: np.ndarray
    pyramid: list
    ones: list
    truth: list
    listed: list              # كل الكلمات بالملف (فيها الغائبة)
    expected: set             # الكلمات التي يجب أن يجدها النظام فعلاً
    n: int
    cell: int
    x0: int
    y0: int
    pad: int
    fw: int
    font: FontSpec
    hard: bool
    seed: int
    arabic: bool = False

    @property
    def G(self):
        return self.cell * self.n

    @property
    def side(self):           # ضلع الإطار الخارجي بإحداثيات الصفحة
        return self.G + 2 * self.pad + 2 * self.fw

    @property
    def centers(self):        # مراكز الخلايا بإحداثيات الصفحة (ترتيب صفوف)
        return np.array([(self.x0 + (c + 0.5) * self.cell, self.y0 + (r + 0.5) * self.cell)
                         for r in range(self.n) for c in range(self.n)], float)

    @property
    def inner(self):          # الرباعي الداخلي للإطار (حيث يقفل الكاشف عادة)
        a, b = self.x0 - self.pad, self.x0 + self.G + self.pad
        c, d = self.y0 - self.pad, self.y0 + self.G + self.pad
        return [[a, c], [b, c], [b, d], [a, d]]


def place_words(rng, n, words, dirs=None):
    grid = [[None] * n for _ in range(n)]
    placed = []
    for w in words:
        for _ in range(800):
            dr, dc = rng.choice(dirs or DIRS)
            r, c = rng.randrange(n), rng.randrange(n)
            cells = [(r + dr * i, c + dc * i) for i in range(len(w))]
            if all(0 <= a < n and 0 <= b < n and grid[a][b] in (None, w[i]) for i, (a, b) in enumerate(cells)):
                for i, (a, b) in enumerate(cells):
                    grid[a][b] = w[i]
                placed.append(w)
                break
    return grid, placed


def find_expected(truth, words, arabic=False):
    from ar_wordsearch.search import solve
    alpha = AR if arabic else ABC
    sc = np.eye(len(alpha))[[[alpha.index(x) for x in row] for row in truth]]
    return {w for w, p in solve(sc, words).items() if p}


def make_puzzle(seed, n=None, font=None, hard=None, words=None, landscape=None, pad=None, arabic=None):
    """لوح جديد كامل: حروف، إطار، عنوان، قائمة كلمات، وحبر وورق بدرجات مختلفة."""
    rng = random.Random(seed)
    arabic = ARABIC if arabic is None else arabic
    n = n or rng.randint(8, 16)
    pool = [w for w in (AR_BANK if arabic else BANK) if 3 <= len(w) <= n]
    if words is None:
        chosen = rng.sample(pool, min(rng.randint(5, 10), len(pool)))
        absent = rng.sample([w for w in pool if w not in chosen], 1 + rng.randrange(2))
        listed = chosen + absent
    else:
        listed = list(words)
        fit = [w for w in listed if len(w) <= n]
        chosen = fit[: max(3, len(fit) - 2)]
    if font is None:
        fonts = ar_font_pool() if arabic else font_pool()
        font = rng.choice([f for f in fonts if f.kind != "odd"] or fonts)
    hard = rng.random() < 0.4 if hard is None else hard
    landscape = rng.random() < 0.2 if landscape is None else landscape
    grid, placed = place_words(rng, n, chosen, DIRS + [(0, -1)] * 4 if arabic else None)   # العربية غالباً يمين <- يسار
    alpha, confusable = (AR, AR_CONFUSABLE) if arabic else (ABC, CONFUSABLE)
    for r in range(n):
        for c in range(n):
            if grid[r][c] is None:
                grid[r][c] = rng.choice(confusable if hard and rng.random() < 0.55 else alpha)
    truth = ["".join(row) for row in grid]

    PW, PH = (1754, 1240) if landscape else (1240, 1754)
    cell = int(min(0.82 * PW, 0.62 * PH) / n)
    G = cell * n
    pad = int(cell * (rng.uniform(0.04, 0.30) if pad is None else pad))
    fw = max(4, min(12, int(cell * rng.uniform(0.05, 0.12))))
    x0, y0 = (PW - G) // 2, int(0.15 * PH) + rng.randint(0, 50)
    paper, ink = rng.randint(232, 252), rng.randint(15, 70)

    im = Image.new("L", (PW, PH), paper)
    d = ImageDraw.Draw(im)
    bold = ImageFont.truetype(str(FONT_DIR / "LiberationSans-Bold.ttf"), rng.randint(70, 100))
    d.text((PW // 2, int(0.07 * PH)), rng.choice(["WORD SEARCH", "PUZZLE TIME", "FIND THE WORDS", "VISION LAB"]),
           ink, font=bold, anchor="mm")
    d.rectangle([x0 - pad - fw, y0 - pad - fw, x0 + G + pad + fw - 1, y0 + G + pad + fw - 1], fill=ink)
    d.rectangle([x0 - pad, y0 - pad, x0 + G + pad - 1, y0 + G + pad - 1], fill=paper)
    small = ImageFont.truetype(str(FONT_DIR / "LiberationSans-Regular.ttf"), 34)
    ybase = y0 + G + pad + fw + 50
    d.text((x0, ybase), "FIND THESE WORDS", ink, font=ImageFont.truetype(str(FONT_DIR / "LiberationSans-Bold.ttf"), 38))
    if arabic:
        from ar_wordsearch.arabic import arabic_font, shape
        small = arabic_font("arial", 34)
    for i, w in enumerate(listed):
        d.text((x0 + (i % 3) * 330, ybase + 60 + (i // 3) * 46), shape(w) if arabic else w, ink, font=small)
    page = np.array(im, np.float32)

    px = int(cell * (0.62 if arabic else 0.78))
    for r in range(n):
        for c in range(n):
            a = letter_ink(grid[r][c], font, px)
            h_, w_ = a.shape
            jx, jy = rng.randint(-1, 1), rng.randint(-1, 1)
            x = int(round(x0 + (c + 0.5) * cell - w_ / 2)) + jx
            y = int(round(y0 + (r + 0.5) * cell - h_ / 2)) + jy
            region = page[y:y + h_, x:x + w_]
            region[:] = np.minimum(region, paper - a.astype("f") / 255 * (paper - ink))

    nrng = np.random.default_rng(seed)
    page = cv.GaussianBlur(page, (0, 0), 0.7)
    page += cv.resize(nrng.normal(0, 3, (PH // 60 + 1, PW // 60 + 1)).astype("f"), (PW, PH), interpolation=cv.INTER_CUBIC)
    page += nrng.normal(0, 1.2, page.shape).astype("f")
    page = np.clip(page, 0, 255).astype("uint8")
    pyramid = [page.astype("f")]
    for _ in range(3):
        pyramid.append(cv.resize(pyramid[-1], None, fx=0.5, fy=0.5, interpolation=cv.INTER_AREA))
    return Puzzle(page, pyramid, [np.ones(p.shape, "f") for p in pyramid], truth, listed,
                  find_expected(truth, listed, arabic), n, cell, x0, y0, pad, fw, font, hard, seed, arabic)


# ----------------------------------------------------------------------------
# 3) الكاميرا الوهمية
# ----------------------------------------------------------------------------
def geometry(pz, size, rot, tilt, cx, cy, f=1000.0):
    """H: صفحة -> صورة. size = ضلع الإطار الخارجي بالبكسل (قبل الميلان)."""
    s = size / pz.side
    gc = np.array([pz.x0 + pz.G / 2, pz.y0 + pz.G / 2])
    a, t = np.radians(rot), np.radians(tilt)
    ca, sa, st, ct = np.cos(a), np.sin(a), np.sin(t), np.cos(t)

    def proj(p):
        p = np.asarray(p, float).reshape(-1, 2)
        X, Y = (p[:, 0] - gc[0]) * s, (p[:, 1] - gc[1]) * s
        Xr, Yr = X * ca - Y * sa, X * sa + Y * ca
        w = 1 + Yr * st / f
        return np.float32(np.stack([cx + Xr / w, cy + Yr * ct / w], 1))

    ph, pw = pz.page.shape
    pc = [[0, 0], [pw, 0], [pw, ph], [0, ph]]
    return cv.getPerspectiveTransform(np.float32(pc), proj(pc)), proj


def motion_kernel(length, angle):
    L = int(length) | 1
    if L < 3:
        return None
    k = np.zeros((L, L), "f")
    c = L // 2
    dx, dy = np.cos(angle) * c, np.sin(angle) * c
    cv.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, 1)
    return k / k.sum()


def draw_hand(h):
    """يد بسيطة (كف + 4 أصابع + إبهام) كقناع uint8."""
    mask = np.zeros((H, W), np.uint8)
    x, y, ang, s = h["x"], h["y"], np.radians(h["angle"]), h["scale"]
    cv.ellipse(mask, (int(x), int(y)), (int(80 * s), int(60 * s)), h["angle"], 0, 360, 255, -1)
    d = np.array([np.cos(ang), np.sin(ang)])
    nv = np.array([-d[1], d[0]])
    for off, ln in [(-1.5, 120), (-0.5, 140), (0.5, 135), (1.5, 115)]:
        a = np.array([x, y]) + nv * off * 28 * s + d * 40 * s
        b = a + d * ln * s
        cv.line(mask, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, int(24 * s) + 1, cv.LINE_AA)
    a = np.array([x, y]) + nv * -60 * s
    b = a + (d * 0.5 + nv * -0.9) * 90 * s
    cv.line(mask, tuple(int(v) for v in a), tuple(int(v) for v in b), 255, int(26 * s) + 1, cv.LINE_AA)
    return mask


class VirtualCamera:
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.rng = rng
        kind = rng.choice(["wood", "dark", "light", "granite"])
        level, amp = {"wood": (125, 22), "dark": (60, 14), "light": (178, 16), "granite": (105, 26)}[kind]
        bg = level + amp * cv.resize(rng.normal(0, 1, (18, 32)).astype("f"), (W, H), interpolation=cv.INTER_CUBIC)
        bg += cv.GaussianBlur(rng.normal(0, 7, (H, W)).astype("f"), (0, 0), 1.0)
        if kind == "wood":
            bg += 14 * np.sin((np.arange(W)[None, :] + 8 * np.sin(np.arange(H) / 70)[:, None]) / 5.0)
        for _ in range(int(rng.integers(2, 5))):                 # أغراض على المكتب (مرشحات كاذبة)
            shape = rng.integers(0, 3)
            col = float(rng.choice([25, 40, 200, 230]))
            x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
            if shape == 0:
                cv.rectangle(bg, (x, y), (x + int(rng.integers(60, 260)), y + int(rng.integers(40, 180))), col, -1)
            elif shape == 1:
                cv.circle(bg, (x, y), int(rng.integers(25, 70)), col, -1)
            else:
                cv.line(bg, (x, y), (int(rng.integers(0, W)), int(rng.integers(0, H))), col, int(rng.integers(3, 10)))
        self.bg = np.clip(bg, 0, 255).astype("f")
        yy, xx = np.mgrid[0:H, 0:W].astype("f")
        self.X, self.Y = xx, yy
        u, v = xx / W - 0.5, yy / H - 0.5
        ang = rng.uniform(0, 2 * np.pi)
        self.grad = np.clip(0.5 + np.cos(ang) * u + np.sin(ang) * v, 0, 1) * rng.uniform(0.0, 0.35)
        self.vignette = 1 - 0.35 * (u * u + v * v) * 2
        self.skin = 150 + 14 * cv.resize(rng.normal(0, 1, (6, 10)).astype("f"), (W, H), interpolation=cv.INTER_CUBIC)
        self.grad_s = cv.resize(self.grad.astype("f"), (W // 4, H // 4), interpolation=cv.INTER_AREA)
        self.vig_s = cv.resize(self.vignette.astype("f"), (W // 4, H // 4), interpolation=cv.INTER_AREA)
        self.noise = [rng.normal(0, 1, (H, W)).astype("f") for _ in range(6)]

    def render(self, pz, p, rng=None):
        """يرسم إطاراً واحداً ويعيد (BGR، حقيقة أرضية)."""
        rng = rng or self.rng
        Hm, proj = geometry(pz, p["size"], p["rot"], p["tilt"], p["cx"], p["cy"])
        f = self.bg
        m = None
        if p.get("paper", True):
            s = p["size"] / pz.side
            L = int(np.clip(np.floor(np.log2(1 / s)), 0, 3)) if s < 1 else 0
            HL = Hm @ np.diag([2.0 ** L, 2.0 ** L, 1.0])
            paper = cv.warpPerspective(pz.pyramid[L], HL, (W, H), flags=cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            m = cv.warpPerspective(pz.ones[L], HL, (W, H), flags=cv.INTER_LINEAR)
            small = cv.resize(m, (W // 4, H // 4), interpolation=cv.INTER_AREA)
            small = cv.GaussianBlur(cv.warpAffine(small, np.float32([[1, 0, 2.5], [0, 1, 3.5]]), (W // 4, H // 4)), (0, 0), 2.3)
            shadow = cv.resize(small, (W, H), interpolation=cv.INTER_LINEAR) * 0.35
            f = self.bg * (1 - shadow) * (1 - m) + paper * m
            g = p.get("glare")
            if g:
                gx, gy, sig, strength = g
                f = f + strength * np.exp(-((self.X - gx) ** 2 + (self.Y - gy) ** 2) / (2 * sig * sig)) * m
        hand_mask = None
        if p.get("hand"):
            hm = draw_hand(p["hand"])
            hand_mask = hm > 127
            M = cv.GaussianBlur(hm.astype("f") / 255, (0, 0), 1.5)
            sh = cv.GaussianBlur(cv.warpAffine(M, np.float32([[1, 0, 16], [0, 1, 20]]), (W, H)), (0, 0), 14) * 0.33
            f = f * (1 - sh)
            f = f * (1 - M) + self.skin * M
        light = p.get("light", 1.0) * (1 + p.get("flicker", 0.0))
        k = 1.2 - min(1.0, p.get("light", 1.0))
        gain = cv.resize(self.vig_s * (1 - self.grad_s * k) * light, (W, H), interpolation=cv.INTER_LINEAR)
        f = f * gain
        if p.get("blur", 0) > 0.05:
            f = cv.GaussianBlur(f, (0, 0), p["blur"])
        k = motion_kernel(p.get("mlen", 0), p.get("mang", 0.0))
        if k is not None:
            f = cv.filter2D(f, -1, k)
        sigma = p.get("noise", 5) * (1 + 1.5 * (1 - min(1.0, p.get("light", 1.0))))
        noise = self.noise[int(rng.integers(len(self.noise)))]
        if rng.random() < 0.5:
            noise = noise[::-1]
        if rng.random() < 0.5:
            noise = noise[:, ::-1]
        g = f + noise * sigma
        np.clip(g, 0, 255, out=g)
        g = g.astype(np.uint8)
        g = cv.imdecode(cv.imencode(".jpg", g, [cv.IMWRITE_JPEG_QUALITY, int(rng.integers(78, 92))])[1], 0)
        frame = cv.merge([cv.convertScaleAbs(g, alpha=0.96), g, cv.convertScaleAbs(g, alpha=1.03)])
        outer = [[pz.x0 - pz.pad - pz.fw, pz.y0 - pz.pad - pz.fw],
                 [pz.x0 + pz.G + pz.pad + pz.fw, pz.y0 - pz.pad - pz.fw],
                 [pz.x0 + pz.G + pz.pad + pz.fw, pz.y0 + pz.G + pz.pad + pz.fw],
                 [pz.x0 - pz.pad - pz.fw, pz.y0 + pz.G + pz.pad + pz.fw]]
        oq = proj(outer)
        gt = dict(
            centers=proj(pz.centers) if m is not None else None,
            in_view=bool(m is not None and (oq[:, 0] > 3).all() and (oq[:, 0] < W - 3).all()
                         and (oq[:, 1] > 3).all() and (oq[:, 1] < H - 3).all()),
            hand=hand_mask,
            cell_px=p["size"] * pz.cell / pz.side,
        )
        return frame, gt


# ----------------------------------------------------------------------------
# 4) السيناريوهات
# ----------------------------------------------------------------------------
def ou(rng, n, sigma, tau=12):
    x = np.zeros(n)
    a = np.exp(-1 / tau)
    for i in range(1, n):
        x[i] = a * x[i - 1] + sigma * np.sqrt(1 - a * a) * rng.normal()
    return x


def base_pose(pz, r, cell_px=34.0, rot=None, tilt=None):
    rot = r.uniform(0, 360) if rot is None else rot
    tilt = r.uniform(8, 32) if tilt is None else tilt
    size = cell_px * pz.side / pz.cell
    a = np.radians(rot)
    size = min(size, 640 / (abs(np.cos(a)) + abs(np.sin(a))))
    return dict(size=size, rot=rot, tilt=tilt, cx=640.0, cy=360.0)


@dataclass
class Scenario:
    name: str
    puzzles: list
    frames: int
    pose: callable
    words: list
    lock_max: int = 60          # أقصى عدد إطارات للقفل
    lost_max: int = 0           # أقصى عدد مرات ضياع بعد القفل
    letters_min: float = 0.97
    stall_max_ms: float = 250.0


def scenario(name, seed):
    r = random.Random(seed)
    rng = np.random.default_rng(seed)
    if name == "still":
        pz = make_puzzle(seed, n=r.choice([8, 10, 12, 14, 16]))
        p0 = base_pose(pz, r, r.uniform(30, 44))
        return Scenario(name, [pz], 150, lambda i: dict(p0, puzzle=0, light=0.85, noise=5, blur=0.6), pz.listed, 45)
    if name == "handheld":
        pz = make_puzzle(seed, n=12)
        p0 = base_pose(pz, r, 36)
        N = 260
        jx, jy, jr, js, jt = ou(rng, N, 3, 10), ou(rng, N, 3, 10), ou(rng, N, 1.8, 15), ou(rng, N, 0.02, 20), ou(rng, N, 3, 20)
        return Scenario(name, [pz], N, lambda i: dict(
            puzzle=0, size=p0["size"] * (1 + js[i]), rot=p0["rot"] + jr[i] + 3 * np.sin(i / 40),
            tilt=p0["tilt"] + jt[i], cx=640 + 25 * np.sin(i / 50) + jx[i], cy=360 + 15 * np.cos(i / 60) + jy[i],
            light=0.8, noise=6, blur=0.7), pz.listed, 90)
    if name == "turn":
        pz = make_puzzle(seed, n=10)
        p0 = base_pose(pz, r, 36, rot=0, tilt=25)
        p0["size"] = min(p0["size"], 450)
        return Scenario(name, [pz], 330, lambda i: dict(
            p0, puzzle=0, rot=360 * max(0, i - 50) / 270, light=0.85, noise=5, blur=0.6), pz.listed, 60)
    if name == "approach":
        pz = make_puzzle(seed, n=12)
        p0 = base_pose(pz, r, 34, rot=5, tilt=20)

        def pose(i):
            u = max(0, i - 45) / 255
            cell = 34 - 14 * np.sin(np.pi * min(1, u * 2)) if u < 0.5 else 34 + 16 * np.sin(np.pi * (u - 0.5) * 2)
            d = dict(p0, puzzle=0, light=0.85, noise=5, blur=0.7)
            d["size"] = cell * pz.side / pz.cell
            d["tilt"] = 20 + 35 * np.sin(np.pi * u)
            return d
        return Scenario(name, [pz], 300, pose, pz.listed, 60)
    if name == "hand":
        pz = make_puzzle(seed, n=14)
        p0 = base_pose(pz, r, 30, rot=r.uniform(-20, 20), tilt=18)

        def pose(i):
            d = dict(p0, puzzle=0, light=0.85, noise=5, blur=0.6)
            u = np.clip((i - 80) / 30, 0, 1) - np.clip((i - 170) / 30, 0, 1)      # دخول ثم خروج
            if u > 0:
                s = d["size"]
                x = d["cx"] + (0.55 - 0.30 * u) * s + 0.45 * s * (1 - u)
                y = d["cy"] + (0.55 - 0.32 * u) * s + 0.45 * s * (1 - u)
                d["hand"] = dict(x=x, y=y, angle=225, scale=s / 330)
            return d
        return Scenario(name, [pz], 260, pose, pz.listed, 60)
    if name == "latehand":
        pz = make_puzzle(seed, n=12)
        p0 = base_pose(pz, r, 36, rot=r.uniform(-15, 15), tilt=18)

        def pose(i):
            d = dict(p0, puzzle=0, light=0.85, noise=5, blur=0.6)
            u = 1 - np.clip((i - 100) / 30, 0, 1)
            if u > 0:
                s = d["size"]
                d["hand"] = dict(x=d["cx"] + 0.62 * s, y=d["cy"] + 0.58 * s - 0.1 * s * (1 - u), angle=225, scale=s / 400)
            return d
        return Scenario(name, [pz], 280, pose, pz.listed, 200)
    if name == "swap":
        a = make_puzzle(seed, n=12)
        b = make_puzzle(seed + 77, n=16, words=a.listed)
        pa, pb = base_pose(a, r, 36, tilt=18), base_pose(b, r, 30, tilt=22)

        def pose(i):
            if i < 100:
                return dict(pa, puzzle=0, light=0.85, noise=5, blur=0.6)
            if i < 125:
                return dict(pa, puzzle=0, paper=False, light=0.85, noise=5)
            return dict(pb, puzzle=1, light=0.85, noise=5, blur=0.6)
        sc = Scenario(name, [a, b], 290, pose, a.listed, 60)
        return sc
    if name == "dim":
        pz = make_puzzle(seed, n=12)
        p0 = base_pose(pz, r, 36)
        N = 260
        jx, jy = ou(rng, N, 2, 10), ou(rng, N, 2, 10)
        fl = rng.normal(0, 0.06, N)
        return Scenario(name, [pz], N, lambda i: dict(
            p0, puzzle=0, cx=640 + jx[i], cy=360 + jy[i], light=0.35, noise=14, blur=0.8, flicker=float(fl[i])), pz.listed, 150)
    if name == "focus":
        pz = make_puzzle(seed, n=12)
        p0 = base_pose(pz, r, 36)
        return Scenario(name, [pz], 330, lambda i: dict(
            p0, puzzle=0, light=0.85, noise=5, blur=0.7 + 2.3 * (0.5 - 0.5 * np.cos(2 * np.pi * i / 150))), pz.listed, 150)
    if name == "glare":
        pz = make_puzzle(seed, n=10)
        p0 = base_pose(pz, r, 38)
        return Scenario(name, [pz], 240, lambda i: dict(
            p0, puzzle=0, light=0.9, noise=5, blur=0.6, glare=(300 + 680 * i / 240, 360, 80, 95)), pz.listed, 80)
    raise SystemExit("unknown scenario " + name)


DYNAMIC = ["still", "handheld", "turn", "approach", "hand", "latehand", "swap", "dim", "focus", "glare"]


def add_motion_blur(pose, i, shutter=0.5):
    """طول واتجاه Motion Blur من سرعة الحركة بين الإطار السابق والحالي."""
    prev, cur = pose(max(0, i - 1)), pose(i)
    dx, dy = cur["cx"] - prev["cx"], cur["cy"] - prev["cy"]
    edge = cur["size"] / 2 * np.radians(abs(cur["rot"] - prev["rot"]))
    speed = np.hypot(dx, dy) + abs(cur["size"] - prev["size"]) * 0.5 + edge
    cur = dict(cur)
    cur["mlen"] = float(min(25, speed * shutter * 2))
    cur["mang"] = float(np.arctan2(dy, dx)) if np.hypot(dx, dy) > 0.5 else 0.0
    return cur


# ----------------------------------------------------------------------------
# 5) التشغيل والقياس
# ----------------------------------------------------------------------------
def letters_fraction(e, pz):
    from ar_wordsearch.vision import matrix
    if e.state != "TRACK" or e.scores.shape[:2] != (pz.n, pz.n):
        return None
    g = matrix(e.scores)
    return sum(a == b for ra, rb in zip(g, pz.truth) for a, b in zip(ra, rb)) / (pz.n * pz.n)


def center_error(e, pz, gt):
    """متوسط انحراف مراكز الخلايا (كما يرسمها النظام) عن الحقيقة، بوحدة "خلية"."""
    from ar_wordsearch.vision import CELL
    if e.state != "TRACK" or gt["centers"] is None or e.scores.shape[:2] != (pz.n, pz.n):
        return None
    pts = np.float32([[(c + 0.5) * CELL, (r + 0.5) * CELL] for r in range(pz.n) for c in range(pz.n)])
    mine = cv.perspectiveTransform(pts[None], np.float64(e.inverse))[0]
    return float(np.linalg.norm(mine - gt["centers"], axis=1).mean() / gt["cell_px"])


def run(sc, seed, make_engine, show=False):
    from ar_wordsearch.__main__ import display
    cam = VirtualCamera(seed)
    e = make_engine(sc.words)
    t_now, last_idx = 0.0, -1
    ms, states, centers, leaks = [], [], [], []
    lock, lock_letters, lost, dropped, longest = None, None, 0, 0, 0.0
    prev_state, relock_from, relock = "SEARCH", None, None
    cur = None
    while True:
        idx = int(t_now * FPS + 1e-6)
        if idx >= sc.frames:
            break
        dropped += max(0, idx - last_idx - 1) if last_idx >= 0 else 0
        last_idx = idx
        p = add_motion_blur(sc.pose, idx)
        cur = sc.puzzles[p["puzzle"]]
        frame, gt = cam.render(cur, p)
        if p["puzzle"] == 1 and relock_from is None:
            relock_from = idx
        t0 = time.perf_counter()
        out = e.process(frame)
        view = display(out.copy(), e, 30.0)
        dt = time.perf_counter() - t0
        if show:
            cv.imshow("livesim", view)
            if cv.waitKey(1) == 27:
                break
        ms.append(1000 * dt)
        longest = max(longest, 1000 * dt)
        if not show and dt < 1 / FPS:
            time.sleep(1 / FPS - dt)        # الزمن الحقيقي: خيط القراءة يأخذ وقته كما مع الكاميرا
        t_now = max(t_now + dt, (idx + 1) / FPS)
        states.append(e.state)
        if e.state == "LOST" and prev_state == "TRACK" and gt["in_view"]:
            lost += 1
        prev_state = e.state
        frac = letters_fraction(e, cur)
        if frac is not None and p.get("paper", True):
            if lock is None and p["puzzle"] == 0:
                lock, lock_letters = idx, frac
            if relock is None and relock_from is not None and p["puzzle"] == 1:
                relock = idx - relock_from
        if e.state == "TRACK" and p.get("paper", True) and idx % 10 == 0:
            c = center_error(e, cur, gt)
            if c is not None:
                centers.append(c)
        if gt["hand"] is not None and e.state == "TRACK":
            mask = cv.erode(gt["hand"].astype("uint8"), np.ones((17, 17), np.uint8)) > 0
            if mask.sum() > 2500:
                leaks.append(float((cv.absdiff(out, frame).max(2) > 12)[mask].mean()))
    found = {w for w, v in e.matches.items() if v} if e.state == "TRACK" else set()
    final = letters_fraction(e, cur)
    arr = np.array(ms) if ms else np.zeros(1)
    res = dict(
        scenario=sc.name, n=[pz.n for pz in sc.puzzles], font=[pz.font.name for pz in sc.puzzles],
        pad=[round(pz.pad / pz.cell, 2) for pz in sc.puzzles], hard=[pz.hard for pz in sc.puzzles],
        frames=len(ms), end_state=e.state, lock_frame=lock, relock_frames=relock,
        letters_at_lock=lock_letters, letters_final=final,
        words_found=len(found & cur.expected), words_expected=len(cur.expected), false_words=len(found - cur.expected),
        lost=lost, detections=e.detections,
        ms_median=float(np.median(arr)), ms_p95=float(np.percentile(arr, 95)), ms_max=float(arr.max()),
        stalls_over_100ms=int((arr > 100).sum()), dropped_frames=int(dropped),
        center_err_mean=float(np.mean(centers)) if centers else None,
        center_err_max=float(np.max(centers)) if centers else None,
        hand_leak=float(np.mean(leaks)) if leaks else None,
    )
    checks = dict(
        lock=lock is not None and lock <= sc.lock_max,
        letters=final is not None and final >= sc.letters_min,
        words=res["words_found"] == res["words_expected"] and res["false_words"] == 0,
        lost=lost <= sc.lost_max,
        stall=longest <= sc.stall_max_ms,
        center=(res["center_err_max"] is None or res["center_err_max"] <= 0.35),
    )
    if sc.name == "swap":
        checks["relock"] = relock is not None and relock <= 60
    if sc.name in ("hand",):
        checks["hand"] = res["hand_leak"] is None or res["hand_leak"] <= 0.12
    res["checks"], res["ok"] = checks, all(checks.values())
    return res


def static_batch(count, seed0, make_engine):
    """ألواح جديدة كثيرة بأوضاع عشوائية (حجم/خط/هامش/دوران/ميلان/إضاءة/ضجيج/بلور)."""
    out = []
    for k in range(count):
        seed = seed0 + k
        r = random.Random(seed)
        pz = make_puzzle(seed)
        cell_px = r.uniform(18, 46)
        p0 = base_pose(pz, r, cell_px, tilt=r.uniform(0, 45))
        p0.update(puzzle=0, light=r.uniform(0.45, 1.0), noise=r.uniform(3, 14), blur=r.choice([0.0, 0.6, 0.9, 1.3]))
        sc = Scenario("static", [pz], 80, lambda i, p0=p0: p0, pz.listed, 50)
        res = run(sc, seed, make_engine)
        res.update(cell_px=round(p0["size"] * pz.cell / pz.side, 1), tilt=round(p0["tilt"], 1),
                   light=round(p0["light"], 2), noise=round(p0["noise"], 1), blur=p0["blur"], kind=pz.font.kind)
        out.append(res)
    return out


def pct(x):
    return "  -  " if x is None else "%5.1f" % (100 * x)


def report(static, dynamic):
    print("\n=== STATIC: %d brand-new puzzles ===" % len(static))
    print("%-4s %-16s %-7s %-6s %-5s %-5s %-6s %-7s %-6s %s" % (
        "n", "font", "pad", "cell", "tilt", "light", "blur", "letters", "words", "lock"))
    for r in static:
        print("%-4d %-16s %-7s %-6s %-5s %-5s %-6s %-7s %d/%d+%d %s" % (
            r["n"][0], r["font"][0][:16], r["pad"][0], r["cell_px"], r["tilt"], r["light"], r["blur"],
            pct(r["letters_final"]), r["words_found"], r["words_expected"], r["false_words"], r["lock_frame"]))
    ok = [r for r in static if r["letters_final"] is not None]
    if ok:
        print("\nOVERALL letters %.1f%%   all words exact: %d/%d puzzles   locked: %d/%d" % (
            100 * np.mean([r["letters_final"] for r in ok]),
            sum(r["words_found"] == r["words_expected"] and r["false_words"] == 0 for r in static), len(static),
            len(ok), len(static)))
        for label, key, edges in [("cell px", "cell_px", [0, 22, 28, 36, 99]), ("tilt deg", "tilt", [0, 15, 30, 46])]:
            for lo, hi in zip(edges, edges[1:]):
                grp = [r for r in static if lo <= r[key] < hi]
                if grp:
                    got = [r["letters_final"] for r in grp if r["letters_final"] is not None]
                    print("  %s [%d,%d): %d puzzles, locked %d, letters %.1f%%, all-words %d" % (
                        label, lo, hi, len(grp), len(got), 100 * np.mean(got) if got else 0,
                        sum(r["words_found"] == r["words_expected"] and r["false_words"] == 0 for r in grp)))
        for kind in ("sans", "variant", "odd"):
            grp = [r for r in static if r["kind"] == kind and r["letters_final"] is not None]
            if grp:
                print("  font %-8s %d puzzles, letters %.1f%%" % (kind, len(grp), 100 * np.mean([r["letters_final"] for r in grp])))
    print("\n=== LIVE SCENARIOS (virtual 30 fps clock) ===")
    print("%-9s %-4s %-5s %-7s %-6s %-6s %-5s %-6s %-6s %-7s %-6s %-5s %s" % (
        "scenario", "n", "lock", "letters", "words", "lost", "p50", "p95", "max", "stalls", "drop", "cent", "OK"))
    for r in dynamic:
        print("%-9s %-4s %-5s %-7s %d/%d+%d %-6d %-5.0f %-6.0f %-6.0f %-7d %-6d %-5s %s" % (
            r["scenario"], "/".join(map(str, r["n"])), r["lock_frame"], pct(r["letters_final"]),
            r["words_found"], r["words_expected"], r["false_words"], r["lost"], r["ms_median"], r["ms_p95"], r["ms_max"],
            r["stalls_over_100ms"], r["dropped_frames"],
            "-" if r["center_err_max"] is None else "%.2f" % r["center_err_max"],
            "PASS" if r["ok"] else "FAIL " + ",".join(k for k, v in r["checks"].items() if not v)))
        if r["hand_leak"] is not None:
            print("          overlay painted over the hand: %.1f%%" % (100 * r["hand_leak"]))
        if r["relock_frames"] is not None:
            print("          new paper locked after %d frames" % r["relock_frames"])


# ----------------------------------------------------------------------------
# 6) مصدر للتطبيق الحقيقي: python -m ar_wordsearch --source sim:handheld
# ----------------------------------------------------------------------------
class SimSource:
    """يشبه Source: يعطي (اسم، إطار) من الكاميرا الوهمية. sim:اسم_السيناريو[:seed=5][:fast]."""

    live, still, capture = False, False, None

    def __init__(self, spec):
        parts = spec.split(":")[1:]
        name = parts[0] if parts and parts[0] else "handheld"
        self.seed = 1
        self.fast = False
        self.loop = False
        for part in parts[1:]:
            if part.startswith("seed="):
                self.seed = int(part[5:])
            elif part == "fast":
                self.fast = True
            elif part == "loop":
                self.loop = True
        self.name = name
        self.sc = scenario(name, self.seed)
        self.words = self.sc.words

    def __iter__(self):
        from concurrent.futures import ThreadPoolExecutor

        cam = VirtualCamera(self.seed)
        total = self.sc.frames
        pool = ThreadPoolExecutor(3)

        def job(k):
            p = add_motion_blur(self.sc.pose, k % total)
            return cam.render(self.sc.puzzles[p["puzzle"]], p, np.random.default_rng((self.seed, k)))[0]

        ahead, futures, start, i = 8, {}, time.perf_counter(), 0
        try:
            while self.loop or i < total:
                for k in range(i, i + ahead):
                    if k not in futures and (self.loop or k < total):
                        futures[k] = pool.submit(job, k)
                frame = futures.pop(i).result()
                if not self.fast:
                    delay = start + i / FPS - time.perf_counter()
                    if delay > 0:
                        time.sleep(delay)
                    elif delay < -0.5:                  # rendering is slower than real time: do not rush
                        start = time.perf_counter() - i / FPS
                yield "sim_%s_%04d" % (self.name, i), frame
                i += 1
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def close(self):
        pass


def main():
    ap = argparse.ArgumentParser(description="Virtual live camera accuracy suite")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--static", type=int, default=24, help="number of static random puzzles")
    ap.add_argument("--only", default="", help="comma list of dynamic scenarios")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tag", default="report")
    ap.add_argument("--show", action="store_true", help="watch the virtual camera in a window")
    ap.add_argument("--arabic", action="store_true", help="Arabic puzzles + Arabic reader")
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    from ar_wordsearch.engine import Engine

    global ARABIC
    ARABIC = args.arabic

    def make(words):
        return Engine(words, arabic=ARABIC, background=True)

    names = [n for n in args.only.split(",") if n and n != "none"] or ([] if args.only == "none" else (
        ["still", "hand", "swap"] if args.quick else DYNAMIC))
    count = 8 if args.quick and args.static == 24 else args.static
    print("fonts available for new puzzles:", ", ".join(sorted({f.name for f in font_pool()})))
    static = static_batch(count, args.seed, make)
    dynamic = []
    for k, name in enumerate(names):
        t = time.perf_counter()
        dynamic.append(run(scenario(name, args.seed + 500 + k), args.seed + 500 + k, make, args.show))
        print("  ran %-9s in %.0fs" % (name, time.perf_counter() - t), flush=True)
    report(static, dynamic)
    Path("results").mkdir(exist_ok=True)
    path = Path("results") / ("livesim_%s.json" % args.tag)
    path.write_text(json.dumps(dict(static=static, dynamic=dynamic), indent=1, default=str))
    print("\nsaved", path)


if __name__ == "__main__":
    main()
