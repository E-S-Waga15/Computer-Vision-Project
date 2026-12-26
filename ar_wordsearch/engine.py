"""engine.py: آلة الحالات (State Machine) + التتبع + الرسم الواقعي المعزز (AR).

الحالات الخمس:
  SEARCH -> LOCK -> READ -> TRACK -> LOST (وعند الفقدان نعود إلى SEARCH)

تشبيه: SEARCH = ندوّر على الورقة. LOCK = لقيناها وننتظر تثبت. READ = نقرأ الحروف
(3 قراءات نصوّت عليها). TRACK = نتابعها بنقاط ملونة دون إعادة القراءة. LOST = ضاعت.
"""

from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
from time import perf_counter

import cv2 as cv
import numpy as np

from .refine import align
from .vision import binary, corners, detect, warp, read, matrix, templates, CELL
from .search import solve, free_paths, cell_map

# ألوان الكلمات (BGR). إذا زادت الكلمات عن 10 تُعاد الألوان.
COLORS = [
    (75, 76, 237),
    (232, 138, 33),
    (92, 183, 26),
    (0, 162, 247),
    (197, 69, 148),
    (164, 164, 6),
    (151, 64, 231),
    (48, 112, 159),
    (211, 88, 84),
    (82, 176, 139),
]

# بوابة الحدة: لا نقرأ إلا إذا كانت الصورة حادة (تباين Laplacian أعلى من الحد).
SHARP_MIN = 65
# إذا بقي النظام ينتظر حدة كافية أكثر من 3 ثوانٍ (75 إطاراً) نخفف الحد قليلاً
# ونطلب 3 قراءات للتصويت، بدل أن يبقى عالقاً بلا قراءة.
SHARP_PATIENCE = 75
SHARP_RELAXED = 40
NOISE_LIMIT = 3                # فوقه ننعّم قبل Threshold (الصور النظيفة تبقى كما هي)
MAX_VOTES = 7                  # قراءات إضافية بعد القفل لتحسين الدقة
# خيط واحد للقراءة: العرض والتتبع لا يتجمدان أثناء Template Matching.
READER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reader")


def smooth(mask):
    """قناع الحبر بعد تنعيم: لمقارنة التغيّر (يد/ورقة جديدة) دون أن يخدعنا الضجيج."""
    return cv.GaussianBlur(mask, (0, 0), 1.7)


def ink(patch):
    """قناع الحبر للقراءة (Adaptive): يتحمل الظل وعدم تجانس الإضاءة."""
    if np.median(cv.absdiff(patch, cv.medianBlur(patch, 3))[::3, ::3]) > NOISE_LIMIT:
        patch = cv.GaussianBlur(patch, (0, 0), 0.8)
    return binary(patch)


def ink_otsu(patch):
    """قناع الحبر بعتبة Otsu بعد تنعيم خفيف: أفضل للرقع المبلورة/الصغيرة."""
    return cv.threshold(
        cv.GaussianBlur(patch, (0, 0), 0.8), 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU
    )[1]


def project(points, H):
    """يطبّق Homography H على نقاط (N,2) ويعيد النقاط الجديدة."""
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), H).reshape(
        -1, 2
    )


class Engine:
    """يعالج إطاراً بعد إطار: كشف، قراءة، تتبع، ورسم الخطوط على الورقة."""

    def __init__(self, words, free=False, arabic=False, background=False):
        self.words, self.free = words, free
        self.background = background   # True للكاميرا الحية؛ False = قراءة فورية (صور/اختبارات)
        self.pending = None            # (Future، صورة القناع، صورة الورقة)
        self.votes = []
        self.hidden = None
        self.drift = 0.0
        self.arabic = arabic
        self.reader = read
        if arabic:
            from .arabic import read_ar

            self.reader = read_ar
        self.state = "SEARCH"
        self.history = []              # درجات القراءات للتصويت
        self.matches = {}              # نتيجة البحث {كلمة: مسارات}
        self.index = self.age = self.stable = self.detections = 0
        self.wait = 0                  # كم إطاراً ونحن ننتظر القراءة
        self.hint = ""                 # رسالة مساعدة تظهر على الشاشة
        self.error = 0.0
        self.reference = None
        self.canvas = None
        if background:
            READER.submit(self.reader.__globals__.get("bank", templates))

    def solve_words(self, scores):
        # درجات العربية أقل بطبيعتها (نقاط وأجسام متشابهة): بحث مرن أوسع قليلاً
        if self.arabic:
            return solve(scores, self.words, min_score=0.52, max_gap=0.10, extra_sub=1)
        return solve(scores, self.words)

    # ------------------------------------------------------------------
    # التتبع: Lucas-Kanade + RANSAC
    # ------------------------------------------------------------------
    def track(self, gray):
        """يتتبع نقاط الورقة من الإطار السابق إلى الحالي ويحدّث الزوايا.

        1) calcOpticalFlowPyrLK يحرّك النقاط الملونة.
        2) findHomography مع RANSAC يتجاهل النقاط الشاذة (حركة يد مثلاً).
        3) نرفض التتبع إذا ضعف الدعم أو ارتفع خطأ الإسقاط (Reprojection Error).
        """
        # تطبيع الإضاءة قبل التتبع: تغيّر سطوع مفاجئ (Auto Exposure) يوقف LK بدونه
        prev_n = cv.normalize(self.prev, None, 0, 255, cv.NORM_MINMAX)
        gray_n = cv.normalize(gray, None, 0, 255, cv.NORM_MINMAX)
        pts, status, err = cv.calcOpticalFlowPyrLK(prev_n, gray_n, self.points, None)
        ok = (status.ravel() == 1) & (err.ravel() < 35)
        if ok.sum() < 12:
            return False
        src, dst = self.points[ok], pts[ok]
        H, good = cv.findHomography(src, dst, cv.RANSAC, 3.0)
        if H is None or good.sum() < max(10, 0.45 * len(src)):
            return False
        keep = good.ravel().astype(bool)
        self.error = float(
            np.linalg.norm(project(src[keep], H) - dst[keep], axis=1).mean()
        )
        q = project(self.raw, H)
        if self.error > 2.2 or not cv.isContourConvex(q) or cv.contourArea(q) < 9000:
            return False
        motion = np.linalg.norm(q - self.raw, axis=1).mean()
        self.stable = self.stable + 1 if motion < 3 else 0     # عدّاد الثبات
        self.raw = q
        # Smoothing: حركة صغيرة = وزن صغير (يزيل الاهتزاز)، حركة كبيرة = نتبع بسرعة
        self.q += (0.38 if motion < 1 else 0.94) * (q - self.q)
        self.points = dst[keep]
        return True

    def refresh(self, gray):
        """يختار نقاطاً مميزة جديدة (Corners) داخل الورقة لنتتبعها."""
        mask = np.zeros_like(gray)
        cv.fillConvexPoly(mask, np.int32(self.raw), 255)
        p = cv.goodFeaturesToTrack(gray, 160, 0.015, 8, mask=mask)
        self.points = p.reshape(-1, 2) if p is not None else self.raw.copy()

    # ------------------------------------------------------------------
    # القراءة والتصويت
    # ------------------------------------------------------------------
    def recognize(self, mask, mask_o=None):
        """يقرأ الشبكة بالدورانات الأربعة ويختار الاتجاه الصحيح.

        الاتجاه يُختار بعدد الكلمات التي وجدها البحث (وليس بالثقة وحدها)، لأن
        حروفاً مثل N S Z H O X تبدو متشابهة بعد التدوير 180 درجة.
        كل اتجاه يحتفظ بمتوسط درجات القراءات السابقة (Voting).
        """
        self.history.append(self.read_turns(mask, mask_o))
        self.finish(mask)

    def read_turns(self, mask, mask_o=None):
        """قراءة الدورانات الأربعة. إن وُجد mask_o (Otsu) ندمج القراءتين."""
        if mask_o is None:
            return [self.reader(np.rot90(mask, k)) for k in range(4)]
        return [
            0.5 * (self.reader(np.rot90(mask, k)) + self.reader(np.rot90(mask_o, k)))
            for k in range(4)
        ]

    def read_both(self, mask, mask_o):
        """قراءة واحدة مدمجة (Adaptive + Otsu) للتصويت بعد القفل."""
        return 0.5 * (self.reader(mask) + self.reader(mask_o))

    def finish(self, mask):
        """يختار الاتجاه من القراءات المتجمعة ويبدأ التتبع."""
        options = []
        for k, votes in enumerate(zip(*self.history)):
            scores = np.mean(votes, axis=0)
            grid = matrix(scores)
            matches = (
                free_paths(grid, self.words) if self.free else self.solve_words(scores)
            )
            rank = (sum(map(bool, matches.values())), scores.max(2).mean())
            options.append((rank, k, scores, matches))
        _, k, self.scores, self.matches = max(options, key=lambda a: a[0])
        self.q = np.roll(self.q, -k, axis=0)       # نعيد ترتيب الزوايا حسب الدوران
        self.raw = np.roll(self.raw, -k, axis=0)
        self.r, self.c = self.scores.shape[:2]
        self.reference = smooth(np.rot90(mask, k).copy())   # مرجع لكشف الحجب/التبديل
        self.ref_gray = None                                # مرجع الرمادي (ارتباط مقاوم للبلور/الوميض)
        self.votes = [reading[k] for reading in self.history]
        self.turn = k
        self.draw()
        self.state = "TRACK"

    def collect(self):
        """يستلم نتيجة القراءة من الخيط الخلفي إذا جهزت."""
        if self.pending is None or not self.pending[0].done():
            return
        future, mask, patch = self.pending
        self.pending = None
        result = future.result()
        if self.state == "TRACK":                    # صوت إضافي بالاتجاه المعتمد
            self.votes.append(result)
            self.scores = np.mean(self.votes, axis=0)
            self.matches = (
                free_paths(matrix(self.scores), self.words)
                if self.free
                else self.solve_words(self.scores)
            )
            self.draw()
            return
        self.history.append(result)
        if len(self.history) >= 3 or self.clear_winner(result):
            self.finish(mask)
            self.light = cv.resize(
                np.rot90(patch, self.turn).copy(), (self.c, self.r), interpolation=cv.INTER_AREA
            )

    def clear_winner(self, turns):
        """اتجاه واحد يطابق 3 كلمات على الأقل ويتفوق بكلمتين: لا داعي لانتظار قراءات أخرى."""
        if self.free:
            return False
        found = sorted(sum(map(bool, self.solve_words(s).values())) for s in turns)
        return found[-1] >= 3 and found[-1] >= found[-2] + 2

    def realign(self, gray):
        """تصحيح الانجراف (Drift): نقارن زوايا التتبع بقياس مستقل من أماكن الحروف."""
        q = align(gray, self.q, self.r, self.c, passes=1)
        if q is None:
            return
        side = cv.arcLength(self.q, True) / (2 * (self.r + self.c))     # طول الخلية بالصورة
        shift = q - self.q
        self.drift = float(np.linalg.norm(shift, axis=1).mean())
        if self.drift < 0.35 * side:
            self.q += 0.6 * shift
            self.raw += 0.6 * shift
            self.refresh(gray)

    def draw(self):
        """يرسم طبقة الـ Overlay الشفافة بحجم الشبكة المصححة (تُعاد فقط عند تغيّر النتائج).

        لكل كلمة خط سميك نصف شفاف بلون مختلف يمر بمراكز خلاياها ونهايتان مستديرتان.
        """
        canvas = np.zeros((self.r * CELL, self.c * CELL, 4), "uint8")
        for color, paths in zip(cycle(COLORS), self.matches.values()):
            if self.free and paths:
                paths = [paths[self.index % len(paths)]]    # B2: مسار واحد وN للتبديل
            for path in paths:
                pts = np.int32(
                    [(c * CELL + 20, r * CELL + 20) for r, c in path["cells"]]
                )
                ink = (*color, 108)
                cv.polylines(canvas, [pts], False, ink, 23, cv.LINE_AA)
                for pt in (pts[0], pts[-1]):
                    cv.circle(canvas, pt, 11, ink, -1)
                if self.free:
                    for label, pt in zip("1E", [pts[0], pts[-1]]):
                        cv.putText(
                            canvas,
                            label,
                            tuple(pt + [-9, -7]),
                            0,
                            0.48,
                            (20, 20, 20, 255),
                            2,
                        )
        self.canvas = canvas

    # ------------------------------------------------------------------
    # معالجة إطار واحد
    # ------------------------------------------------------------------
    def process(self, frame, still=False):
        """يعالج إطاراً ويعيده مع الخطوط المرسومة. still=True لصورة مفردة (بلا انتظار)."""
        t = perf_counter()
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        a = perf_counter()
        if self.state == "LOST" or still:
            count = self.detections
            self.__init__(self.words, self.free, self.arabic, self.background)
            self.detections = count
        if self.state == "SEARCH":
            self.detections += 1
            found = detect(gray)
            if not found and (still or self.detections % 2 == 0):
                # محاولة أقوى للصور الصعبة (إضاءة ضعيفة/ضجيج/خلايا صغيرة)
                found = detect(gray, hard=True)
            if found:
                self.q, self.r, self.c = found
                self.raw = self.q.copy()
                self.state = "LOCK"
                self.refresh(gray)
        elif not self.track(gray):
            self.state = "LOST"
        elif len(self.points) < 55 or self.age % 20 == 0:
            self.refresh(gray)
        self.prev = gray
        self.age += 1
        b = perf_counter()
        out = frame.copy()
        if self.state not in ("SEARCH", "LOST"):
            self.collect()
            if (
                self.state == "TRACK" and self.age % 10 == 0
                and self.hidden is not None and not self.hidden.any()
            ):
                self.realign(gray)
        if self.state in ("SEARCH", "LOST"):
            self.matches = {}
            self.times = [1000 * (a - t), 1000 * (b - a), 0, 0]
            return out
        patch, self.H = warp(gray, self.q, self.r, self.c)
        was_track = self.state == "TRACK"
        mask = ink(patch)
        mask_o = None if was_track else ink_otsu(patch)
        self.hint = ""
        if self.state != "TRACK":
            self.wait += 1
            if still or self.stable >= 3:
                # الورقة ثابتة: نتحقق من الحدة (Laplacian) وتوازن الحواف قبل القراءة
                sharp = cv.Laplacian(patch, cv.CV_32F).var()
                gx = cv.Sobel(patch, cv.CV_32F, 1, 0).std()
                gy = cv.Sobel(patch, cv.CV_32F, 0, 1).std()
                balanced = min(gx, gy) > 0.57 * max(gx, gy)    # ليس Motion Blur أفقياً/عمودياً
                limit = SHARP_MIN if self.wait < SHARP_PATIENCE else SHARP_RELAXED
                if still or (sharp > limit and balanced):
                    self.state = "READ"
                    if not self.history and self.pending is None:
                        aligned = align(gray, self.q, self.r, self.c)
                        if aligned is not None:
                            self.q, self.raw = aligned, aligned.copy()
                            self.refresh(gray)
                            patch, self.H = warp(gray, self.q, self.r, self.c)
                            mask = ink(patch)
                            mask_o = ink_otsu(patch)
                    if self.background and not still:
                        if self.pending is None:
                            self.pending = (
                                READER.submit(self.read_turns, mask.copy(), None if mask_o is None else mask_o.copy()),
                                mask.copy(),
                                patch.copy(),
                            )
                    elif still or len(self.history) >= 2:
                        self.recognize(mask, mask_o)
                        patch = warp(gray, self.q, self.r, self.c)[0]
                        self.light = cv.resize(
                            patch, (self.c, self.r), interpolation=cv.INTER_AREA
                        )
                        self.H = cv.getPerspectiveTransform(
                            self.q, corners(self.r, self.c)
                        )
                        mask = np.rot90(mask, self.turn).copy()
                    else:
                        self.history.append(self.read_turns(mask, mask_o))
                else:
                    self.hint = "IMAGE TOO BLURRY: FIX FOCUS / MORE LIGHT"
            elif self.wait > 40:
                self.hint = "HOLD THE PAPER STILL"
        if self.state == "TRACK":
            if not was_track:
                mask = ink(patch)
            if (
                self.background and self.pending is None and len(self.votes) < MAX_VOTES
                and self.age % 4 == 0 and self.stable >= 1
                and self.hidden is not None and not self.hidden.any()
                and cv.Laplacian(patch, cv.CV_32F).var() > SHARP_MIN
            ):
                self.pending = (
                    READER.submit(self.read_both, mask.copy(), ink_otsu(patch)),
                    None,
                    None,
                )
        self.inverse = np.linalg.inv(self.H)
        d = perf_counter()
        if self.state == "TRACK":
            # نخفي الرسم عن الخلايا التي تغيّر حبرها أو غطّاها جسم داكن (يد/قلم)
            diff = cv.absdiff(smooth(mask), self.reference)
            change = cv.resize(diff, (self.c, self.r), interpolation=cv.INTER_AREA)
            light = cv.resize(patch, (self.c, self.r), interpolation=cv.INTER_AREA)
            drop = self.light.astype(float) - light
            covered = drop - np.median(drop) > 48            # جسم داكن فوق الورقة (يد/قلم)
            self.hidden = (change > 32) | covered
            # "ورقة جديدة" نقيسها بارتباط الرمادي (لا يتأثر بالبلور/الوميض/الضجيج)
            if self.ref_gray is None:
                self.ref_gray = cv.resize(patch, (self.c * 4, self.r * 4), interpolation=cv.INTER_AREA)
            cur_gray = cv.resize(patch, (self.c * 4, self.r * 4), interpolation=cv.INTER_AREA)
            ga = cur_gray.astype("f").ravel()
            gb = self.ref_gray.astype("f").ravel()
            ga -= ga.mean()
            gb -= gb.mean()
            corr = float((ga * gb).sum() / (np.linalg.norm(ga) * np.linalg.norm(gb) + 1e-6))
            replaced = corr < 0.35                           # ورقة مختلفة أو اختفت
            if not still and (covered.mean() > 0.47 or replaced):
                self.state = "LOST"
                self.matches = {}
            else:
                layer = self.canvas.copy()
                layer[
                    cv.resize(
                        self.hidden.astype("uint8"),
                        mask.shape[::-1],
                        interpolation=cv.INTER_NEAREST,
                    )
                    > 0
                ] = 0
                # Projection: ننقل الطبقة للصورة الأصلية بمعكوس الـ Homography
                x, y, w, h = cv.boundingRect(self.q)
                x0, y0 = max(x, 0), max(y, 0)
                region = out[y0 : max(0, y + h), x0 : max(0, x + w)]
                if region.size:
                    M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ self.inverse
                    rgba = cv.warpPerspective(layer, M, region.shape[1::-1])
                    alpha = rgba[:, :, 3].astype("f") / 255
                    dst = np.empty_like(region)
                    cv.blendLinear(region, rgba[:, :, :3].copy(), 1 - alpha, alpha, dst)
                    region[:] = dst
        self.times = [
            1000 * (a - t),
            1000 * (b - a),
            1000 * (d - b),
            1000 * (perf_counter() - d),
        ]
        return out

    def data(self):
        """بيانات الإطار الحالي للحفظ بملف JSON (الحالة، الكلمات، التحويل، الخلايا...)."""
        info = dict(
            state=self.state,
            matches=self.matches,
            times_ms=self.times,
            flow_error_px=self.error,
            grid_drift_px=self.drift,
            votes=len(self.votes),
            detections=self.detections,
        )
        if self.state == "TRACK":
            info.update(
                grid=matrix(self.scores),
                cells=list(cell_map(self.scores, self.inverse)),
                corners=self.q.tolist(),
                homography=self.H.tolist(),
                inverse=self.inverse.tolist(),
                hidden=self.hidden.tolist(),
            )
        return info
