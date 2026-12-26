"""compare_t6.py: مقارنة T6 (NumPy من الصفر) مع OpenCV: النتيجة + الفرق + الزمن.

الأستاذ: المهم أن تعطي نفس الوظيفة وبأداء قريب من OpenCV (ليس شرطاً أن تكون أسرع).
التشغيل:  python tools/compare_t6.py        (يكتب أيضاً results/t6_comparison.csv)
"""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import csv
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

import scratch as s


def best_time(f, repeat=5):
    """أفضل زمن (ميلي ثانية) من عدة محاولات + النتيجة."""
    best, result = 1e9, None
    for _ in range(repeat):
        t = perf_counter()
        result = f()
        best = min(best, perf_counter() - t)
    return 1000 * best, result


image = cv.imread("examples/example_1.png", 0)[100:600, 100:600]       # صورة 500x500
cell = image[155:355, 5:205]                                            # قص 200x200 فيه حروف
template = cell[20:60, 20:60]                                           # قالب 40x40
binary = np.uint8(image < 100)
kernel = np.ones((3, 3), "uint8")
H = np.array([[1, 0.02, 3], [0.03, 0.96, 2], [0.0005, 0, 1.0]])
rng = np.random.default_rng(1)
src = rng.uniform(0, 300, (60, 2))
dst = cv.perspectiveTransform(src[:, None].astype("f"), H.astype("f"))[:, 0]
dst[:10] += 50                                                          # 10 نقاط شاذة (Outliers)

rows = []


def compare(name, mine, theirs, diff):
    t1, r1 = best_time(mine)
    t2, r2 = best_time(theirs)
    rows.append((name, round(t1, 3), round(t2, 3), round(t1 / t2, 1), diff(r1, r2)))


maxdiff = lambda a, b: float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
compare("NCC 200x200 / 40x40", lambda: s.ncc(cell, template),
        lambda: cv.matchTemplate(cell, template, cv.TM_CCOEFF_NORMED), maxdiff)
compare("Inverse warp (bilinear) 500x500", lambda: s.inverse_warp(image, H, (500, 500)),
        lambda: cv.warpPerspective(image, H, (500, 500)), lambda a, b: round(float(np.abs(a - b).mean()), 3))
compare("Erosion 500x500", lambda: s.erode(binary), lambda: cv.erode(binary, kernel), maxdiff)
compare("Dilation 500x500", lambda: s.dilate(binary), lambda: cv.dilate(binary, kernel), maxdiff)
compare("Opening 500x500", lambda: s.opening(binary),
        lambda: cv.morphologyEx(binary, cv.MORPH_OPEN, kernel), maxdiff)
compare("Closing 500x500", lambda: s.closing(binary),
        lambda: cv.morphologyEx(binary, cv.MORPH_CLOSE, kernel), maxdiff)
small = binary[:150, :150]
compare("Connected components 150x150", lambda: s.components(small),
        lambda: cv.connectedComponents(small), lambda a, b: int(a[0] - b[0]))
compare("Homography DLT+RANSAC (60 pts)", lambda: s.ransac(src, dst)[0],
        lambda: cv.findHomography(src.astype("f"), dst.astype("f"), cv.RANSAC, 2.0)[0],
        lambda a, b: float(np.abs(a / a[2, 2] - b / b[2, 2]).max()))

print("%-34s %12s %12s %8s %10s" % ("module", "scratch ms", "opencv ms", "x slower", "max diff"))
for r in rows:
    print("%-34s %12.3f %12.3f %8.1f %10s" % r)
Path("results").mkdir(exist_ok=True)
with open("results/t6_comparison.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["module", "scratch_ms", "opencv_ms", "slowdown", "max_diff"])
    w.writerows(rows)
