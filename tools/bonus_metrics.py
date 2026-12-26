"""أرقام البونص: التباس الحروف العربية، دقة القراءة حسب حجم الخلية، وزمن البحث المنعطف (B2)."""
import collections, json, random, sys
from pathlib import Path
from time import perf_counter
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import cv2 as cv
import numpy as np
import livesim as ls
from ar_wordsearch.arabic import AR, read_ar
from ar_wordsearch.engine import ink, ink_otsu
from ar_wordsearch.search import free_paths

sheets = []
for seed in range(15):
    p = ls.make_puzzle(3000 + seed, n=12, arabic=True, hard=False, landscape=False)
    page = p.page.astype("uint8")
    page = page if page.ndim == 2 else cv.cvtColor(page, cv.COLOR_BGR2GRAY)
    side = int(12 * p.cell)
    sheets.append((page[p.y0:p.y0 + side, p.x0:p.x0 + side], p.truth))

sizes, errors = {}, collections.Counter()
for cell in (12, 16, 20, 24, 32, 40):
    good = total = 0
    for grid, truth in sheets:
        small = cv.resize(grid, (12 * cell, 12 * cell), interpolation=cv.INTER_AREA)
        flat = cv.resize(small, (480, 480), interpolation=cv.INTER_LINEAR)
        pred = (0.5 * (read_ar(ink(flat)) + read_ar(ink_otsu(flat)))).argmax(2)
        for r in range(12):
            for c in range(12):
                got = AR[pred[r, c]]
                total += 1
                good += got == truth[r][c]
                if got != truth[r][c]:
                    errors[truth[r][c] + got] += 1
    sizes[cell] = round(100 * good / total, 1)

rng = random.Random(1)
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
scores = np.eye(26)[[[rng.randrange(26) for _ in range(16)] for _ in range(16)]]
words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR", "MATCH", "IMAGE", "VISION"]
times = []
for _ in range(20):
    t = perf_counter()
    free_paths(["".join(letters[i] for i in row) for row in scores.argmax(2)], words)
    times.append(1000 * (perf_counter() - t))
report = dict(arabic_accuracy_by_cell_px=sizes, arabic_top_errors=errors.most_common(10),
              free_search_16x16_10_words_ms=round(float(np.median(times)), 2))
(ROOT / "results" / "bonus_metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False))
