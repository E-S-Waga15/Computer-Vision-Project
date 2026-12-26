"""test_live.py: اختبارات الميزات الحية (الكاميرا، القراءة بالخلفية، المحاذاة، وكشف الورقة الجديدة)."""

import threading
import time
import unittest

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ar_wordsearch.engine import Engine, ink, smooth
from ar_wordsearch.refine import align
from ar_wordsearch.vision import CELL, binary, detect, warp

WORDS = "CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT".split()


def _grid_page(n=10, cell=60, pad=6, fw=10):
    """صفحة اصطناعية بنفس تخطيط make_puzzle: شبكة حروف بإطار أسود."""
    side = n * cell + 2 * pad + 2 * fw
    W = H = side + 160
    page = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(page)
    x0 = y0 = 80 + pad + fw
    font = ImageFont.truetype("ar_wordsearch/fonts/DejaVuSans-Bold.ttf", int(cell * 0.62))
    rng = np.random.default_rng(3)
    for r in range(n):
        for c in range(n):
            ch = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[rng.integers(0, 26)]
            d.text((x0 + c * cell + cell / 2, y0 + r * cell + cell / 2), ch, 0, font=font, anchor="mm")
    d.rectangle([x0 - pad, y0 - pad, x0 + cell * n + pad, y0 + cell * n + pad], outline=0, width=fw)
    return np.array(page), (x0, y0, n, cell)


class LiveTests(unittest.TestCase):
    def test_detect_hard_returns_original_coordinates(self):
        """hard=True يكبّر الصورة داخلياً لكن يجب أن يرجع الزوايا بإحداثيات الصورة الأصلية."""
        page, (x0, y0, n, cell) = _grid_page()
        frame = cv.cvtColor(page, cv.COLOR_GRAY2BGR)
        frame = cv.GaussianBlur(frame, (0, 0), 1.2)
        frame = np.clip(frame.astype("f") + np.random.default_rng(1).normal(0, 9, frame.shape), 0, 255).astype("u1")
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        found = detect(gray, hard=True)
        self.assertIsNotNone(found)
        q, r, c = found
        self.assertEqual((r, c), (n, n))
        # الزوايا يجب أن تكون قريبة من إطار الشبكة في الصورة الأصلية (وليس مكبّرة 1.5x)
        self.assertLess(abs(q[:, 0].min() - (80 + 6)), 25)
        self.assertLess(abs(q[:, 0].max() - (80 + n * cell + 2 * 6 + 10)), 25)

    def test_align_snaps_grid_to_letters(self):
        """align يصحّح إزاحة الشبكة عن الحروف (هامش الإطار)."""
        page, (x0, y0, n, cell) = _grid_page()
        # رباعي مزاح بمقدار 10 بكسل عن الإطار الحقيقي
        side = n * cell + 2 * 6 + 10
        q = np.float32([[80 + 10, 80 + 10], [80 + side + 10, 80 + 10],
                        [80 + side + 10, 80 + side + 10], [80 + 10, 80 + side + 10]])
        aligned = align(page, q, n, n)
        self.assertIsNotNone(aligned)
        # بعد المحاذاة يجب أن تقع مراكز الخلايا على مراكز الحروف
        H = cv.getPerspectiveTransform(aligned, np.float32([[0, 0], [n * CELL, 0], [n * CELL, n * CELL], [0, n * CELL]]))
        centers = np.float32([[(x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell) for c in range(n)] for r in range(n)]).reshape(-1, 1, 2)
        mapped = cv.perspectiveTransform(centers, H).reshape(-1, 2)
        expected = np.float32([[(c + 0.5) * CELL, (r + 0.5) * CELL] for r in range(n) for c in range(n)])
        err = np.linalg.norm(mapped - expected, axis=1).mean()
        self.assertLess(err, 4.0)

    def test_ink_keeps_clean_image_sharp(self):
        """ink لا ينعّم الصور النظيفة (حتى لا تضيع تفاصيل M/N)."""
        page, _ = _grid_page()
        patch = page[40:40 + 10 * CELL, 40:40 + 10 * CELL]
        mask = ink(patch)
        self.assertEqual(mask.shape, patch.shape)
        self.assertGreater(mask.mean(), 5)

    def test_engine_background_does_not_block(self):
        """Engine(background=True) لا يتجمد أثناء القراءة: process يرجع بسرعة."""
        frame = cv.imread("examples/example_1.png")
        e = Engine(WORDS, background=True)
        worst = 0.0
        for _ in range(40):
            t = time.perf_counter()
            e.process(frame)
            worst = max(worst, time.perf_counter() - t)
        self.assertLess(worst, 0.25)          # لا تجمّد طويل
        # بعد انتظار قصير يجب أن يصل إلى TRACK
        for _ in range(40):
            e.process(frame)
            if e.state == "TRACK":
                break
            time.sleep(0.05)
        self.assertEqual(e.state, "TRACK")
        self.assertEqual(sum(map(bool, e.matches.values())), 8)

    def test_new_paper_is_detected_by_correlation(self):
        """ورقة مختلفة (ارتباط منخفض) تُكتشف كـ LOST، والوميض/الضجيج لا."""
        frame = cv.imread("examples/example_1.png")
        e = Engine(WORDS)
        e.process(frame, True)
        self.assertEqual(e.state, "TRACK")
        # نفس الورقة مع ضجيج واختلاف إضاءة: تبقى TRACK
        noisy = np.clip(frame.astype("f") * 0.6 + np.random.default_rng(2).normal(0, 8, frame.shape), 0, 255).astype("u1")
        e.process(noisy)
        self.assertEqual(e.state, "TRACK")
        # ورقة أخرى تماماً: LOST
        other = cv.imread("examples/example_2.jpg")
        other = cv.resize(other, (frame.shape[1], frame.shape[0]))
        e.process(other)
        self.assertEqual(e.state, "LOST")

    def test_latest_frame_returns_newest(self):
        """LatestFrame يعطي أحدث إطار من الكاميرا دون تأخير."""
        from ar_wordsearch.__main__ import LatestFrame

        class FakeCap:
            def __init__(self):
                self.i = 0

            def read(self):
                self.i += 1
                time.sleep(0.005)
                return True, np.full((4, 4, 3), self.i % 255, "u1")

            def get(self, prop):
                return 30

            def release(self):
                pass

        lf = LatestFrame(FakeCap())
        ok, frame = lf.read()
        self.assertTrue(ok)
        self.assertEqual(frame.shape, (4, 4, 3))
        time.sleep(0.05)
        ok, frame2 = lf.read()
        self.assertTrue(ok)
        self.assertNotEqual(int(frame[0, 0, 0]), int(frame2[0, 0, 0]))   # إطار أحدث
        lf.release()

    def test_configure_camera_exists(self):
        from ar_wordsearch.__main__ import configure_camera

        class FakeCap:
            def __init__(self):
                self.props = {}

            def set(self, prop, value):
                self.props[prop] = value
                return True

        cap = FakeCap()
        configure_camera(cap, 1280, 720)
        self.assertEqual(cap.props[cv.CAP_PROP_FRAME_WIDTH], 1280)
        self.assertEqual(cap.props[cv.CAP_PROP_FRAME_HEIGHT], 720)
        self.assertEqual(cap.props[cv.CAP_PROP_BUFFERSIZE], 1)
        self.assertIn(cv.CAP_PROP_FOURCC, cap.props)


if __name__ == "__main__":
    unittest.main()
