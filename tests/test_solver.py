import unittest
import cv2 as cv
import numpy as np
from ar_wordsearch.vision import ABC, detect, matrix
from ar_wordsearch.search import solve, free_paths, neighbors
from ar_wordsearch.engine import Engine

WORDS = "CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT".split()
TRUTH = [
    "ELSBKQGBCN NGCHCERNBS DHDUUSRBSS MBHEBRMNEJ CAMERAROEN PERDTESIJL IRVRTFDSSS XUILGLDIRW EXICSBTVGP LFVRRENROC".split(),
    "MQLEXVGIOCAH TOADICWPNOAQ UXNSCLYBGRZB SLIVFATGXNLS YOLSJVMKSECP NFWPSEZEORVU FFZFRKGVRXQL GLEXIPSDIADE CDNBSISREISN KDLJRJTYORGR IEDTZADWZPHE KREXMFILTERK".split(),
]


def scores(grid):
    return np.eye(26)[[[ABC.index(x) for x in row] for row in grid]]


class Tests(unittest.TestCase):
    def test_examples(self):
        for i, file in enumerate(["examples/example_1.png", "examples/example_2.jpg"]):
            for k in range(4):
                e = Engine(WORDS)
                e.process(np.rot90(cv.imread(file), k).copy(), True)
                self.assertEqual(matrix(e.scores), TRUTH[i])
                self.assertEqual([w for w, p in e.matches.items() if p], WORDS[:-1])
                self.assertTrue(np.allclose(e.H @ e.inverse, np.eye(3)))

    def test_neighbors(self):
        self.assertEqual(len(neighbors(0, 0, 8, 8)), 3)
        self.assertEqual(len(neighbors(4, 4, 8, 8)), 8)

    def test_search(self):
        a = scores(["ABA", "BCB", "ABA"])
        self.assertEqual(len(solve(a, ["ABA"])["ABA"]), 4)
        self.assertEqual(len(solve(a, ["CA"])["CA"]), 4)
        self.assertFalse(solve(a, ["AXA"])["AXA"])
        a[0, 1, 1] = 0.83
        a[0, 1, 23] = 0.81
        self.assertEqual(solve(a, ["AXA"])["AXA"][0]["substitutions"], [(0, 1)])

    def test_bent(self):
        paths = free_paths(["CA", "EM"], ["CAME", "CAMC"])
        self.assertEqual(len(paths["CAME"]), 1)
        self.assertFalse(paths["CAMC"])

    def test_empty(self):
        page = np.full((500, 500), 255, "uint8")
        self.assertIsNone(detect(page))
        cv.rectangle(page, (40, 40), (460, 460), 0, 4)
        cv.putText(page, "WORD SEARCH", (80, 150), 0, 1, 0, 2)
        self.assertIsNone(detect(page))

    def test_stream(self):
        e = Engine(WORDS)
        for file in ["examples/example_2.jpg", "examples/example_1.png"]:
            im = cv.imread(file)
            im = cv.resize(im, (int(720 * im.shape[1] / im.shape[0]), 720))
            im = cv.copyMakeBorder(im, 0, 0, 0, 1280 - im.shape[1], 0)
            for _ in range(12):
                e.process(im)
            self.assertEqual(e.state, "TRACK")
            self.assertEqual(sum(map(bool, e.matches.values())), 8)


class FixesTests(unittest.TestCase):
    """اختبارات الإصلاحات: عدد الكلمات، الخطوط المرفقة، شريط الحالة، وسقف المسارات."""

    def test_words_file_one_to_ten(self):
        import tempfile
        from pathlib import Path
        from ar_wordsearch.__main__ import load_words

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "w.txt"
            path.write_text("camera\n", encoding="utf-8")
            self.assertEqual(load_words(path)[0], ["CAMERA"])           # كلمة واحدة تكفي
            path.write_text("\ufeffcamera, pixel\r\nPIXEL  edge-x\n\n", encoding="utf-8")
            words, skipped = load_words(path)
            self.assertEqual(words, ["CAMERA", "PIXEL"])                  # المكرر يُحذف
            self.assertEqual(skipped, ["EDGE-X"])                         # رمز غريب: تحذير فقط

    def test_templates_do_not_need_windows_fonts(self):
        from ar_wordsearch.vision import templates, _load_faces

        faces, bold = _load_faces()
        self.assertGreaterEqual(len(faces), 6)                            # الخطوط المرفقة موجودة
        self.assertIsNotNone(bold)
        vs, ws, vf, wf = templates()
        self.assertEqual(len(vs) % 26, 0)
        self.assertEqual(vs.shape, vf.shape)

    def test_status_bar_is_on_the_frame(self):
        from ar_wordsearch.__main__ import display

        frame = cv.imread("examples/example_1.png")
        e = Engine(WORDS)
        out = e.process(frame, True)
        view = display(out.copy(), e, 30.0)
        self.assertEqual(view.shape, frame.shape)          # نفس حجم الإطار: الشريط عليه لا تحته
        self.assertTrue((view[:50] != out[:50]).any())

    def test_free_paths_budget(self):
        import time

        t = time.perf_counter()
        paths = free_paths(["A" * 16] * 16, ["AAAAAAAA"])      # حالة سيئة: حرف واحد مكرر
        self.assertLess(time.perf_counter() - t, 5)
        self.assertLessEqual(len(paths["AAAAAAAA"]), 50)

    def test_blur_gives_hint_not_silence(self):
        frame = cv.imread("examples/example_2.jpg")
        blurred = cv.GaussianBlur(frame, (0, 0), 6)
        e = Engine(WORDS)
        # ورقة مطبوعة غير حادة: لا نقرأ بل نعرض رسالة مساعدة بعد الانتظار
        for _ in range(30):
            e.process(blurred)
        self.assertIn(e.state, ("SEARCH", "LOCK"))
        self.assertNotEqual(e.state, "TRACK")
