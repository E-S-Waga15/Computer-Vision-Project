import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import cv2 as cv
import numpy as np
import scratch as s


class Scratch(unittest.TestCase):
    def test_reference(self):
        im = cv.imread("examples/example_1.png", 0)[255:355, 105:205]
        a = np.uint8(im < 100)
        for f, op in zip([s.erode, s.dilate, s.opening, s.closing], range(4)):
            np.testing.assert_array_equal(
                f(a), cv.morphologyEx(a, op, np.ones((3, 3), "uint8"))
            )
        n, l = s.components(a)
        self.assertEqual(n, cv.connectedComponents(a)[0])
        np.testing.assert_array_equal(l > 0, a)
        sub = im[20:40, 20:40]
        np.testing.assert_allclose(
            s.ncc(im, sub), cv.matchTemplate(im, sub, cv.TM_CCOEFF_NORMED), atol=0.001
        )
        src = np.random.default_rng(4).uniform(0, 100, (24, 2))
        H = np.array([[1, 0.02, 3], [0.03, 0.96, 2], [0.0005, 0, 1.0]])
        dst = cv.perspectiveTransform(src[:, None], H)[:, 0]
        dst[:5] += 60
        fit, mask = s.ransac(src, dst)
        self.assertEqual(mask.sum(), 19)
        np.testing.assert_allclose(fit, H, atol=1e-6)
        np.testing.assert_allclose(
            s.inverse_warp(im, H, (95, 95)), cv.warpPerspective(im, H, (95, 95)), atol=8
        )
