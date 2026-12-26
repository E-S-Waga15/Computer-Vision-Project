"""test_app.py: the PySide6 app runs live on the virtual camera (no webcam or paper needed)."""

import os
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtWidgets import QApplication
    import app as ui
except ImportError:            # PySide6 not installed: skip
    ui = None


def pump(qt, seconds, until=None):
    end = time.time() + seconds
    while time.time() < end:
        qt.processEvents()
        time.sleep(0.004)
        if until and until():
            return True
    return False


@unittest.skipIf(ui is None, "PySide6 is not installed")
class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt = QApplication.instance() or QApplication([])
        cls.qt.setStyleSheet(ui.STYLE)

    def test_home_has_three_options(self):
        window = ui.App()
        cards = window.findChildren(ui.ModeCard)
        self.assertEqual([c.kind for c in cards], ["camera", "video", "images"])
        window.close()

    def test_live_on_virtual_camera(self):
        window = ui.App()
        window.resize(1440, 900)
        window.show()
        window.open("camera")
        page = window.page
        page.camera.setCurrentIndex(4)                    # Simulated: hand-held paper
        self.assertTrue(page.camera.currentData().startswith("sim:"))
        page.start()
        locked = pump(self.qt, 25, lambda: page.last and page.last["state"] == "TRACK" and page.frames > 60)
        self.assertTrue(locked, "never reached TRACK; last=%s" % (page.last and page.last["state"]))
        pump(self.qt, 4)
        pk = page.last
        self.assertGreater(sum(pk["found"].values()), 0)
        self.assertIsNotNone(pk["grid"])
        # the UI must keep getting frames while the paper moves (live, not snapshots)
        before = page.frames
        pump(self.qt, 2)
        self.assertGreater(page.frames - before, 20)
        out = Path("results/app")
        out.mkdir(parents=True, exist_ok=True)
        page.grab().save(str(out / "ui_preview.png"))
        # buttons: save frame, record, pause/resume, reset
        stamp = time.time()
        page.do_snap()
        page.toggle_rec()
        pump(self.qt, 2.5)
        page.toggle_rec()
        page.toggle("paused")
        pump(self.qt, 0.5)
        page.toggle("paused")
        page.do_reset()
        pump(self.qt, 1.5)
        saved = [f for f in out.iterdir() if f.stat().st_mtime >= stamp - 1]
        self.assertTrue(any(f.suffix == ".png" and f.name.startswith("snapshot") for f in saved), "no saved frame")
        self.assertTrue(any(f.suffix == ".mp4" for f in saved), "no recording")
        window.close()
        page.shutdown()

    def run_mode(self, mode, media, words, seconds=40):
        window = ui.App()
        window.resize(1440, 900)
        window.show()
        window.open(mode)
        page = window.page
        page.media = media
        page.load_words(words)
        page.start()
        ok = pump(self.qt, seconds, lambda: page.last and page.last["state"] == "TRACK" and any(page.last["found"].values()))
        result = page.last
        window.close()
        page.shutdown()
        self.assertTrue(ok, "%s mode never found a word; last=%s" % (mode, result and result["state"]))
        return result

    def test_images_mode(self):
        result = self.run_mode("images", ["printables/puzzle_12.png"], "printables/puzzle_12_words.txt")
        self.assertGreaterEqual(sum(result["found"].values()), 3)

    def test_video_mode(self):
        result = self.run_mode("video", ["results/simulation.mp4"], "words.txt")
        self.assertGreaterEqual(sum(result["found"].values()), 1)


if __name__ == "__main__":
    unittest.main()
