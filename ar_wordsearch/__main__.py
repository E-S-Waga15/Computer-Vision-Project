"""__main__.py: نقطة التشغيل. أمر واحد:

    python -m ar_wordsearch --source 0 --words words.txt

المصدر (--source) يمكن أن يكون: رقم كاميرا (0 1 2) أو ملف فيديو أو صورة أو مجلد صور
أو رابط كاميرا IP. المفاتيح: S لقطة، Space إيقاف/متابعة، D تصحيح (Debug)،
R إعادة البحث (Reset)، N تبديل المسار (مع --free)، Q أو Esc للخروج.
"""

import os

# حل معروف لبطء/فشل فتح الكاميرا على ويندوز مع OpenCV (يجب ضبطه قبل import cv2)
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import argparse
import json
import re
import sys
import threading
from collections import deque
from itertools import cycle
from pathlib import Path
from time import perf_counter, sleep, time

import cv2 as cv
import numpy as np

from .engine import Engine, COLORS
from .vision import ABC

IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".bmp")


# ----------------------------------------------------------------------------
# الكلمات
# ----------------------------------------------------------------------------
def load_words(path, letters=ABC):
    """يقرأ ملف الكلمات (UTF-8): كلمة بكل سطر. يعيد (الكلمات، الكلمات المرفوضة).

    * يقبل من كلمة واحدة إلى عشر كلمات أو أكثر (الأستاذ: من 1 إلى 10).
    * الحروف الصغيرة تتحول لكبيرة، والفواصل والمسافات تُتجاهل، والمكرر يُحذف.
    * كلمة فيها رموز غير الأبجدية تُرفض مع تحذير بدل أن يتوقف البرنامج.
    """
    text = Path(path).read_text(encoding="utf-8-sig").upper()
    words, skipped = [], []
    for token in re.split(r"[\s,;]+", text):
        if not token:
            continue
        if set(token) <= set(letters):
            if token not in words:
                words.append(token)
        else:
            skipped.append(token)
    return words, skipped


# ----------------------------------------------------------------------------
# الكاميرا والمصادر
# ----------------------------------------------------------------------------
def configure_camera(cap, width, height):
    """إعدادات الكاميرا الحية: MJPG (أسرع وأخف)، دقة 1280x720، Buffer=1، وقفل الفوكس/التعريض.

    قفل الفوكس والتعريض يمنعان "صيد التركيز" وتغيّر الإضاءة المفاجئ أثناء القراءة.
    بعض الكاميرات لا تدعم هذه الخصائص، لذلك نتجاهل الفشل بهدوء.
    """
    cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv.CAP_PROP_AUTOFOCUS, 0)          # قفل الفوكس (إن كان مدعوماً)
    cap.set(cv.CAP_PROP_AUTO_EXPOSURE, 0.25)   # تعريض يدوي (قيمة DirectShow/MSMF الشائعة)


def probe_camera(index, backend, width, height, timeout=10):
    """يحاول فتح كاميرا ويقرأ إطاراً حقيقياً (غير أسود). يعيد (cap, frame) أو None.

    يعمل في Thread منفصل مع مهلة، لأن بعض تعريفات الكاميرا قد "تعلّق" البرنامج.
    """
    result = []

    def worker():
        cap = cv.VideoCapture(index, backend)
        try:
            if cap.isOpened():
                configure_camera(cap, width, height)
                for _ in range(8):
                    ok, frame = cap.read()
                    if not ok and backend == cv.CAP_MSMF:
                        break
                    if ok and cv.mean(frame)[1] > 1:
                        result.append((cap, frame))
                        return
        finally:
            if not result:
                cap.release()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return "timeout"
    return result[0] if result else None


def open_windows_camera(index, width, height):
    """يفتح كاميرا ويندوز: يجرب Media Foundation ثم DirectShow."""
    for backend, label in [(cv.CAP_MSMF, "Media Foundation"), (cv.CAP_DSHOW, "DirectShow")]:
        print(f"Waiting for camera {index} via {label} (up to 10 seconds)...", flush=True)
        found = probe_camera(index, backend, width, height)
        if found == "timeout":
            raise SystemExit("Camera driver timed out. No live image received.")
        if found:
            print("Live image received.", flush=True)
            return found
        print("No usable frames from " + label, flush=True)
        if backend == cv.CAP_MSMF:
            sleep(2)
    raise SystemExit(
        "Camera unavailable or black. Check it in the Windows Camera app, "
        "close other apps using it, or try --list-cameras / another index / a phone camera."
    )


def list_cameras(width, height, limit=5):
    """يطبع الكاميرات المتاحة (فهرس 0..limit-1) ودقة كل واحدة، لتعرف أي رقم تستعمل."""
    backends = (
        [(cv.CAP_DSHOW, "DirectShow"), (cv.CAP_MSMF, "Media Foundation")]
        if sys.platform == "win32"
        else [(cv.CAP_ANY, "default")]
    )
    for index in range(limit):
        for backend, label in backends:
            found = probe_camera(index, backend, width, height, timeout=6)
            if found == "timeout":
                print(f"camera {index} [{label}]: timeout")
            elif found:
                cap, frame = found
                print(f"camera {index} [{label}]: OK {frame.shape[1]}x{frame.shape[0]}")
                cap.release()
                break
        else:
            print(f"camera {index}: not available")


class LatestFrame:
    """يقرأ الكاميرا بخيط مستقل ويعطي أحدث إطار دائماً (لا تأخير من الـ Buffer)."""

    def __init__(self, capture):
        self.cap = capture
        self.ready = threading.Condition()
        self.frame, self.seq, self.used, self.running = None, 0, 0, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                sleep(0.03)
                continue
            with self.ready:
                self.frame, self.seq = frame, self.seq + 1
                self.ready.notify()

    def read(self):
        with self.ready:
            if not self.ready.wait_for(lambda: self.seq != self.used, 1.0):
                return False, None
            self.used = self.seq
            return True, self.frame

    def get(self, prop):
        return self.cap.get(prop)

    def release(self):
        self.running = False
        self.thread.join(2)
        if not self.thread.is_alive():
            self.cap.release()

# [T1 - Video Pipeline] Sedra
# Source: مصدر موحّد (كاميرا/فيديو/مجلد/صورة) بنفس الواجهة. main(): الحلقة + FPS الوسيط + أزمنة المراحل + المفاتيح.
# الكشف يتم على نسخة مصغّرة (850px) لتسريع المعالجة، والقراءة على الإطار الكامل.
class Source:
    """مصدر موحّد: كاميرا أو فيديو أو صورة أو مجلد صور (واجهة واحدة للجميع).

    التكرار على الكائن يعطي (اسم الإطار، الإطار). self.still=True للصور المفردة.
    """

    def __init__(self, source, width=1280, height=720):
        self.sim = None
        self.capture = None
        self.first = None
        if source.startswith("sim:"):
            # كاميرا وهمية للتجربة بدون ورقة/كاميرا: sim:handheld أو sim:turn:seed=3
            from livesim import SimSource

            self.sim = SimSource(source)
            self.live, self.still = False, False
            return
        p = Path(source)
        self.live = source.isdigit()
        self.still = p.is_dir() or p.suffix.lower() in IMAGE_TYPES
        if self.still:
            self.files = (
                sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_TYPES)
                if p.is_dir()
                else [p]
            )
            if not self.files:
                raise SystemExit("No images found in: " + source)
        elif self.live and sys.platform == "win32":
            self.capture, self.first = open_windows_camera(int(source), width, height)
        else:
            self.capture = (
                cv.VideoCapture(int(source)) if self.live else cv.VideoCapture(source)
            )
            if not self.capture.isOpened():
                raise SystemExit("Cannot open source: " + source)
            if self.live:
                configure_camera(self.capture, width, height)
        if self.live and self.capture is not None:
            self.capture = LatestFrame(self.capture)

    def __iter__(self):
        if self.sim:
            yield from self.sim
        elif self.still:
            for file in self.files:
                # imdecode + fromfile يقرأ حتى المسارات التي فيها حروف عربية
                frame = cv.imdecode(np.fromfile(file, dtype=np.uint8), cv.IMREAD_COLOR)
                if frame is not None:
                    yield file.stem, frame
        else:
            failures = 0
            if self.first is not None:
                yield str(int(time() * 1000)), self.first
                self.first = None
            while True:
                ok, frame = self.capture.read()
                if not ok:
                    failures += 1
                    if self.live and failures < 10:
                        cv.waitKey(60)
                        continue
                    if self.live:
                        raise SystemExit("Camera stream interrupted.")
                    break                      # نهاية الفيديو
                failures = 0
                yield str(int(time() * 1000)), frame

    def close(self):
        if self.capture:
            self.capture.release()


# ----------------------------------------------------------------------------
# العرض: شريط الحالة يُرسم على الإطار نفسه
# ----------------------------------------------------------------------------
def display(out, e, fps, debug=False):
    """يرسم فوق الإطار: (Debug) الزوايا ونقاط التتبع وحروف الخلايا، وشريط الحالة بالأعلى.

    الشريط نصف شفاف ويعرض: الحالة + FPS + أزمنة المراحل + الكلمات بألوان خطوطها
    (الكلمة غير الموجودة بلون رمادي، وعلامة ? = وُجدت مع شك) + رسالة مساعدة.
    """
    if debug and e.state not in ("SEARCH", "LOST"):
        cv.polylines(out, [np.int32(e.q)], True, (0, 200, 255), 2)
        for x, y in np.int32(e.points):
            cv.circle(out, (x, y), 2, (0, 210, 60), -1)
        if e.state == "TRACK" and not e.arabic:
            for cell in e.data()["cells"]:
                cv.putText(
                    out,
                    cell["top3"][0][0],
                    tuple(np.int32(cell["center"])),
                    0,
                    0.5,
                    (0, 0, 240),
                    1,
                    cv.LINE_AA,
                )
    height, width = out.shape[:2]
    bar = np.full((380, width, 3), (58, 35, 16), np.uint8)

    def label(s, x, y, color=(245, 245, 245), scale=0.54):
        cv.putText(bar, s, (x, y), 0, scale, color, 1, cv.LINE_AA)

    count = sum(map(bool, e.matches.values()))
    label(
        f"{e.state}    {fps:.1f} FPS    FOUND {count}/{len(e.words)}",
        15,
        24,
        (115, 245, 191),
        0.62,
    )
    label(
        "ms   gray %.1f    pose %.1f    read %.1f    AR %.1f" % tuple(e.times), 15, 47
    )
    x, y = 15, 76
    for color, word in zip(cycle(COLORS), e.words):
        paths = e.matches.get(word)
        s = word + ("?" if paths and paths[0]["substitutions"] else "")
        size = 29 + (len(s) * 16 if e.arabic else cv.getTextSize(s, 0, 0.54, 1)[0][0])
        if x + size > width:                      # سطر جديد إذا امتلأ العرض
            x, y = 15, y + 29
        cv.rectangle(bar, (x, y - 15), (x + 6, y), color if paths else (125, 119, 113), -1)
        shade = (255, 255, 255) if paths else (163, 158, 150)
        if e.arabic:
            from .arabic import label_ar

            label_ar(bar, s, x + 11, y, shade)
        else:
            label(s, x + 11, y, shade)
        x += size
    if getattr(e, "hint", ""):
        y += 29
        label(e.hint, 15, y, (80, 80, 255), 0.6)
    top = min(y + 11, height, bar.shape[0])
    region = out[:top]
    cv.addWeighted(bar[:top, :width], 0.82, region, 0.18, 0, dst=region)
    return out


# ----------------------------------------------------------------------------
# البرنامج الرئيسي
# ----------------------------------------------------------------------------
def save_snapshot(name, view, frame, engine, src, out_dir):
    """يحفظ لقطة الشاشة + ملف JSON بالنتائج (+ الإطار الخام إن كان فيديو/كاميرا)."""
    cv.imencode(".png", view)[1].tofile(out_dir / (name + ".png"))
    (out_dir / (name + ".json")).write_text(json.dumps(engine.data(), indent=2))
    if not src.still:
        cv.imwrite(str(out_dir / (name + "_raw.png")), frame)


def make_parser():
    parser = argparse.ArgumentParser(description="AR Word Search Solver")
    parser.add_argument("--source", default="0", help="camera index, video, image, folder or URL")
    parser.add_argument("--words", default="words.txt", help="UTF-8 file, one word per line (1-10 words)")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--delay", type=int, default=0,
                        help="image folders: auto-advance after N ms (default: wait for Space)")
    parser.add_argument("--record", type=Path, default=None,
                        help="save the processed video (mp4); automatic for video files")
    parser.add_argument("--list-cameras", action="store_true", help="show available cameras and exit")
    for option in ["mirror", "debug", "free", "headless", "arabic"]:
        parser.add_argument("--" + option, action="store_true")
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    if args.list_cameras:
        list_cameras(args.width, args.height)
        return
    letters = ABC
    if args.arabic:
        from .arabic import AR

        letters = AR
    if not Path(args.words).exists():
        parser.error(f"words file not found: {args.words}")
    words, skipped = load_words(args.words, letters)
    for token in skipped:
        print(f"Warning: skipped '{token}' (letters outside the alphabet)", flush=True)
    if not words:
        parser.error("Provide 1-10 words (A-Z), one per line, in the words file.")
    if len(words) > 10:
        print("Note: more than 10 words; colours will repeat.", flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    src = Source(args.source, args.width, args.height)
    if src.sim:
        words = src.sim.words
        print("Virtual camera words: " + " ".join(words), flush=True)
    writer = None
    engine = Engine(words, args.free, args.arabic, background=src.live)
    durations = deque(maxlen=60)               # آخر 60 زمن معالجة لحساب الـ FPS الوسيط
    start = perf_counter()
    if not args.headless:
        cv.namedWindow("Word Search", cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        cv.resizeWindow("Word Search", 1100, 760)
    record_path = args.record
    if record_path is None and not src.live and not src.still:
        record_path = args.out / (Path(args.source.replace(":", "_")).stem + "_solved.mp4")
    try:
        for name, frame in src:
            if args.mirror:
                frame = cv.flip(frame, 1)       # لكاميرات الويب التي تعكس الصورة
            out = engine.process(frame, src.still)
            now = perf_counter()
            durations.append(now - start)       # زمن الإطار الكامل (مع imshow وwaitKey)
            start = now
            fps = 1 / np.median(durations)
            view = display(out.copy(), engine, fps, args.debug)
            if record_path is not None and not src.still:
                if writer is None:
                    rate = src.capture.get(cv.CAP_PROP_FPS) if src.capture else 0
                    rate = rate if 0 < rate <= 240 else 25
                    h, w = view.shape[0] // 2 * 2, view.shape[1] // 2 * 2
                    size = (w, h)
                    record_path.parent.mkdir(exist_ok=True, parents=True)
                    writer = cv.VideoWriter(
                        str(record_path), cv.VideoWriter_fourcc(*"mp4v"), rate, size
                    )
                    if not writer.isOpened():
                        raise SystemExit("Cannot write video: " + str(record_path))
                writer.write(view[:size[1], :size[0]])
            if src.still:
                save_snapshot(name, view, frame, engine, src, args.out)
                print(name, engine.state, [w for w, p in engine.matches.items() if p])
            if not args.headless:
                paused = src.still and not args.delay
                while True:
                    cv.imshow("Word Search", view)
                    timeout = args.delay if (src.still and args.delay) else (0 if paused else 1)
                    key = cv.waitKey(0 if paused else timeout) & 255
                    if (
                        key in (27, ord("q"))
                        or cv.getWindowProperty("Word Search", 0) < 0
                    ):
                        return
                    if key == ord("s"):
                        save_snapshot(name, view, frame, engine, src, args.out)
                    elif key == ord("d"):
                        args.debug = not args.debug
                        view = display(out.copy(), engine, fps, args.debug)
                    elif key == ord("r"):
                        engine = Engine(words, args.free, args.arabic, background=src.live)  # Reset
                        break
                    elif key == ord("n") and args.free and engine.state == "TRACK":
                        engine.index += 1                                   # المسار التالي
                        engine.draw()
                        out = engine.process(frame)
                        view = display(out.copy(), engine, fps, args.debug)
                    elif key == 32:
                        paused = not paused
                    if not paused or key == 13:
                        break
            if src.still:
                start = perf_counter()
        if not durations:
            raise SystemExit("No readable frames.")
        if not src.still and not src.live:
            save_snapshot(name, view, frame, engine, src, args.out)
            print("Recent median FPS", round(fps, 1))
    finally:
        if writer is not None:
            writer.release()
            print("Saved video:", record_path)
        src.close()
        if not args.headless:
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()
