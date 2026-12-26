"""app.py: AR Word Search desktop app (PySide6).

Home screen -> choose a source:  Live camera  |  Video + word list  |  Images + word list.
Work screen -> live video in the middle (the AR lines are drawn on the paper itself),
               controls on the side, live analytics underneath.

Everything is processed live on a worker thread, frame by frame. The UI always shows the
newest frame only (no queue, no lag), and there are no "snapshots" in the loop.

Run:  python app.py        (or scripts/windows/run_app.cmd)
"""
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QFontMetrics, QIcon, QImage, QKeySequence, QLinearGradient,
                           QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QShortcut)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QProgressBar,
                               QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

from ar_wordsearch.__main__ import Source, load_words
from ar_wordsearch.engine import COLORS, Engine
from ar_wordsearch.vision import matrix

BASE = Path(__file__).resolve().parent
OUT = BASE / "results" / "app"

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
BG, PANEL, PANEL2, LINE = "#0B1220", "#121B2D", "#18233A", "#25324D"
TEXT, MUTED = "#E6EDF7", "#8A97B0"
ACCENT, GOOD, WARN, BAD, VIOLET = "#38BDF8", "#34D399", "#FBBF24", "#F87171", "#A78BFA"
STATE_COLOR = {"SEARCH": "#64748B", "LOCK": WARN, "READ": VIOLET, "TRACK": GOOD, "LOST": BAD}
STATE_TEXT = {
    "SEARCH": "Looking for the puzzle",
    "LOCK": "Puzzle found, locking on",
    "READ": "Reading the letters",
    "TRACK": "Tracking live",
    "LOST": "Puzzle lost",
}
GUIDE = {
    "SEARCH": "Hold the puzzle in front of the camera. Keep the whole black frame in view.",
    "LOCK": "Puzzle found. Hold it steady for a moment.",
    "READ": "Reading the letters...",
    "TRACK": "",
    "LOST": "Lost the puzzle. Bring it back into view.",
}
HINTS = {
    "IMAGE TOO BLURRY: FIX FOCUS / MORE LIGHT": "Image is blurry: improve focus or add light.",
    "HOLD THE PAPER STILL": "Hold the paper still.",
}
SIM_SCENES = [
    ("Simulated: hand-held paper", "sim:handheld:loop"),
    ("Simulated: rotating paper", "sim:turn:loop"),
    ("Simulated: moving closer / away", "sim:approach:loop"),
    ("Simulated: hand over the paper", "sim:hand:loop"),
    ("Simulated: swap the paper", "sim:swap:loop"),
    ("Simulated: dim light", "sim:dim:loop"),
]
STYLE = f"""
QMainWindow, QWidget {{ background:{BG}; color:{TEXT}; font-family:'Segoe UI','Inter','Arial'; font-size:13px; }}
QLabel {{ background:transparent; }}
QFrame#card {{ background:{PANEL}; border:1px solid {LINE}; border-radius:10px; }}
QFrame#subcard {{ background:{PANEL2}; border:1px solid {LINE}; border-radius:8px; }}
QLabel#cardtitle {{ color:{MUTED}; font-size:11px; font-weight:600; letter-spacing:1px; }}
QPushButton {{ background:{PANEL2}; border:1px solid {LINE}; border-radius:7px; padding:8px 14px; color:{TEXT}; }}
QPushButton:hover {{ border-color:{ACCENT}; background:#1E2C49; }}
QPushButton:pressed {{ background:#223355; }}
QPushButton:disabled {{ color:#55607A; border-color:#1D2740; }}
QPushButton#primary {{ background:{ACCENT}; color:#04202E; border:none; font-weight:700; }}
QPushButton#primary:hover {{ background:#67CDFB; }}
QPushButton#danger {{ background:#3A1F28; border-color:#7A2F3B; color:{BAD}; font-weight:700; }}
QPushButton#danger:hover {{ background:#4A2530; }}
QPushButton#rec[recording="true"] {{ background:#5B1F2A; border-color:{BAD}; color:white; }}
QPushButton#back {{ background:transparent; border:none; color:{MUTED}; padding:6px 10px; }}
QPushButton#back:hover {{ color:{TEXT}; }}
QComboBox {{ background:{PANEL2}; border:1px solid {LINE}; border-radius:7px; padding:7px 10px; }}
QComboBox QAbstractItemView {{ background:{PANEL2}; selection-background-color:#27406B; border:1px solid {LINE}; }}
QCheckBox {{ background:transparent; spacing:8px; }}
QCheckBox::indicator {{ width:16px; height:16px; border-radius:4px; border:1px solid {LINE}; background:{PANEL2}; }}
QCheckBox::indicator:checked {{ background:{ACCENT}; border-color:{ACCENT}; }}
QListWidget {{ background:{PANEL2}; border:none; outline:0; }}
QListWidget::item {{ padding:4px 6px; border-radius:5px; }}
QListWidget QScrollBar:vertical {{ background:transparent; width:8px; margin:2px 0 2px 2px; border:none; }}
QListWidget QScrollBar::handle:vertical {{ background:{LINE}; border-radius:4px; min-height:32px; }}
QListWidget QScrollBar::handle:vertical:hover {{ background:#33466B; }}
QListWidget QScrollBar::add-line:vertical, QListWidget QScrollBar::sub-line:vertical {{ height:0; border:none; background:transparent; }}
QListWidget QScrollBar::add-page:vertical, QListWidget QScrollBar::sub-page:vertical {{ background:transparent; }}
QProgressBar {{ background:{PANEL2}; border:none; border-radius:3px; max-height:6px; }}
QProgressBar::chunk {{ background:{ACCENT}; border-radius:3px; }}
QToolTip {{ background:{PANEL2}; color:{TEXT}; border:1px solid {LINE}; }}
"""


def color(hex_or_rgb, alpha=255):
    c = QColor(*hex_or_rgb) if isinstance(hex_or_rgb, tuple) else QColor(hex_or_rgb)
    c.setAlpha(alpha)
    return c


def word_color(i):
    b, g, r = COLORS[i % len(COLORS)]
    return QColor(r, g, b)


def font(size, bold=False):
    f = QFont("Segoe UI", 1)
    f.setPixelSize(size)
    f.setBold(bold)
    return f


def chip(p, x, y, text, fill, fg="#06101C", size=12, alpha=235):
    """Rounded label drawn with QPainter. Returns its width."""
    p.setFont(font(size, True))
    w = QFontMetrics(p.font()).horizontalAdvance(text) + 18
    p.setPen(Qt.NoPen)
    p.setBrush(color(fill, alpha))
    p.drawRoundedRect(QRectF(x, y, w, size + 12), (size + 12) / 2, (size + 12) / 2)
    p.setPen(color(fg))
    p.drawText(QRectF(x, y, w, size + 12), Qt.AlignCenter, text)
    return w


# ---------------------------------------------------------------------------
# Worker: all the live processing happens here
# ---------------------------------------------------------------------------
def make_packet(engine, out, fps, progress=None):
    h, w = out.shape[:2]
    p = dict(
        image=QImage(out.data, w, h, 3 * w, QImage.Format_BGR888).copy(),
        state=engine.state, fps=fps, times=list(engine.times), error=float(engine.error),
        drift=float(engine.drift), votes=len(engine.votes), hint=engine.hint, size=(w, h),
        found={k: bool(v) for k, v in engine.matches.items()},
        doubt={k for k, v in engine.matches.items() if v and v[0].get("substitutions")},
        grid=None, conf=None, margin=None, paths={}, side=0.0, angle=None, hidden=0.0, progress=progress,
    )
    if engine.state in ("LOCK", "READ", "TRACK") and hasattr(engine, "q"):
        q = np.asarray(engine.q, float)
        if hasattr(engine, "r"):
            p["side"] = cv.arcLength(q.astype("f"), True) / (2 * (engine.r + engine.c))
        else:
            p["side"] = cv.arcLength(q.astype("f"), True) / 40
        d = q[1] - q[0]
        p["angle"] = float(np.degrees(np.arctan2(d[1], d[0])))
    if engine.state == "TRACK":
        top = np.sort(engine.scores, axis=2)
        p["grid"], p["conf"], p["margin"] = matrix(engine.scores), top[:, :, -1], top[:, :, -1] - top[:, :, -2]
        p["paths"] = {k: [path["cells"] for path in v] for k, v in engine.matches.items() if v}
        if engine.hidden is not None:
            p["hidden"] = float(np.mean(engine.hidden))
    return p


class Worker(QThread):
    ready = Signal()
    failed = Signal(str)
    notice = Signal(str)
    words_set = Signal(list)
    finished_ok = Signal(str)

    def __init__(self, mode, source, words, arabic, free, mirror):
        super().__init__()
        self.mode, self.source, self.words = mode, source, words
        self.arabic, self.free, self.mirror = arabic, free, mirror
        self.stop = self.paused = self.reset = self.snap = self.rec = False
        self.index, self.mailbox, self.signalled = 0, None, False

    # -- UI side ---------------------------------------------------------
    def take(self):
        self.signalled = False
        packet, self.mailbox = self.mailbox, None
        return packet

    # -- worker side -----------------------------------------------------
    def post(self, packet):
        self.mailbox = packet
        if not self.signalled:
            self.signalled = True
            self.ready.emit()

    def engine(self, background):
        return Engine(self.words, self.free, self.arabic, background=background)

    def save(self, image, name):
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}_{datetime.now():%H%M%S}.png"
        cv.imencode(".png", image)[1].tofile(str(path))
        self.notice.emit(f"Saved {path.name}")

    def run(self):
        try:
            self.run_images() if self.mode == "images" else self.run_stream()
        except BaseException as error:        # Source raises SystemExit when a camera fails
            self.failed.emit(str(error) or error.__class__.__name__)

    def run_images(self):
        done, last = (-1, False), None
        while not self.stop:
            key = (self.index, self.reset)
            if done != key or self.snap:
                done = key
                self.reset = False
                path = self.source[self.index]
                frame = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("Cannot read image: " + path)
                if self.mirror:
                    frame = cv.flip(frame, 1)
                engine = self.engine(False)
                out = engine.process(frame, True)
                if self.snap:
                    self.save(out, Path(path).stem)
                    self.snap = False
                self.post(make_packet(engine, out, 0.0, (self.index + 1) / len(self.source)))
            self.msleep(30)

    def run_stream(self):
        src = Source(self.source)
        writer, loop = None, deque(maxlen=30)
        try:
            if src.sim:
                self.words = src.sim.words
                self.words_set.emit(list(self.words))
            engine = self.engine(True)
            video_rate = 0
            if self.mode == "video" and src.capture is not None:
                video_rate = src.capture.get(cv.CAP_PROP_FPS) or 25
            total = src.capture.get(cv.CAP_PROP_FRAME_COUNT) if self.mode == "video" and src.capture else 0
            tick, n = time.perf_counter(), 0
            for _, frame in src:
                if self.stop:
                    break
                while self.paused and not self.stop:
                    if self.snap:
                        self.save(out, "snapshot")
                        self.snap = False
                    self.msleep(30)
                if self.mirror:
                    frame = cv.flip(frame, 1)
                if self.reset:
                    engine, self.reset = self.engine(True), False
                out = engine.process(frame)
                n += 1
                if self.snap:
                    self.save(out, "snapshot")
                    self.snap = False
                if self.rec and writer is None:
                    OUT.mkdir(parents=True, exist_ok=True)
                    target = OUT / f"rec_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    rate = video_rate or max(10.0, min(30.0, 1 / max(np.median(loop), 1e-3) if loop else 25.0))
                    writer = cv.VideoWriter(str(target), cv.VideoWriter_fourcc(*"mp4v"), rate, (out.shape[1], out.shape[0]))
                    self.notice.emit(f"Recording to {target.name}")
                if writer is not None:
                    writer.write(out)
                    if not self.rec:
                        writer.release()
                        writer = None
                        self.notice.emit("Recording saved in results/app")
                if video_rate:                       # play video files at their own speed
                    time.sleep(max(0.0, 1 / video_rate - (time.perf_counter() - tick)))
                now = time.perf_counter()
                loop.append(now - tick)
                tick = now
                progress = (src.capture.get(cv.CAP_PROP_POS_FRAMES) / total) if total else None
                self.post(make_packet(engine, out, 1 / max(float(np.median(loop)), 1e-3), progress))
            if not self.stop:
                self.finished_ok.emit("Finished. The processed video was recorded." if writer else "Finished.")
        finally:
            if writer:
                writer.release()
            src.close()


# ---------------------------------------------------------------------------
# Widgets
# ---------------------------------------------------------------------------
class Card(QFrame):
    def __init__(self, title, body):
        super().__init__()
        self.setObjectName("card")
        box = QVBoxLayout(self)
        box.setContentsMargins(14, 10, 14, 12)
        box.setSpacing(8)
        label = QLabel(title.upper())
        label.setObjectName("cardtitle")
        box.addWidget(label)
        if isinstance(body, QWidget):
            box.addWidget(body, 1)
        else:
            box.addLayout(body, 1)


class VideoView(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(560, 340)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image, self.state, self.hint = None, "SEARCH", ""
        self.message, self.rec, self.blink, self.running = "Press Start", False, True, False
        QTimer(self, timeout=self.toggle_blink).start(500)

    def toggle_blink(self):
        self.blink = not self.blink
        if self.rec:
            self.update()

    def show_frame(self, image, state, hint):
        self.image, self.state, self.hint = image, state, hint
        self.update()

    def clear(self, message):
        self.image, self.message = None, message
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform | QPainter.TextAntialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, 12, 12)
        p.setClipPath(path)
        p.fillRect(self.rect(), color("#060B14"))
        if self.image is not None:
            iw, ih = self.image.width(), self.image.height()
            s = min(r.width() / iw, r.height() / ih)
            box = QRectF(r.center().x() - iw * s / 2, r.center().y() - ih * s / 2, iw * s, ih * s)
            p.drawImage(box, self.image)
            p.setClipping(False)
            chip(p, box.left() + 12, box.top() + 12, self.state, STATE_COLOR.get(self.state, MUTED))
            text = HINTS.get(self.hint, self.hint) or GUIDE.get(self.state, "")
            if text:
                p.setFont(font(15, True))
                w = QFontMetrics(p.font()).horizontalAdvance(text) + 36
                banner = QRectF(box.center().x() - w / 2, box.bottom() - 52, w, 36)
                p.setPen(Qt.NoPen)
                p.setBrush(color("#05101C", 205))
                p.drawRoundedRect(banner, 18, 18)
                p.setPen(color(WARN if self.hint else TEXT))
                p.drawText(banner, Qt.AlignCenter, text)
            if self.rec and self.blink:
                p.setBrush(color(BAD))
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPointF(box.right() - 70, box.top() + 27), 6, 6)
                p.setPen(color("white"))
                p.setFont(font(13, True))
                p.drawText(QRectF(box.right() - 58, box.top() + 14, 50, 26), Qt.AlignVCenter, "REC")
        else:
            p.setPen(color(MUTED))
            p.setFont(font(18))
            p.drawText(r, Qt.AlignCenter, self.message)
        p.setClipping(False)
        p.setPen(QPen(color(LINE), 1))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r, 12, 12)


class Pipeline(QWidget):
    """The five states as pills, plus a colored timeline of the recent states."""
    ORDER = ["SEARCH", "LOCK", "READ", "TRACK", "LOST"]

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.state, self.seen, self.history = "SEARCH", set(), deque(maxlen=360)

    def push(self, state):
        self.state = state
        self.seen.add(state)
        self.history.append(state)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, gap = self.width(), 18
        pill = (w - gap * 4) / 5
        for i, name in enumerate(self.ORDER):
            x, active = i * (pill + gap), name == self.state
            r = QRectF(x, 2, pill, 34)
            p.setPen(QPen(color(STATE_COLOR[name], 255 if active or name in self.seen else 90), 1.5))
            p.setBrush(color(STATE_COLOR[name], 255) if active else color(PANEL2))
            p.drawRoundedRect(r, 17, 17)
            p.setPen(color("#06101C") if active else color(TEXT if name in self.seen else MUTED))
            p.setFont(font(12, True))
            p.drawText(r, Qt.AlignCenter, name)
            if i < 4:
                p.setPen(QPen(color(LINE), 2))
                p.drawLine(QPointF(x + pill + 3, 19), QPointF(x + pill + gap - 3, 19))
        p.setPen(color(STATE_COLOR[self.state]))
        p.setFont(font(13, True))
        p.drawText(QRectF(0, 44, w, 20), Qt.AlignLeft | Qt.AlignVCenter, STATE_TEXT[self.state])
        top, height = 72, 16
        p.setPen(Qt.NoPen)
        p.setBrush(color(PANEL2))
        p.drawRoundedRect(QRectF(0, top, w, height), 5, 5)
        if self.history:
            step = w / self.history.maxlen
            x = w - len(self.history) * step
            for s in self.history:
                p.setBrush(color(STATE_COLOR[s]))
                p.drawRect(QRectF(x, top, step + 0.6, height))
                x += step
        p.setPen(color(MUTED))
        p.setFont(font(11))
        p.drawText(QRectF(0, top + 20, w, 16), Qt.AlignLeft | Qt.AlignVCenter, "state timeline (recent frames)")


class Spark(QWidget):
    def __init__(self, title, unit, target=None, tone=ACCENT, floor=0.0, cap=None, lower_is_better=False):
        super().__init__()
        self.title, self.unit, self.target, self.tone = title, unit, target, tone
        self.floor, self.cap, self.low = floor, cap, lower_is_better
        self.values = deque(maxlen=150)
        self.setMinimumHeight(86)

    def push(self, v):
        self.values.append(float(v))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        vals = list(self.values) or [0.0]
        top = self.cap or max(max(vals) * 1.25, (self.target or 0) * 1.4, 1.0)
        cur = vals[-1]
        ok = (cur <= self.target) if self.low else (cur >= self.target) if self.target else True
        tone = self.tone if ok else BAD
        p.setPen(color(MUTED))
        p.setFont(font(11))
        p.drawText(QRectF(0, 0, w, 16), Qt.AlignLeft, self.title)
        p.setPen(color(tone))
        p.setFont(font(22, True))
        p.drawText(QRectF(0, 14, 120, 32), Qt.AlignLeft | Qt.AlignVCenter, f"{cur:.1f}")
        p.setPen(color(MUTED))
        p.setFont(font(11))
        p.drawText(QRectF(62 if cur < 100 else 70, 24, 60, 20), Qt.AlignLeft | Qt.AlignVCenter, self.unit)
        area = QRectF(0, 48, w, h - 50)
        p.setPen(Qt.NoPen)
        p.setBrush(color(PANEL2))
        p.drawRoundedRect(area, 6, 6)
        if self.target:
            y = area.bottom() - min(1.0, self.target / top) * area.height()
            p.setPen(QPen(color(MUTED, 140), 1, Qt.DashLine))
            p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
        if len(vals) > 1:
            pts = [QPointF(area.left() + i * area.width() / (self.values.maxlen - 1) + area.width() * (1 - len(vals) / self.values.maxlen),
                           area.bottom() - min(1.0, max(0.0, (v - self.floor) / (top - self.floor))) * (area.height() - 4) - 2)
                   for i, v in enumerate(vals)]
            fill = QPolygonF(pts + [QPointF(pts[-1].x(), area.bottom()), QPointF(pts[0].x(), area.bottom())])
            grad = QLinearGradient(0, area.top(), 0, area.bottom())
            grad.setColorAt(0, color(tone, 90))
            grad.setColorAt(1, color(tone, 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(grad))
            p.drawPolygon(fill)
            p.setPen(QPen(color(tone), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPolyline(QPolygonF(pts))


class StageBar(QWidget):
    NAMES = [("prepare", "#475569"), ("detect / track", ACCENT), ("read", VIOLET), ("draw AR", GOOD)]

    def __init__(self):
        super().__init__()
        self.times = [0, 0, 0, 0]
        self.setMinimumHeight(52)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w = self.width()
        total = max(sum(self.times), 1e-6)
        p.setPen(color(MUTED))
        p.setFont(font(11))
        p.drawText(QRectF(0, 0, w, 16), Qt.AlignLeft, f"per-frame time: {total:.1f} ms")
        p.setPen(Qt.NoPen)
        p.setBrush(color(PANEL2))
        p.drawRoundedRect(QRectF(0, 20, w, 12), 6, 6)
        x = 0.0
        for t, (name, c) in zip(self.times, self.NAMES):
            seg = w * t / total
            p.setBrush(color(c))
            p.drawRect(QRectF(x, 20, seg, 12))
            x += seg
        x = 0
        p.setFont(font(11))
        for t, (name, c) in zip(self.times, self.NAMES):
            p.setBrush(color(c))
            p.drawEllipse(QPointF(x + 5, 44), 4, 4)
            text = f"{name} {t:.1f}"
            p.setPen(color(TEXT))
            p.drawText(QRectF(x + 12, 36, 130, 16), Qt.AlignLeft | Qt.AlignVCenter, text)
            p.setPen(Qt.NoPen)
            x += QFontMetrics(p.font()).horizontalAdvance(text) + 28


class Tile(QWidget):
    def __init__(self, title, unit=""):
        super().__init__()
        self.title, self.unit, self.value, self.tone = title, unit, "-", MUTED
        self.setMinimumSize(100, 54)

    def set(self, value, tone=TEXT):
        if (value, tone) != (self.value, self.tone):
            self.value, self.tone = value, tone
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(0, 0, -1, -1)
        p.setPen(QPen(color(LINE), 1))
        p.setBrush(color(PANEL2))
        p.drawRoundedRect(r, 8, 8)
        p.setPen(color(MUTED))
        p.setFont(font(10))
        p.drawText(QRectF(10, 5, r.width() - 12, 14), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        p.setPen(color(self.tone))
        p.setFont(font(19, True))
        p.drawText(QRectF(10, 19, r.width() - 12, 30), Qt.AlignLeft | Qt.AlignVCenter, f"{self.value}")
        if self.unit and self.value != "-":
            adv = QFontMetrics(p.font()).horizontalAdvance(str(self.value))
            p.setPen(color(MUTED))
            p.setFont(font(11))
            p.drawText(QRectF(14 + adv, 22, 50, 26), Qt.AlignLeft | Qt.AlignVCenter, self.unit)


class GridView(QWidget):
    """The letters the system read, with found words highlighted and shaky cells outlined."""

    def __init__(self):
        super().__init__()
        self.packet = None
        self.setMinimumSize(250, 180)

    def set_packet(self, packet):
        self.packet = packet if packet and packet.get("grid") else None
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        pk = self.packet
        if not pk:
            p.setPen(color(MUTED))
            p.setFont(font(13))
            p.drawText(self.rect(), Qt.AlignCenter, "The letters appear here after reading")
            return
        grid, conf, margin = pk["grid"], pk["conf"], pk["margin"]
        rows, cols = len(grid), len(grid[0])
        s = min(self.width() / cols, self.height() / rows)
        ox, oy = (self.width() - s * cols) / 2, (self.height() - s * rows) / 2

        def center(r, c):
            return QPointF(ox + (c + 0.5) * s, oy + (r + 0.5) * s)

        for i, (word, groups) in enumerate(pk["paths"].items()):
            col = word_color(list(pk["found"]).index(word))
            for cells in groups:
                pen = QPen(color((col.red(), col.green(), col.blue()), 120), s * 0.74)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                path = QPainterPath(center(*cells[0]))
                for cell in cells[1:]:
                    path.lineTo(center(*cell))
                if len(cells) == 1:
                    path.lineTo(center(*cells[0]) + QPointF(0.01, 0))
                p.setBrush(Qt.NoBrush)
                p.drawPath(path)
        p.setFont(font(max(9, int(s * 0.5)), True))
        shaky = 0
        for r in range(rows):
            for c in range(cols):
                weak = conf[r][c] < 0.80 or margin[r][c] < 0.03
                shaky += weak
                rect = QRectF(ox + c * s, oy + r * s, s, s)
                if weak:
                    p.setPen(QPen(color(WARN), 1.6))
                    p.setBrush(Qt.NoBrush)
                    p.drawRoundedRect(rect.adjusted(2, 2, -2, -2), 4, 4)
                p.setPen(color(TEXT if not weak else WARN))
                p.drawText(rect, Qt.AlignCenter, grid[r][c])


class ModeCard(QPushButton):
    def __init__(self, kind, title, text, key, tone):
        super().__init__()
        self.kind, self.title, self.text, self.key, self.tone = kind, title, text, key, tone
        self.setFixedSize(330, 320)
        self.setCursor(Qt.PointingHandCursor)
        self.hover = False

    def enterEvent(self, e):
        self.hover = True
        self.update()

    def leaveEvent(self, e):
        self.hover = False
        self.update()

    def icon_art(self, p, cx, cy):
        c = color(self.tone)
        p.setPen(QPen(c, 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        if self.kind == "camera":
            p.drawRoundedRect(QRectF(cx - 46, cy - 26, 92, 62), 12, 12)
            p.drawEllipse(QPointF(cx, cy + 5), 20, 20)
            p.drawRoundedRect(QRectF(cx - 22, cy - 40, 34, 14), 4, 4)
            p.setBrush(color(self.tone, 90))
            p.drawEllipse(QPointF(cx, cy + 5), 10, 10)
        elif self.kind == "video":
            p.drawRoundedRect(QRectF(cx - 48, cy - 32, 96, 68), 10, 10)
            for k in range(4):
                p.drawLine(QPointF(cx - 48, cy - 20 + k * 16), QPointF(cx - 38, cy - 20 + k * 16))
                p.drawLine(QPointF(cx + 38, cy - 20 + k * 16), QPointF(cx + 48, cy - 20 + k * 16))
            p.setBrush(c)
            p.drawPolygon(QPolygonF([QPointF(cx - 12, cy - 14), QPointF(cx - 12, cy + 18), QPointF(cx + 16, cy + 2)]))
        else:
            p.drawRoundedRect(QRectF(cx - 48, cy - 34, 96, 72), 10, 10)
            p.drawEllipse(QPointF(cx + 22, cy - 14), 8, 8)
            p.setBrush(color(self.tone, 90))
            p.drawPolygon(QPolygonF([QPointF(cx - 44, cy + 34), QPointF(cx - 14, cy - 4), QPointF(cx + 4, cy + 16),
                                     QPointF(cx + 18, cy + 4), QPointF(cx + 44, cy + 34)]))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        r = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        p.setPen(QPen(color(self.tone if self.hover else LINE), 2))
        grad = QLinearGradient(r.topLeft(), r.bottomRight())
        grad.setColorAt(0, color("#17233B" if self.hover else PANEL))
        grad.setColorAt(1, color(PANEL))
        p.setBrush(QBrush(grad))
        p.drawRoundedRect(r, 18, 18)
        self.icon_art(p, r.center().x(), r.top() + 100)
        p.setPen(color(TEXT))
        p.setFont(font(22, True))
        p.drawText(QRectF(r.left(), r.top() + 160, r.width(), 36), Qt.AlignCenter, self.title)
        p.setPen(color(MUTED))
        p.setFont(font(14))
        p.drawText(QRectF(r.left() + 24, r.top() + 200, r.width() - 48, 56), Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self.text)
        chip(p, r.center().x() - 38, r.bottom() - 44, f"Press {self.key}", PANEL2, MUTED, 11, 255)


class Banner(QWidget):
    """A tiny word-search grid with a highlighted word, used on the home screen."""
    ROWS = ("QKWORDZP", "MSEARCHT", "LBNVXCGJ")

    def __init__(self):
        super().__init__()
        self.setFixedSize(8 * 46 + 12, 3 * 46 + 12)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(color(ACCENT, 110))
        p.drawRoundedRect(QRectF(6 + 2 * 46 + 3, 6 + 3, 4 * 46 - 6, 40), 20, 20)
        p.setBrush(color(GOOD, 110))
        p.drawRoundedRect(QRectF(6 + 46 + 3, 6 + 46 + 3, 6 * 46 - 6, 40), 20, 20)
        p.setFont(QFont("Consolas", 17, QFont.Bold))
        p.setPen(color(TEXT))
        for r, row in enumerate(self.ROWS):
            for c, ch in enumerate(row):
                p.drawText(QRectF(6 + c * 46, 6 + r * 46, 46, 46), Qt.AlignCenter, ch)
        p.setPen(QPen(color(LINE), 2))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(2, 2, self.width() - 4, self.height() - 4), 10, 10)


# ---------------------------------------------------------------------------
# Work screen
# ---------------------------------------------------------------------------
class WorkPage(QWidget):
    TITLES = {"camera": "Live camera", "video": "Video + word list", "images": "Images + word list"}

    def __init__(self, mode, back):
        super().__init__()
        self.mode, self.worker, self.media = mode, None, []
        self.words, self.arabic = [], False
        self.words_path = str(BASE / "words.txt")
        self.last, self.stats = None, deque(maxlen=200)
        self.frames, self.t0 = 0, time.perf_counter()

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 10, 16, 14)
        root.setSpacing(10)

        top = QHBoxLayout()
        b = QPushButton("< Back")
        b.setObjectName("back")
        b.clicked.connect(back)
        top.addWidget(b)
        title = QLabel(self.TITLES[mode])
        title.setFont(font(18, True))
        top.addWidget(title)
        top.addStretch()
        self.status = QLabel("Ready")
        self.status.setStyleSheet(f"color:{MUTED}")
        top.addWidget(self.status)
        root.addLayout(top)

        middle = QHBoxLayout()
        middle.setSpacing(12)
        self.view = VideoView()
        middle.addWidget(self.view, 1)
        middle.addWidget(self.build_side())
        root.addLayout(middle, 1)
        root.addWidget(self.build_analytics())

        for key, fn in [("Space", lambda: self.toggle("paused")), ("R", self.do_reset), ("S", self.do_snap),
                        ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1))]:
            QShortcut(QKeySequence(key), self, activated=fn)
        self.timer = QTimer(self, timeout=self.refresh)
        self.timer.start(100)
        self.load_words(self.words_path, quiet=True)
        if mode == "camera":
            QTimer.singleShot(200, self.start)

    # -- layout ----------------------------------------------------------
    def build_side(self):
        side = QWidget()
        side.setFixedWidth(340)
        box = QVBoxLayout(side)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)

        src = QVBoxLayout()
        if self.mode == "camera":
            self.camera = QComboBox()
            for i in range(4):
                self.camera.addItem(f"Camera {i}", str(i))
            for label, spec in SIM_SCENES:
                self.camera.addItem(label, spec)
            src.addWidget(self.camera)
            self.mirror = QCheckBox("Mirror image")
            src.addWidget(self.mirror)
        else:
            self.pick = QPushButton("Choose video..." if self.mode == "video" else "Choose images...")
            self.pick.clicked.connect(self.pick_media)
            src.addWidget(self.pick)
            self.media_label = QLabel("No file selected")
            self.media_label.setStyleSheet(f"color:{MUTED}")
            self.media_label.setWordWrap(True)
            src.addWidget(self.media_label)
            self.mirror = QCheckBox("Mirror image")
            src.addWidget(self.mirror)
        box.addWidget(Card("Source", src))

        wl = QVBoxLayout()
        row = QHBoxLayout()
        pick_words = QPushButton("Load list...")
        pick_words.clicked.connect(self.pick_words)
        type_words = QPushButton("Type words")
        type_words.clicked.connect(self.type_words)
        row.addWidget(pick_words)
        row.addWidget(type_words)
        wl.addLayout(row)
        self.words_label = QLabel("")
        self.words_label.setStyleSheet(f"color:{MUTED}")
        wl.addWidget(self.words_label)
        words_box = QFrame()
        words_box.setObjectName("subcard")
        words_layout = QVBoxLayout(words_box)
        words_layout.setContentsMargins(6, 6, 6, 6)
        words_layout.setSpacing(0)
        self.word_list = QListWidget()
        self.word_list.setMinimumHeight(60)
        self.word_list.setFocusPolicy(Qt.NoFocus)
        self.word_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.word_list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.word_list.setUniformItemSizes(True)
        self.word_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.word_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        words_layout.addWidget(self.word_list)
        wl.addWidget(words_box, 1)
        free_box = QFrame()
        free_box.setObjectName("subcard")
        free_layout = QVBoxLayout(free_box)
        free_layout.setContentsMargins(10, 8, 10, 8)
        free_layout.setSpacing(0)
        self.free = QCheckBox("Free-path words (Wasla / B2)")
        self.free.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        free_layout.addWidget(self.free)
        wl.addWidget(free_box, 0)
        box.addWidget(Card("Words", wl), 1)

        ctl = QGridLayout()
        self.go = QPushButton("Start")
        self.go.setObjectName("primary")
        self.go.clicked.connect(self.start_stop)
        ctl.addWidget(self.go, 0, 0, 1, 2)
        self.pause_b = QPushButton("Pause")
        self.pause_b.clicked.connect(lambda: self.toggle("paused"))
        self.reset_b = QPushButton("Reset")
        self.reset_b.clicked.connect(self.do_reset)
        self.snap_b = QPushButton("Save frame")
        self.snap_b.clicked.connect(self.do_snap)
        self.rec_b = QPushButton("Record")
        self.rec_b.setObjectName("rec")
        self.rec_b.clicked.connect(self.toggle_rec)
        if self.mode == "images":
            prev, nxt = QPushButton("< Previous"), QPushButton("Next >")
            prev.clicked.connect(lambda: self.step(-1))
            nxt.clicked.connect(lambda: self.step(1))
            ctl.addWidget(prev, 1, 0)
            ctl.addWidget(nxt, 1, 1)
            ctl.addWidget(self.reset_b, 2, 0)
            ctl.addWidget(self.snap_b, 2, 1)
            self.pause_b.hide()
            self.rec_b.hide()
        else:
            ctl.addWidget(self.pause_b, 1, 0)
            ctl.addWidget(self.reset_b, 1, 1)
            ctl.addWidget(self.snap_b, 2, 0)
            ctl.addWidget(self.rec_b, 2, 1)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 1000)
        ctl.addWidget(self.progress, 3, 0, 1, 2)
        tip = QLabel("Space: pause   R: reset   S: save frame" + ("   <- ->: images" if self.mode == "images" else ""))
        tip.setStyleSheet(f"color:{MUTED}; font-size:11px")
        ctl.addWidget(tip, 4, 0, 1, 2)
        box.addWidget(Card("Controls", ctl))
        return side

    def build_analytics(self):
        row = QHBoxLayout()
        row.setSpacing(10)
        self.pipeline = Pipeline()
        left = QVBoxLayout()
        left.addWidget(self.pipeline)
        row.addWidget(Card("Pipeline state", left), 3)

        perf = QVBoxLayout()
        self.fps_spark = Spark("FPS (requirement: 15 or more)", "fps", target=15, tone=ACCENT)
        self.stage = StageBar()
        perf.addWidget(self.fps_spark)
        perf.addWidget(self.stage)
        row.addWidget(Card("Performance", perf), 3)

        grid = QGridLayout()
        grid.setSpacing(6)
        self.tiles = {name: Tile(name, unit) for name, unit in [
            ("tracking error", "px"), ("grid drift", "px"), ("cell size", "px"), ("paper angle", "deg"),
            ("readings voted", ""), ("covered", "%"), ("shaky cells", ""), ("frame", "")]}
        for i, tile in enumerate(self.tiles.values()):
            grid.addWidget(tile, i // 2, i % 2)
        row.addWidget(Card("Quality", grid), 3)

        self.grid_view = GridView()
        row.addWidget(Card("Letters read", self.grid_view), 4)
        holder = QWidget()
        holder.setLayout(row)
        holder.setFixedHeight(232)
        row.setContentsMargins(0, 0, 0, 0)
        return holder

    # -- source / words --------------------------------------------------
    def pick_media(self):
        if self.mode == "video":
            path, _ = QFileDialog.getOpenFileName(self, "Video", str(BASE), "Video (*.mp4 *.avi *.mov *.mkv *.wmv)")
            paths = [path] if path else []
        else:
            paths, _ = QFileDialog.getOpenFileNames(self, "Images", str(BASE), "Images (*.png *.jpg *.jpeg *.bmp)")
        if paths:
            self.stop_worker()
            self.media = paths
            self.media_label.setText(Path(paths[0]).name if len(paths) == 1 else f"{len(paths)} images selected")
            self.start()

    def pick_words(self):
        path, _ = QFileDialog.getOpenFileName(self, "Word list", str(BASE), "Text (*.txt)")
        if path:
            self.load_words(path)

    def type_words(self):
        text, ok = QInputDialog.getMultiLineText(self, "Words", "One word per line (1 to 10 words):",
                                                 "\n".join(self.words))
        if ok and text.strip():
            OUT.mkdir(parents=True, exist_ok=True)
            path = OUT / "typed_words.txt"
            path.write_text(text, encoding="utf-8")
            self.load_words(str(path))

    def load_words(self, path, quiet=False):
        try:
            text = Path(path).read_text(encoding="utf-8-sig")
            arabic = any("\u0600" <= ch <= "\u06ff" for ch in text)
            letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            if arabic:
                from ar_wordsearch.arabic import AR as letters
            words, skipped = load_words(path, letters)
        except (OSError, UnicodeError) as error:
            if not quiet:
                self.status.setText(f"Cannot read word list: {error}")
            return
        if not words:
            if not quiet:
                self.status.setText("The word list is empty. Put one word per line.")
            return
        was_running = self.worker is not None
        self.stop_worker()
        self.words_path, self.words, self.arabic = path, words, arabic
        self.set_words(words)
        self.words_label.setText(f"{Path(path).name}: {len(words)} words" + (f" ({len(skipped)} skipped)" if skipped else ""))
        if was_running:
            self.start()

    def set_words(self, words):
        self.words = list(words)
        self.word_key = None
        self.paint_words({}, set())

    def paint_words(self, found, doubt):
        key = (tuple(self.words), tuple(sorted(k for k, v in found.items() if v)), tuple(sorted(doubt)))
        if key == getattr(self, "word_key", None):
            return
        self.word_key = key
        self.word_list.clear()
        for i, word in enumerate(self.words):
            ok = found.get(word, False)
            item = QListWidgetItem(("[found]  " if ok else "[  --  ]  ") + word + ("  ?" if word in doubt else ""))
            swatch = QPixmap(14, 14)
            swatch.fill(word_color(i) if ok else color("#3A4560"))
            item.setIcon(QIcon(swatch))
            item.setForeground(color(TEXT if ok else MUTED))
            self.word_list.addItem(item)

    # -- run control -----------------------------------------------------
    def start_stop(self):
        self.stop_worker() if self.worker else self.start()

    def start(self):
        self.stop_worker()
        if not self.words:
            return self.status.setText("Load a word list first.")
        if self.mode == "camera":
            source = self.camera.currentData()
        elif not self.media:
            return self.status.setText("Choose a file first.")
        else:
            source = self.media if self.mode == "images" else self.media[0]
        self.worker = Worker(self.mode, source, self.words, self.arabic, self.free.isChecked(), self.mirror.isChecked())
        self.worker.ready.connect(self.on_ready)
        self.worker.failed.connect(self.on_failed)
        self.worker.notice.connect(self.status.setText)
        self.worker.words_set.connect(self.set_words)
        self.worker.finished_ok.connect(self.on_finished)
        self.go.setText("Stop")
        self.go.setObjectName("danger")
        self.go.setStyle(self.go.style())
        self.go.setStyleSheet("")
        self.view.clear("Opening the source...")
        self.status.setText("Opening the source...")
        self.pipeline.history.clear()
        self.pipeline.seen.clear()
        self.worker.start()

    def stop_worker(self):
        if self.worker:
            self.worker.stop = True
            self.worker.wait(4000)
            self.worker = None
        if hasattr(self, "go"):
            self.go.setText("Start")
            self.go.setObjectName("primary")
            self.go.setStyleSheet("")
            self.view.rec = False

    def toggle(self, name):
        if self.worker:
            setattr(self.worker, name, not getattr(self.worker, name))
            self.pause_b.setText("Resume" if self.worker.paused else "Pause")

    def toggle_rec(self):
        if self.worker:
            self.worker.rec = not self.worker.rec
            self.view.rec = self.worker.rec
            self.rec_b.setProperty("recording", self.worker.rec)
            self.rec_b.setText("Stop recording" if self.worker.rec else "Record")
            self.rec_b.style().unpolish(self.rec_b)
            self.rec_b.style().polish(self.rec_b)

    def do_reset(self):
        if self.worker:
            self.worker.reset = True

    def do_snap(self):
        if self.worker:
            self.worker.snap = True

    def step(self, delta):
        if self.worker and self.mode == "images" and self.media:
            self.worker.index = (self.worker.index + delta) % len(self.media)

    def on_failed(self, message):
        self.stop_worker()
        self.view.clear("Could not open the source")
        self.status.setText(message[:160])

    def on_finished(self, message):
        self.status.setText(message)
        self.go.setText("Start")
        self.go.setStyleSheet("")

    # -- live display ----------------------------------------------------
    def on_ready(self):
        worker = self.worker
        if worker is None:
            return
        packet = worker.take()
        if packet is None:
            return
        self.last = packet
        self.view.show_frame(packet["image"], packet["state"], packet["hint"])
        self.frames += 1
        self.pipeline.push(packet["state"])
        if packet["fps"]:
            self.fps_spark.push(packet["fps"])
        if packet["state"] == "TRACK":
            self.stats_error = packet["error"]

    def refresh(self):
        pk = self.last
        if pk is None:
            return
        found = pk["found"] if pk["state"] == "TRACK" else {}
        self.paint_words(found, pk["doubt"] if pk["state"] == "TRACK" else set())
        self.pipeline.update()
        self.fps_spark.update()
        self.stage.times = pk["times"]
        self.stage.update()
        t = self.tiles
        tracking = pk["state"] == "TRACK"
        err = pk["error"]
        t["tracking error"].set(f"{err:.2f}" if tracking else "-", GOOD if err < 1.2 else WARN if err < 2.2 else BAD)
        t["grid drift"].set(f"{pk['drift']:.2f}" if tracking else "-", GOOD if pk["drift"] < 1.5 else WARN)
        side = pk["side"]
        t["cell size"].set(f"{side:.0f}" if side else "-", GOOD if side >= 22 else WARN if side >= 16 else BAD)
        t["paper angle"].set(f"{pk['angle']:.0f}" if pk["angle"] is not None else "-", TEXT)
        t["readings voted"].set(str(pk["votes"]) if tracking else "-", TEXT)
        t["covered"].set(f"{100 * pk['hidden']:.0f}" if tracking else "-", GOOD if pk["hidden"] < 0.1 else WARN)
        if tracking and pk["conf"] is not None:
            shaky = int(((pk["conf"] < 0.80) | (pk["margin"] < 0.03)).sum())
            t["shaky cells"].set(str(shaky), GOOD if shaky == 0 else WARN)
        else:
            t["shaky cells"].set("-")
        t["frame"].set(f"{pk['size'][0]}x{pk['size'][1]}")
        self.grid_view.set_packet(pk if tracking else None)
        if pk["progress"] is not None:
            self.progress.setValue(int(1000 * pk["progress"]))
        count = sum(found.values()) if found else 0
        base = f"{STATE_TEXT[pk['state']]}   |   found {count} of {len(self.words)}"
        if self.status.text().startswith(("Saved", "Recording", "Finished")) and time.perf_counter() - self.t0 < 1e9:
            pass
        elif not self.status.text().startswith(("Cannot", "Could", "Load", "Choose")):
            self.status.setText(base)

    def shutdown(self):
        self.timer.stop()
        self.stop_worker()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AR Word Search")
        self.resize(1440, 900)
        self.setMinimumSize(1180, 780)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.stack.addWidget(self.home())
        self.page = None
        for key, mode in [("1", "camera"), ("2", "video"), ("3", "images")]:
            QShortcut(QKeySequence(key), self, activated=lambda m=mode: self.open(m))
        QShortcut(QKeySequence("Esc"), self, activated=self.back)

    def home(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(60, 30, 60, 30)
        box.addStretch(2)
        box.addWidget(Banner(), alignment=Qt.AlignCenter)
        title = QLabel("AR Word Search")
        title.setFont(font(40, True))
        box.addWidget(title, alignment=Qt.AlignCenter)
        sub = QLabel("Reads a printed word-search puzzle and draws the answers on the paper, live.")
        sub.setStyleSheet(f"color:{MUTED}; font-size:15px")
        box.addWidget(sub, alignment=Qt.AlignCenter)
        box.addSpacing(26)
        row = QHBoxLayout()
        row.setSpacing(26)
        row.addStretch()
        for mode, title_, text, key, tone in [
            ("camera", "Live camera", "Hold the puzzle in front of the webcam. Move and rotate it, the answers stay on the paper.", "1", ACCENT),
            ("video", "Video + word list", "Open a recorded video of a puzzle together with a text file of the words.", "2", VIOLET),
            ("images", "Images + word list", "Open one or more photos of puzzles together with a text file of the words.", "3", WARN),
        ]:
            card = ModeCard(mode, title_, text, key, tone)
            card.clicked.connect(lambda _=False, m=mode: self.open(m))
            row.addWidget(card)
        row.addStretch()
        box.addLayout(row)
        box.addStretch(3)
        foot = QLabel("Damascus University  |  Faculty of Informatics Engineering  |  Computer Vision  |  Classical OpenCV only")
        foot.setStyleSheet(f"color:{MUTED}; font-size:11px")
        box.addWidget(foot, alignment=Qt.AlignCenter)
        return page

    def open(self, mode):
        if self.page is not None:
            return
        self.page = WorkPage(mode, self.back)
        self.stack.addWidget(self.page)
        self.stack.setCurrentWidget(self.page)

    def back(self):
        if self.page is None:
            return
        self.page.shutdown()
        self.stack.setCurrentIndex(0)
        self.stack.removeWidget(self.page)
        self.page.deleteLater()
        self.page = None

    def closeEvent(self, event):
        if self.page is not None:
            self.page.shutdown()
        event.accept()


def main():
    qt = QApplication(sys.argv)
    qt.setLayoutDirection(Qt.LeftToRight)
    qt.setStyleSheet(STYLE)
    window = App()
    window.show()
    return qt.exec()


if __name__ == "__main__":
    sys.exit(main())
