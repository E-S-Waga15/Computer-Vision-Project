"""Reproducible tests. Only this evaluation script imports ground truth."""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
from pathlib import Path
from time import perf_counter
import cv2 as cv
import numpy as np
from tests.test_solver import TRUTH, WORDS
from ar_wordsearch.engine import Engine, project
from ar_wordsearch.vision import ABC, binary, read, matrix, detect, warp
from ar_wordsearch.search import free_paths
from ar_wordsearch.__main__ import display

OUT = Path("results")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
page = cv.imread("examples/example_1.png", 0)
src = np.float32([[100, 250], [1140, 250], [1140, 1290], [100, 1290]])
truth = np.array(list("".join(TRUTH[0])))
report = {}
conf = np.zeros((26, 26), int)


def scene(size=40, tilt=0, angle=0, dx=0):
    # Pinhole projection of a square rotated about the horizontal axis.
    x, y = (src - src.mean(0)).T * size / 104
    a, b = np.radians([tilt, angle])
    z = 1 + y * np.sin(a) / 900
    y = y * np.cos(a)
    q = np.float32(
        [
            640 + dx + (x * np.cos(b) - y * np.sin(b)) / z,
            360 + (x * np.sin(b) + y * np.cos(b)) / z,
        ]
    ).T.copy()
    H = cv.getPerspectiveTransform(src, q)
    return cv.warpPerspective(page, H, (1280, 720), borderValue=105), q


def accuracy(im, update=False, aspect=True):
    letters = np.array(list("".join(matrix(read(im, aspect)))))
    if update:
        for i, j in zip(truth, letters):
            conf[ABC.index(i), ABC.index(j)] += 1
    return int((letters == truth).sum())


clean, q = scene()
patch = warp(clean, q, 10, 10)[0]
noisy = np.uint8(np.clip(patch + rng.normal(0, 32, patch.shape), 0, 255))
report["filters"] = {}
for name, fn in [
    ("raw", lambda x: x),
    ("Gaussian", lambda x: cv.GaussianBlur(x, (3, 3), 0)),
    ("median", lambda x: cv.medianBlur(x, 3)),
    ("bilateral", lambda x: cv.bilateralFilter(x, 5, 60, 5)),
]:
    times = []
    for _ in range(30):
        t = perf_counter()
        filtered = fn(noisy)
        times.append((perf_counter() - t) * 1000)
    report["filters"][name] = [
        round(cv.PSNR(patch, filtered), 2),
        round(float(np.median(times)), 4),
        accuracy(binary(filtered)),
    ]
shade = np.uint8(patch * np.linspace(0.24, 1, 400))
report["lighting"] = {
    name: accuracy(binary(shade, flag))
    for name, flag in [("Otsu", False), ("adaptive", True)]
}
report["blur"] = {}
for k in [1, 3, 5, 7, 9, 11]:
    mask = binary(cv.filter2D(patch, -1, np.ones((1, k)) / k))
    report["blur"][k] = [accuracy(mask, False, False), accuracy(mask, True)]
np.savetxt(
    OUT / "confusion.csv",
    conf,
    fmt="%d",
    delimiter=",",
    header=",".join(ABC),
    comments="",
)
report["errors"] = sorted(
    [(int(conf[i, j]), ABC[i], ABC[j]) for i, j in np.argwhere(conf) if i != j],
    reverse=True,
)[:10]
for name, values in [
    ("size", [10, 12, 14, 16, 18, 20, 24, 28, 32, 40]),
    ("tilt", [0, 15, 30, 45, 55, 60, 65, 70, 75]),
]:
    report[name] = {}
    for value in values:
        im, q = scene(**{name: value})
        e = Engine(WORDS)
        e.process(cv.cvtColor(im, cv.COLOR_GRAY2BGR), True)
        if e.state == "TRACK" and e.scores.shape[:2] == (10, 10):
            correct = sum(
                a == b for a, b in zip("".join(matrix(e.scores)), "".join(truth))
            )
            report[name][value] = [correct, sum(map(bool, e.matches.values()))]
        else:
            report[name][value] = None

e = Engine(WORDS)
times, errors, states = [], [], []
writer = cv.VideoWriter(
    str(OUT / "simulation.mp4"), cv.VideoWriter_fourcc(*"mp4v"), 25, (1280, 720)
)
for i in range(125):
    u = max(0, i - 24)
    im, q = scene(42, 18 * np.sin(u / 30), u * 0.38, 75 * np.sin(u / 25))
    if 65 <= i < 90:
        poly = project(
            [[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5]],
            cv.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), q),
        )
        cv.fillConvexPoly(im, np.int32(poly), 95)
    frame = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
    writer.write(frame)
    t = perf_counter()
    out = e.process(frame)
    view = display(out, e, 1 / np.median(times) if times else 0)
    times.append(perf_counter() - t)
    states.append(e.state)
    if e.state == "TRACK":
        errors.append(np.linalg.norm(e.q - q, axis=1).mean())
    if i == 78:
        cv.imwrite(str(OUT / "occlusion.png"), view)
        report["occlusion"] = [
            e.state,
            int(e.hidden.sum()) if e.hidden is not None else None,
        ]
writer.release()
report["stream"] = dict(
    median_fps=round(1 / np.median(times), 1),
    detections=e.detections,
    frames=len(times),
    tracked=states.count("TRACK"),
    mean_corner_px=round(float(np.mean(errors)), 3),
)
grid = rng.choice(list(ABC), (16, 16))
grid[0, :3] = list("CAM")
grid[1, :3] = list("ARE")
times = []
for _ in range(50):
    t = perf_counter()
    paths = free_paths(grid, WORDS + ["IMAGE"])
    times.append((perf_counter() - t) * 1000)
report["free"] = [round(float(np.median(times)), 3), len(paths["CAMERA"])]
print(report)
(OUT / "metrics.json").write_text(json.dumps(report, indent=2))
