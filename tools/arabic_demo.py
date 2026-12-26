import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from pathlib import Path
import cv2 as cv
import numpy as np
from ar_wordsearch.arabic import AR, render
from ar_wordsearch.engine import Engine
from ar_wordsearch.vision import matrix
from ar_wordsearch.__main__ import display

words = "كتاب شمس قمر بيت بحر نجم".split()
folder = Path("arabic")
folder.mkdir(exist_ok=True)
(folder / "words.txt").write_text("\n".join(words), encoding="utf8")
grid = np.random.default_rng(16).choice(list(AR), (10, 10))
for i, w in enumerate(words):
    grid[i, 3 : 3 + len(w)] = list(w[::-1])
im = np.full((480, 480), 255, "uint8")
cv.rectangle(im, (37, 37), (442, 442), 0, 4)
for (r, c), ch in np.ndenumerate(grid):
    y, x = 40 + r * 40, 40 + c * 40
    im[y : y + 40, x : x + 40] = 255 - render(ch, "arial")
cv.imwrite("arabic/puzzle.png", im)
conf = np.zeros((28, 28), int)
for size in [40, 32, 28, 24, 20, 16, 12]:
    e = Engine(words, arabic=True)
    frame = cv.cvtColor(
        cv.resize(im, (size * 12,) * 2, interpolation=cv.INTER_AREA), cv.COLOR_GRAY2BGR
    )
    out = e.process(frame, True)
    if e.state != "TRACK" or e.scores.shape[:2] != (10, 10):
        print(size, "miss")
        continue
    pred = list("".join(matrix(e.scores)))
    for a, b in zip(grid.ravel(), pred):
        conf[AR.index(a), AR.index(b)] += 1
    print(size, sum(grid.ravel() == pred), sum(map(bool, e.matches.values())))
np.savetxt(
    "results/arabic_confusion.csv",
    conf,
    fmt="%d",
    delimiter=",",
    header=",".join(AR),
    comments="",
    encoding="utf8",
)
