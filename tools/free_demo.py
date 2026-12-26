import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from pathlib import Path
import cv2 as cv
import numpy as np
from ar_wordsearch.vision import ABC

folder = Path("bent")
folder.mkdir(exist_ok=True)
words = "CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE ROBOT IMAGE".split()
(folder / "words.txt").write_text("\n".join(words))
grid = np.random.default_rng(42).choice(list(ABC), (16, 16))
for k, word in enumerate(words):
    r, c = (k // 2) * 3, (k % 2) * 8
    for i, ch in enumerate(word):
        grid[r + i // 3, c + (i if i < 3 else 5 - i)] = ch
im = np.full((1100, 1100), 255, "uint8")
cv.rectangle(im, (66, 66), (1034, 1034), 0, 7)
for (r, c), ch in np.ndenumerate(grid):
    w, h = cv.getTextSize(ch, 0, 1.1, 2)[0]
    cv.putText(
        im, ch, (100 + c * 60 - w // 2, 100 + r * 60 + h // 2), 0, 1.1, 0, 2, cv.LINE_AA
    )
cv.imwrite("bent/turns.png", im)
