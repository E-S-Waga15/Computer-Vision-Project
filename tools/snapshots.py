"""Score raw snapshots against a manually verified grid, one row per line."""

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import csv
from pathlib import Path
import cv2 as cv
from ar_wordsearch.engine import Engine
from ar_wordsearch.vision import matrix

p = argparse.ArgumentParser()
p.add_argument("truth", type=Path)
p.add_argument("--folder", type=Path, default=Path("results"))
p.add_argument("--words", type=Path, default=Path("words.txt"))
args = p.parse_args()
truth = args.truth.read_text(encoding="utf-8-sig").upper().split()
words = args.words.read_text(encoding="utf-8-sig").upper().split()
with (args.folder / "live.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "state", "correct", "total", "words_found"])
    for file in sorted(args.folder.glob("*_raw.png")):
        e = Engine(words)
        e.process(cv.imread(str(file)), True)
        grid = matrix(e.scores) if e.state == "TRACK" else []
        count = sum(x == y for a, b in zip(grid, truth) for x, y in zip(a, b))
        writer.writerow(
            [
                file.name,
                e.state,
                count,
                len("".join(truth)),
                sum(map(bool, e.matches.values())),
            ]
        )
