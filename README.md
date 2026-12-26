# AR Word Search Solver

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/OpenCV-Classical%20CV-5C3EE8?style=for-the-badge" alt="OpenCV Classical CV" />
  <img src="https://img.shields.io/badge/NumPy-Only%20Math-013243?style=for-the-badge" alt="NumPy" />
  <img src="https://img.shields.io/badge/PySide6-Desktop%20App-41CD52?style=for-the-badge" alt="PySide6 Desktop App" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ML%20%2F%20OCR-None%20Used-C0392B?style=for-the-badge" alt="No ML or OCR" />
  <img src="https://img.shields.io/badge/Grid-8%C3%978%20to%2016%C3%9716-0078D4?style=for-the-badge" alt="Grid 8x8 to 16x16" />
  <img src="https://img.shields.io/badge/Bonus-Arabic%20%2B%20Bent%20Words-9D3BE0?style=for-the-badge" alt="Arabic and bent words" />
</p>

<p align="center">
  <strong>Classical Computer Vision & Augmented Reality | Grid Detection · Letter Reading · Live Tracking · Word Overlay</strong>
</p>

<p align="center">
  <em>Point a camera at a printed word-search sheet and watch the solver read the grid, find the words, and draw a colored line over each one — glued to the paper as it moves.</em>
</p>

<p align="center">
  مشروع مقرر الرؤية الحاسوبية — جامعة دمشق، كلية الهندسة المعلوماتية، قسم الذكاء الصنعي.
  الدليل الكامل بالعربية: <a href="docs/GUIDE_AR.md">docs/GUIDE_AR.md</a>
</p>

---

## Overview

**AR Word Search Solver** is a classical computer-vision application built with **OpenCV + NumPy only** — no machine learning, no deep learning, and no ready-made OCR. Pillow is used solely to render letter templates from font files.

The camera sees a printed puzzle sheet; the application detects the black frame, warps the grid to a canonical view, reads every letter by template matching, searches for the target words in all eight directions, and projects a colored highlight back onto the live frame through the inverse homography. A tracking state machine then keeps the highlights attached to the paper while it is moved, rotated, or partially covered.

It ships with two interfaces: a polished **PySide6 desktop app** (`app.py`) and a **command-line engine** (`python -m ar_wordsearch`) that accepts a live camera, a phone-as-webcam, an IP camera, a video file, a single image, or a folder of images through one unified source.

## Key Features

- **Unified source** — live camera, second camera / phone webcam, IP camera URL, video file, image, or image folder, all through `--source`.
- **Grid detection** — convex-quadrilateral frame detection, perspective warp, and automatic inference of the grid size (8×8 to 16×16).
- **Letter reading without OCR** — font-template matching with bundled fonts (Liberation, DejaVu, Carlito), so it works on machines without Windows fonts.
- **Word search** — 1–10 target words per run, searched in 8 directions, with a flexible search that tolerates a misread letter and reports absent words instead of failing.
- **Live AR tracking** — `SEARCH → LOCK → READ → TRACK → LOST` state machine with Lucas–Kanade optical flow, RANSAC homography, voting, smoothing, and an occlusion mask so highlights are not drawn over a hand covering the paper.
- **Status bar on the frame** — state, FPS, timing breakdown, and found/total words rendered directly on the video.
- **Bonus B1 — Arabic letters** — two-stage reading (letter body, then dots) with `--arabic`.
- **Bonus B2 — bent words** — free-form paths that turn inside the grid, with `--free` and an alternative-path key.
- **From-scratch reference (T6)** — homography, warp, NCC, morphology, and connected components re-implemented in pure NumPy and benchmarked against OpenCV.
- **Printable puzzle generator** — generate ready-to-print sheets (8×8 … 16×16) with word list and ground-truth files.
- **Desktop app** — home screen with live camera / video / images modes, side controls, and live analytics, processing frame-by-frame on a worker thread with no queue lag.

## Screenshots

### Main Interface

![AR Word Search desktop app home screen](assets/app-home.jpg)

### Live Camera Tracking

![Live camera tracking with AR overlay, pipeline state and analytics](assets/live-tracking.jpg)

### Solved puzzle — 8 of 9 words found (ROBOT is intentionally absent)

![Solved word-search puzzle with colored overlays](results/example_1.png)

### Tracking under rotation and occlusion

![AR overlay tracking a rotated, partially covered sheet](results/occlusion.png)

## How It Works

| Stage | What happens | Module |
|---|---|---|
| T1 · Source & loop | Unified camera/video/image source, FPS, keys, on-frame status bar | `ar_wordsearch/__main__.py` |
| T2 · Grid detection | Frame detection, perspective warp, row/column inference | `ar_wordsearch/vision.py` |
| T3 · Reading & search | Template letter reading, 8-direction + flexible + free-path search | `ar_wordsearch/vision.py`, `ar_wordsearch/search.py` |
| T4 · Tracking | State machine, Lucas–Kanade + RANSAC, voting, occlusion handling | `ar_wordsearch/engine.py` |
| T5 · AR overlay | Inverse-homography projection, mirror support, smoothing | `ar_wordsearch/engine.py` |
| B1 · Arabic | Letter body + dots two-stage reading | `ar_wordsearch/arabic.py` |
| B2 · Bent words | Trie + backtracking free paths with a safety budget | `ar_wordsearch/search.py` |
| T6 · From scratch | Pure-NumPy homography/warp/NCC/morphology/components vs OpenCV | `tools/scratch.py`, `tools/compare_t6.py` |

## Tech Stack

- **Python 3.10+**
- **OpenCV** — capture, thresholding, contours, warp, optical flow
- **NumPy** — all numerical work, including the from-scratch T6 implementations
- **Pillow** — rendering letter templates from font files only
- **PySide6** — desktop application interface

## Project Structure

```
Computer-Vision-Project/
├── app.py                        # PySide6 desktop app (camera / video / images)
├── words.txt                     # Default word list (one word per line, 1–10)
├── requirements.txt              # Runtime dependencies
├── requirements-optional.txt     # Optional extras (reports, Arabic shaping)
├── ar_wordsearch/                # Core engine (classical CV package)
│   ├── __main__.py               # CLI: unified source, loop, keys, status bar
│   ├── vision.py                 # Grid detection, warp, letter reading
│   ├── search.py                 # 8-direction, flexible and free-path search
│   ├── engine.py                 # State machine, tracking, AR overlay
│   ├── arabic.py                 # B1: Arabic letter reading
│   ├── refine.py                 # Grid-to-letter alignment refinement
│   └── fonts/                    # Bundled fonts + licenses
├── tools/                        # Generators, evaluation and experiments
│   ├── make_puzzle.py            # Printable sheet generator (+ truth/words)
│   ├── evaluate.py               # Reproducible evaluation and metrics
│   ├── snapshots.py              # Score live snapshots against ground truth
│   ├── compare_t6.py             # T6 from-scratch vs OpenCV comparison
│   ├── scratch.py                # Pure-NumPy reference implementations
│   ├── livesim.py                # Virtual-camera simulation test suite
│   ├── verify_occlusion.py       # Occlusion rendering verification
│   ├── arabic_demo.py            # B1 Arabic demo generator
│   ├── free_demo.py              # B2 bent-word demo generator
│   └── OpenPuzzle.py             # Windows picker for one image/video
├── scripts/windows/              # Double-click launchers (.cmd)
│   ├── setup.cmd                 # Install requirements + run tests
│   ├── run_app.cmd               # Desktop app
│   ├── run_camera.cmd            # Live camera 0
│   ├── run_phone.cmd             # Phone-as-webcam
│   ├── run_video.cmd             # Drag a video file onto it
│   ├── run_images.cmd            # Drag an image/folder onto it
│   ├── list_cameras.cmd          # List available cameras
│   ├── make_puzzle.cmd           # Generate a printable sheet
│   ├── OpenPuzzle.cmd            # Pick one puzzle image/video
│   └── test_all.cmd              # Unit tests + T6 comparison
├── assets/                       # README screenshots (app home, live tracking)
├── docs/
│   ├── GUIDE_AR.md               # Full Arabic run/repair guide
│   └── AI_LOG.md                 # AI-assistance log for the course
├── examples/                     # Example puzzle images + ground truth
├── arabic/                       # B1 Arabic demo sheet + words
├── bent/                         # B2 bent-word demo sheet + words
├── printables/                   # Ready-to-print sheets (8×8 … 16×16)
├── results/                      # Metrics, overlays, demo videos (JSON/CSV/PNG/MP4)
├── tests/                        # Unit tests (solver, live tracking, app, T6)
└── old_draft/                    # Earlier draft report (kept for reference)
```

## Getting Started

### Prerequisites

- Python 3.10 or newer
- A webcam (only for live mode — video/image modes work without one)

### Install and Test

```powershell
git clone https://github.com/E-S-Waga15/Computer-Vision-Project.git
cd Computer-Vision-Project
python -m pip install -r requirements.txt
python -m unittest -v
```

On Windows you can instead double-click `scripts\windows\setup.cmd`, which installs the requirements and runs the tests.

### Run

```powershell
python app.py                                            # desktop app
python -m ar_wordsearch --source 0 --words words.txt     # live camera
```

| Case | Command |
|---|---|
| Live camera | `python -m ar_wordsearch --source 0 --words words.txt` (or `scripts\windows\run_camera.cmd`) |
| Second camera / phone webcam | `--source 1` (or `scripts\windows\run_phone.cmd`); indices via `--list-cameras` |
| IP camera | `--source "http://192.168.1.10:8080/video"` |
| Video file | `--source video.mp4` (or drag it onto `scripts\windows\run_video.cmd`) |
| Image / image folder | `--source folder_or_image` (`Space` for next, or `--delay 1500`) |
| Mirrored webcam | add `--mirror` |
| Headless (experiments) | add `--headless` |
| Bent words (B2) | add `--free` |
| Arabic letters (B1) | `--arabic --words arabic/words.txt` |
| Record the result | `--record out.mp4` (automatic for video files) |

The word list is a UTF-8 text file with **one word per line, 1 to 10 words**; some words may be absent from the grid. Grid size (8×8 to 16×16) is inferred automatically.

### Keys

`S` snapshot (PNG + JSON) · `Space` pause/resume · `D` debug view · `R` reset search ·
`N` alternative path (with `--free`) · `Q` / `Esc` quit.

### Printable Sheets and Measurements

```powershell
python tools/make_puzzle.py 12 CAMERA PIXEL KERNEL --absent ZEBRAX --seed 3
python tools/snapshots.py printables\puzzle_12_truth.txt --words printables\puzzle_12_words.txt --folder live
python tools/compare_t6.py
```

Ready-to-print sheets with their word lists and ground truth are in `printables/`.

## Known Limitations

- The whole sheet, including the full black frame, must be visible in the image.
- Reading waits for a steady, sharp image; with poor focus an on-screen hint appears, and after 3 seconds the sharpness gate is relaxed at some accuracy cost.
- Very fast rotation (over roughly 60°/s) or heavy motion blur loses tracking and returns to `SEARCH`.
- A hand covering the sheet **before** lock can corrupt the covered cells; after lock, the occlusion mask protects the overlay.
- Letter templates come from common fonts plus the bundled ones; a very unusual display font can lower accuracy (the flexible search softens the effect).
- B1 (Arabic) is experimental and needs a printed-sheet test; connected-letter segmentation is not included.

## What Makes This Different

Unlike OCR-based solvers, every stage here is **classical and inspectable**: frame detection, perspective correction, template reading, geometric search, and homography tracking are implemented and measured directly, and the T6 module re-implements the core operations in pure NumPy to prove how they work under the hood. The result is not just an answer grid — it is a live augmented-reality overlay that stays registered to the physical paper.

## Documentation

- [docs/GUIDE_AR.md](docs/GUIDE_AR.md) — full Arabic guide: setup, requirements checklist, fixes, live testing, and report plan.
- [docs/AI_LOG.md](docs/AI_LOG.md) — AI-assistance log required by the course.

## License

This project currently does not define a license. Add one if you plan to share or distribute the repository publicly.
