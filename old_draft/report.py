"""Build the English technical report from saved benchmark results."""

from pathlib import Path
import json
import pymupdf as pdf

data = json.loads(Path("results/metrics.json").read_text())
doc = pdf.open()
navy = (0.06, 0.15, 0.24)
teal = (0.02, 0.42, 0.41)


def line(x, y, s, size=11, bold=False, color=navy):
    page.insert_text(
        (x, y), s, fontsize=size, fontname="hebo" if bold else "helv", color=color
    )


def section(y, name, body):
    line(44, y, name, 14, True, teal)
    space = page.insert_textbox(
        (44, y + 10, 550, 786), body, fontsize=11, lineheight=1.35, color=navy
    )
    assert space >= 0


def start(title):
    global page
    page = doc.new_page(width=595, height=842)
    line(
        44,
        48,
        "DAMASCUS UNIVERSITY    /    COMPUTER VISION                                     AR WORD SEARCH",
        10,
        True,
        teal,
    )
    line(44, 98, title, 26, True)
    page.draw_line((44, 790), (550, 790), color=teal)
    line(44, 812, "Classical vision     /     Supplied images and synthetic trials", 9)
    line(509, 812, f"0{len(doc)} / 04", 9, True)


start("Reading a printed puzzle")
page.insert_image((44, 120, 550, 490), filename="results/example_2.png")
line(
    44,
    509,
    "Figure 1. Computed projection on example 2. Eight words found. ROBOT is absent.",
    10,
    True,
)
section(
    547,
    "Finding the frame",
    "Contours from a reduced adaptive mask propose convex quadrilaterals. Subpixel refinement uses the original grayscale frame. On a square preview, the negative cosine coefficient of each ink projection scores 8 through 16 periods. Both axes and cell occupancy must agree. This rejects the page outline and empty frames. A second warp assigns 40 pixels per cell.",
)
section(
    662,
    "Reading and searching",
    "Each cell contributes a normalized connected component. Dot products compare its silhouette with rendered templates across several fonts. An aspect penalty helps separate narrow glyphs. The solver tries all four rotations and maximizes word count before similarity. Both supplied pages matched manual transcriptions (100/100 and 144/144) at all four quarter turns. These pages are development examples, so this is not an independent accuracy estimate.",
)

start("Noise and recognition errors")
section(
    139,
    "Controlled test on the first grid",
    "The canonical 400 x 400 crop receives Gaussian noise (sigma 32, seed 42). Each timing is the median of 30 filter calls. PSNR compares against the clean crop. The last column counts correct top predictions out of 100. Bilateral filtering gives the best PSNR here at higher cost.",
)
for i, row in enumerate(
    [["Method", "PSNR (dB)", "Median ms", "Correct"]]
    + [[k, *v] for k, v in data["filters"].items()]
):
    for x, item in zip([50, 210, 330, 460], row):
        line(x, 226 + i * 22, str(item), 11, i == 0, teal if i == 0 else navy)
section(
    355,
    "Lighting and motion",
    "A horizontal intensity ramp from 24% to 100% leaves 62 correct letters with Otsu and 100 with local thresholding. The live path uses local thresholding. Horizontal box blur tests below compare shape alone against shape plus aspect ratio. The CSV matrix uses true A-Z rows and predicted A-Z columns over all six blur levels.",
)
for i, (k, v) in enumerate(data["blur"].items()):
    x = 56 + i * 82
    line(x, 463, f"{k} px", 11, True, teal)
    line(x, 487, f"{v[0]} / {v[1]}")
section(
    535,
    "What failed under blur",
    "The most common errors were N to B (12), M to B (6), D to W (5), U to W (3) and U to B (3). A plausible explanation for N and M is that adjacent stems merge across the diagonal gaps. D loses its curved boundary when its counter closes. The base of U widens into a W-like silhouette, while thickened sides can resemble B. These are hypotheses from the confusion counts. Width alone cannot recover lost strokes.",
)
section(
    690,
    "Ambiguous words",
    "If exact matching fails, the target must be among the top three with score at least 0.68 and within 0.055 of the best. Only words of seven or more letters allow two substitutions. A question mark flags such paths. Similarity scores are not probabilities.",
)

start("Tracking and projection")
s = data["stream"]
section(
    140,
    "SEARCH   /   LOCK   /   READ   /   TRACK   /   LOST",
    "After detection, three low-motion steps allow reading. Laplacian variance and directional gradients screen for blur. Three score maps are averaged. Lucas-Kanade point tracks feed a RANSAC homography. Poor support, high residual or widespread cell changes trigger reacquisition. Motion-dependent corner smoothing reduces jitter. A cached RGBA layer is inverse-warped into the frame after masking changed cells.",
)
page.insert_image((44, 250, 550, 535), filename="results/occlusion.png")
line(
    44,
    557,
    "Figure 2. Synthetic opaque rectangle over 25 cells. The tracker retained its pose.",
    10,
    True,
)
section(
    595,
    "720p sequence with known corners",
    f"A 125-frame synthetic sequence starts stationary and then rotates, tilts and translates. The median processing rate was {s['median_fps']} FPS including status rendering, excluding capture, encoding and GUI waits. Full detection ran {s['detections']} time(s). TRACK covered {s['tracked']} frames. Mean Euclidean distance to known inner corners was {s['mean_corner_px']} px over tracked frames. This is separate from the optical-flow residual reported in the application.",
)
section(
    721,
    "Limits",
    "A strong shadow can hide a correct overlay. Thin pens may remain visible underneath it. Long motion can accumulate drift. A real webcam run is still required.",
)

start("Operating range and extensions")
section(
    138,
    "Synthetic size and tilt sweeps",
    "A pinhole simulation uses a 900 px focal length. At zero tilt, the first fully correct tested cell size was 28 px. At 40 px nominal pitch, 60 degrees was the last fully correct tested tilt. At 65 degrees one letter failed, although all eight words remained. Results vary with font, sensor, sampling phase and focus.",
)
for y, key in [(232, "size"), (292, "tilt")]:
    line(44, y, key.upper(), 10, True, teal)
    for i, (k, v) in enumerate(data[key].items()):
        line(110 + 44 * i, y, k, 10, True)
        line(110 + 44 * i, y + 18, str(v[0]) if v else "miss", 10)
line(
    44,
    340,
    "Each second row shows correct letters per 100. Size is in pixels and tilt in degrees.",
    9,
)
section(
    383,
    "Isolated Arabic letters",
    "Body similarity, the whole glyph and signed dot counts are combined. On a generated Arial sheet, all 100 letters were correct at 40, 32 and 28 px. At 24 px only 59 remained correct, versus 99 English letters in the separate size trial. Dots can merge or vanish. The font is in the template bank and the tests use different sheets, so these results cannot rank the scripts generally.",
)
section(
    509,
    "Turning paths and NumPy checks",
    f"Trie-guided backtracking forbids revisits. A 16 x 16 random board with one planted turn and ten targets took {data['free'][0]} ms median over 50 searches. A second generated puzzle returned all ten bent words. Repeated letters can cause exponential growth. Separate NumPy tests compare normalized DLT, robust fitting, inverse sampling, correlation, morphology and component counts against OpenCV or known geometry.",
)
section(
    647,
    "Contributions and remaining evidence",
    "Codex generated the implementation, tests, simulations and this draft. Student names and individual contributions have not been provided. Record verified contributions here before submission. The required printed-sheet snapshots, live measurements and continuous two-to-four-minute camera demonstration remain outstanding. The supplied simulation is only a reproducible test fixture.",
)
doc.save("Report.pdf", deflate=True, garbage=4)
for p in doc:
    p.get_pixmap(matrix=pdf.Matrix(0.55, 0.55)).save(f"results/page{p.number}.png")
