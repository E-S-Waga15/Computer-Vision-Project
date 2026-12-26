"""make_puzzle.py: يولّد ورقة Word Search للطباعة + ملف الحل + ملف الكلمات.

أمثلة:
    python tools/make_puzzle.py 12 CAMERA PIXEL KERNEL FILTER EDGE --absent ZEBRAX
    python tools/make_puzzle.py 16 CAMERA PIXEL KERNEL FILTER CORNER VISION MATRIX EDGE --font DejaVuSans-Bold.ttf
    python tools/make_puzzle.py 8  CAMERA PIXEL EDGE ROBOT --seed 5

الناتج (بمجلد printables/):
    puzzle_N.png         للطباعة على A4 (ورق مطفي أفضل)
    puzzle_N_truth.txt   مصفوفة الحروف الصحيحة (لتقييم الدقة بـ tools/snapshots.py)
    puzzle_N_words.txt   ملف الكلمات للتشغيل (يتضمن الكلمات الغائبة --absent)

الورقة بحجم 8x8 .. 16x16 (المعيار عند الأستاذ). الكلمات تُزرع بالاتجاهات الثمانية.
"""

import argparse
import random
import string
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1]
BUNDLED = HERE / "ar_wordsearch" / "fonts"
DIRECTIONS = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1)]


def load_font(names, size):
    """أول خط متاح من القائمة: اسم نظام أو ملف داخل مجلد الخطوط المرفقة."""
    for name in names:
        for candidate in (name, str(BUNDLED / name)):
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                pass
    return ImageFont.load_default()


def build_grid(n, words, rng):
    """يزرع الكلمات بالاتجاهات الثمانية ثم يملأ الباقي بحروف عشوائية."""
    grid = [[None] * n for _ in range(n)]
    placed = []
    for word in words:
        for _ in range(1000):
            dr, dc = rng.choice(DIRECTIONS)
            r, c = rng.randrange(n), rng.randrange(n)
            cells = [(r + dr * i, c + dc * i) for i in range(len(word))]
            if all(
                0 <= a < n and 0 <= b < n and grid[a][b] in (None, word[i])
                for i, (a, b) in enumerate(cells)
            ):
                for i, (a, b) in enumerate(cells):
                    grid[a][b] = word[i]
                placed.append(word)
                break
        else:
            print("تعذّر وضع الكلمة:", word)
    for r in range(n):
        for c in range(n):
            grid[r][c] = grid[r][c] or rng.choice(string.ascii_uppercase)
    return ["".join(row) for row in grid], placed


def main():
    parser = argparse.ArgumentParser(description="Word Search puzzle generator")
    parser.add_argument("n", type=int, help="grid size, 8..16")
    parser.add_argument("words", nargs="+")
    parser.add_argument("--absent", nargs="*", default=[], help="words listed but NOT hidden")
    parser.add_argument("--font", default=None, help="bold font file/name for the letters")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=Path, default=Path("printables"))
    args = parser.parse_args()
    if not 8 <= args.n <= 16:
        parser.error("n must be between 8 and 16")
    rng = random.Random(args.seed)
    words = [w.upper() for w in args.words]
    grid, placed = build_grid(args.n, words, rng)

    W, H, cell = 1240, 1754, 1000 // args.n               # A4 تقريباً (150 dpi)
    x0, y0 = (W - cell * args.n) // 2, 260
    bold = ([args.font] if args.font else []) + [
        "arialbd.ttf", "LiberationSans-Bold.ttf", "DejaVuSans-Bold.ttf"]
    page = Image.new("L", (W, H), 255)
    d = ImageDraw.Draw(page)
    d.text((W // 2, 130), "WORD SEARCH", 0, font=load_font(bold, 90), anchor="mm")
    letter_font = load_font(bold, int(cell * 0.62))
    for r in range(args.n):
        for c in range(args.n):
            d.text((x0 + c * cell + cell / 2, y0 + r * cell + cell / 2),
                   grid[r][c], 0, font=letter_font, anchor="mm")
    d.rectangle([x0 - 6, y0 - 6, x0 + cell * args.n + 6, y0 + cell * args.n + 6],
                outline=0, width=10)                       # الإطار الأسود
    d.text((x0, y0 + cell * args.n + 70), "FIND THESE WORDS", 0, font=load_font(bold, 40))
    small = load_font(["arial.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf"], 36)
    for i, word in enumerate(placed + [w.upper() for w in args.absent]):
        d.text((x0 + (i % 3) * 330, y0 + cell * args.n + 130 + (i // 3) * 50),
               word, 30, font=small)
    args.out.mkdir(exist_ok=True)
    stem = args.out / f"puzzle_{args.n}"
    page.save(f"{stem}.png")
    Path(f"{stem}_truth.txt").write_text("\n".join(grid))
    Path(f"{stem}_words.txt").write_text("\n".join(placed + [w.upper() for w in args.absent]))
    print(f"saved {stem}.png  +  _truth.txt  +  _words.txt   (hidden: {placed})")


if __name__ == "__main__":
    main()
