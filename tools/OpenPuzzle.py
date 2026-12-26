"""Windows picker for a single puzzle image or video."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import filedialog, messagebox
from datetime import datetime

base = Path(__file__).resolve().parents[1]
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
media = filedialog.askopenfilename(parent=root, title="1 - اختر صورة أو فيديو الشبكة",
    initialdir=base, filetypes=[("Image or video", "*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov *.mkv *.wmv")])
if not media:
    sys.exit()
words = filedialog.askopenfilename(parent=root, title="2 - اختر ملف الكلمات",
    initialdir=base, initialfile="words.txt", filetypes=[("Words", "*.txt")])
if not words:
    sys.exit()
out = base / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
print("Processing... Output:", out, flush=True)
args = [sys.executable,"-m","ar_wordsearch","--source",media,"--words",words,"--out",str(out),"--headless"]
if any("\u0600" <= c <= "\u06ff" for c in Path(words).read_text(encoding="utf-8-sig")):
    args.append("--arabic")
run = subprocess.run(args,cwd=base)
if run.returncode:
    messagebox.showerror("Word Search","تعذرت المعالجة. تأكد من الملف ومن وجود 5 إلى 10 كلمات مختلفة، كل كلمة بسطر.",parent=root)
    sys.exit(1)
result = next(out.glob("*_solved.mp4"), None)
if not result:
    import json
    result = next(out.glob("*.png"))
    if json.loads(result.with_suffix(".json").read_text())["state"] != "TRACK":
        messagebox.showwarning("Word Search","لم يتم اكتشاف الشبكة. تأكد أن الإطار الأسود كامل والصورة واضحة.",parent=root)
os.startfile(result)
