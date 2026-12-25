# AR Word Search Solver — حل ألغاز الكلمات بالواقع المعزز (Classical Computer Vision)

مشروع مقرر الرؤية الحاسوبية، جامعة دمشق — كلية الهندسة المعلوماتية، قسم الذكاء الصنعي.
الكاميرا ترى ورقة ألغاز كلمات مطبوعة → التطبيق يكشف الشبكة ويقرأ الحروف ويبحث عن الكلمات
ويرسم خطاً ملوناً فوق كل كلمة على الفيديو المباشر، ويبقى الخط ملتصقاً بالورقة عند تحريكها.

> **القيود:** OpenCV + NumPy فقط. لا Machine Learning ولا Deep Learning ولا OCR جاهز.
> مكتبة Pillow تُستعمل **فقط** لرسم قوالب الحروف من ملفات الخطوط (مسموح من الأستاذ).

## 1. التشغيل السريع (Windows)

```powershell
python -m pip install -r requirements.txt     # أو: setup.cmd (يثبّت ويشغّل الاختبارات)
python -m unittest -v                         # كل الاختبارات لازم تكون ok
python -m ar_wordsearch --source 0 --words words.txt        # كاميرا حية
```

| الحالة | الأمر |
|---|---|
| كاميرا حية | `python -m ar_wordsearch --source 0 --words words.txt` (أو `run_camera.cmd`) |
| كاميرا ثانية / هاتف ككاميرا ويب | `--source 1` (أو `run_phone.cmd`) — الأرقام تظهر بـ `--list-cameras` |
| كاميرا IP (تطبيق IP Webcam) | `--source "http://192.168.1.10:8080/video"` |
| ملف فيديو | `--source video.mp4` (أو اسحب الفيديو فوق `run_video.cmd`) |
| مجلد صور / صورة | `--source folder_or_image` (Space للصورة التالية، أو `--delay 1500` للتقدم تلقائياً) |
| الصورة معكوسة (كاميرا ويب) | أضف `--mirror` |
| بدون نافذة (للتجارب) | `--headless` |
| كلمات منعطفة (B2) | `--free` |
| حروف عربية (B1) | `--arabic --words arabic/words.txt` |
| حفظ فيديو النتيجة | `--record out.mp4` (يُحفظ تلقائياً لملفات الفيديو) |

ملف الكلمات: UTF-8، **كلمة بكل سطر، من 1 إلى 10 كلمات** (قد تكون بعضها غير موجودة بالشبكة).
الشبكة المعيارية من 8×8 إلى 16×16 (الحجم يُستنتج تلقائياً).

## 2. المفاتيح

`S` لقطة (PNG + JSON) · `Space` إيقاف/متابعة · `D` وضع Debug · `R` Reset (إعادة البحث) ·
`N` المسار البديل (مع `--free`) · `Q` أو `Esc` خروج.

## 3. كيف يعمل (State Machine)

`SEARCH → LOCK → READ → TRACK → LOST` (وعند الفقدان نعود إلى SEARCH).

| الملف | المهمة |
|---|---|
| `ar_wordsearch/__main__.py` | T1: المصدر الموحد، الحلقة، FPS، المفاتيح، شريط الحالة على الإطار |
| `ar_wordsearch/vision.py` | T2+T3: كشف الشبكة، Perspective Warp، استنتاج الصفوف/الأعمدة، قراءة الحروف |
| `ar_wordsearch/search.py` | T3: بحث 8 اتجاهات، البحث المرن، خريطة الخلايا، المسارات الحرة (B2) |
| `ar_wordsearch/engine.py` | T4+T5: آلة الحالات، Lucas-Kanade + RANSAC، التصويت، الحجب، الإسقاط AR |
| `ar_wordsearch/arabic.py` | B1: قراءة الحروف العربية بخطوتين (الجسم ثم النقاط) |
| `scratch.py` + `compare_t6.py` | T6: Homography/Warp/NCC/Morphology/Components بـ NumPy ومقارنة مع OpenCV |
| `make_puzzle.py` | يولّد أوراق للطباعة (8×8 .. 16×16) مع ملف الحل |
| `evaluate.py`, `snapshots.py` | التجارب والقياسات (JSON/CSV) وتقييم اللقطات |

## 4. أوراق جاهزة للطباعة

مجلد `printables/` فيه ورق 8×8 و12×12 و16×16 (وملفات الكلمات وملفات الحل). لتوليد ورقة جديدة:
`python make_puzzle.py 12 CAMERA PIXEL KERNEL --absent ZEBRAX --seed 3`

## 5. القياسات الحقيقية (من كاميرتك)

```powershell
python -m ar_wordsearch --source 0 --words printables\puzzle_12_words.txt --out live   # S لحفظ لقطات
python snapshots.py printables\puzzle_12_truth.txt --words printables\puzzle_12_words.txt --folder live                        # دقة القراءة
python compare_t6.py                                                                    # T6: مقارنة مع OpenCV
```

## 6. حدود معروفة (اذكرها بصراحة بالتقرير)

* تحتاج الورقة أن تكون **كاملة داخل الصورة** (الإطار الأسود كله ظاهر).
* القراءة تنتظر ثبات الورقة ووضوح الصورة؛ مع فوكس سيئ تظهر رسالة على الشاشة.
  بعد 3 ثوانٍ يخفف النظام شرط الحدة، لكن الدقة تنخفض.
* دوران سريع جداً (> ~60°/ث) أو Motion Blur كبير يفقد التتبع فيعود إلى SEARCH.
* يد على الورقة **قبل** القفل قد تُفسد قراءة الخلايا المغطاة.
* قوالب الحروف من خطوط Arial/Verdana/... (إن وُجدت بالجهاز) + خطوط مرفقة بالمشروع
  (Liberation, DejaVu, Carlito). خط غريب جداً قد ينقص الدقة (البحث المرن يخفف الأثر).
* B1 (العربية) تجريبي ويحتاج اختبار ورقة مطبوعة؛ لا يوجد فيه فصل لحروف متصلة.
