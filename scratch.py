"""T6: independent reference implementations using only NumPy."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def transform(points, H):
    p = np.column_stack((points, np.ones(len(points)))) @ H.T
    return p[:, :2] / p[:, 2:]


def normalize(points):
    center = np.mean(points, axis=0)
    scale = np.sqrt(2) / np.linalg.norm(points - center, axis=1).mean()
    T = np.array(
        [[scale, 0, -scale * center[0]], [0, scale, -scale * center[1]], [0, 0, 1]]
    )
    return transform(points, T), T


def dlt(src, dst):
    if len(src) < 4:
        raise ValueError("Four correspondences required")
    p, A = normalize(np.asarray(src))
    q, B = normalize(np.asarray(dst))
    rows = []
    for (x, y), (u, v) in zip(p, q):
        rows.extend(
            [
                [x, y, 1, 0, 0, 0, -u * x, -u * y, -u],
                [0, 0, 0, x, y, 1, -v * x, -v * y, -v],
            ]
        )
    if np.linalg.matrix_rank(rows) < 8:
        raise ValueError("Degenerate correspondences")
    H = np.linalg.inv(B) @ np.linalg.svd(rows)[2][-1].reshape(3, 3) @ A
    return H / H[2, 2]


def ransac(src, dst, threshold=2, iterations=300, confidence=0.999):
    """RANSAC: يجرّب 4 نقاط عشوائية، يبني منها Homography، ويعدّ كم نقطة تتفق معها.

    تشبيه: نسأل 4 شهود عشوائيين عن رواية، ثم نرى كم شخصاً آخر يوافقها؛ نكرر ونحتفظ
    بالرواية الأكثر موافقة، فيُتجاهل الشهود الكاذبون (Outliers).
    التسريع: نتوقف مبكراً عندما نصبح واثقين بنسبة `confidence` أننا التقطنا عينة
    سليمة (عدد المحاولات اللازم = log(1-p) / log(1-w^4) حيث w نسبة النقاط الجيدة).
    """
    rng = np.random.default_rng(42)
    best = np.zeros(len(src), bool)
    needed = iterations
    tries = 0
    while tries < min(iterations, needed):
        tries += 1
        idx = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[idx], dst[idx])
        except (ValueError, np.linalg.LinAlgError):
            continue
        good = np.linalg.norm(transform(src, H) - dst, axis=1) < threshold
        if good.sum() > best.sum():
            best = good
            w = good.mean()
            if w >= 1:
                break
            needed = int(np.ceil(np.log(1 - confidence) / np.log(1 - w**4 + 1e-12))) + 3
    return dlt(src[best], dst[best]), best


def inverse_warp(im, H, size):
    w, h = size
    y, x = np.indices((h, w))
    u, v = transform(np.column_stack((x.ravel(), y.ravel())), np.linalg.inv(H)).T
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - j
    result = np.zeros((h * w,) + im.shape[2:])
    for dx, dy, weight in [
        (0, 0, (1 - a) * (1 - b)),
        (1, 0, a * (1 - b)),
        (0, 1, (1 - a) * b),
        (1, 1, a * b),
    ]:
        xx, yy = i + dx, j + dy
        ok = (xx >= 0) & (yy >= 0) & (xx < im.shape[1]) & (yy < im.shape[0])
        result[ok] += im[yy[ok], xx[ok]] * weight[ok].reshape(
            (-1,) + (1,) * (im.ndim - 2)
        )
    return result.reshape((h, w) + im.shape[2:])


def ncc(image, template):
    """Normalized Cross-Correlation (NCC) بالـ NumPy فقط، بدون حلقات على البكسلات.

    تشبيه: نضع القالب فوق كل مكان من الصورة ونسأل: "هل الشكل يشبه؟" مع تجاهل
    السطوع العام (نطرح المتوسط) وقوة التباين (نقسم على الانحراف المعياري)،
    ولهذا يتحمل NCC تغيّر الإضاءة أكثر من SSD.

    الصيغة: NCC = Σ(x - x̄)(t - t̄) / ( ||x - x̄|| · ||t - t̄|| )
    السرعة: بدل بناء مصفوفة ضخمة (كانت تحتاج GBs) نستعمل
      * Integral Images لمجموع ومجموع مربعات كل نافذة (للمتوسط والتباين)،
      * FFT لحساب مجموع (x · t0) لكل المواضع دفعة واحدة.
    النتيجة تطابق cv.matchTemplate(TM_CCOEFF_NORMED) (فرق < 0.005).
    """
    image = image.astype(np.float64)
    t = template.astype(np.float64)
    h, w = t.shape
    H, W = image.shape
    t0 = t - t.mean()
    t_norm = np.sqrt((t0**2).sum())

    def window_sum(a):
        """مجموع كل نافذة h x w بـ Integral Image."""
        c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        return c[h:, w:] - c[:-h, w:] - c[h:, :-w] + c[:-h, :-w]

    s1, s2 = window_sum(image), window_sum(image**2)
    spectrum = np.fft.rfft2(image, (H, W)) * np.conj(np.fft.rfft2(t0, (H, W)))
    corr = np.fft.irfft2(spectrum, (H, W))[: H - h + 1, : W - w + 1]
    var = s2 - s1**2 / (h * w)                  # مجموع مربعات الانحراف لكل نافذة
    ok = var > 1e-3                             # النافذة المسطحة (تباين صفر) تعطي 0
    out = np.zeros_like(corr)
    out[ok] = corr[ok] / (np.sqrt(var[ok]) * t_norm)
    return out


def _separable(a, op):
    """نافذة 3x3 كاملة = 3 مقارنات أفقية ثم 3 عمودية (أسرع بكثير وبنفس النتيجة)."""
    p = np.pad(a, 1, mode="edge")
    r = op(op(p[:, :-2], p[:, 1:-1]), p[:, 2:])
    return op(op(r[:-2], r[1:-1]), r[2:])


def erode(a):
    """Erosion بعنصر بنائي 3x3: أصغر قيمة بين الجيران."""
    return _separable(a, np.minimum)


def dilate(a):
    """Dilation بعنصر بنائي 3x3: أكبر قيمة بين الجيران."""
    return _separable(a, np.maximum)


def opening(a):
    return dilate(erode(a))


def closing(a):
    return erode(dilate(a))


def components(a):
    """Connected Components Labeling (8-connectivity) بالـ NumPy.

    تشبيه: كل بكسل حبر يبدأ برقم خاص به، ثم "يسأل جيرانه" ويأخذ أصغر رقم يسمعه؛
    يتكرر هذا فتنتشر الأرقام الصغيرة داخل كل شكل حتى يحمل الشكل كله رقماً واحداً.
    نسرّع الانتشار بـ Pointer Jumping (كل بكسل يقفز إلى رقم الرقم) فتكفي
    عشرات الجولات حتى للأشكال الطويلة. يعيد (عدد المكونات + الخلفية، مصفوفة الأرقام).
    """
    fg = a > 0
    h, w = a.shape
    index = np.arange(1, h * w + 1).reshape(h, w)
    big = h * w + 1
    labels = np.where(fg, index, big)
    padded_fg = np.pad(fg, 1)
    while True:
        p = np.pad(labels, 1, constant_values=big)
        new = labels.copy()
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                if dy == dx == 1:
                    continue
                neighbour = p[dy : dy + h, dx : dx + w]
                new = np.minimum(new, neighbour)
        new = np.where(fg, new, big)
        # Pointer Jumping: الرقم نفسه هو عنوان بكسل؛ نقفز إلى رقم ذلك البكسل
        flat = np.append(new.ravel(), big)
        jumped = flat[np.minimum(new.ravel(), big) - 1]
        new = np.where(fg, np.minimum(new, jumped.reshape(h, w)), big)
        if np.array_equal(new, labels):
            break
        labels = new
    values, inverse = np.unique(np.where(fg, labels, 0), return_inverse=True)
    return len(values), inverse.reshape(h, w)
