"""search.py: البحث عن الكلمات في مصفوفة الحروف (8 اتجاهات + البحث المرن + المسارات الحرة).

تشبيه: كأن عندنا ثماني "عيون" تمشي من كل خلية بخط مستقيم، كل عين باتجاه،
وتقارن الحروف التي تمر عليها بحروف الكلمة.
"""

from itertools import product

import numpy as np

from .vision import alphabet, CELL, matrix

# الاتجاهات الثمانية (dr, dc): أفقي وعمودي وقطري وعكسها.
DIRECTIONS = [d for d in product(range(-1, 2), repeat=2) if any(d)]

# سقوف أمان للبحث بالمسار الحر (B2): تمنع الانفجار بلوحات فيها حروف مكررة كثيراً.
MAX_PATHS_PER_WORD = 50
MAX_VISITS = 300_000


def neighbors(r, c, rows, cols):
    """الجيران الثمانية للخلية (r, c) داخل الشبكة: 3 في الزاوية، 5 على الحافة، 8 بالداخل."""
    return [
        (r + i, c + j) for i, j in DIRECTIONS if 0 <= r + i < rows and 0 <= c + j < cols
    ]


def candidates(s):
    """أفضل ثلاثة مرشحين (حرف، درجة) لخلية واحدة من متجه درجاتها s."""
    return [(alphabet(s)[k], round(float(s[k]), 4)) for k in s.argsort()[::-1][:3]]


def cell_map(scores, inverse):
    """خريطة الخلايا: رقم الصف والعمود، مركز الخلية على الصورة الأصلية، الجيران، أفضل 3.

    المركز يُحسب بالمستوى المصحح ثم يُرجَع للصورة الأصلية بمعكوس الـ Homography.
    """
    rows, cols = scores.shape[:2]
    for r, c in np.ndindex(rows, cols):
        x, y, z = inverse @ [(c + 0.5) * CELL, (r + 0.5) * CELL, 1]
        yield dict(
            row=r,
            col=c,
            center=[x / z, y / z],
            neighbors=neighbors(r, c, rows, cols),
            top3=candidates(scores[r, c]),
        )


def solve(scores, words, min_score=0.68, max_gap=0.055, extra_sub=0):
    """يبحث عن كل كلمة بثمانية اتجاهات. يعيد {كلمة: [مسارات]}، قائمة فارغة = غير موجودة.

    1) بحث مطابق (Exact) أولاً.
    2) إذا لم تنجح الكلمة: بحث مرن (Tolerant) نسمح فيه باستبدال حرف (أو اثنين للكلمات
       الطويلة) في خلايا ثقتها منخفضة وحرف الكلمة ضمن أفضل مرشحَين. تُعلَّم الكلمة
       "وُجدت مع شك" (substitutions غير فارغة) ولا نعلن أبداً أنها غير موجودة بسبب شك.
    """
    grid = matrix(scores)
    rows, cols = scores.shape[:2]
    result = {}
    for word in dict.fromkeys(words):
        exact, uncertain, seen = [], [], set()
        for r, c in np.ndindex(rows, cols):
            for i, j in DIRECTIONS:
                n = len(word) - 1
                if not (0 <= r + i * n < rows and 0 <= c + j * n < cols):
                    continue                              # الكلمة تخرج من الشبكة
                path, changes = [], []
                for t, char in enumerate(word):
                    a, b = r + i * t, c + j * t
                    path.append((a, b))
                    if grid[a][b] == char:
                        continue
                    s = scores[a, b]
                    target = s[alphabet(s).index(char)]
                    if (
                        len(changes) >= (2 if n >= 6 else 1) + extra_sub  # حد الاستبدالات
                        or target < min_score                  # ثقة الحرف المطلوب ضعيفة
                        or s.max() - target > max_gap          # بعيد عن الأفضل
                        or (s > target).sum() >= 3             # ليس ضمن أفضل اثنين
                    ):
                        break
                    changes.append((a, b))
                else:
                    # المسار وعكسه نفس الشيء (Palindrome): نحسبه مرة واحدة
                    key = min(tuple(path), tuple(path[::-1]))
                    if key not in seen:
                        seen.add(key)
                        (uncertain if changes else exact).append(
                            dict(
                                start=(r, c),
                                direction=(i, j),
                                cells=path,
                                substitutions=changes,
                            )
                        )
        result[word] = exact or uncertain
    return result


def free_paths(grid, words):
    """B2 (Wasla): كلمات تنعطف. كل حرف تالٍ هو أي جار للحرف السابق دون تكرار خلية.

    نبني Trie من كلمات القائمة ونمشي Backtracking؛ نقطع المسار فور أن لا يوجد
    في الـ Trie ما يبدأ بحروفه. السقفان MAX_* يمنعان الانفجار عند تكرار الحروف.
    """
    root, result = {}, {w: [] for w in words}
    for word in words:
        node = root
        for char in word:
            node = node.setdefault(char, {})
        node[None] = word                                  # علامة نهاية كلمة
    rows, cols = len(grid), len(grid[0])
    adj = {p: neighbors(*p, rows, cols) for p in np.ndindex(rows, cols)}
    budget = [MAX_VISITS]

    def visit(p, node, path):
        budget[0] -= 1
        if budget[0] < 0:
            return
        child = node.get(grid[p[0]][p[1]])
        if not child:
            return                                         # لا كلمة تبدأ بهذه الحروف
        path.append(p)
        if None in child and len(result[child[None]]) < MAX_PATHS_PER_WORD:
            result[child[None]].append(
                dict(start=path[0], cells=path.copy(), substitutions=[])
            )
        if len(child) > int(None in child):                # يوجد تمديد ممكن
            for q in adj[p]:
                if q not in path:
                    visit(q, child, path)
        path.pop()                                         # Backtrack

    for p in adj:
        visit(p, root, [])
    return result
