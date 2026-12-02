"""Generate the small synthetic sample dataset shipped with AraPrepLab (CC0).

The texts are artificial Lebanese/MSA-style restaurant reviews written for
testing. They contain the spelling variation AraPrepLab is designed to handle:
diacritics, tatweel, letter elongation, alef/ya/ta-marbuta variants, URLs,
punctuation and a few Arabizi rows. Use real corpora (see
``download_datasets.py``) for case studies.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

POS = ["الأكل لذيذ", "الخدمة ممتازة", "المكان نظيف", "بنصح فيه", "الأسعار معقولة", "الموظفين لطاف",
       "تجربة رائعة", "رح ارجع أكيد", "طيب كتير", "بيجنن", "الجو حلو", "سريعين بالخدمة"]
NEG = ["الأكل بارد", "الخدمة بطيئة", "المكان وسخ", "ما بنصح فيه", "الأسعار غالية", "الموظفين قلال ذوق",
       "تجربة سيئة", "ما رح ارجع", "مش طيب", "مقرف", "الانتظار طويل", "الطلب غلط"]
CONTEXT = ["المطعم", "على الغدا", "مع رفقاتي", "بالحمرا", "بجبيل", "يوم الأحد", "الطاولة عالبحر",
           "طلبنا مشاوي", "جربنا الحمص", "عالعشا", "بالليل", "مع العيلة"]
ARABIZI_POS = ["el akel 7elo ktir", "ktir tayeb w ndif", "bnsa7 fi aktar shi"]
ARABIZI_NEG = ["ma 3jbne abadan", "el service ktir ba6i2", "ma bnsa7 fi"]


def _noisify(text: str, rng: random.Random) -> str:
    if rng.random() < 0.25:
        text = text.replace("ا", "أ", 1)
    if rng.random() < 0.20:
        text = text.replace("ة", "ه")
    if rng.random() < 0.20:
        text = text.replace("ي ", "ى ", 1)
    if rng.random() < 0.20:
        text = text.replace("ل", "لـــ", 1)
    if rng.random() < 0.25:
        words = text.split()
        i = rng.randrange(len(words))
        w = words[i]
        if len(w) > 2:
            words[i] = w[:-1] + w[-1] * rng.randint(3, 6)
        text = " ".join(words)
    if rng.random() < 0.15:
        text = text.replace("ممتاز", "مُمْتَاز").replace("لذيذ", "لَذِيذ")
    if rng.random() < 0.15:
        text += rng.choice(["!!!", " 😍", " 👎", "...", " ؟"])
    if rng.random() < 0.05:
        text += " https://example.com/review"
    return text


def make(n: int = 600, positive_share: float = 0.75, seed: int = 42) -> list:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = "positive" if rng.random() < positive_share else "negative"
        if rng.random() < 0.04:
            text = rng.choice(ARABIZI_POS if label == "positive" else ARABIZI_NEG)
        else:
            main = rng.sample(POS if label == "positive" else NEG, k=rng.randint(1, 2))
            other = rng.sample(NEG if label == "positive" else POS, k=1) if rng.random() < 0.15 else []
            ctx = rng.sample(CONTEXT, k=rng.randint(1, 3))
            parts = main + other + ctx
            rng.shuffle(parts)
            text = _noisify(" ".join(parts), rng)
        rows.append({"id": i + 1, "review": text, "sentiment": label})
    return rows


if __name__ == "__main__":
    out = Path(__file__).parent / "data" / "sample_reviews.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "review", "sentiment"])
        w.writeheader()
        w.writerows(make())
    print(f"Wrote {out}")
