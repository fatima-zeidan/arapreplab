import random

import pytest


@pytest.fixture
def small_data():
    """Tiny two-class Arabic dataset with spelling variation."""
    rng = random.Random(0)
    pos = ["الأكل لذيذ", "الخدمة ممتازة", "المكان نظيف", "تجربة رائعة", "مُمْتَاز جداً"]
    neg = ["الأكل بارد", "الخدمة بطيئة", "المكان وسخ", "تجربة سيئة", "سَيِّئ كتير"]
    ctx = ["المطعم", "بيروت", "على الغدا", "مع العيلة", "يوم الأحد"]
    texts, labels = [], []
    for i in range(80):
        lab = "pos" if i % 2 == 0 else "neg"
        words = rng.sample(pos if lab == "pos" else neg, 2) + rng.sample(ctx, 2)
        t = " ".join(words)
        if rng.random() < 0.3:
            t = t.replace("ا", "أ", 1)
        if rng.random() < 0.3:
            t += "!!!"
        texts.append(t)
        labels.append(lab)
    return texts, labels
