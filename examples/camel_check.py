"""Compare AraPrepLab's normalization steps with CAMeL Tools on the three datasets.

CAMeL Tools is the standard Arabic NLP toolkit, but it pulls in torch and transformers, so
AraPrepLab does not depend on it. This script checks that the two give the same output.

    pip install camel-tools
    python examples/camel_check.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import (normalize_alef_ar, normalize_alef_maksura_ar,
                                         normalize_teh_marbuta_ar)

from arapreplab.core.normalize import normalize_alef, normalize_ta_marbuta, normalize_ya, remove_diacritics
from arapreplab.io.console import utf8_output

DATA = Path(__file__).parent / "data"
PAIRS = {
    "remove diacritics": (remove_diacritics, dediac_ar),
    "unify alef": (normalize_alef, normalize_alef_ar),
    "alef maqsura to ya": (normalize_ya, normalize_alef_maksura_ar),
    "ta marbuta to ha": (normalize_ta_marbuta, normalize_teh_marbuta_ar),
}
FILES = {"oclar.csv": "review", "arabic_twitter.csv": "tweet", "arsarcasm.csv": "tweet"}


def main() -> None:
    utf8_output()
    for name, col in FILES.items():
        texts = pd.read_csv(DATA / name)[col].astype(str).tolist()
        for step, (ours, camel) in PAIRS.items():
            diff = [t for t in texts if ours(t) != camel(t)]
            print(f"{name:20} {step:20} same on {len(texts) - len(diff)}/{len(texts)} texts")
            for t in diff[:2]:
                extra = sorted({c for c in camel(t)} - {c for c in ours(t)})
                print(f"{'':42}differs: CAMeL keeps {', '.join(f'U+{ord(c):04X}' for c in extra)}")


if __name__ == "__main__":
    main()
