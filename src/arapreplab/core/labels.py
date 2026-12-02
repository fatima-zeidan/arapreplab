"""Tidy class labels and check that every class is big enough."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np


def _as_text(v: object) -> str:
    """Label as text; whole-number floats lose their ".0", so 1 and 1.0 are the same class."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if hasattr(v, "item"):  # numpy numbers
        return _as_text(v.item())
    return str(v)


def clean_labels(labels: Sequence[object]) -> Tuple[List[str], Dict[str, str]]:
    """Strip spaces from labels and merge ones that differ only in capital letters.

    Labels typed by hand often come as "positive", " positive" and "Positive". These are one class, so
    each group gets its most common spelling.

    Returns:
        the cleaned labels, and a mapping from every spelling that was changed to the one it became.
    """
    stripped = [" ".join(_as_text(v).split()) for v in labels]
    counts = Counter(stripped)
    groups: Dict[str, List[str]] = {}
    for spelling in counts:
        groups.setdefault(spelling.casefold(), []).append(spelling)
    canonical = {s: max(group, key=lambda g: (counts[g], g)) for group in groups.values() for s in group}
    cleaned = [canonical[s] for s in stripped]
    changed = {str(raw): new for raw, new in zip(labels, cleaned) if _as_text(raw) != new}
    return cleaned, changed


def label_array(labels: Sequence[object]) -> np.ndarray:
    """Cleaned labels as a numpy array of strings."""
    return np.asarray(clean_labels(labels)[0])


def check_classes(y: np.ndarray, n_splits: int) -> None:
    """Raise a clear error if there are fewer than two classes or a class is too small for the folds."""
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2:
        raise ValueError("The label column has only one class. A model needs at least two to tell apart.")
    small = [(c, n) for c, n in zip(classes, counts) if n < n_splits]
    if small:
        names = ", ".join(f"'{c}' ({n} texts)" for c, n in small)
        raise ValueError(f"Too few texts in {names}. Each class needs at least {n_splits} texts, one for each "
                         f"fold. Remove or merge that class in your file, or choose fewer folds in tab 3.")
