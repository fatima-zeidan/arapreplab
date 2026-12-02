"""Load and save tabular text data (CSV, TSV, Excel) with Arabic-safe encodings."""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import List, Optional, Union

import pandas as pd

PathLike = Union[str, Path]
_ARABIC = re.compile(r"[\u0600-\u06FF]")
# utf-8-sig reads plain UTF-8 too and drops the BOM Excel adds; cp1256 is the old Windows Arabic code page.
_ENCODINGS = ("utf-8-sig", "cp1256", "latin-1")


def _encodings(path: Path) -> tuple:
    """Encodings to try, starting with the one the file's first bytes point to."""
    head = path.open("rb").read(4)
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return ("utf-16",)  # what Excel and Notepad call "Unicode text"
    return _ENCODINGS


def load_table(path: PathLike, sheet: Optional[Union[str, int]] = 0) -> pd.DataFrame:
    """Read a CSV/TSV/TXT/XLSX file into a DataFrame.

    The separator (comma, tab, semicolon) is detected. If detection fails, tab, semicolon and comma are
    tried in turn, and the first that gives more than one column is kept.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet)
    seps = ["\t"] if suffix in (".tsv", ".tab") else [None, "\t", ";", ","]
    last_err: Optional[Exception] = None
    for enc in _encodings(path):
        for sep in seps:
            try:
                df = pd.read_csv(path, sep=sep, engine="python", encoding=enc)
            except UnicodeDecodeError as err:
                last_err = err
                break  # wrong encoding: try the next one
            except (pd.errors.ParserError, csv.Error) as err:
                last_err = err
                continue  # wrong separator: try the next one
            if df.shape[1] > 1 or sep == seps[-1]:
                return df
    raise ValueError(f"Could not read {path.name}. Save it as CSV (UTF-8) or Excel and try again. ({last_err})")


def save_table(df: pd.DataFrame, path: PathLike) -> Path:
    """Write CSV (UTF-8 with BOM so Excel shows Arabic) or XLSX."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        df.to_excel(path, index=False)
    else:
        df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _arabic_share(series: pd.Series) -> float:
    s = series.dropna().astype(str).head(500)
    if s.empty:
        return 0.0
    return float(s.map(lambda t: len(_ARABIC.findall(t)) / max(1, len(t))).mean())


def suggest_text_column(df: pd.DataFrame) -> Optional[str]:
    """Guess the text column: long strings with Arabic script."""
    best, best_score = None, -1.0
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        mean_len = s.dropna().astype(str).str.len().mean() or 0.0
        score = mean_len * (0.2 + _arabic_share(s))
        if score > best_score:
            best, best_score = str(col), score
    return best


def suggest_label_column(df: pd.DataFrame, text_column: Optional[str] = None,
                         max_classes: int = 20) -> Optional[str]:
    """Guess the label column: few distinct values, not the text column."""
    candidates: List[tuple] = []
    for col in df.columns:
        if str(col) == text_column:
            continue
        k = df[col].nunique(dropna=True)
        if k == df[col].notna().sum():  # every value unique: an ID, not a label
            continue
        if 2 <= k <= max_classes:
            candidates.append((k, str(col)))
    return sorted(candidates)[0][1] if candidates else None
