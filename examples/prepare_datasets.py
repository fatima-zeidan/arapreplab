"""Turn the raw downloads into the CSV files used in the case studies.

  OCLAR, UCI dataset 499: https://archive.ics.uci.edu/dataset/499
      Omari, M., Al-Hajj, M., Hammami, N., Sabra, A. (2019).
      Opinion Corpus for Lebanese Arabic Reviews (OCLAR). https://doi.org/10.24432/C5SP66
      License: CC BY 4.0

  Arabic Twitter, UCI dataset 293: https://archive.ics.uci.edu/dataset/293
      Abdulla, N. (2013). Twitter Data set for Arabic Sentiment Analysis. https://doi.org/10.24432/C5F31B
      License: CC BY 4.0

  ArSarcasm: https://github.com/iabufarha/ArSarcasm (files in the dataset/ folder)
      Abu Farha, I., Magdy, W. (2020). From Arabic Sentiment Analysis to Sarcasm Detection:
      The ArSarcasm Dataset. OSACT 4, pages 32-39.
      License: MIT

Usage (any of the three options can be left out):
  python examples/prepare_datasets.py
      --oclar "path/to/OCLAR - Opinion Corpus for Lebanese Arabic Reviews.csv"
      --twitter "path/to/Twitter"
      --arsarcasm "path/to/ArSarcasm/dataset"

The Twitter path is the extracted folder that contains Positive/ and Negative/.
The ArSarcasm path is the folder that holds ArSarcasm_train.csv and ArSarcasm_test.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from arapreplab.io.console import utf8_output

OUT_DIR = Path(__file__).parent / "data"

# Star counts published on the UCI page for OCLAR.
OCLAR_STARS = {1: 303, 2: 148, 3: 418, 4: 734, 5: 2313}


def read_tweet(path: Path) -> str:
    """Most tweet files are UTF-8 (some with a BOM); a few use the Windows Arabic code page."""
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1256")
    return " ".join(text.split())


def prepare_oclar(src: Path) -> pd.DataFrame:
    df = pd.read_csv(src, encoding="utf-8-sig")
    df = df.rename(columns={"pagename": "place"})
    df["review"] = df["review"].astype(str).str.split().str.join(" ")
    df["rating"] = df["rating"].astype(int)
    # The OCLAR authors treat 3 to 5 stars as positive and 1 to 2 as negative.
    df["sentiment"] = df["rating"].map(lambda r: "positive" if r >= 3 else "negative")
    return df[["place", "review", "rating", "sentiment"]]


def prepare_twitter(folder: Path) -> pd.DataFrame:
    rows = []
    for label in ("Positive", "Negative"):
        files = sorted((folder / label).glob("*.txt"), key=lambda p: int("".join(c for c in p.stem if c.isdigit())))
        for f in files:
            rows.append({"file": f"{label}/{f.name}", "tweet": read_tweet(f), "sentiment": label.lower()})
    return pd.DataFrame(rows)


def prepare_arsarcasm(folder: Path) -> pd.DataFrame:
    parts = []
    for split in ("train", "test"):
        df = pd.read_csv(folder / f"ArSarcasm_{split}.csv", encoding="utf-8")
        df["split"] = split
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    # Tweets are stored with an extra pair of quotes around them.
    df["tweet"] = df["tweet"].astype(str).str.strip().str.strip('"').str.split().str.join(" ")
    df["sarcasm"] = df["sarcasm"].astype(str).str.lower().map({"true": "sarcastic", "false": "not_sarcastic"})
    return df[["tweet", "sentiment", "sarcasm", "dialect", "source", "split"]]


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def main() -> None:
    utf8_output()
    ap = argparse.ArgumentParser(description="Prepare the case-study datasets.")
    ap.add_argument("--oclar", type=Path)
    ap.add_argument("--twitter", type=Path)
    ap.add_argument("--arsarcasm", type=Path)
    args = ap.parse_args()
    if not (args.oclar or args.twitter or args.arsarcasm):
        ap.error("give at least one of --oclar, --twitter, --arsarcasm")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_ok = True

    if args.oclar:
        print("OCLAR")
        oclar = prepare_oclar(args.oclar)
        stars = oclar["rating"].value_counts().sort_index().to_dict()
        all_ok &= check("rows", len(oclar) == 3916, f"{len(oclar)} (expected 3916)")
        all_ok &= check("star counts", stars == OCLAR_STARS, str(stars))
        all_ok &= check("empty reviews", oclar["review"].str.strip().eq("").sum() == 0,
                        str(int(oclar["review"].str.strip().eq("").sum())))
        print("  labels:", oclar["sentiment"].value_counts().to_dict())
        oclar.to_csv(OUT_DIR / "oclar.csv", index=False, encoding="utf-8-sig")

    if args.twitter:
        print("Arabic Twitter")
        tw = prepare_twitter(args.twitter)
        counts = tw["sentiment"].value_counts().to_dict()
        all_ok &= check("rows", len(tw) == 2000, f"{len(tw)} (expected 2000)")
        all_ok &= check("labels", counts == {"positive": 1000, "negative": 1000}, str(counts))
        # Five negative files in the original archive are empty, so they are dropped here.
        empty = tw[tw["tweet"].eq("")]
        if len(empty):
            print(f"  dropped {len(empty)} empty files: {', '.join(empty['file'])}")
        tw = tw[tw["tweet"].ne("")].reset_index(drop=True)
        print("  rows kept:", len(tw), tw["sentiment"].value_counts().to_dict())
        tw.to_csv(OUT_DIR / "arabic_twitter.csv", index=False, encoding="utf-8-sig")

    if args.arsarcasm:
        print("ArSarcasm")
        sarc = prepare_arsarcasm(args.arsarcasm)
        all_ok &= check("rows", len(sarc) == 10547, f"{len(sarc)} (expected 10547)")
        all_ok &= check("sarcastic tweets", (sarc["sarcasm"] == "sarcastic").sum() == 1682,
                        f"{int((sarc['sarcasm'] == 'sarcastic').sum())} (expected 1682)")
        all_ok &= check("empty tweets", sarc["tweet"].eq("").sum() == 0, str(int(sarc["tweet"].eq("").sum())))
        print("  sentiment:", sarc["sentiment"].value_counts().to_dict())
        print("  dialect:", sarc["dialect"].value_counts().to_dict())
        sarc.to_csv(OUT_DIR / "arsarcasm.csv", index=False, encoding="utf-8-sig")

    print(f"\nSaved to {OUT_DIR}" if all_ok else "\nSome checks failed, look at the lines marked FAIL.")


if __name__ == "__main__":
    main()
