"""Summarise the time-on-task study and print the numbers for the paper.

Usage, from the repository root:
    python paper/usability/score_study.py
    python paper/usability/score_study.py --file other_results.csv

results.csv has one row per person per tool:
    person     D1 and D2 (developers), U1, U2, ... (users), P1, P2, ... (programmers)
    role       developer, user or programmer
    codes      yes or no (does this person write Python?)
    tool       arapreplab or python
    minutes    time from reading the task to the last answer, e.g. 6.5
    correct    right answers out of 5 (see README.md for the key)
    clicks     number of clicks, AraPrepLab rows only (optional)
    lines      lines of code written, Python rows only (optional)
    help       times we had to help (optional)
    comment    anything worth quoting (optional)

The script prints the medians and ranges per tool and role and saves usability.png.
SUS columns sus1 to sus10 are optional; if they are present, the SUS score is reported too.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from arapreplab.io.console import utf8_output

HERE = Path(__file__).parent
ODD = [1, 3, 5, 7, 9]
EVEN = [2, 4, 6, 8, 10]


def sus_score(row: pd.Series) -> float:
    """Standard SUS scoring (Brooke, 1996): 0 to 100."""
    odd = sum(row[f"sus{i}"] - 1 for i in ODD)
    even = sum(5 - row[f"sus{i}"] for i in EVEN)
    return 2.5 * (odd + even)


def describe(values: pd.Series) -> str:
    """Median and range in minutes, as written in the paper."""
    v = values.dropna()
    if v.empty:
        return "no data"
    if len(v) == 1:
        return f"{v.iloc[0]:.1f} min"
    return f"median {v.median():.1f} min (range {v.min():.1f} to {v.max():.1f}, n={len(v)})"


def load(path: Path) -> pd.DataFrame:
    """Read results.csv and check the columns that must be there."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    needed = ["person", "role", "tool", "minutes", "correct"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns: {missing}")
    if df.empty:
        raise SystemExit("results.csv has no rows yet.")
    for col in ("role", "tool", "codes"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.lower()
    bad = ~df["tool"].isin(["arapreplab", "python"])
    if bad.any():
        raise SystemExit(f"tool must be arapreplab or python. Check rows: {df.index[bad].tolist()}")
    return df


def main() -> None:
    utf8_output()
    ap = argparse.ArgumentParser(description="Summarise the AraPrepLab time-on-task study.")
    ap.add_argument("--file", type=Path, default=HERE / "results.csv")
    args = ap.parse_args()
    df = load(args.file)

    app = df[df["tool"] == "arapreplab"]
    code = df[df["tool"] == "python"]
    users = app[app["role"] == "user"]

    roles = df.drop_duplicates("person")["role"].value_counts()
    print(f"People: {df['person'].nunique()} (" + ", ".join(f"{n} {r}s" for r, n in roles.items()) + ")")
    print()
    print("AraPrepLab")
    print(f"  users:      {describe(users['minutes'])}; "
          f"{int((users['correct'] >= 4).sum())} of {len(users)} got at least 4 of 5 right")
    devs_app = app[app["role"] == "developer"]
    if len(devs_app):
        print(f"  developers: {describe(devs_app['minutes'])}")
    if "clicks" in app.columns and app["clicks"].notna().any():
        print(f"  clicks:     median {app['clicks'].median():.0f}")
    if "help" in users.columns:
        print(f"  times we had to help users: {int(users['help'].fillna(0).sum())}")

    if len(code):
        print("Python")
        for role, rows in code.groupby("role", sort=False):
            scored = rows["correct"].dropna()
            right = (f"; {int((scored >= 4).sum())} of {len(scored)} scored got at least 4 of 5 right"
                     if len(scored) else "; answers not scored")
            print(f"  {role}: {describe(rows['minutes'])}{right}")
        if "lines" in code.columns and code["lines"].notna().any():
            print(f"  lines of code: median {code['lines'].median():.0f}")
        paired = app.merge(code, on="person", suffixes=("_app", "_py"))
        if len(paired):
            saved = paired["minutes_py"] - paired["minutes_app"]
            ratio = paired["minutes_py"] / paired["minutes_app"]
            print(f"  same person, Python minus AraPrepLab: median {saved.median():.1f} min saved, "
                  f"about {ratio.median():.1f} times faster in AraPrepLab (n={len(paired)})")

    sus_cols = [f"sus{i}" for i in range(1, 11)]
    if all(c in df.columns for c in sus_cols):
        rated = df.dropna(subset=sus_cols).drop_duplicates("person")
        if len(rated):
            scores = rated.apply(sus_score, axis=1)
            print(f"SUS: mean {scores.mean():.1f}, SD {scores.std(ddof=1) if len(scores) > 1 else 0:.1f}, "
                  f"n={len(scores)} (the usual average is 68)")

    if "comment" in df.columns:
        notes = df.dropna(subset=["comment"])
        notes = notes[notes["comment"].astype(str).str.strip() != ""]
        if len(notes):
            print("\nComments:")
            for _, r in notes.iterrows():
                print(f"  {r['person']} ({r['tool']}): {r['comment']}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups, labels = [], []
    for tool, role, label in [("arapreplab", "user", "AraPrepLab\n(users)"),
                              ("arapreplab", "developer", "AraPrepLab\n(developers)"),
                              ("python", None, "Python\n(typed reference)")]:
        sel = df[(df["tool"] == tool) & ((df["role"] == role) if role else True)]["minutes"].dropna()
        if len(sel):
            groups.append(sel.to_numpy())
            labels.append(label)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, g in enumerate(groups, start=1):
        ax.scatter(np.full(len(g), i), g, color="#4C78A8", zorder=3)
        ax.hlines(np.median(g), i - 0.25, i + 0.25, color="black", linewidth=2)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.set_xlim(0.5, len(labels) + 0.5)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("minutes to finish the task")
    ax.set_title("Time on task (black line = median)")
    fig.tight_layout()
    out = args.file.with_name("usability.png")
    fig.savefig(out, dpi=200)
    print(f"\nChart saved to {out}")


if __name__ == "__main__":
    main()
