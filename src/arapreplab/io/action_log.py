"""Record what the user does in the app and replay it as a Python script or a Jupyter notebook.

Each action is stored as plain data (a kind and its parameters), so the log can also be saved
inside a JSON report. ``to_script`` and ``to_notebook`` turn the same list into code that runs
without the GUI and gives the same results, because every random step uses the recorded seed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

from .. import __version__

PathLike = Union[str, Path]

KINDS = ("load", "cleaning", "experiment", "auto", "use_best", "topics", "train", "predict", "check", "transformer",
         "export_clean", "save_model")


@dataclass
class Action:
    kind: str
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """The action as a plain dict."""
        return {"kind": self.kind, "params": self.params}


@dataclass
class ActionLog:
    """Ordered list of the actions taken in one analysis."""

    actions: List[Action] = field(default_factory=list)

    def start(self, data_path: str, text_column: str, label_column: str,
              config: Dict[str, Any] | None = None, drop_duplicates: bool = False) -> None:
        """Begin a new analysis. Loading data clears the earlier actions.

        Pass the cleaning setup that is already chosen, if any, so the replay uses it too.
        """
        params: Dict[str, Any] = {"path": str(data_path), "text_column": text_column, "label_column": label_column}
        if drop_duplicates:
            params["drop_duplicates"] = True
        self.actions = [Action("load", params)]
        if config and (config.get("steps") or config.get("stopwords") or config.get("negation")
                       or config.get("stemmer", "none") != "none"):
            self.actions.append(Action("cleaning", {"config": config}))

    def add(self, kind: str, **params: Any) -> None:
        """Record one action. Choosing a cleaning setup twice in a row keeps only the second one."""
        if kind not in KINDS:
            raise ValueError(f"Unknown action {kind!r}")
        if not self.actions:
            raise ValueError("Load data before recording other actions.")
        if kind in ("cleaning", "use_best") and self.actions[-1].kind in ("cleaning", "use_best"):
            self.actions.pop()
        self.actions.append(Action(kind, params))

    def to_list(self) -> List[Dict[str, Any]]:
        """Every action as a plain dict, in order."""
        return [a.to_dict() for a in self.actions]

    @classmethod
    def from_list(cls, items: List[Dict[str, Any]]) -> "ActionLog":
        """Rebuild a log saved with to_list."""
        return cls([Action(d["kind"], dict(d.get("params", {}))) for d in items])

    # rendering -----------------------------------------------------------------
    def blocks(self) -> List[Tuple[str, str]]:
        """(title, code) for each part of the replay, in order."""
        if not self.actions or self.actions[0].kind != "load":
            raise ValueError("The log is empty. Load data first.")
        out: List[Tuple[str, str]] = [("Imports", _IMPORTS)]
        for a in self.actions:
            out.append(_RENDER[a.kind](a.params))
        return out

    def to_script(self, path: PathLike) -> Path:
        """Write the replay as a plain Python script."""
        lines = [f'"""AraPrepLab session, exported by AraPrepLab {__version__}.',
                 "",
                 "Run it with the same data file to get the same results as in the app.",
                 '"""']
        for title, code in self.blocks():
            lines += ["", f"# {title}", code]
        path = Path(path)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def to_notebook(self, path: PathLike) -> Path:
        """Write the replay as a Jupyter notebook (one cell per action, not yet run)."""
        def md(text: str) -> Dict[str, Any]:
            """A markdown cell."""
            return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

        def code(text: str) -> Dict[str, Any]:
            """A code cell with no output."""
            return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                    "source": text.splitlines(keepends=True)}

        cells = [md(f"# AraPrepLab session\n\nExported by AraPrepLab {__version__}. Run the cells in order with "
                    "the same data file to get the same results as in the app.")]
        for title, body in self.blocks():
            cells += [md(f"## {title}"), code(body)]
        nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                           "language_info": {"name": "python"}}}
        path = Path(path)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
        return path


_IMPORTS = """from arapreplab.core import (ExperimentSettings, PreprocessConfig, audit_dataset, fit_topics,
                             run_experiment, set_global_seed, train_final)
from arapreplab.io import load_table, save_table, utf8_output

utf8_output()  # so Arabic prints safely on Windows, even when the output goes to a file
config = PreprocessConfig()  # raw text until a cleaning setup is chosen"""


def _load(p: Dict[str, Any]) -> Tuple[str, str]:
    t, lab = p["text_column"], p["label_column"]
    return ("Load the data and audit it", "\n".join([
        f"df = load_table({p['path']!r})",
        f"df = df.dropna(subset=[{t!r}, {lab!r}])",
    ] + ([f"df = df.drop_duplicates(subset=[{t!r}])  # repeated texts dropped in the app"]
         if p.get("drop_duplicates") else []) + [
        f"texts = df[{t!r}].astype(str).tolist()",
        f"labels = df[{lab!r}].astype(str).tolist()",
        "audit = audit_dataset(texts, labels)",
        "for name, value in audit.to_dict().items():",
        "    print(f'{name:28} {value}')",
    ]))


def _cleaning(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Choose the cleaning setup", "\n".join([
        f"config = PreprocessConfig.from_dict({p['config']!r})",
        "print(config.label())",
        "print(texts[0], '->', config.apply(texts[0]))",
    ]))


def _use_best(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Use the best setup from the experiment", "\n".join([
        "config = result.best.config",
        f"assert config == PreprocessConfig.from_dict({p['config']!r})",
        "print(config.label())",
    ]))


def _settings_lines(s: Dict[str, Any]) -> List[str]:
    lines = ["settings = ExperimentSettings("]
    for k, v in s.items():
        if isinstance(v, list):
            v = tuple(v)
        lines.append(f"    {k}={v!r},")
    return lines + [")"]


def _experiment(p: Dict[str, Any]) -> Tuple[str, str]:
    s = dict(p["settings"])
    return ("Run the experiment", "\n".join([
        f"set_global_seed({s.get('seed', 42)})",
        *_settings_lines(s),
        "result = run_experiment(texts, labels, settings)",
        "m = settings.metric",
        "for e in result.effects:",
        "    print(f'{e.factor:30} {e.level:6} {e.mean_diff:+.4f}  p_holm={e.p_holm:.4f}  {e.verdict}')",
        "f = result.full_vs_baseline",
        "if f:",
        "    print(f\"All steps vs raw: {f['mean_diff']:+.4f}, p = {f['p_value']:.3f}\")",
        "print('Best:', result.best.config.label(), f'{result.best.mean(m):.4f}')",
        "for w in result.warnings:",
        "    print('Warning:', w)",
    ]))


def _auto(p: Dict[str, Any]) -> Tuple[str, str]:
    s = dict(p["settings"])
    return ("Auto analysis (experiment, recommended setup, model check, final model, topics)", "\n".join([
        "from arapreplab.core import auto_analysis",
        f"set_global_seed({s.get('seed', 42)})",
        *_settings_lines(s),
        f"auto = auto_analysis(texts, labels, settings, n_topics={p.get('n_topics', 5)})",
        "print(auto.text())",
        "result, config, final = auto.result, auto.config, auto.model",
    ]))


def _topics(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Find topics", "\n".join([
        f"set_global_seed({p['seed']})",
        f"topics = fit_topics(texts, config, n_topics={p['n_topics']}, method={p['method']!r}, seed={p['seed']})",
        "for t in topics.topics:",
        "    print(f'Topic {t.index + 1} ({t.n_docs} texts):', ' '.join(t.words))",
    ]))


def _train(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Train the final model on all rows", "\n".join([
        f"set_global_seed({p['seed']})",
        f"final = train_final(texts, labels, config, model={p['model']!r}, features={p['features']!r}, "
        f"seed={p['seed']})",
    ]))


def _predict(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Predict new texts", "\n".join([
        f"new_texts = {list(p['texts'])!r}",
        "for text, label in zip(new_texts, final.predict(new_texts)):",
        "    print(label, '<-', text)",
    ]))


def _check(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Check the model on held-out folds", "\n".join([
        "from arapreplab.core import check_model",
        f"check = check_model(texts, labels, config, model={p['model']!r}, features={p['features']!r}, "
        f"seed={p['seed']})",
        "print(check.table())",
        "for text, true, pred in check.mistakes[:20]:",
        "    print(f'{true} predicted as {pred}:', text)",
    ]))


def _transformer(p: Dict[str, Any]) -> Tuple[str, str]:
    s = dict(p["settings"])
    return ("Compare with a BERT model", "\n".join([
        "from arapreplab.core.transformer import compare_with_transformer",
        f"set_global_seed({s.get('seed', 42)})",
        *_settings_lines(s),
        f"bert = compare_with_transformer(texts, labels, {p['model']!r}, PreprocessConfig.from_dict({p['config']!r}),",
        f"                                settings, max_length={p['max_length']}, local_files_only={p['offline']})",
        "t = bert.test",
        "print(bert.verdict, round(bert.mean('bert'), 4), 'vs TF-IDF', round(bert.mean('tfidf'), 4),",
        "      f\"p = {t['p_value']:.3f}\")",
    ]))


def _export_clean(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Save the cleaned data", "\n".join([
        "out = df.copy()",
        f"out[{p['text_column'] + '_clean'!r}] = config.transform(out[{p['text_column']!r}].astype(str))",
        f"save_table(out, {p['path']!r})",
    ]))


def _save_model(p: Dict[str, Any]) -> Tuple[str, str]:
    return ("Save the trained model", f"final.save({p['path']!r})")


_RENDER = {"load": _load, "cleaning": _cleaning, "auto": _auto, "use_best": _use_best, "experiment": _experiment,
           "topics": _topics, "train": _train, "predict": _predict, "check": _check, "transformer": _transformer, "export_clean": _export_clean,
           "save_model": _save_model}
