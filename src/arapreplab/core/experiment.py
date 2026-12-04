"""The preprocessing experiment.

Every configuration is trained and scored on the same repeated stratified
k-fold splits. The effect of one choice, such as "normalize alef", is then
measured from pairs of configurations that differ only in that choice. Each
effect gets a corrected resampled t-test and a Holm-adjusted p-value, which
tells the user which steps help on their data and which differences are noise.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .labels import check_classes, label_array
from .models import build_pipeline
from .normalize import STEP_ORDER
from .pipeline import NEGATION_KEY, STOPWORDS_KEY, PreprocessConfig
from .stats import corrected_resampled_ttest, holm_correction

METRICS = ("f1_macro", "accuracy", "balanced_accuracy")
ProgressFn = Callable[[int, int, str], None]
StopFn = Callable[[], bool]


class ExperimentCancelled(RuntimeError):
    """Raised when the user cancels a running experiment."""


@dataclass
class ExperimentSettings:
    """What to test and how.

    Attributes:
        factors: binary choices to test (normalization step keys and/or
            ``"remove_stopwords"``).
        stemmers: stemmer levels to test (``"none"`` is the reference level).
        design: ``"screening"`` (baseline, one-on, all-on, leave-one-out;
            grows linearly) or ``"factorial"`` (every combination).
        model, features: see :mod:`arapreplab.core.models`.
        n_splits, n_repeats: repeated stratified k-fold CV.
        seed: global random seed (splits and models).
        metric: primary metric used for effects and ranking.
        alpha: significance level after Holm correction.
        max_configs: safety limit for the factorial design.
    """

    factors: Tuple[str, ...] = tuple(STEP_ORDER) + (STOPWORDS_KEY, NEGATION_KEY)
    stemmers: Tuple[str, ...] = ("none", "light", "isri")
    design: str = "screening"
    model: str = "svm"
    features: str = "word_1_2"
    n_splits: int = 5
    n_repeats: int = 5
    seed: int = 42
    metric: str = "f1_macro"
    alpha: float = 0.05
    max_configs: int = 400

    def __post_init__(self) -> None:
        valid = set(STEP_ORDER) | {STOPWORDS_KEY, NEGATION_KEY}
        bad = set(self.factors) - valid
        if bad:
            raise ValueError(f"Unknown factors: {sorted(bad)}")
        if self.design not in ("screening", "factorial"):
            raise ValueError("design must be 'screening' or 'factorial'")
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}")
        if "none" not in self.stemmers:
            self.stemmers = ("none",) + tuple(self.stemmers)
        self.factors = tuple(dict.fromkeys(self.factors))
        self.stemmers = tuple(dict.fromkeys(self.stemmers))

    def to_dict(self) -> Dict[str, object]:
        """The settings as a plain dict, for reports and sessions."""
        d = asdict(self)
        d["factors"] = list(self.factors)
        d["stemmers"] = list(self.stemmers)
        return d


@dataclass
class ConfigScore:
    config: PreprocessConfig
    fold_scores: Dict[str, List[float]]

    def mean(self, metric: str) -> float:
        """Mean score over all folds."""
        return float(np.mean(self.fold_scores[metric]))

    def std(self, metric: str) -> float:
        """Standard deviation of the score over folds."""
        return float(np.std(self.fold_scores[metric], ddof=1))

    def to_dict(self) -> Dict[str, object]:
        """One setup's fold scores as a plain dict."""
        return {
            "config": self.config.to_dict(),
            "label": self.config.label(),
            "mean": {m: self.mean(m) for m in self.fold_scores},
            "std": {m: self.std(m) for m in self.fold_scores},
            "fold_scores": self.fold_scores,
        }


@dataclass
class Effect:
    factor: str
    level: str
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    p_holm: float
    n_pairs: int
    verdict: str = ""

    def to_dict(self) -> Dict[str, object]:
        """One effect as a plain dict."""
        return asdict(self)


@dataclass
class ExperimentResult:
    settings: ExperimentSettings
    scores: List[ConfigScore]
    effects: List[Effect]
    best: ConfigScore
    baseline: ConfigScore
    best_vs_baseline: Dict[str, float]
    full_vs_baseline: Optional[Dict[str, float]]
    dummy: Dict[str, float]
    n_docs: int
    class_counts: Dict[str, int]
    runtime_s: float
    warnings: List[str] = field(default_factory=list)

    def ranked(self, metric: Optional[str] = None) -> List[ConfigScore]:
        """Configurations sorted from best to worst on the given metric."""
        m = metric or self.settings.metric
        return sorted(self.scores, key=lambda s: s.mean(m), reverse=True)

    def to_dict(self) -> Dict[str, object]:
        """The whole experiment as a plain dict, for the JSON report."""
        m = self.settings.metric
        return {
            "settings": self.settings.to_dict(),
            "n_docs": self.n_docs,
            "class_counts": self.class_counts,
            "runtime_s": self.runtime_s,
            "dummy_baseline": self.dummy,
            "best": self.best.to_dict(),
            "raw_baseline": self.baseline.to_dict(),
            "best_vs_baseline": self.best_vs_baseline,
            "full_vs_baseline": self.full_vs_baseline,
            "effects": [e.to_dict() for e in self.effects],
            "ranking": [s.to_dict() for s in self.ranked(m)],
            "warnings": self.warnings,
        }


def generate_configs(settings: ExperimentSettings) -> List[PreprocessConfig]:
    """Configurations evaluated for the chosen design (deduplicated, ordered)."""
    factors = list(settings.factors)
    subsets: List[Tuple[str, ...]]
    if settings.design == "factorial":
        n = (2 ** len(factors)) * len(settings.stemmers)
        if n > settings.max_configs:
            raise ValueError(
                f"Factorial design needs {n} configurations (limit {settings.max_configs}). "
                "Select fewer steps or use the screening design."
            )
        subsets = [tuple(c) for r in range(len(factors) + 1) for c in itertools.combinations(factors, r)]
    else:
        full = tuple(factors)
        subsets = [()] + [(f,) for f in factors] + [full] + [tuple(x for x in full if x != f) for f in factors]
    configs: List[PreprocessConfig] = []
    seen = set()
    for stemmer in settings.stemmers:
        for sub in subsets:
            cfg = PreprocessConfig(
                steps=tuple(x for x in sub if x not in (STOPWORDS_KEY, NEGATION_KEY)),
                stopwords=STOPWORDS_KEY in sub,
                negation=NEGATION_KEY in sub,
                stemmer=stemmer,
            )
            if cfg not in seen:
                seen.add(cfg)
                configs.append(cfg)
    return configs


def _scores(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def run_experiment(
    texts: Sequence[str],
    labels: Sequence[object],
    settings: Optional[ExperimentSettings] = None,
    progress: Optional[ProgressFn] = None,
    should_stop: Optional[StopFn] = None,
) -> ExperimentResult:
    """Run the full preprocessing experiment.

    Args:
        texts: raw documents.
        labels: class labels (two or more classes).
        settings: what to test (defaults to all steps, screening design).
        progress: optional callback ``(done, total, message)`` for GUIs.
        should_stop: optional callable; return True to cancel.
    """
    settings = settings or ExperimentSettings()
    t0 = time.perf_counter()
    texts = ["" if t is None else str(t) for t in texts]
    y = label_array(labels)
    if len(texts) != len(y):
        raise ValueError("texts and labels must have the same length")
    check_classes(y, settings.n_splits)
    classes, counts = np.unique(y, return_counts=True)

    configs = generate_configs(settings)
    cv = RepeatedStratifiedKFold(n_splits=settings.n_splits, n_repeats=settings.n_repeats,
                                 random_state=settings.seed)
    splits = list(cv.split(np.zeros(len(y)), y))
    total = len(configs) * len(splits)
    done = 0
    warnings: List[str] = []

    # reference: majority-class predictor on the same folds
    dummy_folds: Dict[str, List[float]] = {m: [] for m in METRICS}
    for tr, te in splits:
        clf = DummyClassifier(strategy="most_frequent").fit(np.zeros((len(tr), 1)), y[tr])
        for m, v in _scores(y[te], clf.predict(np.zeros((len(te), 1)))).items():
            dummy_folds[m].append(v)
    dummy = {m: float(np.mean(v)) for m, v in dummy_folds.items()}

    results: List[ConfigScore] = []
    text_arr = np.asarray(texts, dtype=object)
    for cfg in configs:
        if should_stop and should_stop():
            raise ExperimentCancelled("Experiment cancelled by user")
        Xp = np.asarray(cfg.transform(text_arr), dtype=object)
        if all(not t for t in Xp):
            warnings.append(f"Configuration '{cfg.label()}' produced only empty texts; skipped.")
            done += len(splits)
            continue
        folds: Dict[str, List[float]] = {m: [] for m in METRICS}
        for tr, te in splits:
            if should_stop and should_stop():
                raise ExperimentCancelled("Experiment cancelled by user")
            pipe = build_pipeline(settings.model, settings.features, settings.seed)
            pipe.fit(Xp[tr], y[tr])
            for m, v in _scores(y[te], pipe.predict(Xp[te])).items():
                folds[m].append(v)
            done += 1
            if progress:
                progress(done, total, cfg.label())
        results.append(ConfigScore(cfg, folds))

    if not results:
        raise ValueError("Every configuration produced empty texts.")

    n_test = int(np.mean([len(te) for _, te in splits]))
    n_train = int(np.mean([len(tr) for tr, _ in splits]))
    effects = estimate_effects(results, settings, n_train, n_test)

    metric = settings.metric
    best = max(results, key=lambda s: s.mean(metric))
    raw = PreprocessConfig()
    baseline = next((s for s in results if s.config == raw), results[0])
    def compare(a: ConfigScore, b: ConfigScore) -> Dict[str, float]:
        """Corrected t-test of a minus b over the shared folds."""
        diffs = np.asarray(a.fold_scores[metric]) - np.asarray(b.fold_scores[metric])
        tt = corrected_resampled_ttest(diffs, n_train, n_test, settings.alpha)
        return {"mean_diff": tt.mean_diff, "ci_low": tt.ci_low, "ci_high": tt.ci_high, "p_value": tt.p_value}

    # The best configuration is picked after looking at every score, so this
    # gap is optimistic. It is reported for information, not as a test.
    best_vs_baseline = dict(compare(best, baseline), selected_from=len(results))

    # A comparison fixed before the run: every tested step on, no stemming,
    # against raw text. This one is a fair test.
    full = PreprocessConfig(steps=tuple(f for f in settings.factors if f not in (STOPWORDS_KEY, NEGATION_KEY)),
                            stopwords=STOPWORDS_KEY in settings.factors,
                            negation=NEGATION_KEY in settings.factors, stemmer="none")
    full_score = next((s for s in results if s.config == full), None)
    full_vs_baseline = dict(compare(full_score, baseline), label=full.label()) if full_score else None

    n_rounds = settings.n_splits * settings.n_repeats
    if n_rounds < 10:
        warnings.append(f"Only {n_rounds} train/test rounds. Effects this small need at least 10 rounds "
                        "(for example 5 folds x 2 repeats) before they can be trusted.")

    if best.mean(metric) >= 0.999:
        warnings.append("Near-perfect score: check for duplicate texts or label leakage (see the data audit).")
    if metric == "accuracy" and dummy["accuracy"] > 0.8:
        warnings.append("Classes are imbalanced: accuracy is misleading, prefer macro-F1.")

    return ExperimentResult(
        settings=settings,
        scores=results,
        effects=effects,
        best=best,
        baseline=baseline,
        best_vs_baseline=best_vs_baseline,
        full_vs_baseline=full_vs_baseline,
        dummy=dummy,
        n_docs=len(texts),
        class_counts={str(c): int(n) for c, n in zip(classes, counts)},
        runtime_s=time.perf_counter() - t0,
        warnings=warnings,
    )


def _without(factors: Dict[str, object], name: str) -> Tuple:
    return tuple(sorted((k, v) for k, v in factors.items() if k != name))


def estimate_effects(results: List[ConfigScore], settings: ExperimentSettings,
                     n_train: int, n_test: int) -> List[Effect]:
    """Effect of each choice, from matched configuration pairs that differ only in it."""
    metric = settings.metric
    by_factors = [(r.config.factors(), np.asarray(r.fold_scores[metric])) for r in results]
    raw_effects: List[Tuple[str, str, np.ndarray]] = []

    def collect(name: str, on_level: object, off_level: object) -> Optional[np.ndarray]:
        """Per-fold score differences for every pair that differs only in this factor."""
        off = {_without(f, name): s for f, s in by_factors if f[name] == off_level}
        diffs = [s - off[_without(f, name)] for f, s in by_factors
                 if f[name] == on_level and _without(f, name) in off]
        return np.vstack(diffs) if diffs else None

    for name in settings.factors:
        d = collect(name, True, False)
        if d is not None:
            raw_effects.append((name, "on", d))
    for level in settings.stemmers:
        if level == "none":
            continue
        d = collect("stemmer", level, "none")
        if d is not None:
            raw_effects.append(("stemmer", level, d))

    tests = [(n, lvl, d.shape[0], corrected_resampled_ttest(d.mean(axis=0), n_train, n_test, settings.alpha))
             for n, lvl, d in raw_effects]
    adj = holm_correction([t.p_value for *_, t in tests])
    effects: List[Effect] = []
    for (name, level, n_pairs, t), p_adj in zip(tests, adj):
        if p_adj < settings.alpha and t.mean_diff > 0:
            verdict = "helps"
        elif p_adj < settings.alpha and t.mean_diff < 0:
            verdict = "hurts"
        else:
            verdict = "no clear effect"
        effects.append(Effect(name, level, t.mean_diff, t.ci_low, t.ci_high, t.p_value, p_adj, n_pairs, verdict))
    effects.sort(key=lambda e: e.mean_diff, reverse=True)
    return effects
