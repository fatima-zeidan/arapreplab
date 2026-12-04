"""Auto analysis: the whole workflow in one call, with a summary in plain words.

The steps are fixed, so the same data and seed always give the same answer:

1. audit the data and stop early if it cannot be analysed;
2. run the experiment;
3. recommend a cleaning setup with a rule (below), not by taking the top score;
4. check that setup on held-out folds, train it on all rows, and find topics;
5. write a short summary.

The rule for the recommendation: keep every step whose effect is clearly positive after Holm's correction,
and the stemmer with the largest clear gain, if any. If nothing is clearly helpful on its own, use all the
tested steps when the planned all-steps test is clearly positive, and raw text otherwise. The top-scoring
setup is not used, because it was picked after looking at every score and its gain is optimistic.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

from .audit import AuditReport, audit_dataset
from .experiment import ExperimentResult, ExperimentSettings, run_experiment
from .final_model import FinalModel, ModelCheck, check_model, train_final
from .labels import check_classes, label_array
from .normalize import STEP_ORDER, STEPS
from .pipeline import NEGATION_KEY, STOPWORDS_KEY, PreprocessConfig
from .stemming import STEMMER_LABELS
from .topics import TopicResult, fit_topics

ProgressFn = Callable[[int, int, str], None]
METRIC_NAMES = {"f1_macro": "macro-F1", "accuracy": "accuracy", "balanced_accuracy": "balanced accuracy"}
StopFn = Callable[[], bool]


def step_name(factor: str, level: str = "on") -> str:
    """Readable name of an experiment factor."""
    if factor == "stemmer":
        return STEMMER_LABELS.get(level, level)
    if factor in STEPS:
        return STEPS[factor].label_en
    return {STOPWORDS_KEY: "Remove stopwords", NEGATION_KEY: "Mark negation"}.get(factor, factor)


@dataclass
class AutoReport:
    audit: AuditReport
    result: ExperimentResult
    config: PreprocessConfig
    reason: str
    check: ModelCheck
    model: FinalModel
    topics: Optional[TopicResult]
    summary: List[str]
    runtime_s: float
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """The whole Auto analysis as a plain dict, for the JSON report."""
        return {"summary": self.summary, "recommended": self.config.to_dict(), "recommended_label": self.config.label(),
                "reason": self.reason, "check": self.check.to_dict(), "audit": self.audit.to_dict(),
                "topics": [{"words": t.words, "n_docs": t.n_docs} for t in self.topics.topics] if self.topics else [],
                "experiment": self.result.to_dict(), "runtime_s": self.runtime_s, "warnings": self.warnings}

    def text(self) -> str:
        """The summary as plain text, one point per line."""
        return "\n".join(self.summary)


def recommend(result: ExperimentResult) -> tuple:
    """Pick a cleaning setup from the experiment with the fixed rule described at the top of this file."""
    s = result.settings
    clear = [e for e in result.effects if e.verdict == "helps"]
    steps = [e.factor for e in clear if e.factor in STEP_ORDER]
    stemmers = [e for e in clear if e.factor == "stemmer"]
    stemmer = max(stemmers, key=lambda e: e.mean_diff).level if stemmers else "none"
    if clear:
        cfg = PreprocessConfig(steps=tuple(steps), stopwords=any(e.factor == STOPWORDS_KEY for e in clear),
                               negation=any(e.factor == NEGATION_KEY for e in clear), stemmer=stemmer)
        names = ", ".join(step_name(e.factor, e.level) for e in clear if e.factor != "stemmer" or e.level == stemmer)
        return cfg, f"these choices clearly help on their own: {names}"
    full = result.full_vs_baseline
    if full and full["p_value"] < s.alpha and full["mean_diff"] > 0:
        cfg = PreprocessConfig(steps=tuple(f for f in s.factors if f in STEP_ORDER),
                               stopwords=STOPWORDS_KEY in s.factors, negation=NEGATION_KEY in s.factors)
        return cfg, "no single step is clear on its own, but all the tested steps together clearly beat raw text"
    return PreprocessConfig(), "no step and no combination makes a clear difference, so the simplest setup is kept"


def _summary(audit: AuditReport, r: ExperimentResult, cfg: PreprocessConfig, reason: str, check: ModelCheck,
             topics: Optional[TopicResult]) -> List[str]:
    m = r.settings.metric
    mname = METRIC_NAMES.get(m, m)
    lines = [f"Data: {audit.n_rows} texts in {len(audit.class_counts)} classes "
             f"({', '.join(f'{k} {v}' for k, v in audit.class_counts.items())})."]
    if audit.warnings:
        lines.append("The audit flagged: " + " ".join(audit.warnings))
    helps = [step_name(e.factor, e.level) for e in r.effects if e.verdict == "helps"]
    hurts = [step_name(e.factor, e.level) for e in r.effects if e.verdict == "hurts"]
    lines.append(f"Tested {len(r.scores)} cleaning setups on {r.settings.n_splits * r.settings.n_repeats} "
                 "train/test rounds each.")
    lines.append(f"Clearly helps: {', '.join(helps)}." if helps else "No single step clearly helps.")
    if hurts:
        lines.append(f"Clearly hurts, so leave it out: {', '.join(hurts)}.")
    full = r.full_vs_baseline
    if full:
        verdict = "a clear difference" if full["p_value"] < r.settings.alpha else "not a clear difference"
        lines.append(f"All tested steps together against raw text: {full['mean_diff']:+.3f} {mname} "
                     f"(p = {full['p_value']:.3f}), {verdict}.")
    lines.append(f"Recommended cleaning: {cfg.label()}. Why: {reason}.")
    lines.append(f"With this setup, on texts the model had not seen: macro-F1 {check.scores['f1_macro']:.3f}, accuracy "
                 f"{check.scores['accuracy']:.3f}. Always guessing the largest class gives macro-F1 "
                 f"{r.dummy['f1_macro']:.3f}. It got {len(check.mistakes)} of {sum(map(sum, check.matrix))} texts "
                 "wrong.")
    worst = max(((check.classes[i], check.classes[j], v) for i, row in enumerate(check.matrix)
                 for j, v in enumerate(row) if i != j), key=lambda x: x[2], default=None)
    if worst and worst[2]:
        lines.append(f"The most common mistake: {worst[0]} labelled as {worst[1]} ({worst[2]} texts).")
    if topics:
        # one topic per line, so Arabic words are not mixed into an English sentence
        lines.append("Main topics, each shown by its most typical words:")
        lines += [f"{i}. {' '.join(tp.words[:5])}" for i, tp in enumerate(topics.topics, 1)]
    lines += [f"Note: {w}" for w in r.warnings]
    return lines


def auto_analysis(texts: Sequence[str], labels: Sequence[object], settings: Optional[ExperimentSettings] = None,
                  n_topics: int = 5, progress: Optional[ProgressFn] = None,
                  should_stop: Optional[StopFn] = None) -> AutoReport:
    """Run audit, experiment, recommendation, model check, final model and topics in one go.

    Args:
        texts, labels: the data.
        settings: experiment settings (defaults: every step, three stemmers, 5 folds x 5 repeats, seed 42).
        n_topics: number of topics to find; 0 skips topics.
        progress: optional callback ``(done, total, message)``; done and total are in percent.
        should_stop: optional callable; return True to cancel.
    """
    t0 = time.perf_counter()
    settings = settings or ExperimentSettings()
    texts = ["" if t is None else str(t) for t in texts]

    def report(pct: float, msg: str) -> None:
        """Pass overall progress, 0 to 100, to the caller."""
        if progress:
            progress(int(pct), 100, msg)

    report(0, "Checking the data")
    audit = audit_dataset(texts, labels)
    check_classes(label_array(labels), settings.n_splits)

    def exp_progress(done: int, total: int, msg: str) -> None:
        """Map the experiment's progress onto 2 to 90% of the whole run."""
        report(2 + 88 * done / max(total, 1), f"Experiment: {done}/{total} model fits")

    result = run_experiment(texts, labels, settings, exp_progress, should_stop)
    cfg, reason = recommend(result)
    report(91, "Checking the recommended setup on held-out folds")
    check = check_model(texts, labels, cfg, settings.model, settings.features, settings.seed, settings.n_splits)
    report(95, "Training the final model")
    model = train_final(texts, labels, cfg, settings.model, settings.features, settings.seed)
    topics = None
    warnings: List[str] = []
    if n_topics:
        report(97, "Finding topics")
        try:
            # very common words say nothing about themes, so topics also drop stopwords
            topic_cfg = PreprocessConfig(steps=cfg.steps, stopwords=True, stemmer=cfg.stemmer)
            topics = fit_topics(texts, topic_cfg, n_topics, "nmf", seed=settings.seed)
        except ValueError as exc:
            warnings.append(f"Topics skipped: {exc}")
    summary = _summary(audit, result, cfg, reason, check, topics) + [f"Note: {w}" for w in warnings]
    report(100, "Done")
    return AutoReport(audit, result, cfg, reason, check, model, topics, summary, time.perf_counter() - t0, warnings)
