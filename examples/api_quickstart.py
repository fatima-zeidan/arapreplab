"""Use AraPrepLab from Python without the GUI."""
from importlib import resources

from arapreplab.core import ExperimentSettings, PreprocessConfig, audit_dataset, fit_topics, run_experiment, train_final
from arapreplab.io import load_table, utf8_output

utf8_output()

with resources.as_file(resources.files("arapreplab").joinpath("data/sample_reviews.csv")) as path:
    df = load_table(path)
texts, labels = df["review"].tolist(), df["sentiment"].tolist()

print(audit_dataset(texts, labels).warnings)

settings = ExperimentSettings(factors=("normalize_alef", "remove_diacritics", "reduce_repeats", "remove_stopwords"),
                              stemmers=("none", "light"), n_splits=5, n_repeats=2, seed=42)
result = run_experiment(texts, labels, settings)
for e in result.effects:
    print(f"{e.factor:20s} {e.level:6s} {e.mean_diff:+.4f}  p_holm={e.p_holm:.3f}  {e.verdict}")
print("Best:", result.best.config.label())

model = train_final(texts, labels, result.best.config)
print(model.predict(["الأكل كتير طيب", "الخدمة بطيئة والأسعار غالية"]))

topics = fit_topics(texts, PreprocessConfig(steps=("normalize_alef",), stopwords=True), n_topics=4)
for t in topics.topics:
    print(t.index, t.words[:6])
