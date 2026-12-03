# Changelog

## [0.1.0] - 2026-12-03

First release.

### Core library (`arapreplab.core`, no GUI imports)
- 12 Arabic normalization steps, two of them for dialects (the b- verb prefix and the عال contraction;
  Levantine, Egyptian, Gulf and Maghrebi function words). Hashtags are split into words instead of dropped.
- An MSA stopword list that keeps negations.
- light10 and ISRI stemmers. Both skip negation words, so مافي and مفيش stay whole.
- Negation marking: the two words after an MSA or dialect negation get a NEG_ tag.
- Experiment engine: screening and factorial designs on repeated stratified k-fold CV, the effect of each step
  from pairs of setups that differ only in that step, the Nadeau-Bengio corrected t-test with Holm correction,
  and one planned test of all steps against raw text.
- Data audit: duplicates, duplicates with conflicting labels, class imbalance, Arabizi, empty rows, classes too
  small for the folds.
- NMF and LDA topics, final model training, a model check (held-out predictions, confusion matrix, mistakes by
  type), prediction, and joblib save and load.
- Auto analysis: audit, experiment, a rule-based recommendation, model check, final model and topics in one
  call, with a plain-language summary.
- Optional BERT check: frozen CAMeLBERT, AraBERT or MARBERT vectors with logistic regression, compared with
  the TF-IDF setup on the same folds (`pip install "arapreplab[bert]"`).

### Files and reports (`arapreplab.io`)
- CSV, TSV and Excel loading (UTF-8 with or without BOM, UTF-16, cp1256), with the separator retried when
  detection fails.
- JSON reports, saved sessions, an environment capsule, and export of every action as a Python script or a
  Jupyter notebook.

### Desktop app (`arapreplab.gui`)
- CustomTkinter app with seven tabs, background threads, embedded Matplotlib charts and right-to-left Arabic.
- Tooltips, a How it works window, Quick/Standard/Thorough presets, text size and dark mode.

### Examples
- Three public datasets with preparation scripts, case studies and a script that reproduces the paper.
