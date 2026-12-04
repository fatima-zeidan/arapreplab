# Checking that everything works

There are three levels of checks. Run them in this order on a fresh install.

## 1. Unit tests (1 minute)

```bash
pip install -e ".[dev]"
pytest --cov=arapreplab.core --cov=arapreplab.io
```

These test the core and io code without opening a window. Coverage should stay above 90%.

## 2. The app check (3 to 10 minutes)

```bash
python tools/check_app.py --quick     # about 3 minutes
python tools/check_app.py             # about 10 minutes, adds a full 5 x 5 run on the UCI tweets
```

This opens the real window and presses the buttons by itself. Don't touch the mouse while it runs. File dialogs
and message boxes are answered by the script, so nothing waits for you. Each line says PASS or FAIL, and the same
list is saved to `check_app_report.txt`.

| Check | What it does |
|---|---|
| window | all 7 tabs, Back and Next, How it works, light and dark mode, all four text sizes |
| wrong order | presses all 15 action buttons before any data is loaded; each must explain what to do first |
| seed box | a word, a negative number, a decimal or a number too big falls back to 42 with a warning |
| datasets | loads the sample data and the three datasets, and checks the guessed columns |
| repeated texts | ticks Drop repeated texts on OCLAR: fewer texts, no exact duplicates left, the choice recorded for the replay script; unticks it again; checks the dialect count in the audit |
| odd files | Excel, TSV and Windows Arabic (cp1256) files; an empty file, a missing file, a file with one class, and the same column picked twice all give a clear message |
| cleaning | each of the 12 steps on its own with Preview, the three stemmers, stopwords, negation, All and None, Use this configuration |
| presets | Quick check, Standard and Thorough set the right folds and repeats |
| models | every model with every feature type (9 runs; skipped with `--quick`) |
| metrics and designs | the three metrics, a factorial design, and the messages for a design that is too big or for nothing ticked |
| cancel | starts a run and cancels it |
| full run | the default experiment, the In short panel, Use best configuration |
| topics | NMF and LDA with 2, 5 and 10 topics |
| predict | Train final model, an empty Predict, two sentences, Check the model |
| exports | all seven exports; then runs the exported session script and checks that it gives the same best score as the app |
| sessions | save and open a session, a file that is not a session, a session whose data file has moved |
| switching files | after a run, a model and topics, opening another file must clear all three |
| Auto analysis | one click: checks that every tab is filled in, and that the summary and report can be saved |
| switching files while jobs run | starts the experiment, training, topics and the model check, opens another file, and checks that none of the four results is kept |
| one long job at a time | Auto analysis must refuse to start while an experiment runs |
| BERT check | runs the comparison with a tiny test model, and checks the message for a missing model |

To test the BERT check with a real model, download it first, then run the check:

```bash
pip install -e ".[bert]"
python tools/download_model.py
python tools/check_app.py --quick --bert-model camelbert_mix
```

`download_model.py` fetches CAMeLBERT-Mix (about 440 MB) and keeps trying if the connection is slow or drops,
continuing from where it stopped. After that the model loads from your computer and works offline.

## 3. By hand (10 minutes)

Some things a script can't judge. Open the app with `python -m arapreplab` and check:

- [ ] Arabic text shows with its letters joined, right to left, in the preview, the audit, the cleaning preview,
      the topics list and the prediction box (on Windows).
- [ ] Rest the mouse on a cleaning step, an experiment setting and an export button: a yellow note appears.
- [ ] The bottom bar ticks off steps as you go, and its advice changes with the tab.
- [ ] Dark mode is readable on every tab.
- [ ] Make the window smaller and larger: nothing is cut off, and the charts redraw.
- [ ] Open file… shows the normal Windows file dialog and filters CSV and Excel files.
- [ ] While an experiment runs, you can switch tabs and the window doesn't freeze.
- [ ] The stand-alone app from `python packaging/build_exe.py` starts on a computer without Python, and Load
      sample data works in it.
