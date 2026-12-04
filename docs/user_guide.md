# AraPrepLab user guide

## Finding your way
- The tabs go in order, from 1 Data to 7 BERT check. The bar at the bottom ticks off each step as you finish it,
  says what to do next on the tab you are on, and has *Back* and *Next* buttons.
- Rest the mouse on any setting, step or button to see a short note on what it does.
- *How it works* (top left) shows the whole workflow in seven steps.
- *Text size* (top right) makes everything bigger or smaller, and *Light* / *Dark* changes the colours.

## Auto analysis
Load your file in tab 1, then press **⚡ Auto analysis** in the top bar and *Start*. It:
1. checks the data, and stops with a clear message if a class is too small;
2. runs the experiment with the settings in tab 3 (Standard by default);
3. recommends a cleaning setup with a fixed rule: every step that clearly helps on its own, plus the stemmer
   with the largest clear gain. If nothing helps on its own, it takes all the tested steps when they clearly
   beat raw text together, and raw text otherwise. It does not just take the top score, because that score was
   picked from many setups and is a little optimistic;
4. tests that setup on texts the model has not seen (confusion matrix and mistakes);
5. trains the final model and finds five topics;
6. writes a short summary in plain words.

The summary can be saved as text or as a full JSON report. Every tab is filled in, so you can open the results,
try the model on new sentences in tab 6, or export the session as a script. The same data and seed always give
the same recommendation.

## 1. Data
- *Open file…* reads CSV, TSV, TXT and Excel files. Commas, tabs and semicolons are all detected, and so are
  UTF-8 (with or without the BOM Excel adds), UTF-16 ("Unicode text") and older Windows Arabic files (cp1256).
  Column names can be in Arabic or English. In an Excel file, the first sheet is read.
- Labels can be words or numbers. Labels that differ only in spaces or capital letters ("positive",
  " Positive ") are merged into one class, and the audit lists what was merged.
- Opening another file, or choosing other columns, clears the results, topics and model from the old data, so
  nothing from one file can be used on another by mistake.
- Every class needs at least as many texts as there are folds (5 by default). If one is smaller, the audit
  names it; remove or merge it, or choose fewer folds.
- Bigger files take longer: the default experiment trains 2,250 models. On a laptop, 2,000 tweets take about
  2 minutes, so 20,000 take about 20. Use *Quick check* first on big files.
- AraPrepLab guesses which column holds the text and which holds the labels. Check both, then click
  *Use columns & audit*.
- Read the audit before going further:
  - If 85% of your rows are "positive", a model that always says "positive" is already 85% accurate. That is why
    the tool reports macro-F1 by default.
  - Repeated texts and texts with two different labels are counted too, because they can make scores look better
    or worse than they really are. Tick *Drop repeated texts* to keep only the first copy of each text; the
    choice is saved in the session and in the exported script.
  - The audit also counts the texts that contain common dialect words (شو، اللي، ده، عشان …) and lists the most
    frequent ones. It is a rough sign of how much dialect is in the data, not a dialect classifier: on the
    ArSarcasm tweets it finds such words in 27% of the dialect tweets and in 2% of the MSA ones.

## 2. Cleaning
| Step | Example |
|---|---|
| Remove URLs, mentions, HTML | `@user شوفوا https://x.com` → `شوفوا`; hashtags keep their words: `#تجربة_حلوة` → `تجربة حلوة` |
| Remove diacritics | مُمْتَاز → ممتاز |
| Remove tatweel | جمـــيل → جميل |
| Unify alef forms | أحمد → احمد |
| Alef maqsura to ya | على → علي |
| Ta marbuta to ha | مدرسة → مدرسه |
| Unify hamza carriers | مسؤول → مسوول |
| Shorten repeated letters | جمييييل → جميل |
| Remove punctuation | رائع!!! → رائع |
| Remove digits | ٥ نجوم → نجوم |
| Dialect: b- verb prefix, 3al- contraction | بيحكي عالبحر → يحكي البحر |
| Dialect: drop function words | شو هيك الأكل → الأكل |
| Remove stopwords (MSA) | في, من, على …, also with و joined (وفي, وهذه) |
| Light stemming (light10) | والمعلمون → معلم |
| Root stemming (ISRI) | المكتبة → كتب |
| Mark negation | مش طيب → مش NEG_طيب |

- Negations (ما، مش، مو، مب، مافي، مفيش، لا، لم، لن، ليس) are never removed by any step, and the stemmers leave them
  as they are.
- *Mark negation* runs last, after stemming. It tags the two words after a negation, so the model can tell
  "طيب" (good) from "مش طيب" (not good).
- A model only knows the words it was trained on. If you will label Lebanese reviews, train on Lebanese reviews,
  not on tweets in another dialect.
- *Preview* shows the first texts before and after, and how much smaller the vocabulary gets.
- *Use this configuration* sets the cleaning used for topics and for the final model.

## 3. Experiment
- **How thorough?** sets the folds and repeats for you: *Quick check* (5 × 2) for a first look, *Standard*
  (5 × 5, the default), or *Thorough* (10 × 5). You can still change them under *Advanced*.
- **Screening** (the default) tests raw text, each step on its own, all steps together, and all steps minus one,
  for every stemmer you tick. The number of runs grows slowly as you add steps.
- **Factorial** tests every combination. Keep it to five or six steps.
- **Repeats:** keep at least 5 folds × 2 repeats. The default of 5 × 5 gives steadier answers. The line above the
  Run button tells you how many models will be trained.
- The run happens in the background, so you can watch the progress bar or cancel.

## 4. Results
- The *In short* panel at the top says in plain words which steps clearly help, which clearly hurt, and how many
  make no clear difference.
- Then comes the planned test: all ticked steps against raw text. Its p-value is a fair one.
- The best setup is shown next. It was chosen after looking at every result, so its gap over raw text is a bit
  optimistic. Treat it as a suggestion.
- The chart shows how much each step changes the score when it is switched on, with a 95% confidence interval:
  - green: helps, and the evidence holds after Holm's correction;
  - red: hurts;
  - grey: no clear effect either way.
- *Use best configuration* copies the best setup into tab 2.

## 5. Topics
Finds the main themes with NMF or LDA, using the current cleaning. It lists the top words and how many texts fall
under each topic. Stopwords, dialect function words and negations are always left out of topics, because they say
nothing about what a text is about. With a stemmer, the model works on stems and roots, and each one is shown as
the original word it most often comes from (مطعم rather than طعم).

## 6. Predict and export
- *Train final model*, type sentences (one per line), then *Predict*.
- *Check the model* predicts every text with a model trained on the other folds, so it never sees the text it is
  labelling. A window shows the confusion matrix and the texts it got wrong, grouped by mistake type. Reading the
  mistakes often tells you more than the score: wrong labels in the data, sarcasm, or topics that the model
  confuses with sentiment.
- **Exports:**
  - JSON report: settings, audit, every score, every effect, the list of actions you took, and your environment;
  - session as a Python script or a Jupyter notebook: every step you took since loading the data (cleaning,
    experiment, best setup, topics, training, predictions, saved files), written as code that gives the same
    results without the app. Send it with your data to anyone who wants to check your work;
  - capsule: package versions and `pip freeze`;
  - cleaned dataset;
  - trained model.

## 7. BERT check (optional)
- Compares your current cleaning setup (TF-IDF, from tab 2 or *Use best configuration*) with a pretrained Arabic
  BERT model, on the same folds and with the same test as tab 4. Folds, repeats, metric and seed come from tab 3.
- Needs `pip install "arapreplab[bert]"`. The first run downloads the model (about 500 MB). After that it works
  offline; tick *Offline only* when there is no internet. On a slow connection, run
  `python tools/download_model.py` first: it keeps trying and continues from where it stopped.
- Models:
  - *CAMeLBERT-Mix*: MSA, dialects and classical Arabic; a good default;
  - *AraBERT v0.2*: mostly MSA, for news, formal reviews and similar text;
  - *MARBERTv2*: trained on Arabic tweets;
  - *Local folder*: any BERT-style model already on your computer.
- BERT gets the text with only links and mentions removed, because these models were trained on normal Arabic
  text. Each text becomes one vector, and a logistic regression is trained on the vectors in each fold.
- Turning 2,000 tweets into BERT vectors took 35 seconds on two CPU cores in our tests, so expect about a minute
  on a laptop for a dataset that size, plus the download the first time. Choose 64 tokens to make it faster.

## Sessions and reproducibility
- *Save session* (top right) stores the data file, the columns, the cleaning, the experiment settings and the seed.
  *Open session* puts all of it back.
- The seed controls the folds, the models and the topic models. The same seed, data and package versions give the
  same numbers.
