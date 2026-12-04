# Time-on-task study

Materials for the small study reported in the paper, so it can be repeated.

## Design
- **Developers (2 people).** Fatima Zeidan (D1) did task A in AraPrepLab. Leen El Sakka (D2) did task B, the
  same analysis in Python, by typing and running the reference solution (`task_b_reference.py`). Both were timed.
  Typing a ready-made solution is faster than working one out, so the Python time is a lower bound and so is the
  saving we report.
- **Users (6 people).** People who read Arabic and did not take part in building the tool: four who don't code
  (U1 to U4) and two who have written some Python (U5, U6). Each did task A in AraPrepLab while we timed them. We
  answered questions about a word (for example "rows" or "JSON") when asked, and otherwise helped only when someone
  was stuck for about 2 minutes, counting each time. Names are not recorded, only an age range and a field of study
  or work.
- Seed 42, default settings, file `examples/data/arabic_twitter.csv`. U1 to U3 used version 0.1.0. Their sessions
  led to the wording changes in 0.1.1 ("texts" instead of "rows" in the Data tab, and a pointer to the summary on
  the Results tab); the analysis itself is the same in both versions.
- After the task, each user answered the ten statements of the System Usability Scale (Brooke, 1996), from 1
  (strongly disagree) to 5 (strongly agree).

## Task A (AraPrepLab)
A research group collected 1,995 Arabic tweets labelled positive or negative. Use AraPrepLab to answer:

1. How many tweets are in the file, and how many of them are negative?
2. Run the experiment with the default settings. Which cleaning choice improves the score the most? Is it
   marked as a clear effect (green)?
3. Look at the planned test of all steps against raw text. Does using all the steps make a clear difference?
4. Use the best configuration, train the final model, and predict these two sentences:
   الخدمة كانت ممتازة والاكل طيب / هاد القرار ظالم ومرفوض
5. Save the JSON report to the Desktop.

Answer key (checked with seed 42 and version 0.1.1, the version the users had): 1,995 and 995; root stemming (ISRI), green; no clear difference (p about
0.73); positive, then negative; a saved report. Success means at least 4 of the 5 answers are right.

## Task B (Python)
Pandas, scikit-learn and NLTK are allowed, and so are documentation and the internet. AraPrepLab, our own code
and tools that write the code for you are not. Same data and questions:

1. Count the tweets and the negative ones.
2. Compare raw text, removing diacritics, unifying alef forms and ISRI root stemming. Use TF-IDF, a linear SVM,
   5-fold cross-validation and macro-F1. Which choice helps the most?
3. Is the gain from all the steps together bigger than chance? Explain how you decided.
4. Train the best model on all the data and predict the two sentences.
5. Save the results to a file.

Count the lines of code at the end, without blank lines and comments.

Answer key for task B: 1,995 and 995; ISRI root stemming helps the most; the three steps together against raw
text make a clear difference (corrected t-test, p about 0.008); positive, then negative; a saved file. Question 3
differs from task A on purpose: here "all steps" means the three steps of question 2, while the planned test in
the app uses every tested step without stemming.

### How task B was done
`task_b_reference.py` is a plain solution (55 lines of code). Leen typed it by hand into a new Jupyter notebook,
ran it, and fixed her typing mistakes until it worked, timed from the empty notebook to the last output. It took
24.95 minutes. We report it as exactly that: the time to type and run a ready-made solution. It is a lower bound,
since writing it from scratch also means knowing which methods to use (cross-validation, the corrected t-test).
Her row in `results.csv` says "typed reference solution" in the comment column.

## Recording and scoring
Type one row per person per tool into `results.csv`:

| Column | Example |
|---|---|
| person | D1, D2, U1, U2 |
| role | developer or user |
| codes | yes or no |
| tool | arapreplab or python |
| minutes | 6.5 |
| correct | 0 to 5 |
| clicks | AraPrepLab rows only, optional |
| lines | Python rows only, optional |
| help | how many times we helped |
| comment | anything worth quoting |
| age | age range: under 20, 20-29, 30-39, ... |
| background | field of study or work, a few words |
| sus1 to sus10 | the ten SUS answers, 1 to 5, users only |

Then run:

```bash
python paper/usability/score_study.py
```

It prints the medians, ranges and the mean SUS score for the paper and saves `usability.png`.
