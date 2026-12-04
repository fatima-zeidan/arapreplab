"""Tooltip and guide texts, kept in one place so they are easy to edit."""
from __future__ import annotations

STEP_TIPS = {
    "remove_noise": "Removes links, e-mail addresses, @mentions and HTML tags. Hashtags keep their words: "
                    "#تجربة_حلوة becomes تجربة حلوة.",
    "remove_diacritics": "Removes tashkeel (fatha, damma, kasra, shadda, sukun, tanween), so مُمْتَاز and ممتاز "
                         "count as one word.",
    "remove_tatweel": "Removes the stretching character ـ that people add for style, as in جمـــيل.",
    "normalize_alef": "Writes أ إ آ as ا. People often type these forms differently for the same word.",
    "normalize_ya": "Writes ى as ي. Many people type على and علي the same way.",
    "normalize_ta_marbuta": "Writes ة as ه, since both are common at the end of the same words online.",
    "normalize_hamza": "Writes ؤ as و and ئ as ي (مسؤول → مسوول), a common simplification in informal "
                       "writing.",
    "reduce_repeats": "Shortens letters repeated three times or more: جمييييل becomes جميل.",
    "remove_punctuation": "Removes Arabic and Latin punctuation and symbols.",
    "remove_digits": "Removes Arabic and Western digits.",
    "normalize_dialect_clitics": "Removes the dialect b- before present-tense verbs (بيحكي → يحكي) and opens "
                                 "عال into على ال (عالبحر → البحر). Nouns such as بيروت، بارد، بنات are left "
                                 "alone.",
    "remove_dialect_function_words": "Drops very common dialect words such as شو، هاد، اللي، عشان، ديال from "
                                     "Levantine, Egyptian, Gulf and Maghrebi Arabic. Negations are kept.",
}

EXTRA_TIPS = {
    "stopwords": "Drops very common MSA words such as في، من، على, also with و joined to them (وفي، وهذه). "
                 "Negations like لا، لم and ولا are kept, because they change the meaning.",
    "negation": "Adds NEG_ to the two words after a negation (مش، ما، لا، لم ...), so مش طيب and طيب become "
                "different features. Runs after stemming.",
    "stemmer": "Light stemming cuts common prefixes and suffixes (والمعلمون → معلم). Root stemming (ISRI) goes "
               "further, down to the root (المكتبة → كتب).",
}

EXPERIMENT_TIPS = {
    "Design": "Screening tests raw text, each step alone, all steps, and all steps minus one. It is fast and "
              "usually enough. Factorial tests every combination; use it only with 5 or 6 steps.",
    "Model": "The classifier trained on each setup. Linear SVM is a strong default for text.",
    "Features": "Word features count words and word pairs. Character features count short pieces of words, "
                "which already copes with spelling variation.",
    "Metric": "Macro-F1 treats every class equally, so it is the safest choice when classes are not balanced.",
    "Folds": "The data is split into this many parts; each part is used once for testing.",
    "Repeats": "How many times the folds are reshuffled. More repeats give steadier results but take longer. "
               "Use at least 5 folds x 2 repeats.",
}

EXPORT_TIPS = {
    "json": "Everything about the run in one file: settings, audit, every score and effect, the steps you took "
            "and your package versions.",
    "script": "A Python file that repeats every step you took in the app, from loading the data to "
              "predictions. Share it with your data so others can check your results.",
    "notebook": "The same steps as a Jupyter notebook, one cell per step.",
    "capsule": "A folder with your Python and package versions and a pip freeze list, for archiving.",
    "clean": "Your data with an extra column holding the cleaned text.",
    "model": "The trained model with its cleaning setup, to load again later from Python.",
    "check": "Tests the current setup on held-out folds and shows a confusion matrix and the texts it gets "
             "wrong. Useful for seeing what the model struggles with.",
}

SEED_TIP = "Every random step (folds, models, topics) uses this number. Same seed and same data give the same results."
SCALE_TIP = "Make the text and buttons bigger or smaller."

HOW_IT_WORKS = """1. Data: open a CSV or Excel file with one column of Arabic text and one column of labels.
   The audit tells you about duplicates, class balance, Arabizi and how many texts use dialect words.
   Tick "Drop repeated texts" if the same text appears many times.

2. Cleaning: tick steps and press Preview to see what they do to your texts.

3. Experiment: AraPrepLab trains a model on many cleaning setups, on the same folds, and works out the
   effect of each step. This is the main part.

4. Results: green bars are steps that clearly help, red bars clearly hurt, grey bars make no reliable
   difference. Press "Use best configuration" to keep the best setup.

5. Topics: the main themes in your texts, without the very common words.

6. Predict & Export: train the final model, try it on new sentences, check its mistakes, and save
   everything needed to repeat your work.

7. BERT check (optional): compares your best setup with a pretrained Arabic BERT model.

In a hurry? Load your data in tab 1 and press ⚡ Auto analysis: it does the work of steps 1 to 6 in order and explains
the result in plain words.

Rest the mouse on a setting to see what it does."""
