# Data sources

## Why these three
- **Licence.** The guide asks for public data whose licence allows redistribution. All three have explicit
  licences that do (CC BY 4.0, CC BY 4.0, MIT). Larger, well-known Arabic sets were left out for this reason:
  LABR is listed under GPL-2.0, a software licence that is unclear for data, and HARD and ASTD have no clear
  licence. ASTD tweets are still covered, since ArSarcasm re-annotated part of them under MIT.
- **Different kinds of Arabic.** Lebanese dialect reviews (OCLAR), Jordanian and MSA tweets (UCI Twitter) and
  tweets in several dialects with dialect labels (ArSarcasm). The point of the tool is that the right cleaning
  depends on the data, so the case studies need data that differs.
- **Checkable.** Each set has a citable source, and the row and class counts were checked against the published
  ones (`examples/prepare_datasets.py`, `examples/check_results.py`).
- **Size.** A few thousand texts each, so the full experiment (2,250 model fits) runs on a laptop in minutes.
  Sets of 60,000 to 400,000 reviews would take hours per run.


## oclar.csv
Opinion Corpus for Lebanese Arabic Reviews (OCLAR), UCI Machine Learning Repository, dataset 499.

Omari, M., Al-Hajj, M., Hammami, N., & Sabra, A. (2019). Opinion Corpus for Lebanese Arabic Reviews (OCLAR)
[Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SP66

License: CC BY 4.0.

Changes: column `pagename` renamed to `place`; extra spaces inside reviews collapsed; a `sentiment` column added
using the authors' rule (3 to 5 stars positive, 1 to 2 negative). Rows and ratings are unchanged
(3,916 reviews; 303 / 148 / 418 / 734 / 2,313 reviews for 1 to 5 stars).

## arabic_twitter.csv
Twitter Data set for Arabic Sentiment Analysis, UCI Machine Learning Repository, dataset 293.

Abdulla, N. (2013). Twitter Data set for Arabic Sentiment Analysis [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5F31B

License: CC BY 4.0.

Changes: the 2,000 text files were merged into one CSV, with a `file` column pointing back to the original file.
Nine files were stored in the Windows Arabic code page (cp1256) and were decoded with it. Five negative files are
empty in the original archive (negative234, negative294, negative352, negative473, negative494) and were left
out, so the CSV has 1,995 tweets (1,000 positive, 995 negative).

## arsarcasm.csv
ArSarcasm, from https://github.com/iabufarha/ArSarcasm (dataset folder).

Abu Farha, I., & Magdy, W. (2020). From Arabic Sentiment Analysis to Sarcasm Detection: The ArSarcasm Dataset.
In Proceedings of the 4th Workshop on Open-Source Arabic Corpora and Processing Tools (OSACT 4), pages 32-39.
https://aclanthology.org/2020.osact-1.5

License: MIT.

The tweets come from two earlier sentiment datasets (SemEval 2017 and ASTD) and were re-annotated for sentiment,
sarcasm and dialect. Changes: the official train and test files were merged into one CSV with a `split` column;
the extra quotes around each tweet were removed; `sarcasm` was turned into the labels `sarcastic` and
`not_sarcastic`. 10,547 tweets (1,682 sarcastic). Sentiment: 5,340 neutral, 3,529 negative, 1,678 positive.
Dialect: 7,062 MSA, 2,383 Egyptian, 551 Levantine, 519 Gulf, 32 Maghrebi.

## sample_reviews.csv
Synthetic reviews made by `examples/make_sample_data.py` for demos and tests. Not real data. CC0.

To rebuild the three real files from the original downloads, run `examples/prepare_datasets.py`.
