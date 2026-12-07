## 4. Illustrative examples

Three open data sources were selected as they are shareable and include varied Arabic data. OCLAR includes 3,916 MSA and Lebanese dialect reviews for businesses in Lebanon. Three to five stars indicate positive sentiment [@oclar]. The UCI Arabic Twitter data contains 1,995 MSA along with Jordanian dialect tweets [@uci]. From ArSarcasm, 3,485 Egyptian, Levantine, Gulf and Maghrebi tweets were used, each classified into three sentiments [@arsarcasm]. All outputs were produced using examples/reproduce_paper.py. A linear Support Vector Machine was trained utilising word 1-2-gram TF-IDF features and with a seed value of 42. Five by five repeated cross validation was applied. Macro F1 was used as the evaluation metric. Each run involved 90 screening configurations and 2,250 model trainings. Each word-feature run took between 2.5 and 8.8 minutes on a laptop.

Table 3. Macro-F1 on the three datasets. "All steps" uses every tested step without a stemmer; its p-value is from the planned test against raw text.

| Run | Texts | Classes | Majority class | Raw text | All steps | All vs raw (p) | Clear effects after Holm |
|---|---|---|---|---|---|---|---|
| OCLAR | 3,916 | 2 | 0.469 | 0.725 | 0.729 | +0.005 (0.53) | none |
| OCLAR, duplicates removed | 3,063 | 2 | 0.465 | 0.736 | 0.742 | +0.006 (0.67) | none |
| UCI Arabic Twitter | 1,995 | 2 | 0.334 | 0.856 | 0.858 | +0.002 (0.79) | ISRI root stemming |
| ArSarcasm, dialect tweets | 3,485 | 3 | 0.213 | 0.556 | 0.585 | +0.029 (0.021) | shortening repeated letters |
| OCLAR, character 2–5-grams | 3,916 | 2 | 0.469 | 0.715 | 0.722 | +0.008 (0.34) | none |
| UCI, character 2–5-grams | 1,995 | 2 | 0.334 | 0.888 | 0.891 | +0.003 (0.49) | none |

**The answer depends on the dataset.** UCI tweets were only reliably improved by the ISRI root stemmer (+0.024 macro-F1, Holm-adjusted p=0.006; see Fig. 2). For the dialect tweets, combined processing was better than unprocessed text (+0.029, p=0.021). Individually, the process of shortening repeated letters (جمييييل→جميل) also reliably improved performance (+0.005, adjusted p=0.018). This relates to the common practice in casual writing of elongating letters. None of the Lebanese reviews’ processes or their combinations reliably improved results. So someone heeding general recommendations to do, or not to do, stemming could be correct on one data set but not on another. Neither the dialect processing, nor the negation process, reliably influenced the mean results on any of the data sets. As only a small proportion of text is negated, the negation process only influences the model’s per-sentence prediction rather than the mean. Of 10 brief test sentences, the majority of which contained a negation, the UCI tweet-trained model achieved an 8/10 score with the negation process applied, compared to just 5/10 without it (see examples/negation_check.py). Character-based 2-5-grams were even more unaffected by processing as character units already capture much of a text’s orthographic diversity. On the UCI tweets, raw character features performed roughly equally to the best ‘clean’ word configuration (0.888 vs 0.889).

**Checking the data.** The audit found that 24% of the OCLAR reviews are near duplicates, mostly one-word reviews such as جيد (143 times), and that always predicting "positive" gives 88% accuracy, which is why macro-F1 is the default metric. In the UCI tweets, many positive tweets are prayers and many negative ones are about a nuclear reactor project, so the labels partly follow topic, while text length does not differ between the classes (Mann–Whitney p = 0.70; examples/walkthrough.ipynb).

**Is a transformer worth it?** In table 4 the frozen CAMeLBERT-Mix vectors and logistic regression are compared to TF-IDF using the same 25 folds (examples/bert_compare.py). BERT performs more poorly on the Lebanese reviews than even raw TF-IDF. It has the best performance on UCI tweets, and is even better than the optimal TF-IDF method (+0.025, p=0.035). On dialect tweets it outperforms raw TF-IDF but does not match that of the cleaned method. The optimal TF-IDF was found from 90 options and so is marginally over-optimistic. As such, whether BERT or cleaned TF-IDF is better also depends on the data. Between 0.7 and 2.6 minutes were needed for each BERT run on a laptop CPU.

Table 4. Frozen CAMeLBERT-Mix with logistic regression against TF-IDF (macro-F1, same 25 folds).

| Run | Raw TF-IDF | All steps | Best TF-IDF setup | CAMeLBERT-Mix | BERT vs best (p) |
|---|---|---|---|---|---|
| OCLAR | 0.725 | 0.729 | 0.738 | 0.699 | −0.039 (0.004) |
| UCI Arabic Twitter | 0.856 | 0.858 | 0.889 | 0.914 | +0.025 (0.035) |
| ArSarcasm, dialect tweets | 0.556 | 0.585 | 0.595 | 0.571 | −0.024 (0.013) |

Finally, we checked how AraPrepLab handles imbalanced classes (examples/balancing_check.py). On OCLAR, where 88% of the reviews are positive, the class weights that AraPrepLab uses scored 0.725, against 0.706 without balancing (p = 0.037) and 0.615 with random undersampling. SMOTE [@smote] (0.717) and random oversampling (0.714), both applied inside the training folds, did no better.
