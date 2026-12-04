# Where each part comes from, and how it was checked

## Cleaning steps
| Part | Source | How it was checked |
|---|---|---|
| Removing diacritics, unifying alef, alef maqsura to ya, ta marbuta to ha | Standard Arabic normalization, the same rules as CAMeL Tools (Obeid et al., 2020) | Same output as CAMeL Tools on 16,454 of the 16,458 texts in the three datasets; the other 4 contain rare Quranic marks that we also remove (`examples/camel_check.py`) |
| Hamza carriers, tatweel, repeated letters, punctuation, digits, links and mentions | Common normalization rules for Arabic social media text | Unit tests, and each step's example in the app is tested |
| Light stemming | light10, Larkey, Ballesteros and Connell (2007), *Light stemming for Arabic information retrieval*, in Arabic Computational Morphology, Springer | Prefix and suffix lists and the order of removal follow the paper; a test pins the one-pass suffix rule |
| Root stemming | ISRI, Taghva, Elkhoury and Coombs (2005), *Arabic stemming without a root dictionary*, ITCC; the NLTK implementation | Used as published |
| Stopwords | 68 of 83 words from Taha Zerrouki's Arabic-Stopwords list; the rest are hamza-less spellings and forms of كان | Negations are kept on purpose, unlike published lists. A stopword with و joined to it (وفي، وهذه) is removed too; ولا and وما are not |
| Negation marking | The scope method of Das and Chen (2001) and Pang, Lee and Vaithyanathan (2002), adapted to Arabic; the list of MSA and dialect negations was written for this project | 10 test sentences (`examples/negation_check.py`); unit tests for scope and for words never being stemmed |
| Dialect steps (b- prefix, عال, function words) | Written for this project from common Levantine, Egyptian, Gulf and Maghrebi spellings | Unit tests, including words that must not change (بيروت، بنات، بارد، بناء). We listed every word the b- rule changes in the three datasets and read them: words starting with با are mostly nouns (بارد، باقي، بارك), so the rule leaves them alone. The lists are short so a native speaker can review them |
| Dialect profile in the audit | Counts the texts that contain one of the dialect function words, leaving out words that are also common in MSA (كيف، دول، ترى، هادي) | On ArSarcasm, which has dialect labels, 27% of the dialect tweets and 2% of the MSA tweets contain such words. It is a rough sign, not a dialect classifier |
| Topics | NMF on TF-IDF or LDA on counts (scikit-learn), on the cleaned texts, leaving out stopwords, dialect function words and negations. Each stem is shown as the original word it most often comes from | Unit tests: shown words are real words from the texts, and common words never appear |

## Experiment and statistics
| Part | Source |
|---|---|
| Repeated stratified k-fold, TF-IDF, linear SVM, logistic regression, complement naive Bayes | scikit-learn; the vectorizer is fitted on the training folds only |
| Corrected resampled t-test | Nadeau and Bengio (2003), *Inference for the generalization error*, Machine Learning 52; recommended for repeated k-fold by Bouckaert and Frank (2004), PAKDD |
| Holm's correction | Holm (1979), Scandinavian Journal of Statistics 6 |
| Effect of a step from pairs of setups that differ only in that step | Matched comparison on the same folds; the planned all-steps test is fixed before the run |
| Imbalanced classes | Class weights in the linear SVM and logistic regression; complement naive Bayes is designed for imbalanced text. Compared with SMOTE, random over- and undersampling, all inside the training folds: none did better (`examples/balancing_check.py`) |
| BERT check | Frozen CAMeLBERT, AraBERT or MARBERT vectors (Hugging Face) with logistic regression, on the same folds |

## Checks that the numbers are right
- The raw-text scores match a plain scikit-learn run written separately (`examples/check_results.py`).
- With shuffled labels, scores fall to chance and no step is flagged.
- The t-test redone by hand gives the same p-value.
- Data built so that one step must help and one must hurt: the experiment flags exactly those two (`tests/test_effects_are_found.py`).
- Dataset counts match the published ones.
- All case-study numbers are identical on Windows 11 and Ubuntu Linux.
