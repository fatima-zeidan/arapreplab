# AraPrepLab: an offline workbench for testing which Arabic text preprocessing choices matter

Fatima Zeidan, Leen El Sakka

Department of Computer Science and Mathematics, Lebanese American University, Beirut, Lebanon

## Abstract

Studies of Arabic text classification disagree on which preprocessing steps help, because the answer depends on the data. AraPrepLab is an open-source desktop tool that tests these choices on the user's own labelled texts.  It includes 12 normalization options (two are dialect-sensitive), plus stop-word removal, negation marking and two stemmers. Uniform cross-validation is used to assess different clean versions of a corpus. Pairs of setups that differ in one step are analyzed to determine how each step affects performance and these comparisons are evaluated using the corrected resampled t-test and Holm's correction. The program has no coding requirements and works off-line. Users can also output their analysis as Python code. For three publicly available corpora, different pre-processing options were found to be beneficial. Eight naive users carried out a 5-part analysis in a median time of 7.3 minutes. Two data science students took 51 and 90 minutes to perform the same analysis using Python.

## Keywords

Arabic text preprocessing; Text classification; Sentiment analysis; Statistical testing; Desktop application; Reproducibility
