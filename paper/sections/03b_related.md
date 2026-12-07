### 2.3. Related software

Table 2 displays AraPrepLab alongside the most similar tools. Arabic toolkits can carry out greater linguistic processing such as morphology and named entities. Furthermore, CAMeL Tools detects dialects. Unlike these tools AraPrepLab does not attempt to compete. AraPrepLab follows identical rules to CAMeL Tools for diacritics, alef, alef maqsura and ta marbuta and produces an identical result for all 16,458 texts within the three data sets described in Section 4 (apart from four texts for diacritics). In addition to this, AraPrepLab also strips away uncommon Quranic marks, which is not done by CAMeL Tools (examples/camel_check.py). AraPrepLab introduces an investigation element. This enables non-programming users to discover if each process is suitable for their data. A process of significance testing is included to avoid random results and a re-usable script is also provided to allow the analysis to be repeated.

Table 2. Comparison with related tools. ✓ yes, ∼ partly, × no, – not applicable (a library used from code).

| Tool | Desktop GUI, no code | Offline | Arabic spelling normalization | Dialect handling | Effect of each step | Corrected significance test | Re-runnable export | Open source |
|---|---|---|---|---|---|---|---|---|
| AraPrepLab | ✓ | ✓ | ✓ | ∼ (rule based) | ✓ | ✓ | ✓ (script, notebook) | ✓ (MIT) |
| NLP Pilot [@nlppilot] | ✓ | ✓ | × | × | × | × | ∼ (JSON report) | ✓ (MIT) |
| Orange Text [@orange] | ✓ | ✓ | ∼ (stopwords, stemming) | × | × | × | ✓ (workflow) | ✓ (GPL) |
| CAMeL Tools [@camel] | × | ✓ | ✓ | ✓ | × | × | – | ✓ (MIT) |
| SinaTools [@sina] | × | ✓ | ✓ | × | × | × | – | ✓ (MIT) |
| PyArabic [@pyarabic] | × | ✓ | ✓ | × | × | × | – | ✓ (GPL) |
| Farasa [@farasa] | × | ✓ | ∼ (segmentation) | × | × | × | – | ∼ (research use) |
| preText [@pretext] | × | ✓ | × | × | ∼ (unsupervised) | × | – | ✓ |
