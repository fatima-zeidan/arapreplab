## 5. Impact

AraPrepLab turns the question "which preprocessing should I use?" from a choice copied from earlier papers into a result measured on one's own data and reported with a p-value. This matters for social scientists, marketing teams, linguists and students working with Arabic text, and in particular for anyone whose data cannot be uploaded to an online service.

To assess accessibility by those not involved in its development, we undertook a micro time-on-task study. Participants were eight native Arabic speakers, not involved in the tool’s development. There were both non-coders and coders. They spanned a wide age range between under-20 and 39 and operated within design, business, PR, engineering, HR and data science. Each analysed UCI tweets using AraPrepLab to determine: total message count; total negative messages; the most effective cleaning step and whether its effect is clear; and whether all stages together outperform raw text. Predictions were also made for two fresh sentences and a report generated. Where necessary we defined terminology such as ‘rows’ and ‘JSON’. Additional support was provided only if someone had been stuck on a task for approximately two minutes.

All eight participants successfully completed all 5 tasks. They took a median time of 7.3 minutes (range 6.0-16.9) to do so. Participants required assistance a total of 8 times and all of these were within the first 6 sessions (Table 5). The mean System Usability Scale [@sus] was 70.9 (median 77.5), which is higher than the typical mean of 68 [@sauro]. Scores varied between 27.5 (for someone who was unclear about the purpose of data cleansing) and 97.5. Within the first three sessions, terminology was amended for version 0.1.1 including ‘texts’ rather than ‘rows’. A pointer to the summary section was also added on the Results tab. Neither of the final two participants (both data science students using version 0.1.2) required any assistance. One mentioned that she would have appreciated additional information regarding how and why the software functions.

Table 5. Time-on-task study: eight first-time AraPrepLab users (U1 to U8) and two programmers who wrote the same analysis in Python (P1, P2). Task: five questions on the UCI Arabic Twitter dataset. – not recorded or not asked.

| Person | Codes | Background | Minutes | Correct (of 5) | Times helped | SUS |
|---|---|---|---|---|---|---|
| U1 | no | graphic designer | 6.6 | 5 | 2 | 82.5 |
| U2 | no | business graduate | 6.6 | 5 | 1 | 62.5 |
| U3 | no | public relations graduate | 7.6 | 5 | 3 | 27.5 |
| U4 | no | interior design student | 16.9 | 5 | 1 | 60.0 |
| U5 | yes | mechanical engineering student | 11.0 | 5 | 0 | 97.5 |
| U6 | yes | human resources student | 14.8 | 5 | 1 | 77.5 |
| U7 | yes | data science master's student | 6.0 | 5 | 0 | 82.5 |
| U8 | yes | data science master's student | 7.0 | 5 | 0 | 77.5 |
| P1 | yes | data science student, Python with AI for two parts | 51 | – | 0 | – |
| P2 | yes | data science student, Python without AI | 90 | – | 0 | – |

In addition, two first year data science students, who also speak Arabic natively and had not previously encountered AraPrepLab, both attempted the tasks using Python. One sought out AI support for the areas that she did not understand, the Arabic processing and cross validation, and completed them in 51 minutes. The second did not use AI and looked up information online about Arabic text cleaning and stemming. He took around 90 minutes to get his code functioning. Subsequently, the students’ solutions were comparable to that of our gold standard. One author took 24.9 minutes to type and execute the gold standard solution (comprising 55 lines of code, and using pandas, scikit-learn and NLTK). Thus, the median new AraPrepLab user is between 7 and 12 times quicker than those who produce an analysis from ‘scratch’, and some 3.4 times faster than someone who types in a gold standard solution (with fold matching and the corrected test built in). Although the scale of this investigation is limited, the figures demonstrate the level of time that can be saved. Materials and solutions for the investigation can be found in paper/usability/.
