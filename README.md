# Misinformation perception paper: analysis folder

Paper: Psychological Underpinnings of Misinformation Perception: Persuasion Cues, Exposure Recency, and Believability.

```
Theoretical_Overview/
  Psychological_Frameworks.md, Psychological Frameworks.xlsx   theoretical overview of the psychological frameworks
data/
  survey_24_long.csv                                   survey data: 50 participants x 24 headlines (12 central, 12 peripheral), 1,200 ratings
  truthseeker_174_statements_with_tweet_counts.json    RQ1 data
  classifier_train_synthetic_3324.json                 Appendix D training data
  classifier_test_truthseeker_174.json                 Appendix D test data
analysis/
  rq2_rq3_survey/
    survey_analysis.ipynb         all survey statistics, the six results figures, LaTeX tables, results text
    survey_participants.ipynb     demographics figures (Appendix F)
  rq1_truthseeker_endorsement/
    endorsement_analysis.ipynb    permutation tests, Cliff's delta, Kruskal-Wallis, resampling, OLS, figure
appendix_D_classifier/            classifier code, notebook and results
figures/                          all figures made by the notebooks (survey/, rq1/, appendix_D/)
```

`survey_analysis.ipynb` also writes `survey_tables.tex` and `survey_results_text.tex` (the LaTeX tables and the numbers for Section 4) next to itself when it is run.

The analysis notebooks are saved with their outputs and can be run from their own folder (Run All). Python 3 with numpy, pandas, scipy, statsmodels, matplotlib, jupyter. The classifier notebook has its own `requirements.txt` and needs a GPU for training.
