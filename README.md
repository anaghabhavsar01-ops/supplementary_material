# Misinformation perception paper: analysis folder

Paper: *Psychological Underpinnings of Misinformation Perception: Persuasion Cues, Exposure Recency, and Believability*.

```
data/
  survey_24_long.csv                                 survey data: 50 participants x 24 headlines (12 central, 12 peripheral), 1,200 ratings
  truthseeker_174_statements_with_tweet_counts.json  RQ1 data
  classifier_train_synthetic_3324.json               Appendix D training data
  classifier_test_truthseeker_174.json               Appendix D test data
analysis/
  rq2_rq3_survey/
    survey_analysis.ipynb        all survey statistics, the six results figures, LaTeX tables, draft results text
    survey_participants.ipynb    demographics figures (Appendix F)
    survey_tables.tex            output: tab:anova_all, tab:pairwise_condition, tab:topic_within_condition, tab:cue_within_condition
    survey_results_text.tex      output: draft numbers for Section 4
  rq1_truthseeker_endorsement/
    endorsement_analysis.ipynb   permutation tests, Cliff's delta, Kruskal-Wallis, resampling, OLS, figure
  annotation_kappa/
    fleiss_kappa.ipynb           needs the original annotation sheet (not in this folder)
appendix_D_classifier/           classifier code, notebook and results_run1/ (Colab outputs)
appendix_D_manuscript/
  appendix_D_tables_and_figures.ipynb   every Appendix D number from results_run1, confusion matrix and baseline figures
figures/                         all figures made by the notebooks (survey/, rq1/, appendix_D/)
```

Each notebook is saved with its outputs and can be rerun from its own folder (Run All). Python 3 with numpy, pandas, scipy, statsmodels, matplotlib, jupyter.