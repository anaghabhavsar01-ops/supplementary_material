# Appendix D classifier (BERT, central vs. peripheral)

- `notebooks/appendix_D_classifier.ipynb`: trains the classifier (10-fold stratified CV, `random_state=42`, `bert-base-uncased`) for the Combined, Health and Technology models, scores the saved fold models on the TruthSeeker test statements and redraws the Appendix D figures. Needs a GPU for training.
- `src/pclf/`: code used by the notebook (`config.py` settings, `data.py` data loading, `model.py` classifier, `train.py` cross-validation, `evaluate.py` test scores and figures, `baselines.py` random baselines, `pipeline.py` the training and test steps).
- `topic_routed_curves.json`: curve points of the topic-routed models used in the ROC and precision-recall figures.
- Data: `../data/classifier_train_synthetic_3324.json` and `../data/classifier_test_truthseeker_174.json`.

Install with `pip install -r requirements.txt`, then open the notebook from this folder and Run All. Training writes `training_results/` (fold weights, logs, confusion matrices); the test step writes `test_evaluation_results/` (summary, per-fold predictions, `test_probs_combined.npz`, `ten_fold_stats.json`); the figures go to `../figures/appendix_D/`.
