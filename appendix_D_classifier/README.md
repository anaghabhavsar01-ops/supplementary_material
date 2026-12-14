# Appendix D classifier (BERT, central vs. peripheral)

- `notebooks/appendix_D_classifier.ipynb`: trains and evaluates the classifier (5 random 80:20 splits, 10-fold stratified CV with `random_state=42`, 10-model soft-vote ensemble, baselines). Needs a GPU.
- `src/pclf/`: code used by the notebook (config, data, model, training, evaluation, baselines, report).
- `results_run1/`: outputs of the Colab run on 2026-12-08 (bert-base-uncased).
- Data: `../data/classifier_train_synthetic_3324.json` and `../data/classifier_test_truthseeker_174.json`.

Install with `pip install -r requirements.txt`, then open the notebook from this folder and Run All.
