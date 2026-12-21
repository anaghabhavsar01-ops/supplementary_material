import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT.parent / 'data'
TRAIN_PATH = DATA_DIR / 'classifier_train_synthetic_3324.json'
TEST_PATH = DATA_DIR / 'classifier_test_truthseeker_174.json'
OUTPUT_DIR = ROOT / 'training_results'
TEST_OUT_DIR = ROOT / 'test_evaluation_results'
FIG_DIR = ROOT.parent / 'figures' / 'appendix_D'
ROUTED_CURVES = ROOT / 'topic_routed_curves.json'

# main settings used for all binary runs
BASE_MODEL = os.environ.get('BASE_MODEL', 'bert-base-uncased')
MAX_SEQ_LEN = 128
EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 2e-05
WEIGHT_DECAY = 0.01
DROPOUT_RATE = 0.3
MAX_GRAD_NORM = 1.0
WARMUP_RATIO = 0.1
PATIENCE = 3
N_FOLDS = 10
RANDOM_ITERS = 100

TEXT_COL = 'text'
TOPIC_COL = 'topic'
FEATURE1_COL = 'framework1_feature1'
FEATURE2_COL = 'framework1_feature2'
LABEL2IDX = {'central': 0, 'peripheral': 1}
IDX2LABEL = {0: 'central', 1: 'peripheral'}
CLASS_NAMES = ['central', 'peripheral']
