from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT.parent / "data"   # shared data folder next to appendix_D_classifier/
TRAIN_PATH = DATA_DIR / "classifier_train_synthetic_3324.json"
TEST_PATH = DATA_DIR / "classifier_test_truthseeker_174.json"


@dataclass
class TrainConfig:
    model_name: str = "bert-base-uncased"  # HF name, or a local directory (used by the smoke test)
    max_seq_len: int = 128
    epochs: int = 20
    batch_size: int = 16
    lr: float = 2e-5
    weight_decay: float = 0.01
    dropout: float = 0.3
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    patience: int = 3
    n_folds: int = 10
    cv_seed: int = 42          # StratifiedKFold(random_state=42), as in train_both_models.py
    holdout_frac: float = 0.2  # 80:20 split -> 2,660 train / 664 validation for n = 3,324
    use_amp: bool = False      # mixed precision on CUDA; off by default to match the original fp32 runs

    def to_dict(self):
        return asdict(self)
