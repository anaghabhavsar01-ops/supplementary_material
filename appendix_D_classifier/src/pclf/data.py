import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from . import config as C


class HeadlineDataset(Dataset):

    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts, self.labels = (texts, labels)
        self.tokenizer, self.max_len = (tokenizer, max_len)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # turn one headline into BERT input ids and mask
        enc = self.tokenizer(str(self.texts[idx]), max_length=self.max_len, padding='max_length', truncation=True, return_tensors='pt')
        return {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0), 'label': torch.tensor(self.labels[idx], dtype=torch.long)}


class TestDataset(Dataset):

    def __init__(self, texts, tokenizer):
        self.texts = texts
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(str(self.texts[idx]), max_length=C.MAX_SEQ_LEN, padding='max_length', truncation=True, return_tensors='pt')
        return {'input_ids': enc['input_ids'].squeeze(0), 'attention_mask': enc['attention_mask'].squeeze(0)}


def get_label(row):
    return C.LABEL2IDX['central'] if row[C.FEATURE1_COL] == 1 else C.LABEL2IDX['peripheral']


def load_train(path=None):
    with open(path or C.TRAIN_PATH, 'r') as f:
        data = json.load(f)
    df = pd.DataFrame(data)
    # keep only the two labels used by the final binary model
    df = df[df.apply(lambda r: r[C.FEATURE1_COL] == 1 or r[C.FEATURE2_COL] == 1, axis=1)].reset_index(drop=True)
    df['label'] = df.apply(get_label, axis=1)
    return df


def split_topics(df):
    health_df = df[df[C.TOPIC_COL] == 'health'].reset_index(drop=True)
    tech_df = df[df[C.TOPIC_COL] == 'technology'].reset_index(drop=True)
    return health_df, tech_df


def load_test(path=None):
    with open(path or C.TEST_PATH, 'r') as f:
        data = json.load(f)
    texts, topics, labels = ([], [], [])
    for r in data:
        # binary labels: central is 0, everything else here is peripheral
        texts.append(r['text'])
        topics.append(r['topic'])
        labels.append(0 if r[C.FEATURE1_COL] == 1 else 1)
    ids = [r['id'] for r in data]
    return texts, topics, np.array(labels), ids
