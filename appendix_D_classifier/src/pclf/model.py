import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertModel
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()   # keep notebook output readable
hf_logging.disable_progress_bar()


class BertClassifier(nn.Module):
    def __init__(self, model_name="bert-base-uncased", num_classes=2, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(self.dropout(out.pooler_output))


def get_tokenizer(model_name):
    return AutoTokenizer.from_pretrained(model_name)


class TextDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = [str(t) for t in texts]
        self.labels = np.asarray(labels)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], int(self.labels[i])


def make_loader(texts, labels, tokenizer, batch_size, max_len, shuffle=False, seed=0):
    """Batches are padded to the longest item in the batch rather than always to 128 tokens.
    With an attention mask this gives the same outputs as padding to 128, but is 3-4x faster
    because the statements are short."""
    def collate(batch):
        t = [b[0] for b in batch]
        y = torch.tensor([b[1] for b in batch], dtype=torch.long)
        enc = tokenizer(t, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], y

    gen = None
    if shuffle:
        gen = torch.Generator()
        gen.manual_seed(int(seed))
    return DataLoader(TextDataset(texts, labels), batch_size=batch_size, shuffle=shuffle,
                      generator=gen, collate_fn=collate)
