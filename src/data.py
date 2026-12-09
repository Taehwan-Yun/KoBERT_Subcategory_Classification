"""Data loading and KoBERT tokenization."""
import pandas as pd
import torch
from torch.utils.data import TensorDataset

PRETRAINED = "skt/kobert-base-v1"
TEXT_COL, LABEL_COL = "서비스명", "하위카테고리"


def load_tokenizer():
    from kobert_tokenizer import KoBERTTokenizer

    tokenizer = KoBERTTokenizer.from_pretrained(PRETRAINED)
    tokenizer.padding_side = "right"  # [CLS] tokens [SEP] [PAD] ...
    return tokenizer


def load_labeled(path):
    """Crawled Kmong services -> (titles, label ids, label names). Label ids follow first appearance in the file."""
    df = pd.read_csv(path, usecols=[TEXT_COL, LABEL_COL]).dropna()
    labels = list(pd.unique(df[LABEL_COL]))
    y = df[LABEL_COL].map({name: i for i, name in enumerate(labels)}).to_numpy()
    return df[TEXT_COL].tolist(), y, labels


def encode(tokenizer, texts, max_len):
    """Titles -> (input_ids, attention_mask), each [N, max_len]; titles longer than max_len - 2 tokens are cut."""
    enc = tokenizer(list(texts), max_length=max_len, truncation=True, padding="max_length",
                    return_token_type_ids=False, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def make_dataset(tokenizer, texts, labels, max_len):
    input_ids, attention_mask = encode(tokenizer, texts, max_len)
    return TensorDataset(input_ids, attention_mask, torch.as_tensor(labels, dtype=torch.long))
