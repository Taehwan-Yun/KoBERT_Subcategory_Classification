"""KoBERT + dropout + linear classifier on the pooled [CLS] output."""
from torch import nn
from transformers import BertConfig, BertModel

from .data import PRETRAINED


class KoBERTClassifier(nn.Module):
    def __init__(self, num_classes, dropout=0.5, pretrained=True):
        super().__init__()
        # pretrained=False builds the same architecture without downloading weights (a checkpoint is loaded afterwards)
        self.bert = BertModel.from_pretrained(PRETRAINED) if pretrained else BertModel(BertConfig.from_pretrained(PRETRAINED))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        pooled = self.bert(input_ids=input_ids, attention_mask=attention_mask).pooler_output
        return self.classifier(self.dropout(pooled))
