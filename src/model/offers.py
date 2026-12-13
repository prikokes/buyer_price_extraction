from torch import nn
from transformers import AutoModel


class OfferRanker(nn.Module):
    def __init__(self, backbone, revision=None, dropout=0.1,
                 attention_implementation=None, reference_compile=None):
        super().__init__()
        options = dict(attn_implementation=attention_implementation) if attention_implementation else {}
        if reference_compile is not None:
            options['reference_compile'] = reference_compile
        self.encoder = AutoModel.from_pretrained(backbone, revision=revision, **options)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, 1)

    def forward(self, **batch):
        hidden = self.encoder(**batch).last_hidden_state[:, 0]
        return self.head(self.dropout(hidden)).squeeze(-1)
