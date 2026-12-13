import torch.nn.functional as F


def span_loss(logits, start, end):
    if not start.ne(-100).any():
        return (logits[0].sum() + logits[1].sum()) * 0
    return (F.cross_entropy(logits[0], start) + F.cross_entropy(logits[1], end)) / 2
