import torch
import torch.nn.functional as F


def offer_loss(logits, labels, positive_weight=2.):
    weight = torch.tensor(positive_weight, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits.float(), labels.float(), pos_weight=weight)
