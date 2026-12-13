import torch.nn.functional as F


def completion_loss(logits, labels):
    length = logits.shape[1]
    target = labels[:, -length+1:]
    if not target.ne(-100).any():
        return logits.sum() * 0
    return F.cross_entropy(logits[:,:-1].float().reshape(-1,logits.shape[-1]),
                           target.reshape(-1), ignore_index=-100)
