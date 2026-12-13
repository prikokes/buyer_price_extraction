import math
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.loss.offers import offer_loss
from src.trainer.span import calibrate
from src.utils import save_json


@torch.inference_mode()
def predict_offers(model, dataset, batch_size):
    model.eval()
    candidates = [('NONE', -1e9) for _ in range(len(dataset.frame))]
    position = 0
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=dataset.collate)
    for batch, _ in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            scores = model(**{k: v.cuda() for k, v in batch.items()}).float().cpu().tolist()
        for score in scores:
            row = dataset.mapping[position]
            if score > candidates[row][1]:
                candidates[row] = (dataset.values[position], float(score))
            position += 1
    return candidates


class OfferTrainer:
    def __init__(self, model, tokenizer, train, val, cfg):
        self.model, self.tokenizer = model.cuda(), tokenizer
        self.train, self.val, self.cfg = train, val, cfg

    def train_model(self):
        c, model = self.cfg, self.model
        out = Path(c.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(out / 'tokenizer')
        groups = [self.train.frame.iloc[row].vertical + '_' + str(int(label))
                  for row, label in zip(self.train.mapping, self.train.labels)]
        from collections import Counter
        counts = Counter(groups)
        sampler = WeightedRandomSampler([counts[g] ** -c.sampler_exponent for g in groups],
                                        len(groups), replacement=True)
        loader = DataLoader(self.train, batch_size=c.batch_size, sampler=sampler,
                            collate_fn=self.train.collate)
        optimizer = torch.optim.AdamW([
            dict(params=model.encoder.parameters(), lr=c.learning_rate),
            dict(params=model.head.parameters(), lr=c.head_learning_rate)], weight_decay=c.weight_decay)
        steps = math.ceil(len(loader) / c.accumulation) * c.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * c.warmup_ratio), steps)
        best, history, stale = -1., [], 0

        def validate(epoch, batch_index, losses):
            nonlocal best, stale
            candidates = predict_offers(model, self.val, c.inference_batch_size)
            metrics, thresholds, predictions = calibrate(self.val.frame, candidates)
            history.append(dict(epoch=epoch, batch=batch_index, loss=float(np.mean(losses)), **metrics))
            save_json(out / 'history.json', history)
            print(history[-1], flush=True)
            if metrics['macro_f1'] > best:
                best, stale = metrics['macro_f1'], 0
                torch.save(dict(state_dict=model.state_dict(), config=OmegaConf.to_container(c,resolve=True),
                                thresholds=thresholds, epoch=epoch, batch=batch_index), out / 'best.pt')
                save_json(out / 'selection.json', dict(metrics=metrics, thresholds=thresholds,
                                                      epoch=epoch, batch=batch_index))
                save_json(out / 'validation_candidates.json', candidates)
                result = self.val.frame[['chat_id', 'vertical', 'target']].copy()
                result['prediction'] = predictions
                result.to_csv(out / 'validation.csv', index=False)
            else:
                stale += 1
            model.train()

        for epoch in range(1, c.epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            stopped = False
            for i, (batch, labels) in enumerate(tqdm(loader, desc=f'Offer epoch {epoch}/{c.epochs}', mininterval=30)):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    scores = model(**{k: v.cuda() for k, v in batch.items()})
                    loss = offer_loss(scores, labels.cuda(), c.positive_weight)
                (loss / c.accumulation).backward()
                losses.append(loss.item())
                if (i + 1) % c.accumulation == 0 or i + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (i + 1) % c.eval_every_batches == 0 and i + 1 < len(loader):
                    validate(epoch, i + 1, losses)
                    if stale >= c.early_stopping_patience:
                        stopped = True
                        break
            if not stopped:
                validate(epoch, min(i + 1, len(loader)), losses)
            if stale >= c.early_stopping_patience:
                break
