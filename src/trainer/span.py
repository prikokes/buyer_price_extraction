import math
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from src.datasets import decode, collate_dialogues
from src.loss import span_loss
from src.metrics import evaluate
from src.utils import save_json


@torch.inference_mode()
def predict(model, dataset, batch_size):
    model.eval()
    result = []
    for batch, _ in DataLoader(dataset, batch_size=batch_size, collate_fn=collate_dialogues):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            start, end = model(**{k:v.cuda() for k,v in batch.items()})
        result.extend(zip(start.float().cpu().numpy(), end.float().cpu().numpy()))
    return result


def calibrate(frame, candidates):
    thresholds = {}
    predictions = ["NONE"] * len(frame)
    for vertical in sorted(frame.vertical.unique()):
        ids = np.flatnonzero(frame.vertical.eq(vertical))
        valid = [i for i in ids if candidates[i][0] != "NONE"]
        ordered = sorted(valid, key=lambda i:candidates[i][1], reverse=True)
        truth_count = int(frame.iloc[ids].target.ne("NONE").sum())
        correct, best_score, threshold = 0, 0., 1e9
        for k, i in enumerate(ordered, 1):
            correct += int(candidates[i][0] == frame.iloc[i].target)
            if k < len(ordered) and candidates[i][1] == candidates[ordered[k]][1]:
                continue
            score = 2*correct / max(k+truth_count, 1)
            if score > best_score:
                best_score = score
                threshold = (float(candidates[i][1])+float(candidates[ordered[k]][1]))/2 if k < len(ordered) else float(candidates[i][1])-1e-6
        thresholds[vertical] = threshold
        for i in ids:
            predictions[i] = candidates[i][0] if candidates[i][1] > threshold else "NONE"
    return evaluate(frame, predictions), thresholds, predictions


class Trainer:
    def __init__(self, model, tokenizer, train, val, cfg):
        self.model, self.tokenizer = model.cuda(), tokenizer
        self.train, self.val, self.cfg = train, val, cfg

    def train_model(self):
        c = self.cfg
        out = Path(c.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save_pretrained(out / "tokenizer")
        sampler = None
        if c.get("sampler_exponent", 0) > 0:
            frame = self.train.frame
            groups = frame.vertical + "_" + frame.target.ne("NONE").astype(str)
            counts = groups.value_counts()
            weights = [counts[groups.iloc[row]] ** (-c.sampler_exponent) for row in self.train.mapping]
            sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        loader = DataLoader(self.train, batch_size=c.batch_size, shuffle=sampler is None,
                            sampler=sampler, num_workers=c.num_workers, collate_fn=collate_dialogues)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
        steps = math.ceil(len(loader) / c.accumulation) * c.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer, int(steps*c.warmup_ratio), steps)
        best, history, stale = -1., [], 0
        initial_epoch = c.get("initial_epoch",0)
        best_global_epoch = initial_epoch

        def validate(epoch,loss=None):
            nonlocal best,stale,best_global_epoch
            candidates=decode(predict(self.model,self.val,c.batch_size),self.val,c.max_answer_tokens)
            metrics,thresholds,predictions=calibrate(self.val.frame,candidates)
            global_epoch=initial_epoch+epoch
            record=dict(epoch=epoch,global_epoch=global_epoch,loss=loss,**metrics,thresholds=thresholds)
            history.append(record)
            save_json(out/"history.json",history)
            save_json(out/f"candidates_epoch{epoch}.json",candidates)
            print(record,flush=True)
            improved=metrics["macro_f1"]>best+c.get("min_delta",0.)
            if improved or (epoch and c.get("save_epoch_checkpoints",False)):
                from omegaconf import OmegaConf
                checkpoint=dict(state_dict=self.model.state_dict(),config=OmegaConf.to_container(c,resolve=True),
                                thresholds=thresholds,global_epoch=global_epoch)
                if epoch and c.get("save_epoch_checkpoints",False):
                    torch.save(checkpoint,out/f"epoch_{epoch}.pt")
            if improved:
                best,stale,best_global_epoch=metrics["macro_f1"],0,global_epoch
                torch.save(checkpoint,out/"best.pt")
                save_json(out/"selection.json",dict(metrics=metrics,thresholds=thresholds,global_epoch=global_epoch))
                save_json(out/"validation_candidates.json",candidates)
                result=self.val.frame[["chat_id","vertical","target"]].copy()
                result["prediction"]=predictions
                result.to_csv(out/"validation.csv",index=False)
            else:
                stale+=1

        if c.get("evaluate_initial",False):
            validate(0)
        for epoch in range(c.epochs):
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            progress=tqdm(loader,desc=f"Epoch {initial_epoch+epoch+1}/{initial_epoch+c.epochs}",mininterval=30)
            for i,(batch,labels) in enumerate(progress):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    logits=self.model(**{k:v.cuda() for k,v in batch.items()})
                    loss=span_loss(logits,labels[:,0].cuda(),labels[:,1].cuda())
                (loss/c.accumulation).backward()
                losses.append(loss.item())
                if (i+1)%c.accumulation==0 or i+1==len(loader):
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss=np.mean(losses[-100:]),refresh=False)
            validate(epoch+1,float(np.mean(losses)))
            if c.get("early_stopping_patience",0) and stale>=c.early_stopping_patience:
                save_json(out/"stop.json",dict(reason="validation_plateau",best_global_epoch=best_global_epoch,
                                             stopped_global_epoch=initial_epoch+epoch+1))
                break
