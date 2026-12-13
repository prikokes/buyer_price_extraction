import json
from pathlib import Path
import math
import time
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from src.datasets.generative import GenerativeCollator
from src.loss.generative import completion_loss
from src.metrics import evaluate
from src.utils import save_json
from src.transforms.price import ground_price


@torch.inference_mode()
def generate(model, tokenizer, dataset, cfg, return_raw=False):
    model.eval()
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()
    predictions, raw_predictions = [], []
    for batch in tqdm(DataLoader(dataset,batch_size=cfg.inference_batch_size,
                                 collate_fn=GenerativeCollator(tokenizer.pad_token_id)),
                      desc="Generate",mininterval=30):
        batch.pop("labels")
        batch.pop("position_ids")
        inputs = {k:v.cuda() for k,v in batch.items()}
        outputs = model.generate(**inputs,max_new_tokens=cfg.max_new_tokens,
                                 do_sample=False,use_cache=True,logits_to_keep=1,pad_token_id=tokenizer.pad_token_id)
        answers = tokenizer.batch_decode(outputs[:,inputs["input_ids"].shape[1]:],skip_special_tokens=True)
        for answer, row in zip(answers,dataset.frame.iloc[len(predictions):].itertuples()):
            raw_predictions.append(answer)
            messages = json.loads(row.payload)
            answer = ground_price(answer, messages)
            predictions.append(answer)
    return (predictions,raw_predictions) if return_raw else predictions


class GenerativeTrainer:
    def __init__(self, model, tokenizer, train, val, cfg):
        self.model, self.tokenizer = model.cuda(), tokenizer
        self.train, self.val, self.cfg = train, val, cfg

    def train_model(self):
        c, model = self.cfg, self.model
        out = Path(c.output_dir)
        out.mkdir(parents=True,exist_ok=True)
        from omegaconf import OmegaConf
        OmegaConf.save(c,out/"config.yaml",resolve=True)
        self.tokenizer.save_pretrained(out/"tokenizer")
        sampler = None
        if c.get("sampler_exponent",0) > 0:
            frame = self.train.frame
            groups = frame.vertical + "_" + frame.target.ne("NONE").astype(str)
            weights = groups.map(groups.value_counts()).pow(-c.sampler_exponent).to_numpy()
            sampler = WeightedRandomSampler(weights,len(self.train),replacement=True)
        loader = DataLoader(self.train,batch_size=c.batch_size,shuffle=sampler is None,sampler=sampler,
                            collate_fn=GenerativeCollator(self.tokenizer.pad_token_id))
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                     lr=c.learning_rate,weight_decay=c.weight_decay)
        steps = math.ceil(len(loader)/c.accumulation)*c.epochs
        scheduler = get_linear_schedule_with_warmup(optimizer,int(steps*c.warmup_ratio),steps)
        best, history, stale = -1., [], 0
        started = time.perf_counter()
        def validate(epoch, batches, losses):
            nonlocal best, stale
            if c.get("decode_mode","greedy") == "forced":
                from src.trainer.generative_decode import generate_candidates
                from src.trainer import calibrate
                candidates, raw_predictions = generate_candidates(model,self.tokenizer,self.val,c,return_raw=True)
                metrics, thresholds, predictions = calibrate(self.val.frame,candidates)
            else:
                predictions, raw_predictions = generate(model,self.tokenizer,self.val,c,return_raw=True)
                candidates = [(text,40.) for text in predictions]
                thresholds = {vertical:0. for vertical in self.val.frame.vertical.unique()}
                metrics = evaluate(self.val.frame,predictions)
            record = dict(epoch=epoch+1,batches=batches,loss=sum(losses)/len(losses) if losses else None,
                          elapsed_seconds=time.perf_counter()-started,
                          peak_vram_gb=torch.cuda.max_memory_reserved()/2**30,**metrics)
            history.append(record)
            save_json(out/"history.json",history)
            print(record,flush=True)
            if metrics["macro_f1"] > best:
                best = metrics["macro_f1"]
                stale = 0
                model.save_pretrained(out/"adapter")
                save_json(out/"validation_candidates.json",candidates)
                save_json(out/"selection.json",dict(metrics=metrics,
                          thresholds=thresholds))
                result = self.val.frame[["chat_id","vertical","target"]].copy()
                result["prediction"] = predictions
                result["raw_prediction"] = raw_predictions
                result.to_csv(out/"validation.csv",index=False)
            else:
                stale += 1
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            patience = c.get("early_stopping_patience",0)
            if patience and stale >= patience:
                save_json(out/"stop.json",dict(reason="validation_plateau",epoch=epoch+1,batches=batches))
                return False
            return True

        if c.get("evaluate_initial",False):
            validate(-1,0,[])

        for epoch in range(c.epochs):
            model.train()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            optimizer.zero_grad(set_to_none=True)
            losses = []
            progress = tqdm(loader,desc=f"SFT epoch {epoch+1}",mininterval=30)
            for i,batch in enumerate(progress):
                labels = batch.pop("labels").cuda()
                batch = {k:v.cuda() for k,v in batch.items()}
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    outputs = model(**batch,use_cache=False,logits_to_keep=c.answer_window+1)
                    loss = completion_loss(outputs.logits,labels)
                (loss/c.accumulation).backward()
                losses.append(loss.item())
                if (i+1)%c.accumulation == 0 or i+1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss=sum(losses[-100:])/len(losses[-100:]),refresh=False)
                if c.get("save_every_batches",0) and (i+1)%c.save_every_batches == 0:
                    model.save_pretrained(out/"last_adapter")
                    save_json(out/"last_progress.json",dict(epoch=epoch+1,batches=i+1))
                if c.get("eval_every_batches",0) and (i+1)%c.eval_every_batches == 0 and i+1 < len(loader):
                    if not validate(epoch,i+1,losses):
                        return
            if not validate(epoch,len(loader),losses):
                return
