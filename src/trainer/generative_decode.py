import json
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from src.datasets.generative import GenerativeCollator
from src.transforms.price import ground_price


def completion_margin(logits, tokens, none_id, eos_ids, mode='sequence'):
    if mode == 'presence':
        first = logits[0].float().clone()
        null = first[:, none_id].clone()
        first[:, none_id] = -torch.inf
        return (torch.logsumexp(first, dim=-1) - null).cpu().tolist()
    score = torch.zeros(tokens.shape[0],device=tokens.device)
    alive = torch.ones_like(score,dtype=torch.bool)
    null = F.log_softmax(logits[0].float(),dim=-1)[:,none_id]
    for i,step in enumerate(logits):
        log_probs = F.log_softmax(step.float(),dim=-1)
        score += log_probs.gather(1,tokens[:,i,None]).squeeze(1)*alive
        for eos in eos_ids:
            alive &= tokens[:,i].ne(eos)
    return (score-null).cpu().tolist()


@torch.inference_mode()
def generate_candidates(model,tokenizer,dataset,cfg,return_raw=False):
    model.eval()
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()
    none_id = tokenizer.encode("NONE",add_special_tokens=False)[0]
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids,int) else list(eos_ids)
    candidates, raw_answers = [], []
    loader = DataLoader(dataset,batch_size=cfg.inference_batch_size,
                        collate_fn=GenerativeCollator(tokenizer.pad_token_id))
    for batch in tqdm(loader,desc="Price candidates",mininterval=30):
        batch.pop("labels")
        batch.pop("position_ids")
        inputs = {k:v.cuda() for k,v in batch.items()}
        outputs = model.generate(**inputs,max_new_tokens=cfg.max_new_tokens,min_new_tokens=1,
                                 do_sample=False,use_cache=True,logits_to_keep=1,pad_token_id=tokenizer.pad_token_id,
                                 suppress_tokens=[none_id],return_dict_in_generate=True,output_logits=True)
        tokens = outputs.sequences[:,inputs["input_ids"].shape[1]:]
        margins = completion_margin(outputs.logits,tokens,none_id,eos_ids,cfg.get('confidence_mode','sequence'))
        answers = tokenizer.batch_decode(tokens,skip_special_tokens=True)
        start = len(candidates)
        for answer,margin,row in zip(answers,margins,dataset.frame.iloc[start:].itertuples()):
            raw_answers.append(answer)
            messages = json.loads(row.payload)
            answer = ground_price(answer, messages)
            valid = answer != 'NONE'
            candidates.append((answer,float(margin)) if valid else ("NONE",-1e9))
    return (candidates,raw_answers) if return_raw else candidates
