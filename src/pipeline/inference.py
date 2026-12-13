import gc
import json
from pathlib import Path
import shutil
import time
import os
import joblib
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from transformers import AutoTokenizer
from src.datasets import DialogueDataset, read_frame, decode
from src.datasets.generative import GenerativeDataset
from src.metrics import evaluate
from src.trainer import predict, calibrate
from src.utils import save_json
from src.utils.validation import validate_submission


def predict_artifact(artifact,frame,batch_size,decode_mode=None,max_length=None,confidence_mode=None):
    artifact=Path(artifact)
    if artifact.suffix == '.json':
        return predict_domain_router(artifact,frame,batch_size,decode_mode,max_length,confidence_mode)
    directory=artifact.parent if artifact.suffix==".pt" else artifact
    if (directory/'router.json').exists():
        return predict_domain_router(directory/'router.json',frame,batch_size,decode_mode,max_length,confidence_mode)
    if (directory/"model.json").exists():
        from src.model.rules import extract_price
        thresholds=directory/'thresholds.json'
        cuts=json.loads(thresholds.read_text(encoding='utf-8')) if thresholds.exists() else {v:0. for v in frame.vertical.unique()}
        return [(extract_price(x),40.) for x in frame.payload],cuts
    if (directory/"model.joblib").exists():
        model=joblib.load(directory/"model.joblib")
        cuts=json.loads((directory/"thresholds.json").read_text(encoding="utf-8"))
        return model.predict_candidates(frame),cuts
    if (directory/"adapter").exists():
        from src.trainer.generative import generate
        from src.trainer.generative_decode import generate_candidates
        c=OmegaConf.load(directory/"config.yaml")
        if decode_mode:
            c.decode_mode=decode_mode
        if confidence_mode:
            c.confidence_mode=confidence_mode
        if max_length:
            c.max_length=max_length
        c.inference_batch_size=min(batch_size,c.get("inference_batch_size",8))
        tokenizer=AutoTokenizer.from_pretrained(directory/"tokenizer",padding_side="left")
        dataset=GenerativeDataset(frame,tokenizer,c.prompt,c.max_length,c.answer_window,training=False)
        model=instantiate(c.model,adapter=str(directory/"adapter"),train_adapter=False).cuda()
        if c.get("decode_mode","greedy")=="forced":
            candidates=generate_candidates(model,tokenizer,dataset,c)
        else:
            candidates=[(text,40.) for text in generate(model,tokenizer,dataset,c)]
        selected=directory/"selection.json"
        cuts=json.loads(selected.read_text(encoding="utf-8"))["thresholds"] if selected.exists() else {v:0. for v in frame.vertical.unique()}
    else:
        checkpoint_path=artifact if artifact.suffix==".pt" else directory/"best.pt"
        checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
        c=checkpoint["config"]
        tokenizer=AutoTokenizer.from_pretrained(directory/"tokenizer")
        model=instantiate(c["model"])
        model.load_state_dict(checkpoint["state_dict"])
        model.cuda()
        if c.get('mode') == 'offer':
            from src.datasets.offers import OfferDataset
            from src.trainer.offers import predict_offers
            dataset=OfferDataset(frame,tokenizer,max_length or c['max_length'])
            candidates=predict_offers(model,dataset,batch_size)
        else:
            dataset=DialogueDataset(frame,tokenizer,max_length or c["max_length"],c["stride"])
            candidates=decode(predict(model,dataset,batch_size),dataset,c["max_answer_tokens"])
        cuts=checkpoint["thresholds"]
        del checkpoint
    del model,dataset
    gc.collect()
    torch.cuda.empty_cache()
    return candidates,cuts


def predict_domain_router(path,frame,batch_size,decode_mode=None,max_length=None,confidence_mode=None):
    path = Path(path)
    settings = json.loads(path.read_text(encoding='utf-8'))
    if settings.get('kind') != 'domain_router':
        raise ValueError('Expected a domain router manifest or a single-model directory.')
    unknown = set(frame.vertical) - set(settings['experts'])
    if unknown:
        raise ValueError(f'No expert for domains: {sorted(unknown)}')
    result, cuts = [None] * len(frame), {}
    for vertical in frame.vertical.unique():
        positions = [i for i, value in enumerate(frame.vertical) if value == vertical]
        subset = frame.iloc[positions].reset_index(drop=True)
        artifact = (path.parent / settings['experts'][vertical]).resolve()
        if artifact == path.parent.resolve():
            raise ValueError('A domain router cannot reference itself.')
        candidates, thresholds = predict_artifact(artifact,subset,batch_size,decode_mode,max_length,confidence_mode)
        if len(candidates) != len(positions):
            raise ValueError(f'Prediction count does not match domain {vertical}.')
        for position, candidate in zip(positions,candidates):
            result[position] = candidate
        cuts[vertical] = settings.get('thresholds',{}).get(vertical,thresholds[vertical])
    return result,cuts


def calibrate_artifact(cfg,frame):
    if 'target' not in frame:
        raise ValueError('Calibration requires a labeled CSV.')
    source=Path(cfg.artifact)
    directory=source.parent if source.suffix in {'.pt','.json'} else source
    candidates,_=predict_artifact(source,frame,cfg.batch_size,cfg.decode_mode,cfg.max_length,cfg.confidence_mode)
    metrics,cuts,predictions=calibrate(frame,candidates)
    out=Path(cfg.output_dir) if cfg.output_dir else directory
    if out.resolve()!=directory.resolve():
        assert directory.resolve() not in out.resolve().parents
        out.mkdir(parents=True,exist_ok=True)
        for name in ("tokenizer","adapter"):
            if (directory/name).exists():
                shutil.copytree(directory/name,out/name,dirs_exist_ok=True)
        for name in ("model.joblib","model.json","config.yaml","data_audit.json"):
            if (directory/name).exists():
                shutil.copy2(directory/name,out/name)
    router = source if source.suffix == '.json' else directory / 'router.json'
    if router.exists():
        settings = json.loads(router.read_text(encoding='utf-8'))
        settings['experts'] = {v: Path(os.path.relpath((directory / artifact).resolve(),out.resolve())).as_posix()
                               for v,artifact in settings['experts'].items()}
        settings['thresholds'] = cuts
        save_json(out / 'router.json',settings)
    elif (directory/"adapter").exists():
        c=OmegaConf.load(directory/"config.yaml")
        if cfg.decode_mode:
            c.decode_mode=cfg.decode_mode
        if cfg.confidence_mode:
            c.confidence_mode=cfg.confidence_mode
        if cfg.max_length:
            c.max_length=cfg.max_length
        c.output_dir=str(out)
        OmegaConf.save(c,out/"config.yaml")
    elif (directory/"model.joblib").exists() or (directory/'model.json').exists():
        save_json(out/"thresholds.json",cuts)
    else:
        checkpoint_path=source if source.suffix==".pt" else directory/"best.pt"
        checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
        checkpoint["thresholds"]=cuts
        torch.save(checkpoint,out/"best.pt")
    save_json(out/"selection.json",dict(metrics=metrics,thresholds=cuts))
    save_json(out/"validation_candidates.json",candidates)
    result=frame[["chat_id","vertical","target"]].copy()
    result["prediction"]=predictions
    result.to_csv(out/"validation.csv",index=False)
    print(metrics,flush=True)


def run_inference(cfg):
    torch.set_num_threads(8)
    started = time.perf_counter()
    if cfg.mode=="download":
        from src.utils.artifacts import download_weights
        download_weights(cfg.weights_manifest)
        return
    if cfg.mode=="validate":
        print(validate_submission(cfg.input_path,cfg.output_path,cfg.report_path))
        return
    if cfg.mode=="evaluate":
        truth=read_frame(cfg.input_path)
        answers=read_frame(cfg.output_path)
        assert truth.chat_id.is_unique and answers.chat_id.is_unique
        assert set(truth.chat_id)==set(answers.chat_id)
        merged=truth.merge(answers,on="chat_id",validate="one_to_one")
        print(evaluate(merged,merged.target_price.to_list()))
        return
    frame=read_frame(cfg.input_path)
    if cfg.mode=="calibrate":
        calibrate_artifact(cfg,frame)
        return
    artifact=Path(cfg.artifact)
    if not artifact.exists():
        raise FileNotFoundError(f'Missing artifact: {artifact}. Run python inference.py mode=download first.')
    candidates,cuts=predict_artifact(artifact,frame,cfg.batch_size,cfg.decode_mode,cfg.max_length,cfg.confidence_mode)
    if cfg.candidates_path:
        save_json(cfg.candidates_path,candidates)
    predictions=[text if score>cuts[v] else "NONE" for (text,score),v in zip(candidates,frame.vertical)]
    result=frame[["chat_id"]].copy()
    result["target_price"]=predictions
    Path(cfg.output_path).parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(cfg.output_path,index=False)
    report=validate_submission(cfg.input_path,cfg.output_path,cfg.report_path)
    report['artifact'] = str(artifact)
    report['elapsed_seconds'] = time.perf_counter() - started
    report['peak_vram_gb'] = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.
    if "target" in frame:
        report["metrics"]=evaluate(frame,predictions)
    save_json(cfg.report_path,report)
    print(report,flush=True)
