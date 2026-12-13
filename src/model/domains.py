import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from src.datasets import read_frame
from src.metrics import evaluate
from src.utils import save_json


def fit_domain_router(cfg):
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = read_frame(cfg.val_path)
    if set(cfg.experts) != set(frame.vertical.unique()):
        raise ValueError('Specify exactly one expert for each validation domain.')
    audit = json.loads((out / 'data_audit.json').read_text(encoding='utf-8'))
    predictions, experts = {}, {}
    for vertical, artifact in cfg.experts.items():
        directory = Path(artifact)
        origin = json.loads((directory / 'data_audit.json').read_text(encoding='utf-8'))
        if origin != audit:
            raise ValueError(f'Expert {vertical} uses different partitions.')
        reference = frame.loc[frame.vertical.eq(vertical)].set_index('chat_id')
        observed = read_frame(directory / 'validation.csv')
        observed = observed.loc[observed.vertical.eq(vertical)].set_index('chat_id')
        if not observed.index.is_unique or set(observed.index) != set(reference.index):
            raise ValueError(f'Validation IDs do not match for {vertical}.')
        observed = observed.loc[reference.index]
        if not observed.target.equals(reference.target):
            raise ValueError(f'Validation targets do not match for {vertical}.')
        predictions.update(observed.prediction.to_dict())
        experts[vertical] = Path(os.path.relpath(directory.resolve(), out.resolve())).as_posix()
    answers = [predictions[chat_id] for chat_id in frame.chat_id]
    metrics = evaluate(frame, answers)
    save_json(out / 'router.json', dict(kind='domain_router', experts=experts))
    save_json(out / 'selection.json', dict(metrics=metrics, experts=experts))
    result = frame[['chat_id', 'vertical', 'target']].copy()
    result['prediction'] = answers
    result.to_csv(out / 'validation.csv', index=False)
    OmegaConf.save(cfg, out / 'config.yaml', resolve=True)
    print(metrics, flush=True)
