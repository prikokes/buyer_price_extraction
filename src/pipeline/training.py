import logging
import json
from pathlib import Path
import joblib
import torch
from hydra.utils import instantiate
from transformers import AutoTokenizer
from omegaconf import OmegaConf
from src.datasets import DialogueDataset, read_frame
from src.datasets.generative import GenerativeDataset
from src.trainer import Trainer, calibrate
from src.trainer.generative import GenerativeTrainer
from src.metrics import evaluate
from src.utils import seed_everything, save_json


def training_frame(path,cfg):
    frame=read_frame(path)
    vertical=cfg.get("vertical")
    return frame.loc[frame.vertical.eq(vertical)].reset_index(drop=True) if vertical else frame


def validate_training_origin(directory, config, train_path):
    previous_audit = Path(directory) / 'data_audit.json'
    current_audit = train_path.parent / 'audit.json'
    if (not previous_audit.exists() or
            json.loads(previous_audit.read_text(encoding='utf-8')) !=
            json.loads(current_audit.read_text(encoding='utf-8'))):
        raise ValueError('Weights must originate from the same cleaned partitions.')
    if (not config.get('decontaminate', False) or
            Path(config['train_path']).resolve() != train_path.resolve()):
        raise ValueError('Weights have no clean-training provenance.')


def train_encoder(cfg):
    logging.getLogger(__name__).info('Training %s -> %s', cfg.model.backbone, cfg.output_dir)
    seed_everything(cfg.seed)
    import torch
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.backbone, revision=cfg.model.get('revision'))
    train = DialogueDataset(training_frame(cfg.train_path,cfg), tokenizer, cfg.max_length, cfg.stride)
    val = DialogueDataset(training_frame(cfg.val_path,cfg), tokenizer, cfg.max_length, cfg.stride)
    print(f'Windows: train={len(train)}, val={len(val)}; unaligned targets={train.unaligned}', flush=True)
    model = instantiate(cfg.model)
    if cfg.initial_checkpoint:
        checkpoint = torch.load(cfg.initial_checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        cfg.initial_epoch = checkpoint.get('global_epoch', cfg.get('initial_epoch', 0))
        del checkpoint
    Trainer(model, tokenizer, train, val, cfg).train_model()

def train_generative(cfg):
    logging.getLogger(__name__).info('Training %s -> %s', cfg.model.backbone, cfg.output_dir)
    torch.set_num_threads(8)
    seed_everything(cfg.seed)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.backbone, revision=cfg.model.get('revision'), padding_side='left')
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train = training_frame(cfg.train_path,cfg)
    val = training_frame(cfg.val_path,cfg)
    if cfg.limit_train:
        train = train.iloc[:cfg.limit_train]
    if cfg.limit_val:
        val = val.iloc[:cfg.limit_val]
    train = GenerativeDataset(train, tokenizer, cfg.prompt, cfg.max_length, cfg.answer_window)
    val = GenerativeDataset(val, tokenizer, cfg.prompt, cfg.max_length, cfg.answer_window, training=False)
    print(f'Unobservable training targets ignored: {train.unavailable_targets}', flush=True)
    model = instantiate(cfg.model)
    model.print_trainable_parameters()
    GenerativeTrainer(model, tokenizer, train, val, cfg).train_model()

def train_candidate(cfg):
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = instantiate(cfg.model).fit(training_frame(cfg.train_path,cfg))
    frame = training_frame(cfg.val_path,cfg)
    candidates = model.predict_candidates(frame)
    metrics, thresholds, predictions = calibrate(frame, candidates)
    save_json(out / 'metrics.json', metrics)
    save_json(out / 'thresholds.json', thresholds)
    save_json(out / 'candidates.json', candidates)
    joblib.dump(model, out / 'model.joblib')
    print(metrics, flush=True)


def train_rules(cfg):
    from src.model.rules import extract_price
    frame=read_frame(cfg.val_path)
    metrics=evaluate(frame,[extract_price(x) for x in frame.payload])
    save_json(Path(cfg.output_dir)/"metrics.json",metrics)
    save_json(Path(cfg.output_dir)/"model.json",{"kind":"rules"})
    print(metrics)


def train_offer(cfg):
    from src.datasets.offers import OfferDataset
    from src.trainer.offers import OfferTrainer
    seed_everything(cfg.seed)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.backbone, revision=cfg.model.get('revision'))
    train = OfferDataset(training_frame(cfg.train_path, cfg), tokenizer, cfg.max_length,
                         cfg.negative_limit, cfg.seed)
    val = OfferDataset(training_frame(cfg.val_path, cfg), tokenizer, cfg.max_length)
    print(f'Offer examples: train={len(train)}, val={len(val)}', flush=True)
    coverage = {}
    for split, dataset in [('train', train), ('validation', val)]:
        covered = {row for row, label in zip(dataset.mapping, dataset.labels) if label}
        coverage[split] = {vertical: dict(positive=int(group.target.ne('NONE').sum()),
                                         covered=sum(i in covered for i in group.index))
                           for vertical, group in dataset.frame.groupby('vertical')}
    save_json(Path(cfg.output_dir) / 'candidate_coverage.json', coverage)
    model = instantiate(cfg.model)
    if cfg.initial_checkpoint:
        checkpoint = torch.load(cfg.initial_checkpoint, map_location='cpu', weights_only=False)
        if checkpoint['config'].get('mode') == 'offer':
            model.load_state_dict(checkpoint['state_dict'])
        else:
            weights = {k.removeprefix('encoder.'): v for k, v in checkpoint['state_dict'].items()
                       if k.startswith('encoder.')}
            model.encoder.load_state_dict(weights)
            del weights
        del checkpoint
    OfferTrainer(model, tokenizer, train, val, cfg).train_model()


def run_train(cfg):
    if cfg.get('decontaminate', True):
        from src.datasets.partitions import prepare_partitions
        train_path, val_path = prepare_partitions(cfg.train_path, cfg.val_path,
                                                  cfg.get('test_path', 'data/test.csv'),
                                                  cfg.get('clean_data_dir', 'data/clean'),
                                                  cfg.get('overlap_threshold', 0.97))
        if cfg.get('initial_checkpoint'):
            checkpoint = torch.load(cfg.initial_checkpoint, map_location='cpu', weights_only=False)
            validate_training_origin(Path(cfg.initial_checkpoint).parent, checkpoint['config'], train_path)
            del checkpoint
        if cfg.model.get('adapter'):
            directory = Path(cfg.model.adapter).parent
            previous = OmegaConf.load(directory / 'config.yaml')
            validate_training_origin(directory, previous, train_path)
            if (previous.model.backbone != cfg.model.backbone or
                    previous.model.get('revision') != cfg.model.get('revision')):
                raise ValueError('Adapter backbone and revision must match the clean run.')
        cfg.train_path, cfg.val_path = str(train_path), str(val_path)
        OmegaConf.update(cfg, 'decontaminate', True, force_add=True)
        import shutil
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(train_path.parent / 'audit.json', out / 'data_audit.json')
    from src.model.domains import fit_domain_router
    handlers={"encoder":train_encoder,"generative":train_generative,
              "candidate":train_candidate,"rules":train_rules,"offer":train_offer,
              "router":fit_domain_router}
    handlers[cfg.mode](cfg)
