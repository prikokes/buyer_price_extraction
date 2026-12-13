import os
import json
import random
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def configure_environment():
    import sys
    from .logging import setup_console_logging
    root = Path(__file__).resolve().parents[2]
    logs = root / "logs"
    logs.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("PRICE_PIPELINE_LOG_DIR",str(logs))
    setup_console_logging(logs)
    local_deps = Path(__file__).resolve().parents[2] / ".deps"
    if local_deps.exists():
        sys.path.insert(0, str(local_deps))
    cache = Path(__file__).resolve().parents[2] / ".cache"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(cache / "numba"))
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
