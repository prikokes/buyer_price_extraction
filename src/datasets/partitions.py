import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from .dialogue import read_frame
from src.utils import save_json


def canonical_dialogue(payload):
    messages = json.loads(payload)
    return json.dumps([(bool(m['side']), re.sub(r'\s+', ' ', m['text']).strip().casefold())
                       for m in messages], ensure_ascii=False)


def contaminated_rows(left, right, threshold=0.97):
    """Detect duplicates using dialogue text only; labels are never consulted."""
    left_keys = [canonical_dialogue(p) for p in left.payload]
    right_keys = [canonical_dialogue(p) for p in right.payload]
    right_set = set(right_keys)
    exact = np.array([key in right_set for key in left_keys])
    vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), min_df=1,
                                 max_features=200000, dtype=np.float32)
    vectors = vectorizer.fit_transform(left_keys + right_keys)
    index = NearestNeighbors(n_neighbors=1, metric='cosine', algorithm='brute', n_jobs=4)
    index.fit(vectors[len(left):])
    similarities = []
    for start in range(0, len(left), 128):
        distances, _ = index.kneighbors(vectors[start:min(start + 128, len(left))])
        similarities.extend((1 - distances[:, 0]).tolist())
    near = np.asarray(similarities) >= threshold
    return exact | near, dict(exact=int(exact.sum()), near_only=int((near & ~exact).sum()))


def prepare_partitions(train_path, val_path, test_path, directory, threshold=0.97):
    directory = Path(directory)
    paths = [Path(p) for p in (train_path, val_path, test_path)]
    signature = dict(version=1, threshold=threshold,
                     hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
    report_path = directory / 'audit.json'
    if (report_path.exists() and (directory / 'train.csv').exists() and (directory / 'val.csv').exists()
            and json.loads(report_path.read_text(encoding='utf-8')).get('signature') == signature):
        return directory / 'train.csv', directory / 'val.csv'
    train, val, test = [read_frame(p) for p in paths]
    # Test text is used solely to exclude overlapping labeled examples.
    val_mask, val_report = contaminated_rows(val, test, threshold)
    import pandas as pd
    train_mask, train_report = contaminated_rows(train, pd.concat([val, test], ignore_index=True), threshold)
    directory.mkdir(parents=True, exist_ok=True)
    train.loc[~train_mask].to_csv(directory / 'train.csv', index=False)
    val.loc[~val_mask].to_csv(directory / 'val.csv', index=False)
    save_json(report_path, dict(signature=signature, train=train_report, validation=val_report,
                               train_removed=train.loc[train_mask, 'chat_id'].tolist(),
                               validation_removed=val.loc[val_mask, 'chat_id'].tolist(),
                               train_rows=int((~train_mask).sum()), validation_rows=int((~val_mask).sum())))
    return directory / 'train.csv', directory / 'val.csv'
