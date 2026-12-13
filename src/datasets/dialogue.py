import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from src.transforms import dialogue


def read_frame(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def trim_offsets(text, offsets):
    result = []
    for left, right in offsets:
        while left < right and text[left].isspace():
            left += 1
        while left < right and text[right - 1].isspace():
            right -= 1
        result.append((left, right) if left < right else (0, 0))
    return result


def target_occurrences(text, target, ranges, buyer_ranges):
    positions = []
    pos = text.find(target)
    while pos >= 0:
        end = pos + len(target)
        inside_number = (target[0].isdigit() and pos > 0 and text[pos - 1].isdigit()) or (
            target[-1].isdigit() and end < len(text) and text[end].isdigit())
        if not inside_number and any(a <= pos < end <= b for a, b in ranges):
            positions.append((pos, end))
        pos = text.find(target, pos + 1)
    buyers = [span for span in positions if any(a <= span[0] < span[1] <= b for a, b in buyer_ranges)]
    return buyers or positions


class DialogueDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length=512, stride=128):
        self.frame = frame
        self.texts = [dialogue(r.payload, r.vertical) for r in frame.itertuples()]
        self.ranges = []
        self.buyer_ranges = []
        for row in frame.itertuples():
            position = len(row.vertical) + 1
            ranges = []
            buyers = []
            for message in json.loads(row.payload):
                prefix = "Продавец: " if message["side"] else "Покупатель: "
                start = position + len(prefix)
                end = start + len(message["text"])
                ranges.append((start, end))
                if not message['side']:
                    buyers.append((start, end))
                position = end + 1
            self.ranges.append(ranges)
            self.buyer_ranges.append(buyers)
        encoded = tokenizer(self.texts, max_length=max_length, truncation=True,
                            stride=stride, return_overflowing_tokens=True,
                            return_offsets_mapping=True, padding="max_length")
        self.mapping = encoded.pop("overflow_to_sample_mapping")
        self.offsets = [trim_offsets(self.texts[row], offsets) for row, offsets in
                        zip(self.mapping, encoded.pop('offset_mapping'))]
        self.encoded = encoded
        self.labels = []
        self.unaligned = 0
        spans = []
        for i, row in enumerate(frame.itertuples()):
            target = getattr(row, "target", "NONE")
            occurrences = [] if target == 'NONE' else target_occurrences(
                self.texts[i], target, self.ranges[i], self.buyer_ranges[i])
            spans.append(occurrences)
            self.unaligned += target != 'NONE' and not occurrences
        for k, row_id in enumerate(self.mapping):
            target = frame.iloc[row_id].get("target", "NONE")
            offsets = self.offsets[k]
            labels = (0, 0)
            if target != "NONE":
                labels = (-100, -100) if not spans[row_id] else (0, 0)
                for pos, finish in spans[row_id]:
                    starts = [i for i, (a,b) in enumerate(offsets) if a == pos and b > a]
                    ends = [i for i, (a,b) in enumerate(offsets) if b == finish and b > a]
                    if starts and ends:
                        labels = (starts[0], ends[0])
                        break
                    if any(a <= pos < b or a < finish <= b for a, b in offsets):
                        labels = (-100, -100)
            self.labels.append(labels)

    def __len__(self):
        return len(self.mapping)

    def __getitem__(self, i):
        return {k: torch.tensor(v[i]) for k,v in self.encoded.items()}, torch.tensor(self.labels[i])


def decode(logits, dataset, max_answer_tokens=24):
    candidates = [("NONE", -1e9) for _ in dataset.texts]
    for k, (start, end) in enumerate(logits):
        row = dataset.mapping[k]
        offsets = dataset.offsets[k]
        null = start[0] + end[0]
        best = ("NONE", -1e9)
        for a in np.argsort(start)[-20:]:
            if a == 0 or offsets[a][1] == 0:
                continue
            for b in range(a, min(a + max_answer_tokens, len(end))):
                if offsets[b][1] == 0:
                    continue
                if not any(left <= offsets[a][0] < offsets[b][1] <= right
                           for left, right in dataset.ranges[row]):
                    continue
                score = float(start[a] + end[b] - null)
                if score > best[1]:
                    best = (dataset.texts[row][offsets[a][0]:offsets[b][1]], score)
        if best[1] > candidates[row][1]:
            candidates[row] = best
    return candidates


def collate_dialogues(items):
    batch = {key: torch.stack([x[0][key] for x in items]) for key in items[0][0]}
    length = int(batch["attention_mask"].sum(-1).max())
    length = min(((length + 7) // 8) * 8, batch["input_ids"].shape[1])
    batch = {key: value[:, :length] for key, value in batch.items()}
    return batch, torch.stack([x[1] for x in items])
