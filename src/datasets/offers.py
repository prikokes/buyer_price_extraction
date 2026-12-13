import json
import random

import torch
from torch.utils.data import Dataset

from src.transforms import dialogue
from src.transforms.candidates import price_spans


class OfferDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length=512, negative_limit=None, seed=42):
        self.frame, self.tokenizer = frame, tokenizer
        self.examples, self.mapping, self.values, self.labels = [], [], [], []
        randomizer = random.Random(seed)
        for row_id, row in enumerate(frame.itertuples()):
            text = dialogue(row.payload, row.vertical)
            position, candidates = len(row.vertical) + 1, []
            for message in json.loads(row.payload):
                position += len('Продавец: ' if message['side'] else 'Покупатель: ')
                for a, b in price_spans(message['text']):
                    candidates.append((position + a, position + b, message['side']))
                position += len(message['text']) + 1
            target = getattr(row, 'target', 'NONE')
            if negative_limit is not None:
                positive = [c for c in candidates if text[c[0]:c[1]] == target]
                negative = [c for c in candidates if text[c[0]:c[1]] != target]
                randomizer.shuffle(negative)
                # Include both format confusions and unrelated amounts.
                overlapping = [c for c in negative if any(c[0] < p[1] and p[0] < c[1] for p in positive)]
                selected = overlapping[:negative_limit // 2]
                selected.extend(c for c in negative if c not in selected)
                candidates = sorted(positive, key=lambda c: c[2])[:1] + selected[:negative_limit]
            for start, end, _ in candidates:
                value = text[start:end]
                marked = text[:start] + ' [ЦЕНА] ' + value + ' [/ЦЕНА] ' + text[end:]
                prefix = tokenizer.encode(f'Категория: {row.vertical}\nФрагмент: {value}\n'
                                          'Максимальная предложенная или приемлемая цена покупателя?\n',
                                          add_special_tokens=False)
                if len(prefix) + 32 >= max_length:
                    continue
                encoded = tokenizer(marked, add_special_tokens=False, return_offsets_mapping=True)
                ids = encoded['input_ids']
                budget = max_length - len(prefix) - tokenizer.num_special_tokens_to_add() - 3
                if len(ids) > budget:
                    center = next(i for i, (a, b) in enumerate(encoded['offset_mapping']) if b > start)
                    edge = min(40, budget // 6)
                    middle = budget - edge * 2
                    left = max(0, min(center - middle // 2, len(ids) - middle))
                    ids = ids[:edge] + [tokenizer.sep_token_id] + ids[left:left + middle] + [tokenizer.sep_token_id] + ids[-edge:]
                bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
                eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id
                ids = ([bos] if bos is not None else []) + prefix + [tokenizer.sep_token_id] + ids + [eos]
                inputs = dict(input_ids=ids[:max_length], attention_mask=[1] * min(len(ids), max_length))
                self.examples.append(inputs)
                self.mapping.append(row_id)
                self.values.append(value)
                self.labels.append(float(value == target and target != 'NONE'))

    def __len__(self):
        return len(self.mapping)

    def __getitem__(self, index):
        return self.examples[index], self.labels[index]

    def collate(self, items):
        inputs, labels = zip(*items)
        length = ((max(len(x['input_ids']) for x in inputs) + 7) // 8) * 8
        ids = torch.full((len(inputs), length), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, example in enumerate(inputs):
            size = len(example['input_ids'])
            ids[i, :size] = torch.tensor(example['input_ids'])
            mask[i, :size] = 1
        batch = dict(input_ids=ids, attention_mask=mask)
        return batch, torch.tensor(labels)
