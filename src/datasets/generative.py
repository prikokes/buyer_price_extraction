import torch
from torch.utils.data import Dataset
from src.transforms import dialogue


class GenerativeDataset(Dataset):
    def __init__(self, frame, tokenizer, prompt, max_length, answer_window=64, training=True):
        self.items = []
        self.frame = frame
        self.unavailable_targets = 0
        for row in frame.itertuples():
            messages = [{"role": "system", "content": prompt},
                        {"role": "user", "content": dialogue(row.payload, row.vertical)}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(text, add_special_tokens=False)
            answer = getattr(row, 'target', 'NONE')
            target = tokenizer.encode(answer + tokenizer.eos_token,
                                      add_special_tokens=False) if training else []
            target = target[:answer_window-1]
            limit = max_length - max(len(target), answer_window)
            if len(ids) > limit:
                ids = ids[:128] + ids[-(limit-128):]
            visible = not training or answer == 'NONE' or answer in tokenizer.decode(ids, skip_special_tokens=True)
            self.unavailable_targets += not visible
            labels = target if visible else [-100] * len(target)
            self.items.append((ids + target, [-100]*len(ids) + labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class GenerativeCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, items):
        length = max(len(ids) for ids,_ in items)
        ids, mask, labels = [], [], []
        for tokens, target in items:
            pad = length-len(tokens)
            ids.append([self.pad_id]*pad+tokens)
            mask.append([0]*pad+[1]*len(tokens))
            labels.append([-100]*pad+target)
        mask = torch.tensor(mask)
        return dict(input_ids=torch.tensor(ids), attention_mask=mask,
                    position_ids=(mask.cumsum(-1)-1).clamp(min=0), labels=torch.tensor(labels))
