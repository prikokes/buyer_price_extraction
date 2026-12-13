import unittest
from types import SimpleNamespace
import numpy as np
from src.datasets import decode, collate_dialogues
import torch


class DecodeTest(unittest.TestCase):
    def test_answer_cannot_cross_messages(self):
        data = SimpleNamespace(texts=["100\n200"], mapping=[0],
                               offsets=[[(0,0),(0,3),(4,7),(0,0)]],
                               ranges=[[(0,3),(4,7)]])
        logits = [(np.array([0,10,9,-100]), np.array([0,8,10,-100]))]
        self.assertEqual(decode(logits, data)[0][0], "200")

    def test_dynamic_padding_keeps_labels(self):
        item = ({"input_ids": torch.arange(16),
                 "attention_mask": torch.tensor([1]*9+[0]*7)}, torch.tensor([4,5]))
        batch, labels = collate_dialogues([item])
        self.assertEqual(tuple(batch["input_ids"].shape), (1,16))
        self.assertEqual(labels.tolist(), [[4,5]])


if __name__ == "__main__":
    unittest.main()
