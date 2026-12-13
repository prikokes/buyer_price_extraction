import json
import unittest

import torch

from src.datasets.dialogue import target_occurrences, trim_offsets
from src.datasets.partitions import canonical_dialogue, contaminated_rows
from src.loss import span_loss
import pandas as pd


class SupervisionTests(unittest.TestCase):
    def test_tokenizer_boundary_spaces_are_excluded(self):
        self.assertEqual(trim_offsets(' за 12,5к ', [(0, 0), (0, 3), (3, 10)]),
                         [(0, 0), (1, 3), (4, 9)])

    def test_numeric_substring_and_buyer_preference(self):
        text = 'Размер 100, цена 10. Мой бюджет 10'
        self.assertEqual(target_occurrences(text, '10', [(0, 19), (20, len(text))],
                                            [(20, len(text))]), [(32, 34)])

    def test_missing_target(self):
        self.assertEqual(target_occurrences('Отдам за 100', '10', [(0, 12)], [(0, 12)]), [])

    def test_canonical_keeps_roles_and_prices(self):
        def payload(side, text):
            return json.dumps([dict(side=side, text=text)])
        self.assertEqual(canonical_dialogue(payload(False, 'За  300? ')),
                         canonical_dialogue(payload(False, 'за 300?')))
        left = pd.DataFrame({'payload': [payload(False, 'За 300?'), payload(True, 'За 300?')]})
        right = pd.DataFrame({'payload': [payload(False, 'за 300?')]})
        mask, _ = contaminated_rows(left, right)
        self.assertEqual(mask.tolist(), [True, False])

    def test_ignored_batch_has_zero_finite_loss(self):
        logits = [torch.randn(2, 8, requires_grad=True) for _ in range(2)]
        labels = torch.full((2,), -100)
        loss = span_loss(logits, labels, labels)
        self.assertEqual(loss.item(), 0)
        loss.backward()


if __name__ == '__main__':
    unittest.main()
