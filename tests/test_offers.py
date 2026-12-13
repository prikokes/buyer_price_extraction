import json
import unittest

import pandas as pd
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from src.datasets.offers import OfferDataset
from src.loss.offers import offer_loss
from src.transforms.candidates import price_spans


class OfferTests(unittest.TestCase):
    def test_numeric_and_word_prices_keep_literal_text(self):
        text = 'Возьму за 12,5к или за пятьсот тысяч рублей'
        prices = [text[a:b] for a, b in price_spans(text)]
        self.assertIn('12,5к', prices)
        self.assertIn('пятьсот тысяч рублей', prices)

    def test_long_context_keeps_candidate_and_has_bounded_length(self):
        tokens = ['[UNK]', '[PAD]', '[SEP]', '[ЦЕНА]', '[/ЦЕНА]', '500']
        backend = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token='[UNK]'))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]',
                                            pad_token='[PAD]', sep_token='[SEP]')
        frame = pd.DataFrame([dict(chat_id='01', vertical='Services', target='500',
                                  payload=json.dumps([dict(side=False, text='слово ' * 400 + '500 ' + 'слово ' * 400)]))])
        dataset = OfferDataset(frame, tokenizer, max_length=128, negative_limit=4)
        self.assertEqual(dataset.labels, [1.])
        ids = dataset.examples[0]['input_ids']
        self.assertLessEqual(len(ids), 128)
        self.assertIn(3, ids)
        self.assertIn(4, ids)
        batch, labels = dataset.collate([dataset[0]])
        self.assertEqual(batch['input_ids'].shape[0], 1)
        self.assertEqual(labels.tolist(), [1.])

    def test_positive_class_weight(self):
        score = torch.tensor([0.], requires_grad=True)
        self.assertAlmostEqual(offer_loss(score, torch.ones(1), 2.).item(), 1.38629436)


if __name__ == '__main__':
    unittest.main()
