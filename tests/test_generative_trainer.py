import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd
import torch
from omegaconf import OmegaConf

from src.trainer.generative import GenerativeTrainer


class InitialValidationTest(unittest.TestCase):
    def test_initial_adapter_is_selected_without_training(self):
        model = MagicMock()
        model.cuda.return_value = model
        model.parameters.side_effect = lambda: iter([torch.nn.Parameter(torch.zeros(1))])
        tokenizer = MagicMock(pad_token_id=0)
        frame = pd.DataFrame(dict(chat_id=['01','02'], vertical=['Services']*2,
                                  target=['100','NONE']))
        with TemporaryDirectory() as directory:
            cfg = OmegaConf.create(dict(output_dir=directory, batch_size=1,
                accumulation=1, learning_rate=1e-5, weight_decay=0., epochs=0,
                warmup_ratio=0., evaluate_initial=True, decode_mode='forced'))
            with patch('src.trainer.generative_decode.generate_candidates',
                       return_value=([('100',1.),('100',-1.)],['100','100'])), \
                 patch('torch.cuda.max_memory_reserved',return_value=0):
                GenerativeTrainer(model,tokenizer,[{}],SimpleNamespace(frame=frame),cfg).train_model()
            out = Path(directory)
            self.assertEqual(json.loads((out/'selection.json').read_text())['metrics']['macro_f1'],1.)
            self.assertIsNone(json.loads((out/'history.json').read_text())[0]['loss'])
            self.assertEqual(pd.read_csv(out/'validation.csv',keep_default_na=False).prediction.tolist(),['100','NONE'])
            model.save_pretrained.assert_called_once_with(out/'adapter')


if __name__ == '__main__':
    unittest.main()
