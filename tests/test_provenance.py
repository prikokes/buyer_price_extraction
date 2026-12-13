import json
from pathlib import Path
import tempfile
import unittest

from src.pipeline.training import validate_training_origin


class ProvenanceTests(unittest.TestCase):
    def test_only_matching_clean_partitions_are_accepted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, weights = root / 'data', root / 'weights'
            data.mkdir()
            weights.mkdir()
            audit = json.dumps(dict(signature=dict(hashes=['train', 'val', 'test'])))
            (data / 'audit.json').write_text(audit, encoding='utf-8')
            (weights / 'data_audit.json').write_text(audit, encoding='utf-8')
            config = dict(decontaminate=True, train_path=str(data / 'train.csv'))
            validate_training_origin(weights, config, data / 'train.csv')
            with self.assertRaises(ValueError):
                validate_training_origin(weights, dict(config, decontaminate=False), data / 'train.csv')
            (weights / 'data_audit.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                validate_training_origin(weights, config, data / 'train.csv')


if __name__ == '__main__':
    unittest.main()
