import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.pipeline.inference import predict_domain_router


class DomainRouterTests(unittest.TestCase):
    def test_one_expert_per_domain_preserves_input_order(self):
        frame = pd.DataFrame(dict(chat_id=['01', '02', '03'],
                                  vertical=['Services', 'Goods', 'Services']), index=[8, 2, 5])
        calls = []

        def predict(artifact, subset, *args):
            domain = subset.vertical.iloc[0]
            self.assertEqual(subset.vertical.nunique(), 1)
            calls.append((domain, subset.chat_id.tolist()))
            return [(str(chat_id), 2.) for chat_id in subset.chat_id], {domain: .5}

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'router.json'
            path.write_text(json.dumps(dict(kind='domain_router',
                                           experts=dict(Services='s', Goods='g'))), encoding='utf-8')
            with patch('src.pipeline.inference.predict_artifact', side_effect=predict):
                result, cuts = predict_domain_router(path, frame, 8)
        self.assertEqual(result, [('01', 2.), ('02', 2.), ('03', 2.)])
        self.assertEqual(cuts, {'Services': .5, 'Goods': .5})
        self.assertEqual(calls, [('Services', ['01', '03']), ('Goods', ['02'])])

    def test_unknown_domain_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'router.json'
            path.write_text(json.dumps(dict(kind='domain_router', experts={})), encoding='utf-8')
            with self.assertRaises(ValueError):
                predict_domain_router(path, pd.DataFrame(dict(vertical=['Services'])), 8)


if __name__ == '__main__':
    unittest.main()
