import unittest
import pandas as pd
from src.metrics import evaluate


class MetricTest(unittest.TestCase):
    def test_exact_match_and_none(self):
        frame = pd.DataFrame({"vertical": ["Goods"] * 5,
                              "target": ["13 тысяч", "NONE", "8.5к", "шесть сотен", "NONE"]})
        predictions = ["13 тысяч", "1 лям", "8к", "NONE", "NONE"]
        self.assertAlmostEqual(evaluate(frame, predictions)["macro_f1"], 1/3)

    def test_macro_weights_categories_equally(self):
        frame = pd.DataFrame({"vertical": ["Goods", "Goods", "Services"],
                              "target": ["100", "100", "200"]})
        self.assertEqual(evaluate(frame, ["100", "100", "NONE"])["macro_f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
