import unittest
from src.transforms.price import clean_price, ground_price


class PriceTransformTest(unittest.TestCase):
    def test_grounding_restores_only_unique_source_format(self):
        self.assertEqual(ground_price('12,5К', [{'text': 'Заберу за 12,5к'}]), '12,5к')
        self.assertEqual(ground_price('10000', [{'text': 'За 10 000 заберу'}]), '10 000')
        self.assertEqual(ground_price('100', [{'text': 'За 1000 заберу'}]), 'NONE')
        self.assertEqual(ground_price('1', [{'text': 'За 1 000 заберу'}]), 'NONE')
        self.assertEqual(ground_price('1\u00a0000', [{'text': '1000 или 1 000'}]), 'NONE')

    def test_preserves_currency_case_and_internal_spaces(self):
        self.assertEqual(clean_price("  За максимум 12  500 К?  "),"12  500 К")
        self.assertEqual(clean_price("доллар"),"доллар")
        self.assertEqual(clean_price("триста рублей"),"триста рублей")


if __name__ == "__main__":
    unittest.main()
