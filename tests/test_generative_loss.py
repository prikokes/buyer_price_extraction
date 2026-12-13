import unittest
import torch
from src.loss.generative import completion_loss


class CompletionLossTest(unittest.TestCase):
    def test_unobservable_answers_have_zero_finite_loss(self):
        logits = torch.randn(1, 4, 5, requires_grad=True)
        loss = completion_loss(logits, torch.full((1, 7), -100))
        self.assertEqual(loss.item(), 0)
        loss.backward()

    def test_only_completion_is_supervised_with_causal_shift(self):
        labels = torch.tensor([[-100,-100,-100,2,3]])
        logits = torch.zeros(1,4,5)
        logits[0,1,2] = 20
        logits[0,2,3] = 20
        self.assertLess(completion_loss(logits,labels).item(),1e-5)
        logits[0,1,2] = -20
        self.assertGreater(completion_loss(logits,labels).item(),5)


if __name__ == "__main__":
    unittest.main()
