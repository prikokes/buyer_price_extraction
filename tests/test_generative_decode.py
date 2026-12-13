import unittest
import torch
from src.trainer.generative_decode import completion_margin
from src.utils import configure_environment
configure_environment()


class MarginTest(unittest.TestCase):
    def test_presence_confidence_is_independent_of_price_length(self):
        import math
        first = torch.tensor([[0., math.log(3), math.log(2)]])
        margin = completion_margin([first], torch.tensor([[2]]), 1, [0], mode='presence')
        longer = completion_margin([first, torch.randn(1, 3)], torch.tensor([[2, 0]]),
                                   1, [0], mode='presence')
        self.assertAlmostEqual(margin[0], 0., places=6)
        self.assertEqual(margin, longer)

    def test_generation_exposes_unmasked_logits(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=16,
                                intermediate_size=32,num_hidden_layers=1,
                                num_attention_heads=2,num_key_value_heads=1,
                                eos_token_id=2,pad_token_id=0)).eval()
        tokens = torch.tensor([[1,3]])
        output = model.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),
                                max_new_tokens=2,min_new_tokens=1,do_sample=False,
                                suppress_tokens=[5],logits_to_keep=1,
                                output_logits=True,output_scores=True,return_dict_in_generate=True)
        self.assertTrue(torch.isfinite(output.logits[0][:,5]).all())
        self.assertTrue(torch.isneginf(output.scores[0][:,5]).all())

    def test_raw_none_probability_and_eos_cutoff(self):
        first = torch.full((2,5),-5.)
        first[0,1],first[0,4] = 4.,2.
        first[1,1],first[1,4] = 0.,4.
        eos = torch.full((2,5),-5.)
        eos[:,0] = 8.
        after_eos = torch.full((2,5),1000.)
        after_eos[:,0] = -1000.
        tokens = torch.tensor([[1,0,0],[1,0,0]])
        margins = completion_margin([first,eos,after_eos],tokens,4,[0])
        self.assertAlmostEqual(margins[0],2.,places=3)
        self.assertAlmostEqual(margins[1],-4.,places=3)


if __name__ == "__main__":
    unittest.main()
