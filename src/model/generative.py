import torch
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel


def generative_model(backbone, rank, alpha, dropout, target_modules, adapter=None, train_adapter=True, revision=None):
    model = AutoModelForCausalLM.from_pretrained(backbone, dtype=torch.bfloat16,
                                               attn_implementation="sdpa",revision=revision)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=train_adapter)
        if train_adapter:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        return model
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                        target_modules=list(target_modules), task_type="CAUSAL_LM",revision=revision)
    model = get_peft_model(model, config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model
