# modules/llm.py
# Loads the open-source LLM and generates answers.
 
import torch
import torch.nn.functional as F
from transformers import pipeline
 
import config
 
 
class FastLinear(torch.nn.Module):
    """Same layer, same weights, but reads long prompts much faster.
 
    The model is stored in 16-bit numbers to save memory, but many server CPUs
    are very slow at reading a long prompt that way. So for the prompt we do the
    maths in 32-bit. One layer is converted at a time, so memory stays low.
    """
 
    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.bias = layer.bias
 
    def forward(self, x):
        if x.shape[1] == 1:  # writing the answer, one word piece at a time
            return F.linear(x, self.weight, self.bias)
        bias = None if self.bias is None else self.bias.float()
        return F.linear(x.float(), self.weight.float(), bias).to(x.dtype)
 
 
def make_fast(model):
    """Swap the model's big layers for the faster version above."""
    for layer in model.model.layers:
        for part in (layer.self_attn, layer.mlp):
            for name, child in list(part.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(part, name, FastLinear(child))
 
 
def get_llm():
    """Load the text-generation model (downloads ~1 GB the first time)."""
    llm = pipeline("text-generation", model=config.LLM_MODEL, dtype=torch.bfloat16)
    make_fast(llm.model)
    return llm
 
 
def generate_answer(llm, messages):
    """Send chat messages to the LLM and return only its reply text."""
    output = llm(
        messages,
        max_new_tokens=config.MAX_NEW_TOKENS,
        do_sample=False,  # same question -> same answer (no randomness)
    )
    # output holds the whole conversation; the last message is the AI's reply
    return output[0]["generated_text"][-1]["content"].strip()
 