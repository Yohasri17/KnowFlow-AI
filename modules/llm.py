# modules/llm.py
# Loads the open-source LLM and generates answers.
 
import torch
import torch.nn.functional as F
from transformers import TextStreamer, pipeline
 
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
 
 
class LiveText(TextStreamer):
    """Passes the answer to on_text(...) word by word while the LLM is writing it."""
 
    def __init__(self, tokenizer, on_text):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self.on_text = on_text
        self.text = ""
 
    def on_finalized_text(self, text, stream_end=False):
        self.text += text
        self.on_text(self.text)
 
 
def generate_answer(llm, messages, on_text=None):
    """Send chat messages to the LLM and return only its reply text."""
    streamer = LiveText(llm.tokenizer, on_text) if on_text else None
    output = llm(
        messages,
        max_new_tokens=config.MAX_NEW_TOKENS,
        streamer=streamer,
        do_sample=False,  # same question -> same answer (no randomness)
    )
    # output holds the whole conversation; the last message is the AI's reply
    return output[0]["generated_text"][-1]["content"].strip()
 