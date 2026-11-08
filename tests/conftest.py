import os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".hf_cache"))
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM

DEV_MODEL = "HuggingFaceTB/SmolLM2-135M"


def make_model(kind):
    torch.manual_seed(0)
    if kind == "smollm2-135m":
        return AutoModelForCausalLM.from_pretrained(DEV_MODEL, dtype=torch.float32).eval()
    if kind == "tiny-olmo2":  # covers the post-norm (reordered) block used by OLMo-2 1B / FlexOlmo
        cfg = Olmo2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                          num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=128)
        return Olmo2ForCausalLM(cfg).eval()
    raise ValueError(kind)


@pytest.fixture(params=["smollm2-135m", "tiny-olmo2"])
def model_kind(request):
    return request.param


def rand_batch(vocab, B=2, T=24, seed=0, ragged=True):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (B, T), generator=g)
    attn = torch.ones(B, T, dtype=torch.long)
    if ragged:
        for b in range(1, B):
            attn[b, T - 3 * b:] = 0
    return ids, attn
