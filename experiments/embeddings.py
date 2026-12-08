import torch 
from transformers import AutoTokenizer, AutoConfig


model_name = "HuggingFaceTB/SmolLM2-135M"

tokenizer = AutoTokenizer.from_pretrained(model_name)
config = AutoConfig.from_pretrained(model_name)

text = "I love building AI agents"

token_ids = tokenizer.encode(text)


print("Token IDs:", token_ids)
print("Vocabulary size:", config.vocab_size)
print("Hidden size:", config.hidden_size)

weights = torch.randn(
        config.vocab_size,
        config.hidden_size,
        device ="cuda",
        dtype =torch.float32)

input_ids = torch.tensor(
        token_ids,
        device="cuda",
        dtype=torch.long)

embeddings = weights[input_ids]

print("weights shape:", weights.shape)
print("input shape:", input_ids.shape)
print("Embedding shape:", embeddings.shape)
print("Embedding dtype:", embeddings.dtype)
print("Embedding device:", embeddings.device)

print("First token embedding (first 10 values):")
print(embeddings[0][:10])

print("Weight memory:", weights.nbytes / 1024**2, "MiB")

