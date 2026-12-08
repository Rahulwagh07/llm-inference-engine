from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "HuggingFaceTB/SmolLM2-135M"
)

text = "I love building stuffs"

token_ids = tokenizer.encode(text)

print("Text:", text)
print("Token IDs:", token_ids)
print("Tokens:", tokenizer.convert_ids_to_tokens(token_ids))
print("Token count:", len(token_ids))
print("Vocabulary size:", len(tokenizer))
print("Decoded text:", tokenizer.decode(token_ids))
