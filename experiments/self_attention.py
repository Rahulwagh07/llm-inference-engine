import math
import torch

torch.manual_seed(42)

device = "cuda"

seq_len = 5
hidden_size = 4

# input token representations
x = torch.randn(seq_len, hidden_size, device=device)

# random projection weights
w_q = torch.randn(hidden_size, hidden_size, device=device)

w_k = torch.randn(hidden_size, hidden_size, device=device)

w_v = torch.randn(hidden_size, hidden_size, device=device)

q = x @ w_q
k = x @ w_k
v = x @ w_v

print("input shape:", x.shape)
print("query shape:", q.shape)
print("key shape:", k.shape)
print("value shape:", v.shape)

# calculate scaled attention scores

scores = q @ k.transpose(-2, -1)
socres = scores / math.sqrt(k.shape[-1])

print("\n attenttion scores:")
print(scores)

# apply casual mask

mask = torch.triu(
        torch.ones(
            seq_len,
            seq_len,
            device=device,
            dtype=torch.bool
            ),
        diagonal=1
        )

scores = scores.masked_fill(mask, float("-inf"))

print("\n masked attention scores")

print(scores)

# apply softmax

attention_weights = torch.softmax(scores, dim=-1)

print(attention_weights)

print("\n sum of attention weights:")

print(attention_weights.sum(dim=-1))

# calculate attention output
output = attention_weights @ v

print("\nattention output")
print(output)

print("output shape:", output.shape)
